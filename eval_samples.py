"""Run the exported demo samples through the running app's /predict endpoint.

Usage:
    python eval_samples.py /path/to/demo_samples [--url http://localhost:8000] [--out eval_results]

Expects demo_samples/{correct,incorrect}/<folder>/video.mp4 and demo_samples/summary.csv as
written by the inference notebook. Writes <out>.csv and <out>.md comparing the app's
predictions with the notebook's.
"""

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

CLASSES = ["Adult Content", "Harmful Content", "Safe", "Suicide"]


def post_video(url: str, video_path: Path) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{video_path.name}"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
    ).encode() + video_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        f"{url.rstrip('/')}/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--out", default="eval_results")
    args = parser.parse_args()

    with open(args.samples_dir / "summary.csv", newline="") as fh:
        samples = list(csv.DictReader(fh))

    rows = []
    for i, sample in enumerate(samples, 1):
        video = args.samples_dir / sample["folder"] / "video.mp4"
        start = time.time()
        try:
            result = post_video(args.url, video)
            error = ""
        except Exception as exc:
            result, error = None, str(exc)
        elapsed = time.time() - start

        row = {
            "group": sample["group"],
            "video_id": sample["video_id"],
            "true": sample["true"],
            "nb_pred": sample["pred"],
            "nb_conf": float(sample["confidence"]),
            "app_pred": result["prediction"] if result else "",
            "app_conf": result["confidence"] if result else None,
            "app_level": result["confidence_level"] if result else "",
            "app_entropy": result["entropy"] if result else None,
            "temperature": result.get("temperature") if result else None,
            "seconds": round(elapsed, 1),
            "error": error,
        }
        if result:
            row.update({f"p_{c}": result["probabilities"][c] for c in CLASSES})
        rows.append(row)

        status = error or f"{row['app_pred']} {pct(row['app_conf'])} {row['app_level']}"
        print(f"[{i:2d}/{len(samples)}] {sample['group']:9s} true={sample['true']:15s} -> {status} ({elapsed:.1f}s)")

    fields = list(rows[0].keys() | {f"p_{c}" for c in CLASSES})
    fields.sort(key=lambda f: list(rows[0]).index(f) if f in rows[0] else len(rows[0]))
    with open(f"{args.out}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_markdown(rows, args, f"{args.out}.md")
    print(f"\nWrote {args.out}.csv and {args.out}.md")


def write_markdown(rows, args, path):
    ok = [r for r in rows if not r["error"]]
    temperature = next((r["temperature"] for r in ok if r["temperature"] is not None), None)
    lines = [
        "# Demo sample evaluation via the app",
        "",
        f"Source: `{args.samples_dir}` · Endpoint: `{args.url}/predict` · "
        f"App temperature: `{temperature}` · Notebook confidence is uncalibrated (T = 1).",
        "",
        "## Summary",
        "",
        "| Group | Samples | App correct | Agrees with notebook | HIGH | MODERATE | LOW | Mean app confidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for group in ("correct", "incorrect", "all"):
        g = [r for r in ok if group == "all" or r["group"] == group]
        if not g:
            continue
        levels = {lvl: sum(r["app_level"] == lvl for r in g) for lvl in ("HIGH", "MODERATE", "LOW")}
        lines.append(
            f"| {group} | {len(g)} | {sum(r['app_pred'] == r['true'] for r in g)} | "
            f"{sum(r['app_pred'] == r['nb_pred'] for r in g)} | {levels['HIGH']} | {levels['MODERATE']} | "
            f"{levels['LOW']} | {pct(sum(r['app_conf'] for r in g) / len(g))} |"
        )

    lines += [
        "",
        "## Per sample",
        "",
        "| # | Group | True | Notebook pred | NB conf | App pred | App conf | Level | Entropy | Match |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        if r["error"]:
            lines.append(f"| {i} | {r['group']} | {r['true']} | {r['nb_pred']} | {pct(r['nb_conf'])} | "
                         f"error: {r['error']} | | | | |")
            continue
        match = "same" if r["app_pred"] == r["nb_pred"] else "**differs**"
        lines.append(
            f"| {i} | {r['group']} | {r['true']} | {r['nb_pred']} | {pct(r['nb_conf'])} | "
            f"{r['app_pred']} | {pct(r['app_conf'])} | {r['app_level']} | {r['app_entropy']:.3f} | {match} |"
        )

    failed = [r for r in rows if r["error"]]
    if failed:
        lines += ["", f"{len(failed)} request(s) failed; see the error column."]

    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
