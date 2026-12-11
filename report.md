# TikHarm Moderation Model: Confidence Calibration Report

## Summary

The fine-tuned multimodal model (Swin3D-T video + CNN14 audio + feature-MLP fusion, checkpoint
`best_finetuned_32frames.pt`) reaches **87.5% accuracy** on the held-out test split, but its raw
confidence scores were badly overconfident: average confidence was 98.3% and most mistakes were
reported at ≥ 99.9%.

Temperature scaling with **T = 3.3017**, fitted on the validation split, cuts the expected
calibration error on test from **11.2% to 3.7%** without changing any prediction. The value is now
applied in the moderation app.

The app itself also had to be fixed before it could run at all: environment loading, a corrupted
checkpoint, a checkpoint-format mismatch, missing static files and a broken audio loader. After the
fixes, all 30 demo samples from the test split were run end to end through the app's `/predict`
endpoint. The app agreed with the notebook's prediction on 27 of 30, and with calibration 18 of
the 20 samples the notebook classified correctly now score 89–97% instead of about 100%.

Contents:
1. [App setup and fixes](#app-setup-and-fixes)
2. [Setup](#setup) and [test-set performance](#test-set-performance)
3. [Overconfidence finding](#finding-the-raw-confidence-scores-were-not-trustworthy),
   [method](#method-temperature-scaling) and [results](#results)
4. [Deployment](#deployment)
5. [End-to-end evaluation through the app](#end-to-end-evaluation-through-the-app)
6. [Limitations](#limitations) and [recommendations](#recommendations)

## App setup and fixes

These are the problems found while getting the FastAPI moderation app (`app.py`) running locally
on 2026-10-25, in the order they appeared.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Startup failed: `visual checkpoint not found. Set the VISUAL_CKPT environment variable.` | `app.py` reads checkpoint paths with `os.getenv`, but nothing loaded `.env`. | Start the server with `uvicorn app:app --host 0.0.0.0 --port 8000 --env-file .env`. |
| 2 | Startup failed: `PytorchStreamReader failed reading zip archive` | `models/best_swin3d_tikharm.pt` had been saved through a text (UTF-8) conversion during copying: about 130 million bytes were replaced with `EF BF BD`, and the file grew to 605 MB. The damage can't be undone. | Replaced it with a good backup (349 MB), confirmed with a zip CRC check and a test `torch.load`. |
| 3 | Startup failed: `Missing key(s) … network.0.weight … Unexpected key(s) … visual_state_dict` | `best_finetuned_32frames.pt` is an end-to-end fine-tuned checkpoint containing visual, audio and fusion weights, not just the fusion head. Its backbone weights differ from the standalone checkpoints. | `load_models` now detects this format and loads all three parts from it, so the fusion head is paired with the backbones it was trained with. A head-only fusion file still loads the old way. |
| 4 | The page showed plain HTML and the upload button did nothing. | `/static/style.css` and `/static/app.js` returned 404 because the `static/` folder was never served. | Added `app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")`. |
| 5 | Analysis failed with HTTP 500 and nothing in the server log. | `torchaudio.load` in the installed torchaudio version requires the optional `torchcodec` package. The endpoint returned the error to the browser without logging it. | ffmpeg now writes 16 kHz mono 16-bit PCM WAV, which is read with Python's `wave` module; the unused `torchaudio` import was removed. Tested on videos with and without an audio track. |
| 6 | Confidence near 100% on almost every prediction, including wrong ones. | The model is overconfident (see below). | Added a `TEMPERATURE` setting and set it to 3.3017. |

Other notes:
- **CPU only.** `.env` sets `DEVICE=cuda`, but PyTorch can't see a GPU on this machine, so the app
  runs on CPU at about 7 seconds per video.
- **First start downloads code.** On first start the app downloads the `swin3d_t` model code from
  GitHub through `torch.hub` (`pytorch/vision:v0.15.2`); later starts use the local cache.

## Setup

| Item | Value |
|---|---|
| Model | Swin3D-T (visual) + CNN14 (audio), fine-tuned end to end with a feature-MLP fusion head |
| Checkpoint | `best_finetuned_32frames.pt` (contains visual, audio and fusion state dicts) |
| Input | 32 uniformly sampled frames at 224×224, 10 s of 16 kHz mono audio |
| Dataset | Kaggle `aryansraut/tikharm-data-32-frames` |
| Calibration split | `val`: 396 videos |
| Evaluation split | `test`: 790 videos (Adult 195, Harmful 198, Safe 200, Suicide 197) |
| Notebook | `notebook49d9c54eab.ipynb` (cells 17–18) |

## Test-set performance

Accuracy 0.8747, balanced accuracy 0.8748 (691 correct, 99 incorrect).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Adult Content | 0.8670 | 0.9026 | 0.8844 | 195 |
| Harmful Content | 0.8922 | 0.7525 | 0.8164 | 198 |
| Safe | 0.8950 | 0.8950 | 0.8950 | 200 |
| Suicide | 0.8500 | 0.9492 | 0.8969 | 197 |

Confusion matrix (rows = true, columns = predicted):

| | Adult | Harmful | Safe | Suicide |
|---|---|---|---|---|
| **Adult Content** | 176 | 9 | 3 | 7 |
| **Harmful Content** | 16 | 149 | 15 | 18 |
| **Safe** | 6 | 7 | 179 | 8 |
| **Suicide** | 5 | 2 | 3 | 187 |

- **Harmful Content is the weakest class.** 49 of its 198 videos are misclassified, spread across
  all three other classes.
- **Suicide is over-predicted.** It has the highest recall (0.95) but the lowest precision (0.85):
  33 videos from other classes were labelled Suicide.

## Finding: the raw confidence scores were not trustworthy

The 30 demo samples exported from the test split (20 correct and 10 incorrect, chosen at random
with seed 42) showed the problem directly:

| Confidence | Correct (20) | Incorrect (10) |
|---|---|---|
| ≥ 99.9% | 18 | 6 |
| 95–99.9% | 1 | 2 |
| < 95% | 1 | 2 |

Six of the ten mistakes were reported at ≥ 99.9% confidence. For example, a Harmful Content video
was labelled Safe at 100%, and an Adult Content video was labelled Suicide at 100%.

On the full test set, 86 of the 99 errors had confidence ≥ 80%, so the app labelled them `HIGH`. A
synthetic test-pattern video, unlike anything the model was trained on, was also classified as
Suicide at 97.4%.

High confidence therefore said little about whether a prediction was correct. This is typical of
large networks fine-tuned with cross-entropy loss, which push their output probabilities toward 0
and 1.

## Method: temperature scaling

Each logit vector is divided by a single scalar T before the softmax:

```
p = softmax(logits / T)
```

T is fitted by minimizing cross-entropy (NLL) on the validation split's logits, using LBFGS over
log T. The model weights are not changed. Because dividing by a positive constant keeps the
logits in the same order, **every prediction and the accuracy stay exactly the same**; only the
confidence values change.

## Results

Fitted value: **T = 3.3017**.

| Split | | NLL | ECE (15 bins) | Mean confidence | Mistakes with confidence ≥ 0.8 |
|---|---|---|---|---|---|
| Val (fit, 396) | before | 0.7714 | 0.0962 | 0.983 | 33 / 43 |
| Val (fit, 396) | after | 0.3464 | 0.0280 | 0.901 | 17 / 43 |
| **Test (eval, 790)** | before | 0.9982 | 0.1116 | 0.983 | 86 / 99 |
| **Test (eval, 790)** | after | **0.4067** | **0.0375** | **0.907** | **47 / 99** |

- **Calibration error dropped about 3×** on test (11.2% → 3.7%). Mean confidence (90.7%) now sits
  close to the true accuracy (87.5%), where before it was 98.3%.
- **NLL dropped by 59%** on test (0.998 → 0.407).
- **The improvement carries over from val to test.** T was fitted on the val split only, and test
  improved by a similar amount, so it isn't overfitted to the calibration data.
- **About half the mistakes are now visible.** 52 of the 99 errors fall below 80% confidence and
  appear as `MODERATE` or `LOW` in the app, compared with 13 before.

## Deployment

The app (`app.py`) reads `TEMPERATURE` from the environment and divides the logits by it before
the softmax. The value in `.env` is:

```
TEMPERATURE=3.3017
```

Each `/predict` response includes the `temperature` that was used. Setting it to `1.0` restores
the uncalibrated behaviour.

The app's confidence bands are unchanged: `HIGH` ≥ 80%, `MODERATE` ≥ 50%, `LOW` < 50%. After
calibration these bands roughly reflect how often predictions are actually correct.

## End-to-end evaluation through the app

To check the deployed pipeline rather than the notebook, `eval_samples.py` uploads each of the
30 demo samples to the running app's `/predict` endpoint, the same way the web page does. It then
compares the app's results with the notebook's `summary.csv`. All 30 requests succeeded, taking
about 7 seconds each on CPU, with `TEMPERATURE=3.3017`.

```fish
.venv/bin/python eval_samples.py ~/Desktop/Multimodal_Major_Project/notebooks/inference/demo_samples
```

The full per-sample table is in `eval_results.md`, and `eval_results.csv` adds all four class
probabilities.

| Group | Samples | App correct | Agrees with notebook | HIGH | MODERATE | LOW | Mean app confidence |
|---|---|---|---|---|---|---|---|
| correct | 20 | 19 | 19 | 18 | 2 | 0 | 92.3% |
| incorrect | 10 | 1 | 8 | 7 | 1 | 2 | 81.9% |
| all | 30 | 20 | 27 | 25 | 3 | 2 | 88.8% |

- **Calibration works in the app.** Of the 20 samples the notebook classified correctly, 18 now
  score 89–97% in the app instead of about 100%. The other two fall into `MODERATE`: sample 16 is
  still correct at 66.5%, and sample 1 changed class (see the disagreements below).
- **Most mistakes are still `HIGH`.** 7 of the 10 incorrect samples are reported at ≥ 89%, for
  example Harmful Content → Safe (90–94%), Safe → Suicide (93.6%) and Suicide → Safe (93.5%).
  This matches the test-set finding that about half of all errors stay confidently wrong after
  calibration.
- **The app and the notebook disagree on 3 of the 30 samples:**

  | # | True | Notebook | App |
  |---|---|---|---|
  | 1 | Adult Content | Adult Content 98.7% | Harmful Content 63.1% MODERATE |
  | 27 | Harmful Content | Adult Content 100% | Suicide 42.1% LOW |
  | 30 | Harmful Content | Safe 51.0% | Harmful Content 49.8% LOW |

  Temperature scaling can't cause these differences, because it never changes which class wins.
  They come from the inputs. The notebook classified the original extracted frames and WAV audio.
  The app received a `video.mp4` that the notebook rebuilt from those 32 frames using lossy H.264
  video and AAC audio, then extracted frames again at 10 fps and picked 32. Sample 27 shows that
  small input differences can flip a prediction to another class.

## Limitations

- **47 of 99 errors are still `HIGH`.** Calibration fixes overconfidence on average, but it can't
  separate a confidently wrong prediction from a confidently correct one. A `HIGH` label is not a
  guarantee.
- **Unfamiliar inputs aren't detected.** Temperature scaling doesn't flag videos that are unlike
  the training data; the synthetic test-pattern video still scores 61.5% Suicide after scaling.
- **The checkpoint was probably also selected on `val`.** This doesn't affect the test numbers,
  which stay held out, but the val-split figures above are slightly optimistic.
- **App inputs differ from the notebook's.** The app extracts frames and audio from a re-encoded
  video with ffmpeg, while the notebook reads pre-extracted frames. On the 30 demo samples this
  changed the predicted class 3 times, so the app's behaviour on real uploads may differ from the
  test-set numbers above.
- **The end-to-end check is small.** 30 samples are enough to check that the app works and agrees
  with the notebook, but too few to measure the app's accuracy or calibration on their own.

## Recommendations

1. **Keep a human reviewer in the loop.** Send for review any prediction that is `MODERATE` or
   `LOW`, or that isn't confidently `Safe`, instead of acting on the top label automatically.
2. **Improve the weakest class.** Harmful Content has 75% recall; more training data or
   class-weighted loss would target it directly.
3. **Address Suicide false positives.** 33 videos from other classes were labelled Suicide, so its
   decision threshold or class weighting should be reviewed, considering the cost of each error
   type.
4. **Re-fit T whenever the model is retrained.** The value is specific to this checkpoint.
5. **Evaluate the app on original videos.** Run `eval_samples.py`, or a version that covers the
   full test split, on the original TikTok videos rather than reconstructed ones, to measure the
   accuracy of the deployed pipeline.
6. **Log errors and predictions on the server.** Prediction failures are currently returned to the
   browser without being logged, which hid the `torchcodec` error in fix 5.
7. **Make the app load `.env` by itself.** For example, call `load_dotenv()` at startup so the
   server doesn't depend on the `--env-file` flag and relative checkpoint paths work from any
   folder.
