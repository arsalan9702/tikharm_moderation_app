import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchlibrosa.stft import Spectrogram, LogmelFilterBank

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

CLASSES = ["Adult Content", "Harmful Content", "Safe", "Suicide"]
NUM_CLASSES = 4
NUM_FRAMES = 32
MAX_AUDIO = 16000 * 10

DEVICE_NAME = os.getenv("DEVICE", "cuda")
DEVICE = torch.device(
    DEVICE_NAME if DEVICE_NAME.startswith("cuda") and torch.cuda.is_available() else "cpu"
)

VISUAL_CKPT = os.getenv("VISUAL_CKPT", "")
AUDIO_CKPT = os.getenv("AUDIO_CKPT", "")
FUSION_CKPT = os.getenv("FUSION_CKPT", "")
FUSION_TYPE = os.getenv("FUSION_TYPE", "feature_mlp")
# Temperature scaling: logits are divided by this before softmax (1.0 = off).
TEMPERATURE = float(os.getenv("TEMPERATURE", "1.0"))

app = FastAPI(title="TikHarm Multimodal Content Moderation")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def require_checkpoint(path: str, name: str):
    if not path or not Path(path).is_file():
        raise RuntimeError(
            f"{name} checkpoint not found. Set the {name.upper()}_CKPT environment variable."
        )


class CNN14(nn.Module):
    def __init__(self, classes_num=4):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            window="hann",
            center=True,
            pad_mode="reflect",
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=16000,
            n_fft=1024,
            n_mels=64,
            fmin=50,
            fmax=8000,
        )
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = self._conv_block(1, 64)
        self.conv_block2 = self._conv_block(64, 128)
        self.conv_block3 = self._conv_block(128, 256)
        self.conv_block4 = self._conv_block(256, 512)
        self.fc1 = nn.Linear(512, 512)
        self.fc_out = nn.Linear(512, classes_num)

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        x = self.spectrogram_extractor(x)
        x = self.logmel_extractor(x)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = x.mean(dim=3).mean(dim=2)
        x = F.relu(self.fc1(x))
        return self.fc_out(x)


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768 + 512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )

    def forward(self, visual_features, audio_features):
        return self.network(torch.cat([visual_features, audio_features], dim=1))


class MultimodalTransformer(nn.Module):
    def __init__(self, visual_dim=768, audio_dim=512, d_model=256, nhead=4, num_layers=2):
        super().__init__()
        self.visual_projection = nn.Sequential(
            nn.Linear(visual_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.audio_projection = nn.Sequential(
            nn.Linear(audio_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.token_embeddings = nn.Parameter(torch.zeros(1, 3, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=1024,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
        )

    def forward(self, visual_features, audio_features):
        b = visual_features.size(0)
        video_token = self.visual_projection(visual_features).unsqueeze(1)
        audio_token = self.audio_projection(audio_features).unsqueeze(1)
        cls_token = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_token, video_token, audio_token], dim=1)
        x = x + self.token_embeddings
        x = self.transformer(x)
        return self.classifier(self.norm(x[:, 0]))


transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

visual_model = None
audio_model = None
fusion_model = None


def load_models():
    global visual_model, audio_model, fusion_model

    require_checkpoint(VISUAL_CKPT, "visual")
    require_checkpoint(AUDIO_CKPT, "audio")
    require_checkpoint(FUSION_CKPT, "fusion")

    visual_model = torch.hub.load(
        "pytorch/vision:v0.15.2",
        "swin3d_t",
        pretrained=False,
    )
    visual_model.head = nn.Linear(visual_model.head.in_features, NUM_CLASSES)
    ckpt = torch.load(VISUAL_CKPT, map_location=DEVICE)
    visual_model.load_state_dict(ckpt["model_state_dict"])
    visual_model.to(DEVICE).eval()

    audio_model = CNN14(NUM_CLASSES)
    audio_model.load_state_dict(torch.load(AUDIO_CKPT, map_location=DEVICE))
    audio_model.to(DEVICE).eval()

    if FUSION_TYPE == "transformer":
        fusion_model = MultimodalTransformer()
    elif FUSION_TYPE == "feature_mlp":
        fusion_model = FeatureFusion()
    else:
        raise RuntimeError("FUSION_TYPE must be 'feature_mlp' or 'transformer'.")

    fusion_ckpt = torch.load(FUSION_CKPT, map_location=DEVICE)
    if "fusion_state_dict" in fusion_ckpt:
        # End-to-end fine-tuned checkpoint: the fusion head was trained on the
        # fine-tuned backbones, so load those too instead of the standalone ones.
        visual_model.load_state_dict(fusion_ckpt["visual_state_dict"])
        audio_model.load_state_dict(fusion_ckpt["audio_state_dict"])
        fusion_ckpt = fusion_ckpt["fusion_state_dict"]
    fusion_model.load_state_dict(fusion_ckpt)
    fusion_model.to(DEVICE).eval()


@app.on_event("startup")
def startup_event():
    load_models()


def extract_media(video_path: Path, work_dir: Path):
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    audio_path = work_dir / "audio.wav"

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames,duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise RuntimeError("Could not read the uploaded video. Make sure ffmpeg/ffprobe is installed.")

    # Extract a dense temporary set, then uniformly select exactly 32 frames.
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", "fps=10,scale=224:224",
            str(frames_dir / "frame_%06d.jpg"),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Video frame extraction failed.")

    audio_result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
    )
    if audio_result.returncode != 0:
        # Videos without an audio stream get silence.
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "anullsrc=r=16000:cl=mono",
                "-t", "10", "-c:a", "pcm_s16le", str(audio_path),
            ],
            check=True,
            capture_output=True,
        )

    return frames_dir, audio_path


def build_video_tensor(frames_dir: Path):
    frame_files = sorted(frames_dir.glob("*.jpg"))
    if not frame_files:
        raise RuntimeError("No video frames could be extracted.")

    if len(frame_files) >= NUM_FRAMES:
        indices = torch.linspace(0, len(frame_files) - 1, NUM_FRAMES).long().tolist()
        selected = [frame_files[i] for i in indices]
    else:
        selected = frame_files + [frame_files[-1]] * (NUM_FRAMES - len(frame_files))

    frames = []
    for path in selected:
        image = Image.open(path).convert("RGB")
        frames.append(transform(image))

    return torch.stack(frames).permute(1, 0, 2, 3).unsqueeze(0)


def build_audio_tensor(audio_path: Path):
    # ffmpeg already wrote 16 kHz mono 16-bit PCM, so read it directly instead of
    # torchaudio.load, which needs the optional torchcodec package.
    with wave.open(str(audio_path), "rb") as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    waveform = torch.from_numpy(pcm.astype(np.float32) / 32768.0)

    if waveform.numel() < MAX_AUDIO:
        waveform = F.pad(waveform, (0, MAX_AUDIO - waveform.numel()))
    else:
        waveform = waveform[:MAX_AUDIO]

    return waveform.unsqueeze(0)


def get_visual_features(x):
    x = visual_model.patch_embed(x)
    x = visual_model.pos_drop(x)
    for layer in visual_model.features:
        x = layer(x)
    x = visual_model.norm(x)
    return x.mean(dim=(1, 2, 3))


def get_audio_features(x):
    x = audio_model.spectrogram_extractor(x)
    x = audio_model.logmel_extractor(x)
    x = x.transpose(1, 3)
    x = audio_model.bn0(x)
    x = x.transpose(1, 3)
    x = audio_model.conv_block1(x)
    x = audio_model.conv_block2(x)
    x = audio_model.conv_block3(x)
    x = audio_model.conv_block4(x)
    x = x.mean(dim=3).mean(dim=2)
    return F.relu(audio_model.fc1(x))


def confidence_level(confidence):
    if confidence >= 0.80:
        return "HIGH"
    if confidence >= 0.50:
        return "MODERATE"
    return "LOW"


def entropy(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


def predict(video_path: Path):
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        frames_dir, audio_path = extract_media(video_path, work_dir)

        video = build_video_tensor(frames_dir).to(DEVICE)
        audio = build_audio_tensor(audio_path).to(DEVICE)

        with torch.inference_mode():
            visual_features = get_visual_features(video)
            audio_features = get_audio_features(audio)
            logits = fusion_model(visual_features, audio_features)
            probabilities = torch.softmax(logits / TEMPERATURE, dim=1)[0].cpu().numpy()

        pred_idx = int(probabilities.argmax())
        confidence = float(probabilities[pred_idx])
        probs = [float(x) for x in probabilities]

        return {
            "prediction": CLASSES[pred_idx],
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "confidence_level": confidence_level(confidence),
            "entropy": entropy(probs),
            "probabilities": {
                cls: probs[i] for i, cls in enumerate(CLASSES)
            },
            "fusion_model": FUSION_TYPE,
            "temperature": TEMPERATURE,
            "frames_used": NUM_FRAMES,
            "audio_samples_used": MAX_AUDIO,
        }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Use MP4, MOV, AVI, MKV, WEBM, MPEG, or MPG.",
        )

    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / f"input{suffix}"
        with video_path.open("wb") as output:
            shutil.copyfileobj(file.file, output)

        try:
            return predict(video_path)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=str(exc),
            ) from exc
