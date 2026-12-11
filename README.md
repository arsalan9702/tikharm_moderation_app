# TikHarm Multimodal Content Moderation Web App

A local FastAPI + HTML application for running the trained TikHarm multimodal model on an uploaded video.

## Pipeline

Uploaded video -> 32 uniformly sampled frames + mono 16 kHz audio -> frozen Swin3D-T + CNN14 -> trained fusion model -> softmax probabilities -> prediction/confidence/entropy.

## Supported fusion checkpoints

Set `FUSION_TYPE` to either:

- `feature_mlp` for the 32-frame feature fusion model
- `transformer` for the 32-frame multimodal transformer

## Setup

1. Install FFmpeg and FFprobe.
2. Create a Python environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Copy `.env.example` to `.env` or export the variables manually.
5. Point the variables at your actual trained checkpoints.
6. Start:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

7. Open `http://127.0.0.1:8000`.

## Important

The visual and audio preprocessing mirrors the fusion notebooks: 32 frames at 224x224 with ImageNet normalization, and mono 16 kHz audio padded/truncated to 160,000 samples.
