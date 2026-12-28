#!/usr/bin/env bash
# Worker venv for launch.py's jobs on Colab: CUDA torch, Diffusers and PEFT. Every job fetches its own weights.
set -euo pipefail
ROOT="$(pwd)"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv
uv venv --python 3.12 --seed "$ROOT/.venv-worker"
PY="$ROOT/.venv-worker/bin/python"
"$PY" -m pip install -q --only-binary=:all: 'torch==2.9.1' 'torchvision==0.24.1' --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -q --only-binary=:all: 'diffusers==0.43.0' transformers accelerate peft safetensors sentencepiece \
    huggingface_hub ftfy imageio imageio-ffmpeg numpy opencv-python-headless
"$PY" -m pip freeze > "$ROOT/evidence/bootstrap/pip-freeze.txt"
"$PY" -c 'import torch, diffusers; assert torch.cuda.is_available(); from diffusers import Cosmos3OmniPipeline; print(torch.cuda.get_device_name(0), diffusers.__version__)'
