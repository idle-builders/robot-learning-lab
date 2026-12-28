#!/bin/bash
# LTX-2.5 with Layout-To-Render on the rented GPU: a plain 3D walk plus one realistic first frame become a full-HD clip in about 85 s.
#   ltx.sh setup                                            code (tested at commit c3a7efb1) and weights, about 70 GB
#   ltx.sh look NAME SEED "PROMPT"                          out/NAME.mp4 from text alone, to pick a first frame from
#   ltx.sh paint NAME GUIDE.mp4 FIRST.png "PROMPT" [args]   out/NAME.mp4; args go to ltx_pipelines.ic_lora, e.g. --seed 2
# HOLD (default 0.3) is the hold on the first picture: at 1.0 its animal keeps its own body instead of taking ours, without a picture the
# plain 3D ape is copied as it is.
# GUIDE is plain_ape.py --format ltx (natural.npy as video, 97 frames at 24 fps, 960x544). For a photograph as FIRST, render with
# --fit so that the ape stands where the photograph's does. Needs a pod made with --hf-secret; both model pages must be accepted.
set -u
cd /root
if [ "$1" = setup ]; then
    export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p') HF_XET_HIGH_PERFORMANCE=1
    pip install -q --break-system-packages uv huggingface_hub hf_transfer
    git clone -q --depth 1 https://github.com/Lightricks/LTX-2.git
    export VIRTUAL_ENV=/root/lv  # not uv sync: its package index for natten is gone (2026-12-26)
    uv venv -q --python 3.12 lv
    uv pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
    uv pip install -q --no-sources -e LTX-2/packages/ltx-core -e LTX-2/packages/ltx-pipelines
    hf download -q Lightricks/LTX-2.5 diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
        text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors \
        latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors --local-dir m > /dev/null
    hf download -q Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render --local-dir layout > /dev/null
    echo "setup $?"
    exit
fi
mode=$1
shift
mkdir -p out
models=(--transformer-path m/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors
    --text-encoder-path m/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors --video-vae-path m/vae/ltx-2.5-video-vae-bf16.safetensors
    --audio-vae-path m/vae/ltx-2.5-audio-vae-bf16.safetensors
    --spatial-upsampler-path m/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors --height 1088 --width 1920 --frame-rate 24)
if [ "$mode" = look ]; then
    lv/bin/python -m ltx_pipelines.distilled "${models[@]}" --num-frames 49 --seed "$2" --prompt "$3" --output-path "out/$1.mp4" > "$1.log" 2>&1
    echo "$1 exit $?"
    exit
fi
name=$1 guide=$2 first=$3 prompt=$4
shift 4
lv/bin/python -m ltx_pipelines.ic_lora "${models[@]}" --lora layout/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors --stage-2-ic-lora \
    --num-frames 97 --seed 42 --prompt "$prompt" --video-conditioning "$guide" 1.0 --image "$first" -1 "${HOLD:-0.3}" 0 \
    --output-path "out/$name.mp4" "$@" > "$name.log" 2>&1
echo "$name exit $?"
