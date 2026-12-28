#!/bin/bash
# on the rented GPU: LTX code and weights, Wan packages and weights
export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p') HF_XET_HIGH_PERFORMANCE=1
cd /root; pip install -q --break-system-packages uv huggingface_hub hf_transfer
git clone -q --depth 1 https://github.com/Lightricks/LTX-2.git && (cd LTX-2 && git rev-parse HEAD && uv sync -q --extra natten; echo "SYNC $?") &
hf download -q Lightricks/LTX-2.5 README.md diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors --local-dir m > /dev/null; echo "LTX $?"
hf download -q Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render --local-dir layout > /dev/null; echo "LAYOUT $?"
wait; echo LTXREADY
pip install -q --break-system-packages diffusers==0.43.0 transformers accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg; echo "PIP $?"
unset HF_TOKEN; hf download -q Wan-AI/Wan2.1-VACE-14B-diffusers --revision db79b90c60bb > /dev/null; echo "WAN $?"
