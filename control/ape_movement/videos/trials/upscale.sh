cd /root; S=$SECONDS; n=x_free2
lv/bin/python - <<'P'
import av, numpy as np
from PIL import Image
# the guide must already have the output size
i=av.open('out/x_free2.mp4'); o=av.open('ref4k.mp4','w'); s=o.add_stream('libx264',rate=24); s.width,s.height,s.pix_fmt=3840,2176,'yuv420p'; s.options={'crf':'8'}
for f in i.decode(video=0): o.mux(s.encode(av.VideoFrame.from_image(f.to_image().resize((3840,2176),Image.LANCZOS))))
o.mux(s.encode()); o.close()
P
lv/bin/python -m ltx_pipelines.ic_lora --transformer-path m/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors --text-encoder-path m/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors --video-vae-path m/vae/ltx-2.5-video-vae-bf16.safetensors --audio-vae-path m/vae/ltx-2.5-audio-vae-bf16.safetensors --spatial-upsampler-path m/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors --lora refine/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors --height 4352 --width 7680 --skip-stage-2 --tile --tile-height 576 --tile-width 1024 --num-frames 97 --frame-rate 24 --seed 42 --prompt "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage" --video-conditioning ref4k.mp4 1.0 --output-path out/chimp4k.mp4 > r4k.log 2>&1; echo "4k $? $((SECONDS-S)) s"; tail -3 r4k.log | cut -c1-400; echo ALL
