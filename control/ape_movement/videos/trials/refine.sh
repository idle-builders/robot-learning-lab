cd /root; P="sharp photographic detail, crisp natural fur and grass texture, fine surface detail, clean edges, natural film grain, high resolution footage"
eval "$(grep '^[TGB]=' paint3.sh)"
for n in x_free2 gorilla_3 bonobo_3; do S=$SECONDS
lv/bin/python -m ltx_pipelines.ic_lora --transformer-path m/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors --text-encoder-path m/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors --video-vae-path m/vae/ltx-2.5-video-vae-bf16.safetensors --audio-vae-path m/vae/ltx-2.5-audio-vae-bf16.safetensors --spatial-upsampler-path m/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors --lora refine/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors --height 2176 --width 3840 --skip-stage-2 --tile --tile-height 576 --tile-width 1024 --num-frames 97 --frame-rate 24 --seed 42 --prompt "$P" --video-conditioning out/$n.mp4 1.0 --output-path out/${n}_r.mp4 > r_$n.log 2>&1; echo "$n $? $((SECONDS-S)) s"; tail -1 r_$n.log | cut -c1-200; done
bash ltx3.sh paint chimp_3 flb_natural.mp4 flow_b.png "$(cat p2.txt)" --seed 2
echo ALL
