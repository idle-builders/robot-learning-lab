"""Repaint a rendered ape with Wan 2.1 VACE 14B: the depth video fixes body and movement, the text fixes the look.

    python -u repaint.py --data data --out out --budget-s 5000        (on the rented GPU, started by pod.py)

data/BODY.npy: uint8 (frames, 480, 832), near = bright, 81 frames at 16 fps (the model's own rate), from ape_scene.py. The clips separate
why a repaint looks artificial: text only (what model and prompt can do), the guide let go part-way (limbs placed, surface free),
and a guide with only the ape in it (the simple scenery no longer copied).
"""
import argparse
import json
import time
from pathlib import Path

MODEL, REV = 'Wan-AI/Wan2.1-VACE-14B-diffusers', 'db79b90c60bb'
PROMPT = ('Real wildlife documentary footage, filmed handheld with a long telephoto lens. A wild {} walks on all fours from right to left '
          'through a clearing in an East African forest. {} Weight shifts from arm to arm and the shoulders roll with every step. Uneven ground '
          'with leaf litter, scattered dry grass and low shrubs, tangled green undergrowth behind, softly out of focus. Overcast natural '
          'light, muted true-to-life colours, slight camera shake, fine film grain.')
LOOK = dict(chimp=('adult chimpanzee', 'Its coat is long, shaggy and matt black, ruffled and uneven, hanging from the forearms and flanks; the '
                   'wrinkled dark face, ears, hands and feet are bare.'))
# name, guide video, its strength, and the noise level (0-1000) below which the guide is let go
CLIPS = [('text', None, 0., 0), ('release900', 'chimp', 1., 900), ('alone900', 'chimp_alone', 1., 900), ('release750', 'chimp', 1., 750)]
NEGATIVE = ('cartoon, CGI, 3D render, plastic, toy, hairless, human, clothes, text, subtitles, watermark, blurry, low quality, '
            'overexposed, extra limbs, missing limbs, fused limbs, deformed, static, still picture')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--budget-s', type=float, required=True)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--clips', nargs='+', choices=[c[0] for c in CLIPS], default=[c[0] for c in CLIPS])
    a = ap.parse_args()
    t0 = time.time()
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image
    a.out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, revision=REV, subfolder='vae', torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL, revision=REV, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=16.0)  # the maker's own default; 3 gives burnt colours
    if torch.cuda.get_device_properties(0).total_memory > 60e9:  # everything loaded peaks at 56 GB
        pipe.to('cuda')
    else:
        pipe.enable_model_cpu_offload()
    print('loaded', round(time.time() - t0), 's', flush=True)
    last = 0
    forward, state = pipe.transformer.forward, {}

    def guided(*args, **kw):
        if float(kw['timestep'].flatten()[0]) < state['release']:
            kw['control_hidden_states_scale'] = torch.zeros_like(kw['control_hidden_states_scale'])
        return forward(*args, **kw)

    pipe.transformer.forward = guided
    for name, guide, scale, release in [c for c in CLIPS if c[0] in a.clips]:
        if time.time() - t0 + last * 1.1 > a.budget_s:
            print('no time left for', name, flush=True)
            break
        state['release'] = release
        video = mask = None
        h, w, n = 480, 832, 81
        if guide:
            depth = np.load(a.data / f'{guide}.npy')
            n, h, w = depth.shape
            video, mask = [Image.fromarray(d).convert('RGB') for d in depth], [Image.new('L', (w, h), 255)] * n
        prompt = PROMPT.format(*LOOK['chimp'])
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        out = pipe(prompt=prompt, negative_prompt=NEGATIVE, video=video, mask=mask, conditioning_scale=scale, height=h, width=w, num_frames=n,
                   num_inference_steps=a.steps, guidance_scale=5.0, generator=torch.Generator().manual_seed(0)).frames[0]
        last = time.time() - t
        export_to_video(out, str(a.out / f'{name}.mp4'), fps=16)
        rec = dict(name=name, guide=guide, conditioning_scale=scale, release=release, steps=a.steps, flow_shift=16, seed=0, model=MODEL, revision=REV, prompt=prompt, seconds=round(last),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        (a.out / f'{name}.json').write_text(json.dumps(rec, indent=1))
        print(rec, flush=True)


if __name__ == '__main__':
    main()
