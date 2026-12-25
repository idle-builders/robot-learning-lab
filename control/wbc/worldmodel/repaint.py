"""Repaint a rendered ape with Wan 2.1 VACE 14B: the depth video fixes body and movement, the text fixes the look.

    python -u repaint.py --data data --out out --budget-s 5000        (on the rented GPU, started by pod.py)

data/depth.npy: uint8 (frames, 480, 832), near = bright, 81 frames at 16 fps (the model's own rate). Two paintings of the
same walk: `full` follows the depth at full strength, `loose` at 0.6, which leaves room for hair outside the bare skin.
"""
import argparse
import json
import time
from pathlib import Path

MODEL, REV = 'Wan-AI/Wan2.1-VACE-14B-diffusers', 'db79b90c60bb'
PROMPT = ('Wildlife documentary footage of a real adult chimpanzee knuckle-walking across dry short grass at the edge of an African '
          'forest, seen from the side. Coarse black hair covers the back, arms and legs; the face, ears, hands and feet are bare dark '
          'skin. Each arm and leg steps in turn. Natural daylight, long lens, sharp focus, realistic hair and skin.')
NEGATIVE = ('cartoon, CGI, 3D render, plastic, toy, hairless, human, clothes, text, subtitles, watermark, blurry, low quality, '
            'overexposed, extra limbs, missing limbs, fused limbs, deformed, static, still picture')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--budget-s', type=float, required=True)
    ap.add_argument('--steps', type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
    from diffusers.utils import export_to_video
    from PIL import Image
    a.out.mkdir(parents=True, exist_ok=True)
    depth = np.load(a.data / 'depth.npy')
    n, h, w = depth.shape
    assert n % 4 == 1 and h % 16 == 0 and w % 16 == 0, depth.shape
    video = [Image.fromarray(d).convert('RGB') for d in depth]
    mask = [Image.new('L', (w, h), 255)] * n
    vae = AutoencoderKLWan.from_pretrained(MODEL, revision=REV, subfolder='vae', torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL, revision=REV, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    pipe.to('cuda')
    print('loaded', round(time.time() - t0), 's', flush=True)
    last = 0
    for name, scale in (('full', 1.0), ('loose', .6)):
        if time.time() - t0 + last * 1.1 > a.budget_s:
            print('no time left for', name, flush=True)
            break
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, video=video, mask=mask, conditioning_scale=scale, height=h, width=w, num_frames=n,
                   num_inference_steps=a.steps, guidance_scale=5.0, generator=torch.Generator().manual_seed(0)).frames[0]
        last = time.time() - t
        export_to_video(out, str(a.out / f'{name}.mp4'), fps=16)
        rec = dict(name=name, conditioning_scale=scale, steps=a.steps, seed=0, model=MODEL, revision=REV, prompt=PROMPT, seconds=round(last),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        (a.out / f'{name}.json').write_text(json.dumps(rec, indent=1))
        print(rec, flush=True)


if __name__ == '__main__':
    main()
