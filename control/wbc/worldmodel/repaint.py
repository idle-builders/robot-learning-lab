"""Repaint a rendered ape with Wan 2.1 VACE 14B: the depth video fixes body and movement, the text fixes the look.

    python -u repaint.py --data data --out out --budget-s 5000        (on the rented GPU, started by pod.py)

data/GUIDE.npy: uint8 (81, 480, 832) at 16 fps (the model's own rate), near = bright, 127 = paint freely, from ape_scene.py and
guides.py. data/reference.png: the animal's look, on white. The guide is let go part-way: it places the limbs, then text and
reference alone paint the surface.
"""
import argparse
import json
import time
from pathlib import Path

MODEL, REV = 'Wan-AI/Wan2.1-VACE-14B-diffusers', 'db79b90c60bb'
PROMPT = ('Real wildlife documentary footage, filmed handheld with a long telephoto lens. A wild {} walks on its knuckles, fingers curled '
          'under, from right to left along a forest path in East Africa. {} Weight shifts from arm to arm and the shoulders roll with every step. '
          'Knuckles and soles press firmly into damp earth and leaf litter, with soft contact shadows under them. The ground is uneven, with '
          'fallen leaves, twigs, roots and patches of grass; tangled green undergrowth behind, softly out of focus. Overcast natural '
          'light, muted true-to-life colours, fine film grain.')
LOOK = dict(chimp=('adult chimpanzee', 'Its coat is dense, coarse and black with brownish tips, long on the shoulders, back and forearms, slightly '
                   'dusty and uneven, individual hairs catching the light along the outline; the wrinkled dark face, ears, knuckles and feet are bare.'))
# name, guide video, the noise level (0-1000) below which it is let go, and whether the reference picture is used
CLIPS = [('plain', 'chimp_plain', 750, False), ('reference', 'chimp_plain', 750, True), ('ground', 'chimp_ground', 750, False),
         ('both', 'chimp_ground', 750, True)]
NEGATIVE = ('cartoon, CGI, 3D render, plastic, toy, hairless, human, clothes, text, subtitles, watermark, blurry, low quality, '
            'overexposed, glossy fur, smooth skin, open flat hands, extra limbs, missing limbs, fused limbs, deformed, static, still picture')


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
            if state['free'] is None:
                kw['control_hidden_states_scale'] = torch.zeros_like(kw['control_hidden_states_scale'])
            else:
                kw['control_hidden_states'] = state['free'].to(kw['control_hidden_states'])
        return forward(*args, **kw)

    @torch.no_grad()
    def free(n, h, w, reference):
        """The model's input for 'paint everything freely, looking like the reference'."""
        grey, white = [Image.new('RGB', (w, h), (127,) * 3)] * n, [Image.new('L', (w, h), 255)] * n
        dev = torch.device('cuda')
        video, mask, refs = pipe.preprocess_conditions(grey, white, [reference], 1, h, w, n, torch.float32, dev)
        return torch.cat([pipe.prepare_video_latents(video, mask, refs, None, dev), pipe.prepare_masks(mask, refs, None)], 1)

    pipe.transformer.forward = guided
    for name, guide, release, use_reference in [c for c in CLIPS if c[0] in a.clips]:
        if time.time() - t0 + last * 1.1 > a.budget_s:
            print('no time left for', name, flush=True)
            break
        depth = np.load(a.data / f'{guide}.npy')
        n, h, w = depth.shape
        video, mask = [Image.fromarray(d).convert('RGB') for d in depth], [Image.new('L', (w, h), 255)] * n
        reference = Image.open(a.data / 'reference.png').convert('RGB') if use_reference else None
        prompt = PROMPT.format(*LOOK['chimp'])
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        state.update(release=release, free=free(n, h, w, reference) if use_reference else None)
        out = pipe(prompt=prompt, negative_prompt=NEGATIVE, video=video, mask=mask, reference_images=[reference] if use_reference else None,
                   height=h, width=w, num_frames=n, num_inference_steps=a.steps, guidance_scale=5.0,
                   generator=torch.Generator().manual_seed(0)).frames[0]
        last = time.time() - t
        export_to_video(out, str(a.out / f'{name}.mp4'), fps=16)
        rec = dict(name=name, guide=guide, release=release, reference=use_reference, steps=a.steps, flow_shift=16, seed=0, model=MODEL, revision=REV, prompt=prompt, seconds=round(last),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        (a.out / f'{name}.json').write_text(json.dumps(rec, indent=1))
        print(rec, flush=True)


if __name__ == '__main__':
    main()
