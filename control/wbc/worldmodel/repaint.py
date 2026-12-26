"""Repaint a plain 3D ape with Wan 2.1 VACE 14B, one job after another while the model stays loaded.

    python -u repaint.py --jobs jobs --data data --out out --budget-s 9000        (on the rented GPU)

Every jobs/NAME.json is painted to out/NAME.mp4 as soon as it appears; a file jobs/stop ends the run. Its fields override JOB. The
guide places the limbs and is let go below a noise level, then text and reference alone paint the surface. A guide is data/GUIDE.npy from
plain_ape.py, ape_scene.py or guides.py: grey depth (near = bright, 127 = paint freely) or a film layout in colours. The reference is the
animal cut out on white.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

MODEL, REV = 'Wan-AI/Wan2.1-VACE-14B-diffusers', 'db79b90c60bb'
PROMPT = ('Real wildlife documentary footage, filmed with a long telephoto lens that follows the animal. An adult chimpanzee walks on its knuckles, '
          'fingers curled under, from right to left across a sunny grass clearing at the edge of a forest. Its coat is matte, dense and evenly black '
          'from the shoulders to the rump; the brown wrinkled face, ears, hands and feet are bare. Knuckles and soles press into short '
          'grass with a few dry leaves. Bushes and tree trunks behind are softly out of focus and pass by as it walks. Soft natural daylight, muted '
          'true-to-life colours, low contrast.')
NEGATIVE = ('oversaturated, vivid colours, high contrast, overexposed, glossy fur, wet fur, white rump, pale patch, bare buttocks, cartoon, CGI, 3D render, '
            'plastic, toy, hairless, human, clothes, text, subtitles, watermark, blurry, low quality, sharpening halos, open flat hands, extra limbs, '
            'missing limbs, fused limbs, deformed, static background, still picture')
JOB = dict(guide='chimp_natural', reference='chimp', prompt=PROMPT, negative=NEGATIVE, release=750, scale=1., guidance=5., shift=16., steps=30,
           frames=81, first=0, width=832, height=480, seed=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ('jobs', 'data', 'out'):
        ap.add_argument('--' + k, type=Path, required=True)
    ap.add_argument('--budget-s', type=float, required=True)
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
    if torch.cuda.get_device_properties(0).total_memory > 60e9:  # everything loaded peaks at 56 GB
        pipe.to('cuda')
    else:
        pipe.enable_model_cpu_offload()
    print('loaded', round(time.time() - t0), 's', flush=True)
    forward, state, dev = pipe.transformer.forward, {}, torch.device('cuda')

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
        video, mask, refs = pipe.preprocess_conditions(grey, white, [reference], 1, h, w, n, torch.float32, dev)
        return torch.cat([pipe.prepare_video_latents(video, mask, refs, None, dev), pipe.prepare_masks(mask, refs, None)], 1)

    pipe.transformer.forward = guided

    def paint(name, j):
        n, h, w = j['frames'], j['height'], j['width']
        video = mask = None
        if j['guide']:
            frames = np.load(a.data / f"{j['guide']}.npy", mmap_mode='r')[j['first']:j['first'] + n]
            video, mask = [Image.fromarray(np.array(f)).convert('RGB').resize((w, h), Image.LANCZOS) for f in frames], [Image.new('L', (w, h), 255)] * n
        look = Image.open(a.data / f"{j['reference']}.png").convert('RGB') if j['reference'] else None
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=j['shift'])  # the maker's default is 16
        t = time.time()
        state.update(release=j['release'] if video else 1e9, free=free(n, h, w, look) if look else None)
        out = pipe(prompt=j['prompt'], negative_prompt=j['negative'], video=video, mask=mask, reference_images=[look] if look else None,
                   conditioning_scale=j['scale'], height=h, width=w, num_frames=n, num_inference_steps=j['steps'], guidance_scale=j['guidance'],
                   generator=torch.Generator().manual_seed(j['seed'])).frames[0]
        Image.fromarray((out[0] * 255).round().astype('uint8')).save(a.out / f'{name}.png')
        if n > 1:
            export_to_video(out, str(a.out / f'{name}.mp4'), fps=16)
        (a.out / f'{name}.json').write_text(json.dumps(dict(j, model=MODEL, revision=REV, seconds=round(time.time() - t)), indent=1))
        print('done', name, round(time.time() - t), 's', flush=True)

    seen = set()
    while time.time() - t0 < a.budget_s and not (a.jobs / 'stop').exists():
        new = [p for p in sorted(a.jobs.glob('*.json')) if p.name not in seen]
        if not new:
            time.sleep(2)
            continue
        seen.add(new[0].name)
        try:
            paint(new[0].stem, dict(JOB, **json.loads(new[0].read_text())))
        except Exception:
            traceback.print_exc()


if __name__ == '__main__':
    main()
