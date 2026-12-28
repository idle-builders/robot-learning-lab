"""Ape videos from Cosmos 3 Super Image2Video in 4 steps (64B, untrained), first the same hop asked for at several frame rates, then every movement.

    python super_fast.py --data DIR --out DIR --budget-s S      rented H200 (pod.py run); DATA holds baseline.py and the first pictures

NVIDIA trained 10-30 frames a second; 60 is a test of whether the clock can be asked for (owner, 2026-12-28). The true rate is measured afterwards with clock.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

MODEL = 'nvidia/Cosmos3-Super-Image2Video-4Step', 'a92356b72a2f252056ffa3366f4d3c93d93c06ed'

ap = argparse.ArgumentParser()
ap.add_argument('--data', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--budget-s', type=float, required=True)
ap.add_argument('--fps', type=int, default=0, help='all movements at this rate; 0: the same clip at several rates, then all at 24')
ap.add_argument('--seeds', type=int, nargs='+', default=(1, 2, 3, 4))
a = ap.parse_args()
sys.path.insert(0, str(a.data))
import baseline as B  # noqa: E402
from diffusers import Cosmos3DistilledModularPipeline  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

began = time.time()
a.out.mkdir(parents=True, exist_ok=True)
where = snapshot_download(MODEL[0], revision=MODEL[1], local_dir='super4', ignore_patterns=['images/*', '*.py', 'assets/*'])
print('weights', round(time.time() - began), 's', flush=True)
pipe = Cosmos3DistilledModularPipeline.from_pretrained(where)
for spec in pipe._component_specs.values():  # the files here, not a second download of an unpinned version
    if getattr(spec, 'pretrained_model_name_or_path', None) == MODEL[0]:
        spec.pretrained_model_name_or_path = where
pipe.load_components(torch_dtype=torch.bfloat16)
pipe.disable_safety_checker()
pipe.to('cuda')
pipe.vae.enable_tiling(tile_sample_min_height=480, tile_sample_min_width=704, tile_sample_stride_height=384, tile_sample_stride_width=576)
print('loaded', round(time.time() - began), 's', round(torch.cuda.memory_allocated() / 1e9), 'GB', flush=True)


def words(move):
    """baseline.py's caption without its meadow: words that contradict the first picture make the place change within the clip, and a gorilla into a chimpanzee."""
    p = json.loads(B.prompt(*B.MOVES[move]))
    p['background_setting'] = 'The same place as in the first picture, unchanged throughout: ground, plants and objects stay where they are'
    p['aesthetics']['color_scheme'] = 'As in the first picture'
    p['lighting']['conditions'] = 'As in the first picture, constant'
    if move == 'vertical-jump':
        p['cinematography']['framing'] += ' There is free space above it for the jump.'
    s = json.dumps(p)
    if move == 'chest-beat':  # its picture shows a gorilla
        s = s.replace('A young chimpanzee with black fur, a bare pinkish-brown face, large ears, long arms and short legs', 'A young gorilla with black fur, a black face, small ears, long arms and short legs').replace('Chimpanzee face', 'Gorilla face').replace('young chimpanzee', 'young gorilla')
    return s


jobs = [('biped-hops', 24, 121, 0), ('biped-hops', 30, 121, 0), ('biped-hops', 60, 121, 0), ('biped-hops', 12, 121, 0), ('knuckle-walk', 24, 121, 0), ('knuckle-walk', 30, 121, 0), ('knuckle-walk', 60, 121, 0)]
jobs = ([] if a.fps else jobs) + [(m, a.fps or 24, 189, s) for s in a.seeds for m in B.MOVES]
B.H, B.W = 480, 832
rep, slowest = [], 0
for move, fps, frames, seed in jobs:
    if time.time() - began + 1.3 * slowest > a.budget_s:
        print('time is up', flush=True)
        break
    t = time.time()
    B.FPS, B.FRAMES = fps, frames
    name = f'{move}-{fps}fps-{frames}f-s{seed}'
    try:
        torch.cuda.empty_cache()
        v = pipe(prompt=words(move), image=Image.open(a.data / f'{move}.png').convert('RGB').resize((832, 480), Image.LANCZOS), num_frames=frames, height=480, width=832, fps=float(fps),
                 generator=torch.Generator('cuda').manual_seed(seed), output_type='pil', output='videos')
        if isinstance(v[0], (list, tuple)):
            v = v[0]
        iio.imwrite(a.out / f'{name}.mp4', np.stack([np.asarray(q) for q in v]), fps=24, codec='libx264', quality=8, macro_block_size=8)
    except torch.cuda.OutOfMemoryError as e:
        print(name, 'card full', str(e)[:200], flush=True)
        continue
    slowest = max(slowest, time.time() - t)
    rep.append(dict(clip=name, asked_fps=fps, seconds=round(time.time() - t, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)))
    print(rep[-1], flush=True)
    (a.out / f'report-{a.fps}.json').write_text(json.dumps(dict(model=MODEL, clips=rep), indent=1))
