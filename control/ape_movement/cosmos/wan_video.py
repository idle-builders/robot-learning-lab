"""The clips of baseline.py from Wan2.2-TI2V-5B (Apache 2.0), untrained: same moves, first pictures, size, length and frame rate as Cosmos 3 Edge, and one clip at the size it was made for (1280 x 704).

GPU only (launch.py's job small-wan-videos). Settings from the model card: 50 steps, guidance 5, its own scheduler and negative words. The words are baseline.py's, as prose instead of Cosmos's structured form.
"""
import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from PIL import Image

from baseline import FPS, FRAMES, MOVES

MODEL = ('Wan-AI/Wan2.2-TI2V-5B-Diffusers', 'b8fff7315c768468a5333511427288870b2e9635')
NEGATIVE = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'


def words(mv):
    act, change = MOVES[mv]
    return (f'Realistic wildlife documentary footage. A young chimpanzee with black fur, a bare pinkish-brown face, large ears, long arms and short legs {act}. {change} '
            'A flat meadow with short grass and a line of trees behind it, bright natural daylight, a soft contact shadow under the animal. Static camera at the height of the animal, side view, '
            'the whole animal stays in the picture from head to feet. Real-time footage, no slow motion, no cuts.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='+', required=True, metavar='MOVE:START[:HxW]')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--budget-s', type=float, required=True)
    a = ap.parse_args()
    began, slowest = time.time(), 0
    a.out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL[0], revision=MODEL[1], subfolder='vae', torch_dtype=torch.float32)
    text = WanPipeline.from_pretrained(MODEL[0], revision=MODEL[1], vae=vae, torch_dtype=torch.bfloat16)
    image = WanImageToVideoPipeline(tokenizer=text.tokenizer, text_encoder=text.text_encoder, vae=vae, scheduler=text.scheduler, transformer=text.transformer, expand_timesteps=text.config.expand_timesteps)
    said = {}
    text.text_encoder.to('cuda')  # words first, then the text reader leaves the card for good
    with torch.no_grad():
        for mv in {x.split(':')[0] for x in a.only}:
            said[mv] = [x.cpu() for x in text.encode_prompt(words(mv), NEGATIVE, device='cuda')]
    text.text_encoder.to('cpu')
    text.text_encoder = image.text_encoder = None
    torch.cuda.empty_cache()
    text.transformer.to('cuda')
    vae.to('cuda')
    vae.enable_tiling()
    rep = dict(model=MODEL, gpu=torch.cuda.get_device_name(0), steps=a.steps, load_s=round(time.time() - began), clips=[])
    print({k: rep[k] for k in ('gpu', 'load_s')}, flush=True)
    for job in a.only:
        mv, kind, *size = job.split(':')
        h, w = map(int, size[0].split('x')) if size else (480, 832)
        if time.time() - began + 1.2 * slowest * (h * w / (480 * 832)) ** 1.5 > a.budget_s:
            print('no time left for', job, flush=True)
            continue
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        kw = dict(prompt_embeds=said[mv][0].to('cuda'), negative_prompt_embeds=said[mv][1].to('cuda'), height=h, width=w, num_frames=FRAMES, num_inference_steps=a.steps, guidance_scale=5., output_type='np',
                  generator=torch.Generator('cuda').manual_seed(0))
        if kind == 'image':
            out = image(image=Image.open(a.data / f'{mv}.png').convert('RGB').resize((w, h), Image.LANCZOS), **kw).frames[0]
        else:
            out = text(**kw).frames[0]
        v = (np.asarray(out).clip(0, 1) * 255).round().astype(np.uint8)
        iio.imwrite(a.out / f'{mv}-{kind}{"-" + size[0] if size else ""}.mp4', v, fps=FPS, codec='libx264', quality=8, macro_block_size=8)
        if not size:
            slowest = max(slowest, time.time() - t)
        rep['clips'].append(dict(clip=job, seconds=round(time.time() - t), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)))
        print(rep['clips'][-1], flush=True)
        (a.out / 'report.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
