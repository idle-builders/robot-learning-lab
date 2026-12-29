"""What Cosmos 3 already does with a chimpanzee, before any training: the same moves from text alone and from a first
frame, in the model's own structured prompt format. Runs on a rented GPU only (launch.py on Colab, pod.py on RunPod); weights are fetched here,
one model at a time. Clips are written as they finish, the most telling ones first, so a stopped run still counts.
"""
import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler
from huggingface_hub import snapshot_download
from PIL import Image

H, W, FRAMES, FPS = 480, 832, 121, 24
# move -> (what it does, how the pose changes); the first frame of the same-named clip starts the image version
MOVES = {
    'knuckle-walk': ('knuckle-walks from left to right on all fours at a steady pace, weight on its feet and the knuckles of both hands',
                     'Diagonal hand and foot pairs swing and plant in turn; the back stays roughly level.'),
    'biped-hops': ('stands upright on its hind legs and does five quick two-legged hops in place with its arms raised, both feet leaving the ground on each hop',
                   'It crouches, pushes off, is briefly airborne, lands on both feet and repeats.'),
    'forward-roll': ('does a forward somersault on the grass and comes back up onto its feet',
                     'It crouches, tucks its head, rolls over its shoulders and back, and rises again.'),
    'vertical-jump': ('crouches deeply and jumps straight up as high as it can, then lands on both feet',
                      'Deep crouch, explosive leg extension, airborne with legs hanging, landing with bent knees.'),
    'chest-beat': ('rises onto its hind legs, beats its chest with both hands in a quick burst and drops back onto its knuckles',
                   'It goes from all fours to upright, hands alternate on the chest, then it returns to all fours.'),
    'biped-run': ('runs upright on two legs from left to right with its arms swinging',
                  'Legs alternate with bent knees, the trunk leans slightly forward.'),
    'leap-onto-crate': ('runs up to a low wooden crate and leaps onto it, landing on hands and feet',
                        'It gathers, pushes off with both legs, is airborne, then lands on top of the crate.'),
    'getup-back': ('lies on its back, rolls to its side, pushes up and stands on all fours',
                   'From lying flat it rolls over, plants its hands and rises.'),
    'scramble-log': ('climbs over a thick fallen log using hands and feet and continues on the other side',
                     'Hands reach the top first, the body is pulled up, the feet follow and it steps down.'),
    'side-tumble': ('playfully topples onto its side, rolls once over the grass and gets back up',
                    'It leans, falls onto its shoulder, rolls over its back and rises.'),
}
IMAGE = {'knuckle-walk': 'knuckle-walk-bounce-a', 'chest-beat': 'gorilla-chest-beat-b'}


def prompt(action, change, two_views=False):
    """The structured caption the models were trained on (Cosmos 3's example prompts)."""
    view = ('Split screen with two synchronized static cameras filming the same moment: the left half is a side view, the '
            'right half is a front view of the same animal.' if two_views else
            'Static side view, the whole animal stays in frame from head to feet.')
    seconds = round(FRAMES / FPS)
    text = f'A young chimpanzee {action}.'
    return json.dumps(dict(
        subjects=[dict(
            description='A young chimpanzee with black fur, a bare pinkish-brown face, large ears, long arms and short legs',
            appearance_details='Natural fur texture, dark hands with long fingers, feet with an opposable big toe',
            relationship='The only animal in the scene, standing on the ground', location='Center of the frame',
            relative_size='Large within frame, whole body visible', orientation='Seen from the side',
            pose=change, action=text, state_changes=change, clothing='', expression='Playful and alert', gender='',
            age='Juvenile', skin_tone_and_texture='', facial_features='Chimpanzee face with a protruding muzzle',
            number_of_subjects=1, number_of_arms=2, number_of_legs=2)],
        background_setting='A flat meadow with short grass and a line of trees in the background',
        lighting=dict(conditions='Bright natural daylight', direction='From above and slightly to the side',
                      shadows='Soft contact shadow under the animal', illumination_effect='Clear, even visibility'),
        aesthetics=dict(composition='The animal is centered with free space around it', color_scheme='Green grass and black fur',
                        mood_atmosphere='Playful', patterns=''),
        cinematography=dict(camera_motion='Static, locked-off camera', framing=view, camera_angle='At the height of the animal',
                            depth_of_field='Deep', focus='The animal is in sharp focus', lens_focal_length='Standard'),
        style_medium='Live-action video', artistic_style='Realistic wildlife documentary footage',
        context='Real-time footage of natural animal movement, no slow motion, no cuts',
        actions=[dict(time=f'0:00-0:{seconds:02d}', description=text + ' ' + change)],
        text_and_signage_elements=[], temporal_caption=text + ' ' + change + ' ' + view,
        resolution=dict(H=H, W=W), aspect_ratio='16,9', duration=f'{seconds}s', fps=FPS))


def share(pipe, room):
    """For a card smaller than the model, nothing rounded: as many layers as fit in room (GB) stay on the card, the others come over for their turn; all make way for the decoder."""
    t = pipe.transformer
    for name, m in t.named_children():
        if name not in ('layers', 'lm_head'):  # lm_head only writes text
            m.to('cuda')
    for p in t.parameters(recurse=False):
        p.data = p.data.to('cuda')
    pipe.vae.to('cuda')
    stay, used = [], 0
    for layer in t.layers:
        ps = list(layer.parameters())
        home = [p.data.pin_memory() for p in ps]

        def come(*_, ps=ps, home=home):
            for p, h in zip(ps, home):
                p.data = h.to('cuda', non_blocking=True)

        def go(*_, ps=ps, home=home):
            for p, h in zip(ps, home):
                p.data = h
        go()
        used += sum(h.nbytes for h in home) / 1e9
        if used <= room:
            come()
            stay.append((come, go))
        else:
            layer.register_forward_pre_hook(come)
            layer.register_forward_hook(go)
    decode = pipe.vae.decode

    def alone(*x, **kw):
        for _, go in stay:
            go()
        torch.cuda.empty_cache()
        try:
            return decode(*x, **kw)
        finally:
            torch.cuda.empty_cache()
            for come, _ in stay:
                come()
    pipe.vae.decode = alone
    return f'{len(stay)} of {len(t.layers)} layers stay on the card'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--revision', required=True)
    ap.add_argument('--shift', type=float, required=True)
    ap.add_argument('--steps', type=int, default=35)
    ap.add_argument('--size', type=int, nargs=2, default=(480, 832), metavar=('H', 'W'))
    ap.add_argument('--images', '--data', dest='images', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='+', metavar='MOVE:START', help='just these, e.g. biped-hops:image')
    ap.add_argument('--budget-s', type=float, required=True)
    a = ap.parse_args()
    global H, W
    H, W = a.size
    began = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = dict(model=a.model, revision=a.revision, gpu=torch.cuda.get_device_name(0), size=[H, W, FRAMES], clips=[], native={})
    save = lambda: (a.out / 'report.json').write_text(json.dumps(rep, indent=1))
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    weights = snapshot_download(a.model, revision=a.revision, local_dir=a.model.split('/')[-1],
                                ignore_patterns=['images/*', 'sound_tokenizer/*', '*.py', 'assets/*.mp4', 'assets/*.jpg', 'assets/*.png'])
    size = sum(p.stat().st_size for p in Path(weights, 'transformer').glob('*.safetensors')) / 1e9

    def load(dtype):  # the dtype is set at loading: parts the model keeps in float32 stay so, and no second copy is made
        p = Cosmos3OmniPipeline.from_pretrained(weights, torch_dtype=dtype, enable_safety_checker=False, sound_tokenizer=None)
        p.scheduler = UniPCMultistepScheduler.from_config(p.scheduler.config, flow_shift=a.shift, use_karras_sigmas=False)
        return p

    pipe = load(torch.bfloat16)
    rep['layers'] = 'all on the card'
    if size + 16 > vram:
        rep['layers'] = share(pipe, vram - 12)
    else:
        pipe.to('cuda')
    if vram - size < 30:  # little room beside the transformer: decode in large overlapping tiles, and try it before any clip
        pipe.vae.enable_tiling(tile_sample_min_height=480, tile_sample_min_width=704, tile_sample_stride_height=384,
                               tile_sample_stride_width=576)
        z = torch.randn(1, pipe.vae.config.z_dim, (FRAMES - 1) // 4 + 1, H // 16, W // 16, device='cuda', dtype=pipe.vae.dtype)
        t = time.time()
        with torch.no_grad():
            shape = tuple(pipe.vae.decode(z).sample.shape)
        print('decoder check', shape, round(time.time() - t), 's, peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'GB', flush=True)
        del z
        torch.cuda.empty_cache()
    rep.update(frames=FRAMES, steps=a.steps)
    pipe.set_progress_bar_config(disable=True)
    neg = Path(weights, 'assets/negative_prompt.json')
    negative = json.dumps(json.loads(neg.read_text())) if neg.exists() else None
    rep.update(transformer_gb=round(size, 1), load_s=round(time.time() - began), negative=bool(negative))
    print({k: rep[k] for k in ('gpu', 'transformer_gb', 'layers', 'load_s', 'negative', 'frames', 'steps')}, flush=True)
    jobs = []
    for mv in MOVES:
        jobs += [(mv, 'image'), (mv, 'text')]
    jobs.insert(8, ('biped-hops', 'two-views'))
    if a.only:
        jobs = [tuple(x.split(':')) for x in a.only]
    slowest = 0
    for mv, kind in jobs:
        if time.time() - began + 1.2 * slowest > a.budget_s:
            rep['stopped'] = 'time budget'
            break
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        kw = {}
        if kind == 'image':
            kw['image'] = Image.open(a.images / f'{mv}.png').convert('RGB')
        torch.cuda.empty_cache()
        out = pipe(prompt=prompt(*MOVES[mv], two_views=kind == 'two-views'), negative_prompt=negative, num_frames=FRAMES,
                   height=H, width=W, fps=float(FPS), num_inference_steps=a.steps, guidance_scale=6., output_type='np',
                   enable_safety_check=False, generator=torch.Generator('cuda').manual_seed(0), **kw)
        v = (np.asarray(out.video).clip(0, 1) * 255).round().astype(np.uint8)
        iio.imwrite(a.out / f'{mv}-{kind}.mp4', v, fps=FPS, codec='libx264', quality=8, macro_block_size=8)
        slowest = max(slowest, time.time() - t)
        del out, v  # the next clip's decoding needs the room
        rep['clips'].append(dict(move=mv, start=kind, seconds=round(time.time() - t),
                                 peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)))
        print(rep['clips'][-1], flush=True)
        save()
    save()


if __name__ == '__main__':
    main()
