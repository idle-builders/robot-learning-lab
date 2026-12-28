"""First pictures painted over our own plain ape, so that its pose, size and place are ours: Z-Image-Turbo with its depth add-on (both Apache 2.0).

    .venv-pose/bin/python control/ape_movement/videos/first_picture.py inputs PLAN.json DIR [CLIP ...] laptop: first frame, depth, joints and box of each clip
    python first_picture.py paint --data DIR --out DIR [--strengths .7 .8] [--seeds 1 2 3]   GPU (first launch.py's job first-pictures)
    .venv-pose/bin/python control/ape_movement/videos/first_picture.py check DIR PICTURES POSE          laptop: joints of each picture against our plain ape's, and a sheet
    .venv-pose/bin/python control/ape_movement/videos/first_picture.py choose DIR PICTURES SET CLIP=k80_s2 ...  laptop: after a look at the sheets, SET/first and SET/pick for variety.py paint

Strength .8 holds the pose best; with a raised camera and no horizon (rooms) it copies the grey depth map instead, take .7 there.
PLAN.json is variety.py's. The ape's box leaves the room above it that the movement needs (variety.ROOM).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = ('Tongyi-MAI/Z-Image-Turbo', 'f332072aa78be7aecdf3ee76d5c247082da564a6')
DEPTH = ('alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1', 'Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors')
DEPTH_AT = '5155fc56d17821007d6f62ac192c09e0f0e72016'
# this model paints a "pygmy chimpanzee" as a monkey with a tail; it knows the bonobo
BONOBO = 'A bonobo (Pan paniscus), a great ape, with long slim limbs, a small round head, hair parted in the middle and pink lips, and'
SIZE = (1440, 816)  # the painter's 1920x1088 at three quarters; the depth add-on was trained up to 1536


def inputs(plan, out, clips):
    import imageio.v3 as iio
    import numpy as np
    import variety as V
    out.mkdir(parents=True, exist_ok=True)
    P = {p['clip']: p for p in json.loads(plan.read_text())}
    jobs = []
    for c in clips or P:
        p = P[c]
        h = min(.62, .86 / (1 + V.ROOM.get(p['move'], .05)))
        box = [.1, .92 - h, .9, .92]
        subprocess.run([sys.executable, Path(__file__).resolve().parents[1] / 'shared/plain_ape.py', '--species', p['ape'], '--move', p['move'], '--out', out / 'plain' / c, '--frames', '1', '--format', 'ltx',
                        f'--yaw={p["yaw"]}', f'--up={p["up"]}', '--scene', p['scene'], '--fit', *map(str, box)], check=True, stdout=subprocess.DEVNULL)
        q = out / 'plain' / c / p['ape']
        iio.imwrite(out / f'{c}.png', np.load(q / 'natural.npy')[0])
        iio.imwrite(out / f'{c}_depth.png', np.load(q / 'depth.npy')[0])
        jobs.append(dict(clip=c, move=p['move'], view=p['view'], box=box, strength=.7 if p['view'] == 'high' or p['scene'] == 'room' else .8, prompt=p['look'].replace(V.FAR, '').replace(V.BODY['bonobo'][0], BONOBO)))
        print(c, p['move'], jobs[-1]['prompt'])
    (out / 'jobs.json').write_text(json.dumps(jobs, indent=1))


def check(d, pics, pose):
    """Nothing is moved or scaled: the picture has to have our joints where ours are. In % of our shoulder-to-hip distance; a joint counts where the finder reads it right on the plain ape."""
    import cv2
    import imageio.v3 as iio
    import numpy as np
    from ape_pick import joints, swaps
    from variety import boxes, find
    jobs = json.loads((d / 'jobs.json').read_text())
    names, frames, box = [], [], []
    for j in jobs:
        z = np.load(next((d / 'plain' / j['clip']).glob('*/truth.npz')))
        b = boxes(z['mask'][:1])[0]
        for p in [d / f'{j["clip"]}.png'] + sorted(pics.glob(f'{j["clip"]}_k*.png')):
            names.append(p.stem)
            frames.append(cv2.resize(iio.imread(p)[..., :3], (960, 544), interpolation=cv2.INTER_AREA))
            box.append(b)
    key = f'first-{d.parent.name}'
    iio.imwrite(pose / f'in/{key}.mp4', np.array(frames), fps=12, codec='libx264', quality=10, macro_block_size=8)
    np.save(pose / f'in/{key}.npy', np.array(box))
    find([key], pose, Path(__file__).parent)
    f = np.load(pose / f'out/{key}.npz')
    P = joints(f)[0] * (960 / f['size'][0])
    out, rows = [], []
    label = 'neck l_shoulder r_shoulder hip l_elbow r_elbow l_wrist r_wrist l_knee r_knee l_ankle r_ankle'.split()
    for j in jobs:
        z = np.load(next((d / 'plain' / j['clip']).glob('*/truth.npz')))
        J, px, X = [str(k) for k in z['joints']], z['px'][0], z['xyz'][0]
        at = lambda k, A=px: (A[J.index('l_hip')] + A[J.index('r_hip')]) / 2 if k == 'hip' else A[J.index(k)]
        T = np.array([at(k) for k in label])
        L = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('hip', 'knee'), ('knee', 'ankle')]
        scale = max(np.linalg.norm(at(f'{s}_{u}') - at(f'{s}_{v}')) / np.linalg.norm(at(f'{s}_{u}', X) - at(f'{s}_{v}', X)) for s in 'lr' for u, v in L)
        body = scale * np.linalg.norm((at('l_shoulder', X) + at('r_shoulder', X)) / 2 - at('hip', X))
        off = lambda i, to: min((np.linalg.norm(P[i][s] - to, axis=1) for s in swaps()), key=lambda e: e.sum()) / body * 100
        i0 = names.index(j['clip'])
        seen = np.array([k in ('neck', 'hip') or 'shoulder' in k or bool(z['visible'][0][J.index(k)]) for k in label]) & (off(i0, T) < 25)
        tiles = [frames[i0]]
        for i, n in enumerate(names):
            if n.startswith(j['clip'] + '_k'):
                e = off(i, P[i0])
                big = np.array([k.split('_')[-1] in ('elbow', 'knee') for k in label]) & seen
                out.append(dict(name=n, move=j['move'], mean=float(e[seen].mean()), worst=float(e[seen].max()), at=label[int(np.where(seen, e, -1).argmax())], elbow_knee=float(e[big].mean()) if big.any() else None, judged=int(seen.sum())))
                tiles.append(cv2.putText(frames[i].copy(), f'{n.split("_", 2)[-1]} {out[-1]["mean"]:.0f}%', (10, 40), 0, 1.2, (255, 255, 0), 3))
                print(f'{n:24} {j["move"]:13} mean {out[-1]["mean"]:5.1f}  worst {out[-1]["worst"]:5.1f} ({out[-1]["at"]})  judged {out[-1]["judged"]} of 12')
        rows.append(np.concatenate([cv2.resize(t, (400, 227), interpolation=cv2.INTER_AREA) for t in tiles], 1))
    wide = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wide - r.shape[1]), (0, 0))) for r in rows]
    (pics / 'check.json').write_text(json.dumps(out, indent=1))
    for i in range(0, len(rows), 4):
        iio.imwrite(pics / f'sheet{i // 4}.jpg', np.concatenate(rows[i:i + 4]))


def choose(d, pics, out, words):
    import cv2
    want = dict(w.split('=') for w in words)
    found = json.loads((pics / 'check.json').read_text())
    for k in ('first', 'pick'):
        (out / k).mkdir(parents=True, exist_ok=True)
    for j in json.loads((d / 'jobs.json').read_text()):
        c = j['clip']
        n = f'{c}_{want[c]}' if c in want else min((o for o in found if o['name'].startswith(c + '_k')), key=lambda o: o['mean'])['name']
        cv2.imwrite(str(out / f'first/{c}.png'), cv2.resize(cv2.imread(str(pics / f'{n}.png')), (1920, 1088), interpolation=cv2.INTER_LANCZOS4))
        (out / f'pick/{c}.json').write_text(json.dumps([dict(clip=n, box=j['box'], start=0.)]))
        print(n)


def visit(layer):
    home = {}
    for m in layer.modules():
        m.waits = True

    def enter(*_):
        for p in layer.parameters():
            home[p] = p.data
            p.data = p.data.to('cuda', non_blocking=True)

    def leave(*_):
        for p in layer.parameters():
            p.data = home.pop(p)
    for p in layer.parameters():
        p.data = p.data.pin_memory()
    layer.register_forward_pre_hook(enter)
    layer.register_forward_hook(leave)


def paint(a):
    import torch
    from diffusers import ZImageControlNetModel, ZImageControlNetPipeline
    from huggingface_hub import hf_hub_download
    from PIL import Image
    began = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((a.data / 'jobs.json').read_text())
    pipe = ZImageControlNetPipeline.from_pretrained(BASE[0], revision=BASE[1], torch_dtype=torch.bfloat16, controlnet=ZImageControlNetModel.from_single_file(
        hf_hub_download(*DEPTH, revision=DEPTH_AT), torch_dtype=torch.bfloat16))
    pipe.set_progress_bar_config(disable=True)
    # one after the other on the card: the text part alone is 8 GB
    pipe.text_encoder.to('cuda')
    with torch.no_grad():
        words = [pipe.encode_prompt(j['prompt'], device='cuda', do_classifier_free_guidance=False)[0] for j in jobs]
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    if torch.cuda.get_device_properties(0).total_memory < 20e9:  # a 16 GB card: 20 of the 30 layers wait in main memory and visit the card one by one
        for layer in pipe.transformer.layers[10:]:
            visit(layer)
        for part in (pipe.transformer, pipe.controlnet, pipe.vae):
            for m in part.modules():
                for k, p in list(m._parameters.items()) + list(m._buffers.items()):
                    if p is not None and not getattr(m, 'waits', False):
                        p.data = p.data.to('cuda')
        pipe.vae.enable_tiling()
        pipe.vae.tile_sample_min_size, pipe.vae.tile_latent_min_size = 512, 64
        type(pipe)._execution_device = property(lambda self: torch.device('cuda'))
        attend = torch.nn.functional.scaled_dot_product_attention

        def half(query, key, value, *rest, **kw):  # a T4 has the memory-saving attention for float16 only; in bfloat16 one call wants 2.4 GB
            return attend(query.half(), key.half(), value.half(), *rest, **kw).to(query.dtype)
        torch.nn.functional.scaled_dot_product_attention = half
    else:
        pipe.to('cuda')
    rep = dict(gpu=torch.cuda.get_device_name(0), base=BASE, depth=DEPTH, size=SIZE, load_s=round(time.time() - began), pictures=[])
    print({k: rep[k] for k in ('gpu', 'load_s')}, flush=True)
    depth = {j['clip']: Image.open(a.data / f'{j["clip"]}_depth.png').convert('RGB').resize(SIZE, Image.BICUBIC) for j in jobs}
    for seed, n in [(seed, n) for seed in a.seeds for n in range(len(a.strengths or [0]))]:  # every clip gets its first picture before any gets its second
        for j, w in zip(jobs, words):
            t, k = time.time(), a.strengths[n] if a.strengths else j['strength']
            with torch.no_grad():
                im = pipe(prompt_embeds=w, control_image=depth[j['clip']], controlnet_conditioning_scale=k, width=SIZE[0], height=SIZE[1], num_inference_steps=a.steps, guidance_scale=0.,
                          generator=torch.Generator('cuda').manual_seed(seed)).images[0]
            name = f'{j["clip"]}_k{round(k * 100)}_s{seed}'
            im.save(a.out / f'{name}.png')
            rep['pictures'].append(dict(name=name, clip=j['clip'], strength=k, seed=seed, s=round(time.time() - t, 1)))
            rep['peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            print(rep['pictures'][-1], rep['peak_gb'], flush=True)
            (a.out / 'report.json').write_text(json.dumps(rep, indent=1))


def main():
    if sys.argv[1] == 'inputs':
        return inputs(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    if sys.argv[1] == 'choose':
        return choose(*map(Path, sys.argv[2:5]), sys.argv[5:])
    if sys.argv[1] == 'check':
        return check(*map(Path, sys.argv[2:5]))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('what', choices=('paint',))
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--strengths', type=float, nargs='+', help='instead of the one in jobs.json')
    ap.add_argument('--seeds', type=int, nargs='+', default=(1, 2, 3))
    ap.add_argument('--steps', type=int, default=8)
    paint(ap.parse_args())


if __name__ == '__main__':
    main()
