"""Joints of an ape in whole videos: the trained reader (reader.py, picture model) on every frame.

    .venv-pose/bin/python control/wbc/worldmodel/read_video.py pack JOB_DATA_DIR READER.pt PAINTED_DIR CLIP.mp4=TRACK.npz=SPECIES [...]      laptop: videos, steady boxes, weights, one reference pose per species
    python read_video.py read --data DIR --out DIR      GPU (launch.py's job read-video)

TRACK holds the ape's box per frame (ape_track.py). Out: per clip uv (frames, 19, 2) in pixels, xyz (frames, 19, 3) right, up, towards the camera from the hips, in shares of the species' reach.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def steady(boxes, wide=1.4):
    """Square cut per frame: centre and side follow the ape's box smoothly, so the cut itself does not jitter."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    b = boxes.astype(float)
    ok, t = np.isfinite(b).all(1) & (b[:, 2] > b[:, 0]), np.arange(len(b))
    b = np.stack([np.interp(t, t[ok], b[ok, i]) for i in range(4)], 1)
    side = gaussian_filter1d(maximum_filter1d(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]), 9), 4) * wide
    mid = gaussian_filter1d((b[:, :2] + b[:, 2:]) / 2, 2, axis=0)
    return np.c_[mid - side[:, None] / 2, side]


def pack(out, weights, painted, jobs):
    import shutil
    import reader as R
    out.mkdir(parents=True, exist_ok=True)
    D, row = R.Data(painted), {}
    train = {s: [c for c in np.flatnonzero(~D.painted['test']) if D.painted['species'][c] == s and D.painted['move'][c] == 'knuckle_walk'][0] for s in ('chimp', 'bonobo', 'gorilla')}
    for c, F in D.clip():
        for s, k in train.items():
            if k == c:
                row[f'ref_{s}_picture'], row[f'ref_{s}_xyz'] = F[48], D.painted['xyz'][c, 48]
    for j in jobs:
        clip, track, species = j.split('=')
        n = Path(clip).stem
        shutil.copyfile(clip, out / f'{n}.mp4')
        row[f'box_{n}'], row[f'ape_{n}'] = steady(np.load(track)['boxes']), species
    np.savez_compressed(out / 'clips.npz', **row)
    shutil.copyfile(weights, out / 'reader-dino.pt')
    print(len(jobs), 'clips', round(sum(p.stat().st_size for p in out.iterdir()) / 1e6), 'MB')


def read(data, out):
    import torch
    import reader as R
    began = time.time()
    out.mkdir(parents=True, exist_ok=True)
    code = Path('MocapAnything')
    if not code.exists():
        subprocess.run(['git', 'clone', '-q', R.CODE[0], str(code)], check=True)
        subprocess.run(['git', '-C', str(code), 'checkout', '-q', R.CODE[1]], check=True)
    sys.path.insert(0, str(code.resolve()))
    s = {k: v.float() if v.is_floating_point() else v for k, v in torch.load(data / 'reader-dino.pt', map_location='cpu', weights_only=True).items()}
    net = R.Reader({k[4:]: v for k, v in s.items() if k.startswith('net.')}, R.skeleton())
    print(net.load_state_dict(s), flush=True)
    net, eye, z, keep = net.to('cuda').eval(), R.Dino(), np.load(data / 'clips.npz'), {}
    ref = {a: (torch.tensor(z[f'ref_{a}_xyz'], device='cuda').float(), eye.look(np.stack([z[f'ref_{a}_picture']]))[0]) for a in ('chimp', 'bonobo', 'gorilla')}
    for name in sorted(k[4:] for k in z.files if k.startswith('box_')):
        cap, F = cv2.VideoCapture(str(data / f'{name}.mp4')), []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            F.append(im[..., ::-1].copy())
        B, UV, X = z[f'box_{name}'], [], []
        rx, ri = ref[str(z[f'ape_{name}'])]
        n = min(len(F), len(B))
        for k in range(0, n, 16):
            P = []
            for t in range(k, min(k + 16, n)):
                x, y, w = B[t]
                M = np.array([[512 / w, 0, -x * 512 / w], [0, 512 / w, -y * 512 / w]])
                P += [cv2.warpAffine(F[min(max(t + d, 0), n - 1)], M, (512, 512), flags=cv2.INTER_AREA if w > 512 else cv2.INTER_LINEAR) for d in (-8, -4, 0, 4, 8)]
            f = torch.cat([eye.look(np.repeat(np.stack(P[i:i + 20]), 4, 0)) for i in range(0, len(P), 20)])  # look() takes every fourth picture
            f = f.reshape(-1, R.T, 257, eye.dim)
            with torch.no_grad():
                a, u = net(f, rx.expand(len(f), -1, -1), ri.expand(len(f), -1, -1))
            X.append(a[:, R.T // 2].cpu().numpy())
            UV.append(u[:, R.T // 2].cpu().numpy())
        UV = np.concatenate(UV)
        keep[f'{name}_uv'], keep[f'{name}_xyz'] = UV * B[:n, None, 2:] + B[:n, None, :2], np.concatenate(X)
        print(name, n, 'frames', round(time.time() - began), 's', flush=True)
        np.savez_compressed(out / 'joints.npz', names=R.NAMES, **keep)


if __name__ == '__main__':
    if sys.argv[1] == 'pack':
        pack(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('what')
        ap.add_argument('--data', type=Path, required=True)
        ap.add_argument('--out', type=Path, required=True)
        a = ap.parse_args()
        read(a.data, a.out)
