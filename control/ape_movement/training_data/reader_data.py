"""Samples for the joint reader (reader.py): short windows cut out around one ape, with its joints. One .npz per source.

    locked.sh training_data/reader_data.py deepwild DIR [T SIDE]     DIR/out/windows.npz from DeepWild's hand marks (DIR as in deepwild.py); locked in, no network
    locked.sh training_data/reader_data.py chimpact DIR [T SIDE]     the same from the ChimpACT sample
    .venv-pose/bin/python control/ape_movement/training_data/reader_data.py painted OUT.npz PAINTED_CLIPS_DIR [SIDE]     every kept painted clip whole, cut out once, exact 3D in the camera's view

Real: T frames at about 24 a second with the marked frame in the middle; px in shares of the cut, NaN where nobody marked; size = the ape's larger side in the same shares.
Painted: xyz = right, up, towards the camera, metres, from the hips' middle; the camera is recovered from the stored 3D and picture points (exact to 1e-12 px).
Pictures go one after another into a video beside the .npz (sample i has frames i * T to i * T + T - 1), so nothing has to be unpickled.
"""
import csv
import json
import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

DW = ['left_shoulder', 'right_shoulder', 'lower_neck', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'nose', 'left_ear',
      'right_ear', 'left_eye', 'right_eye']


class Out:
    def __init__(self, video):
        import imageio.v2 as imageio
        self.w, self.n, self.rows = imageio.get_writer(video, fps=24, codec='libx264', quality=None, macro_block_size=8, output_params=['-crf', '17', '-preset', 'fast', '-g', '17']), 0, defaultdict(list)

    def add(self, frames, **row):  # frames as cv2 gives them, blue first
        for f in frames:
            self.w.append_data(f[..., ::-1])
            self.n += 1
        for k, v in row.items():
            self.rows[k].append(v)

    def save(self, path, **more):
        self.w.close()
        np.savez(path, **{k: np.array(v) for k, v in self.rows.items()}, **more)
        print(path, len(next(iter(self.rows.values()))), 'samples', self.n, 'pictures', flush=True)


def cut(im, o, s, side):
    k = side / s
    return cv2.warpAffine(im, np.array([[k, 0, -o[0] * k], [0, k, -o[1] * k]]), (side, side), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def around(cap, t, T, step, last):
    """T frames around t, the clip's ends repeated."""
    want = [min(max(t + (i - T // 2) * step, 0), last) for i in range(T)]
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    got, at = {}, want[0]
    while at <= want[-1]:
        ok, im = cap.read()
        if not ok:
            break
        if at in want:
            got[at] = im
        at += 1
    if t not in got:
        return None
    near = lambda w: got[min(got, key=lambda g: abs(g - w))]
    return [near(w) for w in want]


def deepwild(T, side):
    D, out = Path('deepwild'), Out('out/windows.mp4')
    vid = {re.sub(r'\W', '', p.stem).lower(): p for p in D.iterdir() if p.suffix.lower() == '.mp4'}
    for f in sorted(D.glob('*__CollectedData*.csv')):
        c = f.name.split('__')[0]
        v = vid.get(re.sub(r'\W', '', c).lower())
        if v is None:
            continue
        R = list(csv.reader(open(f)))
        h = {r[0]: r for r in R[:4]}
        cap = cv2.VideoCapture(str(v))
        step, last = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 24.5)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        for r in R[4:]:
            g = re.search(r'(\d+)\.png', ' '.join(r[:4]))
            if not g:
                continue
            ape = {}
            for i in range(1, len(r)):
                if h['coords'][i] in ('x', 'y') and r[i]:
                    try:
                        x = float(r[i])
                    except ValueError:
                        continue
                    ape.setdefault(h['individuals'][i], np.full((18, 2), np.nan))[DW.index(h['bodyparts'][i]), 'xy'.index(h['coords'][i])] = x
            apes = {k: p for k, p in ape.items() if np.isfinite(p).all(1).sum() >= 8}
            F = around(cap, int(g.group(1)), T, step, last) if apes else None
            if F is None:
                continue
            for k, p in apes.items():
                q = p[np.isfinite(p).all(1)]
                a, b = q.min(0), q.max(0)
                s = max(1.5 * (b - a).max(), 40)
                o = (a + b) / 2 - s / 2
                out.add([cut(x, o, s, side) for x in F], px=(p - o) / s, size=(b - a).max() / s, seen=np.isfinite(p).all(1).astype(float), clip=c, frame=int(g.group(1)), ape=k)
        print(c, len(out.rows['clip']), flush=True)
    out.save('out/windows.npz', names=DW)


def chimpact(T, side):
    z, out = zipfile.ZipFile('dl/sample.zip'), Out('out/windows.mp4')
    for n in z.namelist():
        if not n.endswith('.json'):
            continue
        d = json.loads(z.read(n))
        J, c = d['categories'][0]['keypoints'], n.split('/')[-1][:-5]
        open('tmp/v.mp4', 'wb').write(z.read(n[:-5] + '.mp4'))
        cap = cv2.VideoCapture('tmp/v.mp4')
        last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        I = {i['id']: int(i['file_name'].split('/')[-1][:-4]) for i in d['images']}
        step, by = max(I[d['images'][1]['id']], 1), defaultdict(list)
        for a in d['annotations']:
            by[I[a['image_id']] // step * 10].append(a)
        for t, apes in sorted(by.items()):
            F = around(cap, t, T, 1, last)
            for a in apes:
                k = np.array(a['keypoints'], float).reshape(-1, 3)
                if F is None or (k[:, 2] > 0).sum() < 8:
                    continue
                x, y, w, hh = a['bbox']
                s = max(1.35 * max(w, hh), 40)
                o = np.array([x + w / 2, y + hh / 2]) - s / 2
                out.add([cut(q, o, s, side) for q in F], px=np.where(k[:, 2:] > 0, (k[:, :2] - o) / s, np.nan), size=max(w, hh) / s, seen=k[:, 2] / 2, clip=c, frame=t, ape=str(a.get('track_id', '')))
        print(c, len(out.rows['clip']), flush=True)
    out.save('out/windows.npz', names=J)


def camera(X, p):
    """3x4 camera of one frame from its 3D points and their places in the picture."""
    m, s, c, t = X.mean(0), X.std(), p.mean(0), p.std()
    A = []
    for (x, y, z), (u, v) in zip((X - m) / s, (p - c) / t):
        A += [[x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u], [0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v]]
    P = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
    P = np.array([[t, 0, c[0]], [0, t, c[1]], [0, 0, 1]]) @ P @ np.block([[np.eye(3) / s, -(m / s)[:, None]], [np.zeros((1, 3)), 1]])
    P /= np.linalg.norm(P[2, :3])
    return P if (X @ P[2, :3] + P[2, 3]).mean() > 0 else -P


def seen_from_camera(X, p):
    """Points as right, up, towards the camera, metres, and the distance."""
    P = camera(X, p)
    ahead = P[2, :3]
    f = np.linalg.norm(np.cross(P[0, :3], ahead))
    c = P[:2, :3] @ ahead
    w = X @ ahead + P[2, 3]
    q = (p - c) * w[:, None] / f
    assert np.abs((X @ P[:2, :3].T + P[:2, 3]) / w[:, None] - p).max() < 1e-6
    return np.c_[q[:, 0], -q[:, 1], -w]


def painted(path, repaint, side):
    import imageio.v3 as iio
    out = Out(path.with_suffix('.mp4'))
    for d in ('set', 'set2', 'set3', 'set4', 'set5'):
        for r in json.loads((Path(__file__).resolve().parents[1] / f'videos/sets/{d}/check.json').read_text()):
            if not r['keep']:
                continue
            z, F = np.load(repaint / d / f'painted/{r["clip"]}.npz'), iio.imread(repaint / d / f'painted/{r["clip"]}.mp4')
            first = r.get('first_frame', 8)
            m = np.argwhere(z['mask'][first:].any(0)) * 2.
            (y0, x0), (y1, x1) = m.min(0), m.max(0)
            s = 1.25 * max(x1 - x0, y1 - y0)
            o = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - s / 2
            J = [str(j) for j in z['joints']]
            C = np.array([seen_from_camera(z['xyz'][t].astype(float), z['px'][t].astype(float) * 2) for t in range(len(F))])
            C -= C[:, [J.index('l_hip'), J.index('r_hip')]].mean(1, keepdims=True)
            box = []
            for q in z['mask']:
                y, x = np.where(q)
                box.append(((np.array([x.min(), y.min(), x.max(), y.max()]) * 2.) - [*o, *o]) / s)
            masks = np.packbits(np.array([cut(q.astype(np.uint8), o / 2, s / 2, 128) for q in z['mask']]).astype(bool), axis=-1)
            out.add([cut(q[..., ::-1], o, s, side) for q in F], px=(z['px'] * 2. - o) / s, xyz=C, visible=z['visible'], box=np.array(box), mask=masks, first=first, clip=f'{d}/{r["clip"]}', move=r.get('move', 'knuckle_walk'), view=r['view'],
                    ape=re.search('chimp|bonobo|gorilla', r['clip'])[0])
            print(d, r['clip'], flush=True)
    out.save(path, names=J)


if __name__ == '__main__':
    what, where, *more = sys.argv[1:]
    if what == 'painted':
        painted(Path(where), Path(more[0]), int(more[1]) if len(more) > 1 else 512)
    else:
        os.chdir(where)
        T, side = (int(more[0]), int(more[1])) if more else (17, 512)
        dict(deepwild=deepwild, chimpact=chimpact)[what](T, side)
