"""Look at painted clips with our joints drawn in: strips for judging by eye, and one video of the kept ones.

    .venv-pose/bin/python control/ape_movement/videos/clip_look.py strips DIR | video DIR OUT.mp4 [all]

DIR is a set that variety.py has checked. Strips go to DIR/eye: each clip clean above, with joints below, frames 10 to 94.
The check cannot see a third arm, a second ape or missing ground, so every kept clip is looked at here.
"""
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import imageio.v3 as iio
import numpy as np

BONES = [(a + x, a + y) for a in ('l_', 'r_') for x, y in (('shoulder', 'elbow'), ('elbow', 'wrist'), ('hip', 'knee'), ('knee', 'ankle'), ('shoulder', 'hip'))] + [
    ('neck', 'head'), ('l_shoulder', 'r_shoulder'), ('l_hip', 'r_hip')]
COLOUR = {'l': (60, 140, 255), 'r': (255, 60, 40)}


def clip(d, c):
    z = np.load(d / f'painted/{c}.npz')
    return iio.imread(d / f'painted/{c}.mp4'), z['px'] * 2, [str(j) for j in z['joints']], z['mask']


def joints(im, px, J):
    im = im.copy()
    for a, b in BONES:
        side = a[0] if a[1] == '_' and a[0] == b[0] else ''
        cv2.line(im, *[tuple(int(v) for v in px[J.index(q)]) for q in (a, b)], COLOUR.get(side, (255, 255, 0)), 5, cv2.LINE_AA)
    return im


def strips(d, P, times=(10, 24, 38, 52, 66, 80, 94), size=270):
    rows = []
    for p in P:
        F, px, J, mask = clip(d, p['clip'])
        m = np.argwhere(mask[list(times)].any(0)) * 2
        (y0, x0), (y1, x1) = m.min(0), m.max(0)
        s = min(int(max(x1 - x0, y1 - y0) * 1.15), 1080)
        X, Y = int(np.clip((x0 + x1 - s) // 2, 0, 1920 - s)), int(np.clip((y0 + y1 - s) // 2, 0, 1080 - s))
        cut = lambda im: cv2.resize(im[Y:Y + s, X:X + s], (size, size), interpolation=cv2.INTER_AREA)
        im = np.concatenate([np.concatenate([cut(f(t)) for t in times], 1) for f in (lambda t: F[t], lambda t: joints(F[t], px[t], J))])
        cv2.putText(im, f'{p["clip"]} {p["move"]} {p["view"]} {"KEEP" if p["keep"] else "drop"}', (6, 22), 0, .65, (255, 0, 255), 2)
        rows.append(im)
    (d / 'eye').mkdir(exist_ok=True)
    for i in range(0, len(rows), 3):
        iio.imwrite(d / f'eye/{i // 3:02}.jpg', np.concatenate(rows[i:i + 3]))


def video(d, P, out, every=False):
    n = 0
    with imageio.get_writer(out, fps=24, codec='libx264', quality=7, macro_block_size=8) as w:
        for p in P:
            if not (p['keep'] or every):
                continue
            F, px, J, _ = clip(d, p['clip'])
            for draw in (False, True):
                for t in range(p['first_frame'], len(F)):
                    im = cv2.resize(joints(F[t], px[t], J) if draw else F[t], (1280, 720), interpolation=cv2.INTER_AREA)
                    cv2.putText(im, f'{p["clip"].split("_")[-1].rstrip("0123456789")}: {p["move"].replace("_", " ")}{"" if p["keep"] else " (not passed)"}', (24, 44), 0, 1, (255, 255, 255), 2, cv2.LINE_AA)
                    w.append_data(im)
                    n += 1
    print(out, n, 'frames')


if __name__ == '__main__':
    d = Path(sys.argv[2])
    P = json.loads((d / 'check.json').read_text())
    strips(d, P) if sys.argv[1] == 'strips' else video(d, P, sys.argv[3], 'all' in sys.argv[4:])
