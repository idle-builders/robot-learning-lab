"""One joint layout for all sources of ape clips: our painted ones (exact, 3D), DeepWild and ChimpACT (marked by hand, 2D).

17 points: the 13 every source has (or gives as the middle of two marks) and 4 that only ours have. A source that lacks a point says so with NaN: it then teaches nothing there.
    .venv-pose/bin/python control/ape_movement/training_data/layout.py OUT.png artifacts/ape-movement/painted-clips/set2/painted DEEPWILD_DIR CHIMPACT_DIR    the same skeleton drawn on frames of all three
"""
import sys
from pathlib import Path

import numpy as np

SIDES = ('l', 'r')
CORE = ['face', 'neck', 'hips'] + [f'{s}_{j}' for s in SIDES for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle')]
OURS = [f'{s}_{j}' for s in SIDES for j in ('hand', 'toe')]
NAMES = CORE + OURS
# point: marks whose middle it is. `face` is where the eyes sit: the head joint of ours lies inside the skull a little behind
long = lambda j: {f'{s}_{j}': [f'{w}_{j}'] for s, w in zip(SIDES, ('left', 'right'))}
same = lambda j: {f'{s}_{j}': [f'{s}_{j}'] for s in SIDES}
SOURCE = dict(
    painted=dict(face=['head'], neck=['neck'], hips=['l_hip', 'r_hip'], **{k: v for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle', 'hand', 'toe') for k, v in same(j).items()}),
    deepwild=dict(face=['left_eye', 'right_eye'], neck=['lower_neck'], hips=['left_hip', 'right_hip'], **{k: v for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle') for k, v in long(j).items()}),
    chimpact=dict(face=['l_eye', 'r_eye'], neck=['neck'], hips=['hip'], **{k: v for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle') for k, v in same(j).items()}))
BONES = [('face', 'neck'), ('neck', 'hips')] + [(a if a in ('neck', 'hips') else f'{s}_{a}', f'{s}_{b}') for s in SIDES for a, b in
                                                 (('neck', 'shoulder'), ('shoulder', 'elbow'), ('elbow', 'wrist'), ('wrist', 'hand'), ('hips', 'knee'), ('knee', 'ankle'), ('ankle', 'toe'))]


def common(points, names, source):
    """(..., joints, 2 or 3) of a source in the order of NAMES. A middle needs all its marks, except the face: one eye will do."""
    names = [str(n) for n in names]
    out = np.full((*points.shape[:-2], len(NAMES), points.shape[-1]), np.nan)
    for k, of in SOURCE[source].items():
        p = points[..., [names.index(n) for n in of], :]
        if k == 'face' and len(of) == 2:
            p = np.where(np.isnan(p), p[..., ::-1, :], p)
        out[..., NAMES.index(k), :] = p.mean(-2)
    return out


def main():
    import cv2
    import imageio.v3 as iio
    out, painted, deep, act = map(Path, sys.argv[1:])
    rows, side = [], 330

    def tile(im, p, text):
        ok = np.isfinite(p[:, 0])
        a, b = p[ok].min(0), p[ok].max(0)
        s = 1.35 * (b - a).max()
        o, f = (a + b) / 2 - s / 2, side / s
        im = cv2.warpAffine(im, np.array([[f, 0, -o[0] * f], [0, f, -o[1] * f]]), (side, side))
        p = (p - o) * f
        for u, v in BONES:
            i, j = NAMES.index(u), NAMES.index(v)
            if ok[i] and ok[j]:
                col = (255, 255, 255) if v[1] != '_' else (255, 170, 0) if v[0] == 'l' else (0, 200, 255)
                cv2.line(im, *[tuple(int(x) for x in p[k]) for k in (i, j)], col, 3, cv2.LINE_AA)
        for k in np.flatnonzero(ok):
            cv2.circle(im, tuple(int(x) for x in p[k]), 4, (255, 60, 60), -1, cv2.LINE_AA)
        return cv2.putText(im, text, (6, 20), 0, .55, (255, 255, 0), 1, cv2.LINE_AA)
    row = []
    # The original sheet also used m14_chimp, which was not retained.
    for c, t in (('m02_chimp', 40), ('m12_bonobo', 50), ('m26_gorilla', 34), ('m28_bonobo', 30), ('m30_bonobo', 80), ('w04_chimp', 60)):
        z = np.load(painted / f'{c}.npz')
        im = iio.imread(painted / f'{c}.mp4')[t]
        row.append(tile(im, common(z['px'][t], z['joints'], 'painted') * im.shape[1] / z['mask'].shape[2], 'painted ' + c[4:]))
    rows.append(row)
    for d, n, src in ((deep, 'marked', 'deepwild'), (act, 'chimpact', 'chimpact')):
        z = np.load(d / f'out/{n}.npz')
        V, P = iio.imread(d / f'out/{n}.mp4'), common(z['px'], z['names'], src)
        full = np.flatnonzero(np.isfinite(P[:, :len(CORE), 0]).sum(1) >= (10 if src == 'deepwild' else 13))
        rows.append([tile(V[i].copy(), P[i], src) for i in full[np.linspace(0, len(full) - 1, 6).astype(int)]])
        print(src, 'share of apes with each point:', {k: round(float(np.isfinite(P[:, i, 0]).mean()), 2) for i, k in enumerate(CORE)})
    iio.imwrite(out, np.concatenate([np.concatenate(r, 1) for r in rows]))


if __name__ == '__main__':
    main()
