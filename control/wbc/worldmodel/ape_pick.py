"""The frame whose ape is built and posed most like our plain one, as a first picture for ltx.sh.

    .venv-pose/bin/python control/wbc/worldmodel/ape_pick.py --plain PLAIN.npz --truth DIR/truth.npz --fps 24 --found A.npz B.npz ...

All .npz are ape_pose.py's. Both sides come from the same finder, so its own habits cancel. Every frame is moved and scaled (not bent) onto every moment of our
stride, also mirrored; the score is the mean joint distance left over, in % of our shoulder-to-hip distance, the trunk counting double. Prints the best frame per
clip with trunk errors (+ = the picture's is higher), the moment in our stride and the ape's box for plain_ape.py --fit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

USE = 'neck shoulder shoulder hip elbow elbow wrist wrist knee knee ankle ankle'.split()
WEIGHT = np.array([2, 1, 1, 2] + [1] * 8, float)


def joints(z):
    """(frames, 12, 2) in USE order, sides sorted out later, and the lowest confidence of the big joints."""
    N, p, s = list(z['names']), z['px'], z['score']
    k = ['neck', 'l_shoulder', 'r_shoulder', 'hip'] + [f'{a}_{j}' for j in ('elbow', 'wrist', 'knee', 'ankle') for a in 'lr']
    i = [N.index(j) for j in k]
    return p[:, i].copy(), s[:, i].min(1)


def swaps():
    a = np.arange(12)
    arm, leg = a.copy(), a.copy()
    arm[[1, 2, 4, 5, 6, 7]] = [2, 1, 5, 4, 7, 6]
    leg[[8, 9, 10, 11]] = [9, 8, 11, 10]
    return [a, arm, leg, arm[leg]]


def best(P, Q):
    """Residual of picture joints P (12, 2) on all of our moments Q (m, 12, 2) after the best shift and scale."""
    w = WEIGHT / WEIGHT.sum()
    out = None
    for sw in swaps():
        p = P[sw]
        pc, qc = (p * w[:, None]).sum(0), (Q * w[None, :, None]).sum(1)
        a, b = p - pc, Q - qc[:, None]
        s = ((a[None] * b).sum(-1) * w).sum(1) / ((a**2).sum(-1) * w).sum()
        d = a[None] * s[:, None, None] - b
        n = np.linalg.norm(d, axis=-1)
        for i, j in ((4, 5), (6, 7), (8, 9), (10, 11)):  # the finder sometimes puts left and right on the same limb: the nearer of ours counts
            x = np.linalg.norm(a[[i, j]][None] * s[:, None, None] - b[:, [j, i]], axis=-1)
            n[:, [i, j]] = np.minimum(n[:, [i, j]], x)
        e = np.where(s > 0, (n * w).sum(1), np.inf)
        m = e.argmin()
        if out is None or e[m] < out[0]:
            out = e[m], m, d[m], s[m], pc, qc[m]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--plain', type=Path, required=True)
    ap.add_argument('--truth', type=Path, required=True)
    ap.add_argument('--fps', type=float, default=24)
    ap.add_argument('--found', type=Path, nargs='+', required=True)
    ap.add_argument('--room', type=float, nargs=2, default=(0, 0), metavar=('UP', 'DOWN'), help='space the movement needs above and below the first pose, in heights of the ape: what does not fit the picture adds to the score')
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    t, z = np.load(a.truth), np.load(a.plain)
    Q, _ = joints(z)
    J = list(t['joints'])
    p = lambda j: t['px'][:, J.index(j)]
    body = np.linalg.norm((p('l_shoulder') + p('r_shoulder') - p('l_hip') - p('r_hip')) / 2, axis=1).mean()
    H, W = t['mask'].shape[1:]
    rows = []
    for f in a.found:
        size = np.load(f)['size']
        P, conf = joints(np.load(f))
        r = []
        for i in range(len(P)):
            for mirror in (False, True):
                q = P[i] * [-1, 1] + [size[0], 0] if mirror else P[i]
                e, m, d, s, pc, qc = best(q, Q)
                # our outline at that moment, carried back into the picture
                y, x = np.where(t['mask'][m])
                box = (np.array([[x.min(), y.min()], [x.max(), y.max()]]) - qc) / s + pc
                x0, y0, x1, y1 = (box / size).ravel()
                out = max(0, a.room[0] * (y1 - y0) - y0) + max(0, y1 + a.room[1] * (y1 - y0) - 1)
                r.append((e / body * 100 + 100 * out, i, mirror, int(m), -d[1:3, 1].mean() / body * 100, -d[3, 1] / body * 100, float(conf[i]), (box / size).round(4).ravel().tolist()))
        rows.append((f.stem, *min(r)))
    rows.sort(key=lambda x: x[1])
    for n, e, i, mi, m, sh, hip, c, box in rows:
        print(f'{n:12} {e:5.1f} %  frame {i:3}{" mirrored" if mi else ""}  our moment {m / a.fps:.2f} s  shoulders {sh:+.0f} hips {hip:+.0f}  confidence {c:.2f}  box {box}')
    if a.json:
        a.json.write_text(json.dumps([dict(clip=n, score=e, frame=i, mirror=mi, start=m / a.fps, box=box) for n, e, i, mi, m, sh, hip, c, box in rows], indent=1))


if __name__ == '__main__':
    main()
