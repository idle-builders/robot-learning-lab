"""Joints that ape_pose.py finds in a clip against the exact ones it was painted over.

    .venv-pose/bin/python control/wbc/worldmodel/ape_pose_check.py --truth DIR/truth.npz --plain PLAIN.npz --painted A.npz ...

Errors in % of the shoulder-to-hip distance. The finder mixes up left and right, so each pair of limbs takes the better of the two assignments. On the plain
ape the error is the finder's own; `shift` is the painted clip minus the plain one, joint by joint, so that own error drops out: + is up / towards the head.
"""
import argparse
from pathlib import Path

import numpy as np

SAME = dict(shoulder='shoulder', elbow='elbow', wrist='wrist', knee='knee', ankle='ankle')


def compare(truth, found, skip):
    t, z = np.load(truth), np.load(found)
    J, N = list(t['joints']), list(z['names'])
    n = min(len(t['px']), len(z['px']))
    P, Q = t['px'][:n], z['px'][:n] * (t['mask'].shape[2] / (t['mask'].shape[2] * max(1, round(np.nanmax(z['px'][..., 0]) / t['mask'].shape[2]))))
    p, q = (lambda j: P[:, J.index(j)]), (lambda j: Q[:, N.index(j)])
    body = np.linalg.norm((p('l_shoulder') + p('r_shoulder') - p('l_hip') - p('r_hip')) / 2, axis=1).mean()
    out = {'hip': q('hip') - (p('l_hip') + p('r_hip')) / 2, 'neck': q('neck') - p('neck')}
    for group in (('shoulder', 'elbow', 'wrist'), ('knee', 'ankle')):
        cost = [sum(np.linalg.norm(q(a + g) - p(b + g), axis=1) for g in group for a, b in pair) for pair in ((('l_', 'l_'), ('r_', 'r_')), (('l_', 'r_'), ('r_', 'l_')))]
        swap = (cost[1] < cost[0])[:, None]
        for g in group:
            for b, o in (('l_', 'r_'), ('r_', 'l_')):
                out[b + g] = np.where(swap, q(o + g), q(b + g)) - p(b + g)
    return {k: v[skip:] / body * 100 for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--truth', type=Path, required=True)
    ap.add_argument('--plain', type=Path, required=True)
    ap.add_argument('--painted', type=Path, nargs='+', required=True)
    ap.add_argument('--skip', type=int, default=8, help='first frames, in which the picture still turns into our ape')
    a = ap.parse_args()
    base = compare(a.truth, a.plain, a.skip)
    med = lambda e, ks: np.median([np.median(np.linalg.norm(e[k], axis=1)) for k in ks])
    limbs = [k for k in base if k[:2] in ('l_', 'r_')]
    print(f'{a.plain.stem:18} all {med(base, base):4.1f}   ' + '  '.join(f'{g} {np.median(np.concatenate([np.linalg.norm(base[k], axis=1) for k in base if k.endswith(g)])):4.1f}' for g in ('neck', 'hip', *SAME)))
    for f in a.painted:
        e = compare(a.truth, f, a.skip)
        far = np.mean([np.linalg.norm(e[k], axis=1) > 25 for k in limbs])
        print(f'{f.stem:18} all {med(e, e):4.1f}   ' + '  '.join(f'{g} {np.median(np.concatenate([np.linalg.norm(e[k], axis=1) for k in e if k.endswith(g)])):4.1f}' for g in ('neck', 'hip', *SAME)) + f'   limb joints off by over 25 %: {far:.0%}')
        d = {g: np.median(np.concatenate([e[k] - base[k] for k in e if k.endswith(g)]), 0) for g in ('neck', 'shoulder', 'hip', 'elbow', 'knee', 'wrist', 'ankle')}
        print(' ' * 19 + 'shift up/forward: ' + '  '.join(f'{g} {-v[1]:+.0f}/{-v[0]:+.0f}' for g, v in d.items()))


if __name__ == '__main__':
    main()
