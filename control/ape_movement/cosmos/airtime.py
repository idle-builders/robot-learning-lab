"""Is a filmed jump possible under gravity? The chimp's centre of mass from the tracked joints, against a chimp-sized
body thrown to the same height in MuJoCo (gravity 9.81, air drag, no ground).

Centre of mass: tracked joints weighed with Schoonaert et al. 2007's immature chimpanzee segment masses (PMC2375742,
Table 2). Take-off and landing frames are read off the video by eye. The one assumption is the animal's size, so every
size from a 1-year-old to an adult is run (leg = thigh + shank from the paper's stature lines).

    .venv-control/bin/python -B control/ape_movement/cosmos/airtime.py TRACK.npz --flights 39:57 84:102 [--video IN OUT]
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'wbc/agility'))
import ape_retarget as R  # noqa: E402

MASS = dict(trunk=55.76, head=6.63, upper=3.51, fore=2.66, hand=1.59, thigh=6.29, shank=2.92, foot=1.84)  # % of body
SIZES = {'1 year': (.0459 * 1 + .5824, 3.6), '5 years': (.0459 * 5 + .5824, 19.7), 'adult': (1.12, 51.)}  # stature m, kg


def centre(d, key):
    """Centre-of-mass track (T, 2), px, y up, from one tracker's joints; leg length in px."""
    ix = R.H if key == 'rtm' else R.A
    J = lambda n: d[key + '_kp'][:, ix[n]] * [1, -1]
    hand, foot = ('wrist', 'ankle') if key == 'rtm' else ('front_paw', 'back_paw')
    mid = lambda a, b: .5 * (J(a) + J(b))
    parts = [(MASS['trunk'], .25 * (J('l_shoulder') + J('r_shoulder') + J('l_hip') + J('r_hip'))),
             (MASS['head'], mid('l_eye', 'r_eye'))]
    for s in 'lr':
        parts += [(MASS['upper'], mid(f'{s}_shoulder', f'{s}_elbow')), (MASS['fore'], mid(f'{s}_elbow', f'{s}_{hand}')),
                  (MASS['hand'], J(f'{s}_{hand}')), (MASS['thigh'], mid(f'{s}_hip', f'{s}_knee')),
                  (MASS['shank'], mid(f'{s}_knee', f'{s}_{foot}')), (MASS['foot'], J(f'{s}_{foot}'))]
    c = sum(m * p for m, p in parts) / sum(m for m, _ in parts)
    leg = np.median([np.linalg.norm(J(f'{s}_hip') - J(f'{s}_knee'), axis=1) + np.linalg.norm(J(f'{s}_knee') - J(f'{s}_{foot}'), axis=1)
                     for s in 'lr'])
    return savgol_filter(c, 5, 2, axis=0), leg


def body(stature, kg):
    """A chimp-sized body of capsules with the paper's segment lengths and masses, free in space."""
    L = {k: stature * v for k, v in dict(trunk=.488, upper=.271, fore=.278, thigh=.262, shank=.250).items()}
    g = lambda n, a, b, r: (f'<geom type="capsule" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" '
                            f'size="{r * stature:.4f}" mass="{kg * MASS[n] / 100:.4f}"/>')
    x = [g('trunk', (0, 0, 0), (0, 0, L['trunk']), .1), g('head', (0, 0, L['trunk'] * 1.15), (0, 0, L['trunk'] * 1.3), .08)]
    for s in (-1, 1):
        y, z = s * .12 * stature, L['trunk']
        x += [g('upper', (0, y, z), (L['upper'], y, z), .03), g('fore', (L['upper'], y, z), (L['upper'], y, z + L['fore']), .025),
              g('hand', (L['upper'], y, z + L['fore']), (L['upper'], y, z + L['fore'] + .1), .02)]
        y *= .6
        x += [g('thigh', (0, y, 0), (0, y, -L['thigh']), .04), g('shank', (0, y, -L['thigh']), (0, y, -L['thigh'] - L['shank']), .03),
              g('foot', (0, y, -L['thigh'] - L['shank']), (.1, y, -L['thigh'] - L['shank']), .02)]
    return mujoco.MjModel.from_xml_string('<mujoco><option timestep=".0005" gravity="0 0 -9.81" density="1.2" viscosity="1.8e-5"/>'
                                          f'<worldbody><body pos="0 0 5"><freejoint/>{"".join(x)}</body></worldbody></mujoco>')


def fly(m, v0, end):
    """Throw the body up at v0; heights of its centre of mass over time until it is back at `end` relative to the start."""
    d = mujoco.MjData(m)
    d.qvel[2] = v0
    mujoco.mj_forward(m, d)
    z0, z = d.subtree_com[1][2], [0.]
    while d.time < 5 and not (z[-1] <= end and d.qvel[2] < 0):
        mujoco.mj_step(m, d)
        z.append(d.subtree_com[1][2] - z0)
    return np.array(z)


def solve(f, target, lo=.05, hi=12.):
    for _ in range(40):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return mid


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('track', type=Path)
    ap.add_argument('--flights', nargs='+', required=True, metavar='OFF:LAND')
    ap.add_argument('--video', nargs=2, type=Path)
    a = ap.parse_args()
    d = np.load(a.track)
    fps = float(d['fps'])
    draw = []
    for fl in a.flights:
        f0, f1 = map(int, fl.split(':'))
        seen = (f1 - f0) / fps
        for key, name in (('rtm', 'human tracker'), ('vit', 'animal tracker')):
            c, leg = centre(d, key)
            y = (c[f0:f1 + 1, 1] - c[f0, 1]) / leg
            print(f'frames {f0}-{f1}: {seen:.2f} s in the air; {name}: centre of mass rises {y.max():.2f} leg lengths, lands {y[-1]:+.2f}')
            for size, (st, kg) in SIZES.items():
                L = .5115 * st
                m = body(st, kg)
                v = solve(lambda v: fly(m, v, 0.).max(), y.max() * L)
                z = fly(m, v, y[-1] * L)
                t = len(z) * m.opt.timestep
                need = fly(m, solve(lambda v: len(fly(m, v, y[-1] * L)) * m.opt.timestep, seen), y[-1] * L).max()
                print(f'    {size:8s} leg {L * 100:.0f} cm: rises {y.max() * L * 100:.0f} cm -> MuJoCo {t:.2f} s in the air, video {seen / t:.1f}x as long;'
                      f' to stay up {seen:.2f} s it would have to rise {need * 100:.0f} cm')
                if key == 'vit' and size == '5 years':
                    draw.append((f0, f1, c, leg, z / L, m.opt.timestep))
    if a.video:
        import cv2
        import imageio.v3 as iio
        v = iio.imread(a.video[0]).copy()
        for i, img in enumerate(v):
            for f0, f1, c, leg, z, dt in draw:
                if f0 - 6 <= i <= f1 + 8:
                    p = c[i] if f0 <= i <= f1 else c[np.clip(i, f0, f1)]
                    x = int(c[f0, 0])
                    k = int(np.clip((i - f0) / fps / dt, 0, len(z) - 1))
                    q = c[f0, 1] + z[k] * leg
                    cv2.line(img, (x - 330, int(-c[f0, 1])), (x + 330, int(-c[f0, 1])), (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.circle(img, (int(p[0]), int(-p[1])), 15, (255, 60, 40), -1, cv2.LINE_AA)
                    cv2.circle(img, (x + 260, int(-q)), 15, (60, 160, 255), -1, cv2.LINE_AA)
                    cv2.putText(img, 'video', (int(p[0]) - 30, int(-p[1]) - 24), 0, .7, (255, 60, 40), 2, cv2.LINE_AA)
                    cv2.putText(img, 'MuJoCo' + (' (landed)' if k == len(z) - 1 and i > f0 else ''), (x + 220, int(-q) - 24), 0, .7, (60, 160, 255), 2, cv2.LINE_AA)
        iio.imwrite(a.video[1], v, fps=int(fps), codec='libx264', quality=8, macro_block_size=8)


if __name__ == '__main__':
    main()
