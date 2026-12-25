"""Why ape_needs.py finds frames no floor force explains, per move: airborne (video float), the pose alone unsupported
(standing still it would tip), or only the motion; and whether heavier smoothing (tracking jitter) changes it.
Second table: for unsupported poses, how far the centre of mass sits outside the touching points, forward/back (the
camera's plane) and sideways (depth the side view cannot see).

    .venv-control/bin/python -B control/wbc/agility/ape_needs_causes.py [MOVES_DIR]
"""
import sys, glob, numpy as np
sys.path.insert(0, 'control/wbc/agility')
import ape_needs as N
from scipy.signal import savgol_filter
import mujoco
B = N.Body('artifacts/robot/model/ape0-chimp/ape0-rigid.xml'); m, d = B.m, B.d
lim = .1 * B.mg
MOVES = sys.argv[1] if len(sys.argv) > 1 else '.cache/work/chimp/chimp-cliptime/moves'
print('move'.ljust(24), 'imposs  air  static  motion | heavy-smooth imposs | air vertical accel (g)')
for f in sorted(glob.glob(f'{MOVES}/*.npz')):
    z = np.load(f); fps = float(z['fps'][0]); q = z['qpos']; pad = int(.25 * fps)
    v, a = N.smooth(q, z['qvel'], fps)
    vh = savgol_filter(z['qvel'], int(.2 * fps) | 1, 3, axis=0); ah = np.gradient(vh, 1 / fps, axis=0)
    c = dict(n=0, imp=0, air=0, static=0, motion=0, heavy=0); az = []
    for t in range(pad, len(q) - pad, 4):
        c['n'] += 1
        _, p = B.frame(q[t], v[t], a[t])
        air = len(B.contacts()) == 0
        _, ph = B.frame(q[t], vh[t], ah[t]); c['heavy'] += ph > lim
        if p <= lim: continue
        c['imp'] += 1
        if air:
            c['air'] += 1; az.append(a[t, 2] / 9.81); continue
        _, ps = B.frame(q[t], 0 * v[t], 0 * a[t])
        c['static' if ps > lim else 'motion'] += 1
    n = c['n']
    pc = lambda k: f"{c[k] / n:6.0%}"
    print(f.split('chimp-')[-1][:-4].ljust(24), pc('imp'), pc('air'), pc('static'), pc('motion'), '|', pc('heavy'), '|',
          f"{np.median(az):+.2f}" if az else '  -')


def outside(c, pts):
    """distance (x, y) the CoM lies outside the support region's bounding box, per axis"""
    lo, hi = pts.min(0), pts.max(0)
    return np.maximum(0, np.maximum(lo - c, c - hi))
print('move'.ljust(24), 'static  CoM-off fwd/back  CoM-off sideways  (median cm, of static frames) one-body-touch')
tot = []
for f in sorted(glob.glob(f'{MOVES}/*.npz')):
    z = np.load(f); fps = float(z['fps'][0]); q = z['qpos']; pad = int(.25 * fps)
    ox, oy, one, n = [], [], 0, 0
    for t in range(pad, len(q) - pad, 4):
        _, ps = B.frame(q[t], 0 * z['qvel'][t], 0 * z['qvel'][t])
        cs = B.contacts()
        if not cs or ps <= lim: continue
        n += 1
        pts = np.array([x[:2] for x, _ in cs]); com = d.subtree_com[1][:2]
        o = outside(com, pts); ox.append(o[0]); oy.append(o[1])
        one += len({b for _, b in cs}) == 1
    if n: tot.append((ox, oy))
    print(f.split('chimp-')[-1][:-4].ljust(24), f"{n:5d}", f"{100*np.median(ox):10.1f}", f"{100*np.median(oy):16.1f}", f"{one/max(n,1):18.0%}")
ox = np.concatenate([t[0] for t in tot]); oy = np.concatenate([t[1] for t in tot])
print('all: fwd/back only', f"{np.mean((ox>.005)&(oy<=.005)):.0%}", 'sideways only', f"{np.mean((oy>.005)&(ox<=.005)):.0%}",
      'both', f"{np.mean((ox>.005)&(oy>.005)):.0%}", 'neither (inside box)', f"{np.mean((ox<=.005)&(oy<=.005)):.0%}")
