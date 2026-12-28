"""Is an ape animation physically possible? Touch, grip, slip, balance, free fall and the forces no ground, pole or branch could give.

    .venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --prove            the checker's own proofs, first
    .venv-control/bin/python -B control/ape_movement/movements/moves_physics.py [ID ...]           clips of the page (all painted ones without an ID)
    .venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --move chimp:gallop  a movement nobody has painted yet
    .venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --owner            the last full run beside the owner's decisions

The movement comes straight from the functions of moves.py and plain_ape.py, RATE times a second, after they were shown to give the clip's stored
joints. The body weighs what the animal weighs. What has to act on it follows from how its parts move: mass x (acceleration - gravity) and the change
of its turning, summed over the parts. That is then explained by pushes of the ground (friction MU, only where a body part touches and stands still) and
by hands and feet that hold the pole or branch (any direction, up to GRIP). What stays unexplained, as a share of body weight, is the
impossible rest (method: control/wbc/agility/ape_needs.py). A turn counts as the force that gives it at leg's length.

Calculation only. Not seen: whether it looks like the species, whether muscles are strong enough, whether the painter followed. How the load is
shared between limbs is not unique; the most even sharing is reported. Writes OUT/ID.json and OUT/all.{json,md}: the whole movement from time zero, 24 rows a second;
what was used of it for the painted clip, and seen by the owner, is judged a second time under `used_pictures` (OUT/used.json).
"""
import argparse
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, QhullError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / 'shared')]
import moves as M  # noqa: E402
import plain_ape as A  # noqa: E402

DATA, SETS = ROOT / 'artifacts/ape-movement', HERE.parent / 'videos/sets'
OUT, VALUES = DATA / 'physics', HERE / 'primate_values.json'
RATE, G = 200, 9.81
OLD = ('2e0a27af8', '2b9ca43fa')  # earlier versions of the movements that painted clips were made with, from when the files lay in control/wbc/worldmodel/
# Weight, kg, and each part's share of it (one limb), with the place of its centre from the upper joint.
# chimp: 16 adult males, Schoonaert 2007 Table 2 (PMC2375742). bonobo: weight 7 males, Zihlman & Bolter 2015 (PMC4475937); shares one animal of 34 kg, Table 1
# of PMC1635523; its trunk+head and forearm+hand are split like the chimp's (assumed). gorilla: 4 males, Zihlman 2011 Tables 1 and 3
# (doi 10.1002/ar.21449); head split off and places of the centres as in the chimp (assumed).
MASS = dict(
    chimp=dict(kg=56.05, trunk=.5466, head=.0574, arm=(.0381, .521), fore=(.0278, .547), hand=.0143, thigh=(.0711, .553), shank=(.0310, .540), foot=.0157),
    bonobo=dict(kg=42.7, trunk=.545, head=.057, arm=(.0371, .437), fore=(.0254, .547), hand=.0130, thigh=(.0719, .513), shank=(.0309, .497), foot=.0207),
    gorilla=dict(kg=169.5, trunk=.600, head=.063, arm=(.0410, .521), fore=(.0281, .547), hand=.0096, thigh=(.0578, .553), shank=(.0235, .540), foot=.0114))
# greatest outward swing of the thigh, degrees: mean + 2 standard deviations of males under anaesthesia, Hammond 2014 (PMC4023689). No bonobo there. The same paper's bending
# of the hip is measured against the hip blade, which our skeleton does not have; no ranges found for knee, ankle, elbow and shoulder: angles reported, not judged.
ABDUCT = dict(chimp=70.1 + 2 * 4.4, gorilla=48.0 + 2 * 4.7)
MU = .8             # friction on the ground, as in ape_needs.py (assumed)
GRIP = dict(hand=2., foot=1.)  # body weights one hand or foot can hold in any direction (assumed: one-handed hanging and swinging is everyday, no measured limit found). From a level branch a
# hand never pushes the body down: an arm that hangs pulls.
# How hard it squeezes, body weights (assumed, no ape measured). It sets the twist one grip gives: around the pole friction x squeeze x radius, across it squeeze x half the palm's breadth (.2 hand lengths):
# for a chimp's hand 15 and 27 N m. More than that has to come from where the hands are.
SQUEEZE = dict(hand=1., foot=.5)
TOUCH = .015        # m: this near counts as touching (fur and soft skin)
AROUND = .02        # m of air between palm or sole and the pole that still counts as holding it
STILL = .20         # m/s: slower than this a hand or foot counts as planted (stride times, ground shares, brushing)
SLIDE = .50         # m/s: a part that touches and moves faster over the surface does not carry; below that it may, and the slide counts as slip
SMOOTH_S = .06      # s, as in ape_needs.py
LIMIT = dict(rest=.10, rest_time=.10,             # share of weight; share of time (docs/research/ape-movement-physics.md: under 10 % of weight in 90 % of the pictures)
             sink_limb=.03, sink_body=.05, sink_s=.10,  # m a hand or foot, another part may cut in, and for how long
             drift=.03,                           # m: a missing force of share r for T seconds carries the body r g T^2 / 2 off the course that its weight and supports give; as large as the
                                                  # error allowed for cutting in. 100 % for .08 s, 30 % for .14 s, 10 % for .25 s; a missing turn moves a point at leg's length, as the
                                                  # body's own resistance to turning lets it, two to three times as far. One stretch above it fails, however long the clip
             balance=.10, balance_s=.3, slow=.15, # standing still (balance point under .15 m/s): share of the foot's length that the point where the ground would have to push may lie outside what the
                                                  # body stands on (chimp 2.5, bonobo 2.2, gorilla 2.7 cm = 1.5 cm soft edge of hand or foot + 1 cm error of the balance point), and for how
                                                  # long: a body that tips doubles its lean in about sqrt(height / g) = .3 s
             slip=.02,                            # m a carrying hand or foot may slide in one contact: skin moves that far over the bones (assumed)
             jump_pos=.015, jump_speed=3.,        # m that a joint jumps in one step of 1/RATE s, beyond what its speed just before or after gives; m/s within 10 ms: fails only where a missing force that fails goes with it, else a note
             rest_near=.15, rest_v=.10, rest_s=.5)  # a hand or foot under rest_v m/s for rest_s s and this near to the ground, m, is meant to rest: it must touch the ground, the pole or its own body
LIMBS = ('l_hand', 'r_hand', 'l_foot', 'r_foot')
PLACES = LIMBS + ('rump', 'body')
SAY = dict(l_hand='left hand', r_hand='right hand', l_foot='left foot', r_foot='right foot', rump='rump', body='trunk, head, arm or leg')
KEYS = 'neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split()


def version(rev):
    """moves.py and plain_ape.py as they were at a commit, or None when git no longer has it."""
    mods = []
    for n in ('plain_ape', 'moves'):
        g = subprocess.run(['git', 'show', f'{rev}:control/wbc/worldmodel/{n}.py'], cwd=ROOT, capture_output=True, text=True)
        if g.returncode:
            return None
        m = types.ModuleType(f'{n}_{rev}')
        m.__file__ = str(HERE / f'{n}.py')
        now = sys.modules['plain_ape']
        if mods:
            sys.modules['plain_ape'] = mods[0]
        try:
            exec(compile(g.stdout, m.__name__, 'exec'), m.__dict__)
        finally:
            sys.modules['plain_ape'] = now
        mods.append(m)
    return mods


def groups(n):
    """Which place each of body()'s n cones belongs to: trunk (4), neck and head, then 14 a side."""
    side = lambda a: ['body'] * 4 + [f'{a}_hand'] * 2 + ['rump'] + ['body'] * 3 + [f'{a}_foot'] * 4
    return ['rump'] * 2 + ['body'] * (n - 30) + side('l') + side('r')


def turned(v, ref):
    """Unit vectors along v and the part of ref across it."""
    u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    w = ref - u * (ref * u).sum(-1, keepdims=True)
    return u, w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-9)


def d_dt(x, order=1):
    n = int(SMOOTH_S * RATE) | 1
    return savgol_filter(x, n, 3, deriv=order, delta=1 / RATE, axis=0)


def needed(name, s, J, B, mid, top, feet):
    """Balance point, and the force and turn about it that the movement needs from outside, all over time (world axes, N and N m)."""
    m, kg, tr, r = MASS[name], MASS[name]['kg'], s['trunk'], s['r']
    parts = []  # weight share, centre, axis, inertia across the axis per kg
    rod = lambda L, rad: L * L / 12 + rad * rad / 4
    parts.append((m['head'], J['head'], *turned(J['head'] - J['neck'], B[:, :, 1])[:1], .4 * (.09 * s['head']['size'])**2))
    for a in 'lr':
        for share, (p, q), L, rad in (('arm', ('shoulder', 'elbow'), s['arm'], r['arm'][0]), ('fore', ('elbow', 'wrist'), s['fore'], r['fore'][0]),
                                      ('thigh', ('hip', 'knee'), s['thigh'], r['thigh'][0]), ('shank', ('knee', 'ankle'), s['shank'], r['shank'][0])):
            v = J[f'{a}_{q}'] - J[f'{a}_{p}']
            parts.append((m[share][0], J[f'{a}_{p}'] + m[share][1] * v, turned(v, v[::-1])[0], rod(L, rad)))
        v = J[f'{a}_hand'] - J[f'{a}_wrist']
        parts.append((m['hand'], J[f'{a}_wrist'] + .52 * v, turned(v, v[::-1])[0], rod(s['grip'] * s['hand'], .03)))
        F = feet[a]
        parts.append((m['foot'], J[f'{a}_toe'] + F @ (np.array([-.14, 0, .10]) * s['foot']), F[:, :, 0], rod(s['foot'], .03)))
    wide = r['chest'][0]
    share = np.array([p[0] for p in parts] + [m['trunk']])
    X = np.stack([p[1] for p in parts] + [mid + (top - mid) * .5 + B @ np.array([0, 0, -.035 * tr])], 1)
    X = savgol_filter(X, int(SMOOTH_S * RATE) | 1, 3, axis=0)
    w = kg * share / share.sum()
    c = np.einsum('i,tij->tj', w, X) / kg
    V = d_dt(X)
    H = np.einsum('i,tij->tj', w, np.cross(X - c[:, None], V - d_dt(c)[:, None]))
    for i, p in enumerate(parts):
        H += w[i] * p[3] * np.cross(p[2], d_dt(p[2]))
    W = d_dt(B)  # the trunk turns about all three axes
    omega = .5 * sum(np.cross(B[:, :, k], W[:, :, k]) for k in range(3))
    deep = r['chest'][1]
    I = w[-1] * np.array([(wide**2 + deep**2) / 4, tr**2 / 12 + deep**2 / 4, tr**2 / 12 + wide**2 / 4])
    H += np.einsum('tij,j,tkj,tk->ti', B, I, B, omega)
    return c, kg * (d_dt(c, 2) + [0, 0, G]), d_dt(H), X, w


def hull_gap(p, pts):
    """How far point p lies outside the outline of pts, m (negative = inside), and the vector from the outline to p."""
    pts = np.unique(np.round(pts, 5), axis=0)
    try:
        h = ConvexHull(pts)
        e = h.equations
        d = e[:, :2] @ p + e[:, 2]
        if d.max() <= 0:
            return d.max(), e[d.argmax(), :2] * d.max()
        P = pts[h.vertices]
    except (QhullError, ValueError):
        P = pts[np.argsort(pts @ (np.ptp(pts, 0) + 1e-9))][[0, -1]]
    a, b = P, np.roll(P, -1, 0)
    t = np.clip(((p - a) * (b - a)).sum(1) / np.maximum(((b - a)**2).sum(1), 1e-12), 0, 1)
    v = p - a - (b - a) * t[:, None]
    k = np.linalg.norm(v, axis=1).argmin()
    return np.linalg.norm(v[k]), v[k]


def to_pole(X, pole):
    """Vector from the pole's axis to points X, across it."""
    ax = 2 if pole[0] == 'z' else 0
    o = np.zeros(3)
    o[[0, 1] if ax == 2 else [1, 2]] = pole[1:3]
    v = X - o
    v[..., ax] = 0
    return v, ax


def analyse(name, s, f, times, pole=None, body=A.body):
    """All measurements over `times` (RATE a second, evenly); f(t) gives plain_ape.body()'s input."""
    n, pad, dt = len(times), 12, 1 / RATE
    T = np.r_[times[0] - dt * np.arange(pad, 0, -1), times, times[-1] + dt * np.arange(1, pad + 1)]
    sks = [f(t) for t in T]
    J = {k: np.array([sk[0][k] for sk in sks]) for k in KEYS}
    B, mid, top = (np.array([sk[i] for sk in sks]) for i in (2, 3, 4))
    foot = {a: np.array([sk[1][a].get('sole', A.rot('y', sk[1][a]['heel'])) for sk in sks]) for a in 'lr'}
    c, F, Q, X, w_ = needed(name, s, J, B, mid, top, foot)
    mg, leg = MASS[name]['kg'] * G, s['thigh'] + s['shank']
    d = X - c[:, None]  # how hard the body is to turn: its parts about the balance point, and the trunk's own length
    inertia = np.einsum('i,ti,jk->tjk', w_, (d**2).sum(-1), np.eye(3)) - np.einsum('i,tij,tik->tjk', w_, d, d) + np.eye(3) * w_[-1] * s['trunk']**2 / 12
    P = [body(s, *sk) for sk in sks]
    where = groups(len(P[0]))
    a, b = (np.array([[q[i] for q in p] for p in P]) for i in (0, 1))
    ra, rb, wa, wb = (np.array([q[i] for q in P[0]]) for i in (2, 3, 5, 6))
    ax, lat = turned(b - a, np.array([[q[4] for q in p] for p in P]))
    E = np.stack([ax, lat, np.cross(ax, lat)], -1)  # T, cone, 3, 3
    tilt = [(0., 0.)] + [(k, z) for k in (.26, .52) for z in np.arange(8) * math.pi / 4]
    pts, own, vel = [], [], []
    for end, r_, w_ in ((a, ra, wa), (b, rb, wb)):  # points on the underside of both ends of every cone
        S = np.stack([r_, r_ * w_, r_], -1)
        low = -E[:, :, 2] * S
        low /= np.linalg.norm(low, axis=-1, keepdims=True)
        u, v = turned(low, np.broadcast_to([.31, .87, .38], low.shape))
        across = np.cross(u, v)
        for k, z in tilt:
            loc = S * (math.cos(k) * u + math.sin(k) * (math.cos(z) * v + math.sin(z) * across))
            x = end + (E @ loc[..., None])[..., 0]
            before, after = (np.roll(end, k_, 0) + (np.roll(E, k_, 0) @ loc[..., None])[..., 0] for k_ in (1, -1))
            pts.append(x), vel.append((after - before) / 2 / dt), own.append(where)
    pts, vel, own = np.concatenate(pts, 1), np.concatenate(vel, 1), np.array(own).ravel()
    vj = {k: np.gradient(J[k], dt, axis=0) for k in KEYS}
    for h in 'lr':  # the fist's own turn on landing is not a slide of the knuckles
        vel[:, own == f'{h}_hand'] = vj[f'{h}_hand'][:, None]
    gap = {g: pts[:, own == g, 2].min(1) for g in PLACES}
    sinks = {g: np.maximum(-gap[g], 0) for g in PLACES}
    part = [q[8] for q in P[0]]
    worst = dict(zip(PLACES, [(0., '')] * len(PLACES)))  # deepest cut into the pole and the part that makes it
    held = {g: np.full(len(T), np.inf) for g in LIMBS}
    keep = slice(pad, pad + n)
    if pole:
        for h in 'lr':
            hl, fl = s['hand'], s['foot']
            tips = J[f'{h}_toe'] + foot[h] @ np.array([.26 * fl, 0, .06 * fl])
            for g, p, q, thick in ((f'{h}_hand', J[f'{h}_wrist'] * .4 + J[f'{h}_hand'] * .6, J[f'{h}_hand'], .105 * hl), (f'{h}_foot', J[f'{h}_toe'] + foot[h] @ np.array([-.3 * fl, 0, .09 * fl]), J[f'{h}_toe'] + foot[h] @ np.array([0, 0, .09 * fl]), .095 * fl),
                                   (f'{h}_foot', J[f'{h}_toe'] + foot[h] @ np.array([0, 0, .09 * fl]), tips, .07 * fl)):
                d = np.min([np.linalg.norm(to_pole(p + (q - p) * k, pole)[0], axis=-1) for k in np.linspace(0, 1, 7)], 0) - pole[3] - thick
                held[g] = np.minimum(held[g], d)
        for g in PLACES:
            if g[2:] != 'hand':  # a hand closes around it, everything else must stay outside
                for k in np.flatnonzero(np.array(where) == g):
                    for h in np.linspace(0, 1, 5):
                        v, _ = to_pole(a[:, k] + (b[:, k] - a[:, k]) * h, pole)
                        d = np.linalg.norm(v, axis=-1)
                        n_ = v / np.maximum(d, 1e-9)[:, None]
                        r_ = (ra[k] + (rb[k] - ra[k]) * h) * np.linalg.norm(np.einsum('tji,tj->ti', E[:, k], n_) * [1, wa[k] + (wb[k] - wa[k]) * h, 1], axis=-1)
                        sinks[g] = np.maximum(sinks[g], pole[3] + r_ - d)
                        worst[g] = max(worst[g], ((pole[3] + r_ - d)[keep].max(), part[k]))
    rest, load = np.zeros((n, 6)), {g: np.zeros((n, 3)) for g in PLACES}
    touch, carry = ({g: np.zeros(n, bool) for g in PLACES} for _ in range(2))
    out, need_at, push_out = np.full((n, 3), np.nan), np.full((n, 2), np.nan), np.full(n, np.nan)
    slow = np.linalg.norm(vel[..., :2], axis=-1) < SLIDE
    unit = np.array([1, 1, 1, 1 / leg, 1 / leg, 1 / leg]) / mg
    ring = np.stack([np.cos(np.arange(8) * math.pi / 4 + .1), np.sin(np.arange(8) * math.pi / 4 + .1)], 1)
    for i in range(n):
        t = i + pad
        cols, whose, cap = [], [], []
        flat = []
        for g in PLACES:
            touch[g][i] = gap[g][t] < TOUCH
            I = np.flatnonzero((own == g) & (pts[t, :, 2] < TOUCH + max(gap[g][t], 0))) if touch[g][i] else np.zeros(0, int)  # the soft edge goes with the hand, also when it hovers within the fur
            I = I[slow[t, I]]
            if len(I):
                I = I[np.unique((pts[t, I, :2] @ ring.T).argmax(0))]
                carry[g][i] = True
                flat.append(pts[t, I, :2])
                for x in pts[t, I]:
                    for e in ((MU, 0, 1), (-MU, 0, 1), (0, MU, 1), (0, -MU, 1)):
                        cols.append(np.r_[e, np.cross(x - c[t], e)]), whose.append(g), cap.append(np.inf)
            if pole and held[g][t] < AROUND if g in LIMBS else False:
                j = g[:2] + ('hand' if g[2:] == 'hand' else 'toe')
                ax_ = to_pole(c[t], pole)[1]
                touch[g][i] = True
                if abs(vj[j][t, ax_]) < SLIDE:
                    carry[g][i] = True
                    q, _ = to_pole(J[j][t], pole)
                    x = J[j][t] - q + q * min(1, pole[3] / max(np.linalg.norm(q), 1e-9))  # where the pole's surface meets the hand or foot
                    for e in np.r_[np.eye(3), -np.eye(3)[:3 if ax_ == 2 else 2]]:
                        cols.append(np.r_[e, np.cross(x - c[t], e)]), whose.append(g), cap.append(GRIP[g[2:]] * mg)
                    for i_ in range(3):
                        for e in (np.eye(3)[i_], -np.eye(3)[i_]):  # the twist one grip gives; in units of 10 cm x force
                            cols.append(np.r_[0, 0, 0, e * .1]), whose.append(g), cap.append(SQUEEZE[g[2:]] * mg * (MU * pole[3] if i_ == ax_ else .2 * s[g[2:]]) / .1)
        w = np.r_[F[t], Q[t]] * unit
        if cols:
            C, whose, cap = np.array(cols).T * unit[:, None] * mg, np.array(whose), np.array(cap) / mg
            eps, stiff = 1e-3 * np.eye(C.shape[1]), np.array([10, 10, 10, 1, 1, 1.])  # forces first: a missing push must not hide a body that tips over
            x = nnls(np.r_[C * stiff[:, None], eps], np.r_[w * stiff, np.zeros(C.shape[1])])[0]
            if (x > cap).any():
                x = lsq_linear(np.r_[C * stiff[:, None], eps], np.r_[w * stiff, np.zeros(C.shape[1])], (0, cap)).x
            for g in set(whose):
                load[g][i] = (np.array(cols).T[:3, whose == g] @ x[whose == g])
            w = w - C @ x
        rest[i] = w
        if F[t, 2] > .2 * mg:
            need_at[i] = c[t, :2] + [-(Q[t, 1] + c[t, 2] * F[t, 0]) / F[t, 2], (Q[t, 0] - c[t, 2] * F[t, 1]) / F[t, 2]]
        if flat:
            out[i] = np.r_[hull_gap(c[t, :2], np.concatenate(flat))]
            if np.isfinite(need_at[i]).all():
                push_out[i] = hull_gap(need_at[i], np.concatenate(flat))[0]
    cut = lambda d: {k: v[keep] for k, v in d.items()}
    # a body that lies or rolls has no clear heading: ahead is where its left side says it is
    left = B[keep, :, 1] * [1, 1, 0]
    ahead = np.stack([left[:, 1], -left[:, 0], 0 * left[:, 0]], 1)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
    own_body = {}  # air between a hand and the ape's own trunk, head and legs
    for h in 'lr':
        fist = J[f'{h}_hand'] * .8 + J[f'{h}_wrist'] * .2
        d = [np.linalg.norm(fist - a[:, k] - (b[:, k] - a[:, k]) * h_, axis=-1) - (ra[k] + (rb[k] - ra[k]) * h_) for k in range(len(part)) if part[k] not in ('larm', 'rarm', 'lhand', 'rhand') for h_ in np.linspace(0, 1, 6)]
        own_body[f'{h}_hand'] = np.min(d, 0) - .11 * s['hand']
    speeds = np.stack([np.linalg.norm(vj[k] - np.roll(vj[k], 2, 0), axis=-1) for k in KEYS], 1)[keep]
    step = {k: np.diff(J[k], axis=0, prepend=J[k][:1]) for k in KEYS}  # a step that neither the speed before nor the speed after explains: a jump in place, not a change of speed
    steps = np.stack([np.min([np.linalg.norm(step[k] - np.roll(step[k], n_, 0), axis=-1) for n_ in (3, -3)], 0) for k in KEYS], 1)[keep]
    ang = lambda p, q, r_: np.degrees(np.arccos(np.clip((turned(J[p] - J[q], J[p])[0] * turned(J[r_] - J[q], J[p])[0]).sum(-1), -1, 1)))[keep]
    joints = {f'{h}_{k}': 180 - ang(f'{h}_{p}', f'{h}_{k}', f'{h}_{q}') for h in 'lr' for k, p, q in (('knee', 'hip', 'ankle'), ('elbow', 'shoulder', 'wrist'))}
    for h, sg in (('l', 1), ('r', -1)):
        joints[f'{h}_hip_out'] = np.degrees(np.arcsin(np.clip(sg * (turned(J[f'{h}_knee'] - J[f'{h}_hip'], J['neck'])[0] * B[:, :, 1]).sum(-1), -1, 1)))[keep]
    return dict(t=times, com=c[keep], com_v=d_dt(c)[keep], com_a=d_dt(c, 2)[keep], rest=rest, size=np.maximum(np.linalg.norm(rest[:, :3], axis=1), np.linalg.norm(rest[:, 3:], axis=1)),
                load=load, touch=touch, carry=carry, gap=cut(gap), held=cut(held), sink=cut(sinks), outside=out, need_at=need_at, ahead=ahead,
                J=cut(J), vj=cut(vj), jump_v=speeds, jump_x=steps, joints=joints, pole=pole, worst=worst, own_body=cut(own_body), swerve=np.c_[rest[:, :3] * G, np.linalg.solve(inertia[keep], rest[:, 3:, None])[..., 0] * mg * leg * leg],  # m/s2 the missing force gives the body, and the missing turn gives a point at leg's length
                push_out=push_out, foot=s['foot'])


def runs(mask, least=.0, join=0.):
    """Stretches (first, last+1) where mask holds, bridging short breaks and dropping short stretches (s)."""
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    R_ = [list(x) for x in e.reshape(-1, 2)]
    for i in range(len(R_) - 1, 0, -1):
        if R_[i][0] - R_[i - 1][1] <= join * RATE:
            R_[i - 1][1] = R_.pop(i)[1]
    return [tuple(x) for x in R_ if x[1] - x[0] >= max(least * RATE, 1)]


def reason(r, i, j):
    """What is impossible between moments i and j, in plain words."""
    k = slice(i, j)
    bad = r['size'][k] > LIMIT['rest']
    ah = r['ahead'][k][bad]
    lf = np.stack([-ah[:, 1], ah[:, 0], 0 * ah[:, 0]], 1)
    R_ = r['rest'][k][bad]
    v = lambda x: np.array([(x * ah).sum(1), (x * lf).sum(1), x[:, 2]]).T
    f, q = v(R_[:, :3]), v(R_[:, 3:])
    aloft = not any(r['carry'][g][k].mean() > .3 for g in PLACES)
    mean = np.r_[np.abs(f).mean(0), np.abs(q).mean(0)]
    n = mean.argmax()
    x = np.c_[f, q][:, n].mean()
    steady = abs(x) > .5 * mean[n]
    if n < 3:
        words = (('is pushed forwards by nothing', 'is braked or pushed backwards by nothing'), ('is pushed to its left by nothing', 'is pushed to its right by nothing'), ('hangs in the air: nothing holds it up', 'goes down faster than it could fall'))[n][int(x < 0)]
        if not steady:
            words = ('is pushed back and forth by nothing', 'is pushed from side to side by nothing', 'bobs up and down more than its supports can move it')[n]
    elif aloft:
        words = 'turns in the air with nothing to turn it'
    elif r['pole']:
        words = 'swings or turns in a way its grip and its weight do not give'
    else:
        o = r['outside'][k, 0]
        o = 100 * np.nanmedian(o) if np.isfinite(o).any() else 0.
        words = (('tips over to its left', 'tips over to its right'), ('falls backward', 'falls forward'), ('twists around with nothing to turn it',) * 2)[n - 3][int(x < 0)]
        if steady and n < 5:
            words = words + f' (balance point {o:.0f} cm outside what it stands on)' if o > 2 else (('is rolled to its right', 'is rolled to its left'), ('is turned nose down', 'is turned nose up'))[n - 3][int(x < 0)] + ' harder than what it stands on can turn it'
        if not steady:
            words = ('rocks from side to side with nothing to turn it', 'rocks back and forth with nothing to turn it', 'twists around with nothing to turn it')[n - 3]
    return words, float(np.median(r['size'][k][bad])), ('ahead', 'left', 'up', 'roll', 'pitch', 'turn')[n]


def planted(r, g):
    """Moments where a hand or foot touches and stands still, on the ground or along the pole."""
    v = r['vj'][g[:2] + ('hand' if g[2:] == 'hand' else 'toe')]
    v = np.linalg.norm(v, axis=1)
    return r['touch'][g] & (v < STILL)


def cycles(on):
    """Touchdowns of one limb: moments where a contact of at least 40 ms begins."""
    return [i for i, _ in runs(on, .04, .03) if i > 0]


def measure(r, move):
    """Numbers to hold against published ones."""
    dur = (len(r['t']) - 1) / RATE
    d = r['com'][-1] - r['com'][0]
    out = {}
    put = lambda k, v, u: out.update({k: dict(value=round(float(v), 3), unit=u)})
    if move in ('knuckle_walk', 'carry_walk', 'upright_walk', 'gallop', 'climb', 'climb_down', 'swing_along'):
        up = move.startswith('climb')
        v = abs(d[2]) / dur if up else np.linalg.norm(d[:2]) / dur
        put('speed', v, 'm/s')
        for a, b in (('l_foot', 'r_foot'), ('l_hand', 'r_hand')):
            if move == 'carry_walk' and a == 'l_hand':
                a = 'r_hand'
            T, share = [], []
            for g in {a, b}:
                on = planted(r, g)
                e = cycles(on)
                T += list(np.diff(e) / RATE)
                share += [on[i:j].mean() for i, j in zip(e, e[1:])]
            if T:
                put(f'ground_share_{a[2:]}', np.mean(share), 'share of stride')
                if 'stride_time' not in out:
                    put('stride_time', np.mean(T), 's'), put('stride_length', np.mean(T) * v, 'm')
    air = [x for x in runs(~np.any([r['carry'][g] | r['touch'][g] for g in PLACES], 0), .04)]
    if air:
        i, j = max(air, key=lambda x: x[1] - x[0])
        put('air_time', (j - i) / RATE, 's'), put('jump_rise', r['com'][i:j, 2].max() - r['com'][i, 2], 'm')
        put('fall_acceleration', -np.polyfit(np.arange(j - i) / RATE, r['com'][i:j, 2], 2)[0] * 2 if j - i > 6 else np.nan, 'm/s2')
    if move == 'chest_beat':  # beats of one hand: quick reversals towards the chest
        x = np.linalg.norm(r['J']['l_hand'] - r['J']['neck'], axis=1)
        k = [i for i in range(3, len(x) - 3) if x[i] == x[i - 3:i + 4].min() and x[max(0, i - 10):i + 11].max() - x[i] > .03]
        if len(k) > 2:
            put('beats_per_second_both_hands', 2 / (np.median(np.diff(k)) / RATE), '1/s')
    return out


def judge(name, r):
    """Verdict, numbers and findings of one movement."""
    n = len(r['t'])
    bad = r['size'] > LIMIT['rest']
    say, why = [], []
    sec = lambda i: f'{i / RATE:.1f}'
    span = lambda i, j: 'all the time' if j - i >= .97 * n else f'from {sec(i)} to {sec(j)} s'
    share = float(bad.mean())
    stretches = []
    for i, j in runs(bad, .03, .10):
        w, size, axis = reason(r, i, j)
        off = np.cumsum(np.cumsum(r['swerve'][i:j], 0), 0) / RATE**2  # how far the missing force would carry the body, and the missing turn a point at leg's length
        off = float(max(np.linalg.norm(off[:, :3], axis=1).max(), np.linalg.norm(off[:, 3:], axis=1).max()))
        fails = off > LIMIT['drift']
        why += ['forces'] * fails
        if not fails and j - i < .08 * RATE:
            continue
        stretches.append(dict(start=round(i / RATE, 2), end=round(j / RATE, 2), what=w, missing_share_of_weight=round(size, 2), mainly=axis, off_course_cm=round(100 * off, 1)))
        say.append(('' if fails or share > LIMIT['rest_time'] else 'note: ') + f'{w} {span(i, j)} (missing force {100 * size:.0f} % of its weight)')
    if share > LIMIT['rest_time']:
        why.append('forces')
    if not r['pole']:
        for i, j in runs((np.linalg.norm(r['com_v'], axis=1) < LIMIT['slow']) & (r['push_out'] > LIMIT['balance'] * r['foot']), LIMIT['balance_s']):
            why.append('balance')
            say.append(f'stands off balance {span(i, j)}: the ground would have to push {100 * np.median(r["push_out"][i:j]):.0f} cm outside what it stands on')
    sink = {}
    for g in PLACES:
        lim = LIMIT['sink_limb' if g in LIMBS else 'sink_body']
        sink[g] = round(100 * float(r['sink'][g].max()), 1)
        for i, j in runs(r['sink'][g] > lim, LIMIT['sink_s']):
            why.append('cuts in')
            what = dict(larm='left arm', rarm='right arm', lleg='left leg', rleg='right leg').get(r['worst'][g][1], r['worst'][g][1]) if g == 'body' and r['worst'][g][0] > lim else SAY[g]
            say.append(f'{what} cuts {100 * r["sink"][g][i:j].max():.0f} cm into the {"pole or branch" if r["pole"] and r["gap"][g][i:j].min() > 0 else "ground"} {span(i, j)}')
    slip, drag = {}, {}
    for g in LIMBS:
        v = r['vj'][g[:2] + ('hand' if g[2:] == 'hand' else 'toe')].copy()
        ax = 2 if r['pole'] and r['pole'][0] == 'z' else 0 if r['pole'] else None
        v = np.linalg.norm(v[:, :2], axis=1) if ax is None else np.abs(v[:, ax])
        loaded = r['carry'][g] & (np.linalg.norm(r['load'][g], axis=1) > .05)
        slip[g] = 0.
        for i, j in runs(loaded, .04, .03):
            x = float(v[i:j].sum() / RATE)
            slip[g] = max(slip[g], round(100 * x, 1))
            if x > LIMIT['slip']:
                why.append('slips')
                say.append(f'{SAY[g]} slides {100 * x:.0f} cm while it carries, {span(i, j)}')
        drag[g] = round(100 * float((v * ((r['J'][g[:2] + ('hand' if g[2:] == 'hand' else 'toe')][:, 2] < .002) & (v > STILL))).sum() / RATE), 1)
        if drag[g] > 5:
            say.append(f'note: {SAY[g]} brushes over the ground while it swings, {drag[g]:.0f} cm in all')
    for g in LIMBS:
        x = np.linalg.norm(r['vj'][g[:2] + ('hand' if g[2:] == 'hand' else 'toe')], axis=1) < LIMIT['rest_v']
        own = r['own_body'].get(g, np.full(n, np.inf))
        for i, j in runs(~r['touch'][g] & x & (own > TOUCH) & (r['gap'][g] < LIMIT['rest_near']), LIMIT['rest_s']):
            why.append('touches nothing')
            say.append(f'{SAY[g]} stays in the air, {100 * r["gap"][g][i:j].mean():.0f} cm above the ground' + (f' and {100 * own[i:j].mean():.0f} cm from its own body' if g[2:] == 'hand' else '') + f', {span(i, j)}')
        for i, j in runs((r['held'][g] > AROUND) & (r['held'][g] < .06) & x, .2):
            why.append('touches nothing')
            say.append(f'{SAY[g]} rests {100 * r["held"][g][i:j].mean():.0f} cm off the pole without holding it, {span(i, j)}')
        for i, j in runs(r['held'][g] < -LIMIT['sink_limb'], LIMIT['sink_s']):
            why.append('pole through hand')
            say.append(f'the pole or branch runs {-100 * r["held"][g][i:j].min():.0f} cm deep through the {SAY[g]} instead of lying in it, {span(i, j)}')
    flights = []
    for i, j in runs(~np.any([r['touch'][g] for g in PLACES], 0), .06):
        z, e = r['com'][i:j, 2], 6 if j - i > 24 else 0  # away from take-off and landing, whose push the smoothing smears into the flight
        a = 2 * np.polyfit(np.arange(j - i - 2 * e) / RATE, z[e:j - i - e], 2)[0]
        flights.append(dict(start=round(i / RATE, 2), end=round(j / RATE, 2), falls_at_m_s2=round(-float(a), 2), rises_m=round(float(z.max() - z[0]), 3)))
        ok = abs(a + G) < LIMIT['rest'] * G
        say.append(('' if ok or 'forces' in why else 'note: ') + f'nothing touches {span(i, j)}: ' + (f'a true flight, falls at {-a:.1f} m/s2' if ok else f'but it falls at {-a:.1f} m/s2 instead of 9.8') + f', rises {100 * (z.max() - z[0]):.0f} cm')
    jumps = np.argwhere((r['jump_x'] > LIMIT['jump_pos']) | (r['jump_v'] > LIMIT['jump_speed']))
    if len(jumps):
        near = 'forces' in why and np.array([bad[max(0, k[0] - 10):k[0] + 11].any() for k in jumps])
        real = near | (r['jump_x'][tuple(jumps.T)] > LIMIT['jump_pos'])
        why += ['jumps'] * bool(real.any())
        jumps = jumps[real] if real.any() else jumps
        k = jumps[np.maximum(r['jump_v'], r['jump_x'] * RATE)[tuple(jumps.T)].argmax()]
        say.append(('' if real.any() else 'note: ') + f'{KEYS[k[1]].replace("l_", "left ").replace("r_", "right ")} jumps ' + (f'{100 * r["jump_x"][tuple(k)]:.0f} cm in one step' if r['jump_x'][tuple(k)] > LIMIT['jump_pos'] else f'in speed by {r["jump_v"][tuple(k)]:.1f} m/s') + f' at {sec(k[0])} s')
    ang = {k: [round(float(v.min())), round(float(v.max()))] for k, v in r['joints'].items()}
    if name in ABDUCT and max(ang['l_hip_out'][1], ang['r_hip_out'][1]) > ABDUCT[name]:
        why.append('joint range')
        say.append(f'thigh swings {max(ang["l_hip_out"][1], ang["r_hip_out"][1])} degrees outward, measured limit {ABDUCT[name]:.0f}')
    top = {g: round(float(np.linalg.norm(r['load'][g], axis=1).max()), 2) for g in PLACES}
    o = r['outside'][:, 0]
    still = np.linalg.norm(r['com_v'], axis=1) < .15
    return dict(possible=not why, fails=sorted(set(why)), impossible_time_share=round(share, 3), missing_force_median=round(float(np.median(r['size'])), 3), missing_force_95=round(float(np.percentile(r['size'], 95)), 3),
                stretches=stretches, flights=flights, deepest_cut_cm=sink, slide_under_load_cm=slip, brushes_ground_cm=drag, largest_load_in_body_weights=top, joint_angles_deg=ang,
                balance_outside_support_time_share_when_slow=round(float((o[still] > 0).mean()), 3) if (still & np.isfinite(o)).any() else None,
                balance_worst_outside_cm=round(100 * float(np.nanmax(o)), 1) if np.isfinite(o).any() else None), say or ['nothing impossible found']


def series(r, count, fps=24):
    """The measurements at the pictures' own moments."""
    k = np.minimum(np.round(np.arange(count) / fps * RATE).astype(int), len(r['t']) - 1)
    num = lambda x, d=3: [None if not np.isfinite(v) else round(float(v), d) for v in x]
    vec = lambda x, d=3: [None if not np.isfinite(v).all() else [round(float(u), d) for u in v] for v in x]
    per = {}
    for g in PLACES:
        d = dict(ground_cm=num(100 * r['gap'][g][k], 1), touches=r['touch'][g][k].tolist(), carries=r['carry'][g][k].tolist(), force_bw=vec(r['load'][g][k]), cuts_cm=num(100 * r['sink'][g][k], 1))
        if g in LIMBS and r['pole']:
            d['pole_cm'] = num(100 * r['held'][g][k], 1)
        per[g] = d
    return dict(second=num(k / RATE), balance_point=vec(r['com'][k]), balance_outside_support_cm=num(100 * r['outside'][k, 0], 1), push_would_have_to_act_at=vec(r['need_at'][k]),
                missing_share=num(r['size'][k]), missing_force_bw=vec(r['rest'][k, :3]), missing_turn_bw_leg=vec(r['rest'][k, 3:]), impossible=(r['size'][k] > LIMIT['rest']).tolist(), places=per)


def clip(id_):
    """A clip of the page: species, movement, the functions that made it, its used times and how well they give the stored joints."""
    st, *rest = id_.split('-')
    c, d = '_'.join(rest), SETS / st
    p = next(e for e in json.loads((d / 'plan.json').read_text()) if e['clip'] == c)
    first = next(e for e in json.loads((d / 'check.json').read_text()) if e['clip'] == c).get('first_frame', 8)
    z = np.load(DATA / 'painted-clips' / st / 'painted' / f'{c}.npz')
    X, names, fps = z['xyz'], [str(j) for j in z['joints']], float(z['fps'])
    m = re.search(rf'--out l_{c} .*?--start ([\d.]+)', (d / 'render.sh').read_text())
    start = float(m[1]) if m else 0.
    best = None
    for rev in (None, *OLD):
        mods = (A, M) if rev is None else version(rev)
        if not mods or p['move'] not in mods[1].MOVES:
            continue
        a, mv = mods
        s = a.SPECIES[p['ape']]
        q = a.fit(s)[0]
        f = lambda t, mv=mv, s=s, q=q: mv.skeleton(p['ape'], p['move'], s, q, t)
        g = max(np.linalg.norm([f(start + i / fps)[0][j] - X[i, k] for k, j in enumerate(names)], axis=1).max() for i in range(len(X)))
        if best is None or g < best[0]:
            best = g, rev, f, s, mv.pole(p['ape'], p['move'], s) if mv is M else M.pole(p['ape'], p['move'], M.A.SPECIES[p['ape']]), a.body
        if g < .001:
            break
    g, rev, f, s, pole, body = best
    if g > .005:
        raise SystemExit(f'{id_}: functions miss the stored joints by {1000 * g:.0f} mm; add the commit that made it to OLD')
    return p['ape'], p['move'], s, f, start, len(X), pole, body, dict(largest_gap_mm=round(1000 * g, 2), version=rev or 'now', start=start, first_picture=first)


# The owner's comments, read once by hand after the limits were fixed: these four rejections speak of the picture, all other rejections of the movement
PAINTING = dict(zip(('set2-m02-chimp', 'set2-m05-bonobo', 'set2-w02-chimp', 'set4-n06-bonobo'), ('artefacts', 'pole drawn in front of the body', 'low contrast', 'artefacts, floating hand; "movement looks correct"')))


def owner(out):
    """The checker's verdicts beside the owner's decisions."""
    rows = {r['id']: r for r in json.loads((out / 'used.json').read_text())}  # he saw the used pictures only
    T = []
    for p in sorted((DATA / 'decisions').glob('*.json')):
        d = json.loads(p.read_text())
        if p.stem in rows and d['verdict'] in ('yes', 'no'):
            v = rows[p.stem]['summary']
            kind = 'approved' if d['verdict'] == 'yes' else 'rejected, painting' if p.stem in PAINTING else 'rejected, movement'
            T.append(dict(id=p.stem, move=rows[p.stem]['move'], owner=kind, comment=d['comment'], checker='possible' if v['possible'] else 'impossible', fails=v['fails'], findings=rows[p.stem]['findings']))
    (out / 'owner.json').write_text(json.dumps(T, indent=1, ensure_ascii=False))
    for kind in ('rejected, movement', 'approved', 'rejected, painting'):
        for c in ('impossible', 'possible'):
            who = [f'{t["id"]} ({t["move"]})' for t in T if (t['owner'], t['checker']) == (kind, c)]
            print(f'{kind:20s} checker: {c:11s}{len(who):3d}  {", ".join(who)}')


def compare(measured, name, move):
    """Measured numbers beside published ones, if somebody has collected them; says nothing about physics."""
    if not VALUES.exists():
        return []
    plain = lambda x: re.sub(r'[_\-\s]+', ' ', str(x).lower()).strip()
    names = dict(stride_time=('stride time', 'cycle time'), stride_length=('stride length',), speed=('speed',), ground_share_foot=('ground share, foot', 'ground share, pooled'), ground_share_hand=('ground share, hand', 'ground share, pooled'),
                 jump_rise=('rise of the balance point after take off',), air_time=('air time',), beats_per_second_both_hands=('beats per second',))
    also = dict(squat_jump='jump up', climb='climb up', gallop='run')
    out = []
    for e in json.loads(VALUES.read_text()):
        if e['species'] not in (name, dict(chimp='chimpanzee').get(name)) or plain(e['movement']) not in (plain(move), also.get(move)):
            continue
        for k, words in names.items():
            unit, what = 'share of stride' if k.startswith('ground') and str(e['unit']) == '1' else str(e['unit']), plain(e['quantity'])
            if k in measured and unit == measured[k]['unit'] and what.startswith(words) and 'female' not in what:  # our bodies are males
                lo, hi = (e.get(x) if e.get(x) is not None else e.get('typical') for x in ('low', 'high'))
                if lo is not None and hi is not None:
                    v, more = measured[k]['value'], what.partition(',')[2].strip()
                    out.append(f'{k.replace("_", " ")} {v:g} {unit}, published {lo:g}-{hi:g} {unit} ({e["source"]}{"; " + more if more else ""}): {"inside" if lo <= v <= hi else "outside"}')
    return out


def prove():
    """Cases whose answer is known. Returns True when the checker gets all of them right."""
    ok = True
    T = np.arange(0, 1, 1 / RATE)

    def case(name, what, sk, want, pole=None, by=None, sec=1.):
        """want: possible or not; by: the rule that has to find it."""
        nonlocal ok
        r = analyse(name, A.SPECIES[name], sk, np.arange(0, sec, 1 / RATE), pole)
        v, words = judge(name, r)
        good = v['possible'] == want and (by is None or by in v['fails'])
        ok &= good
        print(f'{"right" if good else "WRONG"}  {name:8s}{what:58s}{"possible" if v["possible"] else "impossible"}  missing {r["size"].max():.3f} of weight  {",".join(v["fails"]) or "-"}  {words[0]}')
        return r

    def shift(sk, d):
        J, e, B, m, t = sk
        return {k: x + d for k, x in J.items()}, e, B, m + d, t + d
    for name, s in A.SPECIES.items():
        q = A.fit(s)[0]

        def upright(x):  # standing on two legs, hips x ahead of the balls of the feet
            _, full = M.reach(s, q)
            mid = np.array([x, 0, .86 * full])
            top = mid + M.frame(0, R70, 0)[:, 0] * s['trunk']
            feet = {h: (np.array([0, sg * s['track'][1] * 1.2, 0]), 0.) for h, sg in (('l', 1), ('r', -1))}
            hands = {h: M.hang(s, top + [0, sg * s['shoulders'] / 2, 0], h, 0., .5) for h, sg in (('l', 1), ('r', -1))}
            return M.pose(s, mid, R70, feet, hands)
        R70 = math.radians(70)
        com = lambda x: analyse(name, s, lambda t: upright(x), T[:3 * 13])['com'][0, 0]
        x0 = -.3 * s['foot'] - com(0.)  # shift that puts the balance point over the middle of the feet
        x0 += -.3 * s['foot'] - com(x0)
        case(name, 'stands still, balance point over the feet', lambda t: upright(x0), True)
        case(name, 'the same, leaned 25 cm forward', lambda t: upright(x0 + .25), False)
        edge = x0
        for _ in range(6):  # hips so that the balance point stands 4 cm ahead of the toes
            edge += .04 - analyse(name, s, lambda t: upright(edge), T[:3 * 13])['outside'][0, 0]
        case(name, 'balance point 4 cm ahead of the toes', lambda t: upright(edge), False, by='balance')
        case(name, 'balance point 1 cm behind the tip of the toes', lambda t: upright(edge - .05), True)
        lift = lambda t: .04 * math.sin(math.pi * (t - 2) / .4)**2 if 2 < t < 2.4 else 0.
        case(name, 'stands 5 s, floats 4 cm up and down in .4 s of it', lambda t: shift(upright(x0), np.array([0, 0, lift(t)])), False, by='forces', sec=5.)

        def moved(sk, joint, d):
            return {**sk[0], joint: sk[0][joint] + d}, *sk[1:]
        case(name, 'one elbow flicks: over 3 m/s in 10 ms, supports can carry it', lambda t: moved(upright(x0), 'l_elbow', np.array([0, max(0, .06 - 3. * math.hypot(t - .5, .005)), 0])), True)
        case(name, 'one elbow jumps 5 cm from one moment to the next', lambda t: moved(upright(x0), 'l_elbow', np.array([0, .05 * (t > .5), 0])), False, by='jumps')
        h4, p4, feet4, hands4 = M.stand4(s, q)
        case(name, 'stands on all fours', lambda t: M.pose(s, [0, 0, h4], p4, feet4, hands4), True)
        up = {**hands4, 'l': tuple(x + [0, 0, .05] for x in hands4['l'])}
        case(name, 'the same, one hand resting 5 cm above the ground', lambda t: M.pose(s, [0, 0, h4], p4, feet4, up), False, by='touches nothing')
        walk = lambda *d: lambda t: shift(A.skeleton(s, q, t), np.array([d[0] * t, 0, d[1]]))
        case(name, 'knuckle walk as it is', walk(0, 0), True, sec=3.)
        case(name, 'knuckle walk, planted feet sliding 5 cm/s', walk(.05, 0), False, by='slips', sec=3.)
        case(name, 'knuckle walk 1 cm above the ground (less than the fur)', walk(0, .01), True, sec=3.)
        case(name, 'knuckle walk 3 cm above the ground', walk(0, .03), False, by='forces', sec=3.)
        fall = lambda g: lambda t: shift(upright(x0), np.array([.8 * t, 0, 6 + 2 * t - g / 2 * t * t]))
        case(name, 'falls freely', fall(G), True)
        case(name, 'floats down at a third of gravity', fall(G / 3), False)
        high, rad = M.bar(s)
        pole = ('x', 0., high, rad)

        in_hand = rad + .105 * s['hand']  # the palm against the side of the branch

        def hang(off, lean=0.):
            axis = np.array([-math.sin(lean), 0, math.cos(lean)])
            top = np.array([0, 0, high]) - axis * .92 * (s['arm'] + s['fore'] + s['grip'] * s['hand'])
            hands = {h: M.on_bar(s, x, off) for h, x in (('l', .13), ('r', -.13))}
            return M.pose(s, top - axis * s['trunk'], math.radians(90) + lean, M.dangling(s, top, axis), hands, knees=.35, elbows=.6)
        case(name, 'hangs still by both hands', lambda t: hang(in_hand), True, pole)
        case(name, 'the same, hands 10 cm beside the branch', lambda t: hang(.10), False, pole, by='forces')
        case(name, 'the same, frozen 30 degrees off the vertical', lambda t: hang(in_hand, math.radians(30)), False, pole, by='forces')
        case(name, 'the same, the branch running through the hands', lambda t: hang(0.), False, pole, by='pole through hand')
    # the sums against MuJoCo: every part a free body, forces from its inverse dynamics
    import mujoco
    s, q = A.SPECIES['chimp'], A.fit(A.SPECIES['chimp'])[0]
    t = np.arange(0, .6, 1 / RATE)
    sks = [M.skeleton('chimp', 'gallop', s, q, x) for x in t]
    J = {k: np.array([sk[0][k] for sk in sks]) for k in KEYS}
    B, mid, top = (np.array([sk[i] for sk in sks]) for i in (2, 3, 4))
    c, F, _, X, w = needed('chimp', s, J, B, mid, top, {a: np.array([sk[1][a]['sole'] for sk in sks]) for a in 'lr'})
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + ''.join(f'<body><freejoint/><inertial pos="0 0 0" mass="{k}" diaginertia="1e-3 1e-3 1e-3"/></body>' for k in w) + '</worldbody></mujoco>')
    d = mujoco.MjData(m)
    i = 60
    d.qpos.reshape(-1, 7)[:, :3], d.qpos.reshape(-1, 7)[:, 3] = X[i], 1
    d.qvel.reshape(-1, 6)[:, :3], d.qacc.reshape(-1, 6)[:, :3] = d_dt(X)[i], d_dt(X, 2)[i]
    mujoco.mj_inverse(m, d)
    f = d.qfrc_inverse.reshape(-1, 6)[:, :3].copy()
    a, b = f.sum(0), np.cross(X[i] - c[i], f).sum(0)
    H = np.einsum('i,tij->tj', w, np.cross(X - c[:, None], d_dt(X) - d_dt(c)[:, None]))
    e = max(np.abs(a - F[i]).max(), np.abs(b - d_dt(H)[i]).max() / .5) / (w.sum() * G)
    ok &= e < .02
    print(f'{"right" if e < .02 else "WRONG"}  sum of forces and turns against MuJoCo on a galloping chimp: differ by {100 * e:.2f} % of weight')
    return bool(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('ids', nargs='*')
    ap.add_argument('--prove', action='store_true')
    ap.add_argument('--move', help='SPECIES:MOVEMENT[:SECONDS], straight from the functions')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--owner', action='store_true', help="compare the last full run with the owner's decisions")
    a = ap.parse_args()
    if a.owner:
        return owner(a.out)
    if a.prove:
        sys.exit(0 if prove() else 1)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.move:
        name, move, *sec = a.move.split(':')
        s = A.SPECIES[name]
        q = A.fit(s)[0]
        jobs = [(a.move.replace(':', '-'), (name, move, s, lambda t: M.skeleton(name, move, s, q, t), 0., int(24 * float(sec[0] if sec else 4)) + 1, M.pole(name, move, s), A.body, dict(version='now')))]
    else:
        ids = a.ids or [c['id'] for c in json.loads((SETS / 'clips.json').read_text()) if c['source'] == 'painted']
        jobs = ((i, clip(i)) for i in ids)
    rows, seen = [], []
    for id_, (name, move, s, f, t0, count, pole, body, source) in jobs:
        r = analyse(name, s, f, t0 + np.arange(round((count - 1) / 24 * RATE) + 1) / RATE, pole, body)
        v, words = judge(name, r)
        got, used, first = measure(r, move), {}, source.get('first_picture', 0)
        if first:
            u = analyse(name, s, f, t0 + first / 24 + np.arange(round((count - 1 - first) / 24 * RATE) + 1) / RATE, pole, body)
            uv, uw = judge(name, u)
            used = dict(used_pictures=dict(first=first, count=count - first, summary=uv, findings=uw))
            seen.append(dict(id=id_, species=name, move=move, summary=uv, findings=uw))
        d = dict(id=id_, species=name, move=move, seconds=round((count - 1) / 24, 2), pictures=count, fps=24, weight_kg=MASS[name]['kg'], functions=source, limits={**LIMIT, 'touch': TOUCH, 'around': AROUND, 'still': STILL, 'slide': SLIDE, 'friction': MU, 'grip': GRIP, 'squeeze': SQUEEZE},
                 summary=v, findings=words, measured=got, against_published=compare(got, name, move), series=series(r, count), **used)
        (a.out / f'{id_}.json').write_text(json.dumps(d, allow_nan=False))
        rows.append({k: d[k] for k in ('id', 'species', 'move', 'functions', 'summary', 'findings', 'measured', 'against_published')})
        print(f'{id_:18s}{move:13s}gap {source.get("largest_gap_mm", 0):5.2f} mm  {"possible  " if v["possible"] else "IMPOSSIBLE"} {100 * v["impossible_time_share"]:3.0f} % of time  {",".join(v["fails"])}  | {"; ".join(words[:3])}', flush=True)
    if not a.ids and not a.move:
        (a.out / 'used.json').write_text(json.dumps(seen, indent=1, allow_nan=False))
        (a.out / 'all.json').write_text(json.dumps(rows, indent=1, allow_nan=False))
        table = ['| clip | movement | possible | time impossible | missing force, 95 % of time below | fails | findings |', '|---|---|---|---|---|---|---|']
        table += [f'| {r["id"]} | {r["move"]} | {"yes" if r["summary"]["possible"] else "no"} | {100 * r["summary"]["impossible_time_share"]:.0f} % | {r["summary"]["missing_force_95"]:.2f} | {", ".join(r["summary"]["fails"])} | {"; ".join(r["findings"])} |' for r in rows]
        (a.out / 'all.md').write_text('\n'.join(table) + '\n')


if __name__ == '__main__':
    main()
