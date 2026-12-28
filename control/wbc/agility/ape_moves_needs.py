"""What the ape movements ask of the joints, and which motor does which movement at what share of true speed, lower and upper body apart.

Inverse dynamics on the 50 cm body (ape_moves_body.py), as ape_needs.py, with these differences:
- What carries the body is known from the animation, not guessed from closeness: planted feet and knuckles, the seat, hands that grip a
  pole or branch (they can also pull) and soles pressed against a pole. Floor and pole forces stay inside a friction pyramid (MU).
- Of all force splits that carry the body, the one with the least joint torque is taken (as body.py), with the light force penalty REG.
- In the air nothing carries the body: the trunk falls as physics says instead of as animated, and the joints only swing the limbs.
- Each motor also turns its own rotor (reflected inertia x joint acceleration) and overcomes its own friction; its mass sits at its joint.

Time. 100% ("true speed") = the ape's own time shortened by sqrt(robot leg / ape leg): equal Froude number, the only speed at which a small
body falls, swings and jumps as the big one does. The ape's clock time, unscaled, is 51-56% on the same scale. A share k of true speed scales
speeds by k and accelerations by k^2. Swept from 10% to 130%.

Which motor: a movement is possible at share k when, on every joint of that half of the body, at least COVER of the explained frames lie inside
the motor's straight torque-speed line (steps of 10%, ape_moves_table.py). Heat is kept apart: RMS torque over explained frames against the rated torque.
Lower body = hip, knee, ankle; upper body = shoulder, elbow (the leg / arm split of demand.py and allocation.py). One half is swept at a time
with today's motors on the other.

    .venv-control/bin/python -B control/wbc/agility/ape_moves_needs.py --model DIR/ape0-chimp --clips painted.npz --out DIR [--only MOVE]
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls

import ape_moves_body as B
from ape_motor_fit import motors as motor_list

G = 9.81
MU = .8
LEVER = B.LEG
W_TORQUE, REG = .1, .004  # joint torque (N m) and contact force (N) against 1 N of unbalanced root force
UNEXPLAINED = .1  # of body weight
MOVED = .06  # m
COVER = .99
STEPS = np.round(np.arange(1.3, .05, -.1), 1)
KNOT_S = .1  # s of ape time between knots of the balancing path
PATH_COST, HASTE_COST = np.array([4., 4., 40.]), .05  # of (path forward, sideways, up in m)^2 and (its acceleration in g)^2 against (unexplained share of weight)^2, per frame
STRIDE = 2  # 60 frames per second of ape time
LOWER = ('hip_yaw', 'hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll')
UPPER = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow')
HALVES = dict(lower=LOWER, upper=UPPER)
JOINTS = [f'{S}_{g}' for S in 'RL' for g in LOWER + UPPER]
CASE_IN_CHILD = ('elbow', 'ankle_roll')  # tracking.heavier_servos: the motor sits in the moving link
# today's motors (robot/model/motor-map), already in the model's link masses, kg
TODAY = dict(hip_yaw='c047', hip_pitch='st3025', hip_roll='sts3250', knee='st3025', ankle_pitch='st3025', ankle_roll='c047', **{g: 'sts3250' for g in UPPER})
FLOOR = np.array([[MU, 0, 1], [-MU, 0, 1], [0, MU, 1], [0, -MU, 1]])
POLE = np.array([[-1, MU, 0], [-1, -MU, 0], [-1, 0, MU], [-1, 0, -MU]])  # the pole stands ahead (+x) and pushes the sole back
GRIP = np.concatenate([np.eye(3), -np.eye(3)])
# Rotor inertia is not published for RS00-RS06: RS05's estimate (200 g cm2 at the rotor) x (mass ratio)^(5/3) x gear^2
GEAR = {'RobStride RS00': 10, 'RobStride RS01': 7.75, 'RobStride RS02': 7.75, 'RobStride RS03': 9, 'RobStride RS04': 9, 'RobStride RS05 (48 V)': 7.75, 'RobStride RS06': 9}
# USD, one motor: parts.csv first; these from robot/model/motor-map, robot/actuators/category-round/catalogue.json and shop pages (2026-11 / 2026-12)
PRICE = {'c047': 20.63, 'sts3250': 64.18, 'ak45-10': 119.9, 'rsbl85-12': 145.99, 'gim3505-8': 123., 'gim4305-10': 127.8, 'dm-j3507': 89., 'dm-j4310': 116.}  # SteadyWin: the dearest option of the shop, the low end has no driver
# Picked from the whole research list (robot/actuators/parts.csv, category-round/catalogue.json: 269 entries) by what the knuckle walk asks at true speed, whatever the maker: at least 16 rad/s without load (knee), at least
# 1.4 N m (arms), driver included, at most 160 USD and 410 g. id -> diameter in mm
RELEVANT = {'gim4305-10-24v': 53, 'dm-j3507': 46, 'ak40-10': 53, 'rs05': 46, 'gim4310-10': 53, 'edulite-05-48v': 46, 'gim3510-8': 46, 'ak45-10': 53, 'dm-j4310': 57, 'RobStride RS00': 57, 'dm-j4310p': 57, 'gim4315-8': 57,
            'RobStride RS01': 78.5, 'gim6010-8': 80, 'RobStride RS02': 78.5}


def motors():
    side = json.loads((B.ROOT / 'robot/model/dynamics/actuator-dynamics.json').read_text())['models']
    out = {}
    for m in motor_list():
        s = side.get(m['id'])
        m['inertia'] = s['armature_kg_m2']['nominal'] if s else 200e-7 * (m['mass_kg'] / .191)**(5 / 3) * GEAR[m['id']]**2
        m['friction'] = s['frictionloss_Nm']['nominal'] if s else .05
        m['price_usd'] = m['price_usd'] or PRICE.get(m['id'])
        out[m['id']] = m
    # cubemars.com product page, read 2026-12-28: 4.1 / 1.3 N m, 435 rpm at 24 V, rotor 97.35 g cm2, 10:1; the first version, 185 g, USD 99.90 (V3 with a second encoder 190 g, USD 135.90)
    out['ak40-10'] = dict(id='ak40-10', name='CubeMars AK40-10', peak=4.1, w0=45.55, rated=1.3, mass_kg=.185, volts=24, price_usd=99.9, inertia=97.35e-7 * 100, friction=.05)
    # the sidecar's figures are speed-scaled to 36 V; the maker's own are 402 rpm at 24 V (steadywin.cn, actuator-dynamics.json catalog_source)
    out['gim4305-10-24v'] = dict(out['gim4305-10'], id='gim4305-10-24v', w0=42.1, volts=24)
    # the sidecar has it at 24 V; the maker rates it at 48 V, 430 rpm without load (robstride.com/products/eduLite05), as RS00 and RS02 are taken here
    out['edulite-05-48v'] = dict(out['edulite-05'], id='edulite-05-48v', w0=45.03, volts=48)
    # steadywin.cn/en h-pd-10, 162, 177, 116, read 2026-12-28, 24 V, weight with driver; rotors not published: estimated from the stator's size (43 x 10, 35 x 10, 43 x 15, 60 x 10 mm: 80, 50, 120, 450 g cm2).
    # Prices: parts.csv, dearest option; GIM6010-8 openelab. DM-J4310P at 48 V: shop figures (aifitlab, openelab by search, 2026-12-28), rotor as DM-J4310
    for i, name, peak, rated, rpm, kg, usd, volts, J in (('gim4310-10', 'SteadyWin GIM4310-10', 7.98, 1.63, 212, .227, 146.8, 24, 80e-7 * 100), ('gim3510-8', 'SteadyWin GIM3510-8', 6.28, 1., 588, .26, 145.8, 24, 50e-7 * 64),
                                                         ('gim4315-8', 'SteadyWin GIM4315-8', 14.25, 1.6, 405, .372, 135.8, 24, 120e-7 * 64), ('gim6010-8', 'SteadyWin GIM6010-8', 11., 5., 420, .388, 105., 24, 450e-7 * 64),
                                                         ('dm-j4310p', 'Damiao DM-J4310P', 12.5, 3.5, 450, .325, 155., 48, out['dm-j4310']['inertia'])):
        out[i] = dict(id=i, name=name, peak=peak, w0=rpm * np.pi / 30, rated=rated, mass_kg=kg, volts=volts, price_usd=usd, inertia=J, friction=.05)
    return out


class Dyn:
    def __init__(self, xml, alloc=None, mot=None):
        """alloc: joint group -> motor id; the difference to today's motor is added at the joint."""
        self.m = m = mujoco.MjModel.from_xml_path(str(xml))
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        m.dof_armature[:] = m.dof_damping[:] = m.dof_frictionloss[:] = 0.
        self.d = mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)
        for j in JOINTS if alloc else ():
            g = j[2:]
            extra = mot[alloc.get(g, TODAY[g])]['mass_kg'] - mot[TODAY[g]]['mass_kg']
            if extra:
                self.add(j, extra, g in CASE_IN_CHILD)
        mujoco.mj_setConst(m, self.d)
        mujoco.mj_forward(m, self.d)
        self.mg = float(m.body_subtreemass[1]) * G
        self.dof = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.root = m.body('torso').id
        self.full = np.zeros((m.nv, m.nv))

    def add(self, joint, extra, child):
        m, d = self.m, self.d
        jid = m.joint(joint).id
        b = m.jnt_bodyid[jid] if child else m.body_parentid[m.jnt_bodyid[jid]]
        p = d.xmat[b].reshape(3, 3).T @ (d.xanchor[jid] - d.xpos[b])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[b])
        R = R.reshape(3, 3)
        I = R @ np.diag(m.body_inertia[b]) @ R.T
        c, M = m.body_ipos[b].copy(), m.body_mass[b]
        com = (M * c + extra * p) / (M + extra)
        sk = lambda r: r @ r * np.eye(3) - np.outer(r, r)  # noqa: E731
        I = I + M * sk(c - com) + extra * sk(p - com)
        w, V = np.linalg.eigh(I)
        if np.linalg.det(V) < 0:
            V[:, 0] *= -1
        m.body_mass[b], m.body_ipos[b], m.body_inertia[b] = M + extra, com, np.maximum(w, 1e-9)
        mujoco.mju_mat2Quat(m.body_iquat[b], V.ravel())

    def points(self, touch):
        """(world point, body, allowed force directions) of everything that carries the body in this frame."""
        m, d, out = self.m, self.d, []
        for side, S in B.SIDE.items():
            f, h = m.body(f'{S}_foot').id, m.body(f'{S}_forearm').id
            kind = touch[f'{side}_toe']
            if kind:
                P = np.array([[x, y, B.SOLE] for x in (B.TOE, B.HEEL) for y in (-.022, .022)]) @ d.xmat[f].reshape(3, 3).T + d.xpos[f]
                low = P[:, 2] < P[:, 2].min() + .006 if kind == 'floor' else np.array([True, True, False, False])
                out += [(x, f, FLOOR if kind == 'floor' else POLE) for x in P[low]]
            kind = touch[f'{side}_hand']
            if kind:
                if kind == 'grip':
                    out.append((d.xpos[h] + d.xmat[h].reshape(3, 3) @ B.HAND, h, GRIP))
                else:
                    P = np.array([[x, y, B.HAND[2]] for x in (-.018, .018) for y in (-.018, .018)]) @ d.xmat[h].reshape(3, 3).T + d.xpos[h]
                    out += [(x, h, FLOOR) for x in P[P[:, 2] < P[:, 2].min() + .006]]
        if touch['seat']:
            c = d.xpos[self.root] + d.xmat[self.root].reshape(3, 3) @ self.hip0
            out += [(np.array([c[0] + x, c[1] + y, 0.]), self.root, FLOOR) for x in (-.02, .02) for y in (-.045, .045)]
        return out

    hip0 = np.array([-.002, 0., -.081])

    def frame(self, q, v, a, touch):
        """Joint torques (JOINTS order), share of body weight nothing explains, and whether the body is in the air."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:], d.qacc[:] = q, v, a
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse.copy()
        pts = self.points(touch)
        if not pts:
            mujoco.mj_fullM(m, d, self.full)
            off = need[:3].copy()
            da = -np.linalg.solve(self.full[:6, :6], need[:6])
            return (need + self.full[:, :6] @ da)[self.dof], float(np.linalg.norm(off) / self.mg), True
        cols, jp = [], np.zeros((3, m.nv))
        for x, b, edges in pts:
            mujoco.mj_jac(m, d, jp, None, x, b)
            cols.append(edges @ jp)
        C = np.concatenate(cols).T
        unit = np.r_[np.ones(3), np.full(3, 1 / LEVER)]
        k = C.shape[1]
        coef, _ = nnls(np.r_[C[:6] * unit[:, None], W_TORQUE * C[self.dof], REG * np.eye(k)], np.r_[need[:6] * unit, W_TORQUE * need[self.dof], np.zeros(k)])
        rest = need - C @ coef
        r = rest[:6] * unit
        return rest[self.dof], float(max(np.linalg.norm(r[:3]), np.linalg.norm(r[3:])) / self.mg), False


def balance(D, q, v, a, touch, r, times):
    """Small smooth path of the hips (m, at `times` of the ape's clock) that brings the forces the motion needs into what the touching points can give.

    Convex least squares: path = cubic splines with a knot every KNOT_S; each frame's distance between the needed push and turn about the centre of mass
    and the cone of possible contact forces, plus the path's own size. In the air only the push counts (free fall).
    """
    m, d, frames = D.m, D.d, []
    M = D.mg / G
    for x in range(0, len(q), STRIDE):
        d.qpos[:], d.qvel[:], d.qacc[:] = q[x], v[x] * r, a[x] * r * r
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse
        F, R = need[:3].copy(), d.xmat[D.root].reshape(3, 3)
        c = d.subtree_com[D.root].copy()
        T = R @ need[3:6] + np.cross(d.xpos[D.root] - c, F)
        cone = [np.r_[e, np.cross(p - c, e) / LEVER] for p, _, E in D.points(touch[x]) for e in E]
        frames.append((x, F / D.mg, T / D.mg / LEVER, np.array(cone).T if cone else None))
    knots = np.arange(times[0] - 4 * KNOT_S, times[-1] + 4 * KNOT_S, KNOT_S)
    n = len(knots) - 4
    t = times[::STRIDE]
    S = BSpline(knots, np.eye(n), 3)
    P0, P2 = S(t), S(t, 2) * r * r * M / D.mg
    c, last = np.zeros((n, 3)), np.inf
    own = np.concatenate([np.kron(P0, np.diag(np.sqrt(PATH_COST))), np.kron(P2, np.sqrt(HASTE_COST) * np.eye(3))])
    for _ in range(40):
        J, res = [own], [own @ c.ravel()]
        for i, (x, F, T, cone) in enumerate(frames):
            L = np.zeros((6, n, 3))
            for ax in range(3):
                L[ax, :, ax] = P2[i]
                L[3:, :, ax] = np.outer(np.cross(np.eye(3)[ax], F) / LEVER, P0[i])
            L = L.reshape(6, -1)
            b = np.r_[F, T] + L @ c.ravel()
            if cone is None:
                J.append(L[:3])
                res.append(b[:3])
                continue
            f, _ = nnls(np.r_[cone, 1e-3 * np.eye(cone.shape[1])], np.r_[b, np.zeros(cone.shape[1])])
            on = cone[:, f > 1e-9]
            Pi = np.eye(6) - on @ np.linalg.pinv(on, rcond=1e-6) if on.size else np.eye(6)
            J.append(Pi @ L)
            res.append(b - cone @ f)
        J, res = np.concatenate(J), np.concatenate(res)
        cost = res @ res
        if cost > last * (1 - 1e-4):
            break
        last = cost
        c = c - np.linalg.solve(J.T @ J + 1e-9 * np.eye(3 * n), J.T @ res).reshape(n, 3)
    return S(times) @ c


def motion(xml, ape, move, k=1., smooth=B.SMOOTH_S, passes=5):
    """The movement on the body in the ape's own time, balanced for share k of true speed: poses, speeds, accelerations, contacts, time scale."""
    s, sks = B.source(ape, move)
    F, D = B.Fit(xml), Dyn(xml)
    touch, rt = B.touching(s, sks, move), float(np.sqrt(B.scale(ape)))
    off, best, step, h = np.zeros((len(sks), 3)), None, 0., 1.
    pad = int(.08 * B.FPS)  # the ends of a filtered track are not trusted
    keep = slice(pad, len(sks) - pad, STRIDE)
    for i in range(passes + 1):
        q, err = F.run(s, sks, move, off + h * step)
        v, a = B.rates(F.m, q, smooth)
        mo = dict(q=q[keep], v=v[keep], a=a[keep], touch=touch[keep], err=err[keep], off=(off + h * step)[keep], rt=rt, move=move, ape=ape, k=k)
        x = solve(D, mo, k)
        cost = float((np.where(x['air'], 0, np.minimum(x['gap'], .5))**2).mean())
        if best is None or cost < best['cost']:
            gap = float((~explained(x)).mean())
            best = dict(mo, gap=gap, cost=cost, gap0=gap if best is None else best['gap0'])
            off = off + h * step
            if i < passes:
                step, h = balance(D, q, v, a, touch, k / rt, np.arange(len(sks)) / B.FPS), 1.
        else:
            h /= 3
    return best


def solve(D, mo, k):
    """Torque, speed, acceleration (frames x JOINTS), unexplained share of weight and airborne flag at share k of true speed."""
    r = k / mo['rt']
    out = [D.frame(q, v * r, a * r * r, c) for q, v, a, c in zip(mo['q'], mo['v'], mo['a'], mo['touch'])]
    moved = np.linalg.norm(mo['off'] - np.median(mo['off'], 0), axis=1)
    return dict(moved=moved, tau=np.array([o[0] for o in out]), w=mo['v'][:, D.dof] * r, acc=mo['a'][:, D.dof] * r * r, gap=np.array([o[1] for o in out]), air=np.array([o[2] for o in out]))


def explained(x):
    """Frames that count: the contacts can carry them (or nothing touches), and balancing did not move the hips more than MOVED away from the ape's path."""
    if 'known' in x:
        return x['known']
    return (x['air'] | (x['gap'] < UNEXPLAINED)) & (x['moved'] < MOVED)


def judge(x, mot, idx):
    """Worst joint of idx: share of explained frames inside the motor's line; RMS torque over rated torque."""
    ok = explained(x)
    w = x['w'][ok][:, idx]
    t = x['tau'][ok][:, idx] + mot['inertia'] * x['acc'][ok][:, idx] + mot['friction'] * np.tanh(w / .05)
    line = np.where(t * w > 0, mot['peak'] * np.clip(1 - np.abs(w) / mot['w0'], 0, None), mot['peak'])
    inside = (np.abs(t) <= line) & (np.abs(w) <= mot['w0'])
    return inside.mean(0), np.sqrt((t**2).mean(0)) / mot['rated']


_S = {}


def _start(xml, clips, smooth, margin=1.):
    mot = {k: dict(m, peak=m['peak'] / margin) for k, m in motors().items()}
    _S.update(xml=xml, mot=mot, dyn={}, mo={}, smooth=smooth)


def dyn(alloc):
    key = json.dumps(alloc, sort_keys=True)
    if key not in _S['dyn']:
        _S['dyn'][key] = Dyn(_S['xml'], alloc, _S['mot'])
    return _S['dyn'][key]


def _motion(key):
    mv, ape, k = key
    return key, motion(_S['xml'], ape, mv, k, _S['smooth'])


def _sweep(job):
    """One movement, one motor on one half (or a set, joint group -> motor, on the whole body): per step the worst joint's cover and heat, per joint group."""
    mos, half, mid = job
    alloc = mid if isinstance(mid, dict) else {g: mid for g in HALVES[half]}
    idx = {g: [JOINTS.index(f'{S}_{g}') for S in 'RL'] for g in alloc}
    D = dyn(alloc)
    rows = []
    for mo in mos:
        k = mo['k']
        x = solve(D, mo, k)
        x['known'] = mo['known']  # the frames today's body explains: a heavier motor does not change which frames count
        row = dict(k=float(k), explained=float(explained(x).mean()), kg=D.mg / G)
        c = {g: judge(x, _S['mot'][alloc[g]], i) for g, i in idx.items()}
        row.update(cover={g: float(v[0].min()) for g, v in c.items()}, heat={g: float(v[1].max()) for g, v in c.items()})
        rows.append(row)
    return mos[0]['move'], mos[0]['ape'], half, mid, rows


def needs(D, mo, slow):
    x = solve(D, mo, 1.)
    ok = explained(x)
    out = dict(frames=len(ok), unexplained=float((~ok).mean()), air=float(x['air'].mean()), flight_off=float(np.median(x['gap'][x['air']])) if x['air'].any() else None,
               fit_mm=[float(1e3 * np.percentile(mo['err'][:, i], 95).max()) for i in ([0], [1, 5], [3, 7])], groups={})
    D0 = solve(D, slow, slow['k'])
    out.update(unexplained_slow=float((~explained(D0)).mean()), unexplained_before=mo['gap0'], hips_moved_cm=float(100 * np.percentile(np.abs(mo['off'] - np.median(mo['off'], 0)), 95)),
               hips_shift_cm=[float(100 * x) for x in np.median(mo['off'], 0)])
    for g in LOWER + UPPER:
        i = [JOINTS.index(f'{S}_{g}') for S in 'RL']
        ang = np.degrees(mo['q'][:, 7:][:, D.dof[i] - 6])
        if not ok.any():
            continue
        t, w = np.abs(x['tau'][ok][:, i]), np.abs(x['w'][ok][:, i])
        out['groups'][g] = dict(torque_Nm=[float(np.percentile(t, 95)), float(np.percentile(t, 99)), float(np.sqrt((t**2).mean(0)).max())], speed_rad_s=[float(np.percentile(w, 95)), float(np.percentile(w, 99))],
                                power_W=[float(np.percentile(t * w, 95)), float(np.percentile(t * w, 99))], angle_deg=[float(ang.min()), float(ang.max())],
                                holding_Nm=float(np.percentile(np.abs(D0['tau'][explained(D0)][:, i]), 99)) if explained(D0).any() else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--clips', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--smooth', type=float, default=B.SMOOTH_S)
    ap.add_argument('--needs-only', action='store_true')
    ap.add_argument('--sets', type=Path, help='JSON name -> {joint group: motor}: check these sets, their whole mass on the body, instead of the sweep')
    ap.add_argument('--margin', type=float, default=1., help='every motor must have this many times the torque asked for')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clips = np.load(a.clips)
    clips = {k: clips[k] for k in ('clip', 'move', 'ape', 'xyz', 'names')}
    uniq = {k: v for k, v in B.unique(clips).items() if not a.only or k[0] in a.only}
    xml = str(a.model / 'ape0-rigid.xml')
    _start(xml, None, a.smooth, a.margin)
    rep = dict(mass_kg=dyn(None).mg / G, motions={}, sweep=[], motors=_S['mot'])
    with Pool(a.jobs, _start, (xml, None, a.smooth, a.margin)) as pool:
        steps = (1., .1) if a.needs_only else STEPS
        store = a.out / ('motions.pkl' if a.smooth == B.SMOOTH_S else f'motions-{a.smooth}.pkl')  # a few hundred MB of scratch: the balanced movements, about 15 min to make
        mos = pickle.loads(store.read_bytes()) if store.exists() else {}
        new = [(*u, float(k)) for u in uniq for k in steps if (*u, float(k)) not in mos]
        if new:
            mos.update(pool.imap_unordered(_motion, new))
            store.write_bytes(pickle.dumps(mos))
        for mo in mos.values():
            mo['known'] = explained(solve(dyn(None), mo, mo['k']))
        for (mv, ape), names in uniq.items():
            mo = mos[mv, ape, 1.]
            r = rep['motions'][f'{mv}/{ape}'] = dict(clips=names, clock_share=mo['rt'], **needs(dyn(None), mo, mos[mv, ape, .1]))
            g = r['groups']
            print(f"{mv:13s}{ape:8s} no explanation {r['unexplained']:4.0%} (before {r['unexplained_before']:4.0%}, slow {r['unexplained_slow']:4.0%}) hips {r['hips_moved_cm']:.1f} cm fit {r['fit_mm'][0]:.0f} {r['fit_mm'][1]:.0f} {r['fit_mm'][2]:.0f} air {r['air']:4.0%} off {r['flight_off'] or 0:.2f} |",
                  ' '.join(f"{n[:4]}{n[-6:-3] if '_' in n else ''} {g[n]['torque_Nm'][1]:.1f}/{g[n]['speed_rad_s'][1]:.0f}" for n in g), flush=True)
        if a.sets:
            sets = dict(today=TODAY, **json.loads(a.sets.read_text()))
            jobs = [([mos[(*u, float(k))] for k in STEPS], n, s) for u in uniq for n, s in sets.items()]
        else:
            jobs = [([mos[(*u, float(k))] for k in STEPS], h, m) for u in uniq for h in HALVES for m in [*RELEVANT, *dict.fromkeys(TODAY.values())]]
        if not a.needs_only:
            for i, (mv, ape, half, mid, rows) in enumerate(pool.imap_unordered(_sweep, jobs, chunksize=2)):
                rep['sweep'].append(dict(move=mv, ape=ape, half=half, motor=mid, rows=rows))
                if i % 200 == 0:
                    print(i, len(jobs), flush=True)
    (a.out / ('moves-sets.json' if a.sets else 'moves-needs.json')).write_text(json.dumps(rep, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
