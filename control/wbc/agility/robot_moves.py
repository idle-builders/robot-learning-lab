"""Five reference movements made for the robot itself, for any arm and leg length: walk upright (bent or straighter legs), squat and rest, knuckle walk, jump, chest beat.

OUTDATED (owner, 2026-12-29: the wrong approach). Not to be used for choosing motors or a body; proper movements will replace it.

Inspired by apes, not copied: what is planned is where the feet and hands stand and when, how the trunk leans, how high the hips are. The centre of mass then
follows from balance: for the point of support to stay under the standing feet and hands it has to sway in exactly one periodic way (linear inverted pendulum).
A least-squares fit turns that into joint angles. Times are robot seconds at 100% = equal Froude number; the jump is scaled by its height instead.

    .venv-control/bin/python -B control/wbc/agility/robot_moves.py --model DIR/ape0-chimp --out DIR [--speed .5]     clips as mp4 and the balance check
"""
import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import savgol_filter

import ape_moves_body as B
import ape_moves_needs as N

G = 9.81
FPS = 240
SOLE = -.010  # sole under the ankle roll axis, foot frame
UPPER = .012  # kg m2: trunk with head and arms about the vertical
SIDE = (('R', 1), ('L', -1))  # the model's R joints sit at +y


def ease(t, a, b):
    x = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)
    return x**3 * (10 - 15 * x + 6 * x**2)


def sway(p, dt, h, periodic=True):
    """The one path of the centre of mass at height h that keeps the point of support at p: x'' = g/h (x - p)."""
    if not periodic:
        pad = int(1.5 / dt)
        p = np.r_[np.full(pad, p[0]), p, np.full(pad, p[-1])]
        p = np.r_[p, p[::-1]]
    w = 2 * np.pi * np.fft.rfftfreq(len(p), dt)
    x = np.fft.irfft(np.fft.rfft(p) * (G / h) / (G / h + w**2), len(p))
    return x if periodic else x[pad:pad + len(p) // 2 - 2 * pad]


class Robot:
    def __init__(self, xml):
        self.m, self.xml = mujoco.MjModel.from_xml_path(str(xml)), xml
        self.d = d = mujoco.MjData(self.m)
        m = self.m
        mujoco.mj_forward(m, d)
        a = lambda j: d.xanchor[m.joint(j).id].copy()  # noqa: E731
        z = lambda j: a(f'R_{j}')  # noqa: E731
        self.leg = (z('hip_pitch') - z('knee'))[2] + (z('knee') - z('ankle_pitch'))[2]
        self.ankle = z('ankle_pitch')[2]
        self.upper, self.fore = np.linalg.norm(z('shoulder_roll') - z('elbow')), -B.HAND[2]
        self.trunk = z('shoulder_pitch')[2] - z('hip_pitch')[2]
        self.hip0 = (a('R_hip_pitch') + a('L_hip_pitch')) / 2 - d.xpos[m.body('torso').id]
        self.foot_y, self.hand_y = d.xpos[m.body('R_foot').id][1], a('R_elbow')[1]
        self.com = d.subtree_com[1][2]
        rows = [(m.joint(f'{S}_{j}').dofadr[0], *np.radians(v[:2]), v[2]) for j, v in B.SOFT.items() for S in 'RL']
        self.dof, self.lo, self.hi, self.wl = (np.array(x) for x in zip(*rows))
        self.reg = np.full(m.nv, .01)
        self.reg[:6] = 0
        for j, w in dict(hip_yaw=.45, hip_roll=.12, shoulder_yaw=.10, shoulder_roll=.05).items():
            for S in 'RL':
                self.reg[m.joint(f'{S}_{j}').dofadr[0]] = w

    def solve(self, q, rows, it):
        """rows: ('com', target, weights xyz) | ('at', body, point in it, target, weight) | ('turn', body, rotation, weight) | ('rest', forearm, shin, weight)."""
        m, d, q = self.m, self.d, q.copy()
        for _ in range(it):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, r = [], []
            for x in rows:
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                if x[0] == 'com':
                    mujoco.mj_jacSubtreeCom(m, d, jp, 1)
                    w = np.asarray(x[2], float)
                    J.append(w[:, None] * jp)
                    r.append(w * (x[1] - d.subtree_com[1]))
                    continue
                b = m.body(x[1]).id
                M = d.xmat[b].reshape(3, 3)
                if x[0] == 'turn':
                    E = x[2] @ M.T
                    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
                    n = np.linalg.norm(v)
                    v = v * (math.atan2(n, (np.trace(E) - 1) / 2) / n if n > 1e-9 else 1.)
                    mujoco.mj_jac(m, d, None, jr, d.xpos[b], b)
                    J.append(x[3] * jr)
                    r.append(x[3] * v)
                    continue
                X = d.xpos[b] + M @ x[2]
                mujoco.mj_jac(m, d, jp, None, X, b)
                J.append(x[4] * jp)
                r.append(x[4] * (np.asarray(x[3](d) if callable(x[3]) else x[3]) - X))
            J, r = np.concatenate(J), np.concatenate(r)
            cur = np.zeros(m.nv)
            cur[6:] = q[7:]
            y = cur[self.dof]
            past = np.clip(self.lo - y, 0, None) - np.clip(y - self.hi, 0, None)
            H, g = self.reg**2 + 1e-7, J.T @ r - self.reg**2 * cur
            H[self.dof] += np.where(past != 0, self.wl**2, 0)
            g[self.dof] += self.wl**2 * past
            dq = np.linalg.solve(J.T @ J + np.diag(H), g)
            dq *= min(1., .3 / max(np.abs(dq).max(), 1e-9))
            mujoco.mj_integratePos(m, q, dq, 1.)
            if np.abs(dq).max() < 1e-6:
                break
        return q


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return np.array(dict(x=[[1, 0, 0], [0, c, -s], [0, s, c]], y=[[c, 0, s], [0, 1, 0], [-s, 0, c]], z=[[c, -s, 0], [s, c, 0], [0, 0, 1]])[axis])


def foot_rows(S, toe, pitch, w, yaw=0., flat=.05):
    """The toe corner of the sole at `toe`, heel up by pitch."""
    return [('at', f'{S}_foot', np.array([B.TOE, 0, SOLE]), toe, w), ('turn', f'{S}_foot', rot('z', yaw) @ rot('y', pitch), w * flat)]


class Move:
    """rows per frame, what touches the floor per frame, start pose."""
    def __init__(self, rows, touch, dt, note=''):
        self.rows, self.touch, self.dt, self.note = rows, touch, dt, note


def none():
    return dict(l_toe='', r_toe='', l_hand='', r_hand='', seat='')


KEY = dict(R='l', L='r')  # N.Dyn.points names sides the ape's way: its left is the model's R


def gait(phase, duty):
    """(share of the stance done, share of the swing done), one of them None."""
    p = phase % 1
    return (p / duty, None) if p < duty else (None, (p - duty) / (1 - duty))


def walk(R, k, style, cycles=4):
    """Upright. bent: hips low, trunk leaning, arms hanging, as apes walk; straight: hips high, trunk upright, arms swinging against the legs."""
    bent = style == 'bent'
    L = R.leg
    v, stride, duty = .42 * math.sqrt(G * L), 1.55 * L, .62
    T = stride / v / k
    n = int(round(T * FPS))
    t = np.arange(n * cycles) / FPS
    ph = t / T
    lean, high, y = (R_(20), .82, .62) if bent else (R_(5), .915, .58)
    y *= R.foot_y
    com_h = R.com * (.87 if bent else .95)
    heel_up = R_(22 if bent else 30)
    # where each foot stands, relative to the mean forward movement
    foot, load, press = {}, {}, {}
    for S, sg in SIDE:
        pos, up, on, cop = [], [], [], []
        for x in ph + (0 if sg > 0 else .5):
            c = math.floor(x)
            a, b = gait(x, duty)
            here = c * stride - (0 if sg > 0 else .5 * stride)
            if a is not None:
                late = float(ease(a, .78, 1.08))  # flat until the other foot is about to land
                pos.append([here, sg * y, 0.])
                up.append(heel_up * late)
                on.append(1.)
                cop.append(here - B.TOE + (B.HEEL + .008) + (B.TOE - B.HEEL - .018) * float(ease(a, .0, .85)))
            else:
                s = float(ease(b, 0, 1))
                pos.append([here + stride * s, sg * y, .10 * L * math.sin(math.pi * b)**2])
                up.append(heel_up * (1 - float(ease(b, 0, .6))) - R_(6) * math.sin(math.pi * b)**2 * (b > .5))
                on.append(0.)
                cop.append(0.)
        foot[S], load[S], press[S] = (np.array(pos), np.array(up)), np.array(on), np.array(cop)
    # weight goes over from foot to foot while both stand
    w = {}
    for S, sg in SIDE:
        x = (ph + (0 if sg > 0 else .5)) % 1
        w[S] = np.where(x < duty - .5, ease(x, 0, duty - .5), np.where(x < .5, 1., np.where(x < duty, 1 - ease(x, .5, duty), 0.)))
    zx = sum(w[S] * press[S] for S in 'RL')
    zy = sum(w[S] * foot[S][0][:, 1] for S in 'RL')
    drift = v * k * t
    cx = drift + np.tile(sway((zx - drift)[n:2 * n], 1 / FPS, com_h), cycles)
    cy = np.tile(sway(zy[n:2 * n], 1 / FPS, com_h), cycles)
    rows, touch = [], []
    for i in range(len(t)):
        c = none()
        turn = R_(7 if bent else 5) * math.cos(2 * math.pi * ph[i])
        r = [('com', np.array([cx[i], cy[i], 0]), (25, 25, 0)), ('turn', 'torso', rot('z', -turn * .3) @ rot('y', lean), 1.2),
             ('at', 'torso', R.hip0, np.array([cx[i], cy[i], R.ankle + high * L]), 0.)]
        r[-1] = ('height', high)
        for S, sg in SIDE:
            p, up = foot[S][0][i], foot[S][1][i]
            r += foot_rows(S, p, up, 30, yaw=sg * R_(8 if bent else 5), flat=.05 if load[S][i] else .02)
            c[KEY[S] + '_toe'] = 'floor' if load[S][i] else ''
            swing = -sg * math.cos(2 * math.pi * ph[i])
            r.append(('arm', S, R_(-4) + swing * R_(9 if bent else 22), R_(14 if bent else 22)))
        rows.append(r)
        touch.append(c)
    return Move(rows, touch, 1 / FPS, 'walk')


def R_(deg):
    return math.radians(deg)


def squat_rest(R, k):
    """Down into a deep squat on flat feet, forearms on the knees, a while of rest, and up again."""
    L = R.leg
    T = np.array([.25, .85, 2.0, 2.6, 2.95]) / k
    t = np.arange(int(T[-1] * FPS)) / FPS
    s = ease(t, T[0], T[1]) - ease(t, T[2], T[3])
    rest = ease(t, T[0] + .55 * (T[1] - T[0]), T[1] + .1 / k) - ease(t, T[2] - .1 / k, T[2] + .45 * (T[3] - T[2]))
    rows, touch = [], []
    for i in range(len(t)):
        c = none()
        high = .93 * (1 - s[i]) + .50 * s[i]
        r = [('com', np.array([.006, 0, 0]), (25, 25, 0)), ('turn', 'torso', rot('y', R_(4) + R_(34) * s[i]), .8), ('height', high)]
        for S, sg in SIDE:
            r += foot_rows(S, np.array([B.TOE, sg * R.foot_y * 1.25, 0]), 0., 30, yaw=sg * R_(16))
            c[KEY[S] + '_toe'] = 'floor'
            r.append(('arm', S, R_(-3) * (1 - s[i]) + R_(35) * s[i], R_(18), 1 - rest[i]))
            if rest[i] > 0:  # a point a third down the forearm on top of the knee, the hand hanging in front
                r.append(('at', f'{S}_forearm', B.HAND * .42, (lambda d, S=S, sg=sg: d.xpos[R.m.body(f'{S}_shin').id] + np.array([.012, -sg * .004, .034])), 3. * rest[i]))
                r.append(('turn', f'{S}_forearm', rot('z', -sg * R_(28)) @ rot('y', -R_(62)), .25 * rest[i]))
        rows.append(r)
        touch.append(c)
    return Move(rows, touch, 1 / FPS)


def knuckle_walk(R, k, cycles=4):
    """On feet and knuckles; order of the limbs: left foot, right hand, right foot, left hand, a hand shortly after the opposite foot, as apes do."""
    L = R.leg
    stride, duty, v = 1.35 * L, .66, .36 * math.sqrt(G * L)
    T = stride / v / k
    n = int(round(T * FPS))
    t = np.arange(n * cycles) / FPS
    ph = t / T
    hip_z = R.ankle + .86 * L
    arm = R.upper + R.fore
    sh_z = .90 * arm
    lean = math.pi / 2 - math.asin(np.clip((sh_z - hip_z) / R.trunk, -.5, .95))
    reach = R.trunk * math.sin(lean)
    limbs = {}
    com_x = .42 * reach
    for S, sg in SIDE:
        off = 0 if sg > 0 else .5
        limbs[S, 'foot'] = (off, -com_x + .02, sg * R.foot_y * 1.15)
        limbs[S, 'hand'] = (off + .5 - .14, reach - com_x + .01, sg * R.hand_y * .80)
    P, on, W = {}, {}, {}
    for key, (off, x0, y) in limbs.items():
        pos, up, ok, w = [], [], [], []
        for x in ph + off:
            a, b = gait(x, duty)
            here = (math.floor(x) - off) * stride + x0 + duty * stride / 2
            if a is not None:
                pos.append([here, y, 0.])
                up.append(R_(26) * float(ease(a, .70, 1.05)))
                ok.append(True)
                w.append(math.sin(math.pi * a)**1.0 + .02)
            else:
                q = float(ease(b, 0, 1))
                pos.append([here + stride * q, y, (.12 if key[1] == 'foot' else .16) * L * math.sin(math.pi * b)**2])
                up.append(R_(26) * (1 - float(ease(b, 0, .7))))
                ok.append(False)
                w.append(0.)
        P[key], on[key], W[key] = (np.array(pos), np.array(up)), ok, np.array(w) * (1. if key[1] == 'foot' else .9)
    total = sum(W.values())
    zx, zy = (sum(W[q] * P[q][0][:, a] for q in W) / total for a in (0, 1))
    zx = zx - B.TOE * .3 * sum(W[S, 'foot'] for S in 'RL') / total
    drift = v * k * t
    h = .5 * (hip_z + sh_z)
    cx = drift + np.tile(sway((zx - drift)[n:2 * n], 1 / FPS, h), cycles)
    cy = np.tile(sway(zy[n:2 * n], 1 / FPS, h), cycles)
    rows, touch = [], []
    for i in range(len(t)):
        c = none()
        r = [('com', np.array([cx[i], cy[i], 0]), (25, 25, 0)), ('turn', 'torso', rot('y', lean), 3.), ('height', .86)]
        for S, sg in SIDE:
            r += foot_rows(S, P[S, 'foot'][0][i], P[S, 'foot'][1][i], 30, yaw=sg * R_(6))
            r.append(('at', f'{S}_forearm', B.HAND, P[S, 'hand'][0][i], 30))
            c[KEY[S] + '_toe'], c[KEY[S] + '_hand'] = ('floor' if on[S, 'foot'][i] else ''), ('floor' if on[S, 'hand'][i] else '')
        rows.append(r)
        touch.append(c)
    return Move(rows, touch, 1 / FPS, 'walk')


def jump(R, k):
    """Crouch, arms back, straight up with the arms thrown high, land on bent legs, stand. 100%: 0.74 s in the air for a bonobo, scaled to the robot (Scholz 2006); k scales the time in the air, so the height goes with its square."""
    L = R.leg
    air = .74 * math.sqrt(R.leg / .542) * k
    vz = G * air / 2
    stand, low = R.com * .97, R.com - .47 * L
    off = R.com + .012
    push = 2 * (off - low) / vz * 1.0
    down = .45
    t0, t1, t2, t3 = .25, .25 + down, .25 + down + .08, .25 + down + .08 + push
    t4 = t3 + air
    soft = 2 * (off - low) / vz * 1.15
    t5, t6 = t4 + soft, t4 + soft + .55
    t = np.arange(int((t6 + .25) * FPS)) / FPS
    z = np.zeros(len(t))
    for i, x in enumerate(t):
        if x < t2:
            z[i] = stand + (low - stand) * ease(x, t0, t1)
        elif x < t3:
            u = (x - t2) / push  # speed grows smoothly from 0 to vz
            z[i] = low + (off - low) * 2 * (u**3 - .5 * u**4) if True else 0
        elif x < t4:
            y = x - t3
            z[i] = off + vz * y - G * y * y / 2
        elif x < t5:
            u = 1 - (x - t4) / soft
            z[i] = low + (off - low) * 2 * (u**3 - .5 * u**4)
        else:
            z[i] = low + (stand - low) * ease(x, t5, t6)
    rows, touch = [], []
    for i, x in enumerate(t):
        c = none()
        fly = t3 < x < t4
        bend = ease(x, t0, t1) - ease(x, t2, t3) + ease(x, t4 - .03, t5) - ease(x, t5, t6)
        r = [('com', np.array([.010, 0, z[i]]), (25, 25, 25)), ('turn', 'torso', rot('y', R_(4) + R_(38) * bend), .8)]
        heel = R_(32) * (ease(x, t2 + .45 * push, t3) - ease(x, t4 - .6 * air, t4 - .05 * air))
        lift = max(0., z[i] - off) if fly else 0.
        tuck = .10 * L * math.sin(math.pi * (x - t3) / air) if fly else 0.
        swing = R_(-3) + R_(-40) * (ease(x, t0, t1) - ease(x, t2, t2 + .5 * push)) + R_(150) * (ease(x, t2 + .15 * push, t3 + .1 * air) - ease(x, t3 + .5 * air, t5 + .15))
        for S, sg in SIDE:
            r += foot_rows(S, np.array([B.TOE, sg * R.foot_y * 1.1, lift + tuck]), heel, 30, yaw=sg * R_(10))
            r.append(('arm', S, swing, R_(16)))
            c[KEY[S] + '_toe'] = '' if fly else 'floor'
        rows.append(r)
        touch.append(c)
    return Move(rows, touch, 1 / FPS, f'{100 * vz * vz / 2 / G:.0f} cm high')


def chest_beat(R, k):
    """Standing on bent legs, chest out, hands drumming on the chest in turn. 100%: 6.9 beats a second per hand as a wild gorilla (Wright 2021), not made faster for the smaller size."""
    L = R.leg
    rate, up, hold = 6.85 * k, .45, 1.6
    t = np.arange(int((2 * up + hold + .5) * FPS)) / FPS
    s = ease(t, .15, .15 + up) - ease(t, .35 + up + hold - .1, .35 + 2 * up + hold - .1)
    rows, touch = [], []
    for i, x in enumerate(t):
        c = none()
        r = [('com', np.array([.008, .004 * s[i] * math.sin(2 * math.pi * x * 1.1), 0]), (25, 25, 0)), ('turn', 'torso', rot('y', R_(6) + R_(8) * s[i]), 2.5), ('height', .92 - .10 * s[i])]
        for S, sg in SIDE:
            r += foot_rows(S, np.array([B.TOE, sg * R.foot_y * 1.35, 0]), 0., 30, yaw=sg * R_(14))
            c[KEY[S] + '_toe'] = 'floor'
            away = .5 - .5 * math.cos(2 * math.pi * rate * (x - .15 - up) + (0 if sg > 0 else math.pi))
            r.append(('arm', S, R_(-3), R_(18), 1 - s[i]))
            if s[i] > 0:
                r.append(('chest', S, sg, away * .055, s[i]))
        rows.append(r)
        touch.append(c)
    return Move(rows, touch, 1 / FPS)


def pose(R, move, shift=None, high=None):
    """Joint angles for every frame; shift: extra path of the centre of mass and turn of the trunk (frames x 3); high: height of the centre of mass, instead of the hips'."""
    m, d = R.m, R.d
    q, out = m.qpos0.copy(), []
    for S in 'RL':
        for j, v in (('hip_pitch', -.5), ('knee', .9), ('ankle_pitch', -.4), ('shoulder_pitch', .1), ('elbow', .3)):
            q[m.joint(f'{S}_{j}').qposadr[0]] = v
    first = next(r for r in move.rows[0] if r[0] == 'com')
    q[:2] = first[1][:2]
    for i, frame in enumerate(move.rows):
        rows = []
        for r in frame:
            if r[0] == 'height' and high is not None:
                continue
            if r[0] == 'height':  # hips above the ground
                z = R.ankle + r[1] * R.leg
                rows.append(('at', 'torso', R.hip0, lambda d, z=z: np.array([*(d.xpos[1] + d.xmat[1].reshape(3, 3) @ R.hip0)[:2], z]), 12.))
            elif r[0] == 'arm':  # hanging from the shoulder: upper arm forward by r[2] against the vertical, elbow bent by r[3]
                S, a, e, w = r[1], r[2], r[3], r[4] if len(r) > 4 else 1.
                if w > 0:
                    sg = 1 if S == 'R' else -1
                    rows.append(('turn', f'{S}_forearm', rot('x', sg * R_(5)) @ rot('y', -a - e), .3 * w))
                    rows.append(('turn', f'{S}_upper_arm', rot('x', sg * R_(8)) @ rot('y', -a), .3 * w))
            elif r[0] == 'chest':
                S, sg, away, w = r[1:]
                p = np.array([.060 + away, sg * .030, R.hip0[2] + .74 * R.trunk])
                rows.append(('at', f'{S}_forearm', B.HAND, lambda d, p=p: d.xpos[1] + d.xmat[1].reshape(3, 3) @ p, 12 * w))
                rows.append(('at', f'{S}_forearm', np.zeros(3), lambda d, sg=sg, p=p: d.xpos[1] + d.xmat[1].reshape(3, 3) @ np.array([.045, sg * (R.hand_y + .035), p[2] - .03]), 2. * w))
            elif r[0] == 'com':
                rows.append(('com', r[1] + np.r_[shift[i, :2], 0] if shift is not None else r[1], r[2]) if high is None else ('com', np.r_[r[1][:2] + shift[i, :2], high[i]], (25, 25, 25)))
            elif r[0] == 'turn' and r[1] == 'torso' and shift is not None:
                rows.append(('turn', 'torso', rot('z', shift[i, 2]) @ r[2], r[3]))
            else:
                rows.append(r)
        q = R.solve(q, rows, 300 if i == 0 else 15)
        out.append(q.copy())
    return np.array(out)


def rates(m, q, dt, smooth=.05):
    v = np.zeros((len(q), m.nv))
    for i in range(len(q)):
        a, b = max(i - 1, 0), min(i + 1, len(q) - 1)
        mujoco.mj_differentiatePos(m, v[i], (b - a) * dt, q[a], q[b])
    w = max(int(smooth / dt) | 1, 5)
    v = savgol_filter(v, w, 3, axis=0)
    return v, savgol_filter(np.gradient(v, dt, axis=0), w, 3, axis=0)


def inside(p, pts):
    """The point nearest to p in the hull of pts, drawn in by a sixth."""
    c = pts.mean(0)
    pts = c + (pts - c) * .83
    w, _ = nnls(np.r_[pts.T, 1e3 * np.ones((1, len(pts)))], np.r_[p, 1e3])
    return pts.T @ w


def settle(R, move, passes=20, smooth=.05):
    """Shift the centre of mass until the point of support stays under what stands on the floor, and turn the trunk against the swinging legs until friction can hold the twist."""
    D, shift, best = N.Dyn(R.xml), np.zeros((len(move.rows), 3)), None
    high = None
    if any(r[0] == 'height' for r in move.rows[0]):  # as high as the hips asked for, without the jitter: no bobbing in a walk
        z = []
        for q in pose(R, move):
            R.d.qpos[:] = q
            mujoco.mj_kinematics(R.m, R.d)
            mujoco.mj_comPos(R.m, R.d)
            z.append(R.d.subtree_com[1][2])
        high = np.full(len(z), np.mean(z) - .001) if move.note == 'walk' else gaussian_filter1d(z, .05 / move.dt, mode='nearest')
    for n in range(passes):
        q = pose(R, move, shift, high)
        v, a = rates(D.m, q, move.dt, smooth)
        err, h, twist = np.zeros((len(q), 2)), [], np.zeros(len(q))
        for i in range(len(q)):
            D.d.qpos[:], D.d.qvel[:], D.d.qacc[:] = q[i], v[i], a[i]
            mujoco.mj_inverse(D.m, D.d)
            f = D.d.qfrc_inverse
            pts = [x[0][:2] for x in D.points(move.touch[i])]
            h.append(D.d.subtree_com[1][2])
            if not pts or f[2] < .3 * D.mg:
                continue
            T = D.d.xmat[1].reshape(3, 3) @ f[3:6] + np.cross(D.d.xpos[1], f[:3])
            z = np.array([-T[1], T[0]]) / f[2]
            pts = np.array(pts)
            err[i] = z - inside(z, pts)
            tz = T[2] - (z[0] * f[1] - z[1] * f[0])
            hold = .5 * N.MU * f[2] * np.linalg.norm(pts - pts.mean(0), axis=1).mean()
            twist[i] = tz - np.clip(tz, -hold, hold)
        bad = float((np.abs(err[24:-24]).max(1) + .02 * np.abs(twist[24:-24])).mean())
        if best is None or bad < best[0]:
            best = bad, q, shift.copy()
        shift[:, :2] -= .8 * np.stack([sway(err[:, j], move.dt, float(np.mean(h)), periodic=False) for j in (0, 1)], 1)
        w = 2 * np.pi * np.fft.rfftfreq(2 * len(q), move.dt)
        shift[:, 2] += .6 * np.fft.irfft(np.fft.rfft(np.r_[twist, twist[::-1]]) / (UPPER * np.maximum(w, 1e-9)**2) * (w > 5.), 2 * len(q))[:len(q)]
    return best[1]


def balanced(xml, q, move, smooth=.05):
    """Share of the frames in which floor and friction can carry the body, and the torques and speeds of the joints (ape_moves_needs.Dyn, today's weights)."""
    D = N.Dyn(xml)
    v, a = rates(D.m, q, move.dt, smooth)
    keep = range(12, len(q) - 12, 2)
    f = [D.frame(q[i], v[i], a[i], move.touch[i]) for i in keep]
    gap = np.array([x[1] for x in f])
    air = np.array([x[2] for x in f])
    return float(np.mean(air | (gap < N.UNEXPLAINED))), np.array([x[0] for x in f]), v[list(keep)][:, D.dof], gap


MOVES = {'Walk upright, legs bent': lambda R, k: walk(R, k, 'bent'), 'Walk upright, legs straighter': lambda R, k: walk(R, k, 'straight'), 'Squat and rest': squat_rest, 'Knuckle walk': knuckle_walk, 'Jump': jump, 'Chest beat': chest_beat}


SHOW = {'Walk upright, legs bent': .5, 'Walk upright, legs straighter': .5, 'Squat and rest': .7, 'Knuckle walk': .5, 'Jump': .7, 'Chest beat': .5}


def film(R, clips, out, seconds=12, fps=30, size=(480, 440)):
    """All clips side by side, seen half from the front, each repeated: {title: (poses, dt, line under it)}. One side of the body is blue."""
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    m, d = mujoco.MjModel.from_xml_path(str(R.xml)), None
    d = mujoco.MjData(m)
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = .5, .5
    for g in range(m.ngeom):
        n = m.body(m.geom_bodyid[g]).name
        m.geom_rgba[g] = (.86, .88, .89, 1) if n == 'world' else (.25, .52, .85, 1) if n[:2] == 'R_' else (.93, .60, .30, 1) if n[:2] == 'L_' else (.55, .58, .62, 1)
    W, H = size
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    view, opt = mujoco.Renderer(m, H, W), mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[:2] = 1
    big, small = (ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', x) for x in (23, 16))
    with imageio.get_writer(out, fps=fps, quality=8, macro_block_size=8) as f:
        for n in range(int(seconds * fps)):
            cells = []
            for title, (q, dt, line) in clips.items():
                i = int(n / fps / dt) % len(q)
                d.qpos[:] = q[i]
                mujoco.mj_forward(m, d)
                c = mujoco.MjvCamera()
                c.lookat[:] = [d.subtree_com[1][0], 0, .25]
                c.distance, c.azimuth, c.elevation = 1.12, 125, -9
                view.update_scene(d, c, opt)
                x0 = math.floor(d.subtree_com[1][0] / .1) * .1
                for k in range(-14, 15):  # stripes every 10 cm
                    if view.scene.ngeom < view.scene.maxgeom:
                        mujoco.mjv_initGeom(view.scene.geoms[view.scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, [.0015, 1.2, .0004], [x0 + k * .1, 0, .0003], np.eye(3).ravel(), np.array([.66, .69, .72, 1], np.float32))
                        view.scene.ngeom += 1
                a = view.render().copy()
                a[(a < 3).all(-1)] = (243, 246, 247)
                im = Image.fromarray(a)
                w = ImageDraw.Draw(im)
                w.text((14, 10), title, fill=(23, 33, 38), font=big)
                w.text((14, 38), line, fill=(88, 103, 111), font=small)
                cells.append(np.array(im))
            f.append_data(np.concatenate([np.concatenate(cells[:3], 1), np.concatenate(cells[3:], 1)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    xml = str(a.model / 'ape0-rigid.xml')
    R = Robot(xml)
    a.out.mkdir(parents=True, exist_ok=True)
    clips = {}
    for name, make in MOVES.items():
        k = SHOW[name]
        mo = make(R, k)
        q = settle(R, mo)
        ok, tau, w, gap = balanced(xml, q, mo)
        ask = {g: (round(float(np.percentile(np.abs(tau[:, i]), 99)), 1), round(float(np.percentile(np.abs(w[:, i]), 99)))) for g in N.LOWER + N.UPPER for i in [[N.JOINTS.index(f'{S}_{g}') for S in 'RL']]}
        stop = {j: round(x) for j in N.JOINTS for n in [R.m.joint(j).id] for y in [np.degrees(q[:, R.m.jnt_qposadr[n]])] for x in [max(y.max() - np.degrees(R.m.jnt_range[n][1]), np.degrees(R.m.jnt_range[n][0]) - y.min())] if x > 1}
        print(f'{name} at {k:.0%}: {len(q) * mo.dt:.1f} s, floor can hold the body in {ok:.0%} of the frames | N m, rad/s', ask, '| past a stop, deg', stop, mo.note, flush=True)
        if mo.note == 'walk':  # whole cycles from the middle, so that it repeats without a jump
            c = len(q) // 4
            q = q[c:3 * c]
        clips[name] = q, mo.dt, dict(zip(MOVES, ('as apes walk upright, half speed', 'closer to how people walk, half speed', 'forearms on the knees', 'half speed', f'{mo.note}', '3.4 beats a second per hand')))[name]
    film(R, clips, a.out / 'five-moves.mp4')


if __name__ == '__main__':
    main()
