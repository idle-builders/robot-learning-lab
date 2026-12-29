"""The kept ape movement clips on the 50 cm body: joint angles over time and what the body touches.

OUTDATED movements (owner, 2026-12-29): not to be used for choosing motors or a body; kept because torques.py and robot_map.py are built on the helpers here.

Input is the source animation behind the clips (control/ape_movement/movements/moves.py, shared/plain_ape.py), not the painted video: the exact joints of
the painted clips (painted.npz, 24 fps) are that animation sampled, which check_clips() confirms clip by clip. The body is ape0-chimp
(robot/model/chimp/build.py: APE0's masses and joints, chimp proportions, 50 cm standing). Everything is scaled by leg length.

Per frame a least-squares fit puts the toes and knuckles where the ape's are (heavy weight, so planted limbs stay planted), the soles and
the trunk at the ape's angles, and hips, knees and elbows near the ape's. The robot's hips and shoulders are wider than an ape's, so
targets on the ground move outward by that difference (not in the upright walk, which would straddle); hands and feet on a pole or branch
do not. No joint stops: the angles needed are reported against today's stops.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / p) for p in ('control/ape_movement/movements', 'control/ape_movement/shared', 'control/wbc/agility')]  # the last for ape_motor_fit
import moves as M  # noqa: E402
import plain_ape as A  # noqa: E402

G = 9.81
FPS = 120.  # source samples per second of the ape's own time
DUR = 97 / 24  # s, as the clips
SMOOTH_S = .06  # s of ape time
SIDE = dict(l='R', r='L')  # the model's R_ joints sit at +y, the ape's left
LEG = .173  # hip to ankle, m
ANKLE_H = .014
STRETCH = .985
HAND = np.array([0., 0., -.143])  # knuckles in the forearm frame
TOE, HEEL, SOLE = .044, -.022, -.010  # sole in the foot frame
# soft limits of the fit in degrees, wider than any stop: they keep it on one branch (elbow and knee cannot bend backwards)
SOFT = dict(shoulder_pitch=(-70, 200, .3), shoulder_roll=(-35, 100, .3), shoulder_yaw=(-80, 80, .3), elbow=(3, 145, 3.), hip_yaw=(-50, 50, .3), hip_pitch=(-165, 50, .3),
            hip_roll=(-50, 50, .3), knee=(3, 145, 3.), ankle_pitch=(-60, 60, .3), ankle_roll=(-30, 30, .3))
# pull of each joint towards zero. The hip's order is yaw, pitch, roll: folded 90 deg, as on all fours, yaw and roll turn about the same axis and the leg's own
# twist is lost, so these two are held back harder and the knee and foot give way sideways instead
HOLD_BACK = dict(hip_yaw=.15, hip_roll=.15, shoulder_yaw=.08, shoulder_roll=.06, shoulder_pitch=.01)
HOLD = ('climb', 'climb_down', 'arm_hang', 'swing_along')  # hands hold a pole or branch


def unique(clips):
    """(move, ape) -> clips; the painted clips of one ape and movement show the same motion from other cameras and starts."""
    out = {}
    for c, m, a in zip(clips['clip'], clips['move'], clips['ape']):
        out.setdefault((str(m), str(a)), []).append(str(c))
    return out


def scale(ape):
    s = A.SPECIES[ape]
    return LEG / (s['thigh'] + s['shank'])


def source(ape, move, fps=FPS):
    s = A.SPECIES[ape]
    q, _ = A.fit(s)
    t = np.arange(int(DUR * fps)) / fps
    sks = [M.skeleton(ape, move, s, q, x) for x in t]
    if move == 'swing_along':  # the animation swaps the hanging legs in one frame at every change of hands: spread over about 0.3 s, relative to the hips
        for j in [f'{a}_{b}' for a in 'lr' for b in ('knee', 'ankle', 'toe')]:
            x = gaussian_filter1d(np.array([sk[0][j] - sk[3] for sk in sks]), .08 * fps, axis=0, mode='nearest')
            for sk, y in zip(sks, x):
                sk[0][j] = sk[3] + y
    return s, sks


def check_clips(clips):
    """(clip, move, ape, largest joint-distance error in m, start in s) of each painted clip against the source animation."""
    out, names = [], [str(n) for n in clips['names']]
    iu = np.triu_indices(len(names), 1)

    def dist(X):
        return np.linalg.norm(X[:, iu[0]] - X[:, iu[1]], axis=-1)
    fitted = {ape: A.fit(A.SPECIES[ape])[0] for ape in A.SPECIES}
    for i, c in enumerate(clips['clip']):
        ape, move = str(clips['ape'][i]), str(clips['move'][i])
        want = dist(clips['xyz'][i])

        def err(t0, n):
            sk = [M.skeleton(ape, move, A.SPECIES[ape], fitted[ape], t0 + x)[0] for x in np.arange(0, 97, n) / 24]
            return np.abs(dist(np.array([[k[j] for j in names] for k in sk])) - want[::n]).max()
        t0 = 0.
        if err(0., 12) > 1e-3:
            for h, n in ((.02, 110), (.004, 6), (.0005, 8)):
                g = np.arange(0, n) * h if h == .02 else t0 + np.arange(-n, n + 1) * h
                t0 = g[np.argmin([err(x, 12) for x in g])]
        out.append((str(c), move, ape, float(err(t0, 3)), float(t0)))
    return out


class Fit:
    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.b = {n: m.body(n).id for n in [f'{S}_{x}' for S in 'RL' for x in ('foot', 'forearm', 'shin')] + ['torso']}
        mujoco.mj_forward(m, self.d)

        def an(j):
            return self.d.xanchor[m.joint(j).id].copy()
        root = self.d.xpos[self.b['torso']]
        self.hip0 = (an('R_hip_pitch') + an('L_hip_pitch')) / 2 - root  # between the hip axes, in the torso frame
        rows = [(m.joint(f'{S}_{j}').dofadr[0], *np.radians(v[:2]), v[2]) for j, v in SOFT.items() for S in 'RL']
        self.dof, self.lo, self.hi, self.wl = (np.array(x) for x in zip(*rows))
        self.reg = np.full(m.nv, .004)
        self.reg[:6] = 0
        for j, v in HOLD_BACK.items():
            for S in 'RL':
                self.reg[m.joint(f'{S}_{j}').dofadr[0]] = v
        self.half = dict(foot=self.d.xpos[self.b['R_foot']][1], hand=an('R_elbow')[1])

    def targets(self, s, sk, move, off, w=None, dip=0.):
        """[(body, point in it, world target, weight)], [(body, rotation, weight)] at robot scale."""
        k = LEG / (s['thigh'] + s['shank'])
        w = w or {}
        J, extra, B, mid, _ = sk
        out = A.rot('z', math.atan2(-B[0, 1], B[1, 1]))[:, 1]
        P, Rt = [], []
        R0 = np.stack([-B[:, 2], B[:, 1], B[:, 0]], 1)  # torso: x forward, y left, z up the trunk
        # the robot's ankle sits lower over the ground than an ape's: hips and knees come down by the difference, or the legs would be stretched straight
        low = np.array([0, 0, 0 if move in HOLD else ANKLE_H - s.get('ankle', .30) * s['foot'] * k])
        P.append(('torso', self.hip0, mid * k + off + low - [0, 0, dip], 5.))
        Rt.append(('torso', R0, .5))
        for side, sg in (('l', 1), ('r', -1)):
            S = SIDE[side]
            wide = 0 if move.startswith('climb') or move == 'upright_walk' else sg * (self.half['foot'] - s['hips'] / 2 * k) * out
            F = extra[side].get('sole')
            if F is None:
                F = A.rot('y', extra[side]['heel'])
            P.append((f'{S}_foot', np.array([TOE, 0, SOLE]), J[f'{side}_toe'] * k + wide, w.get(f'{side}_toe', 30.)))
            Rt.append((f'{S}_foot', F, .2))
            P.append((f'{S}_shin', np.zeros(3), J[f'{side}_knee'] * k + wide + low, .3))
            wide = 0 if move in HOLD else sg * (self.half['hand'] - s['shoulders'] / 2 * k) * out
            P.append((f'{S}_forearm', HAND, J[f'{side}_hand'] * k + wide, w.get(f'{side}_hand', 30.)))
            P.append((f'{S}_forearm', np.zeros(3), J[f'{side}_elbow'] * k + wide, .3))
        return P, Rt

    def dip(self, s, sks, move, off, fps):
        """How much lower the hips must go so that no leg is stretched beyond STRETCH: a knee near straight would have to turn endlessly fast."""
        need = np.zeros(len(sks))
        for i, sk in enumerate(sks):
            P, Rt = self.targets(s, sk, move, off[i])
            hip, R = P[0][2], Rt[0][1]
            for (_, _, toe, _), (_, F, _), sg in zip((P[1], P[5]), Rt[1:], (1, -1)):
                v = hip + R @ [0, sg * .05, 0] - (toe - F @ [TOE, 0, -ANKLE_H])
                flat = np.hypot(v[0], v[1])
                need[i] = max(need[i], v[2] - np.sqrt(max((STRETCH * LEG)**2 - flat**2, .0025)))
        n = int(.05 * fps)
        return gaussian_filter1d(maximum_filter1d(need, 2 * n + 1, mode='nearest'), n / 2, mode='nearest') if move not in HOLD else need * 0

    def solve(self, q, P, Rt, neck, it):
        m, d = self.m, self.d
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        nadr = [m.joint(j).qposadr[0] for j in ('neck_yaw', 'neck_pitch')]
        ndof = [m.joint(j).dofadr[0] for j in ('neck_yaw', 'neck_pitch')]
        reg = self.reg
        for _ in range(it):
            q[nadr] = 0., neck
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for b, p, x, w in P:
                b = self.b[b]
                X = d.xpos[b] + d.xmat[b].reshape(3, 3) @ p
                mujoco.mj_jac(m, d, jp, None, X, b)
                rows.append(w * jp)
                res.append(w * (np.asarray(x) - X))
                jp = np.zeros((3, m.nv))
            for b, R, w in Rt:
                b = self.b[b]
                E = R @ d.xmat[b].reshape(3, 3).T
                v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
                n = np.linalg.norm(v)
                v = v * (math.atan2(n, (np.trace(E) - 1) / 2) / n if n > 1e-9 else 1.)
                mujoco.mj_jac(m, d, None, jr, d.xpos[b], b)
                rows.append(w * jr)
                res.append(w * v)
                jr = np.zeros((3, m.nv))
            Jm, r = np.concatenate(rows), np.concatenate(res)
            Jm[:, ndof] = 0
            cur = np.zeros(m.nv)
            cur[6:] = q[7:]
            x = cur[self.dof]
            past = np.clip(self.lo - x, 0, None) - np.clip(x - self.hi, 0, None)  # beyond a soft limit
            H, g = reg**2 + 1e-7, Jm.T @ r - reg**2 * cur
            H[self.dof] += np.where(past != 0, self.wl**2, 0)
            g[self.dof] += self.wl**2 * past
            dq = np.linalg.solve(Jm.T @ Jm + np.diag(H), g)
            dq *= min(1., .4 / max(np.abs(dq).max(), 1e-9))
            mujoco.mj_integratePos(m, q, dq, 1.)
            if np.abs(dq).max() < 1e-5:
                break
        return q

    def run(self, s, sks, move, off=None, fps=FPS):
        """qpos per frame and the distance of every fitted point from its target (order of targets())."""
        m, d = self.m, self.d
        off = np.zeros((len(sks), 3)) if off is None else off
        q = m.qpos0.copy()
        out, err = [], []
        # a limb that carries nothing gives way (weight 2) rather than pulling the trunk along; 30 while it carries, blended over 80 ms of ape time
        c = touching(s, sks, move, fps)
        n = int(.08 * fps)
        w = {}
        for part in ('l_hand', 'r_hand', 'l_toe', 'r_toe'):
            on = maximum_filter1d(np.array([bool(x[part]) for x in c], float), 2 * n + 1, mode='nearest')
            w[part] = 2 + 28 * gaussian_filter1d(on, n / 2, mode='nearest')
        dip = self.dip(s, sks, move, off, fps)
        for i, sk in enumerate(sks):
            P, Rt = self.targets(s, sk, move, off[i], {k: v[i] for k, v in w.items()}, dip[i])
            pitch = math.asin(np.clip(sk[2][2, 0], -1, 1))
            neck = -math.radians(30) * (1 - float(A.smooth(max(pitch, 0) / (math.pi / 2))))
            if i == 0:
                q[:3] = P[0][2] - Rt[0][1] @ self.hip0
                mujoco.mju_mat2Quat(q[3:7], Rt[0][1].ravel())
                for S in 'RL':
                    for j, v in (('hip_pitch', -.8), ('knee', 1.), ('ankle_pitch', -.2), ('shoulder_pitch', 2.6 if move in HOLD else .8 if pitch < 1.2 else .4),
                                 ('elbow', .4)):
                        q[m.joint(f'{S}_{j}').qposadr[0]] = v
            q = self.solve(q, P, Rt, neck, 300 if i == 0 else 12)
            out.append(q.copy())
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            err.append([np.linalg.norm(d.xpos[self.b[b]] + d.xmat[self.b[b]].reshape(3, 3) @ p - x) for b, p, x, _ in P])
        return np.array(out), np.array(err)


def touching(s, sks, move, fps=FPS):
    """Per frame what carries hands, feet and seat: '' nothing, 'floor', 'grip' (force any way), 'pole' (sole pressed against it)."""
    pts = {f'{a}_{p}': np.array([sk[0][f'{a}_{p}'] for sk in sks]) for a in 'lr' for p in ('hand', 'toe')}
    v = {k: np.linalg.norm(np.gradient(x, 1 / fps, axis=0), axis=1) for k, x in pts.items()}
    bar, out = M.bar(s)[0], []
    for i, sk in enumerate(sks):
        c = {}
        for k, x in pts.items():
            if move not in HOLD:
                c[k] = 'floor' if x[i][2] < .004 else ''
            elif k.endswith('hand'):
                c[k] = 'grip' if v[k][i] < .03 and (move.startswith('climb') or x[i][2] > bar - .01) else ''
            else:
                c[k] = 'pole' if move.startswith('climb') and v[k][i] < .03 else ''
        c['seat'] = 'floor' if move.startswith('sit') and sk[3][2] < s['r']['pelvis'][1] * .95 + .01 else ''
        out.append(c)
    return out


def rates(m, q, smooth=SMOOTH_S, fps=FPS):
    """Joint speeds and accelerations in the ape's own time."""
    v = np.zeros((len(q), m.nv))
    for i in range(len(q)):
        a, b = max(i - 1, 0), min(i + 1, len(q) - 1)
        mujoco.mj_differentiatePos(m, v[i], (b - a) / fps, q[a], q[b])
    w = max(int(smooth * fps) | 1, 5)
    v = savgol_filter(v, w, 3, axis=0)
    return v, savgol_filter(np.gradient(v, 1 / fps, axis=0), w, 3, axis=0)
