"""Retarget tracked 2D ape joints (ape_track.py) onto APE0, a kinematic reference per clip.

Side-view clips lose depth, and a chimpanzee's proportions are not APE0's, so the retarget matches directions, not
positions. Keypoints come from the human 26-joint model (hips, heels, toes) with the animal model filling joints where
it is more confident; low-confidence samples are interpolated, tracks smoothed (Savitzky-Golay), and left/right limbs
re-paired each frame to the assignment closest to the previous frame (side views swap near and far limbs).

1. Angle copy (the fit's start): the image-plane angles of trunk, thighs, shanks, feet, upper arms and forearms become
   APE0's trunk pitch, hip pitch, knee, ankle pitch, shoulder pitch and elbow (moveset.py's Pose convention, then
   moveset.to_qpos). A segment shorter than FORESHORTENED of its median image length points at the camera; its angle
   is interpolated from neighbouring frames. Knee and elbow use the fold's size (the image cannot tell its sign).
2. Ground: the local ground line is the lowest keypoint's rolling minimum over +-1 s (a panning camera or a crate the
   ape steps off does not shift it for the whole clip); a frame is contact when the ape's lowest point is within 6% of
   a leg of it, and a stretch off the ground longer than MAX_FLIGHT_S is a tracking gap, not a jump. Lying: the ape's
   core within LYING leg lengths of the ground. Scale: ape leg in pixels -> APE0's 158 mm hip-to-ankle.
3. Fit (Fitter): per frame, height, trunk pitch and the ten sagittal limb joints inside the stops, so APE0's segments
   point the ape's way, no hull point goes below the floor, the lowest point sits at the ape's ground gap and, lying,
   the trunk rests at the ape's trunk height. A hidden limb the pose models invent bends out of the floor instead of
   propping the body up; where APE0's stops stop a fold, the segment is off by what the stop costs (angle_error_fit_deg).

Forward travel is the ape's pelvis motion at the same scale, so a camera that pans to follow loses travel (known
limit). Out-of-plane motion (sideways, yaw) is not recovered. A kinematic reference: it says what the ape did, not what
APE0 can do; physics comes after.

    .venv/bin/python control/wbc/agility/ape_retarget.py --track DIR --out DIR [--only NAME ...]
"""
import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import savgol_filter

import moveset
from stickman import Pose

H = {n: i for i, n in enumerate(['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow',
                                 'r_elbow', 'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle',
                                 'r_ankle', 'head', 'neck', 'hip', 'l_big_toe', 'r_big_toe', 'l_small_toe',
                                 'r_small_toe', 'l_heel', 'r_heel'])}
A = {n: i for i, n in enumerate(['l_eye', 'r_eye', 'nose', 'neck', 'tail', 'l_shoulder', 'l_elbow', 'l_front_paw',
                                 'r_shoulder', 'r_elbow', 'r_front_paw', 'l_hip', 'l_knee', 'l_back_paw', 'r_hip',
                                 'r_knee', 'r_back_paw'])}
# joint -> (human index, animal index or None)
JOINTS = dict(nose=('nose', 'nose'), neck=('neck', 'neck'), hip=('hip', 'tail'),
              l_shoulder=('l_shoulder', 'l_shoulder'), r_shoulder=('r_shoulder', 'r_shoulder'),
              l_elbow=('l_elbow', 'l_elbow'), r_elbow=('r_elbow', 'r_elbow'), l_wrist=('l_wrist', 'l_front_paw'),
              r_wrist=('r_wrist', 'r_front_paw'), l_hip=('l_hip', 'l_hip'), r_hip=('r_hip', 'r_hip'),
              l_knee=('l_knee', 'l_knee'), r_knee=('r_knee', 'r_knee'), l_ankle=('l_ankle', 'l_back_paw'),
              r_ankle=('r_ankle', 'r_back_paw'), l_heel=('l_heel', None), r_heel=('r_heel', None),
              l_toe=('l_big_toe', None), r_toe=('r_big_toe', None))
LIMBS = [('shoulder', 'elbow', 'wrist'), ('hip', 'knee', 'ankle', 'heel', 'toe')]
THR = .35
FORESHORTENED = .5  # a segment shorter than this share of its median image length points at the camera
LYING = .4  # the ape's core (hips, neck, shoulders, nose) this close to the ground, in leg lengths, is lying
HULL_POINTS = 32  # sample points per body for the floor terms
W_FLOOR, W_HEIGHT, W_CORE, W_SMOOTH = 30., 10., 5., 1.
W_HAND = 100.  # per m: a hand the ape has on the ground against the floor
HAND_TOUCH = .3  # leg lengths: a wrist this close to the ground line has the knuckles on it (the folded hand is 0.2)
W_BALANCE = 100.  # per m: the centre of mass outside the points touching the floor, in frames the ape is on the ground
SUPPORT_TOL = .012  # m above the lowest point: a hull point this low touches (ape_needs.CONTACT_TOL)
W_SWAY = .5  # per rad: the side view cannot see a sideways sway of the pelvis over the feet, so it is nearly free
# the trunk's lean and the legs carry a move; APE0's long arms bend to fit it rather than straighten the trunk
SEG_WEIGHT = dict(trunk=3., thigh=1.5, shin=1.5, foot=.5, upper=1., fore=1.)
MAX_FLIGHT_S = .6  # a 0.45 m rise (well above APE0's) takes 0.6 s up and down


def merged(d):
    """Joint tracks (T, J, 2) and confidences (T, J): the human model, or the animal model where it is surer."""
    names = list(JOINTS)
    T = len(d['rtm_kp'])
    kp, sc = np.zeros((T, len(names), 2)), np.zeros((T, len(names)))
    for j, n in enumerate(names):
        h, a = JOINTS[n]
        kh, sh = d['rtm_kp'][:, H[h]], d['rtm_score'][:, H[h]]
        kp[:, j], sc[:, j] = kh, sh
        if a is not None:
            ka, sa = d['vit_kp'][:, A[a]], d['vit_score'][:, A[a]] * .9  # animal scores run higher; discount them
            use = sa > sh
            kp[use, j], sc[use, j] = ka[use], sa[use]
    return names, kp, sc


def fill_and_smooth(kp, sc, win=9):
    """Interpolate low-confidence samples per joint, then Savitzky-Golay smooth."""
    T = len(kp)
    t = np.arange(T)
    out = kp.copy()
    for j in range(kp.shape[1]):
        good = sc[:, j] > THR
        if good.sum() >= 4:
            for c in range(2):
                out[:, j, c] = np.interp(t, t[good], kp[good, j, c])
        out[:, j] = savgol_filter(out[:, j], min(win, T - (1 - T % 2)), 2, axis=0)
    return out


def unswap(names, kp):
    """Re-pair left/right limb chains each frame with the assignment closest to the previous frame."""
    idx = {n: i for i, n in enumerate(names)}
    for chain in LIMBS:
        L = [idx[f'l_{p}'] for p in chain]
        R = [idx[f'r_{p}'] for p in chain]
        for t in range(1, len(kp)):
            keep = np.linalg.norm(kp[t, L] - kp[t - 1, L]) + np.linalg.norm(kp[t, R] - kp[t - 1, R])
            swap = np.linalg.norm(kp[t, R] - kp[t - 1, L]) + np.linalg.norm(kp[t, L] - kp[t - 1, R])
            if swap < .7 * keep:
                kp[t, L], kp[t, R] = kp[t, R].copy(), kp[t, L].copy()
    return kp


def ang(v):
    """World angle of a 2D world vector (x forward, z up), measured from straight down toward +x."""
    return math.atan2(v[0], -v[1])


def wrap(a):
    """Angle into (-pi, pi]: joint angles are differences of image angles, which can come out a turn away."""
    return math.pi - (math.pi - a) % (2 * math.pi)


class Fitter:
    """Per-frame least squares on APE0: root height, trunk pitch and, per side, hip pitch, knee, ankle pitch, shoulder
    pitch and elbow, inside the stops. Residuals: segment directions in the side view against the ape's (SEG_WEIGHT,
    a tenth where the ape's segment is foreshortened), every hull sample point below the floor (W_FLOOR per m), the lowest point
    against the ape's ground gap (W_HEIGHT per m), lying, the trunk's lowest point against the ape's trunk height
    (W_CORE per m), and the change from the previous frame (W_SMOOTH per rad or m). Each body's convex hulls are sampled
    at HULL_POINTS points spread over them (farthest-point sampling).
    Balance: in frames the ape is on the ground, the centre of mass outside the outline of the points touching the floor
    (W_BALANCE per m). A last unknown, the sway, tilts both hips sideways (ankles keeping the soles flat) to carry the
    pelvis over one foot; the side view cannot see it (W_SWAY per rad)."""
    JOINTS = ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'elbow')
    CORE = ('torso', 'head', 'neck_yaw', 'R_pitch_link', 'L_pitch_link', 'R_yaw_link', 'L_yaw_link', 'R_roll_link',
            'L_roll_link', 'R_shoulder_pitch_link', 'L_shoulder_pitch_link', 'R_shoulder_roll_link', 'L_shoulder_roll_link')

    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.adr = [m.jnt_qposadr[m.joint(f'{M}_{j}').id] for M in 'RL' for j in self.JOINTS]
        a = lambda j: m.jnt_qposadr[m.joint(j).id]
        # sway s: R hip roll +s, L -s moves both feet to -y under the pelvis; the ankles' -s, +s keep the soles flat
        self.sway = (np.array([a('R_hip_roll'), a('L_hip_roll'), a('R_ankle_roll'), a('L_ankle_roll')]),
                     np.array([1., -1., -1., 1.]))
        smax = min(m.jnt_range[m.joint('R_ankle_roll').id][1], m.jnt_range[m.joint('R_hip_roll').id][1])
        self.bounds = (np.r_[-.2, -4 * np.pi, [m.jnt_range[m.joint(f'{M}_{j}').id][0] for M in 'RL' for j in self.JOINTS], -smax],
                       np.r_[.8, 4 * np.pi, [m.jnt_range[m.joint(f'{M}_{j}').id][1] for M in 'RL' for j in self.JOINTS], smax])
        self.mass = m.body_mass.copy()
        self.pts = {}
        for g in range(m.ngeom):
            if m.geom_group[g] != 3 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            v = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            self.pts.setdefault(m.geom_bodyid[g], []).append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        for b, v in self.pts.items():
            self.pts[b] = farthest(np.vstack(v), HULL_POINTS)
        self.core = [m.body(n).id for n in self.CORE if m.body(n).id in self.pts]
        fore = {M: m.body(f'{M}_forearm').id for M in 'RL'}
        el = {M: m.jnt_pos[m.joint(f'{M}_elbow').id] for M in 'RL'}
        self.hand = {M: self.pts[fore[M]][np.argmax(np.linalg.norm(self.pts[fore[M]] - el[M], axis=1))] for M in 'RL'}
        self.fore = fore

    def world(self, b):
        return self.pts[b] @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b]

    def pose(self, q0, x):
        q = q0.copy()
        R = np.array([[math.cos(x[1]), 0, math.sin(x[1])], [0, 1, 0], [-math.sin(x[1]), 0, math.cos(x[1])]])
        q[:3] = np.r_[q0[0], q0[1], x[0]] + R @ moveset.TORSO_FROM_PELVIS
        mujoco.mju_mat2Quat(q[3:7], R.flatten())
        q[self.adr] = x[2:2 + len(self.adr)]
        q[self.sway[0]] = self.sway[1] * x[-1]
        return q

    def com(self):
        return self.mass @ self.d.xipos / self.mass.sum()

    def segments(self, q):
        """APE0's side-view segment vectors at qpos q, keyed like the ape's."""
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        A = lambda j: d.xanchor[m.joint(j).id]
        bot = {'trunk': .5 * (A('R_shoulder_pitch') + A('L_shoulder_pitch')) - .5 * (A('R_hip_pitch') + A('L_hip_pitch'))}
        for side, M in (('L', 'R'), ('R', 'L')):  # the ape's left limbs drive the model's R limbs (moveset.to_qpos)
            hand = d.xmat[self.fore[M]].reshape(3, 3) @ self.hand[M] + d.xpos[self.fore[M]]
            bot[side, 'thigh'] = A(f'{M}_knee') - A(f'{M}_hip_pitch')
            bot[side, 'shin'] = A(f'{M}_ankle_pitch') - A(f'{M}_knee')
            bot[side, 'foot'] = d.xmat[m.body(f'{M}_foot').id].reshape(3, 3)[:, 0]
            bot[side, 'upper'] = A(f'{M}_elbow') - A(f'{M}_shoulder_pitch')
            bot[side, 'fore'] = hand - A(f'{M}_elbow')
        return bot

    def angle_error(self, Q, ape):
        """Per segment, the mean side-view angle (deg) between APE0's segment and the ape's over the clip."""
        err = {}
        for t, q in enumerate(Q):
            for k, v in self.segments(q).items():
                a = ape[k][t]
                e = math.atan2(v[0] * a[1] - v[2] * a[0], v[0] * a[0] + v[2] * a[1])
                err.setdefault(k if k == 'trunk' else k[1], []).append(abs(math.degrees(e)))
        return {k: round(float(np.mean(v)), 1) for k, v in err.items()}

    def seg_residual(self, bot, t, ape, rel):
        """Side-view segment directions against the ape's."""
        r = []
        for k, v in bot.items():
            u = v[[0, 2]] / (np.linalg.norm(v[[0, 2]]) + 1e-9)
            a = ape[k][t] / (np.linalg.norm(ape[k][t]) + 1e-9)
            w = SEG_WEIGHT['trunk'] if k == 'trunk' else SEG_WEIGHT[k[1]] * (1. if rel[k[0]][k[1]][t] else .1)
            r.append(w * (u - a))
        return r

    def extra_residual(self, x, t):
        return [[W_SWAY * x[-1]]]

    def residual(self, x, q0, t, ape, rel, height, core_h, prev, hand_h=None):
        bot = self.segments(self.pose(q0, x))
        r = self.seg_residual(bot, t, ape, rel)
        z = np.concatenate([self.world(b)[:, 2] for b in self.pts])  # world() reads the pose segments() set
        r.append(W_FLOOR * np.minimum(z, 0.))
        r.append([W_HEIGHT * (z.min() - height[t])])
        if not np.isnan(core_h[t]):
            r.append([W_CORE * (min(self.world(b)[:, 2].min() for b in self.core) - core_h[t])])
        for side, M in (('L', 'R'), ('R', 'L')):  # the ape's hand on the ground: the model's fist on the floor
            if hand_h is not None and not np.isnan(hand_h[side][t]):
                r.append([W_HAND * (self.world(self.fore[M])[:, 2].min() - hand_h[side][t])])
        if height[t] == 0.:  # on the ground: the centre of mass over what touches it
            p = np.concatenate([self.world(b) for b in self.pts])
            sup = p[p[:, 2] < z.min() + SUPPORT_TOL, :2]
            c = self.com()[:2]
            r.append([W_BALANCE * outside(c, sup)])
        r.extend(self.extra_residual(x, t))
        r.append(W_SMOOTH * (x - prev))
        return np.concatenate([np.ravel(v) for v in r])

    def run(self, Q, ape, rel, height, core_h, hand_h=None):
        from scipy.optimize import least_squares
        rel = {'L': rel['L'], 'R': rel['R']}
        out = Q.copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, Q[0, 3:7])
        x = np.r_[Q[0, 2] - (R.reshape(3, 3) @ moveset.TORSO_FROM_PELVIS)[2],
                  math.atan2(R[2], R[8]), Q[0, self.adr], 0.]
        lo, hi = self.bounds
        for t in range(len(Q)):
            mujoco.mju_quat2Mat(R, Q[t, 3:7])
            base = Q[t].copy()
            base[:2] -= (R.reshape(3, 3) @ moveset.TORSO_FROM_PELVIS)[:2]  # pose() takes the pelvis position
            start = np.r_[x[0], np.unwrap([x[1], math.atan2(R[2], R[8])])[1], Q[t, self.adr], x[-1]] if t else x
            start = np.clip(start, lo + 1e-6, hi - 1e-6)
            prev = x
            sol = least_squares(self.residual, start, bounds=(lo, hi), args=(base, t, ape, rel, height, core_h, prev, hand_h),
                                x_scale=.1, max_nfev=60)
            # the previous frame's solution also starts a second solve: limbs move little between frames
            if t:
                warm = least_squares(self.residual, np.clip(x, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                                     args=(base, t, ape, rel, height, core_h, prev, hand_h), x_scale=.1, max_nfev=60)
                sol = warm if warm.cost < sol.cost else sol
            x = sol.x
            out[t] = self.pose(base, x)
        return out

    def lowest(self, Q):
        out = np.empty(len(Q))
        for t, q in enumerate(Q):
            self.d.qpos[:] = q
            mujoco.mj_kinematics(self.m, self.d)
            out[t] = min(self.world(b)[:, 2].min() for b in self.pts)
        return out


def outline(p):
    """Convex outline of 2D points, counter-clockwise (monotone chain)."""
    p = sorted(set(map(tuple, np.round(p, 5))))
    if len(p) < 3:
        return np.array(p)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for x in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], x) <= 0:
            lo.pop()
        lo.append(x)
    for x in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], x) <= 0:
            hi.pop()
        hi.append(x)
    return np.array(lo[:-1] + hi[:-1])


def outside(c, p):
    """Distance of point c outside the convex outline of 2D points p (0 inside)."""
    h = outline(p)
    seg = lambda a, b: np.linalg.norm(c - (a + np.clip(np.dot(c - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1) * (b - a)))
    if len(h) == 1:
        return float(np.linalg.norm(c - h[0]))
    if len(h) == 2:
        return float(seg(h[0], h[1]))
    e = np.roll(h, -1, 0) - h
    if np.all(e[:, 0] * (c[1] - h[:, 1]) - e[:, 1] * (c[0] - h[:, 0]) >= 0):
        return 0.
    return float(min(seg(h[i], h[(i + 1) % len(h)]) for i in range(len(h))))


def farthest(v, n):
    """n points of v spread over it: farthest-point sampling from the lowest-index point."""
    pick = [0]
    dist = np.linalg.norm(v - v[0], axis=1)
    for _ in range(min(n, len(v)) - 1):
        pick.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(v - v[pick[-1]], axis=1))
    return v[pick]


def model_leg(model):
    """Hip pitch axis to knee to ankle pitch axis in the zero pose (main 0.158 m, ape0-chimp 0.173 m)."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    a = lambda j: d.xanchor[model.joint(j).id]
    return float(np.linalg.norm(a('R_knee') - a('R_hip_pitch')) + np.linalg.norm(a('R_ankle_pitch') - a('R_knee')))


def retarget(npz, model):
    d = np.load(npz)
    names, kp, sc = merged(d)
    kp = unswap(names, fill_and_smooth(kp, sc))
    J = lambda n: kp[:, names.index(n)]
    # world frame: x forward (the way the ape faces), z up; image y points down
    facing = np.sign(np.median(J('nose')[:, 0] - J('neck')[:, 0])) or 1.
    W = np.stack([facing * kp[..., 0], -kp[..., 1]], -1)
    Wj = lambda n: W[:, names.index(n)]
    hip_mid = .5 * (Wj('l_hip') + Wj('r_hip'))
    leg_px = np.median(np.r_[np.linalg.norm(Wj('l_hip') - Wj('l_knee'), axis=1) + np.linalg.norm(Wj('l_knee') - Wj('l_ankle'), axis=1),
                             np.linalg.norm(Wj('r_hip') - Wj('r_knee'), axis=1) + np.linalg.norm(Wj('r_knee') - Wj('r_ankle'), axis=1)])
    scale = model_leg(model) / max(leg_px, 1e-6)  # m per pixel, the model's legs for the ape's legs
    low_px = np.minimum.reduce([Wj(n)[:, 1] for n in names])  # any point: rolls and getups touch with the back
    ground = uniform_filter1d(minimum_filter1d(low_px, 49, mode='nearest'), 25, mode='nearest')  # local, +-1 s
    ground = np.minimum(ground, low_px)  # never above the ape's own lowest point
    gap = low_px - ground
    contact = gap < .06 * leg_px
    t0 = None  # a stretch off the ground longer than a ballistic flight at this size is a tracking gap, not a jump
    for t in range(len(contact) + 1):
        if t < len(contact) and not contact[t]:
            t0 = t if t0 is None else t0
        elif t0 is not None:
            if (t - t0) / 24. > MAX_FLIGHT_S:
                contact[t0:t] = True
            t0 = None
    T = len(kp)
    seg = lambda a, b: np.linalg.norm(Wj(b) - Wj(a), axis=1)
    sure = lambda a, b: seg(a, b) > FORESHORTENED * np.median(seg(a, b))  # a limb pointing at the camera has no angle
    rel = {}  # side -> segment -> per-frame: image length trustworthy
    raw = {}  # (side, angle) -> per-frame value, NaN where a segment it uses is foreshortened
    p_raw = np.array([math.atan2(*(Wj('neck')[t] - hip_mid[t])) for t in range(T)])  # forward lean +
    for s, side in (('l', 'L'), ('r', 'R')):
        A = np.full((T, 5), np.nan)
        for t in range(T):
            p = p_raw[t]
            th1 = ang(Wj(f'{s}_knee')[t] - Wj(f'{s}_hip')[t])
            th2 = ang(Wj(f'{s}_ankle')[t] - Wj(f'{s}_knee')[t])
            foot = Wj(f'{s}_toe')[t] - Wj(f'{s}_heel')[t]
            phi = math.atan2(foot[1], abs(foot[0]) + 1e-6)  # toe-up angle of the sole
            hp, kn = wrap(th1 + p), wrap(th1 - th2)
            ta = ang(Wj(f'{s}_elbow')[t] - Wj(f'{s}_shoulder')[t])
            tf = ang(Wj(f'{s}_wrist')[t] - Wj(f'{s}_elbow')[t])
            A[t] = hp, kn, wrap(p - hp + kn + phi), wrap(ta + p), wrap(tf - ta)
        thigh, shin, foot = sure(f'{s}_hip', f'{s}_knee'), sure(f'{s}_knee', f'{s}_ankle'), sure(f'{s}_heel', f'{s}_toe')
        upper, fore = sure(f'{s}_shoulder', f'{s}_elbow'), sure(f'{s}_elbow', f'{s}_wrist')
        rel[side] = dict(thigh=thigh, shin=shin, foot=foot, upper=upper, fore=fore)
        for k, ok in enumerate((thigh, thigh & shin, shin & foot, upper, upper & fore)):
            v = A[:, k]
            if ok.sum() >= 2:  # unwrap the trusted samples in order, interpolate across the rest
                v = np.interp(np.arange(T), np.nonzero(ok)[0], np.unwrap(v[ok]))
            # a knee or elbow folds one way, by at most a half turn; the image cannot tell the fold's sign, so use its size
            raw[side, k] = np.abs(np.vectorize(wrap)(v)) if k in (1, 4) else v
    poses = []
    for t in range(T):
        legs = {sd: (raw[sd, 0][t], 0., raw[sd, 1][t], raw[sd, 2][t]) for sd in 'LR'}
        arms = {sd: (raw[sd, 3][t], .12, raw[sd, 4][t]) for sd in 'LR'}
        poses.append(Pose(root=(0., 0., 0.), trunk=(p_raw[t], 0., 0.), legs=legs, arms=arms, neck=0.))
    # unwrap angles across frames so rolls keep turning instead of jumping by 2 pi
    pitch = np.unwrap([q.trunk[0] for q in poses])
    d_ = mujoco.MjData(model)
    geoms = [g for g in range(model.ngeom) if model.geom_group[g] == 3]
    verts = {}
    for g in geoms:  # collision hull vertices in the geom frame; other shapes fall back to their bounding radius
        mid = model.geom_dataid[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            verts[g] = model.mesh_vert[a:a + n]
    core = {g for g in geoms if model.body(model.geom_bodyid[g]).name in ('torso', 'head', 'neck_yaw')
            or model.body(model.geom_bodyid[g]).name.endswith('_link')}  # trunk, head, hip and shoulder links
    Q, lowest, lowest_core = [], [], []
    for t, q in enumerate(poses):
        q = Pose(root=q.root, trunk=(float(pitch[t]), 0., 0.), legs=q.legs, arms=q.arms, neck=q.neck)
        x = moveset.to_qpos(model, q)
        d_.qpos[:] = x
        mujoco.mj_kinematics(model, d_)
        lo = {g: (d_.geom_xpos[g][2] + (verts[g] @ d_.geom_xmat[g].reshape(3, 3).T)[:, 2].min()) if g in verts
              else d_.geom_xpos[g][2] - model.geom_rbound[g] for g in geoms}
        Q.append(x)
        lowest.append(min(lo.values()))
        lowest_core.append(min(lo[g] for g in core))
    Q, lowest, lowest_core = np.array(Q), np.array(lowest), np.array(lowest_core)
    # image angles wrap at +-pi: a hinge looks the same a turn later but the speed does not, so put every limited joint
    # on the turn centred on its own stops (a value a turn away is the same pose; the stops say which one APE0 can use)
    for j in range(1, model.njnt):
        if model.jnt_limited[j] and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            a, c = model.jnt_qposadr[j], model.jnt_range[j].mean()
            Q[:, a] = c + np.pi - (c + np.pi - Q[:, a]) % (2 * np.pi)
    z = -lowest + np.where(contact, 0., gap * scale)
    # lying or rolling: the far-side limbs are hidden and the pose models invent them (with high scores), which can prop
    # the body up; rest the core (trunk, head, hip and shoulder links) at the ape's own core height instead
    core_px = np.minimum.reduce([Wj(n)[:, 1] for n in ('hip', 'l_hip', 'r_hip', 'neck', 'l_shoulder', 'r_shoulder', 'nose')])
    lying = core_px - ground < LYING * leg_px
    # the tracked hips, neck and shoulders are joints inside the body: its surface lies half the trunk's depth below them
    F = Fitter(model)
    tp = F.pts[model.body('torso').id]
    depth = .5 * float(tp[:, 0].max() - tp[:, 0].min())
    core_above = np.clip((core_px - ground) * scale - depth, 0, None)
    z = np.where(lying, np.minimum(z, -lowest_core + core_above), z)
    x = (hip_mid[:, 0] - hip_mid[0, 0]) * scale
    Q[:, 0] += x
    Q[:, 2] += z
    # the fit: per frame, APE0's height, trunk pitch and sagittal limb joints that point its segments the ape's way, keep
    # every hull point above the floor, put the lowest point at the ape's ground gap and, lying, the trunk at the ape's
    # own trunk height; the angle copy above is its start
    seg_ape = {'trunk': Wj('neck') - hip_mid}
    for s, side in (('l', 'L'), ('r', 'R')):
        for k, (a, b) in dict(thigh=('hip', 'knee'), shin=('knee', 'ankle'), foot=('heel', 'toe'),
                              upper=('shoulder', 'elbow'), fore=('elbow', 'wrist')).items():
            seg_ape[side, k] = Wj(f'{s}_{b}') - Wj(f'{s}_{a}')
    height = np.where(contact, 0., gap * scale)
    core_h = np.where(lying, core_above, np.nan)
    # a hand the ape has on the ground (wrist within HAND_TOUCH leg lengths of the ground line, the knuckles below it)
    # goes on the floor: without it the copy stands on its feet alone and tips over in the knuckle-walks
    hand_h = {side: np.where(Wj(f'{s}_wrist')[:, 1] - ground < HAND_TOUCH * leg_px, 0., np.nan)
              for s, side in (('l', 'L'), ('r', 'R'))}
    copied = F.angle_error(Q, seg_ape)
    Q = F.run(Q, seg_ape, rel, height, core_h, hand_h)
    sink = np.clip(-F.lowest(Q), 0, None)  # depth any hull point reaches below the floor
    fitted = F.angle_error(Q, seg_ape)
    return dict(qpos=Q, contact=np.array(contact), lying=lying, sink=sink, angle_error_copy_deg=copied,
                angle_error_fit_deg=fitted, scale=scale, leg_px=float(leg_px), facing=float(facing),
                fit=dict(seg_ape=seg_ape, rel=rel, height=height, core_h=core_h, hand_h=hand_h))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(moveset.model_dir() / 'ape0-rigid.xml'))
    poses, meta = {}, []
    for f in sorted(a.track.glob('*.npz')):
        if a.only and f.stem not in a.only:
            continue
        r = retarget(f, model)
        # resample 24 fps -> 30 fps for the renderer
        T = len(r['qpos'])
        t_in, t_out = np.arange(T) / 24., np.arange(0, (T - 1) / 24., 1 / 30.)
        Q = np.stack([np.interp(t_out, t_in, r['qpos'][:, i]) for i in range(r['qpos'].shape[1])], 1)
        Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
        poses[f.stem] = Q
        meta.append(dict(name=f.stem, azimuth=90., props=[], contact_share=float(r['contact'].mean()),
                         lying_share=float(r['lying'].mean()), max_limb_sink_mm=float(1000 * r['sink'].max()),
                         angle_error_fit_deg=r['angle_error_fit_deg'],
                         scale_m_per_px=r['scale']))
        print(f.stem, f"{T} frames, contact {100 * r['contact'].mean():.0f}%, lying {100 * r['lying'].mean():.0f}%, "
              f"limb sink max {1000 * r['sink'].max():.0f} mm, {r['scale'] * 1000:.2f} mm/px", flush=True)
    np.savez_compressed(a.out / 'poses.npz', **poses)
    (a.out / 'moveset.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
