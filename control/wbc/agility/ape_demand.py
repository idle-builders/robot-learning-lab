"""What the chimp clips ask of a body that copies them exactly: a chimp-proportioned 50 cm planar ape, at true time.

Step after the copy review (owner 2026-12-24): the tracked clips work, APE0 main does not follow them. Its proportions are
not a chimp's (scaled to the same legs: arms 1.88 leg lengths vs 1.15, feet 0.75 vs 0.38, thigh 61% of the leg vs 46%),
its hip and knee stops are 85 and 95 deg (the chimp folds 145 and 118), and the generated videos run slow. So:

1. Proportions: per clip, the tracked segment lengths (90th percentile, the least foreshortened) relative to the leg; their
   median over the clips is the chimp body, scaled to 50 cm standing height (sole to crown, upright). Masses are APE0
   main's per segment (4.49 kg; motors dominate a hobby robot's mass layout), so only the geometry is the chimp's.
2. Time: a flight phase is ballistic. Per clip with a clean flight (feet and hands off the ground >= 0.25 s), a parabola
   through the hips gives the video's own gravity in leg lengths/s^2; the clip's time is scaled so that gravity is
   9.81 m/s^2 at the robot's leg length. Clips without a flight take the median factor (the generator's slow motion).
   Only these flights leave the ground in the copy: there its whole-body COM follows the parabola from takeoff to
   landing; in every other frame the lowest point is pinned onto the floor.
3. Exact copy: a planar MuJoCo model (root x, z, pitch; per side hip, knee, ankle, shoulder, elbow hinges, no stops). Its
   joint angles are the tracked segments' directions, the root the tracked hips at the body's scale, lifted so no point
   goes below the floor; smoothed (Savitzky-Golay, 60 ms) and differentiated twice.
4. Demand: per frame, inverse dynamics (mj_inverse) gives the generalized forces; contact forces at the points within
   CONTACT_TOL of the floor (toes, heels, hands, knees, hips, shoulders, head; friction cone MU) supply the root's share by
   non-negative least squares, and what they cannot supply is the phantom force: the part of the copy no body could do.
   Joint torque = the rest. Reported per joint: peak and RMS torque, peak speed, peak mechanical power.
5. Sweeps: playback speed (intensity 1.0 = true time, lower = slower; flights then need phantom force, shown) and the
   arm/leg length ratio at the same height (joint angles kept, the root re-lifted onto the floor).

Kinematic and quasi-physical: no simulation, no contact dynamics, no motor model; it states what an exact copy needs.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-main .venv-control/bin/python -B control/wbc/agility/ape_demand.py \
        --track .cache/work/ape-video/track --out DIR [--clips NAME ...] [--render]
"""
import argparse
import json
import math
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter1d
from scipy.optimize import nnls
from scipy.signal import savgol_filter

import ape_retarget as R

G = 9.81
HEIGHT = .50  # standing upright, sole to crown (owner 2026-12-24)
MU = .8
TOUCH = .008  # m: a point this low touches even in a frame marked as flight
CONTACT_TOL = .03  # m above the floor that still counts as touching in a stance frame (smoothing lifts it a little)
FPS = 200.
SMOOTH_S = .06
REG = .02  # NNLS penalty per contact-force unit, relative to newtons of root force
MIN_FLIGHT_S = .25  # in video time
G_MIN = 2.  # leg lengths/s^2: a slower "fall" (a get-up, a step off a crate the ground line misses) is no flight
CLIPS = ['knuckle-walk-bounce-a', 'knuckle-walk-bounce-b', 'biped-run-b', 'vertical-jump-a', 'biped-hops-a',
         'jump-down-crate-a', 'jump-down-crate-b', 'getup-belly-a', 'getup-belly-b', 'sit-stand-a', 'getup-back-a',
         'getup-back-b']
JOINTS = ('hip', 'knee', 'ankle', 'shoulder', 'elbow')
# APE0 main per segment and side (ape0-rigid.xml): thigh = hip pitch+roll links, upper arm = shoulder pitch+roll+upper
MASS = dict(torso=1.897, head=.374, thigh=.271, shin=.184, foot=.186, upper=.313, fore=.154)
# current main motors (tier3-st3025-sts3250-c047 at 11.1 V): stall Nm, no-load rad/s
MOTOR = dict(hip=('ST3025', 3.63, 8.2), knee=('ST3025', 3.63, 8.2), ankle=('ST3025', 3.63, 8.2),
             shoulder=('STS3250', 4.4, 7.3), elbow=('STS3250', 4.4, 7.3))


@dataclass
class Body:
    """Planar body, metres. Head: neck + 2 head_r above the shoulder line. Foot: heel and toe on the sole, ankle_h above."""
    trunk: float
    neck: float
    head_r: float
    thigh: float
    shin: float
    ankle_h: float
    heel: float  # sole length behind the ankle
    toe: float  # sole length ahead of the ankle
    upper: float
    fore: float

    @property
    def leg(self):
        return self.thigh + self.shin

    @property
    def height(self):
        return self.ankle_h + self.shin + self.thigh + self.trunk + self.neck + 2 * self.head_r

    def scaled(self, h=HEIGHT):
        k = h / self.height
        return Body(**{f: v * k for f, v in asdict(self).items()})

    def ratios(self):
        return {f: round(v / self.leg, 3) for f, v in asdict(self).items()}


def ape0_main():
    S = R.moveset.S
    return Body(trunk=S.trunk, neck=S.neck, head_r=S.head_r, thigh=S.thigh, shin=S.shin, ankle_h=S.ankle_h,
                heel=S.foot / 3, toe=2 * S.foot / 3, upper=S.upper_arm, fore=S.forearm)


# ---- tracking ---------------------------------------------------------------------------------------------------------

def load(clip, track):
    d = np.load(track / f'{clip}.npz')
    names, kp, sc = R.merged(d)
    kp = R.unswap(names, R.fill_and_smooth(kp, sc))
    facing = np.sign(np.median(kp[:, names.index('nose'), 0] - kp[:, names.index('neck'), 0])) or 1.
    W = np.stack([facing * kp[..., 0], -kp[..., 1]], -1)  # x forward, z up, pixels
    return {n: W[:, i] for i, n in enumerate(names)}


def mid(P, a):
    return .5 * (P[f'l_{a}'] + P[f'r_{a}'])


def seglen(P, a, b, sides='lr'):
    return np.concatenate([np.linalg.norm(P[f'{s}_{b}'] - P[f'{s}_{a}'], axis=1) for s in sides])


def proportions(P):
    """Segment lengths in pixels (90th percentile over frames and sides: the least foreshortened view)."""
    q = lambda v: float(np.percentile(v, 90))
    cross = lambda u, w: u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    sole = np.concatenate([np.abs(cross(P[f'{s}_toe'] - P[f'{s}_heel'], P[f'{s}_ankle'] - P[f'{s}_heel']))
                           / np.maximum(np.linalg.norm(P[f'{s}_toe'] - P[f'{s}_heel'], axis=1), 1e-6) for s in 'lr'])
    foot = q(seglen(P, 'heel', 'toe'))
    return dict(trunk=q(np.linalg.norm(mid(P, 'shoulder') - mid(P, 'hip'), axis=1)),
                head=q(np.linalg.norm(P['nose'] - mid(P, 'shoulder'), axis=1)),
                thigh=q(seglen(P, 'hip', 'knee')), shin=q(seglen(P, 'knee', 'ankle')), ankle_h=q(sole), foot=foot,
                upper=q(seglen(P, 'shoulder', 'elbow')), fore=q(seglen(P, 'elbow', 'wrist')))


def chimp_body(props):
    """Median proportions over clips -> Body at HEIGHT. Head: the nose sits about neck + head_r above the shoulders,
    with a short chimp neck of half a head radius."""
    leg = np.array([p['thigh'] + p['shin'] for p in props])
    r = {k: float(np.median([p[k] for p in props] / leg)) for k in props[0]}
    head_r = r['head'] / 1.5
    b = Body(trunk=r['trunk'], neck=.5 * head_r, head_r=head_r, thigh=r['thigh'], shin=r['shin'],
             ankle_h=r['ankle_h'], heel=r['foot'] / 3, toe=2 * r['foot'] / 3, upper=r['upper'], fore=r['fore'])
    return b.scaled()


def ground_and_contact(low, leg_px):
    ground = np.minimum(minimum_filter1d(low, 49, mode='nearest'), low)
    return ground, low - ground < .06 * leg_px


def video_gravity(P):
    """Gravity in leg lengths per (video s)^2 from each clean flight: a parabola through the hip height."""
    leg_px = float(np.median(seglen(P, 'hip', 'knee') + seglen(P, 'knee', 'ankle')))
    low = np.min(np.stack([v[:, 1] for v in P.values()]), 0)
    ground, contact = ground_and_contact(low, leg_px)
    hip = mid(P, 'hip')[:, 1]
    out, t = [], 0
    while t < len(contact):
        if contact[t]:
            t += 1
            continue
        s = t
        while t < len(contact) and not contact[t]:
            t += 1
        if (t - s) / 24. < MIN_FLIGHT_S or (low[s:t] - ground[s:t]).max() < .2 * leg_px:
            continue
        tt = np.arange(s + 1, t - 1) / 24.
        z = hip[s + 1:t - 1] / leg_px
        a, b, c = np.polyfit(tt, z, 2)
        resid = float(np.std(z - np.polyval([a, b, c], tt)))
        if -2 * a > G_MIN and resid < .05:
            out.append(dict(frames=(s, t), start_s=round(s / 24., 2), flight_s=round((t - s) / 24., 2), g_legs=round(-2 * a, 2),
                            fit_resid_legs=round(resid, 3)))
    return out


# ---- the planar model ------------------------------------------------------------------------------------------------

def mjcf(B):
    """Planar body: every hinge about +y, angles 0 = segment hanging straight down (trunk: straight up)."""
    rod = lambda name, L, m: (f'<geom name="{name}" type="capsule" fromto="0 0 0 0 0 {-L:.4f}" size=".008" mass="{m}"/>')
    leg = lambda s, y: f'''
      <body name="{s}thigh" pos="0 {y} 0"><joint name="{s}hip"/>{rod(s + 'thigh_g', B.thigh, MASS['thigh'])}
        <body name="{s}shin" pos="0 0 {-B.thigh:.4f}"><joint name="{s}knee"/>{rod(s + 'shin_g', B.shin, MASS['shin'])}
          <body name="{s}foot" pos="0 0 {-B.shin:.4f}"><joint name="{s}ankle"/>
            <geom type="box" pos="{(B.toe - B.heel) / 2:.4f} 0 {-B.ankle_h / 2:.4f}" size="{(B.toe + B.heel) / 2:.4f} .02 {B.ankle_h / 2:.4f}" mass="{MASS['foot']}"/>
            <site name="{s}heel" pos="{-B.heel:.4f} 0 {-B.ankle_h:.4f}"/><site name="{s}toe" pos="{B.toe:.4f} 0 {-B.ankle_h:.4f}"/>
          </body><site name="{s}knee" pos="0 0 0"/>
        </body><site name="{s}hip" pos="0 0 0"/>
      </body>'''
    arm = lambda s, y: f'''
      <body name="{s}upper" pos="0 {y} {B.trunk:.4f}"><joint name="{s}shoulder"/>{rod(s + 'upper_g', B.upper, MASS['upper'])}
        <body name="{s}fore" pos="0 0 {-B.upper:.4f}"><joint name="{s}elbow"/>{rod(s + 'fore_g', B.fore, MASS['fore'])}
          <site name="{s}hand" pos="0 0 {-B.fore:.4f}"/><site name="{s}elbow" pos="0 0 0"/>
        </body><site name="{s}shoulder" pos="0 0 0"/>
      </body>'''
    head_z = B.trunk + B.neck + B.head_r
    return f'''<mujoco><option gravity="0 0 -{G}" timestep=".005"/>
  <default><joint type="hinge" axis="0 1 0" limited="false" armature="0"/><geom contype="0" conaffinity="0" density="0"/></default>
  <worldbody><body name="trunk"><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/>
    <joint name="pitch"/>
    <geom type="box" pos="0 0 {.4 * B.trunk:.4f}" size=".05 .06 {.5 * B.trunk:.4f}" mass="{MASS['torso']}"/>
    <geom type="sphere" pos="0 0 {head_z:.4f}" size="{B.head_r:.4f}" mass="{MASS['head']}"/>
    <site name="pelvis" pos="0 0 0"/><site name="neck" pos="0 0 {B.trunk:.4f}"/><site name="head" pos="0 0 {head_z + B.head_r:.4f}"/>
    <site name="chin" pos="0 0 {head_z - B.head_r:.4f}"/>
    {leg('l', .04)}{leg('r', -.04)}{arm('l', .07)}{arm('r', -.07)}
  </body></worldbody></mujoco>'''


CONTACT_SITES = [f'{s}{p}' for s in 'lr' for p in ('toe', 'heel', 'hand', 'knee', 'elbow')] + ['pelvis', 'neck', 'chin', 'head']


class Model:
    def __init__(self, B):
        self.B = B
        self.m = mujoco.MjModel.from_xml_string(mjcf(B))
        self.d = mujoco.MjData(self.m)
        self.q = {self.m.joint(j).name: self.m.jnt_qposadr[j] for j in range(self.m.njnt)}
        self.sites = [self.m.site(n).id for n in CONTACT_SITES]

    def lowest(self, qpos):
        out = np.empty(len(qpos))
        for t, x in enumerate(qpos):
            self.d.qpos[:] = x
            mujoco.mj_kinematics(self.m, self.d)
            out[t] = min(self.d.site_xpos[s][2] for s in self.sites)
        return out

    def com(self, qpos):
        """Whole-body COM (x, z) per frame."""
        out = np.empty((len(qpos), 2))
        for t, x in enumerate(qpos):
            self.d.qpos[:] = x
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            out[t] = self.d.subtree_com[1][[0, 2]]
        return out


def rot_down(v):
    """Hinge angle (about +y) that turns straight down into v (x, z)."""
    return np.arctan2(-v[..., 0], -v[..., 1])


def angles(P, scale):
    """Per-frame qpos of the planar body: segment directions from the tracked points (foreshortened ones interpolated)."""
    T = len(P['nose'])
    hip, sh = mid(P, 'hip'), mid(P, 'shoulder')
    up = sh - hip
    pitch = np.unwrap(np.arctan2(up[:, 0], up[:, 1]))  # rotation about +y turning straight up into the trunk
    cols = dict(x=(hip[:, 0] - hip[0, 0]) * scale, z=hip[:, 1] * scale, pitch=pitch)

    def direction(a, b, s):
        v = P[f'{s}_{b}'] - P[f'{s}_{a}']
        L = np.linalg.norm(v, axis=1)
        th = np.unwrap(rot_down(v))
        ok = L > R.FORESHORTENED * np.median(L)
        t = np.arange(T)
        return np.interp(t, t[ok], th[ok]) if ok.sum() > 4 else th

    for s in 'lr':
        th = direction('hip', 'knee', s)
        sh_ = direction('knee', 'ankle', s)
        sole = P[f'{s}_toe'] - P[f'{s}_heel']
        ft = np.unwrap(np.arctan2(-sole[:, 1], sole[:, 0]))  # about +y: x axis turned toward -z is positive
        ua = direction('shoulder', 'elbow', s)
        fa = direction('elbow', 'wrist', s)
        cols[f'{s}hip'] = th - pitch
        cols[f'{s}knee'] = sh_ - th
        cols[f'{s}ankle'] = ft - sh_
        cols[f'{s}shoulder'] = ua - pitch
        cols[f'{s}elbow'] = fa - ua
    return cols


def copy_clip(P, M, time_factor, flights):
    """qpos (FPS) of the exact copy: tracked angles, hips at scale, lifted onto the floor; true time."""
    leg_px = float(np.median(seglen(P, 'hip', 'knee') + seglen(P, 'knee', 'ankle')))
    scale = M.B.leg / leg_px
    cols = angles(P, scale)
    T = len(P['nose'])
    Q = np.zeros((T, M.m.nq))
    for n, v in cols.items():
        Q[:, M.q[n]] = v
    for n in M.q:  # unwrapped angles may sit a turn away; bring each joint's median into (-pi, pi]
        if n not in ('x', 'z'):
            Q[:, M.q[n]] -= 2 * np.pi * np.round(np.median(Q[:, M.q[n]]) / (2 * np.pi))
    # floor: only the clean ballistic flights (video_gravity) leave the ground; in every other frame the lowest point is
    # pinned onto the floor (walks, get-ups and landings always have a hand, foot or the back on it)
    low = M.lowest(Q)
    near = np.ones(T, bool)
    for f in flights:
        near[f['frames'][0]:f['frames'][1]] = False
    t = np.arange(T)
    Q[:, M.q['z']] -= np.interp(t, t[near], low[near])
    # resample to true time; in each flight the whole-body COM follows the parabola from takeoff to landing (the copy's
    # limbs move as tracked, the body as a whole is ballistic)
    t = np.arange(T) / 24. * time_factor
    s = np.arange(0, t[-1], 1 / FPS)
    q = CubicSpline(t, Q)(s)
    air = np.interp(s, t, (~near).astype(float)) > .5
    for f0, f1 in runs(air):
        f0, f1 = max(f0 - 1, 0), min(f1, len(q) - 1)
        c = M.com(q[f0:f1 + 1])
        tau_ = np.arange(f1 - f0 + 1) / FPS
        D = tau_[-1]
        vz = (c[-1, 1] - c[0, 1] + G * D * D / 2) / D
        bal = np.stack([c[0, 0] + (c[-1, 0] - c[0, 0]) * tau_ / D, c[0, 1] + vz * tau_ - G * tau_ ** 2 / 2], 1)
        q[f0:f1 + 1, M.q['x']] += bal[:, 0] - c[:, 0]
        q[f0:f1 + 1, M.q['z']] += bal[:, 1] - c[:, 1]
    w = int(SMOOTH_S * FPS) | 1
    q = savgol_filter(q, w, 3, axis=0)
    q[:, M.q['z']] -= np.minimum(M.lowest(q), 0)  # smoothing must not push anything below the floor
    v = np.gradient(q, 1 / FPS, axis=0)
    a = np.gradient(v, 1 / FPS, axis=0)
    return q, v, a, ~air


def runs(mask):
    """(start, end) of each run of True."""
    out, t = [], 0
    while t < len(mask):
        if mask[t]:
            s = t
            while t < len(mask) and mask[t]:
                t += 1
            out.append((s, t))
        t += 1
    return out


def demand(M, q, v, a, stance):
    """Joint torques with contact forces taken by NNLS; phantom root force where contacts cannot supply it. Contacts:
    in stance frames, the points within CONTACT_TOL of the floor; none in flight."""
    m, d = M.m, M.d
    nv = m.nv
    tau = np.zeros((len(q), nv))
    phantom = np.zeros(len(q))
    ncontact = np.zeros(len(q), int)
    jac = np.zeros((3, nv))
    for t in range(len(q)):
        d.qpos[:], d.qvel[:], d.qacc[:] = q[t], v[t], a[t]
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse.copy()
        cols = []
        for s in M.sites:
            z = d.site_xpos[s][2]
            if z < CONTACT_TOL and (stance[t] or z < TOUCH):  # flight frames: only a point smoothing left on the floor
                mujoco.mj_jacSite(m, d, jac, None, s)
                for fx in (-MU, MU):  # friction cone edges in the x-z plane
                    cols.append(jac[0] * fx + jac[2] * 1.)
        f_gen = np.zeros(nv)
        if cols:
            A = np.array(cols).T  # nv x k
            # smallest forces that carry the root: a light penalty keeps two feet from squeezing each other
            k = A.shape[1]
            coef, _ = nnls(np.r_[A[:3], REG * np.eye(k)], np.r_[need[:3], np.zeros(k)])
            f_gen = A @ coef
            ncontact[t] = len(cols) // 2
        rest = need - f_gen
        phantom[t] = np.linalg.norm(rest[:2])  # x, z root force no contact could give (the pitch moment is left out)
        tau[t] = rest
    return tau, phantom, ncontact


def summarise(M, q, v, tau, phantom):
    mg = sum(MASS[k] for k in ('torso', 'head')) + 2 * sum(MASS[k] for k in ('thigh', 'shin', 'foot', 'upper', 'fore'))
    mg *= G
    out = {}
    for j in JOINTS:
        ids = [M.m.jnt_dofadr[M.m.joint(f'{s}{j}').id] for s in 'lr']
        T = np.abs(tau[:, ids])
        W = np.abs(v[:, ids])
        P = np.abs(tau[:, ids] * v[:, ids])
        stall, w0 = MOTOR[j][1:]
        over = (T / stall + W / w0 > 1).any(1)  # outside the current motor's straight torque-speed line
        out[j] = dict(peak_torque_Nm=round(float(T.max()), 2), p95_torque_Nm=round(float(np.percentile(T, 95)), 2),
                      rms_torque_Nm=round(float(np.sqrt((T ** 2).mean())), 2), peak_speed_rad_s=round(float(W.max()), 1),
                      p95_speed_rad_s=round(float(np.percentile(W, 95)), 1), peak_power_W=round(float(P.max()), 1),
                      share_outside_current_motor=round(float(over.mean()), 3))
    out['phantom'] = dict(peak_body_weights=round(float(phantom.max() / mg), 2),
                          mean_body_weights=round(float(phantom.mean() / mg), 3),
                          share_over_10pct=round(float((phantom > .1 * mg).mean()), 3))
    return out


def with_arm_leg(B, k):
    """Arm/leg ratio scaled by k at the same standing height: arms x sqrt(k), legs / sqrt(k), trunk absorbs the rest."""
    a, l = math.sqrt(k), 1 / math.sqrt(k)
    b = replace(B, upper=B.upper * a, fore=B.fore * a, thigh=B.thigh * l, shin=B.shin * l)
    return replace(b, trunk=b.trunk + B.height - b.height)


def render(M, q, path, overlay=None):
    import cv2
    import imageio.v2 as imageio
    m, d = M.m, M.d
    names = ['pelvis', 'neck', 'head'] + [f'{s}{p}' for s in 'lr' for p in ('hip', 'knee', 'heel', 'toe', 'shoulder', 'elbow', 'hand')]
    sid = {n: m.site(n).id for n in names}
    W, H, px = 640, 360, 900.
    frames = []
    x0 = q[:, M.q['x']]
    for t in range(0, len(q), int(FPS / 30)):
        d.qpos[:] = q[t]
        mujoco.mj_kinematics(m, d)
        img = np.full((H, W, 3), 250, np.uint8)
        cx = x0[t]
        P = {n: (int(W / 2 + (d.site_xpos[i][0] - cx) * px), int(H - 40 - d.site_xpos[i][2] * px)) for n, i in sid.items()}
        cv2.line(img, (0, H - 40), (W, H - 40), (120, 120, 120), 2)
        for k in range(-10, 11):
            gx = int(W / 2 + (math.floor(cx * 10) / 10 + k / 10 - cx) * px)
            cv2.line(img, (gx, H - 40), (gx, H - 32), (120, 120, 120), 1)
        for s, c in (('l', (168, 111, 31)), ('r', (31, 87, 180))):
            for a, b in (('hip', 'knee'), ('heel', 'toe'), ('shoulder', 'elbow'), ('elbow', 'hand')):
                cv2.line(img, P[s + a], P[s + b], c, 4, cv2.LINE_AA)
            d.qpos[:] = q[t]
            ank = d.xpos[m.body(f'{s}foot').id]
            A = (int(W / 2 + (ank[0] - cx) * px), int(H - 40 - ank[2] * px))
            for e in (P[s + 'knee'], P[s + 'heel'], P[s + 'toe']):
                cv2.line(img, A, e, c, 4, cv2.LINE_AA)
        cv2.line(img, P['pelvis'], P['neck'], (40, 40, 40), 6, cv2.LINE_AA)
        cv2.circle(img, ((P['neck'][0] + P['head'][0]) // 2 + 0, (P['neck'][1] + P['head'][1]) // 2), int(M.B.head_r * px), (40, 40, 40), 3, cv2.LINE_AA)
        cv2.putText(img, f'{t / FPS:4.2f} s  10 cm ticks', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (60, 60, 60), 1, cv2.LINE_AA)
        frames.append(img)
    if overlay is not None and overlay.exists():
        vid = [f for f in imageio.get_reader(overlay)]
        n = len(frames)
        frames = [np.concatenate([cv2.resize(vid[min(int(i * len(vid) / n), len(vid) - 1)], (W, H)), f], 1)
                  for i, f in enumerate(frames)]
    w = imageio.get_writer(path, fps=30, codec='libx264', quality=6, macro_block_size=8)
    for f in frames:
        w.append_data(f)
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--clips', nargs='*', default=CLIPS)
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tracks = {c: load(c, a.track) for c in a.clips}
    props = {c: proportions(P) for c, P in tracks.items()}
    B = chimp_body(list(props.values()))
    M = Model(B)
    flights = {c: video_gravity(P) for c, P in tracks.items()}
    g_all = [f['g_legs'] for fl in flights.values() for f in fl]
    g_med = float(np.median(g_all)) if g_all else G / B.leg
    g_robot = G / B.leg  # leg lengths / s^2 at the robot's size
    report = dict(body=dict(chimp=asdict(B), chimp_ratios=B.ratios(), ape0_main=asdict(ape0_main()),
                            ape0_main_ratios=ape0_main().ratios(), height_m=HEIGHT, mass_kg=round(
                                MASS['torso'] + MASS['head'] + 2 * sum(MASS[k] for k in ('thigh', 'shin', 'foot', 'upper', 'fore')), 3)),
                  per_clip_proportions={c: {k: round(v / (p['thigh'] + p['shin']), 3) for k, v in p.items()} for c, p in props.items()},
                  flights=flights, video_gravity_median_legs_s2=round(g_med, 2), robot_gravity_legs_s2=round(g_robot, 2),
                  moves={}, sweeps=dict(intensity={}, arm_leg={}))
    for c, P in tracks.items():
        g_v = float(np.median([f['g_legs'] for f in flights[c]])) if flights[c] else g_med
        tf = math.sqrt(g_v / g_robot)  # robot seconds per video second
        q, v, acc, st = copy_clip(P, M, tf, flights[c])
        tau, ph, nc = demand(M, q, v, acc, st)
        s = summarise(M, q, v, tau, ph)
        s.update(time_factor=round(tf, 3), time_from='own flight' if flights[c] else 'median flight',
                 duration_s=round(len(q) / FPS, 2), contact_free_share=round(float((nc == 0).mean()), 3))
        report['moves'][c] = s
        print(c, f"x{tf:.2f} time, {s['duration_s']} s;", ' '.join(f"{j} {s[j]['peak_torque_Nm']}Nm/{s[j]['peak_speed_rad_s']}rad/s"
                                                                   for j in JOINTS), f"phantom peak {s['phantom']['peak_body_weights']} bw", flush=True)
        np.savez_compressed(a.out / f'{c}.npz', qpos=q, qvel=v, tau=tau, phantom=ph, fps=FPS)
        if a.render:
            render(M, q, a.out / f'{c}.mp4', a.track / f'{c}-overlay.mp4')
        for k in (1., .8, .6, .4):
            qi, vi, ai, si = copy_clip(P, M, tf / k, flights[c])
            ti, pi, _ = demand(M, qi, vi, ai, si)
            report['sweeps']['intensity'].setdefault(str(k), {})[c] = summarise(M, qi, vi, ti, pi)
        for k in (.7, .85, 1., 1.15, 1.3):
            Mk = Model(with_arm_leg(B, k))
            qk, vk, ak, sk = copy_clip(P, Mk, tf, flights[c])
            tk, pk, _ = demand(Mk, qk, vk, ak, sk)
            report['sweeps']['arm_leg'].setdefault(str(k), {})[c] = summarise(Mk, qk, vk, tk, pk)
    (a.out / 'demand.json').write_text(json.dumps(report, indent=1) + '\n')
    (a.out / 'chimp-body.xml').write_text(mjcf(B))


if __name__ == '__main__':
    main()
