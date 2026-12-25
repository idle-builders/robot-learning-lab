"""Chimp motion capture from generated split-screen clips: one realistic chimp skeleton model, its joint curves and the
cameras fitted to every view's tracked joints at once (owner, 2026-12-25; plan and results:
docs/research/chimp-motion-capture.md).

Model:
- Skeleton: pelvis root (position, yaw-roll-pitch), chest (3 joints), head (2), per arm a shoulder ball joint, elbow,
  and wrist flexion and deviation, per leg a hip ball joint, knee, ankle pitch and roll: NS = 35 states per frame. A
  ball joint is a rotation vector from the middle of its range (BALL), so its singularity points where the limb cannot
  go; any order of three angles locks somewhere the ape does go (arm forward, or raised sideways). Its limits are a
  cone about that middle and a twist range (soft, SIGMA_CONE).
- Keypoints are two trackers' own landmarks, kept apart (they mark different anatomy): the human model (RTMPose
  halpe26: pelvis centre, wrist, ankle, heel, big toe) and the animal model (ViTPose APT-36K: tail base, front paw =
  knuckles, back paw = mid-foot). Hips, knees and shoulders carry the same name in both but sit steadily apart (hip
  9-20% of a leg), so each tracker's point has its own fitted place along the limb (OFFSETS), the same left and right.
  Raw tracks, a sample below THR confidence weighs nothing.
- Bones: one skeleton per video set (its views are one chimp), pulled to one consensus skeleton for all sets
  (SIGMA_SET), the consensus pulled to Schoonaert et al. 2007's immature chimpanzee proportions (LIT, SIGMA_LIT). Both
  the consensus leg and each clip's leg (thigh + shank) are anchored to unit length so only proportions vary.
- Joint limits: hard bounds (LIMITS), cones for the ball joints; no published chimpanzee range-of-motion table was found, so they are generous
  anatomical guesses.
- Motion model (a Kalman smoother's, solved over whole clips at once): each state's second difference per frame is
  penalised, looser for fast distal joints (SIGMA_ACC).
- Cameras: pinhole, a scale, an offset and an inverse camera distance q = 1/D (leg units) per view, camera-frame
  elevation and roll (side roll tightly pinned as the world tilt gauge) plus front-view azimuth yaw (the side camera's
  yaw defines the world's x, forward); keypoint residuals are normalised by each view's fixed initial leg scale; the
  front view's time offset is ape_multiview.align's whole frames plus a fitted fraction.
- Left/right and cross-view consistency: left/right is assigned per view, tracker, frame and limb by the fit itself
  (fit, relabel to the better pairing, refit; EM_ROUNDS). After each EM round, limbs flagged 'generator' (both trackers
  agree within each view on the shared joints, yet no single 3D pose satisfies both views) are down-weighted in both
  views so the motion prior bridges them instead of averaging into a pose that matches neither panel.
- Floor: a level plane at a fitted height, a smooth penalty below it, and in the side copy's contact frames the lowest
  foot or hand point on it. Robust (pseudo-Huber) loss on the tracked points only.

Report (OUT/mocap/fit.json): tracking error per view and tracker (median and 90th percentile, % of the leg), per
joint, per-limb attribution ('ok' / 'tracker' / 'generator' shares, 'generator' frame ranges, mean confidence),
convergence, joints and bones at a bound, the fitted cameras and time offsets; OUT/mocap/<move>-chimp3d.npz holds the
fitted 3D points, states and per-frame per-limb confidence.

    .venv-control/bin/python -B control/wbc/agility/chimp_mocap.py --track .cache/work/ape-video/multiview/track \
        --out .cache/work/chimp/multiview --moves biped-hops ...

The solver's own error on known motion: chimp_mocap_check.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

import ape_multiview as MV
import ape_retarget as R

THR = .35
# model points; each tracker channel names the model point it marks
SIDES = ('l', 'r')
OFFSETS = [f'{j}_{t}' for j in ('shoulder', 'hip', 'knee') for t in 'ha']  # h: human model's point, a: animal model's
LIMB_PTS = ('shoulder', 'elbow', 'wrist', 'paw', 'hip', 'knee', 'ankle', 'heel', 'toe', 'back_paw', *OFFSETS)
PTS = ['nose', 'neck', 'pelvis', 'tail'] + [f'{s}_{p}' for s in SIDES for p in LIMB_PTS]
PI_ = {n: i for i, n in enumerate(PTS)}
HUMAN = dict(nose='nose', neck='neck', pelvis='hip', **{f'{s}_{p}': f'{s}_{q}' for s in SIDES for p, q in (
    ('shoulder_h', 'shoulder'), ('elbow', 'elbow'), ('wrist', 'wrist'), ('hip_h', 'hip'), ('knee_h', 'knee'),
    ('ankle', 'ankle'), ('heel', 'heel'), ('toe', 'big_toe'))})
ANIMAL = dict(nose='nose', neck='neck', tail='tail', **{f'{s}_{p}': f'{s}_{q}' for s in SIDES for p, q in (
    ('shoulder_a', 'shoulder'), ('elbow', 'elbow'), ('paw', 'front_paw'), ('hip_a', 'hip'), ('knee_a', 'knee'),
    ('back_paw', 'back_paw'))})
CHANNELS = (('human', 'rtm', R.H, HUMAN), ('animal', 'vit', R.A, ANIMAL))
CHAINS = (('shoulder_h', 'shoulder_a', 'elbow', 'wrist', 'paw'),
          ('hip_h', 'hip_a', 'knee_h', 'knee_a', 'ankle', 'heel', 'toe', 'back_paw'))
LIMBS = ('l_arm', 'r_arm', 'l_leg', 'r_leg')
# the points both trackers mark, (human's, animal's)
LIMB_SHARED = {f'{s}_{k}': tuple((f'{s}_{a}', f'{s}_{b}') for a, b in v) for s in SIDES for k, v in dict(
    arm=(('shoulder_h', 'shoulder_a'), ('elbow', 'elbow')), leg=(('hip_h', 'hip_a'), ('knee_h', 'knee_a'))).items()}
LIMB_DISTAL = {f'{s}_{k}': tuple(f'{s}_{p}' for p in ch[2:])
               for s in SIDES for k, ch in zip(('arm', 'leg'), CHAINS)}
PT_LIMB = {PI_[pt]: l for l, limb in enumerate(LIMBS) for pt in LIMB_DISTAL[limb]}
TRACKER_THR, GEN_THR, GEN_DOWNWEIGHT = .15, .18, .01

# bone lengths in leg units (consensus thigh + shin = 1): start, low, high
BONES = dict(hw=(.12, .03, .4), px=(0., -.25, .25), pz=(0., -.25, .25), tx=(-.1, -.4, .2), tz=(0., -.3, .3),
             trunk=(1., .5, 1.6), sw=(.18, .05, .45), sd=(.05, -.15, .3), head_f=(.15, 0., .45), head_u=(.15, -.1, .45),
             upper=(.53, .3, .9), fore=(.54, .3, .9), paw=(.2, .05, .5), thigh=(.51, .3, .7), shin=(.49, .3, .7),
             heel=(.08, 0., .25), toe=(.25, .05, .5), mid=(.15, 0., .4), foot_h=(.06, 0., .2),
             **{o: (0., -.3, .3) for o in OFFSETS})  # up the limb from the joint
SIGMA_OFFSET = .08
BN = list(BONES)
BI = {n: i for i, n in enumerate(BN)}
B0 = np.array([BONES[n][0] for n in BN])
# Schoonaert et al. 2007 (J Anat 210:518, PMC2375742) Table 2, immature chimpanzees (n=14, under 12 years), % of
# stature (trunk + thigh + shank), over the leg (thigh + shank, 51.15%). Trunk: acromion to greater trochanter (here
# trunk - sd). Foot (heel to digit III tip) left out: the human model's toe is the big toe. No breadths published.
LIT = dict(thigh=26.17 / 51.15, shin=24.98 / 51.15, upper=27.08 / 51.15, fore=27.75 / 51.15,
           shoulder_to_hip=48.84 / 51.15)
SIGMA_LIT, SIGMA_SET = .08, .05

PI = np.pi
STATE = [('x', -50, 50), ('y', -50, 50), ('z', -50, 50), ('yaw', -4 * PI, 4 * PI), ('roll', -PI, PI),
         ('pitch', -4 * PI, 4 * PI), ('sp_pitch', -.6, 1.2), ('sp_roll', -.5, .5), ('sp_yaw', -.7, .7),
         ('head_pitch', -.8, .8), ('head_yaw', -1.2, 1.2)]
for s in SIDES:
    STATE += [(f'{s}_sh_{k}', -2.8, 2.8) for k in 'xyz']
    STATE += [
              (f'{s}_elbow', 0., 2.6), (f'{s}_wr_flex', -1.5, 1.5), (f'{s}_wr_dev', -.8, .8),
              (f'{s}_hip_x', -2.8, 2.8), (f'{s}_hip_y', -2.8, 2.8), (f'{s}_hip_z', -2.8, 2.8),
              (f'{s}_knee', 0., 2.7), (f'{s}_ank_pitch', -.9, .9), (f'{s}_ank_roll', -.5, .5)]
# ball joints: middle of the range as flexion and abduction, largest swing from it, largest twist (rad)
BALL = dict(sh=(1.2, .6, 2.1, 1.7), hip=(1.1, .3, 1.5, 1.))
SIGMA_CONE = .1
S = {n: i for i, (n, *_) in enumerate(STATE)}
NS = len(STATE)
LIMITS = np.array([[lo, hi] for _, lo, hi in STATE])
# motion model, per frame^2 at 24 fps: root position (legs), root and chest angles, head, proximal, distal (rad)
_acc = {'x': .05, 'y': .05, 'z': .05, 'yaw': .08, 'roll': .08, 'pitch': .08, 'sp_pitch': .1, 'sp_roll': .1,
        'sp_yaw': .1, 'head_pitch': .15, 'head_yaw': .15}
for s in SIDES:
    _acc.update({f'{s}_{j}_{k}': .3 for j in ('sh', 'hip') for k in 'xyz'})
    _acc.update({f'{s}_elbow': .45, f'{s}_wr_flex': .5, f'{s}_wr_dev': .5, f'{s}_knee': .4,
                 f'{s}_ank_pitch': .4, f'{s}_ank_roll': .3})
SIGMA_ACC = np.array([_acc[n] for n, *_ in STATE])
# weak pull to neutral for redundant / low-leverage joints (chest vs pelvis, wrist when paw unobserved, ankle roll)
_neutral = [(S[n], sig) for n, sig in (('sp_pitch', .5), ('sp_roll', .5), ('sp_yaw', .5)) +
            tuple((f'{s}_{k}', sig) for s in SIDES for k, sig in (('wr_flex', 1.), ('wr_dev', .8), ('ank_roll', .5)))]
NEUTRAL_IX = [i for i, _ in _neutral]
NEUTRAL_SIG = np.array([sig for _, sig in _neutral])
SIGMA_PX = .03  # tracked point noise, of the leg's image length
HUBER = 2.  # in SIGMA_PX units: beyond this a tracked point counts linearly (outliers)
SIGMA_FLOOR, EPS_FLOOR = .01, .002
EM_ROUNDS = 3
CAM_SIDE, CAM_FRONT = 6, 8  # side: elev, roll, scale, offset (2), q; front: elev, roll, yaw, scale, offset (2), dt, q
Q_START, Q_MAX, SIGMA_Q = .05, 1. / 3., .2  # inverse camera distance 1/D (leg units), weak long-lens prior

# exact state and bone dependencies per model point (for tight Jacobian sparsity)
_root_s, _chest_s = list(range(6)), list(range(9))
_pt_deps = dict(pelvis=(_root_s, ('px', 'pz')), tail=(_root_s, ('tx', 'tz')), neck=(_chest_s, ('trunk',)),
                nose=(list(range(11)), ('trunk', 'head_f', 'head_u')))
for s in SIDES:
    _pt_deps.update({
        f'{s}_shoulder': (_chest_s, ('trunk', 'sw', 'sd')),
        f'{s}_elbow': (_chest_s + [S[f'{s}_sh_{k}'] for k in 'xyz'], ('trunk', 'sw', 'sd', 'upper')),
        f'{s}_wrist': (_chest_s + [S[f'{s}_{k}'] for k in ('sh_x', 'sh_y', 'sh_z', 'elbow')],
                       ('trunk', 'sw', 'sd', 'upper', 'fore')),
        f'{s}_paw': (_chest_s + [S[f'{s}_{k}'] for k in ('sh_x', 'sh_y', 'sh_z', 'elbow', 'wr_flex', 'wr_dev')],
                     ('trunk', 'sw', 'sd', 'upper', 'fore', 'paw')),
        f'{s}_hip': (_root_s, ('hw',)),
        f'{s}_knee': (_root_s + [S[f'{s}_hip_{k}'] for k in 'xyz'], ('hw', 'thigh')),
        f'{s}_ankle': (_root_s + [S[f'{s}_{k}'] for k in ('hip_x', 'hip_y', 'hip_z', 'knee')],
                       ('hw', 'thigh', 'shin')),
        f'{s}_heel': (_root_s + [S[f'{s}_{k}'] for k in ('hip_x', 'hip_y', 'hip_z', 'knee', 'ank_pitch', 'ank_roll')],
                      ('hw', 'thigh', 'shin', 'heel', 'foot_h')),
        f'{s}_toe': (_root_s + [S[f'{s}_{k}'] for k in ('hip_x', 'hip_y', 'hip_z', 'knee', 'ank_pitch', 'ank_roll')],
                     ('hw', 'thigh', 'shin', 'toe', 'foot_h')),
        f'{s}_back_paw': (_root_s + [S[f'{s}_{k}'] for k in ('hip_x', 'hip_y', 'hip_z', 'knee', 'ank_pitch', 'ank_roll')],
                          ('hw', 'thigh', 'shin', 'mid', 'foot_h')),
    })
for s in SIDES:
    for t in 'ha':
        _pt_deps[f'{s}_shoulder_{t}'] = (_pt_deps[f'{s}_elbow'][0], ('trunk', 'sw', 'sd', f'shoulder_{t}'))
        _pt_deps[f'{s}_hip_{t}'] = (_pt_deps[f'{s}_knee'][0], ('hw', f'hip_{t}'))
        _pt_deps[f'{s}_knee_{t}'] = (_pt_deps[f'{s}_knee'][0], ('hw', 'thigh', f'knee_{t}'))
PT_STATES = [_pt_deps[n][0] for n in PTS]
PT_BONES = [[BI[k] for k in _pt_deps[n][1]] for n in PTS]
ENDS = [PI_[f'{s}_{q}'] for s in SIDES for q in ('paw', 'heel', 'toe', 'back_paw')]


def rx(a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)


def ry(a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)


def rz(a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)


def ball_mid(joint, sg):
    f, a, *_ = BALL[joint]
    return (ry(np.array([-f])) @ rx(np.array([sg * a])))[0]


def ball_rot(X, s, joint):
    """Limb rotation in its parent frame (T, 3, 3); left and right mirror each other."""
    sg = 1. if s == 'l' else -1.
    i = S[f'{s}_{joint}_x']
    return ball_mid(joint, sg) @ Rotation.from_rotvec(X[:, i:i + 3] * [sg, 1., sg]).as_matrix()


def ball_state(M, s, joint):
    """Inverse of ball_rot, on one continuous branch over the frames."""
    sg = 1. if s == 'l' else -1.
    v = Rotation.from_matrix(ball_mid(joint, sg).T @ M).as_rotvec()
    for t in range(1, len(v)):
        n = np.linalg.norm(v[t]) + 1e-9
        o = v[t] * (1 - 2 * PI / n)
        if np.linalg.norm(o - v[t - 1]) < np.linalg.norm(v[t] - v[t - 1]) and np.linalg.norm(o) < 1.3 * PI:
            v[t] = o
    return v * [sg, 1., sg]


def cone(X):
    """Per frame and ball joint: swing and twist beyond the joint's limits (T, 8), rad, 0 inside."""
    out = []
    for s in SIDES:
        for j, (_, _, swing, twist) in BALL.items():
            i = S[f'{s}_{j}_x']
            v = X[:, i:i + 3]
            n = np.linalg.norm(v, axis=1) + 1e-9
            w, z = np.cos(n / 2), np.sin(n / 2) * v[:, 2] / n
            out.append(np.maximum(0, 2 * np.arccos(np.clip(np.hypot(w, z), 0, 1)) - swing))
            out.append(np.maximum(0, np.abs(2 * np.arctan2(np.where(w < 0, -z, z), np.abs(w))) - twist))
    return np.stack(out, 1)


def fk(X, b):
    """Model points (T, len(PTS), 3) from states X (T, NS) and bones b (dict). World: x forward, y the ape's left, z up."""
    g = lambda n: X[:, S[n]]
    mv = lambda Rm, v: np.einsum('tij,j->ti', Rm, np.asarray(v, float))
    P = np.zeros((len(X), len(PTS), 3))
    root = X[:, :3]
    Rr = rz(g('yaw')) @ rx(g('roll')) @ ry(g('pitch'))
    Rc = Rr @ ry(g('sp_pitch')) @ rx(g('sp_roll')) @ rz(g('sp_yaw'))
    neck = root + mv(Rc, [0, 0, b['trunk']])
    P[:, PI_['neck']] = neck
    P[:, PI_['pelvis']] = root + mv(Rr, [b['px'], 0, b['pz']])
    P[:, PI_['tail']] = root + mv(Rr, [b['tx'], 0, b['tz']])
    P[:, PI_['nose']] = neck + mv(Rc @ rz(g('head_yaw')) @ ry(-g('head_pitch')), [b['head_f'], 0, b['head_u']])
    for s, sg in (('l', 1.), ('r', -1.)):
        sh = neck + mv(Rc, [0, sg * b['sw'], -b['sd']])
        Ra = Rc @ ball_rot(X, s, 'sh')
        el = sh + mv(Ra, [0, 0, -b['upper']])
        Re = Ra @ ry(-g(f'{s}_elbow'))
        wr = el + mv(Re, [0, 0, -b['fore']])
        Rw = Re @ ry(-g(f'{s}_wr_flex')) @ rx(sg * g(f'{s}_wr_dev'))
        hp = root + mv(Rr, [0, sg * b['hw'], 0])
        Rh = Rr @ ball_rot(X, s, 'hip')
        kn = hp + mv(Rh, [0, 0, -b['thigh']])
        Rk = Rh @ ry(g(f'{s}_knee'))
        an = kn + mv(Rk, [0, 0, -b['shin']])
        Rf = Rk @ ry(-g(f'{s}_ank_pitch')) @ rx(sg * g(f'{s}_ank_roll'))
        for n, p in (('shoulder', sh), ('elbow', el), ('wrist', wr), ('paw', wr + mv(Rw, [0, 0, -b['paw']])),
                     ('hip', hp), ('knee', kn), ('ankle', an), ('heel', an + mv(Rf, [-b['heel'], 0, -b['foot_h']])),
                     ('toe', an + mv(Rf, [b['toe'], 0, -b['foot_h']])),
                     ('back_paw', an + mv(Rf, [b['mid'], 0, -b['foot_h']]))):
            P[:, PI_[f'{s}_{n}']] = p
        for n, o, Rm in (('shoulder', sh, Ra), ('hip', hp, Rh), ('knee', kn, Rh)):
            for t in 'ha':
                P[:, PI_[f'{s}_{n}_{t}']] = o + mv(Rm, [0, 0, b[f'{n}_{t}']])
    return P


def limb_angles(d, sg):
    """Flexion and abduction putting a limb (rest pointing down) along unit d in its parent frame:
    ry(-f) @ rx(sg a) @ (0, 0, -1) = (sin f cos a, sg sin a, -cos f cos a)."""
    a = np.arcsin(np.clip(sg * d[:, 1], -1, 1))
    f = np.arctan2(d[:, 0], -d[:, 2])
    return f, a


def init_states(P, names):
    """States from rough 3D points (leg units, ape_retarget keypoint names): root frame from hips and trunk, limb
    rotation from their direction and bend plane. The ape faces the front camera, so its left hip is on the +y side in
    every frame (a frame with the hips the other way round is a left/right mislabel, not a half turn)."""
    T = len(P)
    J = lambda n: P[:, names.index(n)]
    X = np.zeros((T, NS))
    hips = .5 * (J('l_hip') + J('r_hip'))
    X[:, :3] = hips
    y = J('l_hip') - J('r_hip')
    y *= np.where(y[:, 1:2] < 0, -1., 1.)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-9
    z = J('neck') - hips
    z -= (z * y).sum(1, keepdims=True) * y
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    Rr = np.stack([np.cross(y, z), y, z], -1)
    yaw, roll, pitch = Rotation.from_matrix(Rr).as_euler('ZXY').T
    X[:, S['yaw']], X[:, S['roll']], X[:, S['pitch']] = np.unwrap(yaw), roll, np.unwrap(pitch)
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    loc = lambda Rm, v: np.einsum('tji,tj->ti', Rm, unit(v))
    for s, sg in (('l', 1.), ('r', -1.)):
        for top, mid, end, ball, k_, bend in (('shoulder', 'elbow', 'wrist', 'sh', 'elbow', 1.),
                                              ('hip', 'knee', 'ankle', 'hip', 'knee', -1.)):
            u = J(f'{s}_{mid}') - J(f'{s}_{top}')
            w = J(f'{s}_{end}') - J(f'{s}_{mid}')
            f, a = limb_angles(loc(Rr, u), sg)
            X[:, S[f'{s}_{k_}']] = np.arccos(np.clip((unit(u) * unit(w)).sum(1), -1, 1))
            Rl = Rr @ ry(-f) @ rx(sg * a)
            wl = loc(Rl, w)  # bend direction in the limb frame: elbow bends to +x, knee to -x before the twist
            bent = np.hypot(wl[:, 0], wl[:, 1]) > .3  # a nearly straight limb shows no bend plane: from its neighbours
            tw = np.zeros(T)
            if bent.any():
                a2 = np.unwrap(np.arctan2(bend * wl[bent, 1], bend * wl[bent, 0]))
                tw = np.interp(np.arange(T), np.nonzero(bent)[0], a2)
            i = S[f'{s}_{ball}_x']
            X[:, i:i + 3] = ball_state(ry(-f) @ rx(sg * a) @ rz(tw), s, ball)
    return np.clip(X, LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)


def basis(right, up):
    """World -> camera rows (right, depth, up), a proper rotation."""
    right, up = np.asarray(right, float), np.asarray(up, float)
    return np.stack([right, np.cross(up, right), up])


class View:
    """One camera's raw tracks per channel: points (T, K, 2) pixels, weights (T, K), the model points they mark."""

    def __init__(self, npz, t_idx):
        d = np.load(npz)
        self.ch = []
        for name, key, idx, mapping in CHANNELS:
            mp = list(mapping)
            kp = d[f'{key}_kp'][:, [idx[mapping[m]] for m in mp]]
            sc = d[f'{key}_score'][:, [idx[mapping[m]] for m in mp]]
            kp, sc = kp[t_idx], sc[t_idx]
            w = np.where(sc > THR, sc, 0.)
            # chains: index pairs (left k, right k) per limb, for relabelling
            pairs = [[(mp.index(f'l_{p}'), mp.index(f'r_{p}')) for p in ch if f'l_{p}' in mp] for ch in CHAINS]
            self.ch.append(dict(name=name, pts=[PI_[m] for m in mp], kp=kp, w=w, pairs=pairs,
                                swap=np.zeros((len(kp), len(CHAINS)), bool)))

    def observed(self, c):
        """Channel c's points with its current left/right labels."""
        kp, w = c['kp'].copy(), c['w'].copy()
        for k, pairs in enumerate(c['pairs']):
            t = c['swap'][:, k]
            for a, b in pairs:
                kp[t, a], kp[t, b] = c['kp'][t, b], c['kp'][t, a]
                w[t, a], w[t, b] = c['w'][t, b], c['w'][t, a]
        return kp, w


class Clip:
    """One split-screen set: side and front views on the side view's frames, aligned in time, plus a start pose."""

    def __init__(self, track, mv, model):
        names, side, _ = MV.view(track / f'{mv}-side.npz')
        _, front, _ = MV.view(track / f'{mv}-front.npz')
        self.lag, ka, kb, _ = MV.align(names, side, front)
        # side frames whose front frames t + lag - 1 .. t + lag + 1 exist (the fitted fraction of a frame)
        t0, t1 = max(1, 1 - self.lag), min(len(side), len(front) - self.lag - 1)
        self.t = np.arange(t0, t1)
        self.T = len(self.t)
        self.side = View(track / f'{mv}-side.npz', self.t)
        self.front = View(track / f'{mv}-front.npz', np.arange(t0 + self.lag - 1, t1 + self.lag + 1))
        base = R.retarget(track / f'{mv}-side.npz', model)
        self.contact = base['contact'][t0:t1]
        self.leg_px = base['leg_px']
        facing = base['facing']
        # start pose from the smoothed, side-fixed tracks (ape_multiview), centred and in leg units
        so = np.stack([facing * side[t0:t1, ..., 0], -side[t0:t1, ..., 1]], -1)
        fo = np.stack([ka * front[t0 + self.lag:t1 + self.lag, ..., 0], ka * -front[t0 + self.lag:t1 + self.lag, ..., 1] + kb], -1)
        MV.fix_sides(names, fo, so)
        P = np.stack([so[..., 0], fo[..., 0], .5 * (so[..., 1] + fo[..., 1])], -1)
        hips = .5 * (P[:, names.index('l_hip')] + P[:, names.index('r_hip')])
        c = hips[len(hips) // 2]
        self.X0 = init_states((P - c) / self.leg_px, names)
        s = self.leg_px
        self.B_side = basis([facing, 0, 0], [0, 0, 1])
        self.B_front = basis([0, 1, 0], [0, 0, 1])
        # camera starts: u = s (B X)_right / (1 + q depth) + ou, v = -s (B X)_up / (1 + q depth) + ov
        self.cam_side0 = np.r_[0., 0., s, facing * c[0], -c[2], Q_START]
        self.cam_front0 = np.r_[0., 0., 0., s / ka, c[1] / ka, -(c[2] - kb) / ka, 0., Q_START]
        self.limb_w = np.ones((self.T, len(LIMBS)))
        self.name = mv


def cam_rot(elev, roll, yaw=0.):
    """Camera-frame rotation: yaw around up (z), elevation around right (x), roll around view axis (y)."""
    return ry(roll) @ rx(elev) @ rz(yaw)


def project(P, B, Rcam, s, off, q=0.):
    Q = P @ (Rcam @ B).T
    d = np.maximum(1. + q * Q[..., 1], .1)
    return np.stack([s * Q[..., 0] / d + off[0], -s * Q[..., 2] / d + off[1]], -1)


def huber(e):
    return e * np.sqrt(2. / (np.sqrt(1. + (e / HUBER) ** 2) + 1.))


def front_at(view_ch, dt):
    """Front channel points and weights at fractional offset dt in [-1, 1] (arrays carry one extra frame each end)."""
    kp, w = view_ch
    k = int(np.floor(dt))
    a = dt - k
    i0 = 1 + k
    T = len(kp) - 2
    p0, p1 = kp[i0:i0 + T], kp[i0 + 1:i0 + 1 + T]
    w0, w1 = w[i0:i0 + T], w[i0 + 1:i0 + 1 + T]
    both = (w0 > 0) & (w1 > 0)
    p = np.where(both[..., None], (1 - a) * p0 + a * p1, np.where((w0 > 0)[..., None], p0, p1))
    ww = (1 - a) * w0 + a * w1
    return p, ww


def layout(clips):
    nb = len(BN)
    off, out = nb, []
    for c in clips:
        d = dict(bones=off)
        off += nb
        d['X'] = off
        off += c.T * NS
        d['cs'] = off
        off += CAM_SIDE
        d['cf'] = off
        off += CAM_FRONT
        d['h0'] = off
        off += 1
        out.append(d)
    return out, off


def unpack(z, clips):
    lay, _ = layout(clips)
    cons = dict(zip(BN, z[:len(BN)]))
    per = []
    for c, d in zip(clips, lay):
        per.append(dict(b=dict(zip(BN, z[d['bones']:d['bones'] + len(BN)])),
                        X=z[d['X']:d['X'] + c.T * NS].reshape(c.T, NS), cs=z[d['cs']:d['cs'] + CAM_SIDE],
                        cf=z[d['cf']:d['cf'] + CAM_FRONT], h0=z[d['h0']]))
    return cons, per


def lit_prior(b):
    v = {k: b[k] for k in ('thigh', 'shin', 'upper', 'fore')}
    v['shoulder_to_hip'] = b['trunk'] - b['sd']
    return np.array([(v[k] - LIT[k]) / (SIGMA_LIT * LIT[k]) for k in LIT])


def _pad_cam(v, n, fill=Q_START):
    v = np.asarray(v, float)
    return v if len(v) >= n else np.concatenate([v, np.full(n - len(v), fill)])


def kp_terms(c, p, apply_limb_w=True):
    """Per view and channel: (normalised error (T, K, 2), weights (T, K))."""
    P = fk(p['X'], p['b'])
    out = []
    Rs = cam_rot(p['cs'][0], p['cs'][1])
    Rf = cam_rot(p['cf'][0], p['cf'][1], p['cf'][2])
    limb_w = getattr(c, 'limb_w', None) if apply_limb_w else None
    for vname, view in (('side', c.side), ('front', c.front)):
        for ch in view.ch:
            kp, w = view.observed(ch)
            if vname == 'side':
                pr = project(P[:, ch['pts']], c.B_side, Rs, p['cs'][2], p['cs'][3:5], p['cs'][5])
                s0 = c.cam_side0[2]
            else:
                kp, w = front_at((kp, w), p['cf'][6])
                pr = project(P[:, ch['pts']], c.B_front, Rf, p['cf'][3], p['cf'][4:6], p['cf'][7])
                s0 = c.cam_front0[3]
            if limb_w is not None:
                w = w.copy()
                for j, pt in enumerate(ch['pts']):
                    l = PT_LIMB.get(pt)
                    if l is not None:
                        w[:, j] *= limb_w[:, l]
            out.append((vname, ch, (pr - kp) / (SIGMA_PX * s0), w))
    return P, out


def attribute(c, p):
    """Per-frame, per-limb attribution ('ok' / 'tracker' / 'generator') and confidence in [0, 1] from raw tracks and fit."""
    P = fk(p['X'], p['b'])
    Rs = cam_rot(p['cs'][0], p['cs'][1])
    Rf = cam_rot(p['cf'][0], p['cf'][1], p['cf'][2])
    T, nl = c.T, len(LIMBS)
    disagree = np.zeros((2, T, nl))
    has_both = np.zeros((2, T, nl), bool)
    fit_err = np.zeros((2, T, nl))
    has_obs = np.zeros((2, T, nl), bool)
    for vi, (vname, view) in enumerate((('side', c.side), ('front', c.front))):
        s0 = c.cam_side0[2] if vname == 'side' else c.cam_front0[3]
        ch_data = []
        for ch in view.ch:
            kp, w = view.observed(ch)
            if vname == 'side':
                pr = project(P[:, ch['pts']], c.B_side, Rs, p['cs'][2], p['cs'][3:5], p['cs'][5])
            else:
                kp, w = front_at((kp, w), p['cf'][6])
                pr = project(P[:, ch['pts']], c.B_front, Rf, p['cf'][3], p['cf'][4:6], p['cf'][7])
            ch_data.append((kp, w, pr, {pt: j for j, pt in enumerate(ch['pts'])}))
        kp0, w0, pr0, idx0 = ch_data[0]
        kp1, w1, pr1, idx1 = ch_data[1]
        for l, limb in enumerate(LIMBS):
            for n0, n1 in LIMB_SHARED[limb]:  # disagreement beyond the two landmarks' fitted places
                j0, j1 = idx0[PI_[n0]], idx1[PI_[n1]]
                m = (w0[:, j0] > 0) & (w1[:, j1] > 0)
                d = np.linalg.norm((kp0[:, j0] - pr0[:, j0]) - (kp1[:, j1] - pr1[:, j1]), axis=-1) / s0
                disagree[vi, :, l] = np.maximum(disagree[vi, :, l], np.where(m, d, 0.))
                has_both[vi, :, l] |= m
            esum, cnt = np.zeros(T), np.zeros(T)
            for kp, w, pr, idx in ch_data:
                for name in LIMB_DISTAL[limb]:
                    pt = PI_[name]
                    if pt in idx:
                        j = idx[pt]
                        m = w[:, j] > 0
                        d = np.linalg.norm(pr[:, j] - kp[:, j], axis=-1) / s0
                        esum += np.where(m, d, 0.)
                        cnt += m
            has_obs[vi, :, l] = cnt > 0
            fit_err[vi, :, l] = np.where(cnt > 0, esum / np.maximum(cnt, 1.), 0.)
    tracker_bad = (has_both & (disagree > TRACKER_THR)).any(0)
    both_obs = has_obs[0] & has_obs[1]
    err_both = np.where(both_obs, .5 * (fit_err[0] + fit_err[1]), np.where(has_obs[0], fit_err[0], fit_err[1]))
    gen_bad = both_obs & has_both[0] & has_both[1] & ~tracker_bad & (err_both > GEN_THR)
    labels = np.where(tracker_bad, 'tracker', np.where(gen_bad, 'generator', 'ok'))
    dis_max = np.where(has_both, disagree, 0.).max(0)
    obs_views = has_obs.sum(0)
    c_obs = np.where(obs_views == 2, 1., np.where(obs_views == 1, .5, 0.))
    conf = c_obs * np.exp(-(err_both / GEN_THR) ** 2) * np.exp(-(dis_max / TRACKER_THR) ** 2)
    conf = np.where(gen_bad, .2 * conf, conf)
    return labels, conf


def _ranges(mask, frames):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return [[int(frames[g[0]]), int(frames[g[-1]])] for g in np.split(idx, splits)]


def residuals(z, clips):
    cons, per = unpack(z, clips)
    r = [lit_prior(cons), [(cons['thigh'] + cons['shin'] - 1.) / 1e-3], [cons[o] / SIGMA_OFFSET for o in OFFSETS]]
    for c, p in zip(clips, per):
        r.append((np.array([p['b'][k] - cons[k] for k in BN]) / (SIGMA_SET * np.maximum(np.abs(B0), .05))))
        r.append([(p['b']['thigh'] + p['b']['shin'] - 1.) / 1e-3])
        P, terms = kp_terms(c, p)
        for _, _, e, w in terms:
            r.append((np.sqrt(w)[..., None] * huber(e)).ravel())
        X = p['X']
        r.append(((X[2:] - 2 * X[1:-1] + X[:-2]) / SIGMA_ACC).ravel())
        r.append((X[:, NEUTRAL_IX] / NEUTRAL_SIG).ravel())
        r.append((cone(X) / SIGMA_CONE).ravel())
        r.append(X[c.T // 2, :3] / .01)  # gauge: middle frame's root position is the origin
        r.append(np.array([p['cs'][0] / .2, p['cs'][1] / .02, p['cs'][5] / SIGMA_Q,
                           p['cf'][0] / .2, p['cf'][1] / .08, p['cf'][2] / .5, p['cf'][7] / SIGMA_Q]))
        z_ = P[..., 2] - p['h0']
        r.append((EPS_FLOOR * np.logaddexp(0, -z_ / EPS_FLOOR) / SIGMA_FLOOR).ravel())
        zm = z_[:, ENDS]
        m0 = zm.min(1, keepdims=True)
        smin = m0[:, 0] - EPS_FLOOR * np.log(np.exp(-(zm - m0) / EPS_FLOOR).sum(1))
        r.append(np.where(c.contact, smin / (2 * SIGMA_FLOOR), 0.))
    return np.concatenate([np.ravel(v) for v in r])


def sparsity(clips):
    lay, n = layout(clips)
    nb = len(BN)
    lit_cols = {'thigh': [BI['thigh']], 'shin': [BI['shin']], 'upper': [BI['upper']], 'fore': [BI['fore']],
                'shoulder_to_hip': [BI['trunk'], BI['sd']]}
    blocks = [(1, lit_cols[k]) for k in LIT] + [(1, [BI['thigh'], BI['shin']])] + [(1, [BI[o]]) for o in OFFSETS]
    end_states = sorted({j for pt in ENDS for j in PT_STATES[pt]})
    end_bones = sorted({j for pt in ENDS for j in PT_BONES[pt]})
    for c, d in zip(clips, lay):
        cs = list(range(d['cs'], d['cs'] + CAM_SIDE))
        cf = list(range(d['cf'], d['cf'] + CAM_FRONT))
        for k in range(nb):
            blocks.append((1, [k, d['bones'] + k]))
        blocks.append((1, [d['bones'] + BI['thigh'], d['bones'] + BI['shin']]))
        for vname, view in (('side', c.side), ('front', c.front)):
            cam = cs if vname == 'side' else cf
            for ch in view.ch:
                for t in range(c.T):
                    base = d['X'] + t * NS
                    for pt in ch['pts']:
                        blocks.append((2, [base + j for j in PT_STATES[pt]] +
                                       [d['bones'] + j for j in PT_BONES[pt]] + cam))
        for t in range(1, c.T - 1):
            for dd in range(NS):
                blocks.append((1, [d['X'] + (t - 1) * NS + dd, d['X'] + t * NS + dd, d['X'] + (t + 1) * NS + dd]))
        for t in range(c.T):
            base = d['X'] + t * NS
            for j in NEUTRAL_IX:
                blocks.append((1, [base + j]))
        for t in range(c.T):
            for s in SIDES:
                for j in BALL:
                    i = d['X'] + t * NS + S[f'{s}_{j}_x']
                    blocks.append((2, [i, i + 1, i + 2]))
        mid = d['X'] + (c.T // 2) * NS
        for j in range(3):
            blocks.append((1, [mid + j]))
        for col in (d['cs'], d['cs'] + 1, d['cs'] + 5, d['cf'], d['cf'] + 1, d['cf'] + 2, d['cf'] + 7):
            blocks.append((1, [col]))
        for t in range(c.T):
            base = d['X'] + t * NS
            for pt in range(len(PTS)):
                blocks.append((1, [base + j for j in PT_STATES[pt]] +
                               [d['bones'] + j for j in PT_BONES[pt]] + [d['h0']]))
        for t in range(c.T):
            if c.contact[t]:
                base = d['X'] + t * NS
                blocks.append((1, [base + j for j in end_states] +
                               [d['bones'] + j for j in end_bones] + [d['h0']]))
            else:
                blocks.append((1, []))
    m = sum(k for k, _ in blocks)
    A = lil_matrix((m, n), dtype=int)
    i = 0
    for k, cols in blocks:
        if cols:
            A[i:i + k, cols] = 1
        i += k
    return A


def bounds(clips):
    lo = [BONES[n][1] for n in BN]
    hi = [BONES[n][2] for n in BN]
    for c in clips:
        lo += [BONES[n][1] for n in BN] + list(np.tile(LIMITS[:, 0], c.T))
        hi += [BONES[n][2] for n in BN] + list(np.tile(LIMITS[:, 1], c.T))
        s, f = _pad_cam(c.cam_side0, CAM_SIDE), _pad_cam(c.cam_front0, CAM_FRONT)
        lo += [-.35, -.15, .5 * s[2], -1e5, -1e5, 0.] + [-.35, -.15, -.8, .5 * f[3], -1e5, -1e5, -1., 0.]
        hi += [.35, .15, 2. * s[2], 1e5, 1e5, Q_MAX] + [.35, .15, .8, 2. * f[3], 1e5, 1e5, .999, Q_MAX]
        lo += [-50.]
        hi += [50.]
    return np.array(lo), np.array(hi)


def start(clips):
    z = [B0]
    for c in clips:
        P = fk(c.X0, dict(zip(BN, B0)))
        z += [B0, c.X0.ravel(), _pad_cam(c.cam_side0, CAM_SIDE), _pad_cam(c.cam_front0, CAM_FRONT), [P[..., 2].min()]]
    return np.concatenate([np.ravel(v) for v in z])


def relabel(z, clips):
    """Each view, channel, frame and limb: the left/right pairing the current fit explains better. Returns changes."""
    cons, per = unpack(z, clips)
    n = 0
    for c, p in zip(clips, per):
        P = fk(p['X'], p['b'])
        Rs = cam_rot(p['cs'][0], p['cs'][1])
        Rf = cam_rot(p['cf'][0], p['cf'][1], p['cf'][2])
        for vname, view in (('side', c.side), ('front', c.front)):
            for ch in view.ch:
                if vname == 'side':
                    pr = project(P[:, ch['pts']], c.B_side, Rs, p['cs'][2], p['cs'][3:5], p['cs'][5])
                    kp, w = ch['kp'], ch['w']
                else:
                    pr = project(P[:, ch['pts']], c.B_front, Rf, p['cf'][3], p['cf'][4:6], p['cf'][7])
                    kp, w = front_at((ch['kp'], ch['w']), p['cf'][6])
                for k, pairs in enumerate(ch['pairs']):
                    a, b = np.array(pairs).T
                    keep = (w[:, a] * np.linalg.norm(pr[:, a] - kp[:, a], axis=-1) +
                            w[:, b] * np.linalg.norm(pr[:, b] - kp[:, b], axis=-1)).sum(1)
                    swap = (w[:, b] * np.linalg.norm(pr[:, a] - kp[:, b], axis=-1) +
                            w[:, a] * np.linalg.norm(pr[:, b] - kp[:, a], axis=-1)).sum(1)
                    new = swap < keep
                    if vname == 'front':  # front_at's frames are the stored frames from 1 + floor(dt)
                        i0 = 1 + int(np.floor(p['cf'][6]))
                        full = ch['swap'][:, k].copy()
                        full[i0:i0 + len(new)] = new
                        new = full
                    n += int((new != ch['swap'][:, k]).sum())
                    ch['swap'][:, k] = new
    return n


def update_limb_weights(z, clips):
    """Down-weight limbs flagged 'generator' in both views so the motion prior bridges them. Returns (changed, total)."""
    _, per = unpack(z, clips)
    changed, total = 0, 0
    for c, p in zip(clips, per):
        labels, _ = attribute(c, p)
        old = getattr(c, 'limb_w', np.ones((c.T, len(LIMBS))))
        new = np.where(labels == 'generator', GEN_DOWNWEIGHT, 1.)
        changed += int(((new < 1.) != (old < 1.)).sum())
        total += int((new < 1.).sum())
        c.limb_w = new
    return changed, total


def fit(clips, iters=3000):
    for c in clips:
        c.limb_w = np.ones((c.T, len(LIMBS)))
    lo, hi = bounds(clips)
    z = np.clip(start(clips), lo + 1e-6, hi - 1e-6)
    A = sparsity(clips)
    log = []
    for rnd in range(EM_ROUNDS):
        sol = least_squares(residuals, z, bounds=(lo, hi), args=(clips,), jac_sparsity=A, x_scale='jac',
                            max_nfev=iters)
        z = sol.x
        changed = relabel(z, clips) if rnd < EM_ROUNDS - 1 else 0
        dw_changed, dw_total = update_limb_weights(z, clips) if rnd < EM_ROUNDS - 1 else (0, 0)
        log.append(dict(round=rnd, cost=round(float(sol.cost), 1), nfev=int(sol.nfev), status=int(sol.status),
                        message=sol.message, relabelled=changed, downweighted=dw_total))
        print(log[-1], flush=True)
        if rnd < EM_ROUNDS - 1 and changed == 0 and dw_changed == 0:
            break
    sol.log = log
    return sol


def report(sol, clips):
    cons, per = unpack(sol.x, clips)
    lo, hi = bounds(clips)
    rnd = lambda b: {k: round(float(v), 3) for k, v in b.items()}
    out = dict(solver=sol.log, consensus_bones=rnd(cons),
               consensus_vs_literature_pct={k: round(float(v * SIGMA_LIT * 100), 1) for k, v in zip(LIT, lit_prior(cons))},
               bones_at_bound=[BN[i] for i in range(len(BN)) if min(sol.x[i] - lo[i], hi[i] - sol.x[i]) < 1e-3],
               clips={})
    for c, p in zip(clips, per):
        P, terms = kp_terms(c, p, apply_limb_w=False)
        labels, conf = attribute(c, p)
        frames = c.t if hasattr(c, 't') else np.arange(c.T)
        err, per_joint = {}, {}
        for vname, ch, e, w in terms:
            d = np.linalg.norm(e, axis=-1) * SIGMA_PX * 100  # % of the leg
            m = w > 0
            if m.any():
                err[f"{vname} {ch['name']}"] = dict(p50=round(float(np.median(d[m])), 1),
                                                    p90=round(float(np.percentile(d[m], 90)), 1),
                                                    used_pct=round(float(100 * m.mean()), 1))
            for j, pt in enumerate(ch['pts']):
                if m[:, j].any():
                    per_joint.setdefault(PTS[pt], []).extend(d[m[:, j], j].tolist())
        X = p['X']
        lim = {}
        for k, (n, lo_, hi_) in enumerate(STATE[6:], 6):
            for side, v in (('low', lo_), ('high', hi_)):
                share = float((np.abs(X[:, k] - v) < .02).mean())
                if share > .05:
                    lim[f'{n} {side}'] = round(100 * share, 1)
        for k, share in enumerate((cone(X) > .02).mean(0)):
            if share > .05:
                s, (j, _) = SIDES[k // (2 * len(BALL))], list(BALL.items())[k // 2 % len(BALL)]
                lim[f"{s}_{j} {'twist' if k % 2 else 'swing'}"] = round(100 * float(share), 1)
        attr = {}
        for l, limb in enumerate(LIMBS):
            lab = labels[:, l]
            attr[limb] = dict(
                ok_pct=round(100 * float((lab == 'ok').mean()), 1),
                tracker_pct=round(100 * float((lab == 'tracker').mean()), 1),
                generator_pct=round(100 * float((lab == 'generator').mean()), 1),
                generator_ranges=_ranges(lab == 'generator', frames),
                mean_confidence=round(float(conf[:, l].mean()), 3))
        out['clips'][c.name] = dict(
            frames=c.T, lag=c.lag, front_dt=round(float(p['cf'][6]), 2), bones=rnd(p['b']),
            bones_at_bound=[k for k in BN if min(p['b'][k] - BONES[k][1], BONES[k][2] - p['b'][k]) < 1e-3],
            tracking_error_pct_leg=err,
            joint_p90_pct_leg={k: round(float(np.percentile(v, 90)), 1) for k, v in sorted(per_joint.items())},
            joints_at_limit_pct=lim, attribution=attr,
            side_cam=[round(float(v), 3) for v in p['cs']],
            front_cam=[round(float(v), 3) for v in p['cf']],
            cam_dist_legs=dict(side=round(1. / float(p['cs'][5]), 1) if p['cs'][5] > 1e-3 else None,
                               front=round(1. / float(p['cf'][7]), 1) if p['cf'][7] > 1e-3 else None))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--moves', nargs='+', required=True)
    ap.add_argument('--iters', type=int, default=3000)
    a = ap.parse_args()
    import library
    B = library.Body()
    clips = [Clip(a.track, mv, B.m) for mv in a.moves]
    sol = fit(clips, a.iters)
    rep = report(sol, clips)
    out = a.out / 'mocap'
    out.mkdir(parents=True, exist_ok=True)
    cons, per = unpack(sol.x, clips)
    for c, p in zip(clips, per):
        _, conf = attribute(c, p)
        np.savez_compressed(out / f'{c.name}-chimp3d.npz', points=fk(p['X'], p['b']), states=p['X'],
                            names=np.array(PTS), floor=p['h0'], frames=c.t,
                            limb_confidence=conf, limb_names=np.array(LIMBS))
    (out / f"fit-{'-'.join(a.moves)}.json").write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
