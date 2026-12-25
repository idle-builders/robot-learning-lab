"""Chimp moves from two camera views (side and front, one split-screen generated clip): three ways to get the 3D
motion, each copied onto the chimp body and judged the same way (owner, 2026-12-25).

Input per move: ape_track.py's tracks of the side half and the front half (<move>-side.npz, <move>-front.npz).

Shared steps:
- Align: the front half's time offset (whole frames), vertical scale and offset against the side half, from the
  trunk's joints (neck, shoulders, hips: no left/right ambiguity); the front camera's pixels are scaled the same both
  ways. World: x forward (side view), y the ape's left (front view: the ape faces the camera), z up.
- Left/right: the front view decides (the ape's left is on the image's right); the side view's near/far limb labels
  follow whichever pairing matches the front view's heights.
- Side-only copy first (ape_retarget.retarget on the side half: ground, contact, lying, hands, balance). It also starts
  every 3D fit.

Methods:
- side: that side-only copy, for comparison.
- merge: each joint's 3D position straight from the views (x side, y front, z the mean of both), then the 3D copy.
- skeleton: one 3D chimp skeleton per clip from both views' joints, weighted by tracker confidence, with bone lengths
  constant over the clip and smooth motion (least squares), then the 3D copy.
- bodyfit: no 3D chimp in between: the 3D copy points APE0's segments the ape's way in both views at once.

3D copy (Fitter3D): ape_retarget.Fitter's terms (floor, ground gap, lying core, hands, balance, smoothness) with the
sideways joints free: root height and sideways position, trunk pitch, roll and yaw, and per side hip pitch, roll and
yaw, knee, ankle pitch and roll, shoulder pitch, roll and yaw, elbow. Segment directions are matched in 3D (merge,
skeleton) or in each view (bodyfit). The sideways root follows the front view's pelvis (W_ROOT_Y).

Judged per method: impossible frames (ape_needs.py's floor-force test), segment angle error in each view, deepest
sink into the floor. Moves are written to OUT/<method>/moves and a summary to OUT/compare-<moves>.json.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-chimp .venv-control/bin/python -B control/wbc/agility/ape_multiview.py \
        --track .cache/work/ape-video/multiview/track --out .cache/work/chimp/multiview --moves biped-hops ...
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

import ape_motions
import ape_retarget as R
import library
import moveset
from stickman import rot

METHODS = ('side', 'merge', 'skeleton', 'bodyfit')
SEGS = dict(thigh=('hip', 'knee'), shin=('knee', 'ankle'), foot=('heel', 'toe'), upper=('shoulder', 'elbow'),
            fore=('elbow', 'wrist'))
CHAINS = [('shoulder', 'elbow', 'wrist'), ('hip', 'knee', 'ankle', 'heel', 'toe')]
CORE = ('neck', 'l_shoulder', 'r_shoulder', 'l_hip', 'r_hip')
MAX_LAG = 8  # frames
W_ROOT_Y = 5.  # per m: the sideways root against the front view's pelvis
W_BONE, W_ACC = 1., .5  # skeleton: bone length (per side-view px), second difference (per px)
J3 = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll', 'shoulder_pitch', 'shoulder_roll',
      'shoulder_yaw', 'elbow')


def view(path):
    d = np.load(path)
    names, kp, sc = R.merged(d)
    return names, R.fill_and_smooth(kp, sc), sc


def align(names, side, front):
    """Front frame = side frame + lag; front vertical px x a + b = side vertical px. Returns lag, a, b."""
    ix = [names.index(n) for n in CORE]
    zs, zf = -side[:, ix, 1], -front[:, ix, 1]
    best = None
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        t0, t1 = max(0, -lag), min(len(zs), len(zf) - lag)
        A = np.c_[zf[t0 + lag:t1 + lag].ravel(), np.ones(zf[t0 + lag:t1 + lag].size)]
        sol, res, *_ = np.linalg.lstsq(A, zs[t0:t1].ravel(), rcond=None)
        err = float(np.sqrt(np.mean((A @ sol - zs[t0:t1].ravel()) ** 2)))
        if best is None or err < best[0]:
            best = (err, lag, *sol)
    return best[1], best[2], best[3], best[0]


def fix_sides(names, front_f, side_f):
    """World-frame views (lateral or forward, up). Front: the ape's left on the +y side. Side: near/far labels follow
    the front view's heights."""
    ix = {n: i for i, n in enumerate(names)}
    for chain in CHAINS:
        L = [ix[f'l_{p}'] for p in chain]
        Rr = [ix[f'r_{p}'] for p in chain]
        for t in range(len(front_f)):
            if front_f[t, L, 0].mean() < front_f[t, Rr, 0].mean():
                front_f[t, L], front_f[t, Rr] = front_f[t, Rr].copy(), front_f[t, L].copy()
            keep = np.abs(side_f[t, L, 1] - front_f[t, L, 1]).sum() + np.abs(side_f[t, Rr, 1] - front_f[t, Rr, 1]).sum()
            swap = np.abs(side_f[t, Rr, 1] - front_f[t, L, 1]).sum() + np.abs(side_f[t, L, 1] - front_f[t, Rr, 1]).sum()
            if swap < keep:
                side_f[t, L], side_f[t, Rr] = side_f[t, Rr].copy(), side_f[t, L].copy()


def seg_vectors(names, P):
    """Segment vectors keyed like ape_retarget's seg_ape, from joint positions P (T, J, dims)."""
    J = lambda n: P[:, names.index(n)]
    out = {'trunk': J('neck') - .5 * (J('l_hip') + J('r_hip'))}
    for s, side in (('l', 'L'), ('r', 'R')):
        for k, (a, b) in SEGS.items():
            out[side, k] = J(f'{s}_{b}') - J(f'{s}_{a}')
    return out


def reliable(v):
    """Per frame: segment length at least ape_retarget.FORESHORTENED of its median (else it points at the camera)."""
    n = np.linalg.norm(v, axis=-1)
    return n > R.FORESHORTENED * np.median(n)


def skeleton(names, P0, side_obs, front_obs, cs, cf):
    """3D joints over the clip: both views' joints (confidence-weighted), constant bone lengths, smooth motion."""
    T, J, _ = P0.shape
    bones = [(names.index('neck'), names.index(h)) for h in ('l_hip', 'r_hip')]
    bones += [(names.index('l_hip'), names.index('r_hip')), (names.index('l_shoulder'), names.index('r_shoulder'))]
    bones += [(names.index('neck'), names.index(s)) for s in ('l_shoulder', 'r_shoulder')]
    for s in 'lr':
        for a, b in SEGS.values():
            bones.append((names.index(f'{s}_{a}'), names.index(f'{s}_{b}')))
    nb = len(bones)
    L0 = np.array([np.median(np.linalg.norm(P0[:, a] - P0[:, b], axis=1)) for a, b in bones])
    ws, wf = np.sqrt(np.clip(cs, .05, 1)), np.sqrt(np.clip(cf, .05, 1))

    def res(z):
        P, Lb = z[:T * J * 3].reshape(T, J, 3), z[T * J * 3:]
        r = [(ws * (P[..., 0] - side_obs[..., 0])).ravel(), (ws * (P[..., 2] - side_obs[..., 1])).ravel(),
             (wf * (P[..., 1] - front_obs[..., 0])).ravel(), (wf * (P[..., 2] - front_obs[..., 1])).ravel()]
        a, b = np.array(bones).T
        r.append((W_BONE * (np.linalg.norm(P[:, a] - P[:, b], axis=-1) - Lb)).ravel())
        r.append((W_ACC * (P[2:] - 2 * P[1:-1] + P[:-2])).ravel())
        return np.concatenate(r)

    # sparsity: each residual touches few variables
    var = lambda t, j, c: (t * J + j) * 3 + c
    rows = []
    for c_obs in ((0,), (2,), (1,), (2,)):
        for t in range(T):
            for j in range(J):
                rows.append([var(t, j, c_obs[0])])
    for t in range(T):
        for k, (a, b) in enumerate(bones):
            rows.append([var(t, a, c) for c in range(3)] + [var(t, b, c) for c in range(3)] + [T * J * 3 + k])
    for t in range(1, T - 1):
        for j in range(J):
            for c in range(3):
                rows.append([var(t - 1, j, c), var(t, j, c), var(t + 1, j, c)])
    S = lil_matrix((len(rows), T * J * 3 + nb), dtype=int)
    for i, cols in enumerate(rows):
        S[i, cols] = 1
    sol = least_squares(res, np.r_[P0.ravel(), L0], jac_sparsity=S, x_scale='jac', max_nfev=60)
    return sol.x[:T * J * 3].reshape(T, J, 3)


class Fitter3D(R.Fitter):
    """ape_retarget.Fitter with the sideways joints free; segment directions in 3D or in both views."""

    def __init__(self, m, mode):
        super().__init__(m)
        self.mode = mode
        self.adr3 = [m.jnt_qposadr[m.joint(f'{M}_{j}').id] for M in 'RL' for j in J3]
        rng = [m.jnt_range[m.joint(f'{M}_{j}').id] for M in 'RL' for j in J3]
        self.bounds = (np.r_[-.2, -3., -4 * np.pi, -math.pi / 2, -math.pi, [r[0] for r in rng]],
                       np.r_[.8, 3., 4 * np.pi, math.pi / 2, math.pi, [r[1] for r in rng]])

    def pose(self, q0, x):
        q = q0.copy()
        Rt = rot('z', x[4]) @ rot('x', x[3]) @ rot('y', x[2])
        q[:3] = np.r_[q0[0], x[1], x[0]] + Rt @ moveset.TORSO_FROM_PELVIS
        mujoco.mju_mat2Quat(q[3:7], Rt.flatten())
        q[self.adr3] = x[5:]
        return q

    def encode(self, q, pitch_near=None):
        Rt = Rotation.from_quat(q[3:7], scalar_first=True)
        yaw, roll, pitch = Rt.as_euler('ZXY')
        if pitch_near is not None:
            pitch = np.unwrap([pitch_near, pitch])[1]
        pel = q[:3] - Rt.as_matrix() @ moveset.TORSO_FROM_PELVIS
        return np.r_[pel[2], pel[1], pitch, roll, yaw, q[self.adr3]]

    def seg_residual(self, bot, t, ape, rel):
        r = []
        for k, v in bot.items():
            w = R.SEG_WEIGHT['trunk'] if k == 'trunk' else R.SEG_WEIGHT[k[1]]
            if self.mode == '3d':
                u = v / (np.linalg.norm(v) + 1e-9)
                a = ape[k][t] / (np.linalg.norm(ape[k][t]) + 1e-9)
                r.append(w * (1. if rel[k][t] else .1) * (u - a))
            else:  # each view: side (x, z), front (y, z)
                for vi, cols in ((0, [0, 2]), (1, [1, 2])):
                    u = v[cols] / (np.linalg.norm(v[cols]) + 1e-9)
                    a = ape[vi][k][t] / (np.linalg.norm(ape[vi][k][t]) + 1e-9)
                    r.append(w * (1. if rel[vi][k][t] else .1) * (u - a))
        return r

    def extra_residual(self, x, t):
        return [[W_ROOT_Y * (x[1] - self.root_y[t])]]

    def run3(self, Q, ape, rel, height, core_h, hand_h, root_y):
        self.root_y = root_y
        out = Q.copy()
        lo, hi = self.bounds
        x = None
        for t in range(len(Q)):
            base = Q[t].copy()
            Rt = Rotation.from_quat(Q[t, 3:7], scalar_first=True).as_matrix()
            base[:3] -= Rt @ moveset.TORSO_FROM_PELVIS  # pose() takes the pelvis position
            starts = [self.encode(Q[t], None if x is None else x[2])] + ([x] if x is not None else [])
            prev = starts[0] if x is None else x
            best = None
            for s in starts:
                sol = least_squares(self.residual, np.clip(s, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=.1,
                                    max_nfev=80, args=(base, t, ape, rel, height, core_h, prev, hand_h))
                best = sol if best is None or sol.cost < best.cost else best
            x = best.x
            out[t] = self.pose(base, x)
        return out


def view_errors(F, Q, ape_side, ape_front):
    """Mean angle (deg) between APE0's segments and the ape's, in the side view and in the front view. In the side
    view a limb pair may be matched either way round (near and far look alike there); the better pairing counts."""
    ang = lambda a, b: abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))
    groups = (('thigh', 'shin', 'foot'), ('upper', 'fore'))
    out = {}
    for name, ape, cols in (('side', ape_side, [0, 2]), ('front', ape_front, [1, 2])):
        e = []
        for t, q in enumerate(Q):
            bot = F.segments(q)
            e.append(ang(bot['trunk'][cols], ape['trunk'][t]))
            for g in groups:
                same = [ang(bot[s, k][cols], ape[s, k][t]) for s in 'LR' for k in g]
                cross = [ang(bot[s, k][cols], ape['R' if s == 'L' else 'L', k][t]) for s in 'LR' for k in g]
                e.extend(cross if name == 'side' and sum(cross) < sum(same) else same)
        out[name] = round(float(np.mean(e)), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--moves', nargs='+', required=True)
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--smooth', action='store_true', help='smoothing splines in the export (ape_motions.resample)')
    a = ap.parse_args()
    B = library.Body()
    m = B.m
    summary = {}
    for mv in a.moves:
        names, side, cs = view(a.track / f'{mv}-side.npz')
        _, front, cf = view(a.track / f'{mv}-front.npz')
        lag, ka, kb, err = align(names, side, front)
        t0, t1 = max(0, -lag), min(len(side), len(front) - lag)
        S, Fv = side[t0:t1].copy(), front[t0 + lag:t1 + lag].copy()
        cs, cf = cs[t0:t1], cf[t0 + lag:t1 + lag]
        base = R.retarget(a.track / f'{mv}-side.npz', m)
        facing, scale = base['facing'], base['scale']
        # world, in side-view pixels: x forward, y the ape's left, z up
        side_obs = np.stack([facing * S[..., 0], -S[..., 1]], -1)
        front_obs = np.stack([ka * Fv[..., 0], ka * -Fv[..., 1] + kb], -1)
        fix_sides(names, front_obs, side_obs)
        Q0 = base['qpos'][t0:t1]
        fit = base['fit']
        cut = lambda v: v[t0:t1]
        height, core_h = cut(fit['height']), cut(fit['core_h'])
        hand_h = {k: cut(v) for k, v in fit['hand_h'].items()}
        hip_y = .5 * (front_obs[:, names.index('l_hip'), 0] + front_obs[:, names.index('r_hip'), 0])
        root_y = (hip_y - hip_y[0]) * scale
        ape_s = seg_vectors(names, side_obs)
        ape_f = seg_vectors(names, front_obs)
        P_merge = np.stack([side_obs[..., 0], front_obs[..., 0], .5 * (side_obs[..., 1] + front_obs[..., 1])], -1)
        F2 = R.Fitter(m)
        summary[mv] = dict(lag_frames=lag, front_scale=round(ka, 3), align_rms_px=round(err, 1), frames=t1 - t0)
        for meth in a.methods:
            if meth == 'side':
                Q = Q0
            else:
                F = Fitter3D(m, 'views' if meth == 'bodyfit' else '3d')
                if meth == 'bodyfit':
                    ape = (ape_s, ape_f)
                    rel = tuple({k: reliable(v) for k, v in x.items()} for x in ape)
                else:
                    P = P_merge if meth == 'merge' else skeleton(names, P_merge, side_obs, front_obs, cs, cf)
                    ape = seg_vectors(names, P)
                    rel = {k: reliable(v) for k, v in ape.items()}
                Q = F.run3(Q0, ape, rel, height, core_h, hand_h, root_y)
            moves = a.out / meth / 'moves'
            moves.mkdir(parents=True, exist_ok=True)
            ape_motions.export(B, f'chimp-{mv}', Q, moves, 1., f'generated split-screen chimp clip {mv} ({meth})',
                               a.smooth)
            summary[mv][meth] = dict(view_error_deg=view_errors(F2, Q, ape_s, ape_f),
                                     sink_mm=round(1000 * float(np.clip(-F2.lowest(Q), 0, None).max()), 1))
            print(mv, meth, summary[mv][meth], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"compare-{'-'.join(a.moves)}.json").write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
