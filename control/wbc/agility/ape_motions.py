"""Chimp clips retargeted onto APE0 (ape_retarget.py) as WBC tracking references: library-format moves and their tape.

Step 3 of the movement set (owner 2026-12-24: physics on the clean clips). Per clip: ape_retarget.retarget's 24 fps
qpos, resampled to library.FPS (200 fps; cubic splines on positions and joints, slerp on the root orientation), joints
clipped inside the body's stops by CLIP_MARGIN and rate-limited to MAX_RATE, the root raised or lowered so each frame's
lowest point stays where the retarget put it, 0.25 s of rest at each end and central-difference qvel/qacc
(library.finish). Contact corners are left out (corners=None): the retarget knows contact frames, not which sole corner
touches. Then, as play.py --save: tape.py (0.5 s blends) and motions.py, giving DIR/eval for the WBC stages.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-main .venv-control/bin/python -B control/wbc/agility/ape_motions.py \
        --track .cache/work/ape-video/track --out DIR [--clips NAME ...] [--true-time]

--true-time plays each clip at the body's true time (ape_demand.py: the generated videos run slow, and a smaller body
moves faster at equal Froude number); the default keeps the clip's own time.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.spatial.transform import Rotation, RotationSpline

import ape_retarget
import library
import target_tapes

# graded "copies well" on the side-by-side review (2026-12-24): side view, whole ape in frame, upright or on all fours
CLEAN = ['knuckle-walk-bounce-a', 'knuckle-walk-bounce-b', 'biped-run-b', 'vertical-jump-a', 'biped-hops-a',
         'jump-down-crate-a', 'jump-down-crate-b', 'getup-belly-a', 'getup-belly-b', 'sit-stand-a', 'getup-back-a',
         'getup-back-b']  # the back get-ups since the floor-aware fit (they floated on an invented arm before)
CLIP_MARGIN = .02  # rad inside each stop
MAX_RATE = 30.  # rad/s per joint at video time (the clean clips' own joints stay under 21 rad/s); at true time x 1/factor
MAX_TRUE_RATE = 35.6  # rad/s in robot time: the oversized probe motor's no-load speed; a faster reference is a glitch
FPS_IN = 24.


def gcv(t, y):
    """Smoothing spline through samples y(t), its smoothness chosen from the data (generalized cross-validation)."""
    if np.ptp(y) < 1e-9:
        return lambda s: np.full(len(s), y[0])
    return make_smoothing_spline(t, y)


def resample(q, fps_out, time_factor=1., smooth=False):
    """time_factor: robot seconds per video second (1 = the clip's own time). smooth: each coordinate a smoothing
    spline (gcv) instead of an interpolating one; the root's orientation as smoothed unwrapped yaw, roll and pitch."""
    t = np.arange(len(q)) / FPS_IN * time_factor
    s = np.arange(0, t[-1], 1 / fps_out)
    out = np.empty((len(s), q.shape[1]))
    if smooth:
        for i in [0, 1, 2, *range(7, q.shape[1])]:
            out[:, i] = gcv(t, q[:, i])(s)
        e = np.unwrap(Rotation.from_quat(q[:, 3:7], scalar_first=True).as_euler('ZXY'), axis=0)
        out[:, 3:7] = Rotation.from_euler('ZXY', np.stack([gcv(t, e[:, k])(s) for k in range(3)], 1)).as_quat(
            scalar_first=True)
        return out
    out[:, :3] = CubicSpline(t, q[:, :3])(s)
    out[:, 7:] = CubicSpline(t, q[:, 7:])(s)
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    # a rotation spline, not Slerp: Slerp turns at constant speed between video frames, a turning-acceleration spike at
    # every frame
    out[:, 3:7] = RotationSpline(t, rot)(s).as_quat(scalar_first=True)
    return out


def lowest(m, q):
    """Per frame, the lowest point of the body's collision hulls (geom group 3), m."""
    d = mujoco.MjData(m)
    geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    verts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]] for g in geoms}
    out = np.empty(len(q))
    for t, x in enumerate(q):
        d.qpos[:] = x
        mujoco.mj_kinematics(m, d)
        out[t] = min(d.geom_xpos[g][2] + (verts[g] @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() for g in geoms)
    return out


def export(B, name, qpos, moves, factor=1., source='', smooth=False, **extra):
    """One copied clip (24 fps qpos) as a library move in MOVES: resampled, inside the stops, rate-limited, the lowest
    point kept where the copy put it, rest at each end."""
    lo, hi = B.lo + CLIP_MARGIN, B.hi - CLIP_MARGIN
    q = resample(qpos, library.FPS, factor, smooth)
    before = lowest(B.m, q)
    clipped = float(np.max(np.r_[0., (lo[7:] - q[:, 7:]).max(), (q[:, 7:] - hi[7:]).max()]))
    q[:, 7:] = np.clip(q[:, 7:], lo[7:], hi[7:])
    step = min(MAX_RATE / factor, MAX_TRUE_RATE) / library.FPS
    for t in range(1, len(q)):  # a joint jumping across its range (an arm tracked past overhead) moves at MAX_RATE
        q[t, 7:] = q[t - 1, 7:] + np.clip(q[t, 7:] - q[t - 1, 7:], -step, step)
    q[:, 2] += before - lowest(B.m, q)
    m = library.finish(B, name, 'chimp copy', 1., 'x clip speed', q, None,
                       f'{source}, tracked joints copied onto APE0 (kinematic)')
    m.update(extra)
    m['clipped_rad'] = round(clipped, 3)
    m['time_factor'] = round(factor, 3)
    row = target_tapes.save(m, moves)
    print(name, f"x{factor:.2f} time, {row['duration_s']} s, peak joint speed {row['peak_joint_speed_rad_s']} rad/s, "
          f'clipped up to {clipped:.2f} rad', flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--clips', nargs='*', default=CLEAN)
    ap.add_argument('--true-time', action='store_true',
                    help='play each clip at true time for this body: its clean flights ballistic (ape_demand.video_gravity)')
    ap.add_argument('--no-tape', action='store_true', help='write the moves only, not the tracking tape and references')
    ap.add_argument('--smooth', action='store_true', help='smoothing splines with data-chosen smoothness (resample)')
    a = ap.parse_args()
    B = library.Body()
    moves = a.out / 'moves'
    moves.mkdir(parents=True, exist_ok=True)
    rows = []
    factor = {c: 1. for c in a.clips}
    if a.true_time:
        import ape_demand
        g_robot = ape_demand.G / ape_retarget.model_leg(B.m)  # leg lengths / s^2
        flights = {c: ape_demand.video_gravity(ape_demand.load(c, a.track)) for c in a.clips}
        g_all = [f['g_legs'] for fl in flights.values() for f in fl]
        for c in a.clips:
            g = np.median([f['g_legs'] for f in flights[c]]) if flights[c] else np.median(g_all)
            factor[c] = float(np.sqrt(g / g_robot))
    for c in a.clips:
        r = ape_retarget.retarget(a.track / f'{c}.npz', B.m)
        rows.append(export(B, f'chimp-{c}', r['qpos'], moves, factor[c], f'generated chimp clip {c}', a.smooth,
                           contact_share=round(float(r['contact'].mean()), 3)))
    (moves / 'motions.json').write_text(json.dumps(dict(schema='cove50.agility.motions.v1', fps_generated=library.FPS,
        joint_names=[B.m.joint(i).name for i in range(1, B.m.njnt)], motions=rows), indent=1) + '\n')
    if a.no_tape:
        return
    here = Path(__file__).resolve().parent
    for argv in ([here / 'tape.py', '--motions', moves, '--output', a.out / 'eval-tape', '--blend-s', .5],
                 [here.parent / 'motions.py', '--tape', a.out / 'eval-tape', '--output', a.out / 'eval']):
        subprocess.run([sys.executable, '-B', *map(str, argv)], check=True, cwd=here.parents[2])


if __name__ == '__main__':
    main()
