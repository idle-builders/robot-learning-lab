"""Review videos for the motor-needs calculation: the tracked chimp clip, the chimp-proportioned body copying it at the
clip's own timing, and the calculated joint torques against a motor's limit, side by side.

Left: ape_track.py's overlay of the clip. Right: the body (ape_motions.py's copy, kinematic, not a simulation), side
view following the pelvis. Bottom: hip pitch, knee and ankle pitch torque per frame from ape_needs.py (both sides,
the larger one), the motor's stall torque as a dashed line, frames no floor force can explain shaded grey, and a
cursor.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-chimp .venv/bin/python -B control/wbc/agility/ape_needs_video.py \
        --track .cache/work/ape-video/track --moves DIR/moves --needs DIR/traces --out DIR [--motor-Nm 3.63]
"""
import argparse
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
W, H, PLOT_H, FPS = 640, 360, 220, 24
JOINTS = (('hip_pitch', (40, 90, 220)), ('knee', (30, 150, 60)), ('ankle_pitch', (200, 120, 30)))


def plot_strip(tr, motor, width):
    """Static plot image (width x PLOT_H) and a function mapping frame index -> x pixel."""
    tau, ph = tr['tau'], tr['phantom_N']
    n = len(tau)
    img = np.full((PLOT_H, width, 3), 255, np.uint8)
    top = max(motor * 1.6, 1.)
    y = lambda v: int(PLOT_H - 25 - min(v, top) / top * (PLOT_H - 45))
    x = lambda i: int(50 + i / max(n - 1, 1) * (width - 60))
    bad = ph > .1 * tr['mg']
    for i in np.nonzero(bad)[0]:
        cv2.line(img, (x(i), 20), (x(i), PLOT_H - 25), (225, 225, 225), 1)
    for v in np.arange(0, top + 1e-9, 1 if top < 8 else 2):
        cv2.line(img, (45, y(v)), (width - 10, y(v)), (238, 238, 238), 1)
        cv2.putText(img, f'{v:.0f}', (10, y(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, .4, (90, 90, 90), 1, cv2.LINE_AA)
    for k in range(0, width - 60, 12):
        cv2.line(img, (50 + k, y(motor)), (56 + k, y(motor)), (0, 0, 200), 2)
    cv2.putText(img, f'motor stall {motor:.1f} N m', (width - 190, y(motor) - 6), cv2.FONT_HERSHEY_SIMPLEX, .45,
                (0, 0, 200), 1, cv2.LINE_AA)
    lx = 55
    for name, col in JOINTS:
        ids = tr['dof'][name]
        v = np.abs(tau[:, ids]).max(1)
        pts = np.array([[x(i), y(v[i])] for i in range(n)], np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        cv2.putText(img, name.replace('_pitch', ''), (lx, 15), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
        lx += 90
    cv2.putText(img, 'torque N m (grey: no floor force explains the frame)', (lx + 10, 15), cv2.FONT_HERSHEY_SIMPLEX, .42,
                (110, 110, 110), 1, cv2.LINE_AA)
    return img, x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--track', type=Path, required=True)
    ap.add_argument('--moves', type=Path, required=True)
    ap.add_argument('--needs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--motor-Nm', type=float, default=3.63, help='stall torque drawn as the limit (ST3025 at 11.1 V)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = ROOT / os.environ.get('APE0_MODEL_DIR', 'artifacts/robot/model/ape0-chimp')
    m = mujoco.MjModel.from_xml_path(str(model / 'ape0-rigid.xml'))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.1, 90, -8
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    opt.geomgroup[0] = 1
    dof = {n: m.jnt_dofadr[m.joint(n).id] for n in (f'{s}_{j}' for s in 'RL' for j in ('hip_pitch', 'knee', 'ankle_pitch'))}
    mg = float(m.body_subtreemass[1]) * 9.81
    for f in sorted(a.moves.glob('*.npz')):
        clip = f.stem.removeprefix('chimp-')
        z = np.load(f)
        q, fps = z['qpos'], float(z['fps'][0])
        pad = int(.25 * fps)
        tn = np.load(a.needs / f.name, allow_pickle=True)
        tr = dict(tau=tn['tau'], phantom_N=tn['phantom_N'], mg=mg,
                  dof={j: [dof[f'R_{j}'], dof[f'L_{j}']] for j, _ in JOINTS})
        strip, xof = plot_strip(tr, a.motor_Nm, 2 * W)
        vid = [fr for fr in imageio.get_reader(a.track / f'{clip}-overlay.mp4')]
        n = len(tr['tau'])
        w = imageio.get_writer(a.out / f'{clip}.mp4', fps=FPS, codec='libx264', quality=6, macro_block_size=8)
        for i in range(len(vid)):
            k = min(int(i / FPS * fps), n - 1)  # frame in the calculation (200 fps, from the clip's first frame)
            d.qpos[:] = q[pad + k]
            mujoco.mj_forward(m, d)
            cam.lookat[:] = [d.qpos[0], d.qpos[1], .2]
            r.update_scene(d, cam, opt)
            bot = r.render()
            img = strip.copy()
            cv2.line(img, (xof(k), 18), (xof(k), PLOT_H - 22), (0, 0, 0), 1)
            cv2.putText(img, f'{i / FPS:5.2f} s (clip timing)', (2 * W - 190, PLOT_H - 6), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (60, 60, 60), 1, cv2.LINE_AA)
            top = np.concatenate([cv2.resize(vid[i], (W, H)), bot], 1)
            w.append_data(np.concatenate([top, img], 0))
        w.close()
        print(clip, len(vid), 'frames', flush=True)


if __name__ == '__main__':
    main()
