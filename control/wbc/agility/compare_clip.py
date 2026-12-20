"""Side-by-side clips of evaluated segments from two bodies' runs, each drawn with its own model, plus the reference.

    APE0_MODEL_DIR=...   .venv-control/bin/python -B control/wbc/agility/compare_clip.py render \
        --evaluate artifacts/runs/RUN/evidence/evaluate-native --segments SEG ... --world 0 --label RS05 --out A.npz
    APE0_ARM_SCALE=...   (the same for the other run)                                              --out B.npz
    .venv-control/bin/python -B control/wbc/agility/compare_clip.py stack A.npz B.npz --out clip.mp4

render draws each segment's world from the native trace (rendering of retained state, no physics) with the body that
APE0_MODEL_DIR (or R3 with its scaling variables) names, and the reference pose on the first run. stack puts the
panels side by side at 50 Hz. Same world index in each run means the same reset draw.
"""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
W, H = 400, 400


def model():
    sys.path.insert(0, str(HERE))
    import body
    spec = body.robot_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], rgba=[.25, .28, .3, 1])
    spec.worldbody.add_light(pos=[1, -1, 2], dir=[-1, 1, -2], diffuse=[.8, .8, .8])
    return spec.compile()


def draw(m, qpos, label, collision=False):
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    if collision:  # the shapes the physics uses (generated models: V-HACD hulls in group 3) instead of the visual meshes
        opt.geomgroup[:] = 0
        opt.geomgroup[0] = opt.geomgroup[3] = 1
        m.geom_rgba[m.geom_contype > 0] = [.72, .74, .78, 1]
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = .9, 135, -12
    out = []
    for q in qpos:
        d.qpos[:] = q
        d.qpos[:2] -= qpos[0, :2]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = d.qpos[:3] - [0, 0, .08]
        r.update_scene(d, cam, opt)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((8, 8), label, fill=(235, 235, 235))
        out.append(np.asarray(im))
    return np.array(out)


def render(a):
    m = model()
    panels, ref = [], []
    for seg in a.segments:
        t = np.load(a.evaluate / f'{seg}-nominal-teacher.npz')
        q = t['qpos'][:, a.world].astype(float)
        panels.append(draw(m, q, f'{a.label}: {seg}', a.collision))
        rq = q.copy()
        rq[:, :3], rq[:, 3:7], rq[:, 7:] = t['ref_anchor_pos'][:, a.world], t['ref_anchor_quat'][:, a.world], t['ref_joint_pos'][:, a.world]
        ref.append(draw(m, rq, f'reference ({a.label}): {seg}', a.collision))
    np.savez_compressed(a.out, run=np.concatenate(panels), ref=np.concatenate(ref))


def stack(a):
    import imageio.v2 as imageio
    runs = [np.load(p) for p in a.panels]
    n = min(len(r['run']) for r in runs)
    frames = np.concatenate([runs[0]['ref'][:n]] + [r['run'][:n] for r in runs], axis=2)
    imageio.mimwrite(a.out, frames, fps=50, codec='libx264', quality=7, macro_block_size=8)
    print(a.out, frames.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('render')
    r.add_argument('--evaluate', type=Path, required=True)
    r.add_argument('--segments', nargs='+', required=True)
    r.add_argument('--world', type=int, default=0)
    r.add_argument('--label', required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--collision', action='store_true', help='draw the collision shapes instead of the visual meshes')
    s = sub.add_parser('stack')
    s.add_argument('panels', nargs='+', type=Path)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    render(a) if a.cmd == 'render' else stack(a)


if __name__ == '__main__':
    main()
