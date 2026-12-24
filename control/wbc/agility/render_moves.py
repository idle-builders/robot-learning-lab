"""Render candidate moves on the APE0 model: one MP4 per move from stored poses.

A kinematic preview: each frame sets the model's pose from poses.npz (moveset.py --export) and draws it; no physics
step runs. The body is drawn with its convex collision pieces, which are solid and keep APE0's shape: the generated
model's visual meshes are decimated triangle soups with missing patches. Checkered floor on the model's own floor plane
(a second coplanar plane z-fights into speckles), a key light with shadows, a fill light, a camera that follows the
pelvis. Encodes with ffmpeg (FFMPEG env, libx264, yuv420p) and decodes every file back to count its frames.

    FFMPEG=... .venv/bin/python control/wbc/agility/render_moves.py --poses P.npz --meta moveset.json \
        --model-dir artifacts/robot/model/ape0-main --out DIR
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco
import numpy as np

W, H, FPS = 1280, 720, 30
FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')


def scene(model_dir, props=()):
    spec = mujoco.MjSpec.from_file(str(Path(model_dir) / 'ape0-rigid.xml'))
    spec.visual.map.znear, spec.visual.map.zfar = .02, 12.
    spec.visual.quality.shadowsize = 8192
    spec.visual.headlight.ambient = [.32, .32, .34]
    spec.visual.headlight.diffuse = [.12, .12, .12]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.60, .61, .59], rgb2=[.50, .51, .49], width=256, height=256)
    floor = spec.add_material(name='floor')
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    floor.texrepeat = [400, 400]  # 10 cm squares on the 40 m plane
    spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.93, .95, .97], rgb2=[.70, .76, .82], width=256, height=256)
    w = spec.worldbody
    planes = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    for g in planes:  # the model's own floor; a second coplanar plane would z-fight into speckles
        g.material, g.size, g.rgba = 'floor', [20, 20, .01], [1, 1, 1, 1]
    if not planes:
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, .01], material='floor', group=0)
    for i, (x0, x1, h) in enumerate(props):
        w.add_geom(name=f'box{i}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, .12, h / 2],
                   pos=[(x0 + x1) / 2, 0, h / 2], rgba=[.62, .55, .45, 1], group=0)
    # directional lights; the robot is kept near the origin (render() moves the floor instead), where the shadow map is
    key = w.add_light(pos=[.8, -1.0, 2.0], dir=[-.35, .45, -1], diffuse=[.62, .61, .59], specular=[.15, .15, .15],
                      castshadow=True)
    key.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill = w.add_light(pos=[-1.0, .8, 1.5], dir=[.5, -.4, -1], diffuse=[.28, .29, .32], castshadow=False)
    fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    m = spec.compile()
    body = [g for g in range(m.ngeom) if m.geom_group[g] == 3]
    m.geom_rgba[body] = [.78, .66, .52, 1]  # warm ape tone on the solid convex pieces
    return m


def render(model_dir, Q, props, path, azimuth=130., elevation=-8., distance=.95):
    m = scene(model_dir, props)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[3] = 1  # floor, props and the solid convex body pieces
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    look = None
    floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    boxes = [g for g in range(m.ngeom) if m.geom(g).name.startswith('box')]
    box0 = m.geom_pos[boxes].copy()
    enc = subprocess.Popen([FFMPEG, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                            '-preset', 'medium', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    period = .2  # the checker pattern repeats every 20 cm (10 cm squares)
    for q in Q:
        # treadmill: the robot stays near the origin, where the lights' shadow map is; the floor pattern and the props
        # move back by the distance travelled, so the motion reads the same
        dx, dy = q[0], q[1]
        d.qpos[:] = q
        d.qpos[0] -= dx
        d.qpos[1] -= dy
        m.geom_pos[floor, 0], m.geom_pos[floor, 1] = -(dx % period), -(dy % period)
        if boxes:
            m.geom_pos[boxes] = box0 - [dx, dy, 0]
        mujoco.mj_forward(m, d)
        target = np.array([d.qpos[0], d.qpos[1], max(.17, d.qpos[2] - .12)])  # rise with the body (box, jumps)
        look = target if look is None else look + .15 * (target - look)  # smooth follow
        cam.lookat[:] = look
        r.update_scene(d, cam, opt)
        enc.stdin.write(r.render().tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f'ffmpeg failed on {path}')
    r.close()
    return decoded(path)


def decoded(path):
    """Decode the whole file back (ffmpeg to null) and count its frames."""
    run = subprocess.run([FFMPEG, '-v', 'info', '-i', str(path), '-map', '0:v', '-f', 'null', '-'], capture_output=True,
                         text=True)
    import re
    frames = [int(n) for n in re.findall(r'frame=\s*(\d+)', run.stderr)]
    if run.returncode or not frames:
        raise RuntimeError(f'could not decode {path}')
    return dict(nb_read_frames=frames[-1], width=W, height=H)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--poses', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    poses = np.load(a.poses)
    meta = {m['name']: m for m in json.loads(Path(a.meta).read_text())}
    rows = {}
    for name in poses.files:
        if a.only and name not in a.only:
            continue
        mv = meta[name]
        info = render(a.model_dir, poses[name], [tuple(p) for p in mv.get('props', [])], out / f'{name}.mp4',
                      azimuth=mv.get('azimuth', 130.))
        rows[name] = dict(frames=int(info['nb_read_frames']), expected=int(len(poses[name])), width=info['width'],
                          height=info['height'], bytes=(out / f'{name}.mp4').stat().st_size)
        print(name, rows[name], flush=True)
    if a.only and (out / 'report.json').exists():  # a partial re-render keeps the other moves' rows
        rows = {**json.loads((out / 'report.json').read_text())['native']['videos'], **rows}
    (out / 'report.json').write_text(json.dumps(dict(native=dict(kind='kinematic preview, not physics',
                                                                   videos=rows)), indent=1))


if __name__ == '__main__':
    main()
