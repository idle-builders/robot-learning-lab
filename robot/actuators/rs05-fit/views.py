"""Owner views of a body manifest or a part subset (MuJoCo offscreen; MUJOCO_GL=cgl on macOS, egl on Linux).

Views follow docs/design/design-kit.md section 1: the owner camera (front + outside, 49 deg above), front, side, top.
Parts are grouped by category colour; shells may be drawn translucent or hidden.

    MUJOCO_GL=cgl .venv/bin/python -B robot/actuators/rs05-fit/views.py MANIFEST OUT.png [--parts REGEX] [--shells solid|clear|off]
        [--focus leg|arm|body] [--pose JOINT=DEG ...]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / '.cache/work/rs05-views'
SKIP_ROLES = {'fastener_proxy', 'nominal_hardware', 'fastener', 'standard_nominal', 'standard_fastener_reference',
              'compression_limit_sleeves', 'adhesive_allocation', 'produced_backing', 'cut_stock'}
COL = dict(shell=(0.88, 0.83, 0.74), struct=(0.80, 0.80, 0.82), motor=(0.24, 0.25, 0.27), rs05=(0.93, 0.47, 0.13),
           new=(0.30, 0.52, 0.86), cell=(0.38, 0.66, 0.40), elec=(0.58, 0.58, 0.38))
FOCUS = dict(  # lookat (m), distance; per view azimuth / elevation
    leg=([0.0, 0.0, 0.15], 0.75), arm=([0.0, 0.0, 0.31], 0.8), body=([0.0, 0.0, 0.25], 1.25))
VIEWS = (('owner', 120, -49), ('front', 90, 0), ('side', 0, 0), ('top', 90, -89))


PLAIN = False   # --plain: new parts drawn in today's colours (no highlight)


def category(p):
    r, n = p['role'], p['name']
    if p.get('rs05_new') and not PLAIN:
        return 'rs05' if r == 'motor' else 'new'
    if r == 'body_shell':
        return 'shell'
    if r in ('motor', 'actuator', 'output', 'output_horn', 'servo_output_shaft') or 'servo' in r:
        return 'motor'
    if r.startswith('battery'):
        return 'cell'
    if r in ('source_power_board', 'purchased_module', 'candidate_sensor', 'authored_harness', 'supplier_native'):
        return 'elec'
    return 'struct'


def load(p):
    sys.path.insert(0, str(ROOT / 'robot/body/checks'))
    from bodylib import load_mesh
    mf = ROOT / p['mesh']
    stamp = str(mf.stat().st_mtime_ns) if mf.exists() else p.get('mesh_sha256', '')
    key = hashlib.sha1((p['mesh'] + stamp + json.dumps(p.get('placement_offset_mm'))).encode()).hexdigest()[:16]
    f = CACHE / 'dec' / f'{key}.npz'
    if f.exists():
        z = np.load(f)
        return trimesh.Trimesh(z['v'], z['f'], process=False)
    m = load_mesh(p['mesh'])
    if p.get('placement_offset_mm'):
        m.apply_translation(p['placement_offset_mm'])
    if len(m.faces) > 6000:
        try:
            d = m.simplify_quadric_decimation(face_count=6000)
            m = d if len(d.faces) < 20000 else m.convex_hull
        except Exception:
            m = m.convex_hull
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, v=m.vertices, f=m.faces)
    return m


def posed(man, pose_deg):
    """World transform per link for a pose {joint: deg} (joint tree of the manifest)."""
    J = {j['name']: j for j in man['joints']}
    child = {j['child']: j for j in man['joints']}
    T = {}

    def link_T(link):
        if link in T:
            return T[link]
        j = child.get(link)
        if j is None:
            T[link] = np.eye(4)
            return T[link]
        P = link_T(j['parent'])
        q = pose_deg.get(j['name'], 0.0)
        R = trimesh.transformations.rotation_matrix(np.radians(q), j['axis_world_neutral'], j['origin_world_mm'])
        T[link] = P @ R
        return T[link]
    return link_T


def render(man, out, parts_re=None, shells='clear', focus='leg', pose=None, size=640, exclude_re=None):
    import mujoco
    from PIL import Image
    link_T = posed(man, pose or {})
    d = CACHE / 'scene' / hashlib.sha1(str(out).encode()).hexdigest()[:10]
    d.mkdir(parents=True, exist_ok=True)
    groups = {}
    for p in man['parts']:
        if not p.get('mesh') or p['role'] in SKIP_ROLES:
            continue
        if parts_re and not re.search(parts_re, p['name']):
            continue
        if exclude_re and re.search(exclude_re, p['name']):
            continue
        c = category(p)
        if c == 'shell' and shells == 'off':
            continue
        m = load(p).copy()
        m.apply_transform(link_T(p['owning_link']))
        groups.setdefault(c, []).append(m)
    assets, geoms = [], []
    for c, ms in groups.items():
        chunk, n, k = [], 0, 0
        for m in ms + [None]:
            if m is None or (n + len(m.faces) > 150000 and chunk):
                mm = trimesh.util.concatenate(chunk)
                mm.apply_scale(0.001)
                name = f'{c}_{k}'
                mm.export(d / f'{name}.stl')
                assets.append(f'<mesh name="{name}" file="{name}.stl"/>')
                a = 0.38 if (c == 'shell' and shells == 'clear') else 1.0
                r, g, b = COL[c]
                geoms.append(f'<geom type="mesh" mesh="{name}" rgba="{r} {g} {b} {a}" contype="0" conaffinity="0"/>')
                chunk, n, k = [], 0, k + 1
            if m is not None:
                chunk.append(m)
                n += len(m.faces)
    xml = f"""<mujoco><compiler meshdir="."/><visual><global offwidth="{size * 2}" offheight="{size * 2}"/>
<headlight ambient="0.38 0.38 0.38" diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/></visual>
<asset><texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>{''.join(assets)}</asset>
<worldbody><light pos="0.4 -0.8 1.2" dir="-0.3 0.6 -0.8" diffuse="0.45 0.45 0.45"/>
<light pos="-0.5 0.6 0.9" dir="0.4 -0.5 -0.6" diffuse="0.22 0.22 0.22"/>{''.join(geoms)}</worldbody></mujoco>"""
    (d / 'scene.xml').write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(d / 'scene.xml'))
    model.vis.global_.fovy = 28
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, size, size)
    look, dist = (json.loads(focus) if focus.startswith('[') else FOCUS[focus]) if isinstance(focus, str) else focus
    imgs = []
    for _, az, el in VIEWS:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(data, cam)
        imgs.append(Image.fromarray(r.render()))
    canvas = Image.new('RGB', (size * len(imgs), size), 'white')
    for i, im in enumerate(imgs):
        canvas.paste(im, (i * size, 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('out')
    ap.add_argument('--parts')
    ap.add_argument('--exclude')
    ap.add_argument('--shells', default='clear', choices=('solid', 'clear', 'off'))
    ap.add_argument('--focus', default='leg')
    ap.add_argument('--pose', nargs='*', default=[])
    ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--plain', action='store_true')
    a = ap.parse_args()
    global PLAIN
    PLAIN = a.plain
    man = json.loads(Path(a.manifest).read_text())
    pose = {k: float(v) for k, v in (s.split('=') for s in a.pose)}
    print(render(man, a.out, a.parts, a.shells, a.focus, pose, a.size, a.exclude))


if __name__ == '__main__':
    main()
