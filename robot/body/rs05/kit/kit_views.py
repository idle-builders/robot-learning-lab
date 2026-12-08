"""Close-up renders for the RS05 design kit: a few meshes (actuators, connector, sleeves) in plain colours, MuJoCo offscreen
(MUJOCO_GL=cgl on macOS). The owner camera (front + outside, 49 deg above) and three orthographic-ish views by default.

    render([(mesh_mm, (r, g, b), alpha), ...], out_png, views=VIEWS, size=520)

Derived output only; recreated by the script that calls it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / ".cache/work/rs05-kit/scene"
VIEWS = (("owner", 120, -40), ("front", 90, 0), ("side", 0, 0), ("top", 90, -89))
COL = dict(rs05=(0.93, 0.47, 0.13), servo=(0.24, 0.25, 0.27), print=(0.30, 0.52, 0.86), print2=(0.38, 0.66, 0.40),
           sleeve=(0.75, 0.75, 0.78), screw=(0.55, 0.55, 0.60), old=(0.80, 0.80, 0.82), ghost=(0.6, 0.6, 0.6))


def render(items, out, views=VIEWS, size=520, look=None, dist=None, labels=None):
    """items: [(trimesh in mm, rgb, alpha)]. look: centre (mm) or the items' bounding-box centre; dist: camera distance (mm)
    or 2.6 x the bounding radius. One row of views, saved to out (png). Returns out."""
    import mujoco
    from PIL import Image, ImageDraw
    key = hashlib.sha1(str(out).encode()).hexdigest()[:10]
    d = CACHE / key
    d.mkdir(parents=True, exist_ok=True)
    assets, geoms, V = [], [], []
    for i, (m, rgb, a) in enumerate(items):
        mm = m.copy()
        if len(mm.faces) > 150000:
            mm = mm.simplify_quadric_decimation(face_count=150000)
        V.append(mm.vertices)
        mm.apply_scale(0.001)
        mm.export(d / f"m{i}.stl")
        assets.append(f'<mesh name="m{i}" file="m{i}.stl"/>')
        geoms.append(f'<geom type="mesh" mesh="m{i}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} {a}" contype="0" conaffinity="0"/>')
    P = np.vstack(V)
    lo, hi = P.min(0), P.max(0)
    c = np.asarray(look, float) if look is not None else 0.5 * (lo + hi)
    dist = dist if dist is not None else 4.6 * 0.5 * float(np.linalg.norm(hi - lo))
    xml = f"""<mujoco><compiler meshdir="."/><visual><global offwidth="{size * 2}" offheight="{size * 2}"/>
<headlight ambient="0.42 0.42 0.42" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/><quality shadowsize="0"/></visual>
<asset><texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>{''.join(assets)}</asset>
<worldbody><light pos="0.4 -0.8 1.2" dir="-0.3 0.6 -0.8" diffuse="0.4 0.4 0.4"/>
<light pos="-0.5 0.6 0.9" dir="0.4 -0.5 -0.6" diffuse="0.2 0.2 0.2"/>{''.join(geoms)}</worldbody></mujoco>"""
    (d / "scene.xml").write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(d / "scene.xml"))
    model.vis.global_.fovy = 24
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, size, size)
    ims = []
    for name, az, el in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = c * 0.001
        cam.distance, cam.azimuth, cam.elevation = dist * 0.001, az, el
        r.update_scene(data, cam)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((8, 6), name, fill=(60, 60, 60))
        ims.append(im)
    r.close()
    head = 22 if labels else 0
    canvas = Image.new("RGB", (size * len(ims), size + head), "white")
    if labels:
        ImageDraw.Draw(canvas).text((8, 5), labels, fill=(20, 20, 20))
    for i, im in enumerate(ims):
        canvas.paste(im, (i * size, head))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def stack(pngs, out):
    """Images stacked top to bottom (same width or padded)."""
    from PIL import Image
    ims = [Image.open(p) for p in pngs]
    w = max(i.width for i in ims)
    C = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
    y = 0
    for i in ims:
        C.paste(i, (0, y)); y += i.height
    C.save(out)
    return out
