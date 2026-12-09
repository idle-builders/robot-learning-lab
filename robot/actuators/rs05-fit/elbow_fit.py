"""Elbow fit of round motors: the arm's outer width (x) and depth (y) around the elbow axis on each variant manifest of
robot/body/rs05/rs05_cheek_body.py (APE0_ELBOW_MOTOR=...), against today's arm (the selected body, raised with the shoulder),
and side-by-side renders of the right arm.

Per manifest: the convex outline of every right-arm part at the elbow (covers, motor, connectors) in horizontal sections at the
elbow axis and 12 / 23 mm above and below it; width and depth in mm and their growth over today's arm.

    .venv/bin/python -B robot/actuators/rs05-fit/elbow_fit.py --variant rs05=PATH --variant dm-j3507=PATH ... \
        --out robot/actuators/rs05-fit/elbow-fit.json --renders DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import MultiPoint

ROOT = Path(__file__).resolve().parents[3]
for d in ("robot/body", "robot/body/bom", "robot/body/checks"):
    sys.path.insert(0, str(ROOT / d))
from bodylib import load_mesh  # noqa: E402

TODAY = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"
COVERS = ("R_upper_arm_lower_cover", "R_fore_front_hard_cover", "R_fore_back_hard_cover")
ELBOW_Z = 219.7638 + 12.0          # the elbow axis with the arm raised 12 mm (shoulder pitch drum)
LEVELS = (-23, -12, 0, 12, 23)


VISIBLE = True     # every right-arm part at the elbow (motor, connectors, covers); False: the covers alone


def arm_parts(man, lift):
    """Every part on the right arm (x > 95 mm) whose bounds cross the measured levels: what you see at the elbow."""
    out = []
    for p in man["parts"]:
        b, o = p.get("bounds_mm"), p.get("placement_offset_mm") or [0.0, 0.0, 0.0]
        if b and b[0][0] + o[0] > 95.0 and b[0][2] + o[2] + lift < ELBOW_Z + max(LEVELS) and b[1][2] + o[2] + lift > ELBOW_Z + min(LEVELS):
            out.append(p["name"])
    return out


def covers(manifest, lift=0.0):
    man = json.loads(Path(manifest).read_text())
    by = {p["name"]: p for p in man["parts"]}
    out = []
    for n in (arm_parts(man, lift) if VISIBLE else COVERS):
        p = by[n]
        m = load_mesh(p["mesh"])
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        m.apply_translation([0, 0, lift])
        out.append(m)
    return trimesh.util.concatenate(out)


def outline(mesh, z):
    s = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    return MultiPoint([tuple(q) for q in np.vstack(s.discrete)[:, :2]]).convex_hull


def measure(mesh):
    rows = {}
    for dz in LEVELS:
        b = outline(mesh, ELBOW_Z + dz).bounds
        rows[dz] = dict(width_mm=round(b[2] - b[0], 1), depth_mm=round(b[3] - b[1], 1), x=[round(b[0], 1), round(b[2], 1)],
                        y=[round(b[1], 1), round(b[3], 1)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", default=[], help="NAME=manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--renders")
    ap.add_argument("--covers-only", action="store_true", help="measure the three covers alone (the first fit study)")
    a = ap.parse_args()
    global VISIBLE
    VISIBLE = not a.covers_only
    today = measure(covers(TODAY, 12.0))       # today's covers sit 12 mm lower than on the raised-shoulder variants
    res = dict(schema="ape0.elbow-fit.v1", method=__doc__.strip(), elbow_axis_z_mm=ELBOW_Z, today=today, variants={})
    print(f"{'arm':10s} " + "  ".join(f"dz {dz:+3d}: w x d" for dz in LEVELS) + "   max growth w / d")
    print(f"{'today':10s} " + "  ".join(f"{today[dz]['width_mm']:5.1f} x {today[dz]['depth_mm']:4.1f}" for dz in LEVELS))
    for v in a.variant:
        name, path = v.split("=", 1)
        m = measure(covers(path))
        gw = max(m[dz]["width_mm"] - today[dz]["width_mm"] for dz in LEVELS)
        gd = max(m[dz]["depth_mm"] - today[dz]["depth_mm"] for dz in LEVELS)
        res["variants"][name] = dict(manifest=path, levels=m, width_growth_max_mm=round(gw, 1), depth_growth_max_mm=round(gd, 1))
        print(f"{name:10s} " + "  ".join(f"{m[dz]['width_mm']:5.1f} x {m[dz]['depth_mm']:4.1f}" for dz in LEVELS) + f"   {gw:+.1f} / {gd:+.1f}")
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.renders:
        sys.path.insert(0, str(Path(__file__).parent))
        import views as V
        from PIL import Image
        rd = Path(a.renders); rd.mkdir(parents=True, exist_ok=True)
        V.PLAIN = True
        right = r"^L_|^upper__L|lower__L"
        imgs = [Image.open(V.render(json.loads(TODAY.read_text()), rd / "arm-today.png", None, "solid", "[[0.11,0,0.24],0.6]", {}, 480, right))]
        for v in a.variant:
            name, path = v.split("=", 1)
            imgs.append(Image.open(V.render(json.loads(Path(path).read_text()), rd / f"arm-{name}.png", None, "solid",
                                            "[[0.11,0,0.25],0.6]", {}, 480, right)))
        C = Image.new("RGB", (imgs[0].width, imgs[0].height * len(imgs)), "white")
        for i, im in enumerate(imgs):
            C.paste(im, (0, i * im.height))
        C.save(rd / "compare-elbow-motors.png")
        print("renders in", rd)


if __name__ == "__main__":
    main()
