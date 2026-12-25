"""Foot FSR backing discs and their bond layers: the native STEP of each, one pair per FSR 402 site under the foot pad.

Each FSR site carries a stainless shim disc bonded to the sole (the backing the sensor rests on) and the adhesive layer
between disc and sole (the bond). Both are discs of the coupon's backing diameter, centred on the site, at the coupon's
stack heights (robot/electronics/sensing/foot-contact-coupon.json: stack.backing_disk_Z_mm, stack.bond_layer_Z_mm,
stack.backing_disk_diameter_mm). Sites come from right_sites; the left foot is the mirror (x -> -x). The frame is the
STEP frame of the v4 foot-contact study (studies/cove50-sensor-integration/foot-contact/build.py, Git history commit
4b79b740d), which first wrote these files; the body manifests place each STEP with their native_step_offset_mm.

  .venv/bin/python -B robot/electronics/sensing/fsr_backings.py [--out DIR]

Output (recreated by this script): DIR/<side>_<site>_backing.step and DIR/<side>_<site>_bond.step for R and L and each
site, default DIR artifacts/cove50-sensor-integration/v4/parts. The meshes beside them are not written here.

The files are written byte-identical to the v4 export, so they still hash to the native_step_sha256 the body manifests
recorded: the STEP header carries the v4 export time, and each product occurrence keeps the number OpenCascade gave it
in that export session (a per-process counter; the sensor and actuator of each site took the numbers between).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from build123d import Compound, Cylinder, export_step

ROOT = Path(__file__).resolve().parents[3]
COUPON = ROOT / "robot/electronics/sensing/foot-contact-coupon.json"
OUT = ROOT / "artifacts/cove50-sensor-integration/v4/parts"

# (export time, product occurrence) of each file in the v4 export (recovered against the recorded sha256)
V4_EXPORT = {
    "R_toe_lateral_backing": ("2026-10-23T18:10:22", 29), "R_toe_lateral_bond": ("2026-10-23T18:10:22", 30),
    "R_heel_lateral_backing": ("2026-10-23T18:10:22", 60), "R_heel_lateral_bond": ("2026-10-23T18:10:22", 61),
    "R_mid_medial_backing": ("2026-10-23T18:10:23", 91), "R_mid_medial_bond": ("2026-10-23T18:10:23", 92),
    "L_toe_lateral_backing": ("2026-10-23T18:10:54", 148), "L_toe_lateral_bond": ("2026-10-23T18:10:54", 149),
    "L_heel_lateral_backing": ("2026-10-23T18:10:55", 179), "L_heel_lateral_bond": ("2026-10-23T18:10:55", 180),
    "L_mid_medial_backing": ("2026-10-23T18:10:56", 210), "L_mid_medial_bond": ("2026-10-23T18:10:56", 211),
}


def disc(radius, z0, z1, x, y):
    """A disc from z0 to z1 centred on (x, y), built as the v4 study built it (same float path, same bytes)."""
    return Cylinder(radius, z1 - z0).translate((x, y, (z0 + z1) / 2))


def discs():
    """{part name: disc solid}: the backing and the bond of every site, both feet."""
    cfg = json.loads(COUPON.read_text())
    stack = cfg["stack"]
    radius = stack["backing_disk_diameter_mm"] / 2
    out = {}
    for side in ("R", "L"):
        for site in cfg["right_sites"]:
            x, y = site["xy_mm"]
            x = x if side == "R" else -x
            out[f"{side}_{site['id']}_backing"] = disc(radius, *stack["backing_disk_Z_mm"], x, y)
            out[f"{side}_{site['id']}_bond"] = disc(radius, *stack["bond_layer_Z_mm"], x, y)
    return out


def write(name, solid, path):
    stamp, occ = V4_EXPORT[name]
    export_step(Compound(children=list(solid.solids()), label=name), str(path), timestamp=stamp)
    text = re.sub(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\('\d+'", f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{occ}'", path.read_text(), count=1)
    # the build's read hook (components/readhook) fixes the header time of every STEP OpenCascade writes (2000-01-01T00:00:00, same width): set the v4 time back
    text = re.sub(r"(FILE_NAME\('(?:[^']|'')*',')\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(')", rf"\g<1>{stamp}\g<2>", text, count=1)
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, solid in discs().items():
        path = a.out / f"{name}.step"
        write(name, solid, path)
        bb = solid.bounding_box()
        print(f"{name}: volume {solid.volume:.4f} mm3, bounds {[round(v, 4) for v in (*bb.min, *bb.max)]} -> {path}")


if __name__ == "__main__":
    main()
