"""Foot FSR sensors: the manufacturer's FSR 402 short-tail STEP placed at each FSR site under the foot pad.

The source is Interlink's own CAD (SOURCE below: URL, zip and STEP sha256), an external input kept in the private store
(data/blob-store.sqlite index; infra/storage/blob_store.require restores it when it is not on disk). Each site takes the
source's 8 bodies (28 solids, solder tabs included) rigidly, as the v4 foot-contact study placed them
(studies/cove50-sensor-integration/foot-contact/build.py, Git history commit 4b79b740d): the source disc centre (XZ) to
the origin, Rx 90 (the tail along +y), Rz the site rotation, then to the site with the rear adhesive on the backing disc
(foot-contact-coupon.json placement). The left foot takes the mirrored site and the negated rotation; the sensor itself
is never mirrored (a bought part). The frame is the STEP frame of the v4 study; the body manifests place each STEP with
their native_step_offset_mm.

  .venv/bin/python -B robot/electronics/sensing/fsr_sensors.py [--out DIR]

Output (recreated by this script): DIR/<side>_<site>_sensor.step for R and L and each site, default DIR
artifacts/cove50-sensor-integration/v4/parts. The meshes beside them are not written here.

The files are written byte-identical to the v4 export, so they still hash to the native_step_sha256 the body manifests
recorded: the STEP header carries the v4 export time, and the product occurrences carry the numbers OpenCascade's
per-process counter gave them in that session (the v4 study exported the backing, bond and puck of each site between
the sensors, and its pad, sole and context parts between the feet). The counter is advanced to each sensor's first
number with throwaway exports, since renumbering after the write would change the writer's line wrapping.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from build123d import Axis, Box, Compound, export_step, import_step

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from infra.storage.blob_store import require  # noqa: E402

COUPON = ROOT / "robot/electronics/sensing/foot-contact-coupon.json"
OUT = ROOT / "artifacts/cove50-sensor-integration/v4/parts"
SOURCE = dict(
    path="artifacts/cove50-sensor-integration/contact-sources/30-00016-FSR 402 Short Tail.STEP",
    sha256="fb2754b357fba4e86322d94df5818ead44f9bd1b6327336a43ee771e0afa6365",
    url="https://www.interlinkelectronics.com/downloads/cad-models/fsr-402-short-cad.zip",
    zip_sha256="66bdb3b1d3585d26589dd44b67d74455336b8bee04c1f4d4c28c9fb2834235c3",
    member="30-00016-FSR 402 Short Tail.STEP",
    retrieved=["2026-10-23", "2026-12-16 (zip sha256 equal; owner-approved download, T-bz6vky)"],
)

# (export time, first product occurrence) of each file in the v4 export (recovered against the recorded sha256)
V4_EXPORT = {
    "R_toe_lateral_sensor": ("2026-10-23T18:10:21", 1), "R_heel_lateral_sensor": ("2026-10-23T18:10:22", 32),
    "R_mid_medial_sensor": ("2026-10-23T18:10:23", 63), "L_toe_lateral_sensor": ("2026-10-23T18:10:54", 120),
    "L_heel_lateral_sensor": ("2026-10-23T18:10:54", 151), "L_mid_medial_sensor": ("2026-10-23T18:10:55", 182),
}
OCC = re.compile(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\('(\d+)'")


def source():
    """The manufacturer STEP, restored from the private store when missing, checked against its sha256."""
    import hashlib
    path = Path(require(ROOT / SOURCE["path"]))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE["sha256"]:
        raise RuntimeError(f"{path}: sha256 differs from the recorded {SOURCE['sha256']}")
    return import_step(str(path))


def sensors():
    """{part name: placed sensor compound} for both feet."""
    cfg = json.loads(COUPON.read_text())
    pl = cfg["placement"]
    cx, cz = pl["source_disk_center_XZ_mm"]
    z = pl["rear_adhesive_world_Z_mm"] - pl["source_rear_adhesive_Y_mm"]
    raw = source()
    out = {}
    for side in ("R", "L"):
        for site in cfg["right_sites"]:
            x, y = site["xy_mm"]
            rz = site["rotation_Z_deg"]
            if side == "L":
                x, rz = -x, -rz
            placed = [Compound(children=list(q.solids())).translate((-cx, 0, -cz)).rotate(Axis.X, pl["rotation_X_deg"])
                      .rotate(Axis.Z, rz).translate((x, y, z)) for q in raw.children]
            out[f"{side}_{site['id']}_sensor"] = Compound(children=placed)
    return out


class Counter:
    """OpenCascade's product-occurrence counter of this process (one number per exported solid), moved on by throwaway
    exports outside the repository."""

    def __init__(self, tmp):
        self.last, self.tmp = 0, Path(tmp) / "advance.step"

    def seen(self, path):
        ids = [int(v) for v in OCC.findall(Path(path).read_text())]
        self.last = max(ids + [self.last])

    def advance_to(self, first):
        k = first - 1 - self.last
        if k < 0:
            raise RuntimeError(f"occurrence counter already at {self.last}, past {first - 1}")
        if k:
            export_step(Compound(children=[Box(1, 1, 1).translate((3 * i, 0, 0)) for i in range(k)]), str(self.tmp))
            self.seen(self.tmp)
        if self.last != first - 1:
            raise RuntimeError(f"occurrence counter at {self.last}, wanted {first - 1}")


def write(name, shape, path, counter):
    stamp, first = V4_EXPORT[name]
    counter.advance_to(first)
    export_step(Compound(children=list(shape.solids()), label=name), str(path), timestamp=stamp)
    counter.seen(path)
    # the build's read hook (components/readhook) fixes the header time of every STEP OpenCascade writes (2000-01-01T00:00:00, same width): set the v4 time back
    text = re.sub(r"(FILE_NAME\('(?:[^']|'')*',')\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(')", rf"\g<1>{stamp}\g<2>", path.read_text(), count=1)
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fsr-sensors-") as tmp:
        counter = Counter(tmp)
        for name, shape in sorted(sensors().items(), key=lambda kv: V4_EXPORT[kv[0]][1]):
            path = a.out / f"{name}.step"
            write(name, shape, path, counter)
            bb = shape.bounding_box()
            print(f"{name}: {len(shape.solids())} solids, volume {shape.volume:.4f} mm3, "
                  f"bounds {[round(v, 4) for v in (*bb.min, *bb.max)]} -> {path}")


if __name__ == "__main__":
    main()
