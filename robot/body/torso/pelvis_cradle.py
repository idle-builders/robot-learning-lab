"""Stage-2 pelvis battery cradle: the clean design-kit cradle (torso_carriers.cradle, T-j4yf5h) and its joint sleeves.
The cut of the earlier cradle around the swept hip parts (T-dgz6qv) is in Git history before 2026-12-25.

  .venv/bin/python -B robot/body/components/parts.py build torso.cradle
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for sub in ("robot/body/motor-refit", "robot/body", "robot/body/ape-proportions"):
    sys.path.insert(0, str(ROOT / sub))

OUT = ROOT / "artifacts/robot/body/torso/pelvis-cradle"
VARIANT = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
NAME = "combined__stage2_lower_pelvis_battery_cradle"   # the manifest part this builder rebuilds (its material: the part entry's process.material)
SLEEVES = f"{NAME}_steel_sleeves"


# ----------------------------------------------------------------------------- the pelvis core's seam walls (T-zqs8fr)


def build(max_tools=None):
    """The cradle rebuilt clean (torso_carriers.cradle, T-j4yf5h) and its 4 joint sleeves; records.json in OUT."""
    import motor_refit as MR
    import torso_carriers as TC
    from build123d import Compound
    from design_kit import connector as K
    solid, sites = TC.cradle()
    OUT.mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    rec = MR.save(NAME, solid.wrapped, "printed")
    rec.update(**BOM_CONFIG.mass_record(NAME, rec["volume_mm3"]),
               pelvis_cradle=dict(note="clean cradle on the design kit (torso_carriers.cradle, T-j4yf5h): floor + plug into the chassis' cell "
                                       "pocket, rear lugs on the chassis' back face, lid with pads over cell 09; laid out in the free space of "
                                       "the hip parts' swept hulls and the core halves' seam paths"))
    tubes = []
    for q in sites:
        a_, b_ = np.asarray(q["p_in"], float), np.asarray(q["p_out"], float)
        tubes.append(K.boolean("cut", K.cyl(tuple(a_), tuple(b_), q["od"] / 2), [K.cyl(tuple(a_ + (a_ - b_) * 0.05), tuple(b_ + (b_ - a_) * 0.05), q["id"] / 2)]))
    srec = MR.save(SLEEVES, Compound(children=tubes).wrapped, "purchased")
    srec.update(BOM_CONFIG.mass_record(SLEEVES, srec["volume_mm3"], "pelvis-cradle", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
    (OUT / "records.json").write_text(json.dumps(dict(records={NAME: rec, SLEEVES: srec}, sites=sites), indent=1) + "\n")
    print("wrote", OUT / "records.json", f"volume {rec['volume_mm3']:.0f} mm3, sleeves {len(sites)}, valid {rec['native_validity']}", flush=True)
