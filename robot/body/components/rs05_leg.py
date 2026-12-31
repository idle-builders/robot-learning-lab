"""RS05 leg components (leg set rs05: APE0_LEGS=rs05 or body.legs; robot/body/rs05-leg/): the leg with RobStride RS05 drums at hip pitch, knee and ankle pitch.

They stand in for main's leg (`REPLACES`: parts.py leaves those components out of the body), which the
other leg set builds. `overlay` turns main's layout into this body's: old leg parts out, joints and kept servos moved, rows of
the new parts in (leg_overlay.py).

Components (R built, L its mirror; the drums are placed per side, a motor has no mirror):
  rs05_leg.hip-yaw, .pitch-roll, .thigh, .shin, .ankle   leg_connectors.py: the printed part, its steel tubes, washers and screws
  rs05_leg.hip-cap, .thigh-shell, .shin-cover            leg_shells.py (meshes): the shells, their tubes and M2 screws
  rs05_leg.foot-plate, .foot-screws, .foot-boot          leg_foot.py: main's foot with the servo's cradle turned, the case screws, the boot
  rs05_leg.motors                                        the six drums, case and output flange, from the split maker STEP
  rs05_leg.roll-servo                                    main's foot-roll servo, turned 180 deg (skeleton/rs05-foot-roll-servo.json)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEG = ROOT / "robot/body/rs05-leg"
for p in (LEG, ROOT / "robot/body"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SOURCES = ["robot/body/rs05-leg", "robot/actuators/interfaces/standard-parts.json"]
SKELETON, SERVO = (ROOT / "robot/body/skeleton" / f for f in ("rs05-leg.json", "rs05-foot-roll-servo.json"))
CONNECTORS = {"hip-yaw": "hip_yaw", "pitch-roll": "pitch_roll", "thigh": "thigh", "shin": "shin", "ankle": "ankle"}
SHELLS, FOOT = ("hip-cap", "thigh-shell", "shin-cover"), {"foot-plate": "plate", "foot-screws": "case_screws", "foot-boot": "boot"}
COMPONENTS = {**{f"rs05_leg.{c}": k for c, k in CONNECTORS.items()}, **{f"rs05_leg.{c}": c for c in (*SHELLS, *FOOT)}, "rs05_leg.motors": "motors", "rs05_leg.roll-servo": "roll-servo"}
LEGS = "rs05"                                                              # in the body with this leg set only (definitions.legs)
REPLACES = ("leg.", "foot.", "hip.pieces")


def skeleton_of(component: str) -> Path:
    return SERVO if component == "rs05_leg.roll-servo" else SKELETON


def overlay(layout: dict) -> dict:
    import leg_overlay
    return leg_overlay.apply(layout)


def build(component: str, level: str) -> dict:
    stage = COMPONENTS[component]
    if stage == "roll-servo":
        import foot
        foot.skeleton_of = lambda c: SERVO
        return foot.build("foot.roll-servo", level)
    json.loads(SKELETON.read_text())
    if stage == "motors":
        return _motors()
    if stage in SHELLS:
        import leg_shells
        return leg_shells.build(stage, level)
    if stage in FOOT:
        import leg_foot
        return leg_foot.case_screws() if stage == "foot-screws" else getattr(leg_foot, FOOT[stage])(level)
    import leg_connectors as C
    from design_kit import connector as KC
    r = C.PARTS[stage](level)
    screws, tubes, washers = C.solids_of(r["screws"])
    right = {f"rs05_{stage}": [r["body"]], f"rs05_{stage}_steel_sleeves": [s for t in tubes for s in t.solids()],
             **{f"rs05_{stage}_washer_{i}": list(w.solids()) for i, w in enumerate(washers)}, **{f"rs05_{n}": list(s.solids()) for n, s in screws.items()},
             **{f"rs05_{stage}_insert_{i}": list(q.solids()) for i, q in enumerate(C.inserts(stage))}}
    out = {}
    for n, solids in right.items():
        out[f"R_{n}"] = solids
        out[f"L_{n}"] = [KC.mirror_x(s) for s in solids]
    return out


def _motors() -> dict:
    import leg_layout as L
    import numpy as np
    from build123d import import_step
    from design_kit import connector as KC
    step = ROOT / L.rs05()["step"]
    if not step.exists():                       # derived from the maker's STEP: a fresh checkout has only the source
        sys.path.insert(0, str(ROOT / "robot/actuators/interfaces"))
        import standard_parts
        standard_parts.split_rs05()
    case, flange = import_step(str(step)).solids()
    out = {}
    for j in L.DRUMS:
        for s in "RL":
            out[f"{s}_{j}_RS05_case"] = [KC.transformed(case, L.drum_T(j, "case", s))]
            out[f"{s}_{j}_RS05_output"] = [KC.transformed(flange, L.drum_T(j, "output", s))]
    T_roll = np.eye(4); T_roll[2, 3] = L.ROLL_DZ
    inp = ROOT / "artifacts/robot/body/inputs/parts"
    for s in "RL":
        for m in ("case", "horn", "shaft", "idler"):
            name = f"{s}_roll_STS3250_{m}"
            out[name] = [KC.transformed(q, T_roll) for q in import_step(str(inp / f"{name}.step")).solids()]
    return out
