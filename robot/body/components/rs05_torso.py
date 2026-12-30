"""RS05 torso components (leg set rs05; robot/body/rs05-torso/): the carriers of the 10S pack's boards and tenth cell on main's spine chassis,
and the bracket of the three boards in the head.

They stand in for main's two carriers and their hardware (`REPLACES`); chassis, cradle, cells 1 to 9 and shells stay main's. `overlay` takes
the rows of main's boards out of its layout and puts the RS05 body's in.

  rs05_torso.front, .rear   power_carriers.py: the printed carrier (front: the cell's straps too), its tubes, inserts and screws
  rs05_torso.boards         power_layout.py: boards and plugs as solids, the tenth cell, main's IMU and ADC boards at their new places
  rs05_torso.head           the bracket behind the ROCK 4D's fan
  rs05_torso.hardware       main's torso.hardware without what belongs to its two carriers
  rs05_torso.held-parts     main's neck.held-parts without the fan screws' nuts (the head bracket's inserts take the screws)"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TORSO = ROOT / "robot/body/rs05-torso"
for p in (TORSO, ROOT / "robot/body", ROOT / "robot/electronics/power"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SOURCES = ["robot/body/rs05-torso", "robot/electronics/power/rs05-boards.json"]
COMPONENTS = {f"rs05_torso.{c}": c for c in ("front", "rear", "head", "boards", "hardware", "held-parts")}
LEGS = "rs05"
REPLACES = ("torso.front-carrier", "torso.rear-carrier", "torso.hardware", "neck.held-parts")
# main's front power carrier and rear IMU / ADC carrier with the boards, screws and inserts they carry (an 11 V design)
MAIN_OUT = ("combined__stage3", "combined__stage4", "Power_supervisor", "Main_precharge", "Main_H", "body_IMU_", "foot_ADC_", "IMU_M2", "ADC_M2",
            "torso_iface_stage3", "torso_iface_stage4", "stage4_")
HEAD_OUT = ("fan_nut_", "fan_washer_")


def skeleton_of(component: str) -> Path:
    return ROOT / "robot/body/skeleton" / ("neck-held.json" if component == "rs05_torso.held-parts" else "torso.json")


def overlay(layout: dict) -> dict:
    import power_overlay
    return power_overlay.apply(layout, MAIN_OUT + HEAD_OUT)


def build(component: str, level: str) -> dict:
    stage = COMPONENTS[component]
    skeleton_of(component).read_text()                              # the chassis' joints power_layout.py repeats: a change there rebuilds this
    if stage == "hardware":
        import torso
        return {n: s for n, s in torso.build("torso.hardware", level).items() if not n.startswith(MAIN_OUT)}
    if stage == "held-parts":
        import neck
        return {n: s for n, s in neck.build("neck.held-parts", level).items() if not n.startswith(HEAD_OUT)}
    if stage == "boards":
        return _boards()
    import power_carriers
    return power_carriers.build(stage, level)


def _boards() -> dict:
    import numpy as np
    import power_layout as L
    from build123d import import_step
    from design_kit import connector as KC
    out = {}
    for n, q in {**L.PLACES, **L.HEAD}.items():
        if q.get("part"):
            up = np.eye(4); up[1, 3] = 1.5                          # main keeps the STEP 1.5 mm forward (its rows' native_step_offset_mm)
            T = L.maker_T(n) @ up
            out[n] = [KC.transformed(s, T) for s in import_step(str(ROOT / f"artifacts/robot/body/inputs/parts/{n}.step")).solids()]
        else:
            a, *bs = [KC.box(*(v for pair in zip(lo, hi) for v in pair)) for lo, hi in L.boxes(n)]
            out[n] = [KC.unify(KC.boolean("fuse", a, bs))]
    out |= {n: [KC.box(*(v for pair in zip(*L.plug_box(n)) for v in pair))] for n in L.PLUGS}
    (x, y), (z0, z1), r = L.CELL["centre"], L.CELL["z"], L.CELL["r"]
    g = 0.5 * (z1 - z0 - L.CELL["length"])
    out[L.CELL["name"]] = [KC.cyl((x, y, z0 + g), (x, y, z1 - g), r)]
    return out
