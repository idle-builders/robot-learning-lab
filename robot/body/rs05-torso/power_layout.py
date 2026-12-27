"""Where the RS05 body's power boards, bus adapter and tenth cell sit in the torso (owner M-radak2: 10S1P; T-areh8f), and the solids that
stand for them. The one source: the carriers (power_carriers.py), the body's overlay and the fit check (robot/electronics/power/rs05_fit.py)
read it. Body frame, mm. The CAN adapter, the right servo adapter and the ROCK 4D's 5 V regulator sit in the head
(HEAD), on a bracket behind the ROCK 4D's fan.

Everything lies flat, one layer deep, on two printed carriers in place of main's (stage 3 and 4), on the same heat-set inserts of the
chassis. In front the tenth cell stands in the middle, the tall boards beside it; behind, the regulators over the cells, and the open room
above the chassis takes the BMS, the head's regulator and the ADC. Each board lies on four bosses, M2 x 6 into M2 x 3 inserts."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BOARDS_RECORD = ROOT / "robot/electronics/power/rs05-boards.json"
PCB, EDGE_FREE, CORNER = 1.6, 1.5, 6.0        # board thickness; kept free of parts at the edge and in the corners (rs05-boards.json rules)

FRONT = dict(seat=-13.55, out=-1, joints=((-20.0, 274.25), (20.0, 274.25), (-20.0, 335.25), (20.0, 335.25)))      # main's stage 3 inserts
REAR = dict(seat=39.5, out=1, joints=((-33.6, 335.0), (-11.2, 316.5), (11.2, 304.0), (11.2, 335.0)))              # four of its stage 4's six
SIDES = dict(front=FRONT, rear=REAR)
UPPER_SEAT = 34.0                              # the rear carrier's upper plate, over the chassis' top edge (z 342 .. 344)

# name: side, (x0, z0) of the lower corner, size along x and z, y of the PCB's back face, hole inset, holes = source
#   Pololu D42V110: four M2 holes, place from the maker's drawing not read: 2.5 in is assumed; Waveshare: holes 2.5, 3.0 in assumed.
#   Boards over a chassis joint stand clear of its M3 head (1.65 high on the 3 mm plate).
PLACES = {
    "Distribution_board": dict(side="front", at=(16.0, 278.3), size=(38.0, 46.0), back=-16.6, inset=3.0),
    "Supervisor_board": dict(side="front", at=(-60.0, 279.5), size=(44.0, 40.0), back=-16.6, inset=3.0),
    "TTL_L_Waveshare_adapter": dict(side="front", at=(16.0, 325.6), size=(42.0, 33.0), back=-18.4, inset=3.0, height=13.0),
    "Reg_12V_R_D42V110F12": dict(side="front", at=(-59.2, 321.0), size=(43.2, 31.8), back=-18.4, inset=2.5, height=9.0),
    "Reg_12V_L_D42V110F12": dict(side="rear", at=(-32.4, 302.0), size=(31.8, 43.2), back=44.7, inset=2.5, height=9.0),
    "Brake_clamp_board": dict(side="rear", at=(1.0, 302.5), size=(20.0, 38.0), back=44.7, inset=3.0),
    "body_IMU_4517": dict(side="rear", at=(-20.4, 281.5), size=(25.4, 17.8), back=42.6, part=True),
    "foot_ADC_6494": dict(side="rear", at=(-59.5, 346.5), size=(17.8, 30.5), back=37.1, part=True, turned=True),
    "Reg_12V_H_D42V110F12": dict(side="rear", at=(-40.7, 346.2), size=(43.2, 31.8), back=41.1, inset=2.5, height=9.0),
    "BMS_10S_board": dict(side="rear", at=(3.7, 346.0), size=(52.0, 32.0), back=37.1, inset=3.0),
}
# the two plugs lie on the rear plate and are tied down: (x0, z0), size, y of the back
PLUGS = {"XT60_service_disconnect": dict(at=(22.5, 300.0), size=(15.5, 40.7), back=42.6, height=8.1),
         "XT30PW_charge_port": dict(at=(7.0, 284.0), size=(14.9, 13.3), back=42.6, height=6.0)}
CELL = dict(name="Cell_10_P50B", centre=(0.0, -28.1), z=(278.5, 349.9), r=10.75, length=70.15)        # can; z: with its end insulators
# main's two maker boards: their holes about the board's centre (x, z), as robot/body/torso places them, and that centre there
# in the head: a flat bracket (y HEAD_PLATE) on the fan's three M3 x 16, in place of their nuts and washers; the boards' parts face back,
# the CAN adapter's forward, beside the fan
HEAD_PLATE = (24.0, 27.0)
HEAD_JOINTS = ((-21.45, 434.5), (-21.45, 466.5), (10.55, 466.5))      # the fan's screws (held_parts.bom.yaml FAN_C, 32 mm square); its back at y 21.1
HEAD_FOOT = (10.55, 434.5)                                    # a column with no screw on the fan's fourth corner (the heatsink is in front of it)
FAN_BACK, FAN_AIR = 21.1, (-5.45, 450.5, 18.5)                 # the fan's outlet (x, z, r): open in the bracket, the adapter behind it 10 mm off
HEAD = {
    "TTL_R_Waveshare_adapter": dict(at=(-20.0, 434.0), size=(42.0, 33.0), back=30.5, inset=3.0, height=13.0),
    "CAN_CANable2": dict(at=(21.8, 427.0), size=(20.0, 50.0), back=23.4, out=-1, inset=2.5, height=10.0, tie=True),    # hole places unknown: tied
    "Reg_5V_head_D24V50F5": dict(at=(-15.6, 469.6), size=(20.3, 17.8), back=27.6, inset=2.2, height=8.8, diagonal=True),   # two holes, corner to corner
}
MAKER = {"body_IMU_4517": dict(centre=(-12.0, 42.0 + 1.5, 304.0), pitch=(20.4, 12.7)), "foot_ADC_6494": dict(centre=(-12.0, 42.0 + 1.5, 339.0), pitch=(25.4, 12.7))}
INSERT_L, SCREW_L, SPACER = 3.0, 6.0, 2.0      # M2 x 3 insert, M2 x 6, the 2 mm tube under a head where the screw would come through the plate


@lru_cache(None)
def designed():
    """{custom board: height over the PCB's back} (rs05_boards.py)."""
    return {b["name"]: b["envelope_mm"][2] for b in json.loads(BOARDS_RECORD.read_text())["boards"]}


def of(name):
    return PLACES.get(name) or dict(HEAD[name], side="head")


def height(name):
    q = of(name)
    return 4.5 if q.get("part") else q.get("height") or designed()[name]


def centre(name):
    q = of(name)
    return q["at"][0] + q["size"][0] / 2, q["at"][1] + q["size"][1] / 2


def holes(name):
    """[(x, z)] of a board's four holes."""
    q, (cx, cz) = of(name), centre(name)
    if q.get("tie"):
        return []
    if q.get("part"):
        a, b = MAKER[name]["pitch"][::-1 if q.get("turned") else 1]
    else:
        a, b = (s - 2 * q["inset"] for s in q["size"])
    return [(cx + sx * a / 2, cz + sz * b / 2) for sz in (-1, 1) for sx in (-1, 1) if not q.get("diagonal") or sx == sz]


def spaced(name):
    """Whether a 2 mm tube goes under the heads: the screw's end stays in its boss or 1 mm behind the insert."""
    q = of(name)
    if name in HEAD:
        return False                               # nothing behind the bracket but the fan's edge, 3 mm off
    seat = UPPER_SEAT if q["at"][1] > 345 else SIDES[q["side"]]["seat"]
    return abs(q["back"] - seat) + PCB - SCREW_L < 0.3


def boxes(name):
    """[(lo, hi)] of a board: the PCB over its outline, its parts in from the edge and out of the corners (their screws)."""
    q = of(name)
    o = q.get("out", 1) if q["side"] == "head" else SIDES[q["side"]]["out"]
    (x0, z0), (a, b), y = q["at"], q["size"], q["back"]
    span = lambda u, v: tuple(sorted((y + o * u, y + o * v)))  # noqa: E731
    e, c, top = EDGE_FREE, CORNER, height(name)
    pcb, par = span(0.0, PCB), span(PCB, top)
    return [((x0, pcb[0], z0), (x0 + a, pcb[1], z0 + b)), ((x0 + c, par[0], z0 + e), (x0 + a - c, par[1], z0 + b - e)),
            ((x0 + e, par[0], z0 + c), (x0 + a - e, par[1], z0 + b - c))]


def plug_box(name):
    q = PLUGS[name]
    (x0, z0), (a, b) = q["at"], q["size"]
    return (x0, q["back"], z0), (x0 + a, q["back"] + q["height"], z0 + b)


def maker_T(name):
    """Main's placed IMU or ADC board to its place here (the ADC turned a quarter about y)."""
    q, m = PLACES[name], MAKER[name]
    cx, cz = centre(name)
    T = np.eye(4)
    if q.get("turned"):
        T[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    T[:3, 3] = np.array([cx, q["back"], cz]) - T[:3, :3] @ np.array(m["centre"])
    return T


def solids():
    """{part name: trimesh} of the boards and plugs drawn here, the cell, and main's two maker boards moved."""
    import trimesh
    out = {}
    bx = lambda b: trimesh.creation.box(bounds=[b[0], b[1]])  # noqa: E731
    for n, q in {**PLACES, **HEAD}.items():
        if not q.get("part"):
            out[n] = trimesh.boolean.union([bx(b) for b in boxes(n)], engine="manifold")
    out |= {n: bx(plug_box(n)) for n in PLUGS}
    (x, y), (z0, z1), g = CELL["centre"], CELL["z"], 0.5 * (CELL["z"][1] - CELL["z"][0] - CELL["length"])
    out[CELL["name"]] = trimesh.creation.cylinder(radius=CELL["r"], segment=[[x, y, z0 + g], [x, y, z1 - g]], sections=96)
    return out
