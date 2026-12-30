"""The two printed carriers of the RS05 body's power boards and tenth cell (T-areh8f), in place of main's stage 3 and stage 4 carriers, on the
same heat-set inserts of the spine chassis (M3 x 8 on 3 mm tubes). Places: power_layout.py.

  front   a 3 mm plate over the chassis' front faces, open behind each board; two ribs with half rings for the tenth cell, end stops, and a
          printed strap over each rib (2 x M2 x 6 on 2 mm tubes)
  rear    the same plate on the chassis' back, and over the chassis' top edge a step forward to an upper plate for the BMS, the head's
          regulator and the ADC; the two plugs lie on it, each held by a cable tie through two slots
  head    a 3 mm bracket behind the ROCK 4D's fan, open to its air, on three columns with M3 x 4 inserts that take the place of the fan
          screws' nuts and washers; the CAN adapter (hole places unknown) lies on it under two cable ties
  boards  four bosses each with a brass M2 x 3 insert; M2 x 6, on a 2 mm tube where the screw would come through (power_layout.spaced)

    .venv/bin/python -B robot/body/rs05-torso/power_carriers.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(p) for p in (HERE, ROOT / "robot/body") if str(p) not in sys.path]
import power_layout as L  # noqa: E402

PLATE = 3.0                                                 # the joints' clamp: the set's M3 tube of 3 mm
FRAME = 5.0                                                 # left of the plate round a board's window, to its outline
BOSS_R, JOINT_R = 3.2, 5.0                                  # M2 insert hole 1.6 + 1.6; the M3 tube 2.25 + the press anvil's face
INSERT_R, TIP_R, M2_TUBE, M3_TUBE = 1.6, 1.2, (1.75, 1.05), (2.25, 1.55)
M2_HEAD, M3_HEAD = (1.9, 1.3), (2.85, 1.65)
M3_INSERT, HEAD_COLUMN_R = (2.0, 1.25, 4.0), 4.5              # M3 x 4 brass: hole 4.0, minor radius, length (hardware-set.json)
CORNER_R, EDGE_R = 3.0, 0.4
CELL_IN = L.CELL["r"] + 0.35                                # the half ring's inside: wrap and 0.25 mm
RIB_Z = ((286.0, 292.0), (336.0, 342.0))                    # the cell's two ribs
RIB_X, RIB_EAR_X, RIB_FACE = 15.0, 15.9, L.CELL["centre"][1] - 9.7     # half width, front ear (clear of boards at x +-16), strap face
STRAP_HALF, STRAP_X, STRAP_T, STRAP_TUBE = 17.5, 13.5, 4.5, 2.0       # half length, screws, thickness, tube
UPPER = dict(x=(-60.0, 56.5), z=(344.8, 378.3), y=(34.0, 37.0))      # the rear carrier's upper plate
SHELF_Z = (342.4, 345.4)                                    # joins the two plates over the chassis' top edge (z 342 within x +-40)
NECK_NOTCH = ((-17.0, 368.5), (-3.6, 380.0))                # the neck's sweep comes down to z 370 here
TIE = (3.0, 1.4)                                            # cable tie slot


def _kit():
    from design_kit import connector as KC, rounding as R
    return KC, R


def slab(rects, y0, y1, holes=(), r=CORNER_R):
    """A plate from rectangles (x0, x1, z0, z1) less others, its corners rounded, from y0 to y1."""
    KC, R = _kit()
    sk = R.rect(*rects[0])
    for q in rects[1:]:
        sk = sk + R.rect(*q)
    for q in holes:
        sk = sk - R.rect(*q)
    return R.extrude(R.rounded(sk.clean(), r, r * 0.66).faces()[0], "y", y0, y1)


def ycyl(x, z, r, y0, y1):
    KC, _ = _kit()
    return KC.cyl((x, min(y0, y1), z), (x, max(y0, y1), z), r)


def window(name, frame=FRAME):
    q = L.PLACES[name]
    (x, z), (a, b) = q["at"], q["size"]
    return x + frame, x + a - frame, z + frame, z + b - frame


def insert_bore(x, z, back, inner, o):
    """An M2 insert's hole from a boss' face, and the screw end's bore; one hole where the rest would be a skin, blind when the boss is tall."""
    deep = L.INSERT_L + 0.3
    tip_end = back - o * 4.8 if abs(back - inner) > 5.4 else inner - o
    return [ycyl(x, z, INSERT_R, back - o * (deep if abs(back - inner) - deep > 1.0 else abs(back - inner) + 1.0), back + o), ycyl(x, z, TIP_R, tip_end, back)]


def head(level="final"):
    KC, R = _kit()
    y0, y1 = L.HEAD_PLATE
    c = L.HEAD["CAN_CANable2"]
    (cx, cz), (ca, cb) = c["at"], c["size"]
    plate = slab([(-26.5, 23.0, 431.0, 470.5), (-18.0, 8.5, 460.0, 489.0), (10.0, cx + ca + 2.4, cz + 8.0, cz + cb - 8.0)], y0, y1)
    x, z, r = L.FAN_AIR
    plate = KC.boolean("cut", plate, [ycyl(x, z, r, y0 - 1, y1 + 1)])
    bosses, holes, hw = [], [], dict(screws=[], tubes=[], inserts=[], m3=[])
    d = np.array([0.0, 1.0, 0.0])
    for name, q in L.HEAD.items():
        for i, (px, pz) in enumerate(L.holes(name)):
            bosses.append(ycyl(px, pz, BOSS_R, y0, q["back"]))
            holes += insert_bore(px, pz, q["back"], y0, 1)
            hw["inserts"].append(((px, q["back"], pz), d))
            hw["screws"].append((f"board_{name}_{i}_M2x{L.SCREW_L:g}", (px, q["back"] + L.PCB, pz), d, "M2", L.SCREW_L))
    for z0 in (cz + 18.0, cz + cb - 20.0):                       # the CAN adapter on two pads, a tie round each
        bosses.append(KC.box(cx + 1.5, cx + ca - 1.5, c["back"] + 0.1, y1, z0 - 2.5, z0 + 2.5))
        holes += [KC.box(sx, sx + TIE[1], y0 - 1, y1 + 2, z0 - TIE[0] / 2, z0 + TIE[0] / 2) for sx in (cx - TIE[1] - 0.2, cx + ca - 0.8)]
    bosses.append(ycyl(*L.HEAD_FOOT, HEAD_COLUMN_R, L.FAN_BACK + 0.05, y1))
    for px, pz in L.HEAD_JOINTS:
        bosses.append(ycyl(px, pz, HEAD_COLUMN_R, L.FAN_BACK + 0.05, y1))
        holes += [ycyl(px, pz, M3_INSERT[0], L.FAN_BACK, L.FAN_BACK + M3_INSERT[2] + 0.3), ycyl(px, pz, 1.7, L.FAN_BACK, y1 + 1)]
        hw["m3"].append(((px, L.FAN_BACK + 0.05, pz), -d))
    return dict(body=finish([smooth(plate, "head bracket", level), *bosses], holes), hw=hw, extra={})


def fixings(side, seat_of):
    """Bosses, holes and hardware of a side's boards and joints. seat_of(name): (the plate's face toward the chassis, its outer face)."""
    KC, _ = _kit()
    o, S = L.SIDES[side]["out"], L.SIDES[side]
    bosses, holes, hw = [], [], dict(screws=[], tubes=[], inserts=[])
    d = np.array([0.0, float(o), 0.0])
    for name, q in L.PLACES.items():
        if q["side"] != side:
            continue
        inner, outer = seat_of(name)
        tube = L.SPACER if L.spaced(name) else 0.0
        for i, (x, z) in enumerate(L.holes(name)):
            bosses.append(ycyl(x, z, BOSS_R, inner, q["back"]))
            if inner == UPPER["y"][0] and z < SHELF_Z[1] + 5.0:           # the low ones over the shelf stand on it
                bosses.append(KC.box(x - BOSS_R, x + BOSS_R, inner, q["back"], SHELF_Z[1] - 1.0, z))
            holes += insert_bore(x, z, q["back"], inner, o)
            hw["inserts"].append(((x, q["back"], z), d))
            seat = q["back"] + o * (L.PCB + tube)
            hw["screws"].append((f"board_{name}_{i}_M2x{L.SCREW_L:g}", (x, seat, z), d, "M2", L.SCREW_L))
            if tube:
                hw["tubes"].append(((x, q["back"] + o * L.PCB, z), d, "M2", tube, "board_tubes"))
    for i, (x, z) in enumerate(S["joints"]):
        bosses.append(ycyl(x, z, JOINT_R, S["seat"], S["seat"] + o * PLATE))
        holes.append(ycyl(x, z, M3_TUBE[0], S["seat"] - o, S["seat"] + o * (PLATE + 1)))
        hw["tubes"].append(((x, S["seat"], z), d, "M3", PLATE, "steel_sleeves"))
        hw["screws"].append((f"chassis_{i}_M3x8", (x, S["seat"] + o * PLATE, z), d, "M3", 8.0))
    return bosses, holes, hw


def smooth(member, what, level):
    """A member with its edges rounded before it joins the others."""
    _, R = _kit()
    return member if level == "draft" else R.round_body(member, EDGE_R, 0.75, what=what)


def finish(members, holes):
    KC, R = _kit()
    return KC.largest(KC.cut_all(KC.unify(KC.largest(R.fuse(*members))), holes))


def front(level="final"):
    KC, R = _kit()
    y0, y1 = L.FRONT["seat"], L.FRONT["seat"] - PLATE
    cx, cy = L.CELL["centre"]
    # the plate: down to the hips' room, tabs at the two low joints between the chassis' core posts
    plate = slab([(-60.0, 58.0, 277.5, 360.5), (-26.0, 26.0, 268.8, 280.0)], y0, y1,
                 [window(n, 6.5 if n == "TTL_L_Waveshare_adapter" else FRAME) for n, q in L.PLACES.items() if q["side"] == "front"] + [(-9.0, 9.0, 296.0, 332.0)])
    ribs = []
    for z0, z1 in RIB_Z:
        raw = KC.boolean("fuse", KC.box(-RIB_X, RIB_X, RIB_FACE, y0 - 1.0, z0, z1), [KC.box(-RIB_EAR_X, RIB_EAR_X, RIB_FACE, -32.7, z0, z1)])
        ribs.append(KC.boolean("cut", raw, [KC.cyl((cx, cy, z0 - 1), (cx, cy, z1 + 1), CELL_IN),
                                            KC.box(-CELL_IN, CELL_IN, RIB_FACE - 1, cy, z0 - 1, z1 + 1)]))
    z0, z1 = L.CELL["z"]
    stops = [KC.box(-9.0, 9.0, cy - 2.0, y0 - 1.0, a, b) for a, b in ((z0 - 2.2, z0 - 0.2), (z1 + 0.2, z1 + 2.2))]
    bosses, holes, hw = fixings("front", lambda n: (y0, y1))
    d = np.array([0.0, -1.0, 0.0])
    straps, sleeves = [], []
    for k, (a, b) in enumerate(RIB_Z):
        z = 0.5 * (a + b)
        bar = R.extrude(R.rounded(R.rect(-STRAP_HALF, STRAP_HALF, a - 0.5, b + 0.5), 1.5, 1.0), "y", RIB_FACE - STRAP_T, RIB_FACE)
        for x in (-STRAP_X, STRAP_X):
            holes += [ycyl(x, z, INSERT_R, RIB_FACE - 1, RIB_FACE + L.INSERT_L + 0.3), ycyl(x, z, TIP_R, RIB_FACE, RIB_FACE + 4.4)]
            hw["inserts"].append(((x, RIB_FACE, z), d))
            hw["screws"].append((f"strap_{k}_{'L' if x < 0 else 'R'}_M2x6", (x, RIB_FACE - STRAP_TUBE, z), d, "M2", 6.0))
            sleeves.append(((x, RIB_FACE, z), d, "M2", STRAP_TUBE, f"cell_strap_{k}_steel_sleeves"))
        cuts = [KC.cyl((cx, cy, a - 2), (cx, cy, b + 2), L.CELL["r"] + 0.25)]
        for x in (-STRAP_X, STRAP_X):
            cuts += [ycyl(x, z, M2_TUBE[0], RIB_FACE - STRAP_TUBE, RIB_FACE + 1), ycyl(x, z, 2.3, RIB_FACE - 20, RIB_FACE - STRAP_TUBE)]
        straps.append(KC.largest(KC.cut_all(smooth(bar, "strap", level), cuts)))
    hw["tubes"] += sleeves
    body = finish([smooth(plate, "front plate", level), *ribs, *stops, *bosses], holes)
    return dict(body=body, hw=hw, extra={f"cell_strap_{k}": s for k, s in enumerate(straps)})


def rear(level="final"):
    KC, R = _kit()
    y0, y1 = L.REAR["seat"], L.REAR["seat"] + PLATE
    # its low tab goes between the chassis' two core posts (x -37 .. -26, 26 .. 37 up to z 290.6)
    low = [(-39.5, 41.2, 291.8, SHELF_Z[0] + 1.5), (-24.5, 25.2, 279.0, 300.0)]
    wins = [(-27.0, -17.0, 307.0, 340.0), (-5.6, -2.0, 307.0, 340.0), window("Brake_clamp_board", 4.0), window("body_IMU_4517", 5.5), (27.5, 34.5, 306.0, 316.0), (27.5, 34.5, 324.5, 334.5)]
    lower = slab(low, y0, y1, wins)
    u = UPPER
    upper = slab([(*u["x"], *u["z"])], *u["y"], [window(n) for n in ("Reg_12V_H_D42V110F12", "BMS_10S_board")] + [window("foot_ADC_6494", 4.5)] +
                 [(NECK_NOTCH[0][0], NECK_NOTCH[1][0], NECK_NOTCH[0][1], NECK_NOTCH[1][1])])
    shelf = KC.box(-39.0, 39.0, u["y"][0], y1, *SHELF_Z)
    bosses, holes, hw = fixings("rear", lambda n: u["y"] if L.PLACES[n]["at"][1] > 345 else (y0, y1))
    holes.append(KC.box(18.8, 26.0, y0 - 1.0, y0 + 1.3, 270.0, 335.8))      # over the fourth cell's fin, 0.8 mm out of the chassis' back
    for n, q in L.PLUGS.items():                                # a tie across the plug's middle
        (x, z), (a, b) = q["at"], q["size"]
        for sx in (x - TIE[1] - 0.2, x + a + 0.2):
            holes.append(KC.box(sx, sx + TIE[1], y0 - 1, y1 + 1, z + b / 2 - TIE[0] / 2, z + b / 2 + TIE[0] / 2))
    return dict(body=finish([smooth(lower, "rear plate", level), smooth(upper, "rear upper plate", level), shelf, *bosses], holes), hw=hw, extra={})


SIDES = {"front": front, "rear": rear, "head": head}


def hardware(side, hw):
    """{part name: [solids]} of a side's screws, tubes and inserts."""
    KC, _ = _kit()
    along = lambda p, d, a, b, r: KC.cyl(tuple(np.add(p, np.multiply(d, a))), tuple(np.add(p, np.multiply(d, b))), r)  # noqa: E731
    out = {}
    for n, p, d, t, length in hw["screws"]:
        hr, hh = M2_HEAD if t == "M2" else M3_HEAD
        out[f"power_carrier_{side}_{n}"] = [KC.boolean("fuse", along(p, d, 0.0, hh, hr), [along(p, d, -length, 0.2, int(t[1:]) / 2)])]
    for p, d, t, length, group in hw["tubes"]:
        ro, ri = M2_TUBE if t == "M2" else M3_TUBE
        out.setdefault(f"power_carrier_{side}_{group}", []).append(KC.boolean("cut", along(p, d, 0.0, length, ro), [along(p, d, -1.0, length + 1.0, ri)]))
    if hw.get("m3"):
        r, ri, length = M3_INSERT
        out[f"power_carrier_{side}_M3_inserts"] = [KC.boolean("cut", along(p, d, -length, 0.0, r), [along(p, d, -length - 1, 1.0, ri)]) for p, d in hw["m3"]]
    out[f"power_carrier_{side}_inserts"] = [KC.boolean("cut", along(p, d, -L.INSERT_L, 0.0, INSERT_R), [along(p, d, -L.INSERT_L - 1, 1.0, 1.567 / 2)]) for p, d in hw["inserts"]]
    return out


def build(side, level="final"):
    r = SIDES[side](level)
    return {f"power_carrier_{side}": [r["body"]], **{f"power_carrier_{side}_{k}": [s] for k, s in r["extra"].items()}, **hardware(side, r["hw"])}


if __name__ == "__main__":
    import time
    for s in SIDES:
        t = time.time()
        for n, q in build(s, "draft" if "--draft" in sys.argv else "final").items():
            if len(q) == 1 and "_M" not in n:
                b = q[0].bounding_box()
                print(f"{n}: {q[0].volume * 1.06e-3:.1f} g PAHT-CF, valid {q[0].is_valid}, x {b.min.X:.1f}..{b.max.X:.1f} y {b.min.Y:.1f}..{b.max.Y:.1f} z {b.min.Z:.1f}..{b.max.Z:.1f}")
        print(f"  {time.time() - t:.1f} s", flush=True)
