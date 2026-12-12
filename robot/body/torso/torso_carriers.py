"""Front power carrier (stage 3) and rear IMU / ADC carrier (stage 4) of the torso core, rebuilt clean (Idle T-j4yf5h).

Both bolt to the rebuilt spine chassis (spine_chassis.py) and keep the boards, their screw stacks and their hardware where the
body has them. Rounded by construction as the chassis: each piece rounded alone, junctions after the fuse, bores last.

- Rear carrier: a 4 mm plate seated on the chassis' flat back (y BACK_Y .. STAGE4_FRONT_Y, the boards' back face). 6 M2 through
  clearance sleeves into the chassis' threaded sleeves (sites common.stage4_rail_sites, outside the boards); the 8 board screws
  (PA2) end in printed pilots through the plate, their tips in the fin windows of the chassis behind (air).
- Front carrier: a framed back plate behind the power supervisor (y -16.2 .. -13.55: the supervisor's rear components reach
  y -16.6, its sleeve stack ends at -13.55 where the rear washers sit), seated on the chassis' front faces through 4 joint bosses
  (M2 into the chassis' threaded sleeves at x +-20); a front frame behind the precharge board (y -31.7 .. -28.7, its stack
  -33.7 .. -28.7) on 4 columns that pass the supervisor board on both sides. Notched round the front-low core posts and their
  landing noses.
  .venv/bin/python -B robot/body/torso/torso_carriers.py      writes both STEPs to .cache/work/torso/carriers and prints measures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, ROOT / "robot/body", ROOT / "robot/body/bom"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import spine_chassis as SC  # noqa: E402

M2 = SC.M2_SLEEVE
BOSS_R = 3.5                 # sleeve 1.75 + 1.75 wall
SUPERVISOR_BOSS_R = 3.0      # sleeve 1.75 + 1.25 (2 lines): the top two stay 1.0 under the plate's top edge
END_R = 0.4                  # a boss's free rim (1.7 proud: end 0.4 + junction 1.0 fit)
# ---------------------------------------------------------------------------------------------- rear carrier (stage 4)
REAR_Y = (SC.BACK_Y, 42.0)   # seat on the chassis back .. the boards' back face (common.STAGE4_FRONT_Y)
REAR_OUTLINE = dict(x=(-37.5, 15.0), z=(299.0, 350.0), r=4.0)
PA2_PILOT = 1.6              # PA2 thread-forming pilot (common.PA2_PILOT_DIA)
# ---------------------------------------------------------------------------------------------- front carrier (stage 3)
PLATE_Y = (-16.2, -13.55)
PLATE_OUTLINE = dict(x=(-25.5, 62.0), z=(270.5, 368.0), r=4.0)   # top 0.5 under the cheek nose
PLATE_WINDOWS = (dict(x=(-14.0, 14.0), z=(288.0, 357.0)), dict(x=(26.0, 42.0), z=(288.0, 357.0)))
POST_NOTCH = dict(x=(30.0, 44.5), z=(260.0, 274.0))      # the R front-low core post (x 34 .. 43.4, z <= 271.6 here; L lies outside the plate)
SUPERVISOR_HOLES = ((48.5, 280.8), (-11.5, 280.8), (48.0, 364.0), (-11.0, 364.0))
SUPERVISOR_STACK_Y = (-20.55, -13.55)                    # its sleeve span (7.0, a shop length): PCB rear .. rear washer
FRAME_Y = (-31.7, -28.7)
FRAME_OUTLINE = dict(x=(-25.5, 62.0), z=(296.0, 340.0), r=4.0)
FRAME_WINDOW = dict(x=(-14.0, 47.0), z=(306.0, 327.0))
PRECHARGE_HOLES = ((-7.0, 332.0), (37.0, 301.0))
PRECHARGE_STACK_Y = (-33.7, -28.7)                       # 5.0
COLUMNS = ((-21.0, 300.0), (-21.0, 336.0), (56.0, 300.0), (56.0, 336.0))   # outside the supervisor board (x -15.5 .. 52.5)
COLUMN_R = 3.0
JOINT_BOSS_Y = (-17.9, SC.STAGE3_FRONT_Y)                # 5.5 (a shop length): seat on the chassis' front faces, 1.7 proud of the plate
                                                         # (the button head then keeps 0.4 to the supervisor's rear at x 20, z 335.45)


def _face_xz(x0, x1, z0, z1, r):
    return SC._K().rounded_rect(x0, x1, z0, z1, r)


def _cyl_y(x, z, y0, y1, r):
    return SC._cyl((x, y0, z), (x, y1, z), r)


def _round_ends(solid, r, what, only_y_below=None):
    """Round a boss's end rims; with only_y_below, only the rims at y below it (the free end; the other end lies in a face)."""
    where = None if only_y_below is None else (lambda m: m[1] < only_y_below)
    return SC._round_piece(solid, r, r, what, where=where)


def rear_carrier(stage4_sites):
    """The rear IMU / ADC carrier: (solid, sites, board pilots)."""
    import common
    K = SC._K()
    o = REAR_OUTLINE
    plate = SC._ext_y(_face_xz(o["x"][0], o["x"][1], o["z"][0], o["z"][1], o["r"]), *REAR_Y)
    plate = SC._round_piece(plate, 0.75, 1.0, "rear carrier")
    sites = [SC.sleeve_site((x, REAR_Y[1], z), (x, REAR_Y[0], z), *M2, "clearance", job=f"stage4 joint {i}", joint=f"stage4_{i}",
                            screw_axis=(0, -1, 0)) for i, (x, z) in enumerate(stage4_sites)]
    pilots = [dict(board=b["board"], x=b["x"], z=b["z"]) for b in common.stage4_board_sites()]
    cuts = [SC._cyl((q["p_in"][0], REAR_Y[1] + 0.5, q["p_in"][2]), (q["p_in"][0], REAR_Y[0] - 0.5, q["p_in"][2]), q["od"] / 2) for q in sites]
    cuts += [_cyl_y(p["x"], p["z"], REAR_Y[0] - 0.5, REAR_Y[1] + 0.5, PA2_PILOT / 2) for p in pilots]
    solid = K.largest(K.boolean("cut", plate, cuts))
    return solid, sites, pilots


def front_carrier():
    """The front power carrier: (solid, sites)."""
    K = SC._K()
    bd = SC._bd()
    o = PLATE_OUTLINE
    face = _face_xz(o["x"][0], o["x"][1], o["z"][0], o["z"][1], o["r"])
    for w in PLATE_WINDOWS:
        face = face - _face_xz(w["x"][0], w["x"][1], w["z"][0], w["z"][1], 3.0)
    n = POST_NOTCH
    face = (face - _face_xz(n["x"][0], n["x"][1], n["z"][0], n["z"][1], 3.0)).faces()[0]
    plate = SC._round_piece(SC._ext_y(face, *PLATE_Y), 0.75, 1.0, "front carrier plate")
    f = FRAME_OUTLINE
    fw = FRAME_WINDOW
    fface = (_face_xz(f["x"][0], f["x"][1], f["z"][0], f["z"][1], f["r"]) - _face_xz(fw["x"][0], fw["x"][1], fw["z"][0], fw["z"][1], 3.0)).faces()[0]
    frame = SC._round_piece(SC._ext_y(fface, *FRAME_Y), 0.75, 1.0, "front carrier frame")
    parts = [frame]
    parts += [_round_ends(_cyl_y(x, z, SUPERVISOR_STACK_Y[0], PLATE_Y[0] + 1.0, SUPERVISOR_BOSS_R), END_R, "supervisor boss", PLATE_Y[0])
              for x, z in SUPERVISOR_HOLES]                                                     # rear end buried in the plate
    parts += [_round_ends(_cyl_y(x, z, PRECHARGE_STACK_Y[0], FRAME_Y[0] + 1.0, BOSS_R), END_R, "precharge boss", FRAME_Y[0])
              for x, z in PRECHARGE_HOLES]
    parts += [_cyl_y(x, z, FRAME_Y[1] - 1.0, PLATE_Y[0] + 1.0, COLUMN_R) for x, z in COLUMNS]       # buried ends
    joints = [q for q in SC.front_joint_sites()]
    parts += [_round_ends(_cyl_y(q["p_in"][0], q["p_in"][2], *JOINT_BOSS_Y, BOSS_R), END_R, "joint boss") for q in joints]
    body = K.unify(K.largest(K.boolean("fuse", plate, parts)))
    body = SC._round_piece(body, 0.75, 1.0, "front carrier junctions")
    sites = []
    for i, (x, z) in enumerate(SUPERVISOR_HOLES):
        sites.append(SC.sleeve_site((x, SUPERVISOR_STACK_Y[0], z), (x, SUPERVISOR_STACK_Y[1], z), *M2, "clearance", job=f"supervisor {i}"))
    for i, (x, z) in enumerate(PRECHARGE_HOLES):
        sites.append(SC.sleeve_site((x, PRECHARGE_STACK_Y[0], z), (x, PRECHARGE_STACK_Y[1], z), *M2, "clearance", job=f"precharge {i}"))
    for q in joints:
        x, z = q["p_in"][0], q["p_in"][2]
        sites.append(SC.sleeve_site((x, JOINT_BOSS_Y[0], z), (x, JOINT_BOSS_Y[1], z), *M2, "clearance", job=q["job"], joint=q["joint"],
                                    screw_axis=(0, 1, 0)))
    cuts = []
    for q in sites:
        a, b = np.array(q["p_in"]), np.array(q["p_out"]); d = (b - a) / np.linalg.norm(b - a)
        cuts.append(SC._cyl(a - 0.5 * d, b + 0.5 * d, q["od"] / 2))
    return K.largest(K.boolean("cut", body, cuts)), sites


if __name__ == "__main__":
    import time
    import common
    from build123d import export_step
    K = SC._K()
    out = ROOT / ".cache/work/torso/carriers"; out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("rear", lambda: rear_carrier(common.stage4_rail_sites())[:2]), ("front", front_carrier)):
        t0 = time.time()
        s, sites = fn()
        keep = SC.keep_filter([(q["p_in"], q["p_out"], q["od"] / 2 + 0.3) for q in sites])
        print(f"{name}: {time.time() - t0:.1f} s, volume {s.volume:.0f} mm3, valid {s.is_valid}, free sharp {len(K.sharp_edges(s, where=keep))}")
        export_step(s, str(out / f"{name}_carrier.step"))
        (out / f"{name}_sites.json").write_text(json.dumps(sites, indent=1))
