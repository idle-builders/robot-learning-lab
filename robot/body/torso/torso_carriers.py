"""Front power carrier (stage 3) and rear IMU / ADC carrier (stage 4) of the torso core, rebuilt clean (Idle T-j4yf5h).

Both bolt to the rebuilt spine chassis (spine_chassis.py) and keep the boards, their screw stacks and their hardware where the
body has them. Rounded by construction as the chassis: each piece rounded alone, junctions after the fuse, bores last.

- Rear carrier: a 4 mm plate seated on the chassis' flat back (y BACK_Y .. STAGE4_FRONT_Y, the boards' back face). 6 M3 through
  clearance sleeves (in spot faces: a 3.0 clamp as every stage joint) into the chassis' heat-set inserts (sites common.stage4_rail_sites, outside the boards); the 8 board screws
  (M2 x 6) go into brass M2 x 3 heat-set inserts from the boards' face, their tips through the plate into the fin windows of the chassis behind (air).
- Front carrier: a framed back plate behind the power supervisor (y -16.2 .. -13.55: the supervisor's rear components reach
  y -16.6, its sleeve stack ends at -13.55 where the rear washers sit), its flat back seated on the chassis' front faces
  (M3 into the chassis' heat-set inserts at x +-20; the back is its bed); a front frame behind the precharge board (y -31.7 .. -28.7, its stack
  -33.7 .. -28.7) on 4 columns, two left of the supervisor board and two under it (the board slides in from the right). Notched round the front-low core posts and their
  landing noses.
  .venv/bin/python -B robot/body/torso/torso_carriers.py      writes both STEPs to .cache/work/torso/carriers and prints measures
"""
from __future__ import annotations

import json
import os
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
M3 = SC.M3_SLEEVE            # the stage joints' clearance sleeves (M3 x 8 into the chassis' heat-set inserts, owner 2026-12-14)
BOSS_R = 3.5                 # sleeve 1.75 + 1.75 wall
SUPERVISOR_BOSS_R = 3.1      # sleeve 1.75 + 1.25 (2 lines): the top two stay 1.0 under the plate's top edge
JOINT_BOSS_R = 5.0           # the press anvil (dia 10) finds a full counter face
FLANGE_R, FLANGE_T = 5.3, 1.3   # 1.3: >= 2 lines (1.0 read as a 1.0 mm wall)
BOARD_GAP = 0.02             # the press flanges' faces off the boards' backs (on them, the meshes' chords overlapped 1.2 mm3)
END_R = 0.4                  # a boss's free rim (1.7 proud: end 0.4 + junction 1.0 fit)
# ---------------------------------------------------------------------------------------------- rear carrier (stage 4)
JOINT_CLAMP = 3.0            # the stage joints' clamped length (cradle lugs, front bosses, rear spot faces): the set's tube 4.5 x 3.1 x 3
                             # (hardware-set.json; 3.5 is none), and M3 x 8 then fills the chassis' 4.0 insert, its tip 1.0 into the tip bore
                             # (a 4.0 clamp engaged 3.5, torso-r10)
REAR_Y = (SC.BACK_Y, SC.BACK_Y + 4.0)   # seat on the chassis back .. the boards' back face (common.STAGE4_FRONT_Y + SC.DORSAL_BACK)
REAR_OUTLINE = dict(x=(-41.2, 18.8), z=(293.0, 350.0), r=4.0)   # 7.6 round the outer joint sleeves: their spot faces (r 5.3) 2.3 off the
                                                                 # sides (6.0 left a 0.83 wall under the side's rounding, torso-r10b);
                                                                 # z 293: the IMU's low holes (z 297.65, r 0.8) stood 0.35 below 298, their screws in air
SPOT_R = 5.3                 # the rear joints' spot faces: the anvil's 10 + 0.3 a side; their floor corner lies in the sleeve's press land
SPOT_RIM_R = 0.25            # their rim rounded, and their floor corner SPOT_FLOOR_R, in the 0.5 wall (the slot's straight floor edges lie
                             # outside the anvil's land and read free sharp: 2 x 10 mm at 90 deg, torso-r10c)
SPOT_FLOOR_R = 0.2           # from r 5.1 out: the anvil (r 5.0) bears on the flat floor
IMU_BOARD = "body_IMU_4517"   # the boards' 8 screws: M2 x 6 into brass M2 x 3 heat-set inserts (spine_chassis.BOARD_INSERT) from the
                             # board face: the IMU's 1.57 mm board + 3.0 leaves the tip 0.43 past the plate, the ADC's 1.33 0.67; a longer
                             # screw meets the cell's fin 0.35 mm behind the IMU's tip
# ---------------------------------------------------------------------------------------------- front carrier (stage 3)
PLATE_Y = (-16.2, SC.STAGE3_SEAT_Y)
PLATE_OUTLINE = dict(x=(-25.5, 62.0), z=(268.0, 368.0), r=4.0)   # top 0.5 under the cheek nose
PLATE_WINDOWS = (dict(x=(-13.0, 13.0), z=(288.0, 357.0)), dict(x=(27.0, 42.0), z=(288.0, 357.0)))   # 2 off the joint bosses (r 5)
POST_NOTCH = dict(x=(33.3, 46.3), z=(260.0, 274.0))      # the R front-low core post (x 34 .. 43.4, z <= 271.6 here; L lies outside the plate)
ARM_NOTCH = dict(x=(-27.0, -19.0), z0=363.9, r=2.0)   # the plate's top-left corner under the neck pitch idler arm's low lobe (z 365.4 at
                             # x -26 .. -24, 367.7 at -20, 369.8 at -18; Neck round 3): 1.5 under it (moving neighbour); 12.9 mm3 in it before
NOTCH_FOOT_R = 2.0           # the notch's two feet on the plate's bottom edge rounded in plan (square, the bed outline had 2 corners of 90.5 deg)
SUPERVISOR_HOLES = ((48.5, 280.8), (-11.5, 280.8), (48.0, 364.0), (-11.0, 364.0))
SUPERVISOR_STACK_Y = (-20.515, -13.515)                  # its sleeve span (7.0, a shop length): PCB rear (-20.515 in the board's STEP;
                                                         # -20.52 sat 0.005 in it, 0.12 mm3 exact) .. rear washer, 0.035 proud of the bed
FRAME_Y = (-31.7, -28.7)
FRAME_OUTLINE = dict(x=(-25.5, 45.0), z=(293.0, 340.0), r=4.0)
FRAME_LEG = dict(x=(-7.5, 15.0), z=(268.0, 297.0), r=4.0)   # down to the lower columns, between the drivers of the supervisor's low screw
                                                         # (x -11.5) and of the joint at x 20
FRAME_WINDOW = dict(x=(-14.0, 33.0), z=(309.0, 324.0))   # 2.7 off the precharge flanges (r 5.3)
PRECHARGE_HOLES = ((-7.0, 332.0), (37.0, 301.0))
PRECHARGE_STACK_Y = (-33.68, -28.68)                     # 5.0 (PCB rear .. rear washer, as the meshes)
COLUMNS = ((-21.0, 300.0), (-21.0, 322.0), (-3.5, 272.5), (9.5, 272.5))   # two left of the supervisor board (x -15.5 .. 52.5), two under
                                                         # it (z 278): its right side stays open, the board slides in from there (two columns at
                                                         # x 56 closed it, and from above the chassis' R front-top post stands over the board's
                                                         # corner). The upper left one 3.45 under the top-left joint boss (x -20, z 335.45; at
                                                         # z 336 it buried the joint's bore and screw head); right of x 45 the core's front shell
FRAME_DRIVER_R = 3.1                                     # holes in the frame on the top joints' axes (the frame stood across them): the
                                                         # M3 button head (5.7) passes with the driver; 1.65 to the frame's top (2.5
                                                         # passed the M2 heads only, Codex review of T-j4yf5h)
BED_CHAMFER = 0.5                                        # round at the sleeve bores' mouths on the bed face (elephant foot)
COLUMN_R = 3.0
JOINT_BOSS_Y = (SC.STAGE3_SEAT_Y - JOINT_CLAMP, SC.STAGE3_SEAT_Y)  # seat on the chassis' front faces, flush with the plate's back
                                                         # (the bed); 0.85 proud of the plate's front


def _face_xz(x0, x1, z0, z1, r):
    return SC._K().rounded_rect(x0, x1, z0, z1, r)


def _cyl_y(x, z, y0, y1, r):
    return SC._cyl((x, y0, z), (x, y1, z), r)


def _round_mouths(solid, pts, y_face, r, what, radius=None):
    """The bores' mouths on a face at y_face rounded BED_CHAMFER (first-layer relief on the bed face: elephant foot; a 45 deg cone
    left two sharp edges per bore): the circle edges of radius r about (x, y_face, z) for (x, z) in pts."""
    es = []
    for e in solid.edges():
        if e.geom_type.name != "CIRCLE" or abs(e.radius - r) > 1e-3:
            continue
        c = e.arc_center
        if abs(c.Y - y_face) < 1e-3 and any(abs(c.X - x) < 1e-3 and abs(c.Z - z) < 1e-3 for x, z in pts):
            es.append(e)
    hit = {(round(e.arc_center.X, 3), round(e.arc_center.Z, 3)) for e in es}   # a rim may come as several arcs (the spot faces')
    if len(hit) != len(pts):
        raise RuntimeError(f"{what}: {len(hit)} bore mouths found of {len(pts)}")
    return solid.fillet(BED_CHAMFER if radius is None else radius, es)


def _round_spot_rims(solid, spots, slots, y_face, y_floor, what):
    """The spot faces' floor corners (at y_floor) rounded SPOT_FLOOR_R, then their rims on the face at y_face SPOT_RIM_R: the edges in
    that plane within SPOT_R of a spot's centre or along a slot (x, z0, z1) between two (on the floor, only the outline: not the bores)."""
    import numpy as np
    def inside(p):
        near = any(np.hypot(p.X - x, p.Z - z) < SPOT_R + 1e-3 for x, z in spots)
        return near or any(abs(p.X - x) < SPOT_R + 1e-3 and z0 - 1e-3 < p.Z < z1 + 1e-3 for x, z0, z1 in slots)
    def outline(p):
        return min(np.hypot(p.X - x, p.Z - z) for x, z in spots) > SPOT_R - 0.1
    for y, r, keep in ((y_floor, SPOT_FLOOR_R, outline), (y_face, SPOT_RIM_R, lambda p: True)):
        es = [e for e in solid.edges() if all(abs((e @ t).Y - y) < 1e-3 and inside(e @ t) and keep(e @ t) for t in (0.0, 0.5, 1.0))]
        hit = {i for i, (x, z) in enumerate(spots) for e in es if np.hypot((e @ 0.5).X - x, (e @ 0.5).Z - z) < SPOT_R + 1e-3}
        if len(hit) != len(spots):
            raise RuntimeError(f"{what}: spot outlines found at {len(hit)} of {len(spots)} joints (y {y})")
        solid = solid.fillet(r, es)
    return solid


def _round_ends(solid, r, what, only_y_below=None):
    """Round a boss's end rims; with only_y_below, only the rims at y below it (the free end; the other end lies in a face)."""
    where = None if only_y_below is None else (lambda m: m[1] < only_y_below)
    return SC._round_piece(solid, r, r, what, where=where)


def rear_carrier(stage4_sites):
    """The rear IMU / ADC carrier: (solid, sites, board insert sites)."""
    import common
    K = SC._K()
    o = REAR_OUTLINE
    plate = SC._ext_y(_face_xz(o["x"][0], o["x"][1], o["z"][0], o["z"][1], o["r"]), *REAR_Y)
    plate = SC._round_piece(plate, 0.75, 1.0, "rear carrier")
    sites = [SC.sleeve_site((x, REAR_Y[0] + JOINT_CLAMP, z), (x, REAR_Y[0], z), *M3, "clearance", job=f"stage4 joint {i}", joint=f"stage4_{i}",
                            screw_axis=(0, -1, 0)) for i, (x, z) in enumerate(stage4_sites)]
    boards = common.stage4_board_sites()
    t = SC.BOARD_INSERT
    imu = [SC.sleeve_site((b["x"], REAR_Y[1], b["z"]), (b["x"], REAR_Y[1] - t["length"], b["z"]), t["od"], t["minor"], "insert",
                          job=f"{'imu' if b['board'] == IMU_BOARD else 'adc'} board {i}", board=b["board"], thread="M2", screw_axis=(0, -1, 0))
           for i, b in enumerate(boards)]
    cuts = [SC._cyl((q["p_in"][0], REAR_Y[1] + 0.5, q["p_in"][2]), (q["p_in"][0], REAR_Y[0] - 0.5, q["p_in"][2]), q["od"] / 2) for q in sites]
    # spot faces under the joint heads, 4.0 - JOINT_CLAMP deep on the board face (up): the press anvil (dia 10) reaches the sleeve; the
    # middle pair (10 apart, the circles 0.6 over each other) as one slot: two circles left a 78 deg cusp on the rim (torso-r10b)
    spots = [(q["p_in"][0], q["p_in"][2]) for q in sites]
    slots = [(a[0], min(a[1], b[1]), max(a[1], b[1])) for i, a in enumerate(spots) for b in spots[i + 1:]
             if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 2 * SPOT_R]
    y_spot = REAR_Y[0] + JOINT_CLAMP
    cuts += [_cyl_y(x, z, y_spot, REAR_Y[1] + 0.5, SPOT_R) for x, z in spots]
    cuts += [SC._box(x - SPOT_R, x + SPOT_R, y_spot, REAR_Y[1] + 0.5, z0, z1) for x, z0, z1 in slots]
    # the inserts' holes from the board face (flush), straight through the plate for the screw's tip
    cuts += [_cyl_y(q["p_in"][0], q["p_in"][2], REAR_Y[0] - 0.5, REAR_Y[1] + 0.5, t["od"] / 2) for q in imu]
    solid = K.unify(K.largest(K.boolean("cut", plate, cuts)))
    solid = _round_spot_rims(solid, spots, slots, REAR_Y[1], y_spot, "rear carrier")
    # the joint bores' mouths on the seat face, the bed since it prints up +y (elephant foot on the sleeves' bores: 6 x 14.1 mm, torso-r10c)
    solid = _round_mouths(solid, spots, REAR_Y[0], M3[0] / 2, "rear carrier joints")
    solid = _round_mouths(solid, [(q["p_in"][0], q["p_in"][2]) for q in imu], REAR_Y[1], t["od"] / 2, "rear carrier board inserts")
    # the holes' far mouths (on the seat face, the bed): 4 free sharp edges in torso-r8
    solid = _round_mouths(solid, [(q["p_in"][0], q["p_in"][2]) for q in imu], REAR_Y[0], t["od"] / 2, "rear carrier board holes")
    return solid, sites, imu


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
    a = ARM_NOTCH                                     # its inner corner rounded a["r"] (closing), its outer ones by the opening below
    face = (face - bd.Pos(0.5 * (a["x"][0] + a["x"][1]), 0.5 * (a["z0"] + o["z"][1] + 2.0)) * bd.Rectangle(a["x"][1] - a["x"][0], o["z"][1] + 2.0 - a["z0"])).faces()[0]
    face = bd.offset(bd.offset(face, a["r"], kind=bd.Kind.ARC).faces()[0], -a["r"], kind=bd.Kind.ARC).faces()[0]
    face = bd.offset(bd.offset(face, -NOTCH_FOOT_R, kind=bd.Kind.ARC).faces()[0], NOTCH_FOOT_R, kind=bd.Kind.ARC).faces()[0]
    plate = SC._round_piece(SC._ext_y(face, *PLATE_Y), 0.75, 1.0, "front carrier plate")
    f = FRAME_OUTLINE
    fw = FRAME_WINDOW
    g = FRAME_LEG
    fface = (_face_xz(f["x"][0], f["x"][1], f["z"][0], f["z"][1], f["r"]) + _face_xz(g["x"][0], g["x"][1], g["z"][0], g["z"][1], g["r"])).faces()[0]
    fface = bd.offset(bd.offset(fface, g["r"], kind=bd.Kind.ARC).faces()[0], -g["r"], kind=bd.Kind.ARC).faces()[0]     # the leg's inner corners
    fface = fface - _face_xz(fw["x"][0], fw["x"][1], fw["z"][0], fw["z"][1], 3.0)
    for q in SC.front_joint_sites():
        if f["z"][0] < q["p_in"][2] < f["z"][1]:
            fface = fface - bd.Pos(q["p_in"][0], q["p_in"][2]) * bd.Circle(FRAME_DRIVER_R)
    fface = fface.faces()[0]
    frame = SC._round_piece(SC._ext_y(fface, *FRAME_Y), 0.75, 1.0, "front carrier frame")
    parts = [frame]
    # bosses: front end inside the press flange, rear end inside the plate / frame (neither shows: the junctions are rounded after)
    parts += [_cyl_y(x, z, SUPERVISOR_STACK_Y[0] + 0.5, PLATE_Y[0] + 1.0, SUPERVISOR_BOSS_R) for x, z in SUPERVISOR_HOLES]

    parts += [_cyl_y(x, z, FRAME_Y[1] - 1.0, PLATE_Y[0] + 1.0, COLUMN_R) for x, z in COLUMNS]       # buried ends
    joints = [q for q in SC.front_joint_sites()]
    parts += [_round_ends(_cyl_y(q["p_in"][0], q["p_in"][2], JOINT_BOSS_Y[0], PLATE_Y[1] - 1.0, JOINT_BOSS_R), END_R, "joint boss",
                          JOINT_BOSS_Y[0] + 0.5) for q in joints]                  # rear end buried in the plate
    # press flanges at the board-side ends (the anvil is dia 10; the boards' faces are clear within r 5 of their holes)
    for (x, z) in SUPERVISOR_HOLES:
        y0 = SUPERVISOR_STACK_Y[0] + BOARD_GAP
        parts.append(_round_ends(_cyl_y(x, z, y0, y0 + FLANGE_T, FLANGE_R), END_R, "press flange"))
    for (x, z) in PRECHARGE_HOLES:                    # the precharge flange reaches the frame (a 1 mm boss between them refused rounding)
        y0 = PRECHARGE_STACK_Y[0] + BOARD_GAP
        parts.append(_round_ends(_cyl_y(x, z, y0, FRAME_Y[0] + 0.5, FLANGE_R), END_R, "press flange", y0 + 0.5))
    body = K.unify(K.largest(K.boolean("fuse", plate, parts)))
    body = SC._round_piece(body, 0.75, 1.0, "front carrier junctions")
    sites = []
    for i, (x, z) in enumerate(SUPERVISOR_HOLES):
        sites.append(SC.sleeve_site((x, SUPERVISOR_STACK_Y[0], z), (x, SUPERVISOR_STACK_Y[1], z), *M2, "clearance", job=f"supervisor {i}"))
    for i, (x, z) in enumerate(PRECHARGE_HOLES):
        sites.append(SC.sleeve_site((x, PRECHARGE_STACK_Y[0], z), (x, PRECHARGE_STACK_Y[1], z), *M2, "clearance", job=f"precharge {i}"))
    for q in joints:
        x, z = q["p_in"][0], q["p_in"][2]
        sites.append(SC.sleeve_site((x, JOINT_BOSS_Y[0], z), (x, JOINT_BOSS_Y[1], z), *M3, "clearance", job=q["job"], joint=q["joint"],
                                    screw_axis=(0, 1, 0)))
    cuts = []
    for q in sites:
        a, b = np.array(q["p_in"]), np.array(q["p_out"]); d = (b - a) / np.linalg.norm(b - a)
        cuts.append(SC._cyl(a - 0.5 * d, b + 0.5 * d, q["od"] / 2))
    body = K.largest(K.boolean("cut", body, cuts))
    body = _round_mouths(body, [(q["p_in"][0], q["p_in"][2]) for q in joints], PLATE_Y[1], M3[0] / 2, "front carrier joints")   # bed (up -y)
    body = _round_mouths(body, list(SUPERVISOR_HOLES), PLATE_Y[1], M2[0] / 2, "front carrier")   # bed (up -y): the supervisor's bores
    return body, sites

# ---------------------------------------------------------------------------------------------- cradle (stage 2)
# Free space measured 2026-12-13 (hips.sweeps hulls as pelvis_cradle.tools_for, and pelvis_cradle.core_tools, the core halves' seam
# walls swept along y): below z 253 the hip parts come to |x| 13 (y -15..30), the seam walls to |x| 11 below z 250, 16.5 at 252, 27 at
# 254, 37 at 256; above z 253.5 only the yaw brackets (|x| >= 43; the chassis' BRACKET_SWEEP cylinder below 266.7).
FLOOR_Z = (264.0, SC.Z_BOTTOM)      # under the chassis' tube; the plug rises from it into the cell pocket
PLUG_TOP = 268.9                     # 0.2 under the cans (bottom 269.1)
PLUG_GAP = 1.0                       # radial, inside the pocket (leaves a 1.3 mm floor strip by the rail legs)
FLOOR_MAIN = dict(x=56.75, back_y=SC.BACK_Y, r=6.0)   # the floor's main plan: 2.0 round the plug (x 54.75, back 37.05; a
                                     # floor 0.95 behind it refused rounding); corner r 6 keeps 2.1 mm to the core back half's wall
                                     # (it curves in to y 39.2 at x 56.5 low down)
FLOOR_BACK_Y = SC.BACK_Y + 5.0       # the floor's strip behind the back face carries the lugs (1.5 behind them: flush, their sides ran
LUG_BACK_Y = SC.BACK_Y + JOINT_CLAMP # into the floor's rounded back edge); the cradle sleeves' length
BACK_STRIP = dict(x=41.0, end_r=1.0)  # the back strip (the bed, up -y): a square box, its end edges along y rounded end_r (the bed face's
                                  # outline corners; with the 0.4 round alone they stay square, 90.5 deg); out to 41 so the lugs (outer side
                                  # 39.1, junction round 0.75) end on its flat top (at 40 the junctions refused rounding); 1.08 clear of the
                                  # core back half (FLOOR_BACK_Y + 5.5 left 0.61, under the 0.8 clear band). Ends rounded r 1.0 in the (x, z)
                                  # sketch left a pinched sliver of the floor's back face where the strip's top curved down; its rounding rose
                                  # 0.027 over the seat plane into the chassis (fit_class -0.019, torso-r8)
LUG = dict(half_w=5.5, z1=275.5)     # rear lugs at the stage-2 joints (x, z 271.5), y BACK_Y .. LUG_BACK_Y; 11 wide: the press anvil
                                     # (dia 10) found 88.9 % on 9
LEG_CUT = dict(x=(32.3, 44.8), y=(-14.0, 22.0))   # the rail legs (x 32.6 .. 44.5) + 0.3   # the chassis' rail legs (x 30 .. 43.5, back to y ~20 where the sweep leaves them)
WEDGE_Y = 15.95                      # the leg cut's pocket arc's low point (r 11.15 about (44.8, 27.1)): the floor beside the legs ends here
CELL09 = dict(x=0.0, z=242.7, y=(-26.0, 36.0), r_can=10.75)
LID = dict(r_in=11.6, t=1.8, deg=50.0)           # arc 0.85 off the barrel (the pads 0.18), +-50 deg: ends at |x| 10.3, z 251.3
FIN_SLOT = dict(half_w=3.5, y=(-21.5, 26.5))     # fin 09 (x +-3, y -21 .. 26) on the cell's top; 0.5 a side (0.4 read 0.319, loose band 0.35)
WALLS = dict(x=(4.0, 6.0))                       # lid to floor, beside the fin; the bottom inside the arc band over its width


def cradle_sites():
    """The cradle's 4 clearance sleeves at the stage-2 joints (head side first)."""
    return [SC.sleeve_site((x, LUG_BACK_Y, z), (x, SC.BACK_Y, z), *M3, "clearance", job=f"stage2 joint {i}", joint=f"stage2_{i}",
                           screw_axis=(0, -1, 0)) for i, (x, z) in enumerate(SC.STAGE2_JOINTS)]


def cradle():
    """The battery cradle: (solid, sites)."""
    bd = SC._bd()
    K = SC._K()
    cav = SC.cavity_face()
    K2 = SC._K()
    fm = FLOOR_MAIN
    plan = K2.rounded_rect(-fm["x"], fm["x"], -6.5, fm["back_y"], fm["r"])
    plan = max(plan.faces(), key=lambda f: f.area)
    grown = bd.offset(cav, SC.TRIM_INTO_WALL - 0.3, kind=bd.Kind.ARC).faces()[0]     # the legs end 0.5 out of the pocket: floor 0.3 off
    for sx in (1.0, -1.0):
        x0, x1 = sorted((sx * LEG_CUT["x"][0], sx * LEG_CUT["x"][1]))
        plan = plan - (bd.Pos(0.5 * (x0 + x1), 0.5 * (LEG_CUT["y"][0] - 5.0 + LEG_CUT["y"][1])) * bd.Rectangle(x1 - x0, LEG_CUT["y"][1] - LEG_CUT["y"][0] + 5.0) - grown)
    # the yaw sweep's arc met the leg cut's outer side (x 44.8, y 15.3) in a 44 deg wedge of floor 0.65 tall up to the pocket arc's low
    # point: thin features in 2 layers (0.375 mm, waist-r8). Cut flush at WEDGE_Y (on from the pocket arc's tangent; 135 deg at the sweep's
    # arc), in the plan so the 2D round takes its corners (a 3D box cut refused the floor's rounding; one at x 44.6 left a 0.2 sliver)
    x0, x1 = 40.0, SC.YAW_AXIS[0] - 9.0
    for sx in (1.0, -1.0):
        plan = plan - bd.Pos(sx * 0.5 * (x0 + x1), 0.5 * (LEG_CUT["y"][0] - 6.0 + WEDGE_Y)) * bd.Rectangle(x1 - x0, WEDGE_Y - LEG_CUT["y"][0] + 6.0)
        plan = plan - bd.Pos(sx * SC.YAW_AXIS[0], SC.YAW_AXIS[1]) * bd.Circle(SC.BRACKET_SWEEP["r"])
    plan = SC._round2d(max(plan.faces(), key=lambda f: f.area), 1.0, 1.5)
    floor = SC._ext_z(plan, *FLOOR_Z)
    # the back strip (the core back half's wall curves in to y 42.4 at x 50)
    back = SC._box(-BACK_STRIP["x"], BACK_STRIP["x"], fm["back_y"] - 3.0, FLOOR_BACK_Y, *FLOOR_Z)
    floor = K.unify(K.largest(K.boolean("fuse", floor, [back])))
    # the yaw brackets' sweep (r 18.6 below z 265.2, + 1.5) is cut through the floor only (in its plan, above); the plug starts on the
    # floor's top (z 266.8, above the sweep) and overhangs where the floor is cut (a cylinder through the plug grazed its arc and refused rounding)
    pf = bd.offset(cav, -PLUG_GAP, kind=bd.Kind.ARC).faces()[0]
    for sx in (1.0, -1.0):                                   # 1.5 inside the floor's sweep cut (a concentric ring of floor round it)
        pf = pf - bd.Pos(sx * SC.YAW_AXIS[0], SC.YAW_AXIS[1]) * bd.Circle(SC.BRACKET_SWEEP["r"] + 1.5)
    pf = SC._round2d(max(pf.faces(), key=lambda f: f.area), 1.0, 1.5)
    plug = SC._ext_z(pf, FLOOR_Z[1], PLUG_TOP)
    body = K.unify(K.largest(K.boolean("fuse", floor, [plug])))
    # the strip's end edges along y (the bed face's outline corners) r BACK_STRIP["end_r"]: the 0.4 round leaves the flat face's corner square
    strip_end = lambda m: (abs(abs(m[0]) - BACK_STRIP["x"]) < 0.05 and fm["back_y"] < m[1] < FLOOR_BACK_Y
                           and min(abs(m[2] - FLOOR_Z[0]), abs(m[2] - FLOOR_Z[1])) < 0.05)
    body = SC._round_piece(body, *SC.EDGE_R, what="cradle floor", radius_at=lambda m: BACK_STRIP["end_r"] if strip_end(m) else None)
    lugs = []
    for x, z in SC.STAGE2_JOINTS:
        lug = SC._box(x - LUG["half_w"], x + LUG["half_w"], SC.BACK_Y, LUG_BACK_Y, FLOOR_Z[0] + 1.0, LUG["z1"])
        # the seat face's edges stay sharp: a rounded front corner made the floor junction one tangent chain with the seat edge, which
        # OCC then rounded into the chassis (0.89 mm3 a lug, 2026-12-13)
        lugs.append(SC._round_piece(lug, 0.75, 0.75, "lug", where=lambda m: m[2] > FLOOR_Z[0] + 1.5 and abs(m[1] - SC.BACK_Y) > 0.05))
    # lid: arc band about cell 09's axis (along y), slotted for the fin, walls up to the floor
    c = CELL09
    ro = LID["r_in"] + LID["t"]
    ring = bd.Pos(c["x"], c["z"]) * bd.Circle(ro) - bd.Pos(c["x"], c["z"]) * bd.Circle(LID["r_in"])
    face = SC._round2d((ring & SC._K().wedge(c["x"], c["z"], 2 * ro, -LID["deg"], LID["deg"])).faces()[0], 0.6, 0.6)   # (x, z) sketch
    # (the kit's arc_band rounds through leg/common, which the name `common` hides here)
    # pads (pelvis_cradle.bom.yaml CORE_CELL_PAD): ring sectors 0.18 off the barrel at +-at_deg, deg wide, into the lid
    pad = SC.BOM_CONFIG.section("pelvis-cradle")["CORE_CELL_PAD"] if hasattr(SC, "BOM_CONFIG") else None
    if pad is None:
        import bom_config
        pad = bom_config.section("pelvis-cradle")["CORE_CELL_PAD"]
    r0, r1 = c["r_can"] + pad["gap"], c["r_can"] + pad["gap"] + pad["depth"]
    pring = bd.Pos(c["x"], c["z"]) * bd.Circle(r1) - bd.Pos(c["x"], c["z"]) * bd.Circle(r0)
    for sg in (1.0, -1.0):
        a0, a1 = sorted((sg * (pad["at_deg"] - pad["deg"] / 2), sg * (pad["at_deg"] + pad["deg"] / 2)))
        pf = SC._round2d((pring & SC._K().wedge(c["x"], c["z"], 2 * r1, a0, a1)).faces()[0], 0.3, 0.3)
        face = face + pf
    face = SC._round2d(face.clean().faces()[0], 0.3, 0.5)
    lid = SC._ext_y(face, *c["y"])
    slot = SC._box(-FIN_SLOT["half_w"], FIN_SLOT["half_w"], FIN_SLOT["y"][0], FIN_SLOT["y"][1], c["z"], c["z"] + ro + 2.0)
    lid = SC._round_piece(K.largest(K.boolean("cut", lid, [slot])), 0.4, 0.75, "lid")
    walls = []
    for sx in (1.0, -1.0):
        x0, x1 = sorted((sx * WALLS["x"][0], sx * WALLS["x"][1]))
        xi, xo = min(abs(x0), abs(x1)), max(abs(x0), abs(x1))
        z_in, z_out = c["z"] + np.sqrt(LID["r_in"] ** 2 - xi ** 2), c["z"] + np.sqrt(ro ** 2 - xo ** 2)
        z_lo = 0.5 * (z_in + z_out)                                             # between the arc's inner and outer faces at both sides
        w = SC._box(x0, x1, c["y"][0] + 2.0, c["y"][1] - 2.0, z_lo, FLOOR_Z[0] + 1.0)
        walls.append(SC._round_piece(w, 0.75, 0.75, "wall", where=lambda m, z_lo=z_lo: z_lo + 0.5 < m[2] < FLOOR_Z[0] + 0.5))
    body = K.unify(K.largest(K.boolean("fuse", body, lugs + walls + [lid])))
    # the lugs' seat on the chassis' back face stays sharp: its concave edge on the floor (y BACK_Y, z 266.8) rounded into the chassis
    # (1 mm3 a lug, 2026-12-13)
    seat = lambda m: abs(m[1] - SC.BACK_Y) < 0.05
    try:
        body = SC._round_piece(body, *SC.EDGE_R, what="cradle junctions", where=lambda m: m[2] < PLUG_TOP - 0.01 and not seat(m))
    except RuntimeError:
        if os.environ.get("TORSO_DEBUG"):
            _, ref = SC.round_groups(body, (), SC.EDGE_R, where=lambda m: m[2] < PLUG_TOP - 0.01 and not seat(m))
            print("cradle junctions refused:", ref)
        raise
    sites = cradle_sites()
    cuts = [SC._cyl((q["p_in"][0], LUG_BACK_Y + 0.5, q["p_in"][2]), (q["p_in"][0], SC.BACK_Y - 0.5, q["p_in"][2]), q["od"] / 2) for q in sites]
    return step_safe(K.largest(K.boolean("cut", body, cuts))), sites


def step_safe(solid):
    """solid with its extrusions of offset curves (the plug's offset outline) as B-splines: the STEP writer drops those faces,
    and the part reads back as an open shell (measured 2026-12-13: 447 of 449 faces, no solid)."""
    from build123d import Solid
    from OCP.ShapeCustom import ShapeCustom
    return Solid(ShapeCustom.ConvertToBSpline_s(solid.wrapped, True, False, True, False))



if __name__ == "__main__":
    import time
    import common
    from build123d import export_step
    K = SC._K()
    out = ROOT / ".cache/work/torso/carriers"; out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("rear", lambda: rear_carrier(common.stage4_rail_sites())[:2]), ("front", front_carrier), ("cradle", cradle)):
        t0 = time.time()
        s, sites = fn()
        keep = SC.keep_filter([(q["p_in"], q["p_out"], q["od"] / 2 + 0.3) for q in sites])
        print(f"{name}: {time.time() - t0:.1f} s, volume {s.volume:.0f} mm3, valid {s.is_valid}, free sharp {len(K.sharp_edges(s, where=keep))}")
        export_step(s, str(out / f"{name}_carrier.step"))
        (out / f"{name}_sites.json").write_text(json.dumps(sites, indent=1))
