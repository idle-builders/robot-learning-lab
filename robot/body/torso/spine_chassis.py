"""Spine chassis (stage 1 of the torso core), rebuilt clean on the design kit (Idle T-j4yf5h).

The legacy chassis was a union of boxes and cylinders (build_torso_carriers.py) edited by later tasks; it read 945 free sharp
edges, 0.05 mm walls and 93 micro-edges, OCC could not round it, and the hip yaw servos it holds had no screws. This builder
makes the same part from rounded profiles and keeps every interface of the neighbours. Kit pattern (docs/design/design-kit.md):

- Honeycomb tube: the 7 upper cells in one pocket, the union of the cells' circles (r CELL_POCKET_R) closed by CAVITY_CLOSE
  (no 0.5 mm webs or pillars between cells: the cans locate on the outer arcs), a wall of TUBE_WALL outside it, open at the
  bottom (the cells go in from below; the cradle closes it), a cap over the insulators. The back is flat at BACK_Y (flush with
  the cell bulges): the cradle and the rear IMU / ADC carrier bolt to it into threaded sleeves in the valleys between cells.
  Each fin shows through a window slot in the wall.
- Hip yaw servo (ST3215) saddle, each side: a floor rail under the case (a channel for the case's lower ridge, the bore round
  the yaw bracket) and a deck over its inboard top strip. Grip: 2 M2 into the case's horn-face holes from below through the
  rail, 2 M2 into its top-face holes from above through the deck, both on the inboard holes (the outboard ones lie in the
  swept zone of the yaw bracket below and next to the idler above). Kit departure: the case faces are gripped at one end.
- Shoulder pitch cheeks: flat plates standing on the deck and the outer cell's tube, 4 sleeves each for the clocked pitch
  screws; the inboard corridors of those screws are left free for the driver.
- Neck anchor pad (robot/body/neck-head/neck_anchor.json) and the pelvis core posts (artifacts/.../core/mounts.json) as before.

All positions come from the data files and the constants below; build() returns the solid and the hardware it carries.
  .venv/bin/python -B robot/body/torso/spine_chassis.py [--out DIR]   writes the STEP and prints the measures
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

# ---------------------------------------------------------------------------------------------- the cells and the tube
DORSAL_BACK = 1.5            # dorsal cells 01 / 02 / 04 / 05 (and their fins, insulators) moved back from common.HONEYCOMB_9CELL's y 25.6:
                             # the hip yaw cases stood 0.25 off their pockets, the tube wall ran through the cases (~230 mm3 a side;
                             # owner 2026-12-13, T-j4yf5h). The back face, the rear carrier and the IMU / ADC boards moved with them
CELLS = ((-44.8, 25.6 + DORSAL_BACK), (-22.4, 25.6 + DORSAL_BACK), (0.0, 25.6), (22.4, 25.6 + DORSAL_BACK), (44.8, 25.6 + DORSAL_BACK),
         (-11.2, 6.2), (11.2, 6.2))
DORSAL = CELLS[:5]
CORE = CELLS[5:]
CELL_POCKET_R = 10.95        # can r 10.75 + 0.2
CAVITY_CLOSE = 3.0           # morphological closing of the pockets' union (fills the 0.5 mm webs and the pillars between cells)
TUBE_WALL = 1.4              # >= 2 lines of the 0.6 nozzle (1.24)
Z_BOTTOM = 266.8             # the cradle's top face
Z_POCKET_TOP = 340.75        # cell top insulator 340.5 + 0.25 (341.0 before Z_CAP came down: a 1.25 cap, 2 lines)
Z_CAP = 342.0                # 0.3 under neck_pitch_mount's bed (342.3, Neck T-ehaxks round 4; at 342.4 the neck cut its pockets into the cap)
BACK_Y = 38.0 + DORSAL_BACK  # flat back: flush with the dorsal bulges (27.1 + 10.95 + 1.4 = 39.45)
BACK_X = 62.5                # the back fill's half width: past the outer cells, so the back-up core posts land on the flat face
                             # (on the outer cells' tube they came within 1.6 mm of the fin windows)
FIN_HALF_W = 3.4             # window half width (fins |x - cx| <= 3.0)
FIN_Z = (272.7, 335.7)       # window ends (fins z 273.2 .. 335.2)
# ---------------------------------------------------------------------------------------------- hip yaw ST3215 saddle (R; L mirrors)
YAW_AXIS = (59.0, 2.0)       # the hip yaw joint axis (x, y)
BRACKET_SWEEP = dict(r=19.6, z1=266.7)   # yaw bracket: r 18.6 about the axis up to z 265.2 (hub r <= 11.3 above), + 1.5
YAW_BORE_R = 12.3            # torso_screws.bom.yaml CHASSIS_YAW_BORE: bracket hub r 10.55 + 1.75
CASE_Y = (-10.4, 14.4)       # case footprint in y
CASE_WINDOW_INNER_X = 21.0   # inner windows start here: at the case's 23.6 the side ran 0.05 off the core cell's tube
CASE_WINDOW_HALF = 6.3       # the outer arc (r 12.35) is in front of y 14.7 within +-5.8 of the cell
CASE_CLEAR = dict(x=(23.6, 69.4), y=(-10.7, 15.2), z=(275.95, 312.85))   # the case box grown 0.3 (back to 15.2: 0.55 into the pockets, a clean union)
RAIL_Z = (271.9, 277.9)      # seat 0.02 under the case's horn face (277.92, measured)    # floor rail: top = the case's horn-face holes (z 278.15), 6.0 thick (a shop sleeve length)
RAIL_X = (16.5, 44.5)       # inner edge 1.9 clear of the core fin windows (x <= 14.6); outer end 15.5 off the yaw axis (hub r 11.3)
                            # and 1.5 off where the bracket sweep's cylinder (r 20.1) crosses the front face's plane
RIDGE = dict(x=(23.6, 63.0), y=(-5.06, 9.06), z0=275.75)      # channel for the case's lower ridge (y -4.91 .. 8.91, z 276.25 .. 278), 0.15 a side
                             # (0.25 left the 3.5 yaw rail sleeves 1.19 to it, under 2 lines)
DECK_Z = (309.97, 315.97)    # underside 0.02 over the case's top face (309.95, measured)    # deck: underside on the case's top strip (holes z 309.75), 6.0 thick (the set's sleeve
                             # length; 5.5 is none, hardware-set.json)
DECK_X = (16.5, 46.0)
PLATEAU = dict(x=(29.0, 63.0), y=(-7.6, 11.6), z1=312.2)    # clearance over the case's raised top (x 29.3 .., y -7.23 .. 11.23, z <= 311.6)
SADDLE_Y = (-13.55, 20.0 + DORSAL_BACK)   # the back runs into the cell pockets: the pocket cut trims it on the pocket wall (+DORSAL_BACK:
                             # short of the tube in the valley between cells 01 and 02, its junction refused rounding)
RAIL_LEG = dict(x0=32.6, z0=259.0, y1=-3.0)   # inner side 0.35 clear of the rail screw heads (x 30, r 1.75) and its 0.5 root round   # the rail's downward leg (x x0 .. RAIL_X[1], z z0 .. the rail): the front-low core post lands on
                                     # the rail's front face (an L profile extruded along y; a lip in front of the rail left corners OCC
                                     # would not round)
CHEEK_NOSE = dict(x=(40.4, 52.6), y=(-16.0, -6.5), z=(368.5, 384.0))           # landing of the front-up core post (in front of the
                                                                              # pitch case y >= -3.36, outboard of the neck yaw mount x <= 38.2)
BACK_RAISE = dict(x=(46.0, 62.5), y=(28.0 + DORSAL_BACK, BACK_Y), z0=Z_CAP - 0.5, z1=344.0)
BACK_LOW_CORNER = dict(x=(57.0, 64.0), y=(29.0 + DORSAL_BACK, 40.0 + DORSAL_BACK), z=(255.0, 290.0))   # the core back half's wall curves in to y 37.4 at x 60, z 265
                                                                # (and to 38.5 at x 62, z 284: 0.06 mm with the back at 39.5)   # the tube's top raised over the outer back corners: the back-up
                                                                # core posts (top 342.5) stay round inside it (a post trimmed flat
                                                                # under the cap made a junction corner OCC would not round)
PITCH_NOTCH = dict(x=(48.4, 62.0), y=(9.0, 20.3), z0=Z_CAP - 2.6)   # the case's bottom (x >= 48.92, y <= 19.3, flat at 341.89) reaches into the cap
                             # (x 48.0 left a 0.33 mm2 junction face that no STEP reader could mesh)
PITCH_CASE_CLEAR = dict(x=(44.5, 81.0), y=(-3.9, 21.9), z=(339.5, 388.0))      # case bounds grown 0.5 (inboard 0.3, the cheek's face 44.4);
                                                                              # through the cap (a 0.4 mm cap would be left over cell 05)
YAW_RAIL_HOLES = ((30.0, -8.25), (30.0, 12.25))       # ST3215.case+y.3 / .4 in the body frame (fastening/interfaces.instances)
YAW_DECK_HOLES = ((26.25, -8.25), (26.25, 12.25))     # ST3215.case-y.3 / .4
# ---------------------------------------------------------------------------------------------- shoulder pitch cheeks (R; L mirrors)
CHEEK_X = (40.4, 44.4)       # inboard face (washer seat) .. the 3 mm spacers' face
CHEEK_Y = (-6.5, 25.5)       # round the pitch holes: the press anvil (dia 10) finds a full counter face (at 23.4 the top-back sleeve
                             # read 86.1 %: 12.8 % open past the back end and over the top)
CHEEK_BACK_LOW = dict(y=23.4, z=366.3)   # under z, the back face at y (its foot round on the cap, CHEEK_FOOT_R, ends at 23.65): the neck pitch mount's rear plate (x -41.5 .. 5.5, y 23.8 ..
                             # 26.7, z 342.3 .. 366) stands 1.1 over the L cheek's inboard face; neck_core cuts its box grown 0.3 (x from
                             # -41.8, y from 23.72, z 342.0 .. 366.3) out of the chassis and left 8 sharp edges in the cheek (2026-12-14);
                             # a 45 deg step back out to CHEEK_Y[1] above it keeps the top-back sleeve's anvil
CHEEK_FOOT_R = 0.25          # the cheeks' foot round on the cap (at EDGE_R's 0.75 the back face had to stand at 22.9: the
                             # bottom-back sleeve's anvil read 89.2 %)
CHEEK_FOOT = dict(t=1.2, y=(-4.6, 21.5), z=(332.0, 350.5))   # the cheek's foot stands this much thicker inboard, through the cap, a pad with 45 deg
                             # sides (T-8xkzgx: on 4.0 the outer face at the cap's front edge read a local layer ratio of 1.38 with every shoulder, hip
                             # and neck servo stalled at once): 1.0 off the neck yaw mount (R, x 38.2) and 1.3 off the neck pitch case (L, x -37.9)
CHEEK_Z_TOP = 388.9          # 0.2 under the core halves' ceiling over the cheeks (a dome, z 389.13 .. 389.44, measured 2026-12-13)
CHEEK_CORNER_R = 3.0
CHEEK_CAP = dict(y=(-6.5, 22.2), drop=4.4)   # the cheek's top (the chassis' bed, up -z) ends in half cones (45 deg, about vertical axes):
                             # its bed face ends in half circles (square ends gave 4 corners of 89.5 deg a cheek), the ends follow the
                             # core halves' dome down (389.06 over y 22.2: 0.16 clear; 388.85 at y 25), the top-back sleeve's anvil stays on
CHEEK_EDGE_R = (0.75, 1.0)   # the cheek's rounds (convex, concave); 0.4 over its top zone left a 0.33 mm2 junction face elsewhere on the
                             # chassis that no STEP reader could mesh (the checks could not read the part, 2026-12-13)
PITCH_HOLES = ((-1.25, 360.3), (19.25, 360.3), (-1.25, 384.75), (19.25, 384.75))   # (y, z) of the STS3250 case-y holes
# ---------------------------------------------------------------------------------------------- sleeves (shop sizes, M-stwfam)
M2_SLEEVE = (3.5, 2.1)       # outer, inner (robot/body/checks/data/shop_sleeves.json, eBay 356750362408)
M3_SLEEVE = (4.5, 3.1)
YAW_SLEEVE = M2_SLEEVE       # the hip yaw case sleeves: the set's M2 tube (hardware-set.json; the 3.0 x 2.1 is none). A 3.5 left 1.19 mm
                             # to the ridge channel (RIDGE now 0.15 a side) and 1.23 to the dorsal pocket (2 lines 1.24), torso-r3
BOARD_INSERT = dict(od=3.2, minor=1.567, length=3.0)   # the rear boards' screws (IMU and ADC, torso_carriers): brass M2 x 3
                             # heat-set insert (hardware-set.json; knurl 3.6, hole 3.2 from the common makers' tables) from the boards'
                             # face, set flush; the hole runs on through the plate for the screw's tip (a 2.4 bore behind left a 0.4 wide,
                             # 1.0 thick ledge under each insert: 0.94 walls, torso-r11). Were threaded steel sleeves with no supplier, and
                             # PA2 into printed pilots: the set has neither
JOINT_INSERT = dict(od=4.0, minor=2.459, length=4.0, tip_d=3.3, tip_len=1.3)   # the stage joints (cradle, front and rear carrier): brass
                             # M3 x 4 heat-set insert, hole 4.0 (the neck anchor pad's part, neck_anchor.json), ISO 7380-1 M3 x 8 from the
                             # carrier side through a 3.0 clamp (the set's 3 mm tube), so it fills the insert and its tip runs 1.0 past
                             # (a 4.0 clamp engaged 3.5 of 4.0, torso-r10); tip bore 3.3 x 1.3 behind it (1.5 left the cradle joints'
                             # walls 1.13 where the valley narrows, torso-r10; dia 3.4 put its crown 0.30 under the insert hole's, one
                             # layer, read as 4 Z steps, torso-r10b) (owner 2026-12-14: M3 into heat-set inserts, fewer screw and sleeve kinds)
STAGE3_JOINT_X = 20.0       # the front power carrier's 4 joints, x +-20: 2 into the yaw rails' front faces (STAGE3_LOW_Z) and 2 into
STAGE3_LOW_Z = 274.2        # the 2 low joints' axis: 1.7 under the rail's top (the case seat, which cannot rise); mid-rail (274.9) left
                             # 1.0 walls round the 4.0 insert hole, 0.75 where the front face's edge is rounded (torso-r10)
STAGE3_PAD = dict(dx=3.75, z0=269.9)   # a pad under the rail along its length (the rail's inner side .. STAGE3_JOINT_X + dx, down
                             # to z0) round the low joints: 2.3 under their insert holes
STAGE3_TOP_BLOCK = dict(x=(16.5, 24.5), y=(SADDLE_Y[0], 0.0), z=(328.0, Z_CAP - 1.5))   # top under the cap's rounded edge   # blocks above the core fins (fins x <= 14.2, z <= 335.2)
STAGE3_FRONT_Y = SADDLE_Y[0]  # the rails', deck's and top blocks' front face, the front carrier's seat: its plate's back (torso_carriers.
                             # PLATE_Y), so the carrier's back is one flat face (its bed, up -y; at -12.4 its bosses stood 1.15 proud and held
                             # the plate 1.15 over the bed: a 90 mm bridge, 2026-12-13)
STAGE3_SEAT_Y = STAGE3_FRONT_Y
STAGE2_JOINTS = ((-33.6, 271.5), (-11.2, 271.5), (11.2, 271.5), (33.6, 271.5))   # (x, z) on the back face, screws from the cradle
EDGE_R = (0.4, 0.75)         # convex / concave rounding of the finished solid (design kit bevel_3d)


def _bd():
    import build123d as bd
    return bd


def _K():
    from design_kit import connector as K
    return K


# ---------------------------------------------------------------------------------------------- 2D profiles
def cavity_face():
    """The cells' pocket in plan: the union of the pocket circles closed by CAVITY_CLOSE (exact arcs)."""
    bd = _bd()
    u = None
    for x, y in CELLS:
        c = bd.Pos(x, y) * bd.Circle(CELL_POCKET_R + CAVITY_CLOSE)
        u = c if u is None else u + c
    return bd.offset(u.faces()[0], -CAVITY_CLOSE, kind=bd.Kind.ARC).faces()[0]


def tube_face(cavity):
    """The tube's outline in plan: the cavity grown by TUBE_WALL, filled flat to BACK_Y across +-BACK_X, concave corners rounded."""
    bd = _bd()
    out = bd.offset(cavity, TUBE_WALL, kind=bd.Kind.ARC)
    back = bd.Pos(0.0, 0.5 * (25.6 + BACK_Y)) * bd.Rectangle(2 * BACK_X, BACK_Y - 25.6)
    na = json.loads((ROOT / "robot/body/neck-head/neck_anchor.json").read_text())
    (px0, px1), py0 = na["pad"]["x_mm"], float(na["pad"]["y_from_mm"])
    under_pad = bd.Pos(0.5 * (px0 + px1), 0.5 * (py0 + 25.6)) * bd.Rectangle(px1 - px0, 25.6 - py0)   # the valleys under the neck pad
    f = (out + back + under_pad).clean().faces()[0]
    return _round2d(f, 1.5, 2.0)


def _round2d(f, r_convex, r_concave):
    """A plan face with its concave corners rounded r_concave (closing) and its convex ones r_convex (opening), exact arcs."""
    bd = _bd()
    f = bd.offset(bd.offset(f, r_concave, kind=bd.Kind.ARC).faces()[0], -r_concave, kind=bd.Kind.ARC).faces()[0]
    return bd.offset(bd.offset(f, -r_convex, kind=bd.Kind.ARC).faces()[0], r_convex, kind=bd.Kind.ARC).faces()[0]


def _ext_y(face_xz, y0, y1):
    """Extrude a face sketched in (x, z) across y0..y1 (as leg/common.extrude_xy_to_y; the kit's wrapper imports a `common`
    module by name, which is torso/common here)."""
    from build123d import Axis, Solid, Vector
    ya, yb = min(y0, y1), max(y0, y1)
    return Solid(Solid.extrude(face_xz, Vector(0, 0, yb - ya)).rotate(Axis.X, 90).translate((0.0, yb, 0.0)).wrapped)


def _ext_z(face, z0, z1):
    bd = _bd()
    return bd.extrude(face, z1 - z0).moved(bd.Location((0, 0, z0)))


def _box(x0, x1, y0, y1, z0, z1):
    return _K().box(x0, x1, y0, y1, z0, z1)


def _pre_round(solid, r, what="piece", where=None):
    """Round the sharp edges of one simple piece (or cutter) before it meets the others (the kit's rounding by construction)."""
    K = _K()
    es = K.sharp_edges(solid, where=where)
    out = K.fillet_edges(solid, [(e, r) for e, _ in es])
    if out is None:
        raise RuntimeError(f"{what}: pre-rounding {len(es)} edges r {r} failed")
    return out


def _cyl(p0, p1, r):
    return _K().cyl(p0, p1, r)


def _mirror(shapes):
    return [_K().mirror_x(s) for s in shapes]


# ---------------------------------------------------------------------------------------------- pieces (R side; L mirrored)
def _round_piece(solid, r_convex, r_concave=None, what="piece", where=None, small=None, r_small=0.25, radius_at=None):
    """All sharp edges of one piece rounded in one fillet call (edges whose midpoint small(m) is true get r_small); raises when
    OCC refuses (no grouped fallback: splitting tangent chains across calls refused good edges and segfaulted inside OCC)."""
    K = _K()
    es = K.sharp_edges(solid, where=where)
    if not es:
        return solid
    def rad(e, cv):                                   # radius_at(m): a radius for the edge at m, or None for the defaults
        m = np.asarray(K.edge_mid(e))
        r = radius_at(m) if radius_at is not None else None
        return r if r is not None else (r_small if small is not None and small(m) else (r_convex if cv else (r_concave or r_convex)))
    out = _fillet(solid, [(e, rad(e, cv)) for e, cv in es])
    if out is None:
        raise RuntimeError(f"{what}: rounding {len(es)} edges refused, e.g. at {np.round(K.edge_mid(es[0][0]), 1).tolist()}")
    return out


def tube_solid(cav):
    """The honeycomb tube: outline Z_BOTTOM .. Z_CAP minus the cell pocket (open bottom) and the fin windows, every edge rounded but
    the bed's (z Z_BOTTOM). From NOTCH_Z up the outline leaves out the corner the shoulder pitch case's rounded bottom reaches
    into (built in 2D: a box cut there left crowded small faces OCC would not round)."""
    K = _K()
    bd = _bd()
    base = tube_face(cav)
    nx0, nx1, ny0, ny1 = PITCH_NOTCH["x"][0], PITCH_NOTCH["x"][1], PITCH_NOTCH["y"][0], PITCH_NOTCH["y"][1]
    corner = bd.Pos(0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)) * bd.Rectangle(nx1 - nx0, ny1 - ny0)
    top = (base - corner - bd.Pos(-(nx0 + nx1), 0) * corner).clean()
    top = _round2d(top.faces()[0], 1.0, 1.5)
    full = base
    rx0, rx1, ry0, ry1 = BACK_RAISE["x"][0], BACK_RAISE["x"][1], BACK_RAISE["y"][0], BACK_RAISE["y"][1]
    rr = bd.Pos(0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)) * bd.Rectangle(rx1 - rx0, ry1 - ry0)
    # the outer back corners from z0 up (the back-up core posts land there; lower down the core back half's wall curves in to y 37.4)
    raise_f = [f for f in (full & (rr + bd.Pos(-(rx0 + rx1), 0) * rr)).faces()]
    raised = [_ext_z(_round2d(f, 1.0, 1.5), BACK_RAISE["z0"], BACK_RAISE["z1"]) for f in raise_f]
    body = K.largest(K.boolean("fuse", _ext_z(full, Z_BOTTOM, PITCH_NOTCH["z0"]), [_ext_z(top, PITCH_NOTCH["z0"], Z_CAP)] + raised))
    tube = K.largest(K.boolean("cut", K.unify(body), [_ext_z(cav, Z_BOTTOM - 1.0, Z_POCKET_TOP)] + (case_openings() if CASE_OPENINGS else [])))
    lc = BACK_LOW_CORNER
    corners = [_K().mirror_x(c) if sx < 0 else c for sx in (1.0, -1.0)
               for c in [_ext_z(_K().rounded_rect(lc["x"][0], lc["x"][1], lc["y"][0], lc["y"][1], 3.0), *lc["z"])]]
    tube = K.unify(K.largest(K.boolean("cut", tube, fin_windows(skip=OUTER_WINDOWS) + corners)))
    nx = PITCH_NOTCH
    small = lambda m: ((nx["x"][0] - 2 < abs(m[0]) < nx["x"][1] and nx["y"][0] - 2 < m[1] < nx["y"][1] + 2 and m[2] > nx["z0"] - 0.5)
                       )
    return _round_piece(tube, *EDGE_R, what="tube", small=small, where=lambda m: m[2] > Z_BOTTOM + 0.01)


TRIM_INTO_WALL = 0.5         # a piece ends this far inside the tube wall (1.4): no face of it coincides with the pocket wall


def _trim(piece, cav, extra=()):
    """A rounded piece trimmed by the cell pocket grown TRIM_INTO_WALL: its cut face lies buried in the tube wall, so the fuse is a
    clean overlap (a cut face on the pocket wall itself made the fused solid invalid)."""
    K = _K()
    bd = _bd()
    grown = bd.offset(cav, TRIM_INTO_WALL, kind=bd.Kind.ARC).faces()[0]
    return K.largest(K.boolean("cut", piece, [_ext_z(grown, Z_BOTTOM - 1.0, Z_POCKET_TOP + TRIM_INTO_WALL)] + list(extra)))


def rail_r(cav):
    """Floor rail of the R hip yaw saddle with its leg for the front-low core post: an L profile in x-z (2D rounded) extruded along y,
    the ridge channel and the bracket sweep cut, rounded, trimmed by the pocket."""
    bd = _bd()
    K = _K()
    band = bd.Pos(0.5 * (RAIL_X[0] + RAIL_X[1]), 0.5 * (RAIL_Z[0] + RAIL_Z[1])) * bd.Rectangle(RAIL_X[1] - RAIL_X[0], RAIL_Z[1] - RAIL_Z[0])
    leg = bd.Pos(0.5 * (RAIL_LEG["x0"] + RAIL_X[1]), 0.5 * (RAIL_LEG["z0"] + RAIL_Z[1])) * bd.Rectangle(RAIL_X[1] - RAIL_LEG["x0"], RAIL_Z[1] - RAIL_LEG["z0"])
    # the low front joint's pad under the rail (x RAIL_X[0] .. STAGE3_JOINT_X + dx, down to z0), in the sketch along the whole rail: a
    # box fused on refused the rail's rounding (53 / 58 edges), a front piece ending at y -7.05 the chassis junctions' (131 edges)
    pd = STAGE3_PAD
    pad = bd.Pos(0.5 * (RAIL_X[0] + STAGE3_JOINT_X + pd["dx"]), 0.5 * (pd["z0"] + RAIL_Z[1])) * bd.Rectangle(STAGE3_JOINT_X + pd["dx"] - RAIL_X[0], RAIL_Z[1] - pd["z0"])
    f = (band + leg + pad).clean().faces()[0]                               # (x, z) sketch; convex corners rounded, the inner corners
    prof = bd.offset(bd.offset(f, -1.0, kind=bd.Kind.ARC).faces()[0], 1.0, kind=bd.Kind.ARC).faces()[0]   # left to _round_piece
    s = _ext_y(prof, SADDLE_Y[0], SADDLE_Y[1])
    # the leg cut off behind y1 under the rail, short of the cell tubes (run back to the pocket, its inner side lay 0.15 off cell 05's
    # tube, tangent); a leg prism ending there instead left the L's concave arc ending on its back face, which OCC would not round
    back = _box(RAIL_LEG["x0"] - 1.0, RAIL_X[1] + 1.0, RAIL_LEG["y1"], SADDLE_Y[1] + 1.0, RAIL_LEG["z0"] - 1.0, RAIL_Z[0])
    ch = _ext_z(K.rounded_rect(RIDGE["x"][0], RIDGE["x"][1], RIDGE["y"][0], RIDGE["y"][1], 1.0), RIDGE["z0"], RAIL_Z[1] + 0.5)
    x, y = YAW_AXIS
    sweep = _cyl((x, y, 250.0), (x, y, RAIL_Z[0]), BRACKET_SWEEP["r"])   # up to the rail: also takes the leg's back off
    s = K.unify(K.largest(K.boolean("cut", s, [ch, sweep, back])))
    # 0.75 at the pad's outer junction with the rail's underside (1.0 refused there alone, 0.9 rounded) and at the sweep wall's junction
    # with it, which runs out on the rail's outer face at a shallow angle: 1.0 there left vertices 0.36 mm off (gmsh could not mesh the
    # chassis, torso-r10b), 0.75 and 0.9 clean
    def rad(m):
        pad_side = abs(m[0] - STAGE3_JOINT_X - pd["dx"]) < 0.5
        sweep_wall = abs(np.hypot(m[0] - x, m[1] - y) - BRACKET_SWEEP["r"]) < 0.3
        return 0.75 if abs(m[2] - RAIL_Z[0]) < 0.5 and (pad_side or sweep_wall) else None
    return _trim(_round_piece(s, 0.75, 1.0, "rail", radius_at=rad), cav)   # channel walls 2.4 tall: 0.75 + 1.0 fit


def deck_r(cav):
    """Deck of the R hip yaw saddle: the plateau / idler clearance cut, rounded, trimmed by the pocket."""
    K = _K()
    deck = _ext_z(K.rounded_rect(DECK_X[0], DECK_X[1], SADDLE_Y[0], SADDLE_Y[1], 3.0), *DECK_Z)
    pl = _ext_z(K.rounded_rect(PLATEAU["x"][0], PLATEAU["x"][1], PLATEAU["y"][0], PLATEAU["y"][1], 1.5), DECK_Z[0] - 0.5, PLATEAU["z1"])
    s = K.unify(K.largest(K.boolean("cut", deck, [pl])))
    return _trim(_round_piece(s, 0.75, 1.0, "deck"), cav)   # plateau pocket walls 2.45 tall


def stage3_block_r(cav):
    """The R top joint block of the front power carrier: a rounded block in front of core cell 07 above its fin, trimmed into the tube."""
    b = STAGE3_TOP_BLOCK
    blk = _box(b["x"][0], b["x"][1], b["y"][0], b["y"][1], b["z"][0], b["z"][1])
    return _trim(_round_piece(blk, 0.75, 1.0, "stage 3 block"), cav)


def cheek_r(cav):
    """The R shoulder pitch cheek with the front-up core post's nose, rounded, trimmed by the pocket and the pitch case clearance."""
    K = _K()
    bd = _bd()
    # (y, z) sketch: its top corners lie over the top, which the cap's half cones and the bed plane make
    yl, zs, zt = CHEEK_BACK_LOW["y"], CHEEK_BACK_LOW["z"], CHEEK_Z_TOP + CHEEK_CORNER_R
    face = _round2d(bd.Polygon((CHEEK_Y[0], DECK_Z[0]), (yl, DECK_Z[0]), (yl, zs), (CHEEK_Y[1], zs + CHEEK_Y[1] - yl), (CHEEK_Y[1], zt),
                               (CHEEK_Y[0], zt), align=None).faces()[0], CHEEK_CORNER_R, 1.0)
    pl = bd.Plane(origin=(CHEEK_X[0], 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    plate = bd.extrude(pl * face, CHEEK_X[1] - CHEEK_X[0])
    plate = K.largest(K.boolean("cut", plate, [_box(CHEEK_X[0] - 1.0, CHEEK_X[1] + 1.0, CHEEK_Y[0] - 1.0, CHEEK_Y[1] + 1.0,
                                                    CHEEK_Z_TOP, CHEEK_Z_TOP + CHEEK_CORNER_R + 1.0)]))
    c = CHEEK_CAP                                                  # the top's half-cone ends (see CHEEK_CAP)
    top = bd.Plane.XY.offset(CHEEK_Z_TOP + 0.5) * K.rounded_rect(CHEEK_X[0] + 0.5, CHEEK_X[1] - 0.5, c["y"][0] + 0.5, c["y"][1] - 0.5,
                                                                 0.5 * (CHEEK_X[1] - CHEEK_X[0]) - 0.51)   # a half circle (RectangleRounded wants r < half)
    cap = bd.extrude(top, 0.5 + c["drop"], dir=(0, 0, -1), taper=-45.0)
    below = _box(CHEEK_X[0] - 10.0, CHEEK_X[1] + 10.0, CHEEK_Y[0] - 10.0, CHEEK_Y[1] + 10.0, DECK_Z[0] - 1.0, CHEEK_Z_TOP - c["drop"] + 0.01)
    plate = K.largest(K.boolean("cut", plate, [K.largest(K.boolean("cut", _box(CHEEK_X[0] - 5.0, CHEEK_X[1] + 5.0, CHEEK_Y[0] - 5.0,
                                                                                CHEEK_Y[1] + 5.0, CHEEK_Z_TOP - c["drop"], CHEEK_Z_TOP + 1.0),
                                                                           [cap, below]))]))
    nose = _box(CHEEK_NOSE["x"][0], CHEEK_NOSE["x"][1], CHEEK_NOSE["y"][0], CHEEK_NOSE["y"][1], *CHEEK_NOSE["z"])
    ft, (fy0, fy1), (fz0, fz1) = CHEEK_FOOT["t"], CHEEK_FOOT["y"], CHEEK_FOOT["z"]      # a pad with 45 deg sides on the inboard face
    base = bd.Plane(origin=(CHEEK_X[0] + 0.5, (fy0 + fy1) / 2, (fz0 + fz1) / 2), x_dir=(0, 1, 0), z_dir=(-1, 0, 0)) * bd.Rectangle(fy1 - fy0 + 1.0, fz1 - fz0 + 1.0)
    foot = bd.extrude(base, ft + 0.5, taper=45.0)
    s = K.unify(K.largest(K.boolean("fuse", plate, [nose, foot])))
    pc = _box(PITCH_CASE_CLEAR["x"][0], PITCH_CASE_CLEAR["x"][1], PITCH_CASE_CLEAR["y"][0], PITCH_CASE_CLEAR["y"][1], *PITCH_CASE_CLEAR["z"])
    # the deck's pocket over the yaw case's raised top: the cheek stood on the deck's underside there, 1 mm into the case (7.9 mm3)
    pl = _box(PLATEAU["x"][0], PLATEAU["x"][1], PLATEAU["y"][0], PLATEAU["y"][1], DECK_Z[0] - 0.5, PLATEAU["z1"])
    return _trim(_round_piece(s, *CHEEK_EDGE_R, "cheek"), cav, [pc, pl])



def neck_pad():
    """The neck anchor pad (neck_anchor.json): its box, edges but the bottom ones rounded edge_r_mm, and the 4 insert holes."""
    bd = _bd()
    na = json.loads((ROOT / "robot/body/neck-head/neck_anchor.json").read_text())
    (x0, x1), (z0, z1), y0, y1 = na["pad"]["x_mm"], na["pad"]["z_mm"], float(na["pad"]["y_from_mm"]), float(na["face_y_mm"])
    z0 = Z_POCKET_TOP + 0.5            # inside the cap: a pad bottom flush with the pocket ceiling left sliver faces
    pad = bd.Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * bd.Box(x1 - x0, y1 - y0, z1 - z0)
    pad = bd.fillet([e for e in pad.edges() if e.center().Z > z0 + 1e-3], float(na["pad"]["edge_r_mm"]))
    ins = na["insert"]
    tip_depth = float(na["tip_bore_depth_mm"])
    holes = []
    for x, z in na["sites_xz_mm"]:
        yi = y1 - float(ins["length"])
        holes.append(_cyl((x, yi, z), (x, y1 + 0.5, z), float(ins["ro"])))
        holes.append(_cyl((x, yi - tip_depth, z), (x, yi + 0.05, z), float(na["tip_bore_dia_mm"]) / 2))
    return pad, holes, na


OUTER_WINDOWS = (DORSAL[0], DORSAL[-1])   # cut after the core posts (the back-up posts land 1.6 mm from them)


CASE_OPENINGS = False        # OPEN (T-j4yf5h): the hip yaw cases stand 0.25 off the dorsal pockets, so the dorsal tubes' front wall
                             # overlaps each case (~290 mm3); the openings below build and round in the tube alone, but the rail's
                             # seat and the deck's clamp face meeting them make OCC refuse or crash. Owner decision pending (move the
                             # outer dorsal cells back ~1.5 mm, or another way)
CASE_SECTORS = {(44.8, 25.6 + DORSAL_BACK): (145.0, 215.0), (22.4, 25.6 + DORSAL_BACK): (150.0, 165.0)}   # R dorsal cells facing the yaw case: psi from +y toward
                                                                           # +x (180 = -y); the inner cell only on the case's side
CASE_CORNER = dict(x=24.4, y=14.4, r=1.8)   # the case's inner back corner, at the inner dorsal cell's junction with the core cell's tube


def case_openings():
    """Openings in the dorsal tubes' front wall where the hip yaw cases stand 0.25 off the pockets (no wall fits): per cell an annulus
    sector concentric with it (r 10.5 .. 13.0, radial sides square to the wall) and a cylinder at the case's inner back corner (where
    the inner cell's wall meets the core cell's), over the pocket's height (cut with the pocket: their tops merge into its ceiling, the
    cap stays whole, the faces are vertical). A z band, slots and planes left edges OCC would not round. Against the case's mesh:
    0.0 mm3 left."""
    bd = _bd()
    K = _K()
    out = []
    for sx in (1.0, -1.0):
        for (cx, cy), (p0, p1) in CASE_SECTORS.items():
            x = sx * cx
            a0, a1 = (p0, p1) if sx > 0 else (360.0 - p1, 360.0 - p0)
            ring = bd.Pos(x, cy) * bd.Circle(13.0) - bd.Pos(x, cy) * bd.Circle(10.5)
            out.append(_ext_z((ring & K.wedge(x, cy, 30.0, a0, a1, n=13)).faces()[0], RAIL_Z[1], DECK_Z[0]))
        out.append(_cyl((sx * CASE_CORNER["x"], CASE_CORNER["y"], RAIL_Z[1]), (sx * CASE_CORNER["x"], CASE_CORNER["y"], DECK_Z[0]),
                        CASE_CORNER["r"]))
    return out


def fin_windows(only=None, skip=()):
    """Window slots through the wall for the fins: dorsal ones out the back, core ones out the front; true slots (semicircle
    ends, no straight micro-segment between the end arcs)."""
    bd = _bd()
    out = []
    zc, h = 0.5 * (FIN_Z[0] + FIN_Z[1]), FIN_Z[1] - FIN_Z[0]
    for (x, y), d in [(c, +1) for c in DORSAL] + [(c, -1) for c in CORE]:
        if (only is not None and (x, y) not in only) or (x, y) in skip:
            continue
        face = _K().rounded_rect(x - FIN_HALF_W, x + FIN_HALF_W, FIN_Z[0], FIN_Z[1], 1.0)   # (x, z); r 1 keeps the fins' corners clear
        y0, y1 = (y + 5.0, y + 20.0) if d > 0 else (y - 20.0, y - 5.0)
        out.append(_ext_y(face, y0, y1))
    return out


def sleeve_site(p_in, p_out, od, idd, kind, **kw):
    return dict(p_in=[round(float(v), 3) for v in p_in], p_out=[round(float(v), 3) for v in p_out], od=od, id=idd, kind=kind, **kw)


def hardware_r():
    """Sleeve sites of the R side (yaw rail and deck, cheek); returns [site]."""
    sites = []
    for x, y in YAW_RAIL_HOLES:
        sites.append(sleeve_site((x, y, RAIL_Z[0]), (x, y, RAIL_Z[1]), *YAW_SLEEVE, "clearance", job="hip yaw case, horn face",
                                 screw_axis=(0, 0, 1)))
    for x, y in YAW_DECK_HOLES:
        sites.append(sleeve_site((x, y, DECK_Z[1]), (x, y, DECK_Z[0]), *YAW_SLEEVE, "clearance", job="hip yaw case, top face",
                                 screw_axis=(0, 0, -1)))
    for y, z in PITCH_HOLES:
        sites.append(sleeve_site((CHEEK_X[0], y, z), (CHEEK_X[1], y, z), *M2_SLEEVE, "clearance", job="shoulder pitch case",
                                 screw_axis=(1, 0, 0)))
    return sites


def mirror_site(s):
    m = lambda p: [-p[0], p[1], p[2]]
    t = dict(s, p_in=m(s["p_in"]), p_out=m(s["p_out"]))
    if "screw_axis" in s:
        t["screw_axis"] = [-s["screw_axis"][0], s["screw_axis"][1], s["screw_axis"][2]]
    return t


def front_joint_sites():
    """M3 heat-set inserts (JOINT_INSERT) in the front faces (y STAGE3_FRONT_Y) of the yaw rails and the top blocks, screws from -y
    (the carrier)."""
    out = []
    zs = (STAGE3_LOW_Z, 0.5 * (STAGE3_TOP_BLOCK["z"][0] + STAGE3_TOP_BLOCK["z"][1]) + 1.0)
    i = 0
    for z in zs:
        for x in (-STAGE3_JOINT_X, STAGE3_JOINT_X):
            out.append(sleeve_site((x, STAGE3_SEAT_Y, z), (x, STAGE3_SEAT_Y + JOINT_INSERT["length"], z), JOINT_INSERT["od"],
                                   JOINT_INSERT["minor"], "insert", job=f"stage3 joint {i}", joint=f"stage3_{i}", thread="M3",
                                   screw_axis=(0, 1, 0)))
            i += 1
    return out


def back_joint_sites(stage4_sites):
    """M3 heat-set inserts (JOINT_INSERT) in the back valleys: the cradle's (STAGE2_JOINTS) and the rear carrier's (stage4_sites),
    flush with BACK_Y, screws from +y."""
    out = []
    for tag, sites in (("stage2", STAGE2_JOINTS), ("stage4", stage4_sites)):
        for i, (x, z) in enumerate(sites):
            out.append(sleeve_site((x, BACK_Y, z), (x, BACK_Y - JOINT_INSERT["length"], z), JOINT_INSERT["od"], JOINT_INSERT["minor"],
                                   "insert", job=f"{tag} joint {i}", joint=f"{tag}_{i}", thread="M3", screw_axis=(0, -1, 0)))
    return out


# ---------------------------------------------------------------------------------------------- pelvis core posts
PAD_FOOT_R = 1.25           # the neck pad's foot round (see build)
CORE_MOUNTS_FILE = ROOT / "artifacts/robot/body/hip-shell/hip-section/core/mounts.json"
POST_FACE_RECESS = 0.01     # the post's end face behind its sleeve's end (the core half's sleeve clamps on steel; flush, the meshes read
                             # -0.003 mm against the seated band 0 .. 0.02)
POST_KEEL = 1.15             # the post's keel is cut flat this many radii below its axis (r sqrt 2 = 1.41 is the full point)
POST_SLOT_INBOARD = ("back_up",)   # posts whose nut slot opens inboard (core_posts)
CORE_POST_EMBED = 1.5        # the post runs this far into the chassis past the first chassis surface on its axis, plus its slant


def _rot_z_to(a):
    """3x3 rotation taking +z to the unit vector a, local +x the upward direction normal to a."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    up = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = up - a * (a @ up); u /= np.linalg.norm(u)
    return np.c_[u, np.cross(a, u), a]


def _place(shape, R, o):
    bd = _bd()
    pl = bd.Plane(origin=tuple(float(v) for v in o), x_dir=tuple(float(v) for v in R[:, 0]), z_dir=tuple(float(v) for v in R[:, 2]))
    return shape.moved(bd.Location(pl))


def core_posts(body, cfg, cav=None):
    """The pelvis core's posts (Hip's design, owner M-mndqec, as torso_screws.stage1_core_posts) on this body: per site of
    CORE_MOUNTS_FILE a post along the screw axis from the half's boss face to CORE_POST_EMBED past the first chassis surface,
    a teardrop section pointing down (prints without support), its free end rounded; the M3 nut in a pocket open outboard on the
    post's wall, the post's own pressed sleeve (face -> nut). Returns (body, rows, cutters, sleeve solids)."""
    import trimesh
    bd = _bd()
    sites = json.loads(CORE_MOUNTS_FILE.read_text())["sites"]
    from design_kit.mesh import tessellate         # build123d's tessellate read into numpy (design kit section 6, item 33)
    v, f = tessellate(body, 0.05)
    mesh = trimesh.Trimesh(v, f, process=True)
    r = float(cfg["CORE_POST_R"]); nclr = float(cfg["CORE_NUT_CLEAR"])
    posts, cuts, rows, sleeves = [], [], [], []
    for s in sites:
        a, F = np.array(s["axis"], float), np.array(s["face_mm"], float)
        loc, _, tri = mesh.ray.intersects_location([F], [a])
        t = (loc - F) @ a if len(loc) else np.array([])
        ok = t > 0.05
        if not ok.any():
            raise SystemExit(f"core post {s['name']}: its axis misses the chassis")
        k = int(np.argmin(np.where(ok, t, np.inf))); hit = float(t[k])
        # embed: the post's end face (normal to its axis) must stay buried where the axis meets the surface obliquely: the far
        # side of the post (keel 1.2 r) sits r tan(angle) shallower (a fixed 2.5 left the end face 0.43 mm out at 30 deg)
        cos_t = min(1.0, abs(float(mesh.face_normals[tri[k]] @ a)))
        L = hit + CORE_POST_EMBED + 1.2 * r * np.sqrt(max(0.0, 1.0 - cos_t ** 2)) / max(cos_t, 0.3)
        R = _rot_z_to(a)
        # one smooth outline (the kit's teardrop: the circle, a 45 deg keel toward local -x = down, its short flat's corners
        # rounded): its junction with the chassis is a smooth curve (a circle fused with a flat-bottomed prism left corners and a
        # seam in the junction that OCC would not round)
        sec = _K().teardrop(0.0, 0.0, r, up=(-1.0, 0.0), top=POST_KEEL * r, tip_r=0.8)
        post = bd.Pos(0, 0, POST_FACE_RECESS) * bd.extrude(sec, L - POST_FACE_RECESS, dir=(0, 0, 1))
        post = _pre_round(post, 1.0, f"core post {s['name']}", where=lambda m: m[2] < POST_FACE_RECESS + 0.5)   # the free end
        nut = s["nut"]; w, hgt = nut["s_mm"] + nclr, nut["m_mm"] + nclr
        z0 = float(s["nut_wall_mm"])
        ro_, ri_ = float(s["sleeve"]["od_mm"]) / 2, float(s["sleeve"]["id_mm"]) / 2
        sleeves.append(_place(bd.Pos(0, 0, z0 / 2) * (bd.Cylinder(ro_, z0) - bd.Cylinder(ri_, z0 + 1.0)), R, F))
        hexp = bd.Pos(0, 0, z0) * bd.extrude(bd.RegularPolygon(w / np.sqrt(3.0), 6, rotation=30.0, major_radius=True), hgt)
        # the nut slides in sideways, outboard (local +-y, flats first: the pocket's flats face local +-x); open upward, its corners
        # (across corners 1.15 w) met the w-wide slot's walls, and the slot cut the post's top (its print's first layers, up -z) into
        # islands in the air (0.13 .. 0.64 mm wide, 2026-12-13)
        side = 1.0 if float(R[:, 1] @ np.array([np.sign(F[0]) or 1.0, 0.0, 0.0])) >= 0 else -1.0
        if s["name"].endswith(POST_SLOT_INBOARD):        # here outboard broke out at the chassis' back corner (a 0.05 mm wall)
            side = -side
        L_s = r + 1.5                                    # just through the post's wall (2 r + 2 ran on into the chassis beside the
        slot = bd.Pos(0, side * L_s / 2, z0 + hgt / 2) * bd.Box(w, L_s, hgt)   # back-up post: sharp rims outside the post)
        tip = float(s["screw_length_mm"]) - (np.array(s["face_mm"]) - np.array(s["head_top_mm"])) @ a
        sl_bore = bd.Pos(0, 0, (z0 - 1.0) / 2) * bd.Cylinder(ro_, z0 + 1.0)
        L_b = tip + float(cfg["CORE_TIP_MARGIN"]) - z0
        sc_bore = bd.Pos(0, 0, z0 + L_b / 2) * bd.Cylinder(float(cfg["CORE_SCREW_BORE"]) / 2, L_b)
        placed = _trim(_place(post, R, F), cav) if cav is not None else _place(post, R, F)
        sweeps = [_cyl((sx * YAW_AXIS[0], YAW_AXIS[1], 250.0), (sx * YAW_AXIS[0], YAW_AXIS[1], RAIL_Z[0]), BRACKET_SWEEP["r"]) for sx in (1.0, -1.0)]
        placed = _K().largest(_K().boolean("cut", placed, sweeps))   # out of the yaw bracket's sweep, as the rail leg it lands on
        posts.append(placed)
        cuts += [_place(x, R, F) for x in (hexp, slot, sl_bore, sc_bore)]
        rows.append(dict(name=s["name"], face_mm=s["face_mm"], axis=s["axis"], post_length_mm=round(L, 2), chassis_hit_mm=round(hit, 2),
                         nut_seat_from_face_mm=z0, tip_from_face_mm=round(float(tip), 3),
                         sleeve=dict(p_in=[round(float(q), 3) for q in F], p_out=[round(float(q), 3) for q in F + a * z0], od=2 * ro_, id=2 * ri_)))
    return posts, rows, cuts, sleeves


# ---------------------------------------------------------------------------------------------- build
def build(stage4_sites, cfg=None, log=print):
    """The chassis solid and its hardware. Rounded by construction: the tube and each piece are rounded on their own, the
    junctions after the fuse; bores, insert holes and nut pockets are cut last and stay sharp (press lands, seats).
    Returns dict(solid, sites, posts, post_sleeves, keep, refused)."""
    K = _K()
    cav = cavity_face()
    tube = tube_solid(cav)
    pieces = [rail_r(cav), deck_r(cav), cheek_r(cav), stage3_block_r(cav)]
    pieces += _mirror(pieces)
    pad, pad_holes, na = neck_pad()
    body = K.unify(K.largest(K.boolean("fuse", tube, pieces + [pad])))
    log(f"chassis fused: faces {len(body.faces())}, valid {body.is_valid}")
    above_bed = lambda m: m[2] > Z_BOTTOM + 0.05    # the bottom plane's junctions: rounded apart (BOTTOM_JUNCTIONS)
    # the edges in the yaw cases' seat (rail top) and clamp (deck underside) planes, within the cases' footprint, stay sharp: mating
    # faces (owner M-444xnf); rounding them where the openings meet those planes made OCC refuse or crash
    seat = lambda m: ((abs(m[2] - RAIL_Z[1]) < 0.05 or abs(m[2] - DECK_Z[0]) < 0.05)
                      and CASE_CLEAR["x"][0] - 3.0 < abs(m[0]) < CASE_CLEAR["x"][1] and CASE_CLEAR["y"][0] < m[1] < CASE_CLEAR["y"][1] + 2.0)
    # the pad's foot on the cap rounded PAD_FOOT_R (one tangent chain round the pad): the neck pitch mount's rear plate and bar stand
    # 0.1 / 0.3 off its rear face and -x end, and neck_core cuts their boxes grown 0.3 (from z Z_CAP, y 23.72, x -10.8) out of the
    # chassis; with EDGE_R's 0.75 the cut left a 0.12 mm micro-edge at the pad's -x rear corner, at PAD_FOOT_R 0.39 (1.5 refused)
    (px0, px1), py0, py1 = na["pad"]["x_mm"], float(na["pad"]["y_from_mm"]), float(na["face_y_mm"])
    pad_foot = lambda m: abs(m[2] - Z_CAP) < 0.05 and px0 - 0.9 < m[0] < px1 + 0.9 and py0 - 0.9 < m[1] < py1 + 0.9
    # the cheeks' foot on the cap CHEEK_FOOT_R: the L cheek's back face (CHEEK_BACK_LOW) stands 0.32 off the same box (y 23.72)
    cheek_foot = lambda m: (abs(m[2] - Z_CAP) < 0.05 and CHEEK_X[0] - CHEEK_FOOT["t"] - 0.9 < abs(m[0]) < CHEEK_X[1] + 0.9
                            and CHEEK_Y[0] - 0.9 < m[1] < CHEEK_Y[1] + 0.9)
    body = _round_piece(body, *EDGE_R, what="chassis junctions", where=lambda m: above_bed(m) and not seat(m),
                        radius_at=lambda m: PAD_FOOT_R if pad_foot(m) else (CHEEK_FOOT_R if cheek_foot(m) else None))
    rows, post_sleeves, post_cuts, refused = [], [], [], []
    if cfg is not None:                                # each core post fused and its junction rounded on its own
        posts, rows, post_cuts, post_sleeves = core_posts(body, cfg, cav)
        for post, q in zip(posts, rows):
            body = K.unify(K.largest(K.boolean("fuse", body, [post])))
            F, a_ = np.asarray(q["face_mm"], float), np.asarray(q["axis"], float)
            near = lambda m, F=F, a_=a_, L=q["post_length_mm"]: above_bed(m) and _seg_dist(m, F, F + a_ * (L + 2.0)) < 8.0
            try:
                body = _round_piece(body, *EDGE_R, what=f"core post {q['name']}", where=near)
            except RuntimeError:
                try:                                   # tight spots: the smaller radii of the design kit's range
                    body = _round_piece(body, 0.25, 0.4, what=f"core post {q['name']}", where=near)
                    log(f"core post {q['name']}: rounded r 0.25 / 0.4")
                except RuntimeError as exc:
                    refused.append(str(exc)); log(str(exc))
    body = K.unify(K.largest(K.boolean("cut", body, fin_windows(only=OUTER_WINDOWS))))
    near_w = lambda m: above_bed(m) and any(abs(m[0] - x) < FIN_HALF_W + 2.0 and m[1] > 30.0 and FIN_Z[0] - 2.0 < m[2] < FIN_Z[1] + 2.0
                                            for x, _ in OUTER_WINDOWS)
    try:
        body = _round_piece(body, *EDGE_R, what="outer fin windows", where=near_w)
    except RuntimeError as exc:
        refused.append(str(exc)); log(str(exc))
    sites = hardware_r()
    sites += [mirror_site(q) for q in sites] + back_joint_sites(stage4_sites) + front_joint_sites()
    cuts = list(pad_holes) + list(post_cuts)
    for q in sites:
        a_, b_ = np.array(q["p_in"]), np.array(q["p_out"])
        d = (b_ - a_) / np.linalg.norm(b_ - a_)
        cuts.append(_cyl(a_ - 0.5 * d, b_ + (0.5 * d if q["kind"] == "clearance" else 0.0), q["od"] / 2))
        if q["kind"] == "insert":                          # tip bore past the stage joint's insert
            cuts.append(_cyl(b_ - 0.05 * d, b_ + JOINT_INSERT["tip_len"] * d, JOINT_INSERT["tip_d"] / 2))
    body = K.largest(K.cut_all(body, cuts))           # in one boolean: one at a time took 53 of the final's 190 s
    # the bottom plane's outline (the print's top, up -z): rounded last, on the finished solid in one call; rounding it in the tube
    # made the posts' and legs' junctions refuse or crash (measured 2026-12-13: 54 edges, valid)
    body, why = _round_bottom(body)
    if why:
        refused.append(f"bottom outline: {why}"); log(f"bottom outline refused: {why}")
    keep = [(q["p_in"], q["p_out"], q["od"] / 2 + 0.3) for q in sites]
    yi = float(na["face_y_mm"]) - float(na["insert"]["length"]) - float(na["tip_bore_depth_mm"])
    keep += [((x, yi - 0.2, z), (x, float(na["face_y_mm"]) + 0.2, z), float(na["insert"]["ro"]) + 0.3) for x, z in na["sites_xz_mm"]]
    for q in rows:                                     # the core posts' sleeve bore, nut pocket and slot
        a_ = np.asarray(q["axis"], float); F = np.asarray(q["face_mm"], float)
        keep.append((F - 0.3 * a_, F + (q["nut_seat_from_face_mm"] + 3.2) * a_, 4.6))
    return dict(solid=body, sites=sites, posts=rows, post_sleeves=post_sleeves, keep=keep, refused=refused)



def _round_bottom(body):
    """The bottom plane's outline edges rounded EDGE_R[0] in one call: on the solid as built, else after ShapeFix, else on the solid
    read back from a STEP (the round refused on the built solid and took on its STEP, 2026-12-13). -> (solid, None | why)."""
    import tempfile
    from build123d import Solid, export_step, import_step
    from OCP.ShapeFix import ShapeFix_Shape

    def edges(s):
        return [e for e in s.edges() if not e.is_closed
                and abs(e.bounding_box().min.Z - Z_BOTTOM) < 1e-3 and abs(e.bounding_box().max.Z - Z_BOTTOM) < 1e-3]

    def fixed(s):
        fx = ShapeFix_Shape(s.wrapped); fx.Perform()
        return Solid(fx.Shape())

    def step_read(s):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "chassis.step")
            export_step(s, p)
            return import_step(p).solids()[0]

    why = []
    for how, prep in (("as built", lambda s: s), ("ShapeFix", fixed), ("STEP", step_read)):
        try:
            s = prep(body)
            out = s.fillet(EDGE_R[0], edges(s))
            if out.is_valid:
                if how != "as built":
                    print(f"bottom outline rounded after {how}", flush=True)
                return out, None
            why.append(f"{how}: invalid")
        except Exception as exc:  # noqa: BLE001
            why.append(f"{how}: {str(exc)[:60]}")
    return body, "; ".join(why)


def _fillet(body, items):
    try:
        return _K().fillet_edges(body, items)
    except Exception:  # noqa: BLE001  (OCC raises Standard_Failure for some edge sets)
        return None


def _seg_dist(m, a, b):
    a, b, m = np.asarray(a, float), np.asarray(b, float), np.asarray(m, float)
    d = b - a; t = np.clip((m - a) @ d / (d @ d), 0, 1)
    return float(np.linalg.norm(m - (a + t * d)))


def keep_filter(keep):
    """where() for sharp_edges: False for an edge midpoint within one of keep [(p0, p1, r)] (bores, press lands, nut pockets)."""
    def free(m):
        m = np.asarray(m, float)
        for p0, p1, r in keep:
            a, b = np.asarray(p0, float), np.asarray(p1, float)
            d = b - a; t = np.clip((m - a) @ d / (d @ d), 0, 1)
            if np.linalg.norm(m - (a + t * d)) <= r:
                return False
        return True
    return free


def round_groups(body, keep=(), radii=EDGE_R, gap=4.0, batch=8, log=print, where=None):
    """Round the free sharp edges in spatial groups (single-linkage clusters of edge midpoints, `gap` mm), `batch` groups per
    fillet call, a failed batch split down to single groups. Returns (solid, [(n edges, centre) of each refused group])."""
    from scipy.cluster.hierarchy import fcluster, linkage
    K = _K()
    kf = keep_filter(keep)
    free = (lambda m: kf(m) and where(m)) if where is not None else kf
    es = K.sharp_edges(body, where=free)
    if not es:
        return body, []
    mids = np.array([K.edge_mid(e) for e, _ in es])
    lab = fcluster(linkage(mids, "single"), gap, "distance") if len(mids) > 1 else np.array([1])
    groups = [mids[lab == l] for l in sorted(set(lab))]
    groups.sort(key=lambda g: -len(g))
    log(f"round_groups: {len(es)} free sharp edges in {len(groups)} groups")
    refused, stack = [], [groups[i:i + batch] for i in range(0, len(groups), batch)][::-1]
    while stack:
        gs = stack.pop()
        ms = np.vstack(gs)
        cur = [(e, cv) for e, cv in K.sharp_edges(body, where=free)
               if np.min(np.linalg.norm(ms - np.asarray(K.edge_mid(e)), axis=1)) < 1e-3]
        if not cur:
            continue
        res = _fillet(body, [(e, radii[0] if cv else radii[1]) for e, cv in cur])
        if res is not None:
            body = res
            continue
        if len(gs) == 1:
            refused.append((len(cur), np.round(ms.mean(0), 1).tolist()))
            log(f"  refused: {len(cur)} edges at {refused[-1][1]}")
            continue
        h = len(gs) // 2
        stack += [gs[h:], gs[:h]]
    return body, refused


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / ".cache/work/torso/chassis"))
    a = ap.parse_args()
    import common
    t0 = time.time()
    import bom_config
    r = build(common.stage4_rail_sites(), bom_config.section("torso-screws"))
    s = r["solid"]
    K = _K()
    print(f"built in {time.time() - t0:.1f} s: faces {len(s.faces())}, edges {len(s.edges())}, volume {s.volume:.0f} mm3, valid {s.is_valid}")
    free = keep_filter(r["keep"])
    print("free sharp edges (bed apart)", len(K.sharp_edges(s, where=lambda m: free(m) and m[2] > Z_BOTTOM + 0.01)),
          "refused junction groups", r["refused"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from build123d import export_step
    export_step(s, str(out / "spine_chassis.step"))
    (out / "sites.json").write_text(json.dumps(r["sites"], indent=1))
    print("wrote", out)
