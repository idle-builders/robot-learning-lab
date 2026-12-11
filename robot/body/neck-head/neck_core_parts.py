"""Neck core parts on the design kit (Idle T-v7bxz9): the printed linkage, the two servo mounts, their hardware and the
spine-chassis pocket, as native B-rep (OCC through robot/body/design_kit). neck_core.py computes the servo frames, the
defined holes and the kinematics and calls build_all(geo); this module knows the neck parts, not the body.

Kit patterns (docs/design/design-kit.md section 3; world frame of the body manifest: +x right, -y face side, +z up, mm;
neutral pose yaw 0, head pitch 0):

  neck_post             I on a hub: a hub disc on the yaw ST3215 horn (4 x ISO 7380-1 M3x5 into the horn's tapped holes,
                        pressed 304 sleeves 4.0 x 3.1 x 2), one square column (POST_HALF) up to the head cross pin. Turns
                        with neck_yaw. The column is the lifter's key; its top is a half cylinder about the cross pin.
  neck_lifter           keyed slider on the column (square bore, SLIDE per side); bearing seat (61803-2RS inner race,
                        press) under a shoulder; one tongue in front carrying the lifter pin (running). Turns with yaw,
                        lifts.
  neck_lifter_clip      flat horseshoe in the lifter's groove under the inner race, snapped over the groove root, on the lifter's lands
                        between the post's horn screw heads: the inner race's lock against the chin-down pull (owner M-62tf9m).
  neck_lift_bearing     61803-2RS 17 x 26 x 5, inner race on the lifter, outer race in the collar.
  neck_collar_cap       flat C over the outer race behind the push link's swept sector, 2 x ISO 7380-1 M2 through pressed sleeves into
                        captive nuts in the collar's ears: the outer race's lock against the chin-down pull (owner M-62tf9m).
  neck_collar_lift      Y: a ring round the bearing's outer race (pressed in against its bottom lip) forking into two prongs that
                        hang down beside the pitch arm tips; each arm's pressed pin slides in its prong's x slot (the pin's
                        arc drifts 0.95 mm along x). Lifts, never turns.
  neck_pitch_arm_horn   flat arm (I): a hub on the pitch ST3215 horn (4 x M3x6, sleeves 4.0 x 3.1 x 3, heads in
                        counterbores), a tip boss with a 3 mm steel dowel pressed through it into the prong's bore.
  neck_pitch_arm_idler  the same on the idler (4 x M3x5, the case's static centre nub in a concentric pocket), its pin 1.5 mm further
                        out (owner M-cntx7v). The ST3215 idler turns free on the case, so this arm carries no lift: only the horn
                        arm drives the collar; the idler arm follows it on its own joint (no bar can join the two arms round the
                        case inside the torso outline; see neck_core.bom.yaml).
  neck_push_link        U fork: a wide eye on the crank pin between the head U's cheeks, a fork round the lifter's tongue
                        with the lifter pin pressed through it.
  neck_head_u           U: two cheeks on the cross pin outside the column (pin pressed in both cheeks, running in the
                        column) and on the crank pin (pressed), joined by a top bar; the cheeks' front faces are one flat
                        plane (HEAD_U_FRONT_Y) where the head carrier will bolt (its seat is the next step).
  neck_yaw_mount        U on the yaw servo: top arm on the case's horn-side face (2 x M2), bottom arm under its idler-side
                        face (2 x M2), the bar at the case's +x end, a rear flange on the chassis pad (2 x M3 into brass
                        heat-set inserts the torso builder presses into the pad from neck_anchor.json).
  neck_pitch_mount      U on the pitch servo: horn-side arm on the case's +y face (2 x M2), idler-side strip on its -y face
                        (1 x M2: the front power carrier covers the second hole), the bar between the two servos; the
                        horn-side arm runs on over the chassis pad (2 x M3 into its inserts).

Gaps: seated faces SEAT per side, bodies that move against each other RUN or more, pin-joint side faces THRUST. Every
clamped printed hole holds a pressed 304 sleeve of a shop length (robot/body/fastening/shop_sleeves.py); horizontal
holes in the print are teardrops toward the part's print-up. Measurements only; nothing here accepts or rejects."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "robot/body", ROOT / "robot/body/bom", ROOT / "robot/body/fastening", ROOT / "robot/body/motor-refit"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from design_kit import connector as K  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402
import shop_sleeves as SS  # noqa: E402

ART = ROOT / "artifacts/robot/body/neck-head/core"
PARTS = ART / "parts"
DEFINITION = "neck-core"

# ---------------------------------------------------------------------------------------------- gaps and rounds
SEAT = 0.1             # seated faces (arm on horn / idler / case face), per side (kit)
CLAMP = 0.02           # screw-clamped printed faces that carry the clamp themselves (case pads, the head carrier's seat): fit class
                       # seated [0, 0.02] (checks/data/fit_classes.json); 0.1 read as a clamp-stack gap in the screws check
RUN = 1.5              # separate bodies moving against each other (kit 1.5-2)
THRUST = 0.3           # side faces of a pin joint (the pin locates them; a thrust face, not a sweep)
SLIDE = 0.2            # the lifter's keyed bore on the column, per side
STATIC = 0.3           # static neighbours (chassis, other carriers)
R_CVX, R_CCV = 0.4, 0.75   # 3D edge rounds (kit: r_outer ~0.4 touch, r_inner ~0.75 stress)

# ---------------------------------------------------------------------------------------------- pins (steel dowels)
PIN_D = 3.0
PIN_PRESS_R = 1.5      # printed bore of a pressed dowel: nominal (the interference comes from the printer's hole offset)
PIN_RUN_R = 1.6        # printed bore a dowel turns in (0.1 per side)
PRESS_TIP_R = 4.1      # pocket over a sleeve's head end: the heated press tip (press_tools.json tool_tip_dia_mm 8) + 0.1
TEAR_TOP = 0.35        # flat teardrop roof this far over a horizontal bore's circle (hip_yaw_screws SLEEVE_TEAR_TOP)

# ---------------------------------------------------------------------------------------------- post / lifter / collar
HUB_R = 11.5           # post hub on the yaw horn: bolt circle 7 + sleeve 2.25 + 2.25 wall (kit 2.75: the collar lip above)
HORN_POCKET_R = 3.25   # pocket round the horn's centre screw head (ISO 7380-1 M3 dk 5.7 + 0.4, hip_yaw_screws HUB_POCKET_R)
HORN_POCKET_H = 1.95   # its depth from the horn face (head 1.65 + 0.3)
NUB_POCKET_R = 3.7     # idler-side pocket round the case's static centre nub (r 3.0, 0.55 proud of the idler face): 0.7 radial gap, the
                       # widest that leaves 1.3 mm (2 lines) to the 4.0 sleeve bores on the idler's r 7 bolt circle
NUB_CLEAR = 1.5        # the pocket's floor this far beyond the nub's top (owner M-cntx7v: 1.5 mm to the pitch case)
HUB_SLEEVE_OD = 4.0    # M3 sleeves of the post's and the arms' hubs (shop 4.0 x 3.1): 1.5 mm walls to the r 10.5 arm hub edge
POST_STACK = 2.0       # post hub: ISO 7380-1 M3x5 on 2.0 sleeves (5 - 0.5 - 2.5); the heads stand 1 mm lower than M3x6 for the clip
BED_CHAMFER = 0.5      # 45 deg chamfer on bore entries in the bed face (elephant foot on mating walls)
POST_HALF = 3.8        # square column half width: the horn screw heads (r 7, dk 5.7) clear its faces by 0.35
POST_CORNER_R = 0.6
LIFTER_SLEEVE_HALF = 5.5   # the lifter's keyed sleeve (square) half width above the bearing
LIFTER_SLEEVE_TOP = 405.6  # its top at neutral: + max lift stays 1.5 under the cross pin's bore in the column
SHOULDER_R, SHOULDER_H = 9.5, 1.2   # lifter shoulder over the inner race (61803 inner ring OD ~19.3)
TONGUE_HALF = 1.5      # the lifter's tongue (x) round the lifter pin
TONGUE_BOSS_R = 3.0
# inner-race clip (owner M-62tf9m): a printed horseshoe snapped into a groove under the inner race, on lands between the post's heads
CLIP_T = 1.0           # clip thickness; its top is the inner race's bottom face
GROOVE_W = 1.05        # groove width (CLIP_T + 0.05): at the lowest lift its root ring stays 1.5 over the post's horn screw heads
GROOVE_R = 7.9         # groove root radius (seat 8.5)
CLIP_RELIEF = 0.15     # the lifter's groove ceiling over the clip's top: the inner race alone presses the clip onto the lands (the clip's
                       # FEM support on the lands and load under the race no longer share its inner top edge)
CLIP_R_IN, CLIP_R_OUT = 7.95, 9.5   # clip ring: 0.05 round the groove root, out to the inner ring's shoulder (OD ~19.3)
CLIP_OPEN = 15.0       # chord of the horseshoe's opening: it snaps over the 15.8 mm groove root (0.4 mm per tip)
CLIP_OPEN_DIR = (1.0, -1.0)   # opening toward the front-right diagonal (lifter frame): three of the four lands carry it
LAND_T = 1.0           # lands under the groove at the diagonals (the post's heads sit at the face-mids)
LAND_R = (6.3, 9.0)
LAND_HALF_DEG = 10.0   # each land +-10 deg about a diagonal: 1.3 mm from the heads at the lowest lift (0.6 over them)
COLLAR_R_OUT = 15.5
COLLAR_LIP_R = 12.3    # the collar's bottom lip (and the cap) over the outer race's faces (outer ring 11.85 .. 13)
COLLAR_LIP_H = 1.2
# outer-race cap (owner M-62tf9m): a C sector over the outer race behind the push link's swept sector, 2 x M2 into captive nuts
CAP_T = 2.0            # cap thickness (shop sleeve 3.0 x 2.1 x 2)
CAP_R_IN = 12.3        # over the outer race's top face (outer ring 11.85 .. 13)
CAP_PHI = 80.0         # the cap spans +-80 deg about +y: the push link (on the lifter, |x| 6.7 at y -5) sweeps +-94 deg about -y at
                       # yaw +-60 and comes within 1.5 of z 404 only there
CAP_SCREW_R = 16.8     # cap screws (and the collar's captive nuts) on r 16.8 (nut slot 1.3 off the bearing bore) at +-60 deg about +y
CAP_SCREW_PHI = 60.0
EAR_R = 3.4            # ear round each cap screw (nut 4.0 across flats + 1.3 walls)
CAP_SLEEVE_OD = 3.0
COLLAR_EAR_SLEEVE = 2.5    # sleeve in the collar ear from its top face to the nut (shop 3.0 x 2.1 x 2.5)
NUT_AF, NUT_T = 4.0, 1.6   # ISO 4032 M2
NUT_CLEAR = 0.15           # nut slot clearance per side
PRONG_X = (-12.9, -5.0)  # collar prongs (x); the slot runs over the arm pin's x drift + PIN_RUN_R
PRONG_HORN_Y = (22.8, 25.4)  # horn-side prong: 1.5 off the pitch case (y 21.3), THRUST to the arm (25.7)
PRONG_IDLER_T = 2.5    # idler-side prong thickness, THRUST from the idler arm
PRONG_WALL = 2.0       # prong material under the slot
PRONG_SIDE_WALL = 1.3  # idler prong: wall each side of its slot (x)
ARM_T = 4.7            # horn arm: sleeve 3.0 (M3x6) over the 1.95 deep pocket of the horn's centre screw head, head 1.65 in its pocket
ARM_T_IDLER = 4.2      # the idler arm's heads (stack 2.5 + head 1.65) stay 0.15 under its face
ARM_HUB_R = 10.5       # 7 + 2.25 + 1.25 (2 lines): the torso shells' neck opening sits 0.13 over the concept arm's hub
ARM_TIP_R = 4.8         # horn arm tip boss round the pressed pin (4.5 read p99 ratio 1.69-1.71 at the prong side push; 4.8 deepens the beam)
IDLER_BEAM_R = 7.6     # the idler arm's beam leaves its r 10.5 hub as the hull of an r 7.6 circle and its tip boss (r 3.4, 1.9 mm
IDLER_TIP_R = 3.4      # round the pressed pin): its lower edge stays 1.5 over the front power carrier's ledge (z 367.5) at the lowest
                       # lift (the r 10.5 / 4.5 hull came within 0.26 mm)
LINK_HALF = 6.7        # push link's x half width (between the head U's cheeks, THRUST each side)
LINK_EYE_R = 3.0
FORK_SLOT_HALF = 1.8   # the link's fork slot round the lifter tongue (THRUST)
FORK_SLOT_R = 3.5      # slot radius round the lifter pin (tongue boss + 0.5)
HEAD_U_X = (7.0, 10.5)     # head U cheeks (|x|): RUN outside the lifter's keyed sleeve, THRUST outside the link
HEAD_U_PIN_R = 4.5         # cheek boss round the cross pin and the crank pin
HEAD_U_BAR_Z = (419.3, 421.8)  # top bar: RUN over the column's top (r 3.8 about the cross pin), 1.5 under the ROCK4D
HEAD_U_FRONT_Y = -10.0     # the cheeks' flat front face: the head carrier's seat (its pads SEAT in front of it)
HEAD_U_BACK_Y = 8.3        # the top bar's rear face (the fan bridge plate starts at y 8.6)
# The head carrier's seat (head_unit.py): a lug on each cheek's outer face, flush with the front face, holding a pressed 304 sleeve
# (shop 4.5 x 3.1 x 3.0) for an ISO 7380-1 M3 from behind into the carrier pad's brass M3 x 4 insert. The lug ends 3.0 behind the
# front face (y -7.0), 0.5 in front of the crank pin's bore (y -6.5), so the pin still presses in along x; its top is the bar's top.
SEAT_X = 13.0              # |x| of the seat screws: the head (dk 5.7) clears the cheek's outer face (10.5) by 0.35
SEAT_Z = 417.8             # the lug's top on the bar's top (421.8) with SEAT_LUG_R
SEAT_LUG_R = 4.0           # sleeve 2.25 + 1.75 wall
SEAT_SLEEVE = (4.5, 3.1, 3.0)   # shop M3 sleeve (od, id, length): the lug's depth along y

# ---------------------------------------------------------------------------------------------- mounts
ANCHOR = json.loads((HERE / "neck_anchor.json").read_text())   # the chassis pad the torso builder fuses on (one source)
PAD_FACE_Y = float(ANCHOR["face_y_mm"])   # its rear face: the mounts' rear plates sit SEAT behind it
REAR_PLATE_T = 3.0     # the rear plates (pitch arm H, yaw flange) on the pad: the anchor sleeve (3.0) runs pad face -> head
MOUNT_PAD_R = 3.25     # boss round an M2 case screw on a mount plate (sleeve 1.75 + 1.5 wall; the case's middle band ~3.5 off)
PITCH_H_X = (-41.5, 5.5)   # horn-side arm of the pitch mount (x), over the case (and 1 mm past its bosses) on to the pad
PITCH_H_Z = (343.5, 366.0) # it stays RUN under the pitch arm's hub (367.5) and over the pad's root chamfer (343)
PITCH_I_X = (-41.5, -11.1)
PITCH_I_Z = (342.3, 347.9) # idler strip: over the front carrier's tab (342.0), 0.15 under the case's idler-side band (sx 4.45)
PITCH_I_X_LOW = -21.8      # left of the front carrier the strip reaches down to PITCH_I_Z_LOW (the press spacer's face)
PITCH_I_Z_LOW = 340.3
IDLER_SLEEVE_OD = 3.0      # the case's idler-side holes sit 2.95 off its band: a 3.0 sleeve leaves 1.15 of wall
PITCH_I_Y0 = -12.6         # its front face: STATIC behind the front power carrier (y -12.9)
PITCH_BAR_X = (-12.9, -11.1)  # the bar between the cases: STATIC to the pitch case, RUN to the yaw idler (x -9.6)
PITCH_BAR_Z = (342.3, 361.5)  # under the power supervisor's H4 nut (362.0)
YAW_BAR_X = (35.4, 38.2)   # the yaw mount's bar: 0.2 inside the shoulder STS3250's screw heads (x 38.4)
YAW_TOP_SLEEVE = 4.0       # top arm: a 4.0 sleeve from the rim face, its end flush with the arm's upper face (shells at z 389.3)
YAW_TOP_X0 = 24.0
YAW_BOT_X0 = 30.1          # bottom arm starts 0.15 past the case's idler-side band (servo x 4.45)
YAW_BOT_Z0 = 347.6         # SEAT over the chassis deck (347.5)
YAW_FLANGE_X0 = 19.0
YAW_FLANGE_Z1 = None       # the flange runs up into the top arm (a closed box with the bar: 3.8 mm at the 40 % yaw stall as an L)
ANCHOR_SITES = [tuple(map(float, q)) for q in ANCHOR["sites_xz_mm"]]   # (x, z) of the pad's M3 inserts: 2 pitch, 2 yaw mount
YAW_IDLER_CLEAR_R = 9.6 + RUN    # cylinder about the yaw axis the chassis keeps clear of the yaw idler disc

PRINT_UP = {"neck_post": (0, 0, 1), "neck_lifter": (0, 0, 1), "neck_collar_lift": (0, 0, -1), "neck_lifter_clip": (0, 0, 1),
            "neck_collar_cap": (0, 0, 1),
            "neck_pitch_arm_horn": (0, 1, 0), "neck_pitch_arm_idler": (0, -1, 0), "neck_push_link": (1, 0, 0),
            "neck_head_u": (0, 0, -1), "neck_yaw_mount": (-1, 0, 0), "neck_pitch_mount": (0, 0, 1)}


# ---------------------------------------------------------------------------------------------- 2D / 3D helpers
def _b():
    import build123d as bd
    return bd


def circle(u, v, r):
    bd = _b()
    return (bd.Pos(u, v) * bd.Circle(r)).faces()[0]


def rect(u0, u1, v0, v1):
    bd = _b()
    return (bd.Pos(0.5 * (u0 + u1), 0.5 * (v0 + v1)) * bd.Rectangle(abs(u1 - u0), abs(v1 - v0))).faces()[0]


def poly(*pts):
    bd = _b()
    return bd.Polygon(*pts, align=None).faces()[0]


def union2d(*fs):
    """One face: the union of planar faces in the sketch plane (BuildSketch fuses and merges them)."""
    bd = _b()
    with bd.BuildSketch() as sk:
        for f in fs:
            bd.add(f)
    faces = sk.sketch.faces()
    if len(faces) != 1:
        raise ValueError(f"union2d: {len(faces)} faces (pieces do not touch)")
    return faces[0]


def hull2(c1, r1, c2, r2):
    """The convex hull of two circles (a stadium, radii may differ): a face."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = c2 - c1; L = float(np.linalg.norm(d)); u = d / L; n = np.array([-u[1], u[0]])
    ph = math.acos((r1 - r2) / L)
    pts = []
    for s in (1, -1):
        w = u * math.cos(ph) + s * n * math.sin(ph)
        pts.append((tuple(c1 + r1 * w), tuple(c2 + r2 * w)))
    quad = poly(pts[0][0], pts[0][1], pts[1][1], pts[1][0])
    return union2d(circle(*c1, r1), circle(*c2, r2), quad)


def ext_x(f, x0, x1):
    return K._common().extrude_xy_to_x(f, x0, x1)


def ext_y(f, y0, y1):
    return K.extrude_y(f, y0, y1)


def ext_z(f, z0, z1):
    return K.extrude_z(f, z0, z1)


def fuse(a, *bs):
    return K.unify(K.largest(K.boolean("fuse", a, list(bs))))


def cut(a, *bs):
    return K.largest(K.boolean("cut", a, list(bs)))


def box(x0, x1, y0, y1, z0, z1):
    return K.box(x0, x1, y0, y1, z0, z1)


def bore(p0, p1, r, up, top=TEAR_TOP, over=1.0):
    """A bore of radius r from p0 to p1 (+ `over` past both ends): round when it runs along the print's up, else a flat-topped
    teardrop whose roof points to `up` (r + top from the axis)."""
    bd = _b()
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a); a, b = a - over * d, b + over * d
    up = np.asarray(up, float)
    if abs(float(up @ d)) > 0.7:
        return K.cyl(a, b, r)
    u = up - (up @ d) * d; u /= np.linalg.norm(u)
    f = K.teardrop(0.0, 0.0, r, up=(0.0, 1.0), top=r + top, tip_r=0.0)
    pl = bd.Plane(origin=tuple(map(float, a)), x_dir=tuple(map(float, np.cross(u, d))), z_dir=tuple(map(float, d)))
    return K.extrude_z(f, 0.0, float(np.linalg.norm(b - a))).moved(pl.location)


def slot_x(xa, xb, z, y0, y1, r, up):
    """A slot along x (centres xa .. xb at height z) through y0 .. y1, radius r, its roof a flat teardrop toward up (+-z)."""
    s = up[2]
    pts = [(xa, z), (xb, z)]
    a = bore((xa, y0, z), (xa, y1, z), r, up, over=0.5)
    b = bore((xb, y0, z), (xb, y1, z), r, up, over=0.5)
    h = r + TEAR_TOP
    mid = box(xa, xb, y0 - 0.5, y1 + 0.5, z - r if s > 0 else z - h, z + h if s > 0 else z + r)
    return fuse(a, b, mid)


def bed_chamfer(p, into, r, c=BED_CHAMFER):
    """Cutter of a 45 deg chamfer c on a round bore's entry (radius r) in the bed face at p; `into` points into the part."""
    return K.revolved(np.asarray(p, float), into, [(0.0, -1.0), (r + c + 1.0, -1.0), (r, c), (0.0, c)])


def sector(cx, cy, r0, r1, phi0, phi1, n=24):
    """Annular sector face in (x, y) about (cx, cy) from r0 to r1, angles phi (deg) measured from +y toward +x."""
    ph = np.radians(np.linspace(phi0, phi1, n))
    outer = [(cx + r1 * math.sin(p), cy + r1 * math.cos(p)) for p in ph]
    inner = [(cx + r0 * math.sin(p), cy + r0 * math.cos(p)) for p in ph[::-1]]
    import build123d as bd
    w0 = bd.Wire([bd.ThreePointArc(bd.Vector(*outer[0], 0), bd.Vector(*outer[n // 2], 0), bd.Vector(*outer[-1], 0)),
                  bd.Line(bd.Vector(*outer[-1], 0), bd.Vector(*inner[0], 0)),
                  bd.ThreePointArc(bd.Vector(*inner[0], 0), bd.Vector(*inner[n // 2], 0), bd.Vector(*inner[-1], 0)),
                  bd.Line(bd.Vector(*inner[-1], 0), bd.Vector(*outer[0], 0))])
    return bd.Face(w0)


def near_sleeves(sleeves, tol=0.2, ends=1.0):
    """where(p) for round_all: True on the bore of a pressed sleeve (its radius within tol, along it +- ends)."""
    rows = []
    for a, b, od, _ in sleeves:
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a)); rows.append((a, (b - a) / L, L, od / 2))

    def f(p):
        p = np.asarray(p, float)
        for a, d, L, r in rows:
            t = float((p - a) @ d)
            if -ends <= t <= L + ends and abs(float(np.linalg.norm(p - a - t * d)) - r) < tol:
                return True
        return False
    return f


def round_lines(sol, r, lines, what, axis=2):
    """Pre-pass: the edges running along `axis` whose midpoints lie on one of `lines` [(u, v)] (the other two coordinates, in
    order) rounded r: plan corners of a bed outline, which a 0.4 round leaves reading as square."""
    o = [i for i in range(3) if i != axis]

    def where(p):
        return any(abs(p[o[0]] - u) < 0.05 and abs(p[o[1]] - v) < 0.05 for u, v in lines)
    out, _ = round_all(sol, r, R_CCV, where=where, what=f"{what} (plan corners r {r})", chamfer=None)
    return out


def finish(sol, what, sleeves=(), up=None, bed=None, keep=None, r_ccv=R_CCV):
    """The edges the cuts left sharp (pocket rims, slot walls on a hub, bore entries) rounded like the rest, except a pressed sleeve's
    bore, the bed face's edges (the first layers; bed-face bore entries are chamfered) and `keep(p)`."""
    on_sl = near_sleeves(sleeves)
    u = None if up is None else np.asarray(up, float)

    def where(p):
        if on_sl(p) or (keep is not None and keep(p)):
            return False
        if u is not None and bed is not None and float(np.asarray(p, float) @ u) - bed < 0.6:
            return False
        return True
    out, _ = round_all(sol, R_CVX, r_ccv, where=where, what=f"{what} (after cuts)")
    return out


# ---------------------------------------------------------------------------------------------- edge rounding
def _fork_ok(fn):
    """Run fn() in a forked child first (an OCC fillet can crash the process); True when it came back clean."""
    sys.stdout.flush(); sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        try:
            ok = fn() is not None
        except Exception:
            ok = False
        os._exit(0 if ok else 1)
    _, st = os.waitpid(pid, 0)
    return os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0


def round_all(sol, r_cvx=R_CVX, r_ccv=R_CCV, where=None, what="part", chamfer=0.3):
    """Every sharp edge (kit sharp_edges: faces meeting at more than 20 deg) filleted, convex r_cvx / concave r_ccv: all in one
    OCC call when it builds, else the largest set found greedily; the rest is retried at half and a quarter of the radius. A
    fillet counts only when OCC returns a valid solid whose volume moves less than 2 % (OCC can return a 'valid' solid with a
    nonsense volume). What no fillet takes gets a 45 deg chamfer (`chamfer`, then half of it; 0 / None: none). Returns (solid, edges
    left sharp)."""
    cur = sol
    v0 = abs(sol.volume)

    def make(items):
        sh = K.fillet_edges(cur, items)
        if sh is None or not sh.is_valid or abs(sh.volume - cur.volume) > 0.02 * v0 or len(sh.solids()) != 1:
            return None
        return sh
    for scale in (1.0, 0.5, 0.25, 0.12):
        es = K.sharp_edges(cur, where=where)
        if not es:
            break
        items = [(e, (r_cvx if cv else r_ccv) * scale) for e, cv in es]
        if _fork_ok(lambda: make(items)):
            nxt = make(items)
            if nxt is not None:
                cur = nxt
                continue
        keep = []
        for k in range(0, len(items), 8):
            chunk = items[k:k + 8]
            if _fork_ok(lambda: make(keep + chunk)):
                keep += chunk
                continue
            for it in chunk:
                if _fork_ok(lambda: make(keep + [it])):
                    keep.append(it)
        if keep:
            nxt = make(keep)
            cur = nxt if nxt is not None else cur
        print(f"{what}: rounds x{scale}: {len(keep)} of {len(items)} edges", flush=True)
    left = K.sharp_edges(cur, where=where)
    if left and chamfer:                 # what no fillet takes (edges meeting at a mixed convex / concave vertex): a 45 deg chamfer,
        def make_c(items):               # which the edges check reads as a bevel, not as a sharp edge
            sh = _chamfer_edges(cur, items)
            if sh is None or not sh.is_valid or abs(sh.volume - cur.volume) > 0.02 * v0 or len(sh.solids()) != 1:
                return None
            return sh
        for d in (chamfer, 0.5 * chamfer):
            es = K.sharp_edges(cur, where=where)
            if not es:
                break
            keep = []
            for e, _ in es:
                if _fork_ok(lambda: make_c(keep + [(e, d)])):
                    keep.append((e, d))
            if keep:
                nxt = make_c(keep)
                cur = nxt if nxt is not None else cur
            print(f"{what}: chamfers {d:g}: {len(keep)} of {len(es)} edges", flush=True)
        left = K.sharp_edges(cur, where=where)
    print(f"{what}: {len(left)} sharp edges left, volume {sol.volume:.1f} -> {cur.volume:.1f} mm3", flush=True)
    return cur, left


def round_each(sol, r_cvx=R_CVX, r_ccv=R_CCV, where=None, what="part", chamfer=0.3):
    """round_all for large parts (the head carrier: ~500 sharp edges): every accepted chunk of 8 (else each edge of a refused chunk)
    is applied at once and the sharp edges are listed again, so each OCC call fillets a few edges on the current solid instead of
    the whole accepted set again; edges are tracked by their midpoints. Same radii, scales and chamfer fallback. Returns (solid, left)."""
    cur = sol
    v0 = abs(sol.volume)

    def ok(sh):
        return sh is not None and sh.is_valid and abs(sh.volume - cur.volume) <= 0.02 * v0 and len(sh.solids()) == 1

    def key(e):
        return tuple(np.round(K.edge_mid(e), 2))
    steps = [("fillet", sc) for sc in (1.0, 0.5, 0.25, 0.12)] + ([("chamfer", chamfer), ("chamfer", 0.5 * chamfer)] if chamfer else [])
    for kind, sc in steps:
        tried, n_ok = set(), 0
        while True:
            cand = [(e, cv) for e, cv in K.sharp_edges(cur, where=where) if key(e) not in tried]
            if not cand:
                break
            chunk = cand[:8]
            for e, _ in chunk:
                tried.add(key(e))

            def make(items):
                if kind == "fillet":
                    return K.fillet_edges(cur, [(e, (r_cvx if cv else r_ccv) * sc) for e, cv in items])
                return _chamfer_edges(cur, [(e, sc) for e, _ in items])
            if _fork_ok(lambda: make(chunk) if ok(make(chunk)) else None):
                nxt = make(chunk)
                if ok(nxt):
                    cur, n_ok = nxt, n_ok + len(chunk)
                    continue
            for it in chunk:
                if _fork_ok(lambda: make([it]) if ok(make([it])) else None):
                    nxt = make([it])
                    if ok(nxt):
                        cur, n_ok = nxt, n_ok + 1
                        break           # the solid changed: list the sharp edges again (the rest of this chunk is marked tried
                                        # only by key, so it comes back as a candidate if it is still sharp)
            else:
                continue
            for e, _ in chunk:          # the chunk's other edges get another chance on the new solid
                tried.discard(key(e))
            tried.add(key(it[0]))
        print(f"{what}: {kind} x{sc:g}: {n_ok} edges", flush=True)
    left = K.sharp_edges(cur, where=where)
    print(f"{what}: {len(left)} sharp edges left, volume {sol.volume:.1f} -> {cur.volume:.1f} mm3", flush=True)
    return cur, left


def _chamfer_edges(sh, items):
    """One OCC chamfer call: items = [(edge, distance)] (equal distances, 45 deg). None when OCC cannot build it."""
    from build123d import Compound
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    mk = BRepFilletAPI_MakeChamfer(sh.wrapped)
    for e, d in items:
        mk.Add(float(d), e)
    mk.Build()
    if not mk.IsDone():
        return None
    out = K.largest(Compound(mk.Shape()))
    return out if out.is_valid else None


# ---------------------------------------------------------------------------------------------- hardware plans
def screw_plan(name, hole, stack, head="ISO 7380-1", owning_link="torso", depth=None, ref=None, terminal=None, group="", index=0):
    """Plan of one screw (screw_plan.screw_mesh / neck_parts._add_screw format): head on the clamped outer face `stack` out
    of the hole's opening along its axis; the shortest standard length reaching the reference engagement with the tip in the
    hole (screw_plan.choose_length)."""
    import screw_plan as SPL
    st = SPL.standards()
    thread = hole["thread"]
    h = st["head_types"][head][thread]
    pt = float(st["point_mm"])
    depth = float(hole["depth_mm"] if depth is None else depth)
    ref = float(hole["reference_engagement_mm"] if ref is None else ref)
    pick = SPL.choose_length(stack, depth, ref, [float(L) for L in h["lengths"]], pt)
    L = pick["length_mm"]
    nm = f"{name}_{thread}x{L:g}_{index}"
    return dict(name=nm, group=group, thread=thread, thread_label=thread, head_standard=head, head_dia_mm=h["dk"],
                head_height_mm=h["k"], countersunk=False, terminal_material=terminal or hole.get("terminal_material", "plastic"),
                opening=np.asarray(hole["opening"], float), axis_out=np.asarray(hole["axis_out"], float),
                stack_mm=round(float(stack), 3), hole_depth_mm=depth, reference_engagement_mm=ref, point_mm=pt,
                hole_id=f"{hole['hole_id']}:thread", owning_link=owning_link, head_gap_mm=0.0, **pick)


def sleeve_on(hole, stack, part, od=None):
    """Shop sleeve(s) on a screw's axis from the hole's seat (opening + seat offset) out to the head seat: (p_in, p_out, od, id)
    per piece; the head seat is the end of the last piece (recess under the part's face)."""
    s = SS.shop_sleeve(hole["thread"], stack, od)
    o, a = np.asarray(hole["opening"], float), np.asarray(hole["axis_out"], float)
    base = o + a * float(hole.get("seat_mm", 0.0))
    out = []
    for i in range(s["pieces"]):
        out.append((base + a * i * s["length"], base + a * (i + 1) * s["length"], s["od"], s["id"]))
    return s, out


# ---------------------------------------------------------------------------------------------- the parts
class Part:
    def __init__(self, name, solid, link, kind, sleeves=(), screws=(), envelope=(), notes="", nuts=()):
        self.name, self.solid, self.link, self.kind = name, solid, link, kind
        self.sleeves, self.screws, self.envelope, self.notes = list(sleeves), list(screws), list(envelope), notes
        self.nuts = list(nuts)          # (name, centre, axis, across flats, thickness, flat normal) of ISO 4032 nuts


def horn_holes(geo, servo, member):
    return [h for h in geo["holes"][servo] if h["member"] == member and not h.get("centre")]


def post(geo):
    ax, ay, zh = geo["ax"], geo["ay"], geo["z_h"]
    up = PRINT_UP["neck_post"]
    holes = horn_holes(geo, "yaw", "horn")
    stack = POST_STACK                                       # ISO 7380-1 M3x5: 5 - 0.5 - 2.5 (the column covers the centre pocket)
    hub_top = zh + stack
    hub = ext_z(circle(ax, ay, HUB_R), zh + SEAT, hub_top)
    # the column: one x extrusion of its side outline (a rectangle up to the cross pin under a half circle about it), so its top
    # is a cylinder about the pin; the vertical corners are rounded with the rest below
    col = ext_x(union2d(rect(ay - POST_HALF, ay + POST_HALF, hub_top - 0.5, geo["pitch_z"]), circle(ay, geo["pitch_z"], POST_HALF)),
                ax - POST_HALF, ax + POST_HALF)
    body = fuse(hub, col)
    body, _ = round_all(body, R_CVX, 0.3, what="neck_post")      # root rounds stay 0.3: the heads stand 0.35 off the column
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(holes):
        o = np.asarray(h["opening"], float)
        s, sl = sleeve_on(h, stack, "neck_post", HUB_SLEEVE_OD)
        sleeves += sl
        cuts.append(K.cyl(o - [0, 0, 1], o + [0, 0, stack + 1], s["od"] / 2))
        cuts.append(bed_chamfer(o + [0, 0, SEAT], (0, 0, 1), s["od"] / 2))
        screws.append(screw_plan("neck_post_horn", h, stack, owning_link="neck_yaw", group="neck_post_horn", index=i))
    cuts.append(K.cyl((ax, ay, zh - 1), (ax, ay, zh + HORN_POCKET_H), HORN_POCKET_R))
    cuts.append(bore((ax - POST_HALF, ay, geo["pitch_z"]), (ax + POST_HALF, ay, geo["pitch_z"]), PIN_RUN_R, up))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_post", sleeves, up, zh + SEAT, r_ccv=0.3)
    return Part("neck_post", sol, "neck_yaw", "yaw", sleeves, screws,
                notes=f"hub r {HUB_R} on the yaw horn, column {2 * POST_HALF} square to the cross pin z {geo['pitch_z']}")


def lifter(geo):
    """Keyed slider: the bearing seat with the shoulder over the inner race, the keyed sleeve and the push link's tongue; under the
    race a groove (root GROOVE_R) for the inner-race clip, on four lands at the diagonals between the post's horn screw heads."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_lifter"]
    b = geo["bearing"]
    pin_y, pin_z = geo["ear_y"], geo["pin_z0"]
    seat = ext_z(circle(ax, ay, b["d"] / 2), L0 + CLIP_RELIEF, L0 + b["B"] + 0.3)   # the groove's ceiling stands CLIP_RELIEF over the clip
    shoulder = ext_z(circle(ax, ay, SHOULDER_R), L0 + b["B"], L0 + b["B"] + SHOULDER_H)
    top = L0 + b["B"] + SHOULDER_H
    sl_face = K.fillet_2d(rect(ax - LIFTER_SLEEVE_HALF, ax + LIFTER_SLEEVE_HALF, ay - LIFTER_SLEEVE_HALF, ay + LIFTER_SLEEVE_HALF), 1.5)
    sleeve = ext_z(sl_face, top - 0.3, LIFTER_SLEEVE_TOP)
    tongue_f = union2d(circle(pin_y, pin_z, TONGUE_BOSS_R), rect(pin_y, ay - LIFTER_SLEEVE_HALF + 0.5, top - 0.8, LIFTER_SLEEVE_TOP))  # 0.4 over the seal
    tongue = ext_x(tongue_f, ax - TONGUE_HALF, ax + TONGUE_HALF)
    z_g = L0 - GROOVE_W
    root = ext_z(circle(ax, ay, GROOVE_R), z_g - LAND_T, L0 + 0.5)
    lips = [ext_z(sector(ax, ay, GROOVE_R - 0.4, LAND_R[1], d - LAND_HALF_DEG, d + LAND_HALF_DEG), z_g - LAND_T, z_g)
            for d in (45.0, 135.0, 225.0, 315.0)]
    pockets = [ext_z(sector(ax, ay, LAND_R[0] - 3.0, LAND_R[1] + 1.5, d + LAND_HALF_DEG, d + 90.0 - LAND_HALF_DEG), z_g - LAND_T - 1, z_g)
               for d in (45.0, 135.0, 225.0, 315.0)]        # round the post's horn screw heads (face-mids) under the groove
    body = cut(fuse(seat, shoulder, sleeve, tongue, root, *lips), *pockets)

    def keep(p):      # the seat and its edges (inner race), the groove's root wall and inside (the clip); the lands' rims round
        r = math.hypot(p[0] - ax, p[1] - ay)
        if abs(p[2] - (L0 + b["B"])) < 0.05 and abs(r - b["d"] / 2) < 0.05:
            return True
        if z_g - 0.05 <= p[2] <= L0 + CLIP_RELIEF + 0.05 and abs(r - GROOVE_R) < 0.1:
            return True
        if abs(p[2] - z_g) < 0.08 and r > GROOVE_R - 4.0:   # the groove floor's level (lands' tops under the clip, pocket ceilings):
            return True                                     # rounds there met at mixed vertices and left 0.005 mm slivers
        return z_g + 0.05 < p[2] <= L0 + CLIP_RELIEF + 0.05 and r > GROOVE_R - 0.05
    body, _ = round_all(body, R_CVX, R_CCV, where=lambda p: not keep(p), what="neck_lifter")
    key = K.fillet_2d(rect(ax - POST_HALF - SLIDE, ax + POST_HALF + SLIDE, ay - POST_HALF - SLIDE, ay + POST_HALF + SLIDE),
                      POST_CORNER_R + SLIDE)
    bed = z_g - LAND_T
    cuts = [ext_z(key, bed - 1, LIFTER_SLEEVE_TOP + 1),
            bore((ax - TONGUE_HALF, pin_y, pin_z), (ax + TONGUE_HALF, pin_y, pin_z), PIN_RUN_R, up)]
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_lifter", (), up, bed, keep=keep)
    return Part("neck_lifter", sol, "neck_lifter", "lift_yaw",
                notes=f"bearing seat d {b['d']} z {L0}..{L0 + b['B']}, clip groove r {GROOVE_R} z {z_g:.2f}..{L0}, lands at the diagonals, "
                      f"keyed sleeve to z {LIFTER_SLEEVE_TOP}, lifter pin ({pin_y}, {pin_z})")


def lifter_clip(geo):
    """The inner race's clip: a flat horseshoe in the lifter's groove under the race, its opening (CLIP_OPEN) snapped over the groove
    root; it holds the race against the chin-down pull (the race pushes it onto the lands)."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    ring = circle(ax, ay, CLIP_R_OUT).cut(circle(ax, ay, CLIP_R_IN))
    ring = max(ring.faces(), key=lambda q: q.area) if hasattr(ring, "faces") else ring
    d = np.asarray(CLIP_OPEN_DIR, float); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    c = np.array([ax, ay])
    w = CLIP_OPEN / 2
    gap = poly(*[tuple(q) for q in (c + 2.0 * d + w * n, c + 15.0 * d + w * n, c + 15.0 * d - w * n, c + 2.0 * d - w * n)])
    face = ring.cut(gap)
    face = max(face.faces(), key=lambda q: q.area) if hasattr(face, "faces") else face   # (fillet_2d rebuilds a C from its outer wire
    sol = ext_z(face, L0 - CLIP_T, L0)                                                     # as a disc: the tips are rounded in 3D)
    tips = [c + s_ * w * n + t * d for s_ in (1, -1) for t in (math.sqrt(CLIP_R_IN ** 2 - w ** 2), math.sqrt(CLIP_R_OUT ** 2 - w ** 2))]
    sol, _ = round_all(sol, 0.6, R_CCV, where=lambda p: any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.3 for q in tips),
                       what="neck_lifter_clip (tip corners)")
    sol = cut(sol, bed_chamfer((ax, ay, L0 - CLIP_T), (0, 0, 1), CLIP_R_IN, 0.3))
    sol = finish(sol, "neck_lifter_clip", (), PRINT_UP["neck_lifter_clip"], L0 - CLIP_T)
    return Part("neck_lifter_clip", sol, "neck_lifter", "lift_yaw",
                notes=f"horseshoe r {CLIP_R_IN}..{CLIP_R_OUT}, {CLIP_T} thick, z {L0 - CLIP_T}..{L0}, opening {CLIP_OPEN} toward {CLIP_OPEN_DIR}")


def bearing(geo):
    b = geo["bearing"]
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    # the envelope 0.02 inside both seats (the press fits are 0 in CAD; coincident cylinders read as overlap on meshes)
    ring = cut(ext_z(circle(ax, ay, b["D"] / 2 - 0.02), L0, L0 + b["B"]), ext_z(circle(ax, ay, b["d"] / 2 + 0.02), L0 - 1, L0 + b["B"] + 1))
    return Part("neck_lift_bearing", ring, "neck_lifter", "lift_yaw", notes="61803-2RS 17 x 26 x 5 envelope")


def cap_sites(geo):
    """(x, y) of the two cap screws (and the collar's captive nuts) and their outward radial unit vectors."""
    ax, ay = geo["ax"], geo["ay"]
    out = []
    for ph in (-CAP_SCREW_PHI, CAP_SCREW_PHI):
        u = np.array([math.sin(math.radians(ph)), math.cos(math.radians(ph))])
        out.append((np.array([ax, ay]) + CAP_SCREW_R * u, u))
    return out


def cap_outline(geo, r_in):
    """Plan outline of the cap (and the collar's ears): the sector r_in .. COLLAR_R_OUT over +-CAP_PHI with an ear round each screw."""
    ax, ay = geo["ax"], geo["ay"]
    f = sector(ax, ay, r_in, COLLAR_R_OUT, -CAP_PHI, CAP_PHI)
    ears = [circle(float(c[0]), float(c[1]), EAR_R) for c, _ in cap_sites(geo)]
    return K.fillet_2d(union2d(f, *ears), 1.0)


def collar(geo):
    """Y: the ring round the bearing's outer race (pressed in from above against the bottom lip) forks into the two prongs;
    each arm's pressed pin slides in its prong's x slot. Two ears behind carry the cap's captive M2 nuts (open slots, radial)
    under a pressed sleeve each."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_collar_lift"]
    b = geo["bearing"]
    z0, z1 = L0 - COLLAR_LIP_H, L0 + b["B"]
    ring = ext_z(circle(ax, ay, COLLAR_R_OUT), z0, z1)
    ears = [ext_z(circle(float(c[0]), float(c[1]), EAR_R), z0, z1) for c, _ in cap_sites(geo)]
    pz = geo["pitch_z_out"]
    zbot = pz - PIN_RUN_R - TEAR_TOP - PRONG_WALL
    yh0, yh1 = PRONG_HORN_Y
    yi0, yi1 = geo["idler_arm_y"][1] + THRUST, geo["idler_arm_y"][1] + THRUST + PRONG_IDLER_T
    xa, xb = geo["pin_x_range"]
    xia, xib = geo["pin_x_range_idler"]
    xi0, xi1 = xia - 0.05 - PIN_RUN_R - PRONG_SIDE_WALL, xib + 0.05 + PIN_RUN_R + PRONG_SIDE_WALL
    parts = [ring, *ears]
    corners = []
    for (ya, yb, x0, x1) in ((yh0, yh1, *PRONG_X), (yi0, yi1, xi0, xi1)):
        prong = ext_y(K.fillet_2d(rect(x0, x1, zbot, z1), 2.0), ya, yb)
        yr = ay + (1 if ya > ay else -1) * (math.sqrt(COLLAR_R_OUT ** 2 - max(x0 * x0, x1 * x1)) - 1.0)   # 1 mm inside the ring
        web = box(x0, x1, min(ya, yr), max(yb, yr), z0, z1)
        parts += [prong, web]
        corners += [(x, y) for x in (x0, x1) for y in (ya, yb)]
    body = fuse(*parts)
    body = round_lines(body, 1.2, corners, "neck_collar_lift")       # the prongs' plan corners (the bed outline, print up -z)
    body, _ = round_all(body, R_CVX, 1.2, what="neck_collar_lift")
    cuts = [ext_z(circle(ax, ay, b["D"] / 2), L0, z1 + 1), ext_z(circle(ax, ay, COLLAR_LIP_R), z0 - 1, z1 + 1),
            bed_chamfer((ax, ay, z1), (0, 0, -1), b["D"] / 2)]
    cuts.append(slot_x(xa - 0.05, xb + 0.05, pz, yh0, yh1, PIN_RUN_R, up))
    cuts.append(slot_x(xia - 0.05, xib + 0.05, pz, yi0, yi1, PIN_RUN_R, up))
    sleeves, nuts = [], []
    for k, (c, u) in enumerate(cap_sites(geo)):
        top = np.array([c[0], c[1], z1])
        a = np.array([0.0, 0.0, 1.0])
        s_ = SS.shop_sleeve("M2", COLLAR_EAR_SLEEVE, CAP_SLEEVE_OD)
        p_in = top - a * s_["length"]
        sleeves.append((p_in, top, s_["od"], s_["id"]))
        cuts.append(K.cyl(p_in - a * 0.01, top + a, s_["od"] / 2))
        cuts.append(bed_chamfer(top, (0, 0, -1), s_["od"] / 2))
        nz1 = p_in[2]; nz0 = nz1 - NUT_T                                # the nut under the sleeve
        n3 = np.array([u[0], u[1], 0.0]); t3 = np.array([-u[1], u[0], 0.0])
        w = NUT_AF / 2 + NUT_CLEAR
        slot = box(-w, w, -(NUT_AF / math.sqrt(3) + NUT_CLEAR), EAR_R + 4.0, nz0 - NUT_CLEAR, nz1 + NUT_CLEAR)     # local: x along t3, y along n3 (radial, outward)
        T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = t3, n3, a, [c[0], c[1], 0.0]
        cuts.append(K.transformed(slot, T))
        cuts.append(K.cyl((c[0], c[1], z0 - 1), (c[0], c[1], nz0), 1.1))  # the screw's tip below the nut
        nuts.append((f"neck_collar_cap_nut_M2_{k}", np.array([c[0], c[1], (nz0 + nz1) / 2]), a, NUT_AF, NUT_T, t3))
    sol = cut(body, *cuts)
    seat = lambda p: (abs(math.hypot(p[0] - ax, p[1] - ay) - b["D"] / 2) < 0.1 and L0 - 0.05 <= p[2] <= z1 + 0.05) or \
        (abs(p[2] - L0) < 0.05 and math.hypot(p[0] - ax, p[1] - ay) < b["D"] / 2 + 0.1)      # the outer race's seat and lip stay sharp
    sol = finish(sol, "neck_collar_lift", sleeves, up, -z1, keep=seat, r_ccv=1.2)
    return Part("neck_collar_lift", sol, "neck_lift", "lift", sleeves, (), nuts=nuts,
                notes=f"ring r {COLLAR_LIP_R}..{COLLAR_R_OUT} z {z0}..{z1}; prongs: horn x {PRONG_X[0]}..{PRONG_X[1]} y {yh0}..{yh1}, "
                      f"idler x {xi0:.2f}..{xi1:.2f} y {yi0:.2f}..{yi1:.2f}; slots x {xa - 0.05:.2f}..{xb + 0.05:.2f} / {xia - 0.05:.2f}..{xib + 0.05:.2f}; "
                      f"2 ears with captive M2 nuts at r {CAP_SCREW_R}, +-{CAP_SCREW_PHI} deg")


def collar_cap(geo):
    """The outer race's cap: a flat C over the race's top face and the collar's ears, +-CAP_PHI about +y (behind the push link's
    swept sector), 2 x ISO 7380-1 M2 through pressed sleeves into the collar's captive nuts."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_collar_cap"]
    z1 = L0 + geo["bearing"]["B"]
    body = ext_z(cap_outline(geo, CAP_R_IN), z1, z1 + CAP_T)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_collar_cap")
    cuts, sleeves, screws = [], [], []
    for k, (c, u) in enumerate(cap_sites(geo)):
        a = np.array([0.0, 0.0, 1.0])
        bot = np.array([c[0], c[1], z1])
        s_ = SS.shop_sleeve("M2", CAP_T, CAP_SLEEVE_OD)
        sleeves.append((bot, bot + a * s_["length"], s_["od"], s_["id"]))
        cuts.append(K.cyl(bot - a, bot + a * (CAP_T + 1), s_["od"] / 2))
        cuts.append(bed_chamfer(bot, (0, 0, 1), s_["od"] / 2))
        nut_top = z1 - COLLAR_EAR_SLEEVE
        hole = dict(hole_id=f"neck_collar_cap_nut_M2_{k}", thread="M2", opening=[c[0], c[1], nut_top], axis_out=[0.0, 0.0, 1.0],
                    depth_mm=NUT_T + (nut_top - NUT_T - (L0 - COLLAR_LIP_H)), reference_engagement_mm=NUT_T, terminal_material="steel nut",
                    seat_mm=0.0, member="nut")
        screws.append(screw_plan("neck_collar_cap", hole, COLLAR_EAR_SLEEVE + s_["length"] * s_["pieces"], owning_link="neck_lift",
                                 group="neck_collar_cap", index=k))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_collar_cap", sleeves, up, z1)
    return Part("neck_collar_cap", sol, "neck_lift", "lift", sleeves, screws,
                notes=f"C r {CAP_R_IN}..{COLLAR_R_OUT} +-{CAP_PHI} deg about +y, z {z1}..{z1 + CAP_T}, 2 x M2 at r {CAP_SCREW_R} +-{CAP_SCREW_PHI} deg")


def arm(geo, side):
    """Flat arm (kit I) from a hub on the pitch ST3215's horn / idler to a tip boss with the pressed dowel. The idler arm's pin sits
    further out (prong_x_idler, owner M-cntx7v): it turns free on the idler and follows the collar (its own driven joint)."""
    up = PRINT_UP[f"neck_pitch_arm_{side}"]
    xp, zp = geo["pitch_x"], geo["pitch_z_out"]
    member = "horn" if side == "horn" else "idler"
    holes = horn_holes(geo, "pitch", member)
    face = geo["pitch_horn_y"] if side == "horn" else geo["pitch_idler_y"]
    sgn = 1.0 if side == "horn" else -1.0
    y_in = face + sgn * SEAT
    y_out = y_in + sgn * (ARM_T if side == "horn" else ARM_T_IDLER)
    x_pin = geo["prong_x"] if side == "horn" else geo["prong_x_idler"]
    outline = hull2((xp, zp), ARM_HUB_R, (x_pin, zp), ARM_TIP_R) if side == "horn" else \
        union2d(circle(xp, zp, ARM_HUB_R), hull2((xp, zp), IDLER_BEAM_R, (x_pin, zp), IDLER_TIP_R))
    body = ext_y(outline, y_in, y_out)
    body, _ = round_all(body, R_CVX, R_CCV, what=f"neck_pitch_arm_{side}")
    stack = 3.0 if side == "horn" else 2.5                       # horn M3x6 (6 - 0.5 - 2.5; a 2.0 stack left 0.05 mm over the centre
                                                                 # pocket); idler M3x5, 2.0 of its 2.2 (a 2.0 stack ran 0.3 past it)
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(holes):
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        s, sl = sleeve_on(h, stack, f"neck_pitch_arm_{side}", HUB_SLEEVE_OD)
        sleeves += sl
        cuts.append(K.cyl(o - a, o + a * (stack + 0.01), s["od"] / 2))
        cuts.append(bed_chamfer(o + a * SEAT, a, s["od"] / 2))
        # head + press-tip pocket, run out radially past the hub's edge (a round pocket met the edge at a shallow angle: 0.05 mm wedges)
        rad = np.array([o[0] - xp, o[2] - zp]); rad = rad / max(np.linalg.norm(rad), 1e-9)
        slot = hull2((o[0], o[2]), PRESS_TIP_R, (o[0] + 6.0 * rad[0], o[2] + 6.0 * rad[1]), PRESS_TIP_R) \
            if side == "horn" or rad[0] < 0.9 else circle(o[0], o[2], PRESS_TIP_R)    # toward the idler arm's narrow beam: no run-out
        y_a = o[1] + a[1] * s["length"] * s["pieces"]
        cuts.append(ext_y(slot, y_a, y_a + a[1] * (max(ARM_T, ARM_T_IDLER) + SEAT + 1.0)))
        screws.append(screw_plan(f"neck_pitch_arm_{side}", h, s["length"] * s["pieces"],
                                 owning_link="neck_pitch_arms" if side == "horn" else "neck_pitch_arm_idler",
                                 group=f"neck_pitch_arm_{side}", index=i))
    c = np.array([xp, face, zp])
    a = np.array([0.0, sgn, 0.0])
    if side == "horn":
        cuts.append(K.cyl(c - a, c + a * HORN_POCKET_H, HORN_POCKET_R))
    else:                                                        # the case's static centre nub: NUB_CLEAR over its top
        nub = next(h for h in geo["holes"]["pitch"] if h["member"] == "idler" and h.get("centre"))
        depth = abs(float(nub["opening"][1]) - face) + NUB_CLEAR
        cuts.append(K.cyl(c - a, c + a * depth, NUB_POCKET_R))
    cuts.append(K.cyl((x_pin, y_in - sgn, zp), (x_pin, y_out + sgn, zp), PIN_PRESS_R))   # through (the idler arm's ran y_in-1..y_out+1:
                                                                                         # a closed 13.5 mm3 void under a 0.5 mm skin)
    cuts.append(bed_chamfer((x_pin, y_in, zp), a, PIN_PRESS_R))
    sol = cut(body, *cuts)
    sol = finish(sol, f"neck_pitch_arm_{side}", sleeves, up, float(np.asarray(up, float) @ [0.0, y_in, 0.0]))
    return Part(f"neck_pitch_arm_{side}", sol, "neck_pitch_arms" if side == "horn" else "neck_pitch_arm_idler", "fork" if side == "horn" else "fork_idler",
                sleeves, screws, notes=f"y {min(y_in, y_out):.2f}..{max(y_in, y_out):.2f}, hub r {ARM_HUB_R}, pin at x {x_pin}")


def push_link(geo):
    ax = geo["ax"]
    py, pz, cy, cz = geo["ear_y"], geo["pin_z0"], geo["crank_y0"], geo["pitch_z"]
    up = PRINT_UP["neck_push_link"]
    outline = hull2((py, pz), LINK_EYE_R, (cy, cz), LINK_EYE_R)
    body = ext_x(outline, ax - LINK_HALF, ax + LINK_HALF)
    slot = ext_x(union2d(circle(py, pz, FORK_SLOT_R), rect(py - FORK_SLOT_R, py + FORK_SLOT_R, pz - 10, pz)),
                 ax - FORK_SLOT_HALF, ax + FORK_SLOT_HALF)
    body = cut(body, slot)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_push_link")
    cuts = [bore((ax - LINK_HALF, cy, cz), (ax + LINK_HALF, cy, cz), PIN_RUN_R, up),
            bore((ax - LINK_HALF, py, pz), (ax + LINK_HALF, py, pz), PIN_PRESS_R, up)]
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_push_link", (), up, ax - LINK_HALF)
    return Part("neck_push_link", sol, "neck_push_link", "link",
                notes=f"eyes ({py}, {pz}) and ({cy}, {cz}), {2 * LINK_HALF} wide, fork slot {2 * FORK_SLOT_HALF}")


def head_u(geo):
    ax, ay, pz = geo["ax"], geo["ay"], geo["pitch_z"]
    cy = geo["crank_y0"]
    up = PRINT_UP["neck_head_u"]
    zb0, zb1 = HEAD_U_BAR_Z
    prof = union2d(hull2((ay, pz), HEAD_U_PIN_R, (cy, pz), HEAD_U_PIN_R),
                   rect(HEAD_U_FRONT_Y, HEAD_U_BACK_Y, pz, zb1),
                   rect(HEAD_U_FRONT_Y, cy, pz - HEAD_U_PIN_R, zb1))
    prof = K.fillet_2d(prof, 1.5)
    xi, xo = HEAD_U_X
    # one extrusion of the cheek outline across the U, the gap between the cheeks cut out under the bar (its two inner
    # corners rounded in the cutter's profile), so cheeks and bar share one outline
    body = ext_x(prof, ax - xo, ax + xo)
    gap = ext_x(rect(HEAD_U_FRONT_Y - 5, HEAD_U_BACK_Y + 5, pz - 20, zb0), ax - xi, ax + xi)
    body = cut(body, gap)
    # the carrier seat: a lug on each cheek's outer face (a boss round the sleeve joined to the cheek over its own height),
    # flush with the cheeks' front face and the bar's top (the bed)
    so, si, sl = SEAT_SLEEVE
    y0, y1 = HEAD_U_FRONT_Y, HEAD_U_FRONT_Y + sl
    lugs = []
    for s in (-1.0, 1.0):
        xc, xr = ax + s * SEAT_X, ax + s * (xo - 1.0)
        lugs.append(ext_y(union2d(circle(xc, SEAT_Z, SEAT_LUG_R),
                                  rect(min(xc, xr), max(xc, xr), SEAT_Z - SEAT_LUG_R, SEAT_Z + SEAT_LUG_R)), y0, y1))
    body = fuse(body, *lugs)
    # the r 1.5 rounds stay off the lugs' junction with the cheek: there they left 0.003 mm2 faces that OCC tessellates open (the
    # checks' press / gaps could not read the STEP)
    body, _ = round_all(body, 1.5, R_CCV, where=lambda p: abs(abs(p[0] - ax) - xo) < 0.05
                        and not (p[1] < y1 + 0.5 and p[2] > SEAT_Z - SEAT_LUG_R - 0.5),
                        what="neck_head_u (cheek outer faces r 1.5: the bar's bed corners)")
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_head_u")
    sleeves = []
    cuts = [bore((ax - xo, ay, pz), (ax + xo, ay, pz), PIN_PRESS_R, up),
            bore((ax - xo, cy, pz), (ax + xo, cy, pz), PIN_PRESS_R, up)]
    for s in (-1.0, 1.0):
        xc = ax + s * SEAT_X
        cuts.append(bore((xc, y0, SEAT_Z), (xc, y1, SEAT_Z), so / 2, up))
        sleeves.append(((xc, y0, SEAT_Z), (xc, y1, SEAT_Z), so, si))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_head_u", sleeves, up, -zb1)
    return Part("neck_head_u", sol, "head", "head", sleeves,
                notes=f"cheeks |x| {xi}..{xo}, cross pin ({ay}, {pz}), crank pin ({cy}, {pz}), front face y {HEAD_U_FRONT_Y}; carrier seat "
                      f"lugs at x +-{SEAT_X}, z {SEAT_Z}, sleeves {so} x {si} x {sl} (y {y0} .. {y1})")


def _case_pads(geo, servo, labels, plate_face, sgn_out, part, up, stack_of, group="case", od=None):
    """Bosses (MOUNT_PAD_R) on the mount plate down to CLAMP off the case face at each hole, the sleeve bores, sleeves and screws.
    plate_face: the plate's inner face coordinate along the hole axis."""
    pads, cuts, sleeves, screws = [], [], [], []
    for i, lab in enumerate(labels):
        h = next(q for q in geo["holes"][servo] if q["hole_id"] == lab)
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        seat = o + a * h["seat_mm"]
        if _along(plate_face, seat, a) > CLAMP + 0.05:               # the plate stands off the face here: a boss down to it
            pads.append(K.cyl(seat + a * CLAMP, seat + a * (_along(plate_face, seat, a) + 0.5), MOUNT_PAD_R))
        s, sl = sleeve_on(h, stack_of(h), part, od)
        sleeves += sl
        L = s["length"] * s["pieces"]
        end = seat + a * L                                             # the head seats on the sleeve's end
        cuts.append(bore(seat - a * 0.5, end, s["od"] / 2, up, over=0.0))
        cuts.append(bore(end, end + a * 8.0, PRESS_TIP_R, up, over=0.0))   # head and press-tip pocket out of the plate
        screws.append(screw_plan(f"{part}_{group}", h, L + float(h["seat_mm"]), owning_link="torso", group=f"{part}_{group}", index=i))
    return pads, cuts, sleeves, screws


def _along(plane, p, a):
    """Distance along unit a from point p to the plane {x . a_axis = plane} (a is axis-aligned)."""
    k = int(np.argmax(np.abs(a)))
    return (plane - p[k]) * np.sign(a[k])


def anchor_holes(geo, xs):
    """The pad's insert holes at the given x (ANCHOR_SITES): opening on the pad face, axis +y (head side)."""
    out = []
    for x, z in ANCHOR_SITES:
        if x in xs:
            out.append(dict(hole_id=f"neck_anchor_insert_{ANCHOR_SITES.index((x, z))}", thread="M3", opening=[x, PAD_FACE_Y, z],
                            axis_out=[0.0, 1.0, 0.0], depth_mm=6.0, reference_engagement_mm=3.0, terminal_material="brass",
                            seat_mm=0.0, member="pad"))
    return out


def _anchor(geo, xs, part, up):
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(anchor_holes(geo, xs)):
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        s, sl = sleeve_on(h, REAR_PLATE_T, part)
        sleeves += sl
        cuts.append(bore(o - a * 0.5, o + a * (REAR_PLATE_T + SEAT + 1.0), s["od"] / 2, up, over=0.0))
        screws.append(screw_plan(f"{part}_anchor", h, s["length"] * s["pieces"], owning_link="torso", group=f"{part}_anchor", index=i))
    return cuts, sleeves, screws


def pitch_mount(geo):
    up = PRINT_UP["neck_pitch_mount"]
    y_h0 = PAD_FACE_Y + SEAT
    y_h1 = y_h0 + REAR_PLATE_T - SEAT
    H = ext_y(K.fillet_2d(rect(*PITCH_H_X, *PITCH_H_Z), 2.0), y_h0, y_h1)
    # its underside rises 1.2 mm from the rear face to the pad face (67 deg from vertical, inside PAHT-CF's 70): the 47 mm flat
    # ceiling 3.2 mm over the bed needed a 52 mm bridge; this way the press-tip pockets on the rear face keep 1.3 mm under them
    slope = ext_x(poly((y_h1, PITCH_H_Z[0]), (y_h1, PITCH_H_Z[1] + 1.0), (y_h0, PITCH_H_Z[1] + 1.0), (y_h0, PITCH_H_Z[0] + 1.2)),
                  PITCH_H_X[0] - 1.0, PITCH_H_X[1] + 1.0)
    H = K.largest(K.boolean("common", H, [slope]))
    hole_i = next(q for q in geo["holes"]["pitch"] if q["hole_id"] == geo["pitch_idler_hole"])
    face_i = float(np.asarray(hole_i["opening"])[1] + np.asarray(hole_i["axis_out"])[1] * hole_i["seat_mm"])
    y_i1 = face_i - SEAT
    I = ext_y(K.fillet_2d(union2d(rect(PITCH_I_X[0], PITCH_I_X[1] + 2.0, *PITCH_I_Z),       # 2 mm past the bar: no corner round at it
                                  rect(PITCH_I_X[0], PITCH_I_X_LOW, PITCH_I_Z_LOW, PITCH_I_Z[1])), 1.5,
                          skip_xy=[(PITCH_I_X[0], PITCH_I_Z_LOW), (PITCH_I_X_LOW, PITCH_I_Z_LOW)]),   # square to the bed: its plan
                                                                                                         # corners round (round_lines)
              PITCH_I_Y0, y_i1)
    I = round_lines(I, 0.9, [(x, y) for x in (PITCH_I_X[0], PITCH_I_X_LOW) for y in (PITCH_I_Y0, y_i1)], "neck_pitch_mount strip")
    bar = box(*PITCH_BAR_X, PITCH_I_Y0, y_h0 + 1.0, *PITCH_BAR_Z)        # into the H plate 1 mm (its sloped underside stays whole)
    env = [grown((PITCH_H_X[0], y_h0, PITCH_H_Z[0]), (PITCH_H_X[1], y_h1, PITCH_H_Z[1]), keep_y0=PAD_FACE_Y + 0.02),
           grown((PITCH_I_X[0], PITCH_I_Y0, PITCH_I_Z[0]), (PITCH_I_X[1] + 2.0, y_i1, PITCH_I_Z[1])),
           grown((PITCH_I_X[0], PITCH_I_Y0, PITCH_I_Z_LOW), (PITCH_I_X_LOW, y_i1, PITCH_I_Z[1])),
           grown((PITCH_BAR_X[0], PITCH_I_Y0, PITCH_BAR_Z[0]), (PITCH_BAR_X[1], y_h1, PITCH_BAR_Z[1]))]
    pads_h, cuts_h, sl_h, sc_h = _case_pads(geo, "pitch", geo["pitch_horn_holes"], y_h0, 1, "neck_pitch_mount", up,
                                            lambda h: _along(y_h1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_horn")
    pads_i, cuts_i, sl_i, sc_i = _case_pads(geo, "pitch", [geo["pitch_idler_hole"]], y_i1, -1, "neck_pitch_mount", up,
                                            lambda h: _along(PITCH_I_Y0, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_idler", od=IDLER_SLEEVE_OD)
    body = fuse(H, I, bar, *pads_h, *pads_i)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_pitch_mount")
    ca, sa, sca = _anchor(geo, [x for x, _ in ANCHOR_SITES[:2]], "neck_pitch_mount", up)
    sol = cut(body, *cuts_h, *cuts_i, *ca)
    sol = finish(sol, "neck_pitch_mount", sl_h + sl_i + sa, up, PITCH_I_Z_LOW)
    return Part("neck_pitch_mount", sol, "torso", "static", sl_h + sl_i + sa, sc_h + sc_i + sca, env,
                notes="U: horn-side arm on the case's +y face and over the chassis pad, idler strip on the -y face, bar between the servos")


def yaw_mount(geo):
    up = PRINT_UP["neck_yaw_mount"]
    case = geo["yaw_case_box"]
    y0, y1 = case[0][1] - STATIC, case[1][1] + STATIC
    top_h = next(q for q in geo["holes"]["yaw"] if q["hole_id"] == geo["yaw_top_holes"][0])
    top_face = float(np.asarray(top_h["opening"])[2] + np.asarray(top_h["axis_out"])[2] * top_h["seat_mm"])
    bot_h = next(q for q in geo["holes"]["yaw"] if q["hole_id"] == geo["yaw_bottom_holes"][0])
    bot_face = float(np.asarray(bot_h["opening"])[2] + np.asarray(bot_h["axis_out"])[2] * bot_h["seat_mm"])
    band_top = geo["yaw_top_band_z"]
    YAW_TOP_Z1 = top_face + YAW_TOP_SLEEVE
    top_z0 = band_top + STATIC
    ty0 = min(y0, min(float(np.asarray(next(q for q in geo["holes"]["yaw"] if q["hole_id"] == l)["opening"])[1]) for l in geo["yaw_top_holes"]) - MOUNT_PAD_R - 0.5)
    ty1 = max(y1, max(float(np.asarray(next(q for q in geo["holes"]["yaw"] if q["hole_id"] == l)["opening"])[1]) for l in geo["yaw_top_holes"]) + MOUNT_PAD_R + 0.5)
    bot_y1 = float(ANCHOR["pad"]["y_from_mm"]) - STATIC        # the bottom arm runs back to STATIC off the chassis pad
    bot = ext_z(K.fillet_2d(rect(YAW_BOT_X0, YAW_BAR_X[1], y0, bot_y1), 2.0), YAW_BOT_Z0, bot_face - CLAMP)
    y_f0 = PAD_FACE_Y + SEAT
    y_f1 = y_f0 + REAR_PLATE_T - SEAT
    ty1 = y_f1                                              # the top arm reaches back over the yaw case to the flange
    YAW_FLANGE_Z1 = top_z0 + 0.5
    top = ext_z(K.fillet_2d(rect(YAW_TOP_X0, YAW_BAR_X[1], ty0, ty1), 2.0), top_z0, YAW_TOP_Z1)
    top = K.largest(K.boolean("common", top, [ext_y(K.fillet_2d(rect(YAW_TOP_X0, YAW_BAR_X[1] + 5.0, top_z0, YAW_TOP_Z1), 0.8),
                                                    ty0 - 1.0, ty1 + 1.0)]))   # its free x0 edges round in the profile (fillet failed)
    bar = box(*YAW_BAR_X, min(y0, ty0), y_f1, YAW_BOT_Z0, YAW_TOP_Z1)
    flange = ext_y(K.fillet_2d(union2d(rect(YAW_FLANGE_X0, YAW_BAR_X[1], YAW_BOT_Z0, YAW_FLANGE_Z1),
                                       rect(YAW_TOP_X0, YAW_BAR_X[1], YAW_BOT_Z0, YAW_TOP_Z1)), 2.0), y_f0, y_f1)   # up through the top arm
    env = [grown((YAW_TOP_X0, ty0, top_z0), (YAW_BAR_X[1], ty1, YAW_TOP_Z1)),
           grown((YAW_BOT_X0, y0, YAW_BOT_Z0), (YAW_BAR_X[1], bot_y1, bot_face - CLAMP)),
           grown((YAW_BAR_X[0], min(y0, ty0), YAW_BOT_Z0), (YAW_BAR_X[1], y_f1, YAW_TOP_Z1)),
           grown((YAW_FLANGE_X0, y_f0, YAW_BOT_Z0), (YAW_BAR_X[1], y_f1, YAW_FLANGE_Z1), keep_y0=PAD_FACE_Y + 0.02),
           grown((YAW_TOP_X0, y_f0, YAW_BOT_Z0), (YAW_BAR_X[1], y_f1, YAW_TOP_Z1), keep_y0=PAD_FACE_Y + 0.02)]
    pads_t, cuts_t, sl_t, sc_t = _case_pads(geo, "yaw", geo["yaw_top_holes"], top_z0, 1, "neck_yaw_mount", up,
                                            lambda h: _along(YAW_TOP_Z1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_top")
    # bottom: the heads sit in counterbores inside the arm (the chassis deck is under it): the sleeve's shop length
    # 2.0 from the case face (M2x5: 2.5 of the 2.8 mm modelled hole); the chassis pocket takes the head under the arm
    pads_b, cuts_b, sl_b, sc_b = _case_pads(geo, "yaw", geo["yaw_bottom_holes"], bot_face - CLAMP, -1, "neck_yaw_mount", up,
                                            lambda h: 2.0, group="case_bottom", od=IDLER_SLEEVE_OD)
    body = fuse(top, bot, bar, flange, *pads_t)
    body = round_lines(body, 1.5, [(y, z) for y in (min(y0, ty0), y_f1) for z in (YAW_BOT_Z0, YAW_TOP_Z1)], "neck_yaw_mount", axis=0)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_yaw_mount")
    ca, sa, sca = _anchor(geo, [x for x, _ in ANCHOR_SITES[2:]], "neck_yaw_mount", up)
    sol = cut(body, *cuts_t, *cuts_b, *ca)
    sol = finish(sol, "neck_yaw_mount", sl_t + sl_b + sa, up, -YAW_BAR_X[1])
    return Part("neck_yaw_mount", sol, "torso", "static", sl_t + sl_b + sa, sc_t + sc_b + sca, env,
                notes="U: top arm on the case's horn-side face, bottom arm under its idler-side face, bar at the +x end, flange on the pad")


# ---------------------------------------------------------------------------------------------- the chassis pocket
def grown(lo, hi, g=STATIC, keep_y0=None):
    """A construction box of a mount grown g each way: the chassis pocket's cutter; a rear plate on the pad keeps its -y face
    on the pad (keep_y0) so the pocket never thins the pad."""
    lo, hi = np.asarray(lo, float) - g, np.asarray(hi, float) + g
    if keep_y0 is not None:
        lo[1] = keep_y0
    return lo.tolist(), hi.tolist()


def chassis_cutters(geo, mounts):
    """Solids cut out of the spine chassis: each servo case's box grown STATIC, each mount's construction boxes grown STATIC, a
    cylinder RUN round the yaw idler disc."""
    cut = []
    for lo, hi in (geo["yaw_case_box"], geo["pitch_case_box"]):
        cut.append(box(lo[0] - STATIC, hi[0] + STATIC, lo[1] - STATIC, hi[1] + STATIC, lo[2] - STATIC, hi[2] + STATIC))
    for m in mounts:
        for lo, hi in m.envelope:
            cut.append(box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
        for sc in m.screws:                                   # head + driver path out of the screw's head side: 6 mm
            a = np.asarray(sc["axis_out"], float); o = np.asarray(sc["opening"], float) + a * sc["stack_mm"]
            cut.append(K.cyl(o, o + a * 6.0, sc["head_dia_mm"] / 2 + STATIC))
    iz = geo["yaw_idler_z"]
    cut.append(K.cyl((geo["ax"], geo["ay"], iz[0] - RUN), (geo["ax"], geo["ay"], iz[1]), YAW_IDLER_CLEAR_R))
    return cut


def cut_chassis(src_step, cutters):
    from build123d import import_step
    ch = max(import_step(str(src_step)).solids(), key=lambda s: s.volume)
    out = K.largest(K.boolean("cut", ch, cutters))
    print(f"chassis pocket: {ch.volume - out.volume:.1f} mm3 removed ({ch.volume:.0f} -> {out.volume:.0f} mm3)", flush=True)
    return ch, out


# ---------------------------------------------------------------------------------------------- files
def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(name, shape, closed=True):
    """STEP + closed surface mesh (npz) of a solid or compound; returns the file facts of a manifest record."""
    from build123d import Compound, Solid, export_step
    PARTS.mkdir(parents=True, exist_ok=True)
    step = (PARTS / f"{name}.step").resolve()
    export_step(shape, str(step))
    tm = None
    if closed:
        try:
            from surface_mesh import step_to_closed_mesh
            import trimesh
            tm = step_to_closed_mesh(step, 0.8)
            if not tm.is_watertight:
                tm = None
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: gmsh surface mesh failed ({str(exc)[:60]}); OCC tessellation used", flush=True)
    if tm is None:
        import trimesh
        from build123d import export_stl
        stl = (PARTS / f"{name}.stl").resolve()
        export_stl(shape, str(stl), tolerance=0.03, angular_tolerance=0.2)
        tm = trimesh.load(stl, force="mesh", process=True); stl.unlink()
    v, f = np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64)
    npz = (PARTS / f"{name}.npz").resolve()
    np.savez_compressed(npz, vertices=v, faces=f)
    sols = list(shape.solids())
    return dict(native_step=str(step.relative_to(ROOT)), native_step_sha256=_sha(step), mesh=str(npz.relative_to(ROOT)),
                mesh_sha256=_sha(npz), mesh_units="mm", bounds_mm=[v.min(0).round(3).tolist(), v.max(0).round(3).tolist()],
                native_solid_count=len(sols), native_validity=[bool(s.is_valid) for s in sols],
                volume_mm3=round(float(sum(s.volume for s in sols)), 2))


def build_all(geo):
    parts = [post(geo), lifter(geo), lifter_clip(geo), bearing(geo), collar(geo), collar_cap(geo), arm(geo, "horn"), arm(geo, "idler"),
             push_link(geo), head_u(geo), yaw_mount(geo), pitch_mount(geo)]
    return {p.name: p for p in parts}
