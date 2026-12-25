"""Ankle coupler, round by design (owner 2026-12-19: redesign the slow legacy parts as new parts; Idle T-d55sfd).

The printed body of R_ankle_coupler_combined, built from the design kit (design_kit/rounding.py) instead of editing the
motor refit's coupler STEP: a Y (design-kit section 3) that joins the foot-roll horn to the ankle-pitch wheel.
  plate     one flat plate in the xz plane, from the roll horn's face (y HORN_FACE) to the roll screws' head seat
            (y ROLL_SEAT): a bar across the top between the two cheeks, an arm down to a hub round the roll axis, and on
            the horn side the whole field from the hub up to the bar out to the bed face; the hub stays inside HUB_R (the
            foot plate's case walls and sleeve rims stand outside r 10.55 about that axis); the plate's face is the horn's
            round the top roll screw (stall torque) a boss behind the plate and a pad in front of it, above the horn
  cheeks    one each side of the wheel, in yz planes: a 2 mm ear round the wheel axis (EAR_R, inside the shin's bore),
            both down to the plate. The idler cheek's foot wraps the wheel below its axis outside IDLER_WRAP_R; the horn
            cheek's foot is a web standing forward (-y) of the plate from x HORN_FOOT_X0 into the cheek (it carries the stall torque)
  horn ear  two layers on the wheel's horn flange: a lower one round the screws with the flange hub's slot cut out, an
            upper one with the head pockets (the two by the ear's rim notched outward, a closed pocket over the third)
Every profile is rounded in 2D; the fused body has its concave edges rounded in one fillet call and its convex edges in
one more; the holes are cut afterwards, flared where their mouth has no job. Printed up -x: the horn ear's outer face
on the bed.

R side, body frame (+x R side, -y face, +z up), mm; the left coupler is the x mirror."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "robot/body") not in sys.path:
    sys.path.insert(0, str(ROOT / "robot/body"))

# ------------------------------------------------------------------------------------------------ parameters
PLATE_INSET = 1.0                # the plate's ends stop this far inside the cheeks' outer faces (flush ends with both
                                 # rounded met in a corner OCC could not fuse)
HUB_R = 10.2                     # the hub round the roll axis: the foot plate's sleeve rims reach r 10.55 of it (0.35 off)
TOP_BOSS = [(-3.8, 3.3), (3.8, 3.3), (9.4, 8.9), (9.4, 13.0), (-6.2, 13.0), (-6.2, 5.7)]   # behind the plate round the top roll screw, up to
TOP_BOSS_R = 12.2                # its longer tube's end (top_seat): outline (x, z) from the roll axis, clear of the side screws' press lobes
                                 # (r 4.15), inside this radius of the axis: nothing of the foot lies behind the plate inside r 12.5 (it turns
                                 # about this axis). T-8xkzgx: at the ankle's stall torque the 3 mm plate bent there, local strength ratio 0.61
FRONT_PAD = ([(2.6, 3.0), (11.2, 3.0), (11.2, 22.0), (-4.2, 22.0), (-4.2, 17.5), (2.6, 15.2)], 9.9, 14.1)   # in front, into the horn
                                 # web and cheek: outline (x, z) from the roll axis less this radius about it (the roll servo's horn, r 9.6,
                                 # sits there), forward to this y; over the roll range the roll servo's case ends at y 13.3 there, its step
                                 # at y 14.8 comes up to x -1.3, z 13.6 from the axis at +20 deg (left of the pad). Starting at x 0.2 its lower corner
                                 # stood right over the top screw's bore: 1.36 at the stall torque against 1.56; at y 14.4 the left mirror read 1.48, at 14.1 both read 1.58 or more
BOSS_ROOT_R, PAD_ROOT_R = 2.8, (0.4, 1.2)   # their roots: the boss on the plate; the pad on the plate (0.3 over the horn's rim) and on the cheek
BAR_Z = (40.0, 50.0)             # the bar across the top, between the cheeks (the old bar's)
ARM = [(34.1, 40.0), (56.0, 29.0)]   # the arm's lower edge from the bar down to the hub (the old arm's)
HORN_FOOT_Z0 = 36.5              # the horn cheek's bottom at its front (34.5 before the front pad; the foot stands on its face 1.0 higher)
CHEEK_TAPER = 9.0                # the horn cheek's bottom slopes down to the plate's back this much lower (the stall load
                                 # peaked where a level bottom met the plate: p99 67 MPa, 52 here, the old 50; 8.5 leaves
                                 # 0.13 mm to the roll servo's case, 7 from z 34.5 (9 from 36.5) leaves 0.67)
EAR_R = 10.5                     # the ears round the wheel axis: inside the shin's bore r 10.98 less 0.48 (r 10.55 left edges OCC could not round)
CHEEK_LOW = [(-3.0, 53.5), (1.4, 41.5), (3.1, HORN_FOOT_Z0)]   # the cheeks' front edge (y, z), from inside the ear disc down
                                 # (the old cheek's; its corner just outside the disc left a 0.009 mm edge)
IDLER_LOW = (6.5, 36.0)          # the idler cheek's lower front corner (4 mm under the bar; the old 6.5, 41)
CHEEK_PAST = 5.0                 # the cheeks' back edge runs this far above the bar's top: the bar's root rounds and the outline's 2D corner rounds keep apart
FOOT = [(3.5, 52.0), (15.0, 52.0), (3.5, 44.0)]   # the horn web (y, z): its front inside the cheek's front edge, its top
                                 # 2 over the bar's; it shares only the plate's back face (its corners there sharp)
IDLER_WRAP_R = 10.2               # the idler foot wraps the wheel outside this (flange disc r 9.41)
IDLER_FOOT_Y0 = 0.0              # the idler foot's front stops here (the ear's front edge passes 9.74 from the axis: the wrap
                                 # circle left a sliver in front of it)
IDLER_FOOT_LIFT = 2.5            # the idler foot's bottom and top stand this far inside the ear's
IDLER_FOOT_X1 = 30.0             # the idler cheek's foot reaches here (the old foot; the flange's back face is at 30.32)
HORN_FOOT_LIFT = 1.0             # the horn foot's bottom stands this far over the ear's (clear of its corner round)
HORN_FOOT_X0 = 66.0              # the horn cheek's foot runs inward to here along the plate: the old web, which carries the
                                 # stall torque from the horn cheek into the plate (without it p99 126 MPa against the old 50)
HORN_CENTRE_R = 4.1              # the horn ear's centre hole and the hub's slide-on channel, one slot (flange hub r 4.0): the
                                 # head pockets r 3.3 on the r 7 bolt circle run into it; 0.65 mm to the wheel-horn tubes
NOTCH_HALF_W = 3.3               # the ear's notches and pocket over the horn-flange heads: washer dia 6.0 + 0.3 a side
CENTRE_R = (3.2, 3.4)            # the centre holes: roll hub, wheel (the shaft screws stay reachable)
PROFILE_R = (1.5, 1.0)           # 2D rounds of the profiles (convex, concave)
EDGE_R = (0.5, 0.75)             # 3D rounds of the body's edges (convex, concave)
MOUTH_R = 0.5


def _round_face(f, skip=()):
    from build123d import Face
    from design_kit.shape_helpers import fillet_2d_face
    return fillet_2d_face(Face(f.wrapped), PROFILE_R[0], r_inner=PROFILE_R[1], skip_xy=list(skip))   # detached: build123d's fillet acts on the
                                                                                  # vertices' parent, the uncut outline


def _inside(sk, u, v, grow):
    """True when (u, v) lies inside the 2D sketch grown by `grow`."""
    from build123d import Vector
    f = sk.clean().faces()
    return any(q.distance_to(Vector(float(u), float(v), 0)) <= grow for q in f)


def _round_new(sk, skip=()):
    """The faces of a 2D sketch cut from an already rounded outline, with the corners the cut made rounded (the outline's
    rounded corners are tangent and stay as they are, so two layers cut from one outline share their sides exactly)."""
    return [_round_face(f, skip) for f in sk.clean().faces()]


def _ext(face, axis, a0, a1):
    from design_kit import rounding as R
    return R.extrude(face, axis, a0, a1)


def build(itf, level="final"):
    """The printed coupler (a build123d Solid, R side). itf: the interfaces (ankle_coupler_screws.py measures them):
      roll_axis (x, z), horn_face y, roll_seat y, top_seat y (the top screw's tube end), roll_holes [(x, z)],
      wheel_axis (y, z), horn_face_x, horn_tube_end_x, bed_x (the horn ear's outer face), horn_holes [(y, z)],
      idler_face_x, idler_seat_x (= the idler ear's outer face), idler_holes [(y, z)], sleeve_r."""
    from design_kit import rounding as R
    from design_kit import connector as KC
    rx, rz = itf["roll_axis"]
    wy, wz = itf["wheel_axis"]
    y1 = itf["roll_seat"]
    xi0, xi1 = itf["idler_seat_x"], itf["idler_face_x"] - 0.075          # the idler ear, 0.075 off the flange face (as before)
    xh0, xh1 = itf["horn_face_x"], itf["horn_tube_end_x"]                 # the horn bosses, flange face to the tubes' end
    bed = itf["bed_x"]
    # plate (x, z), y horn face..roll seat (a recess for the horn disc left a 0.45 mm lip)
    pa, pb = xi0 + PLATE_INSET, bed - PLATE_INSET                          # the plate's ends lie inside the cheeks
    pl = R.polygon([(pa, BAR_Z[0]), *ARM, (rx, rz), (bed, rz), (bed, BAR_Z[1]), (pa, BAR_Z[1])]) + R.circle((rx, rz), HUB_R)
    plate = _ext(R.rounded(pl, *PROFILE_R, skip=[(pa, BAR_Z[0]), (pa, BAR_Z[1]), (bed, rz), (bed, BAR_Z[1])]), "y", itf["horn_face"], y1)
    # cheek outline (y, z): ear disc + the lower part down to the plate (its corners on the plate's back face stay sharp in 2D)
    # the cheeks reach past the bar's top and bottom (an outline corner on the bar's edge met it edge to edge)
    low = R.polygon([*CHEEK_LOW, (y1, HORN_FOOT_Z0 - CHEEK_TAPER), (y1, BAR_Z[1] + CHEEK_PAST)])
    idler_low = R.polygon([CHEEK_LOW[0], IDLER_LOW, (y1, IDLER_LOW[1]), (y1, BAR_Z[1] + CHEEK_PAST)])
    on_plate_i = on_plate_h = []
    disc = R.circle((wy, wz), EAR_R)
    hole_w = R.circle((wy, wz), CENTRE_R[1])
    idler_ear = _ext(R.rounded(idler_low + disc - hole_w, *PROFILE_R, skip=on_plate_i), "x", xi0, xi1)
    # the idler foot wraps the wheel below its axis outside IDLER_WRAP_R (it carries the ear's underside, a ceiling when
    # printed up -x): its own lines inside the ear's outline, its corners where it leaves the ear's front edge and its back
    # edge sharp in 2D (rounded there they met the ear's outline tangentially)
    zb, zt = IDLER_LOW[1] + IDLER_FOOT_LIFT, BAR_Z[1] + CHEEK_PAST - IDLER_FOOT_LIFT
    yb = IDLER_LOW[0] + (CHEEK_LOW[0][0] - IDLER_LOW[0]) * (zb - IDLER_LOW[1]) / (CHEEK_LOW[0][1] - IDLER_LOW[1])
    zf = IDLER_LOW[1] + (CHEEK_LOW[0][1] - IDLER_LOW[1]) * (IDLER_FOOT_Y0 - IDLER_LOW[0]) / (CHEEK_LOW[0][0] - IDLER_LOW[0])
    corners = [(yb, zb), (y1, zb), (y1, zt), (IDLER_FOOT_Y0, zt), (IDLER_FOOT_Y0, zf)]
    fp = R.polygon(corners) - R.circle((wy, wz), IDLER_WRAP_R)
    sharp = [corners[0], corners[1], corners[2], corners[4]]
    idler_foot = _ext(R.rounded(fp, *PROFILE_R, skip=sharp), "x", xi1 - 0.5, IDLER_FOOT_X1)
    # horn ear: on the flange face, two layers from one rounded outline. Lower (flange face .. tubes' end): solid round the
    # screws, the flange hub's clearance and its channel on the slide-on cut out. Upper (.. bed): the head pockets over the
    # seats, the centre hole wide enough to run into them (a 0.3 mm web otherwise), the two by the ear's rim notched out
    F = R.rounded(low + disc, *PROFILE_R)
    centre = R.circle((wy, wz), HORN_CENTRE_R)
    hub_cut = R.stadium((wy, wz), (0.0, 1.0), HORN_CENTRE_R, EAR_R + 5.0)           # the channel's walls tangent to the hole
    pockets = hub_cut                                                 # the channel runs through both layers
    for (hy, hz) in itf["horn_holes"]:
        pockets = pockets + R.circle((hy, hz), NOTCH_HALF_W)
        if hz > wz - 1.0:                                            # by the rim: notched outward
            u = np.array([hy - wy, hz - wz]); u /= np.linalg.norm(u)
            pockets = pockets + R.stadium((hy, hz), u, NOTCH_HALF_W, EAR_R + 3.0)
    lower = _round_new(F - hub_cut)
    # the upper layer rounds in 2D only the corners the lower one has too (the channel's exits); its own (pocket on channel
    # wall, notch on rim) stay sharp in 2D and the body's 3D rounds take them: rounded in 2D over the lower layer's material,
    # they left slivers of the seat
    lv = [(v.X, v.Y) for f in (F - hub_cut).clean().faces() for v in f.vertices()]
    uv = [(v.X, v.Y) for f in (F - pockets).clean().faces() for v in f.vertices()]
    upper = _round_new(F - pockets, skip=[q for q in uv if min(np.hypot(q[0] - a, q[1] - b) for a, b in lv) > 0.05])
    horn_ear = [_ext(f, "x", xh0, xh1) for f in lower] + [_ext(f, "x", xh1, bed) for f in upper]
    zf = HORN_FOOT_Z0 + HORN_FOOT_LIFT       # off the ear's bottom: a corner shared with the ear's rounded one did not merge
    foot_h = [(FOOT[2][0], zf), (y1, zf), (y1, FOOT[0][1]), FOOT[1], FOOT[2]]
    horn_foot = _ext(R.rounded(R.polygon(foot_h), *PROFILE_R, skip=[foot_h[1], foot_h[2]]), "x", HORN_FOOT_X0, xh0 + 0.5)
    body = R.fuse(plate, idler_ear, idler_foot, *horn_ear, horn_foot)
    if level != "draft":
        seat_region = pockets                                              # the seats: the lower layer's top under the pockets
        def keep(m):
            if m[0] > bed - 0.1:                                           # on the bed face
                return True
            from build123d import Vector
            if abs(m[0] - xh0) < 0.05 and _inside(hub_cut, m[1], m[2], 0.6):   # the hub slot's edges on the flange face (a
                return True                                                # mating face): rounded they thinned the sleeves' walls
            return abs(m[0] - xh1) < 0.05 and _inside(seat_region, m[1], m[2], 0.6)
        body = R.round_body(body, EDGE_R[0], EDGE_R[1], keep=keep, what="ankle coupler body")
    # the thicker places for the stall torque, on the rounded body, each rounded in a call of its own
    def add(b, face, y0, y1_, root_r, what):
        b = KC.largest(KC.boolean("fuse", b, [_ext(face, "y", y0, y1_)]))
        bb = face.bounding_box(); lo, hi = min(y0, y1_), max(y0, y1_)
        near = lambda m: bb.min.X - 0.1 < m[0] < bb.max.X + 0.1 and bb.min.Y - 0.1 < m[2] < bb.max.Y + 0.1 and lo - 0.1 < m[1] < hi + 0.1  # noqa: E731
        return b if level == "draft" else R.round_body(b, EDGE_R[0], root_r, keep=lambda m: not near(m), what=what)
    boss = R.polygon([(rx + dx, rz + dz) for dx, dz in TOP_BOSS]) & R.circle((rx, rz), TOP_BOSS_R)
    body = add(body, R.rounded(boss, 1.0, 1.0), y1 - 0.5, itf["top_seat"], BOSS_ROOT_R, "ankle coupler top screw boss")
    pts, horn_r, fy = FRONT_PAD
    pad = R.polygon([(rx + dx, rz + dz) for dx, dz in pts]) - R.circle((rx, rz), horn_r)
    body = add(body, R.rounded(pad, 0.8, 1.0), itf["horn_face"] + 0.5, fy, lambda m: PAD_ROOT_R[1] if m[0] > xh0 - 1.3 and m[1] < itf["horn_face"] - 1.0 else PAD_ROOT_R[0], "ankle coupler front pad")
    # cutters
    # the centre hole through the plate and the top boss's root, its mouth rounded on what it opens on (a flared cutter undercut the root)
    body = KC.largest(KC.boolean("cut", body, [KC.cyl((rx, itf["horn_face"] - 0.5, rz), (rx, itf["top_seat"] + 0.5, rz), CENTRE_R[0])]))
    if level != "draft":
        body = R.round_body(body, MOUTH_R, MOUTH_R, keep=lambda m: not (np.hypot(m[0] - rx, m[2] - rz) < CENTRE_R[0] + 0.1 and m[1] > y1 - 0.1), what="ankle coupler centre mouth")
    cut = []
    for (x, z) in itf["roll_holes"]:
        cut.append(KC.cyl((x, itf["horn_face"] - 0.5, z), (x, (itf["top_seat"] if z > rz + 1.0 else y1) + 0.5, z), itf["sleeve_r"]))
    for (y, z) in itf["horn_holes"]:
        cut.append(KC.cyl((xh0 - 0.5, y, z), (xh1 + 0.5, y, z), itf["sleeve_r"]))
    for (y, z) in itf["idler_holes"]:
        cut.append(KC.cyl((xi1 + 0.5, y, z), (xi0 - 0.5, y, z), itf["sleeve_r"]))
    return KC.largest(KC.boolean("cut", body, cut))
