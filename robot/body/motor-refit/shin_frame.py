"""Shin frame, round by design (owner 2026-12-20: redesign the slow legacy parts as new parts; Idle T-nk2bmr, parent T-d55sfd).

The printed body of R_shin_combined before its holes, built from the design kit (robot/body/design_kit/rounding.py) instead of
the motor refit's shin STEP (an imported legacy shin, stretched): flat members, each a 2D outline with its corners rounded,
extruded along a body axis and fused. knee_shin_screws.py measures the interfaces, adds the saddle, cuts the bores, pockets and
the hub's room and channel into this body and rounds every edge without a job in one fillet call.
  side plates  one each side in yz: the knee disc round the knee axis (r DISC_R), a neck down to the shin's lower body
               (y -9.5 .. 17.5), its foot cut round the ankle's sweep (r SWEEP_R about the ankle axis), a window over the ankle
               case. Medial x 24.65 (the bed) .. 26.65, and above KNEE_STEP_Z on to the knee wheel's horn flange face (the
               old frame's ring there, 0.3 mm inside its disc, left a step no round fits). Lateral from the idler flange face
               to 80.45 (the old 0.2 mm ring is the plate)
  ankle pads   one each side on the ankle-pitch case's faces (x from the plate to the measured cheek face): the side outline
               below PAD_TOP_Z
  front web    a 1 mm wall in xz between the plates (y -9.5 .. -8.5), three windows
  collar       a front bar (y -9.5 .. -2.3) with two slots and a back bar (y 12.7 .. 16.5) between the plates, in xy
  front lips   two posts on the front web under the front cover's M3 screws (r 4.8 along y), the nut pockets behind them
               (as common.add_shin_shell_mounts; thigh_shell.py frame_front_lips thickens and bores them later)
Every member between the plates starts and ends on a plate's inner face. The four back lugs of the old frame (y 16.5 .. 21)
held no screw and are left out.
R side, body frame (+x R side, -y face, +z up), mm; the left frame is the x mirror."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ("robot/body", "robot/body/leg"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

# ------------------------------------------------------------------------------------------------ parameters
DISC_R = 10.5                    # the knee disc's outline radius about the knee axis (the old plate disc)
SIDE_Y = (-9.5, 17.5)            # the side plates' lower body, front and back edge (the old frame's)
NECK_Y = (-6.5, 14.5)            # the neck under the disc: tangent to it front and back
FRONT_EDGE = [(-9.5, 109.6), (-6.5, 112.6)]        # the front edge straight past the collar's front bar, then in to the neck
BACK_EDGE = [(17.5, 93.0), (16.5, 96.5), (16.5, 109.6), (14.5, 111.6)]   # the back edge: in to the back bar's face, straight past
                                 # it, then in to the neck (the bars meet the plates flush: no edge 0-1 mm from a plate's edge)
FRONT_BAR = (-9.5, -2.3, 96.8, 108.2)    # collar: front bar (y0, y1, z0, z1)
BACK_BAR = (12.7, 16.5, 97.7, 108.2)     # collar: back bar (its top raised 0.9 to the front bar's)
KNEE_STEP_Z = 106.7              # the medial plate is thick (to the horn flange face) above this: the sleeves (down to z 113.75), their
                                 # head pockets (to 111.95) and the hub's room; 1.5 under the collar's top, so its step meets the bars
                                 # in plain corners (level with their top, the two steps crossed in one vertex OCC could not round)
FOOT_Z = 66.0                    # the plates' lower edge
SWEEP_R = 11.0                   # the ankle's sweep about the ankle axis: the plates' and pads' foot (the old frame's cut)
MED_X = (24.65, 26.65)           # medial plate: the bed face, its inner face below KNEE_STEP_Z
LAT_OUT_X = 80.45                # lateral plate's outer face below LAT_STEP_Z (the ankle cheek's outer face)
LAT_RAMP_DZ, LAT_RAMP_R = 1.5, 1.0   # the ramp between the lateral plate's two outer faces (z span under LAT_STEP_Z) and its 2D rounds
LAT_STEP_Z = 109.0               # above it the lateral plate's outer face is the idler screws' head seat (0.7 mm in: the old 0.7 mm
                                 # head pockets, which ran into the centre hole and the rim, are gone)
PAD_TOP_Z = 91.5                 # the ankle pads: the side outline below this, on the case faces (the old pads y -6.5 .. 14.5:
                                 # the plates' feet 3 mm in front of and behind them held no round)
WINDOW = [(0.8, 75.5), (7.0, 75.5), (5.0, 82.2), (3.0, 82.2)]    # the window over the ankle case in plates and pads (y, z): its front
                                 # side 1.8 mm back from the old one's, clear of the lateral head pocket at (-3, 81) (r 4.05); its back
                                 # side 2.5 mm in front of the lateral pad's back
WEB_Y = (-9.5, -8.5)             # the front web
WEB_Z = (73.5, 108.2)            # the web's foot 1.5 mm over the sweep's top (z 72): the lateral pad's foot is the web's
TRI = [(41.3, 77.1), (62.7, 77.1), (52.0, 92.8)]                 # the web's middle window (x, z)
SIDE_WIN = [(29.4, 83.8), (40.0, 83.8), (45.4, 92.5), (44.6, 94.4), (29.4, 94.4)]   # the web's medial window, the lateral one mirrored about x MID_X
MID_X = 52.0
BAR_SLOTS = [(30.4, 50.0), (54.0, 74.2)]  # the front bar's slots along x, through z
SLOT_Y = (-6.9, -4.2)            # 1.6 mm off the web's back face (y -8.5) under the bar: room for its round and the slots' (old -7.45 .. -4.48)
LIPS = [(45.0, 102.5), (59.0, 102.5)]    # the front cover's M3 screws (x, z)
LIP_R, LIP_Y = 4.8, (-14.0, -8.8)        # the lips' posts
LIP_BORE_R = 1.7
LIP_POCKET_Y = (-12.82, -10.22)          # the lips' nut pockets (common.make_captive_nut_pocket at y -10.12, 2.6 deep)
LAT_PAD_Y = (-9.5, 9.5, WEB_Z[0])   # the lateral ankle pad's front, back and foot: its inner face is a ceiling in the print (up +x), held
                                 # by the web it meets flush (front and foot the web's; full width it spanned 54 mm, standing apart it
                                 # floated); held on one side only, its back 18 mm from the web (a 36 mm bridge, limit 40; the old pad
                                 # ran to y 14.5), 0.3 mm in front of the case's bumps (y 9.84 .. 11.16: across them the back face
                                 # was cut into half holes), 3.75 mm behind the ankle screw sleeve (y 4, r 1.75)
PROFILE_R = (2.0, 2.0)           # 2D rounds of the outlines (convex, concave)
WINDOW_R = 1.5                   # 2D rounds of the windows and slots


def lip_keep_boxes():
    """(lo, hi, why) boxes of the lips' nut pockets: thigh_shell.py frame_front_lips fills each pocket exactly and cuts it again
    (its flats and seat the nut bears on), so their edges stay sharp here."""
    return tuple(((x - 3.45, LIP_POCKET_Y[0] - 0.05, z - 3.2), (x + 3.45, LIP_POCKET_Y[1] + 0.05, z + LIP_R + 1.0), "captive_nut_pocket")
                 for x, z in LIPS)


def _hole(pts, r=None):
    """A window's outline, its corners rounded before it is cut (design_kit's 2D fillet rounds a face's outer wire only)."""
    from design_kit import rounding as R
    return R.rounded(R.polygon(pts), WINDOW_R if r is None else r, WINDOW_R if r is None else r)


def _ext(face, axis, a0, a1):
    from design_kit import rounding as R
    return R.extrude(face, axis, a0, a1)


def _side_sketch(knee, ankle):
    from design_kit import rounding as R
    (ky, kz), (ay, az) = knee, ankle
    y0, y1 = SIDE_Y
    n0, n1 = NECK_Y
    pts = [(y0, FOOT_Z), (y1, FOOT_Z), *BACK_EDGE, (n1, kz), (n0, kz), *FRONT_EDGE[::-1]]
    return R.polygon(pts) + R.circle((ky, kz), DISC_R) - R.circle((ay, az), SWEEP_R) - _hole(WINDOW)


def _foot_rounds(sk, ankle, r):
    """The side outline's two convex corners where the ankle's sweep circle meets the foot line, rounded r: the corner piece
    outside the circle tangent to both cut away (design_kit's 2D fillet skips these line-arc corners silently)."""
    from design_kit import rounding as R
    ay, az = ankle
    h = FOOT_Z - az
    for sg in (-1.0, 1.0):
        yk = ay + sg * float(np.sqrt(SWEEP_R ** 2 - h ** 2))                     # the corner
        yc = ay + sg * float(np.sqrt((SWEEP_R + r) ** 2 - (h + r) ** 2))         # the round's centre (yc, FOOT_Z + r)
        u = np.array([yc - ay, FOOT_Z + r - az]); u /= np.linalg.norm(u)
        t2 = np.array([ay, az]) + SWEEP_R * u                                    # its tangent point on the circle
        piece = R.polygon([(yk, FOOT_Z), (yc, FOOT_Z), tuple(t2)]) - R.circle((yc, FOOT_Z + r), r)
        sk = sk - piece
    return sk


def build_base(knee, ankle, pad_in, flange_x, lat_seat):
    """The frame's body before its holes (a build123d Solid, R side). knee, ankle: the axes' (y, z); pad_in: the measured ankle
    cheek faces (medial x, lateral x) the pads reach; flange_x: the knee wheel's horn and idler flange faces (medial, lateral x);
    lat_seat: the idler screws' head seat (the lateral plate's outer face above LAT_STEP_Z)."""
    from design_kit import rounding as R
    from design_kit import connector as KC
    (ky, kz) = knee
    side = R.rounded(_foot_rounds(_side_sketch(knee, ankle), ankle, PROFILE_R[0]), *PROFILE_R)
    lat_in = flange_x[1]
    # the lateral plate: its outer face at the knee screws' head seat above LAT_STEP_Z (no head pockets, the press tip lands on
    # the tubes' ends in the face), at LAT_OUT_X below (the ankle cheek's outer face)
    # (the plate's outline in yz cut by its outer face's profile in xz: a ramp between the two faces, its corners rounded in 2D,
    # so the outer face and its rim are each one smooth chain; a plain step left mixed corners at the plate's edges)
    z_a, z_b = LAT_STEP_Z - LAT_RAMP_DZ, LAT_STEP_Z
    xz = R.polygon([(lat_in - 1.0, FOOT_Z - 5.0), (LAT_OUT_X, FOOT_Z - 5.0), (LAT_OUT_X, z_a), (lat_seat, z_b), (lat_seat, 200.0),
                    (lat_in - 1.0, 200.0)])
    xz = R.rounded(xz, LAT_RAMP_R, LAT_RAMP_R, skip=[(lat_in - 1.0, FOOT_Z - 5.0), (LAT_OUT_X, FOOT_Z - 5.0), (lat_seat, 200.0),
                                                   (lat_in - 1.0, 200.0)])
    from design_kit import connector as KC0
    lat = KC0.largest(KC0.boolean("common", _ext(side, "x", lat_in, LAT_OUT_X), [_ext(xz, "y", SIDE_Y[0] - 5.0, SIDE_Y[1] + 5.0)]))
    plates = [_ext(side, "x", *MED_X), lat]
    # the medial plate's knee part, thick to the horn flange face: the side outline above KNEE_STEP_Z, its corners on the step
    # sharp in 2D (on the neck's straight sides; the body's 3D rounds take them)
    # (the side outline itself above the step: its sides coincide with the plate's; the step's corners sharp in 2D)
    top = side & R.rect(SIDE_Y[0] - 5.0, SIDE_Y[1] + 5.0, KNEE_STEP_Z, kz + DISC_R + 5.0)
    boss = _ext(max(top.faces(), key=lambda f: f.area), "x", MED_X[0], flange_x[0])
    # the pads: the side outline below PAD_TOP_Z (their foot and edges are the plates'; the corners on the cut sharp in 2D)
    pad = max((side & R.rect(SIDE_Y[0] - 5.0, SIDE_Y[1] + 5.0, FOOT_Z - 5.0, PAD_TOP_Z)).faces(), key=lambda f: f.area)
    # the lateral pad's inner face prints as a ceiling (up +x): the old pad's width (LAT_PAD_Y), its corners rounded in 2D (full width its
    # ceiling spanned 54 mm, over the 40 mm bridge limit; the old one 24 mm)
    y0, y1, z0 = LAT_PAD_Y
    lat_pad = R.rounded(R.rect(y0, y1, z0, PAD_TOP_Z) - _hole(WINDOW), *PROFILE_R, skip=[(y0, z0), (y0, PAD_TOP_Z)])
    pads = [_ext(pad, "x", MED_X[1], pad_in[0]), _ext(lat_pad, "x", pad_in[1], lat_in)]
    # the web and the collar, plate to plate
    xa, xb = MED_X[1], lat_in
    win = _hole(SIDE_WIN) + _hole([(2 * MID_X - x, z) for x, z in SIDE_WIN]) + _hole(TRI)
    web_sk = R.rect(xa, xb, *WEB_Z) - win
    for x, z in LIPS:
        web_sk = web_sk - R.circle((x, z), LIP_BORE_R)
    web = _ext(R.rounded(web_sk, WINDOW_R, WINDOW_R, skip=[(xa, WEB_Z[0]), (xa, WEB_Z[1]), (xb, WEB_Z[0]), (xb, WEB_Z[1])]),
               "y", *WEB_Y)
    fy0, fy1, fz0, fz1 = FRONT_BAR
    bar_sk = R.rect(xa, xb, fy0, fy1)
    for s0, s1 in BAR_SLOTS:
        h = 0.5 * (SLOT_Y[1] - SLOT_Y[0])
        bar_sk = bar_sk - R.stadium((s0 + h, SLOT_Y[0] + h), (1.0, 0.0), h, s1 - s0 - 2 * h) - R.circle((s1 - h, SLOT_Y[0] + h), h)
    front_bar = _ext(R.rounded(bar_sk, WINDOW_R, WINDOW_R, skip=[(xa, fy0), (xa, fy1), (xb, fy0), (xb, fy1)]), "z", fz0, fz1)
    by0, by1, bz0, bz1 = BACK_BAR
    back_bar = _ext(R.rect(xa, xb, by0, by1).faces()[0], "z", bz0, bz1)
    # the front lips: posts along y on the web, bored, the nut pockets behind them
    lips = [_ext(R.circle((x, z), LIP_R).faces()[0], "y", LIP_Y[0], WEB_Y[1]) for x, z in LIPS]
    body = R.fuse(*plates, boss, *pads, web, front_bar, back_bar, *lips)
    import common as LC
    cut = []
    for x, z in LIPS:
        cut.append(KC.cyl((x, LIP_Y[0] - 1.0, z), (x, FRONT_BAR[1] + 1.0, z), LIP_BORE_R))
        cut.append(LC.make_captive_nut_pocket((x, -10.12, z), (0.0, 1.0, 0.0)))
    return KC.unify(KC.largest(KC.boolean("cut", body, cut)))
