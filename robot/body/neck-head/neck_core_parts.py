"""Neck core parts on the design kit (Idle T-v7bxz9): the printed linkage, the two servo mounts, their hardware and the
spine-chassis pocket, as native B-rep (OCC through robot/body/design_kit). neck_core.py computes the servo frames, the
defined holes and the kinematics and calls build_all(geo); this module knows the neck parts, not the body.

Kit patterns (docs/design/design-kit.md section 3; world frame of the body manifest: +x right, -y face side, +z up, mm;
neutral pose yaw 0, head pitch 0):

  neck_post             I on a hub: a hub disc on the yaw ST3215 horn (4 x ISO 7380-1 M3x6 into the horn's tapped holes,
                        pressed 304 sleeves 4.5 x 3.1 x 3), one square column (POST_HALF) up to the head cross pin. Turns
                        with neck_yaw. The column is the lifter's key; its top is a half cylinder about the cross pin.
  neck_lifter           keyed slider on the column (square bore, SLIDE per side); bearing seat (61803-2RS inner race,
                        press) under a shoulder; one tongue in front carrying the lifter pin (running). Turns with yaw,
                        lifts.
  neck_lift_bearing     61803-2RS 17 x 26 x 5, inner race on the lifter, outer race in the collar.
  neck_collar_lift      Y: a ring round the bearing's outer race forking into two prongs that hang down beside the pitch arm
                        tips; each arm's pressed pin turns in its prong's bore. The arm pins' arc drifts the collar along x
                        (0.95 mm), so the outer race floats in an x stadium of the ring between its bottom lip and the cap.
                        Lifts, never turns.
  neck_collar_cap       the collar's top lip: a flat ring over the outer race, 3 x M2 through the collar's pressed sleeves
                        into M2 nuts in the lugs' pockets.
  neck_pitch_arm_horn   flat arm (I): a hub on the pitch ST3215 horn (4 x M3x5, sleeves 4.5 x 3.1 x 2, heads in
                        counterbores), a tip boss with a 3 mm steel dowel pressed through it into the prong's bore.
  neck_pitch_arm_idler  the same on the idler (4 x M3x5, the case's static centre nub in a concentric pocket). The ST3215 idler
                        turns free on the case, so this arm carries no lift: only the horn arm drives the collar (no bar
                        can join the two arms round the case inside the torso outline; see neck_core.bom.yaml).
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
RUN = 1.5              # separate bodies moving against each other (kit 1.5-2)
THRUST = 0.3           # side faces of a pin joint (the pin locates them; a thrust face, not a sweep)
SLIDE = 0.2            # the lifter's keyed bore on the column, per side
STATIC = 0.3           # static neighbours (chassis, other carriers)
R_CVX, R_CCV = 0.4, 0.75   # 3D edge rounds (kit: r_outer ~0.4 touch, r_inner ~0.75 stress)

# ---------------------------------------------------------------------------------------------- pins (steel dowels)
PIN_D = 3.0
PIN_PRESS_R = 1.5      # printed bore of a pressed dowel: nominal (the interference comes from the printer's hole offset)
PIN_RUN_R = 1.6        # printed bore a dowel turns in (0.1 per side)
TEAR_TOP = 0.35        # flat teardrop roof this far over a horizontal bore's circle (hip_yaw_screws SLEEVE_TEAR_TOP)

# ---------------------------------------------------------------------------------------------- post / lifter / collar
HUB_R = 11.5           # post hub on the yaw horn: bolt circle 7 + sleeve 2.25 + 2.25 wall (kit 2.75: the collar lip above)
HORN_POCKET_R = 3.25   # pocket round the horn's centre screw head (ISO 7380-1 M3 dk 5.7 + 0.4, hip_yaw_screws HUB_POCKET_R)
HORN_POCKET_H = 1.95   # its depth from the horn face (head 1.65 + 0.3)
NUB_POCKET_R = 3.5     # idler-side pocket round the case's static centre nub (r 3.0, 0.55 proud of the idler face)
NUB_POCKET_H = 0.95
POST_HALF = 3.8        # square column half width: the horn screw heads (r 7, dk 5.7) clear its faces by 0.35
POST_CORNER_R = 0.6
LIFTER_SLEEVE_HALF = 5.5   # the lifter's keyed sleeve (square) half width above the bearing
LIFTER_SLEEVE_TOP = 405.6  # its top at neutral: + max lift stays 1.5 under the cross pin's bore in the column
SHOULDER_R, SHOULDER_H = 9.5, 1.2   # lifter shoulder over the inner race (61803 inner ring OD ~19.3)
TONGUE_HALF = 1.5      # the lifter's tongue (x) round the lifter pin
TONGUE_BOSS_R = 3.0
COLLAR_R_OUT = 15.5
COLLAR_LIP_R = 12.3    # the collar's bottom lip (and the cap) over the outer race's faces (outer ring 11.85 .. 13)
COLLAR_LIP_H = 1.2
FLOAT_CLEAR = 0.05     # the outer race in its x stadium: radial play (it slides along x, is held in y)
COLLAR_CAP_IN = 12.3
COLLAR_CAP_H = 1.2     # cap over the race: the lifter tongue's boss passes 1.3 over it with yaw
COLLAR_SCREW_R = 16.0  # the cap's 3 M2 screws about the yaw axis (outside the race's +x float)
COLLAR_SCREW_DEG = (90.0, 180.0, 270.0)
COLLAR_LUG_R = 3.0     # boss round each cap screw's sleeve (kit: 1.5 mm wall round the 3.0 sleeve)
COLLAR_SLEEVE_OD = 3.0
COLLAR_NUT_AF, COLLAR_NUT_M = 4.1, 1.6   # ISO 4032 M2 (s 4.0, m 1.6): pocket 0.1 over the flats
COLLAR_NUT_H = 2.0     # the lugs stand this far under the ring for the nut pocket
COLLAR_NUT_POCKET = 1.8
PRONG_X = (-12.9, -5.0)  # collar prongs (x); the slot runs over the arm pin's x drift + PIN_RUN_R
PRONG_HORN_Y = (22.8, 25.4)  # horn-side prong: 1.5 off the pitch case (y 21.3), THRUST to the arm (25.7)
PRONG_IDLER_T = 2.5    # idler-side prong thickness, THRUST from the idler arm
PRONG_WALL = 2.0       # prong material under the slot
ARM_T = 4.0
ARM_T_IDLER = 4.2      # the idler arm's heads (stack 2.5 + head 1.65) stay 0.15 under its face
ARM_HUB_R = 10.5       # 7 + 2.25 + 1.25 (2 lines): the torso shells' neck opening sits 0.13 over the concept arm's hub
ARM_TIP_R = 4.5
LINK_HALF = 6.7        # push link's x half width (between the head U's cheeks, THRUST each side)
LINK_EYE_R = 3.0
FORK_SLOT_HALF = 1.8   # the link's fork slot round the lifter tongue (THRUST)
FORK_SLOT_R = 3.5      # slot radius round the lifter pin (tongue boss + 0.5)
HEAD_U_X = (7.0, 10.5)     # head U cheeks (|x|): RUN outside the lifter's keyed sleeve, THRUST outside the link
HEAD_U_PIN_R = 4.5         # cheek boss round the cross pin and the crank pin
HEAD_U_BAR_Z = (419.3, 422.3)  # top bar: RUN over the column's top (r 3.8 about the cross pin)
HEAD_U_FRONT_Y = -10.0     # the cheeks' flat front face (the head carrier's rear face is 0.15 in front of it)
HEAD_U_BACK_Y = 8.3        # the top bar's rear face (the fan bridge plate starts at y 8.6)

# ---------------------------------------------------------------------------------------------- mounts
ANCHOR = json.loads((HERE / "neck_anchor.json").read_text())   # the chassis pad the torso builder fuses on (one source)
PAD_FACE_Y = float(ANCHOR["face_y_mm"])   # its rear face: the mounts' rear plates sit SEAT behind it
REAR_PLATE_T = 3.0     # the rear plates (pitch arm H, yaw flange) on the pad: the anchor sleeve (3.0) runs pad face -> head
MOUNT_PAD_R = 3.25     # boss round an M2 case screw on a mount plate (sleeve 1.75 + 1.5 wall; the case's middle band ~3.5 off)
PITCH_H_X = (-40.0, 3.0)   # horn-side arm of the pitch mount (x), over the case (and 1 mm past its bosses) on to the pad
PITCH_H_Z = (343.5, 366.0) # it stays RUN under the pitch arm's hub (367.5) and over the pad's root chamfer (343)
PITCH_I_X = (-40.0, -11.1)
PITCH_I_Z = (342.3, 350.2) # idler strip: over the front carrier's tab (342.0), under the case's front band (350.5)
PITCH_I_Y0 = -12.6         # its front face: STATIC behind the front power carrier (y -12.9)
PITCH_BAR_X = (-12.9, -11.1)  # the bar between the cases: STATIC to the pitch case, RUN to the yaw idler (x -9.6)
PITCH_BAR_Z = (342.3, 361.5)  # under the power supervisor's H4 nut (362.0)
YAW_BAR_X = (35.4, 38.2)   # the yaw mount's bar: 0.2 inside the shoulder STS3250's screw heads (x 38.4)
YAW_TOP_Z1 = 386.7         # top arm's upper face (the torso shells' inside is at z 389.3 above it): a 4.0 sleeve from the rim
YAW_TOP_X0 = 24.0
YAW_BOT_X0 = 27.8          # bottom arm starts past the case's idler-side band (x 19.5 .. 27.5)
YAW_BOT_Z0 = 347.6         # SEAT over the chassis deck (347.5)
YAW_FLANGE_X0 = 20.0
YAW_FLANGE_Z1 = 358.0
ANCHOR_SITES = [tuple(map(float, q)) for q in ANCHOR["sites_xz_mm"]]   # (x, z) of the pad's M3 inserts: 2 pitch, 2 yaw mount
YAW_IDLER_CLEAR_R = 9.6 + RUN    # cylinder about the yaw axis the chassis keeps clear of the yaw idler disc

PRINT_UP = {"neck_post": (0, 0, 1), "neck_lifter": (0, 0, 1), "neck_collar_lift": (0, 0, -1), "neck_collar_cap": (0, 0, 1),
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


def round_all(sol, r_cvx=R_CVX, r_ccv=R_CCV, where=None, what="part"):
    """Every sharp edge (kit sharp_edges: faces meeting at more than 20 deg) filleted, convex r_cvx / concave r_ccv: all in one
    OCC call when it builds, else the largest set found greedily; the rest is retried at half and a quarter of the radius. A
    fillet counts only when OCC returns a valid solid whose volume moves less than 2 % (OCC can return a 'valid' solid with a
    nonsense volume). Returns (solid, edges left sharp)."""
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
    print(f"{what}: {len(left)} sharp edges left, volume {sol.volume:.1f} -> {cur.volume:.1f} mm3", flush=True)
    return cur, left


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
    def __init__(self, name, solid, link, kind, sleeves=(), screws=(), envelope=(), notes=""):
        self.name, self.solid, self.link, self.kind = name, solid, link, kind
        self.sleeves, self.screws, self.envelope, self.notes = list(sleeves), list(screws), list(envelope), notes


def horn_holes(geo, servo, member):
    return [h for h in geo["holes"][servo] if h["member"] == member and not h.get("centre")]


def post(geo):
    ax, ay, zh = geo["ax"], geo["ay"], geo["z_h"]
    up = PRINT_UP["neck_post"]
    holes = horn_holes(geo, "yaw", "horn")
    stack = 3.0                                              # ISO 7380-1 M3x6: 6 - 0.5 - 2.5 (ankle_coupler_screws)
    hub_top = zh + stack
    hub = ext_z(circle(ax, ay, HUB_R), zh + SEAT, hub_top)
    col_face = K.fillet_2d(rect(ax - POST_HALF, ax + POST_HALF, ay - POST_HALF, ay + POST_HALF), POST_CORNER_R)
    col = ext_z(col_face, hub_top - 0.5, geo["pitch_z"])
    cap = ext_x(circle(ay, geo["pitch_z"], POST_HALF), ax - POST_HALF, ax + POST_HALF)
    body = fuse(hub, col, cap)
    body, _ = round_all(body, R_CVX, 0.3, what="neck_post")      # root rounds stay 0.3: the heads stand 0.35 off the column
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(holes):
        o = np.asarray(h["opening"], float)
        s, sl = sleeve_on(h, stack, "neck_post")
        sleeves += sl
        cuts.append(K.cyl(o - [0, 0, 1], o + [0, 0, stack + 1], s["od"] / 2))
        screws.append(screw_plan("neck_post_horn", h, stack, owning_link="neck_yaw", group="neck_post_horn", index=i))
    cuts.append(K.cyl((ax, ay, zh - 1), (ax, ay, zh + HORN_POCKET_H), HORN_POCKET_R))
    cuts.append(bore((ax - POST_HALF, ay, geo["pitch_z"]), (ax + POST_HALF, ay, geo["pitch_z"]), PIN_RUN_R, up))
    sol = cut(body, *cuts)
    return Part("neck_post", sol, "neck_yaw", "yaw", sleeves, screws,
                notes=f"hub r {HUB_R} on the yaw horn, column {2 * POST_HALF} square to the cross pin z {geo['pitch_z']}")


def lifter(geo):
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_lifter"]
    b = geo["bearing"]
    pin_y, pin_z = geo["ear_y"], geo["pin_z0"]
    seat = ext_z(circle(ax, ay, b["d"] / 2), L0, L0 + b["B"] + 0.3)
    shoulder = ext_z(circle(ax, ay, SHOULDER_R), L0 + b["B"], L0 + b["B"] + SHOULDER_H)
    top = L0 + b["B"] + SHOULDER_H
    sl_face = K.fillet_2d(rect(ax - LIFTER_SLEEVE_HALF, ax + LIFTER_SLEEVE_HALF, ay - LIFTER_SLEEVE_HALF, ay + LIFTER_SLEEVE_HALF), 1.5)
    sleeve = ext_z(sl_face, top - 0.3, LIFTER_SLEEVE_TOP)
    tongue_f = union2d(circle(pin_y, pin_z, TONGUE_BOSS_R), rect(pin_y, ay - LIFTER_SLEEVE_HALF + 0.5, top - 0.8, LIFTER_SLEEVE_TOP))  # 0.4 over the seal
    tongue = ext_x(tongue_f, ax - TONGUE_HALF, ax + TONGUE_HALF)
    body = fuse(seat, shoulder, sleeve, tongue)
    # the seat cylinder and the shoulder's underside (where the inner race sits) keep a 0.2 round at most: the race's chamfer
    seat_edge = lambda p: abs(p[2] - (L0 + b["B"])) < 0.05 and abs(math.hypot(p[0] - ax, p[1] - ay) - b["d"] / 2) < 0.05
    body, _ = round_all(body, R_CVX, R_CCV, where=lambda p: not seat_edge(p), what="neck_lifter")
    key = K.fillet_2d(rect(ax - POST_HALF - SLIDE, ax + POST_HALF + SLIDE, ay - POST_HALF - SLIDE, ay + POST_HALF + SLIDE),
                      POST_CORNER_R + SLIDE)
    cuts = [ext_z(key, L0 - 1, LIFTER_SLEEVE_TOP + 1),
            bore((ax - TONGUE_HALF, pin_y, pin_z), (ax + TONGUE_HALF, pin_y, pin_z), PIN_RUN_R, up)]
    sol = cut(body, *cuts)
    return Part("neck_lifter", sol, "neck_lifter", "lift_yaw",
                notes=f"bearing seat d {b['d']} z {L0}..{L0 + b['B']}, keyed sleeve to z {LIFTER_SLEEVE_TOP}, lifter pin ({pin_y}, {pin_z})")


def bearing(geo):
    b = geo["bearing"]
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    ring = cut(ext_z(circle(ax, ay, b["D"] / 2), L0, L0 + b["B"]), ext_z(circle(ax, ay, b["d"] / 2), L0 - 1, L0 + b["B"] + 1))
    return Part("neck_lift_bearing", ring, "neck_lifter", "lift_yaw", notes="61803-2RS 17 x 26 x 5 envelope")


def _stadium_z(cx0, cx1, cy, r, z0, z1):
    """A stadium along x (centres cx0 .. cx1 at y cy, radius r) extruded z0 .. z1: the outer race's x-float seat."""
    f = circle(cx0, cy, r) if cx1 - cx0 < 1e-6 else hull2((cx0, cy), r, (cx1, cy), r)
    return ext_z(f, z0, z1)


def collar_cap_screws(geo):
    """(x, y) of the cap screws at neutral (collar frame): COLLAR_SCREW_R about the yaw axis at COLLAR_SCREW_DEG."""
    return [(geo["ax"] + COLLAR_SCREW_R * math.cos(math.radians(a)), geo["ay"] + COLLAR_SCREW_R * math.sin(math.radians(a)))
            for a in COLLAR_SCREW_DEG]


def collar(geo):
    """Y: the ring round the bearing's outer race forks into the two prongs; with the two arms pinned to it the collar is the
    bar of the pitch U (horn arm + idler arm). The arm pins' arc drifts the collar along x (pin_x_range); the outer race floats
    in an x stadium of the ring (FLOAT_CLEAR in y) between the ring's bottom lip and the cap (neck_collar_cap)."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_collar_lift"]
    b = geo["bearing"]
    z0, z1 = L0 - COLLAR_LIP_H, L0 + b["B"]
    drift = geo["pin_x_range"][1] - geo["pin_x_range"][0]         # the race moves +x in the collar's frame by this much
    lugs = [ext_z(circle(x, y, COLLAR_LUG_R), z0 - COLLAR_NUT_H, z1) for x, y in collar_cap_screws(geo)]
    ring = ext_z(circle(ax, ay, COLLAR_R_OUT), z0, z1)
    pz = geo["pitch_z_out"]
    x0, x1 = PRONG_X
    zbot = pz - PIN_RUN_R - PRONG_WALL
    yh0, yh1 = PRONG_HORN_Y
    yi0, yi1 = geo["idler_arm_y"][1] + THRUST, geo["idler_arm_y"][1] + THRUST + PRONG_IDLER_T
    parts = [ring] + lugs
    for (ya, yb) in ((yh0, yh1), (yi0, yi1)):
        prong = ext_y(K.fillet_2d(rect(x0, x1, zbot, z1), 2.0), ya, yb)
        yr = ay + (1 if ya > ay else -1) * (COLLAR_R_OUT - 4.0)
        web = box(x0, x1, min(ya, yr), max(yb, yr), z0, z1)
        parts += [prong, web]
    body = fuse(*parts)
    body, _ = round_all(body, R_CVX, 1.2, what="neck_collar_lift")
    r_seat = b["D"] / 2 + FLOAT_CLEAR
    cuts = [_stadium_z(ax, ax + drift + 0.05, ay, r_seat, L0, z1 + 1),
            _stadium_z(ax, ax + drift + 0.05, ay, COLLAR_LIP_R, z0 - 1, z1 + 1)]
    xp = geo["prong_x"]
    for (ya, yb) in ((yh0, yh1), (yi0, yi1)):
        cuts.append(bore((xp, ya, pz), (xp, yb, pz), PIN_RUN_R, up))
    sleeves, screws = [], []
    s = SS.shop_sleeve("M2", z1 + COLLAR_CAP_H - (z0 - COLLAR_NUT_H + COLLAR_NUT_POCKET), COLLAR_SLEEVE_OD)
    for i, (x, y) in enumerate(collar_cap_screws(geo)):
        zn = z0 - COLLAR_NUT_H + COLLAR_NUT_POCKET                 # the nut's top: the sleeve stands on it
        cuts.append(K.cyl((x, y, zn - 0.01), (x, y, z1 + 1), s["od"] / 2))
        cuts.append(hex_pocket(x, y, z0 - COLLAR_NUT_H - 1, zn, COLLAR_NUT_AF))
        sleeves.append(((x, y, zn), (x, y, zn + s["length"]), s["od"], s["id"]))
        hole = dict(hole_id=f"neck_collar_cap_nut_{i}", thread="M2", opening=[x, y, zn], axis_out=[0.0, 0.0, 1.0],
                    depth_mm=COLLAR_NUT_M, reference_engagement_mm=COLLAR_NUT_M, terminal_material="steel nut", seat_mm=0.0)
        screws.append(screw_plan("neck_collar_cap", hole, s["length"], owning_link="neck_lift", group="neck_collar_cap",
                                 index=i, depth=COLLAR_NUT_M + 2.0, ref=COLLAR_NUT_M))
    sol = cut(body, *cuts)
    return Part("neck_collar_lift", sol, "neck_lift", "lift", sleeves, screws,
                notes=f"ring r {COLLAR_LIP_R}..{COLLAR_R_OUT} z {z0}..{z1}, race float {drift:.2f} mm in x; prongs x {x0}..{x1}, "
                      f"horn y {yh0}..{yh1}, idler y {yi0:.2f}..{yi1:.2f}, pin bores at x {xp}")


def hex_pocket(x, y, z0, z1, af):
    """A hex nut pocket (across flats af, flats facing +-y) along z from z0 to z1."""
    r = af / math.sqrt(3.0)
    return ext_z(poly(*[(x + r * math.cos(math.radians(60 * k)), y + r * math.sin(math.radians(60 * k))) for k in range(6)]), z0, z1)


def collar_cap(geo):
    """The collar's top lip as a ring on the ring's top face over the outer race (COLLAR_CAP_IN): it holds the race down when
    the arms pull the head chin-down. Three M2 through the cap, the pressed sleeves of the collar and their nuts under the lugs."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    b = geo["bearing"]
    z1 = L0 + b["B"]
    drift = geo["pin_x_range"][1] - geo["pin_x_range"][0]
    ring = ext_z(circle(ax, ay, COLLAR_R_OUT), z1, z1 + COLLAR_CAP_H)
    lugs = [ext_z(circle(x, y, COLLAR_LUG_R), z1, z1 + COLLAR_CAP_H) for x, y in collar_cap_screws(geo)]
    body = fuse(ring, *lugs)
    body = cut(body, _stadium_z(ax, ax + drift + 0.05, ay, COLLAR_CAP_IN, z1 - 1, z1 + COLLAR_CAP_H + 1))
    body, _ = round_all(body, R_CVX, R_CCV, where=lambda p: p[2] > z1 + 0.05, what="neck_collar_cap")
    cuts = []
    import screw_plan as SPL
    dk = SPL.standards()["head_types"]["ISO 7380-1"]["M2"]["dk"]
    zn = L0 - COLLAR_LIP_H - COLLAR_NUT_H + COLLAR_NUT_POCKET
    s = SS.shop_sleeve("M2", z1 + COLLAR_CAP_H - zn, COLLAR_SLEEVE_OD)
    for x, y in collar_cap_screws(geo):
        cuts.append(K.cyl((x, y, z1 - 1), (x, y, z1 + COLLAR_CAP_H + 1), s["od"] / 2))
        cuts.append(K.cyl((x, y, zn + s["length"]), (x, y, z1 + COLLAR_CAP_H + 1), dk / 2 + 0.3))
    sol = cut(body, *cuts)
    return Part("neck_collar_cap", sol, "neck_lift", "lift",
                notes=f"ring r {COLLAR_CAP_IN}..{COLLAR_R_OUT} z {z1}..{z1 + COLLAR_CAP_H} over the outer race")


def arm(geo, side):
    up = PRINT_UP[f"neck_pitch_arm_{side}"]
    xp, zp = geo["pitch_x"], geo["pitch_z_out"]
    member = "horn" if side == "horn" else "idler"
    holes = horn_holes(geo, "pitch", member)
    face = geo["pitch_horn_y"] if side == "horn" else geo["pitch_idler_y"]
    sgn = 1.0 if side == "horn" else -1.0
    y_in = face + sgn * SEAT
    y_out = y_in + sgn * (ARM_T if side == "horn" else ARM_T_IDLER)
    outline = hull2((xp, zp), ARM_HUB_R, (geo["prong_x"], zp), ARM_TIP_R)
    body = ext_y(outline, y_in, y_out)
    body, _ = round_all(body, R_CVX, R_CCV, what=f"neck_pitch_arm_{side}")
    ref = holes[0]["reference_engagement_mm"]
    stack = 2.0 if side == "horn" else 2.5                       # M3x5: horn 5 - 0.5 - 2.5; idler 2.0 of its 2.2 (a 2.0 stack ran 0.3 past it)
    cuts, sleeves, screws = [], [], []
    import screw_plan as SPL
    dk = SPL.standards()["head_types"]["ISO 7380-1"]["M3"]["dk"]
    for i, h in enumerate(holes):
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        s, sl = sleeve_on(h, stack, f"neck_pitch_arm_{side}")
        sleeves += sl
        cuts.append(K.cyl(o - a, o + a * (stack + 0.01), s["od"] / 2))
        cuts.append(K.cyl(o + a * s["length"] * s["pieces"], o + a * (ARM_T_IDLER + SEAT + 1.0), dk / 2 + 0.25))      # head counterbore
        screws.append(screw_plan(f"neck_pitch_arm_{side}", h, s["length"] * s["pieces"], owning_link="neck_pitch_arms",
                                 group=f"neck_pitch_arm_{side}", index=i))
    c = np.array([xp, face, zp])
    a = np.array([0.0, sgn, 0.0])
    if side == "horn":
        cuts.append(K.cyl(c - a, c + a * HORN_POCKET_H, HORN_POCKET_R))
    else:
        cuts.append(K.cyl(c - a, c + a * (SEAT + 0.45 + 0.5), NUB_POCKET_R))
    cuts.append(K.cyl((geo["prong_x"], y_in - 1, zp), (geo["prong_x"], y_out + 1, zp), PIN_PRESS_R))
    sol = cut(body, *cuts)
    return Part(f"neck_pitch_arm_{side}", sol, "neck_pitch_arms", "fork", sleeves, screws,
                notes=f"y {min(y_in, y_out):.2f}..{max(y_in, y_out):.2f}, hub r {ARM_HUB_R}, pin at x {geo['prong_x']}")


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
    return Part("neck_push_link", sol, "neck_push_link", "link",
                notes=f"eyes ({py}, {pz}) and ({cy}, {cz}), {2 * LINK_HALF} wide, fork slot {2 * FORK_SLOT_HALF}")


def head_u(geo):
    ax, ay, pz = geo["ax"], geo["ay"], geo["pitch_z"]
    cy = geo["crank_y0"]
    up = PRINT_UP["neck_head_u"]
    zb0, zb1 = HEAD_U_BAR_Z
    prof = union2d(hull2((ay, pz), HEAD_U_PIN_R, (cy, pz), HEAD_U_PIN_R),
                   rect(HEAD_U_FRONT_Y, HEAD_U_BACK_Y, zb0 - 1.0, zb1),
                   rect(HEAD_U_FRONT_Y, cy, pz - HEAD_U_PIN_R, zb1))
    prof = K.fillet_2d(prof, 1.5)
    xi, xo = HEAD_U_X
    # one extrusion of the cheek outline across the U, the gap between the cheeks cut out under the bar (its two inner
    # corners rounded in the cutter's profile), so cheeks and bar share one outline
    body = ext_x(prof, ax - xo, ax + xo)
    gap = ext_x(rect(HEAD_U_FRONT_Y - 5, HEAD_U_BACK_Y + 5, pz - 20, zb0), ax - xi, ax + xi)
    body = cut(body, gap)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_head_u")
    cuts = [bore((ax - xo, ay, pz), (ax + xo, ay, pz), PIN_PRESS_R, up),
            bore((ax - xo, cy, pz), (ax + xo, cy, pz), PIN_PRESS_R, up)]
    sol = cut(body, *cuts)
    return Part("neck_head_u", sol, "head", "head",
                notes=f"cheeks |x| {xi}..{xo}, cross pin ({ay}, {pz}), crank pin ({cy}, {pz}), front face y {HEAD_U_FRONT_Y}")


def _case_pads(geo, servo, labels, plate_face, sgn_out, part, up, stack_of, group="case"):
    """Bosses (MOUNT_PAD_R) on the mount plate down to SEAT off the case face at each hole, the sleeve bores, sleeves and screws.
    plate_face: the plate's inner face coordinate along the hole axis."""
    pads, cuts, sleeves, screws = [], [], [], []
    for i, lab in enumerate(labels):
        h = next(q for q in geo["holes"][servo] if q["hole_id"] == lab)
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        seat = o + a * h["seat_mm"]
        pads.append(K.cyl(seat + a * SEAT, seat + a * (_along(plate_face, seat, a) + 0.5), MOUNT_PAD_R))
        s, sl = sleeve_on(h, stack_of(h), part)
        sleeves += sl
        L = s["length"] * s["pieces"]
        end = seat + a * L                                             # the head seats on the sleeve's end
        cuts.append(bore(seat - a * 0.5, end, s["od"] / 2, up, over=0.0))
        cuts.append(bore(end, end + a * 8.0, 2.2, up, over=0.0))       # head counterbore / clearance out of the plate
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
    hole_i = next(q for q in geo["holes"]["pitch"] if q["hole_id"] == geo["pitch_idler_hole"])
    face_i = float(np.asarray(hole_i["opening"])[1] + np.asarray(hole_i["axis_out"])[1] * hole_i["seat_mm"])
    y_i1 = face_i - SEAT
    I = ext_y(K.fillet_2d(rect(*PITCH_I_X, *PITCH_I_Z), 1.5), PITCH_I_Y0, y_i1)
    bar = box(*PITCH_BAR_X, PITCH_I_Y0, y_h1, *PITCH_BAR_Z)
    env = [grown((PITCH_H_X[0], y_h0, PITCH_H_Z[0]), (PITCH_H_X[1], y_h1, PITCH_H_Z[1]), keep_y0=PAD_FACE_Y + 0.02),
           grown((PITCH_I_X[0], PITCH_I_Y0, PITCH_I_Z[0]), (PITCH_I_X[1], y_i1, PITCH_I_Z[1])),
           grown((PITCH_BAR_X[0], PITCH_I_Y0, PITCH_BAR_Z[0]), (PITCH_BAR_X[1], y_h1, PITCH_BAR_Z[1]))]
    pads_h, cuts_h, sl_h, sc_h = _case_pads(geo, "pitch", geo["pitch_horn_holes"], y_h0, 1, "neck_pitch_mount", up,
                                            lambda h: _along(y_h1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_horn")
    pads_i, cuts_i, sl_i, sc_i = _case_pads(geo, "pitch", [geo["pitch_idler_hole"]], y_i1, -1, "neck_pitch_mount", up,
                                            lambda h: _along(PITCH_I_Y0, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_idler")
    body = fuse(H, I, bar, *pads_h, *pads_i)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_pitch_mount")
    ca, sa, sca = _anchor(geo, [x for x, _ in ANCHOR_SITES[:2]], "neck_pitch_mount", up)
    sol = cut(body, *cuts_h, *cuts_i, *ca)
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
    top_z0 = band_top + STATIC
    ty0 = min(y0, min(float(np.asarray(next(q for q in geo["holes"]["yaw"] if q["hole_id"] == l)["opening"])[1]) for l in geo["yaw_top_holes"]) - MOUNT_PAD_R - 0.5)
    ty1 = max(y1, max(float(np.asarray(next(q for q in geo["holes"]["yaw"] if q["hole_id"] == l)["opening"])[1]) for l in geo["yaw_top_holes"]) + MOUNT_PAD_R + 0.5)
    top = ext_z(K.fillet_2d(rect(YAW_TOP_X0, YAW_BAR_X[1], ty0, ty1), 2.0), top_z0, YAW_TOP_Z1)
    bot = ext_z(K.fillet_2d(rect(YAW_BOT_X0, YAW_BAR_X[1], y0, case[1][1]), 2.0), YAW_BOT_Z0, bot_face - SEAT)
    y_f0 = PAD_FACE_Y + SEAT
    y_f1 = y_f0 + REAR_PLATE_T - SEAT
    bar = box(*YAW_BAR_X, min(y0, ty0), y_f1, YAW_BOT_Z0, YAW_TOP_Z1)
    flange = ext_y(K.fillet_2d(rect(YAW_FLANGE_X0, YAW_BAR_X[1], YAW_BOT_Z0, YAW_FLANGE_Z1), 2.0), y_f0, y_f1)
    env = [grown((YAW_TOP_X0, ty0, top_z0), (YAW_BAR_X[1], ty1, YAW_TOP_Z1)),
           grown((YAW_BOT_X0, y0, YAW_BOT_Z0), (YAW_BAR_X[1], case[1][1], bot_face - SEAT)),
           grown((YAW_BAR_X[0], min(y0, ty0), YAW_BOT_Z0), (YAW_BAR_X[1], y_f1, YAW_TOP_Z1)),
           grown((YAW_FLANGE_X0, y_f0, YAW_BOT_Z0), (YAW_BAR_X[1], y_f1, YAW_FLANGE_Z1), keep_y0=PAD_FACE_Y + 0.02)]
    pads_t, cuts_t, sl_t, sc_t = _case_pads(geo, "yaw", geo["yaw_top_holes"], top_z0, 1, "neck_yaw_mount", up,
                                            lambda h: _along(YAW_TOP_Z1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_top")
    # bottom: the heads sit in counterbores inside the arm (the chassis deck is under it): the sleeve's shop length
    # 2.0 from the case face (M2x5: 2.5 of the 2.8 mm modelled hole); the chassis pocket takes the head under the arm
    pads_b, cuts_b, sl_b, sc_b = _case_pads(geo, "yaw", geo["yaw_bottom_holes"], bot_face - SEAT, -1, "neck_yaw_mount", up,
                                            lambda h: 2.0, group="case_bottom")
    body = fuse(top, bot, bar, flange, *pads_t)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_yaw_mount")
    ca, sa, sca = _anchor(geo, [x for x, _ in ANCHOR_SITES[2:]], "neck_yaw_mount", up)
    sol = cut(body, *cuts_t, *cuts_b, *ca)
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
    parts = [post(geo), lifter(geo), bearing(geo), collar(geo), collar_cap(geo), arm(geo, "horn"), arm(geo, "idler"), push_link(geo),
             head_u(geo), yaw_mount(geo), pitch_mount(geo)]
    return {p.name: p for p in parts}
