"""Shin frame (R/L_shin_combined): screwed to both flanges of the knee ST3025 output wheel, as the ankle coupler is to the
ankle wheel (ankle_coupler_screws.py, Idle T-kmcn4j).

When motor_refit.py put the Waveshare ST3025 at the knee it dropped the r1 horn screws: the shin frame kept 8 steel sleeves
on the wheel's bolt circles (2.0 long, ending 2.15 mm short of the horn flange on the horn hub's plane and 0.2 mm short of
the idler face) and only the knee cap's M3x8 (thigh_shell.py cap_mount, the back idler hole) went into the wheel. This script
edits the refit STEP with the exact B-rep operations of the ankle (cad_ops), every hole position from the standard-part
definition of the registered knee wheel (robot/actuators/interfaces/standard-parts.json):

  holes     the knee wheel registers as the whole output (interfaces.instances, two-way RMS since T-4r6499; it was the horn
            alone), and the idler holes are the registration applied to the idler rows of the same definition. The four holes of
            a flange are a 4-fold pattern, so the registration's turn sets which label lies where: holes are chosen by place
            (the cap's: cap_hole, CAP_TOWARD; the empty horn hole: the hub channel) and the labels only name them.
  screws    ISO 7380-1 M3 on three horn holes (right: ST3025.horn+z.1, .2, .4, tapped through the 2.95 flange) and on three
            idler holes (right: ST3025.idler-z.1, .2, .4, tapped through 3.5); the back idler hole (y 11, z 123; right
            ST3025.idler-z.3) keeps the knee cap's M3x8 and its stack (owner-approved cap: its sleeve on the frame's sleeve end at
            CAP_FACE_X is not moved). The length is the longest standard
            length whose reference-engagement window (screw_plan: stack = L - point - reference engagement) fits between the
            wheel face and the frame plate's outer face (the plate is not thickened); the sleeve is the set tube that fills
            that stack from the measured wheel face (hardware_set.tube: never longer), the head seat sits on the sleeve end and
            screw_plan.choose_length takes the final length (a set length) and engagement from that stack.
  sleeves   the hardware set's M3 tubes 4.5 x 3.1 (robot/body/standard-hardware/hardware-set.json) from the wheel face to the head
            seat; the cap hole's sleeve stays where it was (the cap's sleeve stands on its end), a set 4.5 x 3.1 x 2.
  rings     a printed ring about the knee axis from each plate to the measured flange face (the plates stood off the faces:
            horn side 2.15 mm, the horn hub's height; idler side 0.2 mm), so every sleeve ends on the flange face; the horn
            ring stays HUB_CLEAR off the hub, both stay RING_INSET inside the plate disc's outline. A sleeve whose head seat would
            leave less than MIN_FLOOR of plate (the horn side's 2.5 left 0.35 mm over the hub's room) takes the shortest
            set tube length that leaves it. The idler ring prints (up +x) on a saddle (SADDLE): the plate's outline
            moved inward to the knee case's face, below the axis and clear of the wheel, joining the frame's walls.
  pockets   a pocket of the press tip's radius (press_lib TIP_D / 2 + clearance) around each head from the head seat outward
            (hex-key access and press-tool path in one cut); where it reaches the knee disc's outline (r 10.5 against the head
            pocket's 11.05) it runs on radially as a slot of its own width through the rim (no feather edge).
  centre    each plate's central hole is closed to WHEEL_CENTRE_R (the horn and idler centre screws stay reachable).
  channel   the frame slides onto the wheel along HUB_SLIDE (+y, step p025) and the horn hub (r 4.0, 2.0 tall) sweeps through the
            horn-side ring on the way: a channel of hub radius + HUB_CHANNEL_CLEAR through the ring, from the flange face to the
            plate face, open along the slide; the one horn hole it crosses (the back one, R and L horn+z.3) gets no screw and no sleeve and
            the frame's old bore there is filled (owner 2026-12-09, candidate D).

The ankle-pitch case (Idle T-ca72v4): the frame's two cheeks carry the ankle-pitch ST3025 case (pads on both case faces, motor
refit), and no screw held it: the motor refit drilled six M2 holes into the lateral cheek on a guessed pattern (two of them on
ST3025.case+z.1 / .2, four on no hole of the case) and the r1 C047 cheek screws (B13R14_raised_B11_*_PA2x6_proposal_*, 8 per leg,
3 of them copies of the _0 site) stayed in the manifest on the old C047 case's sites, where the ST3025 has no hole. Same recipe as
the knee, along x, on the defined holes of the registered case (screw_plan.hole_positions):
  holes     ANKLE_GROUPS: two case holes per cheek, the ones the cheek covers with sound material and clear of the shin back cover's
            PA2x8 pilots (y 12, z 74.5 / 81, both cheeks): lateral ST3025.case+z.3 / +z.4, medial case-z.1 / -z.3 (case+z.5,
            -z.2 and -z.4 lie within 1.1 mm of a cover pilot; +z.1 / +z.2 break the cheek's chamfered top corners, 68-74 % of a
            sleeve ring in material).
  screws    ISO 7380-1 M2, the longest set length whose reference-engagement window ends inside the cheek's outer face.
  sleeves   the hardware set's M2 tube 3.5 x 2.1 from the cheek's inner face (it stands the case's slide-in clearance off the
            case face; the clamp closes it) toward the head seat, with up to two ISO 7092 M2 washers 0.3 on its end: the
            shortest set stack (`ankle_stack`) that leaves ANKLE_TIP_CLEAR of tip clearance in the blind hole once the gap is
            closed and keeps the seat inside the cheek (hardware set, T-g66znp). Lateral: tube 8, M2x12, 3.5 engaged, tip 0.5
            in the 4.5 hole (as before). Medial: tube 6 + 2 washers = 6.6 (was a 6.5 shop sleeve), M2x10, 2.9 engaged (3.0
            before), tip 0.6 in the 4.0 hole (0.5 before), the head seat 0.1 mm further out; a tube 6 alone would run the M2x10's
            tip to the hole bottom (0.0), tube 6 + one washer leaves 0.3, the M2x8 on tube 6 engages 1.5. The 0.5 M3 washer would
            give 6.5 exactly, but its 3.2 hole under the M2 head (dk 3.5-3.8) leaves a 0.15-0.3 mm rim and floats 0.6 on the
            shank. Where washers lie on the tube they sit in a recess of their own diameter (+ clearance) down to the tube's
            end; the medial head seat lies 0.025 mm inside the cheek's face, so there is no head pocket (POCKET_MIN_DEPTH).
  pockets   as the knee: the press tip's radius around each head from the seat outward; where it would end within SLOT_WITHIN of
            an edge of the cheek it runs on as a slot ANKLE_SLOT_PAST past that edge.
  stale     the guessed M2 pattern is omitted in motor_refit.py. The r1 cheek screws leave the composed manifest (add_parts), and
            their two 3.6 mm sleeves (inner cheek, z 93.75) leave the sleeve set and locate the plugs that restore the printed cheek.
            Their own holes (dia 3.6, lateral with a 4.5 counterbore; STALE_HOLES of them still open) are filled as well, and the
            ankle sweep is cut again through the fill: the two lower ones broke into the sweep (a 0.05 mm wall, walls check).

The L parts are the mirror (x -> -x) of the R ones, as in the motor refit; the L screws are the mirrored R screws, each matched
to the L wheel's / L case's own registered hole.

  recreate:  .venv/bin/python -B robot/body/motor-refit/knee_shin_screws.py build   (parts + records.json in OUT)
  compose:   add_parts (knee_shin_screws.bom.yaml compose entry knee-shin-screws, stage roll-flip)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import cad_ops as C  # noqa: E402
import motor_refit as MR  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): sleeve tubes, screw lengths, the ISO 7092 M2 washer
CFG = BOM_CONFIG.section("knee-shin-screws")   # configured values: robot/body/motor-refit/knee_shin_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/knee-shin-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
PART, SLEEVES, WHEEL = CFG["PART"], CFG["SLEEVES"], CFG["WHEEL"]
STANDARD = CFG["STANDARD"]
GROUPS = CFG["GROUPS"]
CAP_TOWARD = np.asarray(CFG["CAP_TOWARD"], float)
HARDWARE = HS.load()
HEAD = HARDWARE["screws"]["head"]
TUBES = HARDWARE["tubes"]
SLEEVE_OD, SLEEVE_ID = TUBES["sizes"]["M3"]["outer_dia_mm"], TUBES["sizes"]["M3"]["inner_dia_mm"]
SET_SCREWS = HARDWARE["screws"]["lengths_mm"]
WASHER_LINE = HS.bom_line("hw:M2-washer-ISO-7092")
WASHER = WASHER_LINE["spec"]
KNEE_WASHER_LINE = HS.bom_line("hw:M3-washer-ISO-7092")   # ISO 7092 M3 (3.2 / 6.0 x 0.5): on the knee horn screws' tubes
KNEE_WASHER = KNEE_WASHER_LINE["spec"]
KNEE_WASHER_PART, WASHER_TOL = CFG["KNEE_WASHER_PART"], CFG["WASHER_TOL"]
TIP_R = CFG["TIP_R"]
FILLET_R = CFG["FILLET_R"]
POCKET_TOP = CFG["POCKET_TOP"]
HUB_CLEAR = CFG["HUB_CLEAR"]
RING_INSET = CFG["RING_INSET"]
RING_EMBED = CFG["RING_EMBED"]
CENTRE_OLD_R = CFG["CENTRE_OLD_R"]
SLOT_WITHIN = CFG["SLOT_WITHIN"]
WHEEL_CENTRE_R = CFG["WHEEL_CENTRE_R"]
HUB_SLIDE = CFG["HUB_SLIDE"]
HUB_CHANNEL_CLEAR = CFG["HUB_CHANNEL_CLEAR"]
ANKLE_CASE = CFG["ANKLE_CASE"]
ANKLE_GROUPS = CFG["ANKLE_GROUPS"]
ANKLE_SLEEVE_OD, ANKLE_SLEEVE_ID = TUBES["sizes"]["M2"]["outer_dia_mm"], TUBES["sizes"]["M2"]["inner_dia_mm"]
ANKLE_TIP_CLEAR, MAX_WASHERS, WASHER_PART = CFG["ANKLE_TIP_CLEAR"], CFG["MAX_WASHERS"], CFG["WASHER_PART"]
WASHER_RECESS_CLEAR, POCKET_MIN_DEPTH = CFG["WASHER_RECESS_CLEAR"], CFG["POCKET_MIN_DEPTH"]
ANKLE_SLOT_PAST = CFG["ANKLE_SLOT_PAST"]
STALE_SCREWS = CFG["STALE_SCREWS"]
STALE_SLEEVE_OD = CFG["STALE_SLEEVE_OD"]
STALE_RECESS_D = CFG["STALE_RECESS_D"]
MIN_FLOOR = CFG["MIN_FLOOR"]
SLEEVE_SET_LENGTHS = TUBES["lengths_mm"]
KNEE_CASE, SADDLE = CFG["KNEE_CASE"], CFG["SADDLE"]
WINDOW_R, WINDOW_ROUND = CFG["WINDOW_R"], CFG["WINDOW_ROUND"]
STALE_HOLES = CFG["STALE_HOLES"]
EDGE_ROUND, ROUND_UP, ROUND_SKIP = CFG["EDGE_ROUND"], CFG["ROUND_UP"], CFG["ROUND_SKIP"]
ROUND_CHUNK, ROUND_CPU_S, ROUND_CPU_ALONE_S, ROUND_SCALES = CFG["ROUND_CHUNK"], CFG["ROUND_CPU_S"], CFG["ROUND_CPU_ALONE_S"], CFG["ROUND_SCALES"]
ROUND_MIN_LEN, ROUND_KEEP, ROUND_STEP_MAX_MB = CFG["ROUND_MIN_LEN"], CFG["ROUND_KEEP"], CFG["ROUND_STEP_MAX_MB"]
LUG_SKIN = CFG["LUG_SKIN"]


def set_tube(thread, span):
    """The set tube for a span (hardware_set.tube) as the dict the shop sleeves gave (screw, od, id, length, pieces, recess, span)."""
    t = HS.tube(thread, span)
    bom = HS.bom_line(t["line"])
    spec = bom["spec"]
    return dict(screw=thread, od=spec["outer_dia_mm"], id=spec["inner_dia_mm"], length=float(spec["length_mm"]),
                pieces=t["pieces"], recess=t["recess"], span=t["span"], line=t["line"], bom=bom)


def ankle_stack(L, depth, most):
    """The set M2 clamp stack under an ankle-case screw of length L into a blind hole `depth` deep: one set tube and 0..MAX_WASHERS
    ISO 7092 M2 washers on its end, the shortest that leaves ANKLE_TIP_CLEAR between the screw's end and the hole bottom with the
    slide-in gap closed (the most engagement) and is not longer than `most` (the cheek's inner face to its outer face); fewer
    washers first. -> the set_tube dict with washers, washer_mm and span (tube + washers)."""
    t = WASHER["thickness_mm"]
    c = sorted((round(Lt + k * t, 6), k, float(Lt)) for Lt in SLEEVE_SET_LENGTHS for k in range(MAX_WASHERS + 1)
               if depth - (L - (Lt + k * t)) >= ANKLE_TIP_CLEAR - 1e-6 and Lt + k * t <= most + 1e-6)
    assert c, f"no set M2 stack under an M2x{L:g} in a {depth} mm hole within {most:.3f} mm"
    span, k, Lt = c[0]
    ss = set_tube("M2", Lt)
    ss.update(washers=k, washer_mm=round(k * t, 3), span=round(span, 3))
    return ss


def washer_ring_x(a, b, y, z, spec=WASHER):
    """An ISO 7092 washer (spec: the hardware set's line spec, M2 by default) on the axis along x at (y, z), from x a to b."""
    a, b = sorted((a, b))
    return C.cut(C.cylinder((a, y, z), (b, y, z), spec["outer_dia_mm"] / 2.0),
                 C.cylinder((a - 0.5, y, z), (b + 0.5, y, z), spec["inner_dia_mm"] / 2.0))


def C_mesh(shape, tol=0.02):
    """trimesh of an OCC shape (a washer, for the edge classifier's neighbours)."""
    import trimesh
    from build123d import Solid
    v, f = Solid(shape).tessellate(tol, 0.2)
    return trimesh.Trimesh(np.array([(q.X, q.Y, q.Z) for q in v]), np.array(f), process=True)


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def axis_ring(xa, xb, cy, cz, r_in, r_out):
    """Annulus about the knee axis (along x) from xa to xb; seams at 45 deg between the hole axes (ankle_coupler_screws.axis_cylinder)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    xa, xb = sorted((float(xa), float(xb)))
    cyl = lambda r, a, b: BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(a, cy, cz), gp_Dir(1, 0, 0), gp_Dir(0, 1, 1)), float(r), float(b - a)).Shape()
    outer = cyl(r_out, xa, xb)
    return C.cut(outer, cyl(r_in, xa - 1.0, xb + 1.0)) if r_in > 0 else outer


def slide_side(cy, cz, p, half_w):
    """True when the point p (y, z) lies on the slide-on side of the axis (cy, cz), within half_w of the line along HUB_SLIDE."""
    d = np.asarray(HUB_SLIDE, float)[1:]; d = d / np.linalg.norm(d)
    u = np.asarray(p, float) - [cy, cz]
    return float(u @ d) > 0 and abs(float(u @ [-d[1], d[0]])) < half_w


def hub_channel(xa, xb, cy, cz, r, length=30.0):
    """The horn hub's sweep while the frame slides on along HUB_SLIDE: a cylinder of radius r about the axis between xa and xb,
    run out along the slide direction as a strip of its own width (design kit: a hub that passes a clamping ring)."""
    d = np.array([0.0, *np.asarray(HUB_SLIDE, float)[1:]]); d /= np.linalg.norm(d)
    perp = np.array([0.0, -d[2], d[1]])
    a, b = np.array([xa, cy, cz]) - perp * r, np.array([xb, cy, cz]) + perp * r + d * length
    return C.fuse(C.box(np.minimum(a, b), np.maximum(a, b)), C.cylinder((xa, cy, cz), (xb, cy, cz), r))


def pocket_along_x(x_seat, s, y, z, x_end, r, fr, out=None):
    """Pocket cutter along x: cylinder r from the head seat x_seat outward to x_end, its edge at the seat rounded by fr (none at
    fr 0: a plain floor, where the floor lies inside the knee ring and a round there would run out against the ring). With
    out = (unit radial direction in y-z, length): the pocket runs on radially as a slot of the same width past the plate's outline,
    so where it breaks through the knee disc's rim its walls meet the outline steeply (a round pocket nearly tangent to the outline
    left 0.05 mm feather edges there)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    cyl = C.cylinder((x_seat, y, z), (x_end, y, z), r)
    if out is not None:
        (uy, uz), L = out
        n = np.array([np.sign(x_end - x_seat), 0.0, 0.0]); u = np.array([0.0, uy, uz]); v = np.cross(n, u)
        o = np.array([x_seat, y, z]) - v * r
        box = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*o), gp_Dir(*n), gp_Dir(*u)), float(L), float(2 * r), float(abs(x_end - x_seat))).Shape()
        cyl = C.fuse(cyl, box)
    if fr <= 0:
        return cyl
    mk = BRepFilletAPI_MakeFillet(cyl)
    ex = TopExp_Explorer(cyl, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current()); c = BRepAdaptor_Curve(e)
        mid = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if abs(c.Value(c.FirstParameter()).X() - x_seat) < 1e-6 and abs(mid.X() - x_seat) < 1e-6:
            mk.Add(fr, e)
        ex.Next()
    mk.Build()
    assert mk.IsDone()
    return mk.Shape()


def wheel_face(mesh, opening, axis_out, ring=3.0, n=8):
    """x of the flange face around a hole: median of the first hit of axial rays on a ring around the hole opening."""
    a = np.asarray(axis_out, float); o = np.asarray(opening, float)
    pts = [o + np.array([0.0, ring * np.cos(t), ring * np.sin(t)]) + a * 8.0 for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    loc, _, _ = mesh.ray.intersects_location(pts, [-a] * n, multiple_hits=False)
    return float(np.median(loc[:, 0]))


def wheel_holes(iface, side):
    """Every mount hole (horn and idler, not the centres) of the registered knee wheel, body frame: the instance transform
    applied to the standard part's rows (the instance registers as the whole output; see the module doc)."""
    defs = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"][STANDARD]
    inst = next(i for i in iface["instances"] if i["part"] == side + WHEEL)
    T = np.asarray(inst["transform"], float)
    out = {}
    for h in defs["mount_holes"]:
        if h["member"] in GROUPS and not h.get("centre"):
            a = T[:3, :3] @ np.asarray(h["axis_out"], float)
            out[h["hole_id"]] = dict(label=h["hole_id"], member=h["member"], thread=h["thread"],
                                     opening=T[:3, :3] @ np.asarray(h["opening_mm"], float) + T[:3, 3], axis_out=a / np.linalg.norm(a),
                                     depth_mm=h["modelled_depth_mm"], reference_engagement_mm=h["reference_engagement_mm"],
                                     terminal_material=h["terminal_material"], registered_member=inst["member"],
                                     registration_rms_mm=inst["fit_rms_mm"])
    return out


def cap_hole(holes):
    """The knee cap's idler hole (thigh_shell.py cap_mount): by its place, the idler hole furthest along CAP_TOWARD, not by its label.
    The wheel's four holes per flange are a 4-fold pattern, so the registration's turn decides which label lies where (the two-way
    output fit of T-4r6499 turned the right labels 180 deg and the left 90 deg from the horn fit's, every hole within 0.01 mm)."""
    k = sorted(GROUPS["idler"], key=lambda k: -float(np.dot(holes[k]["opening"], CAP_TOWARD)))
    gap = float(np.dot(holes[k[0]]["opening"] - holes[k[1]]["opening"], CAP_TOWARD))
    assert gap > 3.0, f"the cap's idler hole is ambiguous along {CAP_TOWARD}: {k[0]} leads {k[1]} by {gap:.2f} mm"
    return k[0]


def plate_radius(shin, cy, cz, xs):
    """Outline radius of the frame's knee disc: over the angles where the plate is a disc (outline within 15 mm of the axis),
    the smallest outline radius found in sections at xs."""
    rs = []
    for x in xs:
        sec = shin.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        v = np.asarray(sec.vertices)[:, 1:] - [cy, cz]
        d = np.hypot(v[:, 0], v[:, 1]); a = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        for a0 in range(-180, 180, 10):
            s = (a >= a0) & (a < a0 + 10) & (d > 9.5) & (d < 20.0)     # beyond the sleeve bores (bolt circle 7 + 2.25)
            if s.any() and d[s].max() < 15.0:
                rs.append(float(d[s].max()))
    return min(rs)


def outline_distance(shin, x, y, z, u, start=2.4):
    """Distance from a hole axis (x, y, z) to the frame's outline along the radial direction u (y-z): an in-plane ray from inside
    the plate material beyond the bore."""
    o = np.array([x, y + start * u[0], z + start * u[1]])
    loc, _, _ = shin.ray.intersects_location([o], [[0.0, u[0], u[1]]], multiple_hits=False)
    return float(start + np.linalg.norm(loc[0] - o)) if len(loc) else np.inf


def plate_face_near_centre(shin, cy, cz, s, x_in, r=4.6):
    """x of the plate's outer face just outside its central hole: first hit of axial rays from outside, between the holes."""
    o = [[x_in + s * 20.0, cy + r * np.cos(t), cz + r * np.sin(t)] for t in np.radians([45, 135, 225, 315])]
    loc, _, _ = shin.ray.intersects_location(o, [[-s, 0.0, 0.0]] * 4, multiple_hits=False)
    return float(np.median(loc[:, 0]))


def ankle_case_holes(iface, side):
    """The registered ankle-pitch case's holes ANKLE_GROUPS names (side 'R_'), or every mount hole of that case (side 'L_', for the
    mirror match), body frame: screw_plan.hole_positions / interfaces.instances rows."""
    import screw_plan as SP
    part = side + ANKLE_CASE
    if side == "L_":
        return {h["label"]: h for h in iface["holes"] if h["part"] == part}
    return {face: SP.hole_positions(iface, part, labels) for face, labels in ANKLE_GROUPS.items()}


def nearest_outline(shin, x, y, z, start, n=24):
    """(distance, unit direction in y-z) from a hole axis to the nearest edge of the cheek around it, in the plane x: in-plane rays
    from inside the material beyond the bore (outline_distance)."""
    best = (np.inf, None)
    for t in np.linspace(0.0, 2 * np.pi, n, endpoint=False):
        u = np.array([np.cos(t), np.sin(t)])
        d = outline_distance(shin, x, y, z, u, start=start)
        if d < best[0]:
            best = (d, u)
    return best


def ankle_case(iface, shin, spec):
    """The shin cheeks on the ankle-pitch case: bores, head pockets, sleeves and screw plans on the case holes of ANKLE_GROUPS
    (module doc). Returns (pockets, bores, sleeves, washers, screws, plan)."""
    import screw_plan as SP
    lens, pt = SET_SCREWS["M2"], spec["point_mm"]
    s_id = ANKLE_SLEEVE_ID
    pockets, bores, sleeves, washers, screws, plan = [], [], [], [], [], {}
    for face, hs in ankle_case_holes(iface, "R_").items():
        s = float(np.sign(hs[0]["axis_out"][0]))
        ref, depth = hs[0]["reference_engagement_mm"], hs[0]["depth_mm"]
        x_open = float(np.median([h["opening"][0] for h in hs]))
        st = [SP.stack_along_axis([shin], h["opening"], h["axis_out"]) for h in hs]
        gap = float(np.median([q["gap_mm"] for q in st]))              # cheek inner face off the case face (slide-in clearance)
        thick = float(np.median([q["stack_mm"] for q in st]))          # cheek outer face from the case face
        x_in, x_out = x_open + s * gap, x_open + s * thick
        win = lambda L: L - pt - ref
        L0 = max(L for L in lens if gap + 1.0 <= win(L) <= thick + 1e-6)
        # hardware set (T-g66znp): tube + M2 washers, the shortest stack that keeps ANKLE_TIP_CLEAR with the gap closed (module doc)
        ss = ankle_stack(L0, depth, thick - gap)
        clamped_stack = ss["span"]
        x_tube = x_in + s * ss["length"]                 # the tube's end: the pocket floor, the washers on it
        x_seat = x_in + s * clamped_stack
        seat_depth = (x_out - x_seat) * s
        assert seat_depth >= 0 and L0 - clamped_stack < depth, (face, L0, ss, depth)
        stack = (x_seat - x_open) * s
        pick = SP.choose_length(clamped_stack, depth, ref, [L0], pt)
        print(f"ankle case {face}: M2x{pick['length_mm']:g} (window M2x{L0:g}), set tube {ss['length']:g} + {ss['washers']} M2 washer(s) "
              f"= {clamped_stack:g}, stack {stack:.3f} from the case face x {x_open:.2f}; cheek {x_in:.2f}..{x_out:.2f} (gap {gap:.3f}), head "
              f"seat {x_seat:.3f}, clamped engagement {pick['engagement_mm']} (ref {ref}), "
              f"clamped tip clearance {depth - (pick['length_mm'] - clamped_stack):.3f}", flush=True)
        rows = []
        for i, h in enumerate(hs):
            y, z = float(h["opening"][1]), float(h["opening"][2])
            edge, u = nearest_outline(shin, (x_seat + x_out) / 2, y, z, ANKLE_SLEEVE_OD / 2 + 0.3)
            slot = edge < TIP_R + SLOT_WITHIN
            if ss["washers"]:
                # washers on the tube (hardware set, T-g66znp): a recess of the washer's outer diameter + WASHER_RECESS_CLEAR from the
                # tube's end to the head seat, and the press tip's pocket only where the seat lies POCKET_MIN_DEPTH or more inside the
                # cheek's face. Medial: the seat 0.025 inside, so no pocket (a 0.025 mm step); the head stands on the washers just
                # outside the face. A pocket of the press tip's radius down to the tube's end left 0.06-0.15 mm walls between it and
                # the cheek window's corner and the ankle sweep, where the medial cheek's chamfered edge lies 2.9-3.2 mm off the holes
                # (walls check). The tube is pressed with the 3.8 mm tip (press_tools.json) through the recess.
                slot = False
                pockets.append(C.cylinder((x_tube, y, z), (x_seat + s * 1.0, y, z), WASHER["outer_dia_mm"] / 2 + WASHER_RECESS_CLEAR))
                if seat_depth >= POCKET_MIN_DEPTH:
                    pockets.append(pocket_along_x(x_seat, s, y, z, x_out + s * POCKET_TOP, TIP_R, FILLET_R))
            else:
                pockets.append(pocket_along_x(x_tube, s, y, z, x_out + s * POCKET_TOP, TIP_R, FILLET_R,
                                              out=(u, edge + ANKLE_SLOT_PAST[face]) if slot else None))
            bores.append(C.cylinder((x_in - s * 0.5, y, z), (x_tube + s * 0.5, y, z), ANKLE_SLEEVE_OD / 2))
            sleeves.append(C.cut(C.cylinder((x_in, y, z), (x_tube, y, z), ANKLE_SLEEVE_OD / 2),
                                 C.cylinder((x_in - s * 0.5, y, z), (x_tube + s * 0.5, y, z), s_id / 2)))
            t = WASHER["thickness_mm"]
            washers += [washer_ring_x(x_tube + s * k * t, x_tube + s * (k + 1) * t, y, z) for k in range(ss["washers"])]
            sp = dict(thread="M2", family="M", head_standard=HEAD, head_dia_mm=spec["dk"], head_height_mm=spec["k"],
                      countersunk=spec["countersunk"], point_mm=pt, opening=np.asarray(h["opening"], float),
                      axis_out=np.asarray(h["axis_out"], float), stack_mm=float((x_seat - h["opening"][0]) * s),
                      hole_id=h["hole_id"], label=h["label"], member=face, index=i, terminal_material=h["terminal_material"],
                      hole_depth_mm=depth, reference_engagement_mm=ref, part_base=ANKLE_CASE, name_base=f"ankle_case_{face}",
                      into=f"the ankle-pitch case's {h['label']} ({h['terminal_material']}, M2 tapped {depth} mm deep)",
                      **SP.choose_length(float((x_seat - h["opening"][0]) * s), depth, ref, [pick["length_mm"]], pt))
            screws.append(sp)
            rows.append(dict(hole=h["label"], screw=f"M2x{sp['length_mm']:g}", sleeve_from_x=round(x_in, 3), sleeve_to_x=round(x_seat, 3),
                             engagement_mm=sp["engagement_mm"], tip_margin_mm=sp["tip_margin_mm"], outline_from_hole_mm=round(edge, 2),
                             pocket_runs_on_as_slot=bool(slot), slot_direction_yz=[round(float(v), 3) for v in u] if slot else None,
                             washer_recess_dia_mm=round(WASHER["outer_dia_mm"] + 2 * WASHER_RECESS_CLEAR, 3) if ss["washers"] else None,
                             seat_inside_face_mm=round(float(seat_depth), 3)))
        plan[face] = dict(length_mm=pick["length_mm"], window_length_mm=L0, sleeve=ss, tube_end_x=round(x_tube, 3), stack_mm=round(stack, 3),
                          head_seat_x=round(x_seat, 3),
                          case_face_x=round(x_open, 3), cheek_in_x=round(x_in, 3), cheek_out_x=round(x_out, 3), cheek_gap_mm=round(gap, 3),
                          clamped_engagement_mm=pick["engagement_mm"],
                          clamped_tip_clearance_mm=round(depth - (pick["length_mm"] - clamped_stack), 3),
                          holes=rows)
    return pockets, bores, sleeves, washers, screws, plan


def x_cylinders(shape, z_range=None):
    """[(radius, y, z, x0, x1)] of the shape's cylindrical faces whose axis runs along x (B-rep), z_range = (lo, hi) of the axis."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face_s(ex.Current()); ex.Next()
        sf = BRepAdaptor_Surface(f)
        if sf.GetType() != GeomAbs_Cylinder:
            continue
        cy = sf.Cylinder(); ax = cy.Axis(); d = ax.Direction(); o = ax.Location()
        if abs(abs(d.X()) - 1.0) > 1e-6 or (z_range and not z_range[0] < o.Z() < z_range[1]):
            continue
        b = Bnd_Box(); BRepBndLib.Add_s(f, b); v = b.Get()
        out.append((cy.Radius(), o.Y(), o.Z(), v[0], v[3]))
    return out


def stale_cheek_holes(P, ankle_yz, used_yz):
    """The r1 C047 cheek screws' own holes (STALE_SCREWS, dropped from the manifest): bores of the stale sleeve's diameter, on
    the lateral cheek with a STALE_RECESS_D counterbore, that no screw of this frame uses. Their lower two (z 69.3) broke into
    the ankle's sweep cut (r ANKLE_SWEEP about the ankle axis) and left a 0.05 mm wall and a horn at the cheek's lower corners
    (walls check, 2026-12-14). -> [(y, z, x0, x1, r)] grouped per hole: the x span of its bore and counterbore faces."""
    holes = {}
    for r, y, z, x0, x1 in x_cylinders(P, (ankle_yz[1], ankle_yz[1] + 40.0)):
        if not any(abs(r - rr) < 0.01 for rr in (STALE_SLEEVE_OD / 2, STALE_RECESS_D / 2)):
            continue
        if any(np.hypot(y - u, z - w) < 0.5 for u, w in used_yz):
            continue
        k = (round(y, 1), round(z, 1), x0 > 50.0)
        a = holes.setdefault(k, [y, z, x0, x1, r])
        a[2], a[3], a[4] = min(a[2], x0), max(a[3], x1), max(a[4], r)
    return [tuple(v) for v in holes.values()]


def build_right():
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as F
    man = json.loads(SHELL_PASS.read_text())
    body = F.Body(man)
    iface = I.instances(body, man)
    holes = wheel_holes(iface, "R_")
    cap = cap_hole(holes)
    spec = SP.screw_spec("M3", "M", HEAD)
    pt, lens = spec["point_mm"], SET_SCREWS["M3"]
    by = {p["name"]: p for p in man["parts"]}

    def load(name):                       # body frame: the manifest's native offset applied once, saved with offset 0
        s = MR.load_step(by[name]["native_step"])
        return C.translate(s, by[name].get("native_step_offset_mm") or (0, 0, 0))
    P, S = load("R_" + PART), load("R_" + SLEEVES)
    wheel, shin = body.mesh("R_" + WHEEL), body.mesh("R_" + PART)
    knee = next(j for j in man["joints"] if j["name"] == "R_knee")
    cy, cz = float(knee["origin_world_mm"][1]), float(knee["origin_world_mm"][2])
    old, keep = {}, []                    # the frame's 8 knee sleeves (one per hole) and its other sleeves
    for sol in C.solids(S):
        b = bbox(sol); c = (b[:3] + b[3:]) / 2
        hit = [k for k, h in holes.items() if abs(c[1] - h["opening"][1]) < 0.5 and abs(c[2] - h["opening"][2]) < 0.5
               and abs(c[0] - h["opening"][0]) < 6.0]
        if hit:
            old[hit[0]] = (sol, b)
        else:
            keep.append(sol)
    assert len(old) == 8, sorted(old)
    od = lambda sol: (lambda b: sorted(b[3:] - b[:3])[1])(bbox(sol))   # the middle extent: a sleeve's outer diameter
    stale = [sol for sol in keep if abs(od(sol) - STALE_SLEEVE_OD) < 0.05]
    keep = [sol for sol in keep if abs(od(sol) - STALE_SLEEVE_OD) >= 0.05]
    assert len(stale) == 2, f"expected the 2 r1 cheek sleeves of dia {STALE_SLEEVE_OD}, found {len(stale)}"
    plate_r = plate_radius(shin, cy, cz, [float(np.mean([old[k][1][0], old[k][1][3]])) for k in (GROUPS["horn"][0], GROUPS["idler"][0])])
    ring_r = plate_r - RING_INSET
    print(f"knee wheel registered as {holes[cap]['registered_member']} (rms {holes[cap]['registration_rms_mm']}); the cap's hole {cap}; "
          f"plate disc r {plate_r:.2f} -> rings r {ring_r:.2f}", flush=True)
    add, stale_yz = [], []
    for sol in stale:
        lo_x, lo_y, lo_z, hi_x, hi_y, hi_z = bbox(sol)
        y, z = (lo_y + hi_y) / 2, (lo_z + hi_z) / 2
        add.append(C.cylinder((lo_x, y, z), (hi_x, y, z), STALE_SLEEVE_OD / 2 + 0.1))
        stale_yz.append((y, z))
    pockets, bores, sleeves, plan, screws, channels, empty, knee_washers = [], [], [], {}, [], [], [], []
    for member, labels in GROUPS.items():
        hs = [holes[k] for k in labels]
        s = float(np.sign(hs[0]["axis_out"][0]))
        ref, depth = hs[0]["reference_engagement_mm"], hs[0]["depth_mm"]
        x_open = float(np.median([h["opening"][0] for h in hs]))
        face = float(np.median([wheel_face(wheel, h["opening"], h["axis_out"]) for h in hs]))
        x_in = min(old[k][1][0] for k in labels) if s > 0 else max(old[k][1][3] for k in labels)     # plate face toward the wheel
        x_out = max(old[k][1][3] for k in labels) if s > 0 else min(old[k][1][0] for k in labels)    # plate face away from it
        # the plate is not thickened: the longest standard length whose window stack fits between the wheel face and the plate's outer face
        win = lambda L: L - pt - ref
        L0 = max(L for L in lens if 1.0 <= win(L) and (x_open + s * win(L) - face) * s <= (x_out - face) * s + 1e-6)
        # the span to 0.01 mm: the registration's noise (~0.003) must not drop a sleeve that fills the window exactly to the next shorter size
        ss = set_tube("M3", round((x_open + s * win(L0) - face) * s, 2))
        # an ISO 7092 M3 washer on the tube's end where the set tube is one washer thickness short of the window's head seat (horn:
        # span 2.5 = tube 2 + washer 0.5, as on the ankle-pitch horn of the same servo, ankle_coupler_screws.set_stack); the tube's end,
        # the head pocket's floor, then lies under the plate's inner face, inside the knee ring, so the plate keeps no floor there
        w_t = KNEE_WASHER["thickness_mm"]
        washer = ss["pieces"] == 1 and abs(ss["recess"] - w_t) <= WASHER_TOL
        x_tube = face + s * ss["pieces"] * ss["length"]
        x_seat = x_tube + s * (w_t if washer else 0.0)
        if washer:
            assert (x_tube - x_in) * s < 0, f"{member}: the washer stack's tube end {x_tube:.3f} is not under the plate's inner face {x_in:.3f}"
        elif (x_seat - x_in) * s < MIN_FLOOR - 1e-6:
            # the seat leaves less than MIN_FLOOR of plate where no ring backs it (the hub's room, its channel, outside the ring):
            # the shortest set sleeve that leaves MIN_FLOOR (bom doc MIN_FLOOR); the screw length follows from the stack below
            need = MIN_FLOOR + (x_in - face) * s
            ss = set_tube("M3", float(min(L for L in SLEEVE_SET_LENGTHS if L >= need - 1e-6)))
            x_seat = x_tube = face + s * ss["pieces"] * ss["length"]
        ss.update(washers=int(washer), washer_mm=w_t if washer else 0.0)
        stack = (x_seat - x_open) * s
        pick = SP.choose_length(stack, depth, ref, lens, pt)
        hub_r = None
        if (face - x_in) * s < -0.5:      # the plate stands off the flange: the ring fills the gap, off the hub where there is one
            sec = wheel.section(plane_origin=[face + s * 1.0, 0, 0], plane_normal=[1, 0, 0])
            hub_r = float(np.hypot(*(np.asarray(sec.vertices)[:, 1:] - [cy, cz]).T).max()) if sec is not None else 0.0
        r_in = (hub_r + HUB_CLEAR) if hub_r else WHEEL_CENTRE_R
        add.append(axis_ring(face, x_in + s * RING_EMBED, cy, cz, r_in, ring_r))
        channel_r = None
        if hub_r:                         # the hub sweeps through the ring as the frame slides on: a channel up to the plate face
            channel_r = hub_r + HUB_CHANNEL_CLEAR
            channels.append(hub_channel(*sorted((face - s * 1.0, x_in)), cy, cz, channel_r))
        if member == SADDLE["member"]:
            # the saddle under the plate (bom doc SADDLE): the plate's own outline, moved inward to the knee case's face + clearance,
            # from below_axis_mm[1] to [0] under the axis, cut clear of the wheel and of the wheel's sweep while the frame slides on
            # along HUB_SLIDE (p025: the lobe on the slide side ran through the wheel's rim, 18.8 mm3 from 19.4 mm out, assembly check
            # 2026-12-15); the ring's lower arc and the walls join it
            case = body.mesh("R_" + KNEE_CASE)
            x_case = float(case.vertices[:, 0].max() if s > 0 else case.vertices[:, 0].min()) + s * SADDLE["case_clear_mm"]
            near = wheel.vertices[(wheel.vertices[:, 0] - face) * s > -abs(x_in - x_case) - 1.0]
            wheel_r = float(np.hypot(near[:, 1] - cy, near[:, 2] - cz).max()) + SADDLE["wheel_clear_mm"]
            t = abs(x_in - x_case)
            z0, z1 = cz - SADDLE["below_axis_mm"][1], cz - SADDLE["below_axis_mm"][0]
            slab = C.common(P, C.box((min(x_in, x_in + s * (t + RING_EMBED)), cy - 40.0, z0), (max(x_in, x_in + s * (t + RING_EMBED)), cy + 40.0, z1)))
            saddle = C.cut(C.translate(slab, (-s * t, 0.0, 0.0)), hub_channel(*sorted((x_case - s * 1.0, face)), cy, cz, wheel_r, length=40.0))
            add.append(saddle)
            plan["idler_saddle"] = dict(x=[round(x_case, 3), round(float(x_in), 3)], z=[round(z0, 2), round(z1, 2)], wheel_clear_r_mm=round(wheel_r, 3),
                                        volume_mm3=round(C.volume(saddle), 1))
        x_centre = plate_face_near_centre(shin, cy, cz, s, x_in)
        add.append(axis_ring(x_in, x_centre, cy, cz, WHEEL_CENTRE_R, CENTRE_OLD_R + 0.3))        # the plate's centre closed to WHEEL_CENTRE_R
        pockets.append(C.cylinder((x_in - s * 1.0, cy, cz), (x_centre + s * 1.0, cy, cz), WHEEL_CENTRE_R))
        print(f"{member}: M3x{pick['length_mm']:g} (window M3x{L0:g}), sleeve {ss['length']:g} x {ss['pieces']} (set tube, recess {ss['recess']}) "
              f"+ {ss['washers']} M3 washer, "
              f"stack {stack:.3f} from the opening x {x_open:.2f}; flange face {face:.2f}, plate {x_in:.2f}..{x_out:.2f}, head seat {x_seat:.2f}, "
              f"engagement {pick['engagement_mm']} (ref {ref}), tip margin {pick['tip_margin_mm']}, hub r {hub_r}", flush=True)
        rows = []
        for i, k in enumerate(labels):
            h = holes[k]
            # bores, pockets and sleeves on the frame's own bore axis (the r1 bolt circle): the registered opening lies within a few
            # um of it, and a bore 0.003 mm off the old one left 0.05 mm2 crescents that gmsh could not mesh (PLC error)
            ob = old[k][1]; y, z = float((ob[1] + ob[4]) / 2), float((ob[2] + ob[5]) / 2)
            assert np.hypot(y - h["opening"][1], z - h["opening"][2]) < 0.05, (k, y, z, h["opening"])
            # the old bore (dia 4.496) filled first, so the new one is cut into solid: a bore cut 0.002 mm wider than the old one
            # left the old face in pieces at the ring's embed end, and gmsh could not close the right frame's 1D mesh there
            add.append(C.cylinder((x_in - s * 0.1, y, z), (x_out, y, z), SLEEVE_OD / 2 + 0.3))
            if channel_r and slide_side(cy, cz, (y, z), channel_r + SLEEVE_OD / 2):
                # the hole in the hub's path (owner 2026-12-09, candidate D): no screw, no sleeve, its old bore filled
                empty.append(k)
                rows.append(dict(hole=k, screw=None, note=f"in the horn hub's slide-on channel (r {channel_r:.2f} along {HUB_SLIDE}): "
                                                           "left empty, the frame's old bore filled"))
                continue
            if k == cap:                  # the cap's stack stays: its frame sleeve where it was, the bore through the ring
                a0, a1 = (ob[0], ob[3]) if s > 0 else (ob[3], ob[0])
                bores.append(C.cylinder((face - s * 0.5, y, z), (x_out + s * 0.5, y, z), SLEEVE_OD / 2))
                sleeves.append(C.cut(C.cylinder((a0, y, z), (a1, y, z), SLEEVE_OD / 2),
                                     C.cylinder((a0 - s * 0.5, y, z), (a1 + s * 0.5, y, z), SLEEVE_ID / 2)))
                # its sleeve is pressed from the plate's outer face like the others: the press tip's pocket from the sleeve's outer end
                # (its own 4.5 counterbore left the dia 8 tip 9 mm3 of plate, press check 2026-12-14); the cap's boss bridges it
                u = np.array([y - cy, z - cz]); u = u / float(np.linalg.norm(u))
                edge = outline_distance(shin, (x_in + x_out) / 2, y, z, u)
                pockets.append(pocket_along_x(a1, s, y, z, x_out + s * POCKET_TOP, TIP_R, FILLET_R,
                                              out=(u, edge + 2.0) if edge < TIP_R + SLOT_WITHIN else None))
                rows.append(dict(hole=k, screw=None, sleeve_from_x=round(float(a0), 3), sleeve_to_x=round(float(a1), 3),
                                 sleeve_gap_to_face_mm=round(float((a0 - face) * s), 3),
                                 note="the knee cap's M3x8 (thigh_shell.py cap_mount) is this hole's screw; its stack is unchanged"))
                continue
            u = np.array([y - cy, z - cz]); d = float(np.linalg.norm(u)); u = u / d
            edge = outline_distance(shin, (x_in + x_out) / 2, y, z, u)          # the plate's outline outward of the hole
            # the press tip's pocket from the tube's end (the washer lies on it, the head on the washer); plain where it lies in the ring
            pockets.append(pocket_along_x(x_tube, s, y, z, x_out + s * POCKET_TOP, TIP_R, 0.0 if washer else FILLET_R,
                                          out=(u, edge + 2.0) if edge < TIP_R + SLOT_WITHIN else None))
            bores.append(C.cylinder((face - s * 0.5, y, z), (x_tube + s * 0.5, y, z), SLEEVE_OD / 2))
            sleeves.append(C.cut(C.cylinder((face, y, z), (x_tube, y, z), SLEEVE_OD / 2),
                                 C.cylinder((face - s * 0.5, y, z), (x_tube + s * 0.5, y, z), SLEEVE_ID / 2)))
            if washer:
                knee_washers.append(washer_ring_x(x_tube, x_seat, y, z, KNEE_WASHER))
            sp = dict(thread="M3", family="M", head_standard=HEAD, head_dia_mm=spec["dk"], head_height_mm=spec["k"],
                      countersunk=spec["countersunk"], point_mm=pt, opening=np.asarray(h["opening"], float),
                      axis_out=np.asarray(h["axis_out"], float), stack_mm=float((x_seat - h["opening"][0]) * s),
                      hole_id=f"R_{WHEEL}:{k}", label=k, member=member, index=i, terminal_material=h["terminal_material"],
                      hole_depth_mm=depth, reference_engagement_mm=ref, part_base=WHEEL, name_base=f"knee_{member}",
                      into=f"the knee wheel's {k} ({h['terminal_material']}, M3 tapped through {depth} mm)",
                      **SP.choose_length(float((x_seat - h["opening"][0]) * s), depth, ref, lens, pt))
            screws.append(sp)
            rows.append(dict(hole=k, screw=f"M3x{sp['length_mm']:g}", sleeve_from_x=round(face, 3), sleeve_to_x=round(x_tube, 3),
                             washer_x=[round(x_tube, 3), round(x_seat, 3)] if washer else None,
                             engagement_mm=sp["engagement_mm"], tip_margin_mm=sp["tip_margin_mm"],
                             outline_from_hole_mm=round(edge, 2), pocket_runs_through_rim=bool(edge < TIP_R + SLOT_WITHIN)))
        plan[member] = dict(length_mm=pick["length_mm"], window_length_mm=L0, sleeve=ss, stack_mm=round(stack, 3), head_seat_x=round(x_seat, 3),
                            flange_face_x=round(face, 3), opening_x=round(x_open, 3), plate_in_x=round(float(x_in), 3),
                            plate_out_x=round(float(x_out), 3), hub_r_mm=hub_r, ring_r_mm=[round(r_in, 3), round(ring_r, 3)], holes=rows,
                            hub_channel_r_mm=round(channel_r, 3) if channel_r else None)
    a_pockets, a_bores, a_sleeves, a_washers, a_screws, a_plan = ankle_case(iface, shin, SP.screw_spec("M2", "M", HEAD))
    pockets, bores, sleeves, screws = pockets + a_pockets, bores + a_bores, sleeves + a_sleeves, screws + a_screws
    plan["ankle_case"] = a_plan
    # the r1 cheek screws' holes no screw uses: filled, and the ankle sweep cut again through the fill (module doc, stale)
    ank = next(j for j in man["joints"] if j["name"] == "R_ankle_pitch")
    ay, az = float(ank["origin_world_mm"][1]), float(ank["origin_world_mm"][2])
    used = [(float(sp["opening"][1]), float(sp["opening"][2])) for sp in a_screws] + stale_yz    # the stale sleeves' bores have their plugs
    sweep_r = [r for r, y, z, x0, x1 in x_cylinders(P) if abs(y - ay) < 0.05 and abs(z - az) < 0.05 and r > 8.0]
    assert len(set(round(r, 3) for r in sweep_r)) == 1, f"ankle sweep faces about ({ay}, {az}): radii {sweep_r}"
    stale_holes = stale_cheek_holes(P, (ay, az), used)
    assert len(stale_holes) == STALE_HOLES, f"expected {STALE_HOLES} r1 cheek-screw holes, found {stale_holes}"
    cheek_in = {k: float(v["cheek_in_x"]) for k, v in a_plan.items()}
    for y, z, x0, x1, r in stale_holes:
        add.append(C.cylinder((x0, y, z), (x1, y, z), r + 0.1))
        # on to the cheek's inner face through the case pad, where the r1 bore stayed open (a 0.39 mm wall under it on the lateral
        # pad, walls check 2026-12-15), clipped to the pad's material round the hole so nothing stands past its edges
        xi = cheek_in["lateral" if x0 > 52.0 else "medial"]
        a, b = (xi, x0) if xi < x0 else (x1, xi)
        if b - a > 0.1:
            bb = bbox(C.common(P, C.box((a, y - 3.0, z - 3.0), (b, y + 3.0, z + 3.0))))
            add.append(C.common(C.cylinder((a, y, z), (b, y, z), STALE_SLEEVE_OD / 2 + 0.1), C.box((a, bb[1], bb[2]), (b, bb[4], bb[5]))))
        # the sweep cut again over the plug's own x span, run out past the cheek's outer face only (inboard the case pad starts)
        pockets.append(C.cylinder((x0 - (0.5 if x0 < 52.0 else 0.0), ay, az), (x1 + (0.5 if x1 > 52.0 else 0.0), ay, az), sweep_r[0]))
    # the cheek windows (rounded triangles above the ankle case, corner r WINDOW_R): their top corner ran up to the case pocket's
    # roof inside the cheek, and where the two met a fin of 0.1-0.4 mm stood on the window's top (two floating ceilings of 2.5 /
    # 11.9 mm2 in the print direction +x, overhang check 2026-12-14). Each window's top is filled flat from its top corner's centre
    # (a 5 mm bridge across the window, held by its sides); the pockets and slots are cut after
    tops = {}
    for r, y, z, x0, x1 in x_cylinders(P, (az + 10.0, az + 30.0)):
        if abs(r - WINDOW_R) < 0.01:
            k = x0 > 50.0
            if k not in tops or z > tops[k][1]:
                tops[k] = (y, z, x0, x1)
    assert len(tops) == 2, f"expected one cheek window per cheek, found {tops}"
    for y, z, x0, x1 in tops.values():
        add.append(C.box((x0 - WINDOW_ROUND, y - 3.5, z), (x1 + WINDOW_ROUND, y + 3.5, z + WINDOW_R + 1.0)))
    plan["cheek_window_tops_filled_from_z"] = {("lateral" if k else "medial"): round(v[1], 2) for k, v in tops.items()}
    plan["ankle_case_stale_holes_filled"] = [dict(y=round(y, 2), z=round(z, 2), x=[round(x0, 2), round(x1, 2)], dia=round(2 * r, 2)) for y, z, x0, x1, r in stale_holes]
    plan["ankle_sweep_r_mm"] = round(sweep_r[0], 3)
    plan["ankle_case_stale_sleeves_removed"] = [[round(float(v), 2) for v in (bbox(x)[:3] + bbox(x)[3:]) / 2] for x in stale]
    v0 = C.volume(P)
    P = C.fuse(P, *add)
    P = C.cut_many(P, pockets + bores)
    assert len(empty) == 1, f"the horn hub's channel should cross exactly one horn hole, crosses {empty}"
    P = C.cut(P, *channels)
    P = C.largest_solid(P)
    assert C.valid(P), "edited shin frame is not a valid solid"
    # the four back lugs' plates taper to 0.48 mm at their tops, 1.6 layers across the print direction (walls: floors under 2 layers): each
    # plate's outer face is moved out LUG_SKIN["shift_mm"] (the frame shifted along x, clipped to the plate's top zone, fused on)
    for x_in, sgn in LUG_SKIN["plates"]:
        (y0, y1), (z0, z1), d = LUG_SKIN["y"], LUG_SKIN["z"], LUG_SKIN["shift_mm"]
        xa, xb = sorted((x_in, x_in + sgn * 3.0))
        P = C.fuse(P, C.common(C.translate(P, (sgn * d, 0.0, 0.0)), C.box((xa, y0, z0), (xb, y1, z1))))
    P = C.largest_solid(C.unify(P))
    assert C.valid(P), "frame with the lug skins is not a valid solid"
    import screw_plan as SP
    hw = [SP.screw_mesh(sp) for sp in screws] + [C_mesh(w) for w in a_washers + knee_washers]
    v_sharp = C.volume(P)
    P, plan["edges"] = round_free_edges(P, man, body, keep + sleeves, hw)
    assert C.valid(P), "rounded shin frame is not a valid solid"
    plan["edges"]["volume_change_mm3"] = round(C.volume(P) - v_sharp, 1)
    print(f"printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    plan.update(empty_hole=empty[0], hub_slide=HUB_SLIDE, plate_disc_r_mm=round(plate_r, 3), volume_before_mm3=round(v0, 1), volume_after_mm3=round(C.volume(P), 1),
                registered_member=holes[cap]["registered_member"], cap_hole=cap)
    return dict(part=P, sleeves=MR.compound(keep + sleeves), washers=a_washers, knee_washers=knee_washers, screws=screws, plan=plan,
                iface_L={WHEEL: wheel_holes(iface, "L_"), ANKLE_CASE: ankle_case_holes(iface, "L_")})


class _MeshNeighbour:
    """A neighbour given as a trimesh, for build_upper_hip_connectors.rf_edge_classifier (which tessellates build123d shapes)."""
    def __init__(self, tm):
        self.tm = tm

    def tessellate(self, tol, ang):
        from types import SimpleNamespace as V
        return [V(X=float(a), Y=float(b), Z=float(c)) for a, b, c in self.tm.vertices], np.asarray(self.tm.faces).tolist()


def round_free_edges(P, man, body, sleeves, hardware):
    """Round free edges using the roll-flip connectors' classifier and the incremental rounder below. The length cutoff, radius
    retries, and STEP budget are set by ROUND_MIN_LEN, ROUND_SCALES, and ROUND_STEP_MAX_MB.
    Edges with a job (owner rule M-444xnf, 2026-11-30): the bed (the medial faces x 24.65, up ROUND_UP) and its first 1.05 mm, the sleeves'
    press lands, bore floors and head seats, and faces within 0.3 mm of a neighbour at standing (a concave edge within 0.8): the parts
    of the shell-pass body round the frame except those later steps replace (ROUND_SKIP), plus this build's sleeves, washers and screws.
    -> (solid, report: the edges kept by job and the ones left sharp)."""
    import re
    from build123d import Solid
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import build_upper_hip_connectors as B
    b = bbox(P)
    lo, hi = b[:3] - 2.0, b[3:] + 2.0
    skip = re.compile(ROUND_SKIP)
    nb = []
    for p in man["parts"]:
        n = p["name"]
        if n in ("R_" + PART, "R_" + SLEEVES) or skip.fullmatch(n) or re.fullmatch(STALE_SCREWS, n):
            continue
        bd = p.get("bounds_mm")
        if not bd or np.any(np.asarray(bd[0]) > hi) or np.any(np.asarray(bd[1]) < lo):
            continue
        m = body.mesh(n)
        keep = np.all((m.triangles_center > lo) & (m.triangles_center < hi), axis=1)
        if keep.any():
            nb.append((n, m.submesh([np.nonzero(keep)[0]], append=True)))
    sl = [Solid(x) for x in sleeves]
    classify_all = B.rf_edge_classifier([_MeshNeighbour(m) for _, m in nb] + sl + [_MeshNeighbour(m) for m in hardware],
                                        up=ROUND_UP, sleeves=sl, r_outer=EDGE_ROUND[0], r_inner=EDGE_ROUND[1],
                                        keep_boxes=tuple((b["lo_mm"], b["hi_mm"], b["why"]) for b in ROUND_KEEP))

    def classify(shape, reasons=None):     # the edges of ROUND_MIN_LEN or longer (module doc ROUND_MIN_LEN: the STEP size)
        return [it for it in classify_all(shape, reasons) if _length(it[0]) >= ROUND_MIN_LEN]
    print(f"rounding the frame's free edges: {len(nb)} neighbours ({', '.join(n for n, _ in nb)}), {len(sl)} sleeves, "
          f"{len(hardware)} screws / washers", flush=True)
    out = round_incremental(P, classify, B)
    rep = B.rf_sharp_report(Solid(out), classify_all)
    for ok, what in ((B._rf_meshes_closed(out), "tessellates closed"), (B._rf_step_roundtrip_ok(out), "comes back from STEP"),
                     (B._rf_sound(out), "classifies and mirrors")):
        assert ok, f"the rounded frame no longer {what}"
    return C.largest_solid(out), rep


def _fillet_forked(shape, edges, radii, cpu_s, check=None):
    """BRepFilletAPI_MakeFillet of `edges` in a forked child under a CPU-time limit (an OCC fillet can crash or hang); the result
    when it is a valid B-rep that `check` accepts (the parent's test: round_incremental asks that it tessellates closed and comes back
    from STEP as the same solid, and still classifies and mirrors; a fillet can leave a face OCC cannot triangulate, a solid STEP reads
    back inside out, or a pcurve that makes OCC's classifier call all space inside), else None."""
    import os
    import resource
    import tempfile
    from OCP.BinTools import BinTools
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopoDS import TopoDS_Shape
    fd, path = tempfile.mkstemp(suffix=".bbrep")
    os.close(fd)
    sys.stdout.flush(); sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 3
        try:
            used = sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
            resource.setrlimit(resource.RLIMIT_CPU, (int(used + cpu_s) + 1, resource.RLIM_INFINITY))
            mk = BRepFilletAPI_MakeFillet(shape)
            for e, r in zip(edges, radii):
                mk.Add(float(r), e)
            mk.Build()
            if mk.IsDone() and BRepCheck_Analyzer(mk.Shape()).IsValid() and C.n_solids(mk.Shape()) == 1:
                BinTools.Write_s(mk.Shape(), path)
                code = 0
        except BaseException:
            code = 4
        os._exit(code)
    _, st = os.waitpid(pid, 0)
    out = None
    if os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0:
        out = TopoDS_Shape()
        BinTools.Read_s(out, path)
        if check and not check(out):
            out = None
    os.unlink(path)
    return out


def _step_mb(shape):
    """Size in MB (1e6 bytes, as checks/core.py _mb) of the shape written as STEP the way motor_refit.save writes it."""
    import os
    import tempfile
    from build123d import Compound, Solid, export_step
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        export_step(Compound(children=[Solid(shape)]), path)
        return os.path.getsize(path) / 1e6
    finally:
        os.unlink(path)


def _length(e):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps(); BRepGProp.LinearProperties_s(e, g)
    return g.Mass()


def _edge_index(shape):
    """{rounded midpoint: edge} of every edge of the shape (the midpoint of its parameter range, as the classifier reads it)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS
    m = TopTools_IndexedMapOfShape(); TopExp.MapShapes_s(shape, TopAbs_EDGE, m)
    out = {}
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        c = BRepAdaptor_Curve(e)
        q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        out[(round(q.X(), 3), round(q.Y(), 3), round(q.Z(), 3))] = e
    return out


def round_incremental(P, classify, B, chunk=None, cpu_s=None, log=lambda m: print(m, flush=True)):
    """Round the edges `classify` names, a batch at a time on the growing result (build_upper_hip_connectors.rf_round retries every
    batch together with all edges kept so far from the unrounded solid, which on the frame's hundreds of edges takes hours). Edges
    that share a corner lie next to each other in the order, longest groups first; batches of ROUND_CHUNK edges; a refused batch is
    halved down to single edges, and a refused single edge waits for the next pass. A batch is kept only when the result is sound and
    its STEP stays within ROUND_STEP_MAX_MB, so the longest edges take the budget first. A pass re-reads the edges (those a neighbour's round trimmed come back with
    new ends); up to three passes per radius (ROUND_SCALES of EDGE_ROUND) until one makes no progress. -> the rounded shape."""
    from scipy.spatial import cKDTree
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    import os
    import time
    chunk = chunk or ROUND_CHUNK
    cpu_s = cpu_s or ROUND_CPU_S

    def key(P_):
        return tuple(round(float(v), 3) for v in P_)

    def groups_of(E):
        ends = []
        for e, _, _ in E:
            c = BRepAdaptor_Curve(e)
            for t in (c.FirstParameter(), c.LastParameter()):
                q = c.Value(t); ends.append((q.X(), q.Y(), q.Z()))
        parent = list(range(len(E)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i, j in sorted(cKDTree(np.array(ends)).query_pairs(1e-3)):
            a, b = find(i // 2), find(j // 2)
            if a != b:
                parent[max(a, b)] = min(a, b)
        G = {}
        for i in range(len(E)):
            G.setdefault(find(i), []).append(E[i])

        def length(e):
            g = GProp_GProps(); BRepGProp.LinearProperties_s(e, g); return g.Mass()
        return sorted(G.values(), key=lambda g: -sum(length(e) for e, _, _ in g))

    def sound(sh):     # tessellates closed, comes back from STEP as the same valid solid (some fillets come back inside out),
        return (B._rf_sound(sh) and B._rf_meshes_closed(sh) and B._rf_step_roundtrip_ok(sh)   # classifies / mirrors (build_upper_hip_connectors)
                and _step_mb(sh) <= ROUND_STEP_MAX_MB)                                         # and stays within the STEP budget
    cur = P
    for scale in ROUND_SCALES:
        for rep in range(3):
            t0 = time.time()
            E = classify(cur)
            if not E:
                break
            flat = [it for g in groups_of(E) for it in g]          # the edges of one corner group next to each other
            # each edge alone first (a refused one fails in milliseconds): only the edges OCC rounds alone go into batches, so one
            # bad edge does not sink a batch of good ones (a refused batch of 20 took a minute); the others wait for a smaller radius
            alone = [it for it in flat if _fillet_forked(cur, [it[0]], [it[2] * scale], ROUND_CPU_ALONE_S) is not None]
            refused0 = len(flat) - len(alone)
            units = [alone[k:k + chunk] for k in range(0, len(alone), chunk)]
            done = refused = gone = calls = 0
            while units:
                unit = units.pop(0)
                idx = _edge_index(cur)
                items = [(idx[key(m)], m, r) for e, m, r in unit if key(m) in idx]
                gone += len(unit) - len(items)
                if not items:
                    continue
                calls += 1
                t1 = time.time()
                sh = _fillet_forked(cur, [e for e, _, _ in items], [r * scale for _, _, r in items], cpu_s, sound)
                if os.environ.get("KNEE_ROUND_TRACE"):
                    log(f"  {len(items)} edges from {np.round(items[0][1], 2).tolist()}: {'ok' if sh is not None else 'refused'} {time.time() - t1:.1f} s")
                if sh is not None:
                    cur, done = sh, done + len(items)
                elif len(items) > 1:
                    units[:0] = [items[:len(items) // 2], items[len(items) // 2:]]
                else:
                    refused += 1
            refused += refused0
            log(f"round x{scale} pass {rep + 1}: {len(E)} edges to round, {done} rounded, {refused} refused ({refused0} alone), {gone} trimmed by a "
                f"neighbour's round (next pass), {calls} fillet calls, {time.time() - t0:.0f} s")
            if done == 0:
                break
    return cur


def screw_name(side, sp):
    return f"{side}{sp['name_base']}_{sp['thread']}x{sp['length_mm']:g}_{sp['index']}"


def save_screw(name, mesh):
    f = OUT / "parts" / f"{name}.npz"
    np.savez_compressed(f, vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.faces, np.int64))
    return dict(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                bounds_mm=[np.round(mesh.bounds[0], 3).tolist(), np.round(mesh.bounds[1], 3).tolist()])


def screw_rows(screws, iface_L):
    import screw_plan as SP
    rho = SP.standards()["density_g_cm3"] * 1e-3      # g/mm3
    rows = {}
    for sp in screws:
        m = SP.screw_mesh(sp)
        for side in ("R_", "L_"):
            ms = m.copy()
            hole_id = sp["hole_id"]
            if side == "L_":
                ms.apply_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))
                if ms.volume < 0:
                    ms.invert()
                o = np.asarray(sp["opening"], float) * [-1.0, 1.0, 1.0]
                cand = iface_L[sp["part_base"]]
                lb, d = min(((k, float(np.linalg.norm(np.asarray(h["opening"], float) - o))) for k, h in cand.items()), key=lambda q: q[1])
                assert d < 0.3, f"no L_{sp['part_base']} hole within 0.3 mm of the mirrored {sp['label']} ({d:.3f})"
                hole_id = f"L_{sp['part_base']}:{lb}"
            nm = screw_name(side, sp)
            screw = HS.bom_line(f"hw:{sp['thread']}-x-{sp['length_mm']:g}-{HEAD.replace(' ', '-')}")
            rows[nm] = dict(name=nm, physical_part_id=nm, bom_group=nm, owning_link=f"{side}shin", role="fastener_proxy",
                            **save_screw(nm, ms), volume_mm3=round(float(ms.volume), 3), mass_kg=round(float(ms.volume) * rho * 1e-3, 7),
                            material=f"{screw['name']} (hex socket button head) through the shin frame into "
                                     f"{sp['into'].replace(sp['label'], hole_id.split(':')[1])}; head dk {sp['head_dia_mm']} x k "
                                     f"{sp['head_height_mm']}, shank dia {sp['thread'].lstrip('M')}, {sp['point_mm']} mm point (envelope)",
                            color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                            overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                            inspection_reference=False, mass_basis=f"mesh volume x {rho * 1e3:g} g/cm3",
                            roll_flip=f"generated at the {sp['part_base']}'s defined hole by robot/body/motor-refit/knee_shin_screws.py",
                            screw_plan={k: (round(float(sp[k]), 3) if isinstance(sp[k], (float, np.floating)) else sp[k])
                                        for k in ("thread", "head_standard", "length_mm", "stack_mm", "engagement_mm",
                                                  "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm",
                                                  "overrun_mm", "stack_change_to_fit_mm")} | dict(hole_id=hole_id, thread_label=sp["thread"]))
    return rows


def build():
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        parts = [(PART, r["part"], "printed"), (SLEEVES, r["sleeves"], "purchased")]
        parts += [(f"{WASHER_PART}_{i}", w, "purchased") for i, w in enumerate(r["washers"])]   # one part per washer: a set item each
        parts += [(f"{KNEE_WASHER_PART}_{i}", w, "purchased") for i, w in enumerate(r["knee_washers"])]
        for base, shape, kind in parts:
            sh = shape if side == "R" else C.mirror_x(shape)
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "knee-shin-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
            recs[nm] = rec
    screws = screw_rows(r["screws"], r["iface_L"])
    plan = json.loads(json.dumps(r["plan"], default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (OUT / "records.json").write_text(json.dumps(dict(plan=plan, records=recs, screws=screws), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)


def add_parts(man):
    """compose entry `knee-shin-screws` (knee_shin_screws.bom.yaml): the shin frames + sleeves of both legs replaced by the
    edited ones (offset 0) and their knee wheel screws added."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        msg = (f"WARNING knee shin screws: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED shin frame stays in the "
               "manifest without its knee wheel screws; run `.venv/bin/python -B robot/body/motor-refit/knee_shin_screws.py build` first")
        print(msg)
        return [msg]
    built = json.loads((OUT / "records.json").read_text())
    recs, screws = built["records"], built["screws"]
    import re
    stale = re.compile(STALE_SCREWS)
    parts, log = [], []
    for p in man["parts"]:
        if p["name"] in screws or p["name"][2:].startswith((WASHER_PART + "_", KNEE_WASHER_PART + "_")):   # added again below
            continue
        if stale.fullmatch(p["name"]):
            log.append(f"{p['name']}: r1 C047 cheek screw, no hole of the ankle-pitch ST3025 under it: removed")
            continue
        if p["name"] in recs:
            p = dict(p); p.update(recs[p["name"]]); p.pop("native_step_offset_mm", None); p.pop("placement_offset_mm", None)
            p["knee_shin_screws"] = "edited by robot/body/motor-refit/knee_shin_screws.py"
        parts.append(p)
        if p["name"][2:] == SLEEVES and p["name"] in recs:   # the washers after their sleeves: medial ankle case (M2), knee horn (M3)
            for base, line, how in ((WASHER_PART, WASHER_LINE, "two on each medial ankle-case sleeve tube's end under the screw head"),
                                    (KNEE_WASHER_PART, KNEE_WASHER_LINE, "one on each knee horn screw's sleeve tube's end under the head")):
                for nm in sorted(k for k in recs if k.startswith(p["name"][:2] + base + "_")):
                    w = dict(p); w.update(recs[nm])
                    w.update(name=nm, physical_part_id=nm, bom_group=p["name"][:2] + base, role="standard_nominal", hardware_kind="washer",
                             material=f"{line['name']} ({BOM_CONFIG.material(nm, 'knee-shin-screws', fallback='HARDWARE_MATERIAL')})",
                             manufacturing=f"{line['name']} (bought), {how}")
                    parts.append(w)
    man["parts"] = parts + list(screws.values())
    return log + [f"{n}: replaced by knee_shin_screws.py" for n in recs] + [f"{n}: {s['screw_plan']['length_mm']:g} mm into {s['screw_plan']['hole_id']}"
                                                                     for n, s in screws.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build"])
    ap.parse_args()
    build()
