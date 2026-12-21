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
MIN_FLOOR = CFG["MIN_FLOOR"]
SLEEVE_SET_LENGTHS = TUBES["lengths_mm"]
KNEE_CASE, SADDLE = CFG["KNEE_CASE"], CFG["SADDLE"]
EDGE_ROUND, ROUND_UP, ROUND_SKIP = CFG["EDGE_ROUND"], CFG["ROUND_UP"], CFG["ROUND_SKIP"]
ROUND_KEEP, ROUND_RADII, ROUND_FORCE = CFG["ROUND_KEEP"], CFG["ROUND_RADII"], CFG["ROUND_FORCE"]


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


def outline_distance(shin, x, y, z, u, start=2.4):
    """Distance from a hole axis (x, y, z) to the frame's outline along the radial direction u (y-z): an in-plane ray from inside
    the plate material beyond the bore."""
    o = np.array([x, y + start * u[0], z + start * u[1]])
    loc, _, _ = shin.ray.intersects_location([o], [[0.0, u[0], u[1]]], multiple_hits=False)
    return float(start + np.linalg.norm(loc[0] - o)) if len(loc) else np.inf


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


def knee_stack(member, labels, holes, old, wheel, pt, lens):
    """The knee screws' stack on one flange (module doc, screws / sleeves): -> dict(s, ref, depth, x_open, face, x_in, x_out,
    L0, ss, washer, x_tube, x_seat)."""
    hs = [holes[k] for k in labels]
    s = float(np.sign(hs[0]["axis_out"][0]))
    ref, depth = hs[0]["reference_engagement_mm"], hs[0]["depth_mm"]
    x_open = float(np.median([h["opening"][0] for h in hs]))
    face = float(np.median([wheel_face(wheel, h["opening"], h["axis_out"]) for h in hs]))
    x_in = min(old[k][1][0] for k in labels) if s > 0 else max(old[k][1][3] for k in labels)     # the refit plate's face toward the wheel
    x_out = max(old[k][1][3] for k in labels) if s > 0 else min(old[k][1][0] for k in labels)    # the refit sleeves' outer end
    # the longest standard length whose window stack fits between the wheel face and the sleeves' outer end (as before)
    win = lambda L: L - pt - ref   # noqa: E731
    L0 = max(L for L in lens if 1.0 <= win(L) and (x_open + s * win(L) - face) * s <= (x_out - face) * s + 1e-6)
    # the span to 0.01 mm: the registration's noise (~0.003) must not drop a sleeve that fills the window exactly to the next shorter size
    ss = set_tube("M3", round((x_open + s * win(L0) - face) * s, 2))
    # an ISO 7092 M3 washer on the tube's end where the set tube is one washer thickness short of the window's head seat (module doc)
    w_t = KNEE_WASHER["thickness_mm"]
    washer = ss["pieces"] == 1 and abs(ss["recess"] - w_t) <= WASHER_TOL
    x_tube = face + s * ss["pieces"] * ss["length"]
    x_seat = x_tube + s * (w_t if washer else 0.0)
    if washer:
        assert (x_tube - x_in) * s < 0, f"{member}: the washer stack's tube end {x_tube:.3f} is not under the plate's inner face {x_in:.3f}"
    elif (x_seat - x_in) * s < MIN_FLOOR - 1e-6:
        need = MIN_FLOOR + (x_in - face) * s
        ss = set_tube("M3", float(min(L for L in SLEEVE_SET_LENGTHS if L >= need - 1e-6)))
        x_seat = x_tube = face + s * ss["pieces"] * ss["length"]
    ss.update(washers=int(washer), washer_mm=w_t if washer else 0.0)
    return dict(s=s, ref=ref, depth=depth, x_open=x_open, face=face, x_in=x_in, x_out=x_out, L0=L0, ss=ss, washer=washer,
                x_tube=x_tube, x_seat=x_seat)


def build_right():
    """The right frame, round by design (shin_frame.py, owner 2026-12-20, T-nk2bmr): the new body on the measured axes and cheek
    faces, the knee rings, saddle and channel added, the bores, pockets and the hub's channel cut, then every edge without a job
    rounded in one fillet call (round_free_edges). The hardware (screws, set tubes, washers) and every interface come from the same
    measurements as before: the refit's sleeve STEP (the bores' axes and the plates' faces), the registered knee wheel and ankle case
    (holes, faces), the old frame's mesh (the ankle cheeks' faces)."""
    import interfaces as I
    import screw_plan as SP
    import shin_frame as SF
    import trimesh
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
    S = load("R_" + SLEEVES)
    wheel, shin0 = body.mesh("R_" + WHEEL), body.mesh("R_" + PART)
    knee = next(j for j in man["joints"] if j["name"] == "R_knee")
    cy, cz = float(knee["origin_world_mm"][1]), float(knee["origin_world_mm"][2])
    ank = next(j for j in man["joints"] if j["name"] == "R_ankle_pitch")
    ay, az = float(ank["origin_world_mm"][1]), float(ank["origin_world_mm"][2])
    old, keep = {}, []                    # the refit's 8 knee sleeves (one per hole: the bores' axes, the plates' faces) and its others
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
    # the ankle cheeks' faces on the case (the slide-in clearance off its faces), measured on the old frame as before: the pads reach them
    cheek_in = {}
    for face, hs in ankle_case_holes(iface, "R_").items():
        s = float(np.sign(hs[0]["axis_out"][0]))
        gap = float(np.median([SP.stack_along_axis([shin0], h["opening"], h["axis_out"])["gap_mm"] for h in hs]))
        cheek_in[face] = float(np.median([h["opening"][0] for h in hs])) + s * gap
    flange = {member: float(np.median([wheel_face(wheel, holes[k]["opening"], holes[k]["axis_out"]) for k in labels]))
              for member, labels in GROUPS.items()}                   # the knee wheel's flange faces: the plates reach them
    # the idler screws' head seat, where the lateral plate's knee face lies
    lat_seat = knee_stack("idler", GROUPS["idler"], holes, old, wheel, pt, lens)["x_seat"]
    P = SF.build_base((cy, cz), (ay, az), (cheek_in["medial"], cheek_in["lateral"]), (flange["horn"], flange["idler"]), lat_seat)
    v, f = P.tessellate(0.05, 0.3)
    shin = trimesh.Trimesh(np.array([(q.X, q.Y, q.Z) for q in v]), np.array(f), process=True)   # the new body: outlines, cheek faces
    plate_r = SF.DISC_R
    face_out = {"horn": SF.MED_X[0], "idler": lat_seat}              # the plates' outer knee faces (the pockets run out through them)
    print(f"knee wheel registered as {holes[cap]['registered_member']} (rms {holes[cap]['registration_rms_mm']}); the cap's hole {cap}; "
          f"plate disc r {plate_r:.2f}", flush=True)
    add = []
    pockets, bores, sleeves, plan, screws, channels, empty, knee_washers = [], [], [], {}, [], [], [], []
    for member, labels in GROUPS.items():
        k_ = knee_stack(member, labels, holes, old, wheel, pt, lens)
        s, ref, depth, x_open, face, x_in, x_out = (k_[q] for q in ("s", "ref", "depth", "x_open", "face", "x_in", "x_out"))
        L0, ss, washer, x_tube, x_seat = (k_[q] for q in ("L0", "ss", "washer", "x_tube", "x_seat"))
        x_face = face_out[member]
        w_t = KNEE_WASHER["thickness_mm"]
        stack = (x_seat - x_open) * s
        pick = SP.choose_length(stack, depth, ref, lens, pt)
        hub_r = None
        if (face - x_in) * s < -0.5:      # the plate stands off the flange: the ring fills the gap, off the hub where there is one
            sec = wheel.section(plane_origin=[face + s * 1.0, 0, 0], plane_normal=[1, 0, 0])
            hub_r = float(np.hypot(*(np.asarray(sec.vertices)[:, 1:] - [cy, cz]).T).max()) if sec is not None else 0.0
        r_in = (hub_r + HUB_CLEAR) if hub_r else WHEEL_CENTRE_R
        if hub_r:                         # the plate reaches the flange face (shin_frame.py): the hub's room in it, up to the old plate face
            pockets.append(C.cylinder((face - s * 0.5, cy, cz), (x_in, cy, cz), r_in))
        channel_r = None
        if hub_r:                         # the hub sweeps through the ring as the frame slides on: a channel up to the plate face
            channel_r = hub_r + HUB_CHANNEL_CLEAR
            channels.append(hub_channel(*sorted((face - s * 1.0, x_in)), cy, cz, channel_r))
        if member == SADDLE["member"]:
            # the saddle under the plate (bom doc SADDLE): the plate's own outline, moved inward to the knee case's face + clearance,
            # from below_axis_mm[1] to [0] under the axis, cut clear of the wheel and of its sweep along HUB_SLIDE
            case = body.mesh("R_" + KNEE_CASE)
            x_case = float(case.vertices[:, 0].max() if s > 0 else case.vertices[:, 0].min()) + s * SADDLE["case_clear_mm"]
            near = wheel.vertices[(wheel.vertices[:, 0] - face) * s > -abs(x_in - x_case) - 1.0]
            wheel_r = float(np.hypot(near[:, 1] - cy, near[:, 2] - cz).max()) + SADDLE["wheel_clear_mm"]
            t = abs(x_in - x_case)
            z0, z1 = cz - SADDLE["below_axis_mm"][1], cz - SADDLE["below_axis_mm"][0]
            slab = C.common(P.wrapped, C.box((min(x_in, x_in + s * (t + RING_EMBED)), cy - 40.0, z0), (max(x_in, x_in + s * (t + RING_EMBED)), cy + 40.0, z1)))
            saddle = C.cut(C.translate(slab, (-s * t, 0.0, 0.0)), hub_channel(*sorted((x_case - s * 1.0, face)), cy, cz, wheel_r, length=40.0))
            add.append(saddle)
            plan["idler_saddle"] = dict(x=[round(x_case, 3), round(float(x_in), 3)], z=[round(z0, 2), round(z1, 2)], wheel_clear_r_mm=round(wheel_r, 3),
                                        volume_mm3=round(C.volume(saddle), 1))
        pockets.append(C.cylinder((x_in - s * 1.0, cy, cz), (x_face + s * 1.0, cy, cz), WHEEL_CENTRE_R))   # the plate's centre hole
        print(f"{member}: M3x{pick['length_mm']:g} (window M3x{L0:g}), sleeve {ss['length']:g} x {ss['pieces']} (set tube, recess {ss['recess']}) "
              f"+ {ss['washers']} M3 washer, "
              f"stack {stack:.3f} from the opening x {x_open:.2f}; flange face {face:.2f}, plate {x_in:.2f}..{x_face:.2f}, head seat {x_seat:.2f}, "
              f"engagement {pick['engagement_mm']} (ref {ref}), tip margin {pick['tip_margin_mm']}, hub r {hub_r}", flush=True)
        rows = []
        for i, k in enumerate(labels):
            h = holes[k]
            # bores, pockets and sleeves on the refit's bore axis (the r1 bolt circle): the registered opening lies within a few um of it
            ob = old[k][1]; y, z = float((ob[1] + ob[4]) / 2), float((ob[2] + ob[5]) / 2)
            assert np.hypot(y - h["opening"][1], z - h["opening"][2]) < 0.05, (k, y, z, h["opening"])
            if channel_r and slide_side(cy, cz, (y, z), channel_r + SLEEVE_OD / 2):
                # the hole in the hub's path (owner 2026-12-09, candidate D): no screw, no sleeve, no bore
                empty.append(k)
                rows.append(dict(hole=k, screw=None, note=f"in the horn hub's slide-on channel (r {channel_r:.2f} along {HUB_SLIDE}): "
                                                           "left empty, no bore"))
                continue
            u = np.array([y - cy, z - cz]); u = u / float(np.linalg.norm(u))
            edge = outline_distance(shin, (x_in + x_face) / 2, y, z, u)          # the plate's outline outward of the hole
            out = (u, edge + 2.0) if edge < TIP_R + SLOT_WITHIN else None
            if k == cap:                  # the cap's stack stays: its frame sleeve where it was, the bore through the ring
                a0, a1 = (ob[0], ob[3]) if s > 0 else (ob[3], ob[0])
                bores.append(C.cylinder((face - s * 0.5, y, z), (x_face + s * 0.5, y, z), SLEEVE_OD / 2))
                sleeves.append(C.cut(C.cylinder((a0, y, z), (a1, y, z), SLEEVE_OD / 2),
                                     C.cylinder((a0 - s * 0.5, y, z), (a1 + s * 0.5, y, z), SLEEVE_ID / 2)))
                pockets.append(pocket_along_x(a1, s, y, z, x_face + s * POCKET_TOP, TIP_R, FILLET_R, out=out))
                rows.append(dict(hole=k, screw=None, sleeve_from_x=round(float(a0), 3), sleeve_to_x=round(float(a1), 3),
                                 sleeve_gap_to_face_mm=round(float((a0 - face) * s), 3),
                                 note="the knee cap's M3x8 (thigh_shell.py cap_mount) is this hole's screw; its stack is unchanged"))
                continue
            # the press tip's pocket from the tube's end (the washer lies on it, the head on the washer); plain where it lies in the ring
            pockets.append(pocket_along_x(x_tube, s, y, z, x_face + s * POCKET_TOP, TIP_R, 0.0 if washer else FILLET_R, out=out))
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
                             outline_from_hole_mm=round(edge, 2), pocket_runs_through_rim=bool(out is not None)))
        plan[member] = dict(length_mm=pick["length_mm"], window_length_mm=L0, sleeve=ss, stack_mm=round(stack, 3), head_seat_x=round(x_seat, 3),
                            flange_face_x=round(face, 3), opening_x=round(x_open, 3), plate_in_x=round(float(x_in), 3),
                            plate_out_x=round(float(x_face), 3), hub_r_mm=hub_r, hub_room_r_mm=round(r_in, 3) if hub_r else None, holes=rows,
                            hub_channel_r_mm=round(channel_r, 3) if channel_r else None)
    a_pockets, a_bores, a_sleeves, a_washers, a_screws, a_plan = ankle_case(iface, shin, SP.screw_spec("M2", "M", HEAD))
    pockets, bores, sleeves, screws = pockets + a_pockets, bores + a_bores, sleeves + a_sleeves, screws + a_screws
    plan["ankle_case"] = a_plan
    plan["ankle_case_stale_sleeves_removed"] = [[round(float(v), 2) for v in (bbox(x)[:3] + bbox(x)[3:]) / 2] for x in stale]
    v0 = P.volume
    P = C.fuse(P.wrapped, *add)
    P = C.cut_many(P, pockets + bores)
    assert len(empty) == 1, f"the horn hub's channel should cross exactly one horn hole, crosses {empty}"
    P = C.cut(P, *channels)
    P = C.largest_solid(C.unify(P))
    assert C.valid(P), "shin frame is not a valid solid"
    import screw_plan as SP
    hw = [SP.screw_mesh(sp) for sp in screws] + [C_mesh(w) for w in a_washers + knee_washers]
    v_sharp = C.volume(P)
    P, plan["edges"] = round_free_edges(P, man, body, keep + sleeves, hw)
    assert C.valid(P), "rounded shin frame is not a valid solid"
    plan["edges"]["volume_change_mm3"] = round(C.volume(P) - v_sharp, 1)
    print(f"printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    plan.update(empty_hole=empty[0], hub_slide=HUB_SLIDE, plate_disc_r_mm=round(plate_r, 3), volume_before_mm3=round(v0, 1),
                volume_after_mm3=round(C.volume(P), 1), registered_member=holes[cap]["registered_member"], cap_hole=cap,
                ankle_sweep_r_mm=SF.SWEEP_R)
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
    """Round every free edge in one fillet call (round by design: build_upper_hip_connectors.rf_round_once, no search).
    Edges with a job (owner rule M-444xnf, 2026-11-30): the bed (the medial faces x 24.65, up ROUND_UP) and its first 1.05 mm, the
    sleeves' press lands, bore floors and head seats, and faces within 0.3 mm of a neighbour at standing (a concave edge within 0.8):
    the parts of the shell-pass body round the frame except those later steps replace (ROUND_SKIP), plus this build's sleeves,
    washers and screws; the boxes of ROUND_KEEP. -> (solid, report: the edges kept by job)."""
    import re
    from build123d import Solid
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import build_upper_hip_connectors as B
    import shin_frame as SF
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
    classify = B.rf_edge_classifier([_MeshNeighbour(m) for _, m in nb] + sl + [_MeshNeighbour(m) for m in hardware],
                                    up=ROUND_UP, sleeves=sl, r_outer=EDGE_ROUND[0], r_inner=EDGE_ROUND[1],
                                    keep_boxes=tuple((b["lo_mm"], b["hi_mm"], b["why"]) for b in ROUND_KEEP) + SF.lip_keep_boxes(),
                                    round_boxes=tuple((b["lo_mm"], b["hi_mm"]) for b in ROUND_FORCE))
    print(f"rounding the frame's free edges: {len(nb)} neighbours ({', '.join(n for n, _ in nb)}), {len(sl)} sleeves, "
          f"{len(hardware)} screws / washers", flush=True)
    out = B.rf_round_once(Solid(P), classify, "shin frame", radii=tuple((tuple(r["lo_mm"]), tuple(r["hi_mm"]), r["r"]) for r in ROUND_RADII))
    rep = B.rf_sharp_report(out, classify)
    return C.largest_solid(out.wrapped), rep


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
