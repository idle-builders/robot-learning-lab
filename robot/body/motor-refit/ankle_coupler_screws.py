"""Ankle coupler (R/L_ankle_coupler_combined): the four foot-roll horn screws and the eight ankle-pitch wheel screws mountable, the sleeves pressable (Idle T-9wpegg, T-kmcn4j).

The part comes from the motor refit (motor_refit.py: r1 coupler, roll-horn plate padded 3 mm at the back). Its four
NBK M3x4 screws were modelled with the head underside 0.8 mm inside the steel sleeve (head top on the sleeve end), reached
1.5 of the horn flange's 2.5 mm reference engagement, and three of the four heads sat inside the 3 mm pad; the horn
centre pocket (r 4.5) left 0.25 mm of wall to the sleeves on the 7 mm bolt circle. This script edits the refit STEP
with the same exact B-rep operations (cad_ops) and takes every hole position from the standard-part definition of the
registered horn (robot/actuators/interfaces/standard-parts.json, ST3215.horn+y.1-4, through screw_plan.hole_positions):

  screws    4 x ISO 7380-1 M3 (the NBK slim head is not a standard part; ISO 7380-1 starts at M3) into the horn flange
            (tapped through its 2.5 mm: reference engagement 2.5, hole depth 2.5). The standard length is the smallest one
            whose clamped stack (= L - point - reference engagement) is at least the plate's present floor under the
            sleeves (screw_plan.choose_length window), so the plate under the heads is not thinned: M3x6, stack 3.0.
  sleeves   full thickness of that stack (3.0, flush with the printed floor around the head), head on the outer face;
            the sleeve ends on the horn face (0.00 contact).
  floor     the stack plane is the head seat: a pocket of the heated tip's radius (press_lib TIP_D / 2) around each
            head removes the 3 mm back pad down to the floor (hex-key access and press-tool path in one cut); the hole
            on the thin side of the plate (no pad) gets a boss up to the plane.
  walls     the horn centre pocket is closed from r 4.5 to CENTRE_R between the floor and the horn face, so the printed
            wall between pocket and sleeve is 7 - CENTRE_R - 2.25 (two line widths = 0.84 at the 0.4 nozzle).

The ankle-pitch side (Idle T-kmcn4j): the plate clamps to the ST3025 output wheel with 8 sleeves, 4 on the horn flange
(ST3025.horn+z.1-4, through 3.0 thick, reference engagement 2.95) and 4 on the idler flange (ST3025.idler-z.1-4, through,
reference 3.5), and had no screws. The horn side plate floated 2.0 mm above the flange face (the sleeves ended on the
horn hub plane, not on the flange); the walls between sleeve and central hole were 0.25 mm. Same recipe as above, along x:
  holes     the hole positions of the registered right wheel (R_ankle_pitch_ST3025_output, horn and idler holes, rms 0.048),
            through screw_plan.hole_positions like the left.
  screws    3 + 4 x ISO 7380-1 M3x6 (screw_plan standard lengths; stack = L - point - reference engagement: horn 2.55, idler
            2.0; the plate is not thickened, the longest length whose stack fits), connector entry ankle_coupler_combined groups ST3025_horn / ST3025_idler in connector_screws.json.
  bosses    printed boss of radius EAR_R from the measured wheel face to the head seat under every sleeve (horn side: 2.0 mm
            long, clipped to the horn hub's radius + clearance; both clipped to a cylinder about the wheel axis SHIN_CLEAR inside the
            own shin's bore, measured from the shin mesh), so the sleeves end on the flange face (0.00 contact); the
            plate above is pocketed to the head seat as for the horn-roll side.
  rim       the plate's 0.6 mm locating rim is notched where the anvil annulus stands (it ended 0.4 / 3 mm beyond the wheel face).
  centre    the plate's central hole is closed to WHEEL_CENTRE_R (the shaft screws stay reachable).
  channel   the coupler slides onto the wheel along HUB_SLIDE (+z, step p036) and the horn hub (r 4.0, 2.0 tall) sweeps the
            horn-side bosses on the way: a channel of hub radius + HUB_CHANNEL_CLEAR from the flange face to the plate face, open
            along the slide. The horn hole it crosses (R ST3025.horn+z.3, the top one) has no screw (connector_screws.json lists
            the other three), no sleeve, and the plate's old bore there is filled (owner 2026-12-09, candidate D).
  rim trim  the 0.6 mm locating rim passed through both flanges on that slide: it is trimmed on the entry side of the axis,
            within the flange disc's radius + RIM_TRIM_CLEAR of the slide line, over each flange's thickness (both measured
            on the wheel mesh; a set 9.3 left slivers in the r 9.4 disc's path, T-xg6j6c).

Hardware set (T-nbjes7): every sleeve is the set's M3 tube 4.5 / 3.1 (set_stack, hardware_set.tube), flush on the clamped
face: horn roll side 3 mm (= the 3.0 stack), wheel idler 2 mm (= the 2.0 span), wheel horn 2 mm + an ISO 7092 M3 washer 0.5 on the
tube's end (= the 2.5 span; the head pocket's floor drops to the tube's end, the head seat stays, each washer is a part
{side}_WASHER_PART_<i>, and the coupler records that seat as screw_seat_planes for the generated screws).

Print cleanup (T-xg6j6c; printed up -x on R, +x on L: the wheel-horn cheek's outer face on the bed). Local, the look kept:
  idler     the head seat lay 0.075 under the plate's outer face: no pocket, the face is faced down to the seat (the boss
            lips stood 0.43 proud round the heads as knife-edged crowns).
  rim tip   the idler rim's face-side end (RIM_TIP_TRIM) is trimmed back radially: a knife where the anvil notch crossed it,
            and the far end of the -x print's widest ledge (43.7 mm one-sided span, bridge limit 40).
  skirt     horn side: between the wheel face and the plate the source rim was 0.43-0.58 mm; a skirt from SKIRT_R_IN to the
            bosses' clip closes it (and, below the axis, the rim's 0.4 mm overhang of the flange); the bosses end at the plate.
  pockets   the horn side's floor lies 0.025 under the plate: plain pockets (a fillet ran out in 0.05 mm wedges). A pocket whose
            rim crosses the outline at a shallow angle (over KNIFE_ARC_DEG of it under SLOT_WALL) is opened outward as a slot,
            on the wheel cheek and on the roll horn's back pad (the upper one from the depth where its knife starts).
  roll side the rim round the horn disc is thickened inward (HORN_RIM_R, was 0.58 mm); the +x ear that hung 0.7 mm over the
            bed gets a foot down to it (EAR_FOOT_GAP, EAR_FOOT_HALF_W).

Rounds (owner rule M-444xnf, only edges with a job stay sharp; legs warnings pass 2026-12-17): after every cut, each sharp edge
is rounded ROUND_R (convex, concave) unless it has a job, by the roll-flip connectors' rules and greedy fillet
(build_upper_hip_connectors.rf_round_part): the bed face and its first 1.05 mm along the print direction, the sleeves' press
lands, bore floors and head seats, faces against a neighbour at standing (the manifest's parts within NEAR_MM, the new
sleeves and washers). What OCC will not round is listed in records.json (plan.rounds.sharp_edges_kept, _exposed_at_mm).

  recreate:  .venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py apply   (patch the roll-flip variant manifest)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body"))
import cad_ops as C  # noqa: E402
import motor_refit as MR  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): the M3 sleeve tube and its lengths, the ISO 7092 M3 washer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("ankle-coupler-screws")   # configured values: robot/body/motor-refit/ankle_coupler_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/ankle-coupler-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
CONNECTOR = CFG["CONNECTOR"]
PART, SLEEVES, WASHER_PART = CFG["PART"], CFG["SLEEVES"], CFG["WASHER_PART"]
HORN = CFG["HORN"]

TUBE = HS.load()["tubes"]["sizes"]["M3"]                  # the set's M3 sleeve tube, 4.5 / 3.1 (an M3 screw passes 3.1)
R_SLEEVE = (TUBE["outer_dia_mm"] / 2.0, TUBE["inner_dia_mm"] / 2.0)
WASHER = HS.load()["washers"]["sizes"]["M3"]              # ISO 7092 M3: 3.2 / 6.0 x 0.5
SEAT_TOL = CFG["SEAT_TOL"]
EAR_LIP = CFG["EAR_LIP"]
FILLET_R = CFG["FILLET_R"]
TIP_R = CFG["TIP_R"]
EAR_R = CFG["EAR_R"]
                                    # annulus (press_lib ANVIL_D) rests on, where the 19.8 mm horn disc outline ends before it
CENTRE_R = CFG["CENTRE_R"]
CENTRE_OLD_R = CFG["CENTRE_OLD_R"]
WHEEL_CENTRE_R = CFG["WHEEL_CENTRE_R"]
ANVIL_R = CFG["ANVIL_R"]
RIM_NOTCH_L = CFG["RIM_NOTCH_L"]
SHIN_CLEAR = CFG["SHIN_CLEAR"]
HUB_CLEAR = CFG["HUB_CLEAR"]
POCKET_TOP = CFG["POCKET_TOP"]
BACK_PAD_TOP = CFG["BACK_PAD_TOP"]
HUB_SLIDE = CFG["HUB_SLIDE"]
HUB_CHANNEL_CLEAR = CFG["HUB_CHANNEL_CLEAR"]
RIM_TRIM_CLEAR = CFG["RIM_TRIM_CLEAR"]
FACE_TO_SEAT = CFG["FACE_TO_SEAT"]
SLOT_WALL = CFG["SLOT_WALL"]
KNIFE_ARC_DEG = CFG["KNIFE_ARC_DEG"]
RIM_TIP_TRIM = CFG["RIM_TIP_TRIM"]
SKIRT_R_IN = CFG["SKIRT_R_IN"]
EAR_FOOT_GAP = CFG["EAR_FOOT_GAP"]
EAR_FOOT_HALF_W = CFG["EAR_FOOT_HALF_W"]
HORN_RIM_R = CFG["HORN_RIM_R"]
RIM_TRIM_PROBE_R = CFG["RIM_TRIM_PROBE_R"]
RIM_TRIM_PAST = CFG["RIM_TRIM_PAST"]
ROUND_R = CFG["ROUND_R"]
NEAR_MM = 3.0         # neighbours for the edge jobs: parts whose box comes this close (the jobs reach 2.7 mm at most)


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def window_stack(length, point, ref):
    """Clamped stack that gives exactly the reference engagement for a standard length (screw_plan.choose_length)."""
    return length - point - ref


def set_stack(span):
    """The hardware-set clamp stack (T-nbjes7) for a head seat `span` mm from the clamped face: one set tube (hardware_set.tube)
    flush on that face and, where the tube ends one ISO 7092 M3 washer thickness (within SEAT_TOL) under the seat, that washer on
    the tube's end; the head seats on top, within SEAT_TOL of where it sat. -> dict(tube, washer, seat, line) in mm."""
    t = HS.tube("M3", span)
    assert t["pieces"] == 1, t
    w = WASHER["thickness_mm"] if abs(t["recess"] - WASHER["thickness_mm"]) <= SEAT_TOL else 0.0
    assert abs(span - t["length"] - w) <= SEAT_TOL, f"no set stack for a {span:.3f} mm span: tube {t['length']} + washer {w}"
    return dict(tube=float(t["length"]), washer=w, seat=float(t["length"]) + w, line=t["line"])


def washer_ring(a, b):
    """An ISO 7092 M3 washer from a to b (points on its axis)."""
    return C.cut(C.cylinder(a, b, WASHER["outer_dia_mm"] / 2.0), C.cylinder(a, b, WASHER["inner_dia_mm"] / 2.0))


def rounded_pocket(x, y0, z, y1, r, fr):
    """Pocket cutter: cylinder r from y0 to y1 with its bottom edge rounded by fr, so the cut leaves a filleted floor edge."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    cyl = C.cylinder((x, y0, z), (x, y1, z), r)
    ex = TopExp_Explorer(cyl, TopAbs_EDGE)
    mk = BRepFilletAPI_MakeFillet(cyl)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current())
        if abs(BRepAdaptor_Curve(e).Value(0.0).Y() - y0) < 1e-6 and abs(BRepAdaptor_Curve(e).Value(0.5 * (BRepAdaptor_Curve(e).FirstParameter() + BRepAdaptor_Curve(e).LastParameter())).Y() - y0) < 1e-6:
            mk.Add(fr, e)
        ex.Next()
    mk.Build()
    assert mk.IsDone()
    return mk.Shape()


def fillet_ear_junctions(P, holes, y_face, y_seat, centre):
    """Fillet the vertical concave edges where an ear's wall meets the horn-disc outline (peak stress sat there)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    def pick(S):
        out = []
        ex = TopExp_Explorer(S, TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge_s(ex.Current()); c = BRepAdaptor_Curve(e)
            if c.GetType() == GeomAbs_Line:
                a, b = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
                if abs(a.X() - b.X()) < 1e-4 and abs(a.Z() - b.Z()) < 1e-4 and abs(a.Y() - b.Y()) > 1.0 \
                        and y_face - 0.01 <= min(a.Y(), b.Y()) and max(a.Y(), b.Y()) <= y_seat + EAR_LIP + 0.01:
                    d = min(((a.X() - h["opening"][0]) ** 2 + (a.Z() - h["opening"][2]) ** 2) ** 0.5 for h in holes)
                    if abs(d - EAR_R) < 0.05:
                        out.append(e)
            ex.Next()
        return out
    done, skip = 0, set()
    for _ in range(60):          # one edge at a time on the current shape; edges the B-rep refuses are skipped
        cand = [e for e in pick(P) if (round(BRepAdaptor_Curve(e).Value(0).X(), 2), round(BRepAdaptor_Curve(e).Value(0).Z(), 2)) not in skip]
        if not cand:
            break
        e = cand[0]; key = (round(BRepAdaptor_Curve(e).Value(0).X(), 2), round(BRepAdaptor_Curve(e).Value(0).Z(), 2))
        try:
            mk = BRepFilletAPI_MakeFillet(P); mk.Add(FILLET_R, e); mk.Build()
            if mk.IsDone() and C.valid(mk.Shape()) and C.n_solids(mk.Shape()) == 1:
                P = mk.Shape(); done += 1; continue
        except Exception:
            pass
        skip.add(key)
    print(f"filleted {done} ear junction edges at r {FILLET_R}, skipped {len(skip)}", flush=True)
    return P


def pocket_along_x(x_seat, s, y, z, x_end, r, fr):
    """Pocket cutter along the x axis: cylinder r from the head seat x_seat outward (direction s) to x_end, the edge at the seat rounded by fr."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    cyl = C.cylinder((x_seat, y, z), (x_end, y, z), r)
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


WHEEL = CFG["WHEEL"]
WHEEL_GROUPS = CFG["WHEEL_GROUPS"]


def shin_bore_r(shin, cy, cz, x0=72.0, x1=80.0):
    """Radius of the shin's bore about the ankle-pitch axis (cy, cz): the nearest shin section vertex over the wheel-side span."""
    r = []
    for x in np.arange(x0, x1 + 1e-9, 1.0):
        sec = shin.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        if sec is not None:
            d = np.linalg.norm(np.asarray(sec.vertices)[:, 1:3] - np.array([cy, cz]), axis=1)
            d = d[(d > 8.0) & (d < 14.0)]
            if len(d):
                r.append(d.min())
    return float(min(r))


def axis_cylinder(xa, xb, cy, cz, r):
    """Cylinder about the wheel axis (along x) with its seam at 45 deg between the hole axes: a clip or hub cutter whose seam ran through
    a boss face left an unorientable face (BRepCheck) and unreliable booleans and distances on the right coupler."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(xa, cy, cz), gp_Dir(1, 0, 0), gp_Dir(0, 1, 1)), float(r), float(xb - xa)).Shape()


def slide_strip(xa, xb, cy, cz, half_w, length=30.0):
    """Box from xa to xb along x, from the axis line (cy, cz) out along HUB_SLIDE by length, half_w either side across it: the
    strip of the coupler that the wheel passes through while the coupler slides on."""
    d = np.array([0.0, *np.asarray(HUB_SLIDE, float)[1:]]); d /= np.linalg.norm(d)
    perp = np.array([0.0, -d[2], d[1]])
    a, b = np.array([xa, cy, cz]) - perp * half_w, np.array([xb, cy, cz]) + perp * half_w + d * length
    return C.box(np.minimum(a, b), np.maximum(a, b))


def slide_side(cy, cz, p, half_w):
    """True when the point p (y, z) lies on the slide-on side of the axis (cy, cz), within half_w of the line along HUB_SLIDE."""
    d = np.asarray(HUB_SLIDE, float)[1:]; d = d / np.linalg.norm(d)
    u = np.asarray(p, float) - [cy, cz]
    return float(u @ d) > 0 and abs(float(u @ [-d[1], d[0]])) < half_w


def inside(S, p):
    """True when the point p lies inside the solid S."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    return BRepClass3d_SolidClassifier(S, gp_Pnt(*map(float, p)), 1e-6).State() == TopAbs_IN


def radial_slot(p0, axis, u, half_w, length, height):
    """Box from the point p0 out along the unit direction u (normal to axis) by length, half_w either side across it, and
    height along axis: a head pocket opened outward as a slot of its own width."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    n, u = np.asarray(axis, float), np.asarray(u, float)
    o = np.asarray(p0, float) - np.cross(n, u) * half_w        # the box's local y is axis x u
    ax = gp_Ax2(gp_Pnt(*map(float, o)), gp_Dir(*map(float, n)), gp_Dir(*map(float, u)))
    return BRepPrimAPI_MakeBox(ax, float(length), 2.0 * float(half_w), float(height)).Shape()


def thin_arc_deg(S, c, e1, e2, r, wall, step=4.0):
    """Degrees of a pocket's rim (centre c, radius r, in the plane spanned by the unit vectors e1, e2) where the solid S stands
    beside it but less than `wall` thick: material just outside r, none at r + wall. A pocket whose rim crosses the outline at a
    shallow angle reads tens of degrees (a knife edge); a steep crossing reads a few."""
    out = 0.0
    for t in np.radians(np.arange(0.0, 360.0, step)):
        d = np.cos(t) * np.asarray(e1, float) + np.sin(t) * np.asarray(e2, float)
        if inside(S, np.asarray(c, float) + d * (r + 0.05)) and not inside(S, np.asarray(c, float) + d * (r + wall)):
            out += step
    return out


def sector(xa, xb, cy, cz, a0, a1, r):
    """Prism along x from xa to xb over the angles a0..a1 (deg, about the axis (cy, cz), 0 = +y, 90 = +z), out to radius r."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    t = np.radians(np.linspace(a0, a1, max(3, int(abs(a1 - a0) / 5) + 2)))
    rr = r / np.cos(np.radians(abs(a1 - a0) / (len(t) - 1) / 2))   # the chords stay outside r
    pts = [(cy, cz)] + [(cy + rr * np.cos(a), cz + rr * np.sin(a)) for a in t]
    poly = BRepBuilderAPI_MakePolygon()
    for y, z in pts:
        poly.Add(gp_Pnt(float(xa), float(y), float(z)))
    poly.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(float(xb - xa), 0.0, 0.0)).Shape()


def disc_radius(mesh, xa, xb, cy, cz):
    """Largest radius about the wheel axis (cy, cz) of the wheel mesh's vertices between xa and xb: the flange disc the
    coupler passes on the slide-on (the tessellation's vertices lie on the circle)."""
    v = np.asarray(mesh.vertices)
    sel = (v[:, 0] >= xa - 1e-6) & (v[:, 0] <= xb + 1e-6)
    return float(np.hypot(v[sel, 1] - cy, v[sel, 2] - cz).max())


def flange_back(mesh, base, s, cy, cz):
    """x of the flange's back face at RIM_TRIM_PROBE_R on the slide side: the second hit of an axial ray from outside the face."""
    d = np.array([0.0, *np.asarray(HUB_SLIDE, float)[1:]]); d /= np.linalg.norm(d)
    o = np.array([base + s * 5.0, cy, cz]) + d * RIM_TRIM_PROBE_R
    loc, _, _ = mesh.ray.intersects_location([o], [[-s, 0.0, 0.0]], multiple_hits=True)
    xs = sorted(loc[:, 0], key=lambda x: (x - o[0]) * -s)
    assert len(xs) >= 2 and abs(xs[0] - base) < 0.2, (xs, base)
    return float(xs[1])


def wheel_face(mesh, h, ring=3.0, n=8):
    """x of the wheel flange face around a hole: median of the first hit of axial rays on a ring around the hole opening."""
    a = np.asarray(h["axis_out"], float); o = np.asarray(h["opening"], float)
    pts = [o + np.array([0.0, ring * np.cos(t), ring * np.sin(t)]) + a * 8.0 for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    loc, ray, _ = mesh.ray.intersects_location(pts, [-a] * n, multiple_hits=False)
    return float(np.median(loc[:, 0])) if len(loc) else None


def wheel_side(P, old_sleeves, iface, st, mesh, old_part_mesh, shin_mesh):
    """Boss, head-seat pocket and closed centre for the 8 ankle-pitch sleeves of the right coupler; returns (part, new sleeves, plan)."""
    import screw_plan as SP
    g = SP.connectors()[CONNECTOR]["groups"]
    pt = st["point_mm"]
    lens = st["head_types"]["ISO 7380-1"]["M3"]["lengths"]
    grp = {name: SP.hole_positions(iface, "R_" + WHEEL, g[name]["holes"]) for name, _ in WHEEL_GROUPS}
    hh = grp["ST3025_idler"]               # the wheel axis: the centre of the four idler holes (the horn has three screws)
    assert len(hh) == 4, len(hh)
    cy = float(np.mean([h["opening"][1] for h in hh])); cz = float(np.mean([h["opening"][2] for h in hh]))
    add, pockets, bores, new_sleeves, washers, plan, notch, channels, rims, matched, facings = [], [], [], [], [], {}, [], [], [], [], []
    bore_r = shin_bore_r(shin_mesh, cy, cz)
    print(f"shin bore r {bore_r:.3f} about the ankle-pitch axis -> bosses clipped to r {bore_r - SHIN_CLEAR:.3f}", flush=True)
    for name, member in WHEEL_GROUPS:
        holes = grp[name]; h0 = holes[0]
        s = float(np.sign(h0["axis_out"][0]))
        ref, depth = h0["reference_engagement_mm"], h0["depth_mm"]
        x_open = float(h0["opening"][0])
        base = float(np.median([wheel_face(mesh, h) for h in holes]))                    # the printed boss stands on the real face
        mine = [b for b in (bbox(x) for x in old_sleeves)
                if any(abs((b[1] + b[4]) / 2 - h["opening"][1]) < 0.5 and abs((b[2] + b[5]) / 2 - h["opening"][2]) < 0.5 for h in holes)
                and abs((b[0] + b[3]) / 2 - base) < 6.0]
        assert len(mine) == len(holes), (name, len(mine), len(holes))
        matched += mine
        x_in = min(b[0] for b in mine) if s > 0 else max(b[3] for b in mine)             # plate face toward the wheel
        x_out = max(b[3] for b in mine) if s > 0 else min(b[0] for b in mine)            # plate face away from the wheel
        # the plate is not thickened: the longest standard length whose clamped stack fits between the wheel face and the plate's outer face
        L = max(l for l in lens if 1.0 <= window_stack(l, pt, ref) <= abs(x_out - base) + 1e-6)
        stack = window_stack(L, pt, ref)
        # hardware set (T-nbjes7): the set tube flush on the wheel face, an ISO 7092 washer on it where the tube is one washer short
        # of the head seat (horn: span 2.50 = tube 2 + washer 0.5, was a 2.5 shop sleeve; idler: tube 2 = span); the head seat stays
        sst = set_stack(abs(x_open + s * stack - base))
        x_tube = base + s * sst["tube"]                    # the tube's end: the pocket floor, the washer on it
        x_seat = base + s * sst["seat"]
        print(f"{name}: M3x{L:g} stack {stack:.2f} (ref {ref}, depth {depth}); opening x {x_open:.2f}, wheel face {base:.2f}, "
              f"plate {x_in:.2f}..{x_out:.2f}, set tube {sst['tube']:g} + washer {sst['washer']:g}, head seat {x_seat:.3f} "
              f"(was {x_open + s * stack:.3f})", flush=True)
        # a head seat less than FACE_TO_SEAT under the plate's outer face (idler: 0.075) makes no pocket, only a recess thinner
        # than a layer, with the boss lips standing 0.43 proud round it as knife-edged crowns: the outer face is faced down to
        # the seat instead, one flat face that the tube ends and the heads sit on (T-xg6j6c)
        faced = 0.0 < s * (x_out - x_seat) < FACE_TO_SEAT
        skirt = s * (x_in - base) > FACE_TO_SEAT          # the plate stands off the wheel face (horn: 2.025)
        # the flange disc the coupler passes on the slide-on, between the wheel face and the flange's back face
        back = flange_back(mesh, base, s, cy, cz)
        xr = sorted((base, back - s * RIM_TRIM_PAST))
        disc_r = disc_radius(mesh, *xr, cy, cz)
        clip_r = bore_r - SHIN_CLEAR
        hub_r = None
        if member == "horn":                     # the wheel's hub stands proud of the flange face under the plate: clip the boss to it
            sec = mesh.section(plane_origin=[base + s * 1.0, 0, 0], plane_normal=[1, 0, 0])
            v = np.asarray(sec.vertices)[:, 1:3] - np.array([cy, cz])
            d = np.linalg.norm(v, axis=1)
            hub_r = float(d[d < 6.0].max())
        for h in holes:
            y, z = float(h["opening"][1]), float(h["opening"][2])
            # with a skirt the boss ends at the plate's inner face: its part inside the plate, up to the lip over the seat, stood
            # 0.09 proud of the plate's outline and beside the pocket's slot left a 0.42 mm cap
            boss = C.cylinder((base, y, z), (x_in if skirt else x_seat + s * EAR_LIP, y, z), EAR_R)
            # inside the own shin's bore about the ankle-pitch axis, minus clearance: the flat box at outline_r + 0.3 left the boss
            # corners at r ~ 11.3 into the bore (r 10.98), 23 of 23 poses; a cylinder about the axis keeps every point of the boss under it
            xa, xb = sorted((base - s * 1.0, x_seat + s * (EAR_LIP + 1.0)))
            boss = C.common(boss, axis_cylinder(xa, xb, cy, cz, bore_r - SHIN_CLEAR))
            if hub_r:
                boss = C.cut(boss, axis_cylinder(*sorted((x_in, base - s * 1.0)), cy, cz, hub_r + HUB_CLEAR))
            add.append(boss)
            # the plate's thin locating rim ends beyond the wheel face: notch it where the anvil annulus stands (press_lib ANVIL_D)
            notch.append(C.cylinder((base, y, z), (base - s * RIM_NOTCH_L, y, z), ANVIL_R))
            # the horn side's floor (the tube's end, 2.0 off the wheel face) lies 0.025 under the plate's inner face, in the boss:
            # a fillet there ran out against the hub channel and the centre bore in 0.05 mm wedges, so that pocket is plain (T-xg6j6c)
            under = s * (x_tube - x_in) < 0
            if not faced:
                pockets.append(C.cylinder((x_tube, y, z), (x_out + s * POCKET_TOP, y, z), TIP_R) if under
                               else pocket_along_x(x_tube, s, y, z, x_out + s * POCKET_TOP, TIP_R, FILLET_R))
            # where the pocket comes within two lines of the cheek's outline it broke through in knife edges (0.05 mm): it is
            # opened outward, away from the axis, as a straight-sided slot of its own width (T-xg6j6c)
            u = np.array([y - cy, z - cz]); dist = float(np.linalg.norm(u)); u /= dist
            thin = 0.0 if faced else thin_arc_deg(P, (0.5 * (x_in + x_out), y, z), (0, 1, 0), (0, 0, 1), TIP_R, SLOT_WALL)
            if thin > KNIFE_ARC_DEG:
                xs = sorted((x_tube, x_out + s * POCKET_TOP))
                pockets.append(radial_slot((xs[0], y, z), (1, 0, 0), (0, *u), TIP_R, TIP_R + SLOT_WALL + 1.0, xs[1] - xs[0]))
                plan.setdefault("slots", []).append(dict(group=name, hole_yz=[y, z], thin_arc_deg=thin))
            bores.append(C.cylinder((base - s * 0.5, y, z), (x_tube + s * 0.5, y, z), R_SLEEVE[0]))
            new_sleeves.append(C.cut(C.cylinder((base, y, z), (x_tube, y, z), R_SLEEVE[0]),
                                     C.cylinder((base - s * 0.5, y, z), (x_tube + s * 0.5, y, z), R_SLEEVE[1])))
            if sst["washer"]:
                washers.append(washer_ring((x_tube, y, z), (x_seat, y, z)))
        add.append(C.cut(C.cylinder((x_in, cy, cz), (x_out, cy, cz), CENTRE_OLD_R + 0.3),
                         C.cylinder((x_in - 1, cy, cz), (x_out + s * 1, cy, cz), WHEEL_CENTRE_R)))
        pockets.append(C.cylinder((x_in - s * 1, cy, cz), (x_out + s * 1, cy, cz), WHEEL_CENTRE_R))
        plan[name] = dict(length_mm=L, stack_mm=stack, head_seat_x=x_seat, wheel_face_x=base, plate_in_x=x_in, plate_out_x=x_out,
                          tube_mm=sst["tube"], washer_mm=sst["washer"], sleeve_line=sst["line"],
                          hub_r_mm=hub_r, holes=[h.get("label") or h["hole_id"] for h in holes])
        if hub_r:                 # the hub sweeps the gap between face and plate as the coupler slides on: a channel up to the plate face
            hr = hub_r + HUB_CHANNEL_CLEAR
            xa, xb = sorted((base - s * 1.0, x_in))
            channels.append(C.fuse(slide_strip(xa, xb, cy, cz, hr), C.cylinder((xa, cy, cz), (xb, cy, cz), hr)))
            # the horn hole in the channel has no screw (connector_screws.json lists the other three): its old sleeve site
            # (an old sleeve no listed hole matched) has no sleeve and its old bore through the plate is filled
            old_b = [bbox(x) for x in old_sleeves]
            free = [b for b in old_b if not any(np.allclose(b, m) for m in matched) and abs((b[0] + b[3]) / 2 - base) < 6.0]
            assert len(free) == 1, f"expected the one horn sleeve site in the hub channel without a screw, found {len(free)}"
            fy, fz = float((free[0][1] + free[0][4]) / 2), float((free[0][2] + free[0][5]) / 2)
            assert slide_side(cy, cz, (fy, fz), hr + R_SLEEVE[0]), f"the empty horn site ({fy:.2f}, {fz:.2f}) is not in the hub channel"
            add.append(C.cylinder((x_in - s * 0.1, fy, fz), (x_out, fy, fz), R_SLEEVE[0] + 0.3))
            plan[name].update(hub_channel_r_mm=hr, hub_channel_x=[xa, xb], empty_site_yz=[fy, fz])
        # the 0.6 mm locating rim passes through the flange on the slide-on: trimmed on the entry side within the flange's width,
        # its half width the flange disc's measured radius + RIM_TRIM_CLEAR (T-xg6j6c: a set 9.3 left 0.07 mm slivers at
        # 4 +- 9.37 that the r 9.4 disc grazed on the way in, 0.019 mm3, and that printed as thin features under one line)
        rims.append(slide_strip(*xr, cy, cz, disc_r + RIM_TRIM_CLEAR))
        plan[name].update(rim_trim_x=xr, flange_disc_r_mm=disc_r, rim_trim_half_w_mm=disc_r + RIM_TRIM_CLEAR)
        # the horn side's 2.0 mm between the wheel face and the plate held the bosses and, between them, the source's locating rim
        # 0.43-0.58 mm thick (r 10.1-10.5), which also overhung the flange by 0.4 below the axis: a skirt from SKIRT_R_IN out to the
        # bosses' clip closes it to 0.79 mm, the outside as it was, over the gap and (below the axis, where the rim stood) over the
        # rim's overhang (the hub channel, the notches, the pockets and their slots are cut through it after) (T-xg6j6c)
        if skirt:
            b = bbox(C.common(P, C.cut(axis_cylinder(base - s * 3.0 if s > 0 else base, base if s > 0 else base - s * 3.0, cy, cz, 10.45),
                                       axis_cylinder(base - 4.0, base + 4.0, cy, cz, 9.95))))
            rim_end = b[0] if s > 0 else b[3]
            ring = lambda xa, xb: C.cut(axis_cylinder(*sorted((xa, xb)), cy, cz, clip_r),
                                        axis_cylinder(min(xa, xb) - 1.0, max(xa, xb) + 1.0, cy, cz, SKIRT_R_IN))
            add.append(ring(base, x_in))
            lo, hi = sorted((rim_end, base))
            add.append(C.common(ring(rim_end, base), C.box((lo - 1.0, cy - 20.0, cz - 20.0), (hi + 1.0, cy + 20.0, cz))))
            plan[name].update(skirt_r_mm=[SKIRT_R_IN, clip_r], skirt_x=sorted((rim_end, x_in)))
        # the rim's end on the face side (-y) of the idler: the anvil notch ran out across it in a knife (0.58 mm and less) and it
        # was the far end of a 43.7 mm one-sided ledge when printed up -x (bridge limit 40): trimmed back radially (T-xg6j6c)
        for t in RIM_TIP_TRIM:
            if t["group"] == name:
                rims.append(C.cut(sector(*xr, cy, cz, *t["deg"], clip_r + 3.0), axis_cylinder(xr[0] - 1, xr[1] + 1, cy, cz, disc_r + RIM_TRIM_CLEAR)))
                plan[name].update(rim_tip_trim_deg=t["deg"])
        if faced:                 # the outer face down to the head seat (above)
            b = bbox(P)
            lo, hi = sorted((x_seat, x_seat + s * 5.0))
            facings.append(C.box((lo, b[1] - 1, b[2] - 1), (hi, b[4] + 1, b[5] + 1)))
            plan[name].update(faced_to_seat_mm=s * (x_out - x_seat))
    v0 = C.volume(P)
    P = C.fuse(P, *add)
    P = C.cut_many(P, pockets + bores + notch)
    v1 = C.volume(P)
    P = C.cut(P, *channels)
    v2 = C.volume(P)
    P = C.cut(P, *rims)
    v3 = C.volume(P)
    if facings:
        P = C.cut(P, *facings)
    plan.update(hub_channel_removed_mm3=v1 - v2, rim_trim_removed_mm3=v2 - v3, faced_removed_mm3=v3 - C.volume(P))
    print(f"hub channel removed {v1 - v2:.2f} mm3, rim trim {v2 - v3:.2f} mm3, facing {v3 - C.volume(P):.2f} mm3", flush=True)
    P = C.largest_solid(P)
    assert C.valid(P), "edited coupler is not a valid solid"
    print(f"wheel side: printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    return P, new_sleeves, washers, plan


def build_right():
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as F
    man = json.loads(VARIANT.read_text())
    body = F.Body(man)
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import foot_roll_servo as FRS
    iface = FRS.snap_iface(I.instances(body, man))   # the horn's holes where foot_roll_servo placed them (no fit noise)
    st = SP.standards()
    pt = st["point_mm"]
    g = SP.connectors()[CONNECTOR]["groups"]["B13_horn"]
    holes = SP.hole_positions(iface, "R_" + HORN, g["holes"])
    # the refit originals (shell-pass manifest), not the variant: the variant already carries this script's output, a rebuild must not stack on it
    by = {p["name"]: p for p in json.loads(SHELL_PASS.read_text())["parts"]}

    def load(name):                       # body frame: the manifest's native offset applied once, saved with offset 0
        s = MR.load_step(by[name]["native_step"])
        return C.translate(s, by[name].get("native_step_offset_mm") or (0, 0, 0))
    P, S = load("R_" + PART), load("R_" + SLEEVES)

    h0 = holes[0]
    ref, depth = h0["reference_engagement_mm"], h0["depth_mm"]
    y_face = h0["opening"][1]
    old = []                              # the four sleeves on the horn: axis along y (axis_out is +y)
    keep = []
    for sol in C.solids(S):
        b = bbox(sol)
        c = ((b[0] + b[3]) / 2, (b[2] + b[5]) / 2)
        hit = any(abs(c[0] - h["opening"][0]) < 0.5 and abs(c[1] - h["opening"][2]) < 0.5 for h in holes)
        (old if hit else keep).append(sol)
    assert len(old) == 4 and len(keep) == len(C.solids(S)) - 4, (len(old), len(keep))
    floor_now = max(bbox(s)[4] for s in old) - y_face                       # present plate floor under the sleeves (2.8)
    lens = st["head_types"]["ISO 7380-1"]["M3"]["lengths"]
    L = min(l for l in lens if window_stack(l, pt, ref) >= floor_now - 1e-6)
    stack = window_stack(L, pt, ref)                                       # tip margin = depth - ref
    assert stack + depth - (L - pt) >= -1e-6, "tip passes the hole bottom"
    sst = set_stack(stack)                                                 # stack 3.0 = the set's 3 mm tube (was a 3.0 shop sleeve)
    assert not sst["washer"], sst                                          # the floor below is made by the pocket cut: no washer recess here
    y_seat = y_face + sst["seat"]
    print(f"M3x{L:g}: ref engagement {ref}, hole depth {depth}, floor now {floor_now:.2f} -> stack {stack:.2f}, "
          f"head seat y {y_seat:.2f}", flush=True)

    cx = float(np.mean([h["opening"][0] for h in holes])); cz = float(np.mean([h["opening"][2] for h in holes]))
    # the floor plane y_seat is made by the pocket cut alone (no coplanar fuse): ring and bosses stand proud of it first
    ring = C.cut(C.cylinder((cx, y_face, cz), (cx, BACK_PAD_TOP, cz), CENTRE_OLD_R + 0.3),
                 C.cylinder((cx, y_face - 1, cz), (cx, BACK_PAD_TOP + 1, cz), CENTRE_R))
    add, pockets, bores, new_sleeves = [ring], [C.cylinder((cx, y_face - 1, cz), (cx, BACK_PAD_TOP + 1, cz), CENTRE_R)], [], []
    for h in holes:
        x, _, z = h["opening"]
        add.append(C.cylinder((x, y_face, z), (x, y_seat + EAR_LIP, z), EAR_R))      # the lip above the floor is interior where the pad stands
        pockets.append(rounded_pocket(x, y_seat, z, BACK_PAD_TOP + POCKET_TOP, TIP_R, FILLET_R))
        bores.append(C.cylinder((x, y_face - 0.5, z), (x, y_seat + 0.5, z), R_SLEEVE[0]))
        new_sleeves.append(C.cut(C.cylinder((x, y_face, z), (x, y_seat, z), R_SLEEVE[0]),
                                 C.cylinder((x, y_face - 0.5, z), (x, y_seat + 0.5, z), R_SLEEVE[1])))
    # T-xg6j6c, printed up -x (the wheel-horn cheek's outer face, the part's largest x, on the bed):
    bed = bbox(P)[3]
    roll = dict(slots=[], feet=[])
    for h in holes:
        x, _, z = h["opening"]
        # a pocket within two lines of the back pad's outline broke through it in knife edges (0.06 mm): opened outward from
        # the horn's centre as a slot of its own width, as on the wheel side
        u = np.array([x - cx, z - cz]); u /= np.linalg.norm(u)
        # from the depth where the knife starts: the upper pocket is closed round by the plate up to y 21.9 and broke out
        # only through the pad above it (a slot from the seat left a 0.2 mm film of that plate)
        y0, thin = y_seat, 0.0
        for yy in np.arange(y_seat + 0.25, BACK_PAD_TOP, 0.25):
            thin = thin_arc_deg(P, (x, yy, z), (1, 0, 0), (0, 0, 1), TIP_R, SLOT_WALL)
            if thin > KNIFE_ARC_DEG:
                break
            y0 = yy
        if thin > KNIFE_ARC_DEG:
            pockets.append(radial_slot((x, y0, z), (0, 1, 0), (u[0], 0, u[1]), TIP_R, TIP_R + SLOT_WALL + 1.0, BACK_PAD_TOP + POCKET_TOP - y0))
            roll["slots"].append(dict(hole_xz=[x, z], from_y=float(y0), thin_arc_deg=thin))
        # an ear whose lowest point (largest x) hangs less than EAR_FOOT_GAP over the bed printed as a floating ceiling (5.2 mm2,
        # 0.72 mm up): a foot EAR_FOOT_HALF_W either side of the ear's axis takes it down to the bed
        if 0.0 < bed - (x + EAR_R) < EAR_FOOT_GAP:
            add.append(C.box((x + TIP_R, y_face, z - EAR_FOOT_HALF_W), (bed, y_seat, z + EAR_FOOT_HALF_W)))
            roll["feet"].append([x, z, bed - (x + EAR_R)])
    # the rim round the horn disc (r 9.9..10.48, below the horn face) was 0.58 mm, under one 0.62 line, and the foot's cup stands
    # 0.06 outside it (r 10.54, turning about the same axis): thickened inward to HORN_RIM_R[0], 0.15 off the horn (r 9.6) that
    # is screwed to the coupler, over the rim's own height (measured on the +x side)
    yr = bbox(C.common(P, C.box((cx + HORN_RIM_R[1] - 0.15, y_face - 3.0, cz - 0.2), (cx + HORN_RIM_R[1], y_face - 0.01, cz + 0.2))))[1]
    add.append(C.cut(C.cylinder((cx, yr, cz), (cx, y_face, cz), HORN_RIM_R[1]), C.cylinder((cx, yr - 1, cz), (cx, y_face + 1, cz), HORN_RIM_R[0])))
    roll.update(horn_rim_y=[yr, y_face], horn_rim_r_mm=HORN_RIM_R)
    print(f"roll side: slots {roll['slots']}, ear feet {roll['feet']}, horn rim y {yr:.2f}..{y_face:.2f} from r {HORN_RIM_R[0]}", flush=True)
    v0 = C.volume(P)
    # old bores out of the way first: the boss and ring fuse into solid, then the pockets and the new bores are cut
    P = C.fuse(P, *add)
    P = C.cut_many(P, pockets + bores)
    P = C.largest_solid(P)
    P = fillet_ear_junctions(P, holes, y_face, y_seat, (cx, cz))
    assert C.valid(P), "edited coupler is not a valid solid"
    print(f"printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    P, wheel_sleeves, wheel_washers, wheel_plan = wheel_side(P, keep, iface, st, body.mesh("R_" + WHEEL), body.mesh("R_" + PART), body.mesh("R_shin_combined"))
    v1 = C.volume(P)
    P, rounds = round_free_edges(P, body, new_sleeves + wheel_sleeves, wheel_washers)
    rounds["volume_before_mm3"] = round(v1, 1)
    return dict(part=P, sleeves=MR.compound(new_sleeves + wheel_sleeves), washers=wheel_washers,
                plan=dict(wheel=wheel_plan, roll=roll, rounds=rounds, length_mm=L, stack_mm=stack, head_seat_y=y_seat, plate_floor_before_mm=floor_now,
                          tube_mm=sst["tube"], sleeve_line=sst["line"],
                          centre_pocket_r_mm=CENTRE_R, pocket_r_mm=TIP_R, volume_before_mm3=v0, volume_after_mm3=C.volume(P)))


def round_free_edges(P, body, sleeves, washers):
    """Round every sharp edge of the edited coupler that has no job (module doc, Rounds). Neighbours: the manifest's parts whose
    box comes within NEAR_MM of the coupler's (not the coupler's own earlier build, its sleeves and washers), plus the new
    sleeves and washers. Returns (part, record)."""
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import build_upper_hip_connectors as RF
    from build123d import Compound
    up_s = BOM_CONFIG.part_entry("R_" + PART)["process"]["up"]                  # "-x": the axis the part's up points along
    up = np.zeros(3)
    up["xyz".index(up_s[1])] = 1.0 if up_s[0] == "+" else -1.0
    b = bbox(P)
    near = sorted(n for n, p in body.parts.items() if not n.startswith("R_" + PART) and p.get("bounds_mm")
                  and np.all(np.asarray(p["bounds_mm"][0]) < b[3:] + NEAR_MM) and np.all(np.asarray(p["bounds_mm"][1]) > b[:3] - NEAR_MM))
    sl = [Compound(s) for s in sleeves]
    neighbours = [body.mesh(n) for n in near] + sl + [Compound(w) for w in washers]
    P, rep = RF.rf_round_part(P, neighbours, up, sl, r_outer=ROUND_R[0], r_inner=ROUND_R[1], what="ankle coupler rounds")
    print(f"rounds: neighbours {near}", flush=True)
    return P, dict(radii_mm=ROUND_R, up=up_s, neighbours=near, sharp_edges_kept=rep, volume_after_mm3=round(C.volume(P), 1))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        parts = [(PART, r["part"], "printed"), (SLEEVES, r["sleeves"], "purchased")]
        parts += [(f"{WASHER_PART}_{i}", w, "purchased") for i, w in enumerate(r["washers"])]   # one part per washer: a set item each
        for base, shape, kind in parts:
            sh = shape if side == "R" else C.mirror_x(shape)
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "ankle-coupler-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
            recs[nm] = rec
    (OUT / "records.json").write_text(json.dumps(dict(plan=r["plan"], records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)



def swap_parts(parts):
    """The manifest part list with the ankle coupler + sleeves of both sides replaced by the edited ones (offset 0), the washers
    under the wheel-horn screw heads added after the sleeves, and the coupler's wheel-horn head seat recorded (screw_seat_planes:
    the generated screws seat on the washers, which are not among the clamped parts connector_screws.json names)."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING ankle coupler: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED coupler stays in the "
              "manifest; run `.venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py build` (T-9wpegg) first")
        return parts
    built = json.loads((OUT / "records.json").read_text())
    recs, wplan = built["records"], built["plan"]["wheel"]
    res = []
    for p in parts:
        if p["name"][2:].startswith(WASHER_PART + "_"):   # a manifest that already carries them: added again below
            continue
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("native_step_offset_mm", None); q.pop("placement_offset_mm", None)
            q["ankle_coupler_screws"] = "edited by robot/body/motor-refit/ankle_coupler_screws.py (T-9wpegg, T-kmcn4j)"
            if p["name"][2:] == PART:
                m = -1.0 if p["name"].startswith("L_") else 1.0
                q["screw_seat_planes"] = {g: [0, m * pl["head_seat_x"]] for g, pl in wplan.items()
                                          if isinstance(pl, dict) and pl.get("washer_mm")}
            res.append(q)
            if p["name"][2:] == SLEEVES:            # the washers after their sleeves (none in an older build the bootstrap pass reads)
                for nm in sorted(k for k in recs if k.startswith(p["name"][:2] + WASHER_PART + "_")):
                    w = dict(q); w.update(recs[nm])
                    w.update(name=nm, physical_part_id=nm, bom_group=p["name"][:2] + WASHER_PART, role="standard_nominal", hardware_kind="washer",
                             material=f"ISO 7092 M3 washer 3.2 / 6.0 x 0.5 ({BOM_CONFIG.material(nm, 'ankle-coupler-screws', fallback='HARDWARE_MATERIAL')})",
                             manufacturing="ISO 7092 M3 washer (bought) under an ankle-pitch horn screw head, on its sleeve tube's end")
                    res.append(w)
        else:
            res.append(p)
    return res


@contextlib.contextmanager
def only_connector():
    """screw_plan.connectors() restricted to this connector (roll_flip_checks.hip_screws walks all of them)."""
    import screw_plan as SP
    full = SP.connectors
    SP.connectors = lambda: {CONNECTOR: full()[CONNECTOR]}
    try:
        yield
    finally:
        SP.connectors = full


def patch_parts(parts, man):
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import roll_flip_checks as RF
    res = [p for p in swap_parts(parts) if not (p["name"][2:].startswith("B13_output_NBK_M3x4_H0p8_") and p["role"] == "fastener_proxy")]
    with only_connector():
        rows, _ = RF.hip_screws(res, man)
    return res + rows


def apply(variant: Path = VARIANT, out: Path | None = None):
    """Patch a roll-flip variant manifest in place (or into `out`)."""
    man = json.loads(variant.read_text())
    man["parts"] = patch_parts(man["parts"], man)
    (out or variant).write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", out or variant, len(man["parts"]), "parts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "apply"])
    ap.add_argument("--variant", default=str(VARIANT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build() if a.phase == "build" else apply(Path(a.variant), Path(a.out) if a.out else None)
