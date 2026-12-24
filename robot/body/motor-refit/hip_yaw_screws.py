"""Hip yaw-to-pitch connector (R/L_hip_yaw_to_pitch_combined) on the design kit, with its pressed sleeves.

Kit pattern (docs/design/design-kit.md section 3): a Y. One hub, the yaw drum on the yaw horn (4 x M3 on the r 7 bolt
circle), forks down into a flat plate on the hip pitch servo's (ST3025) horn-end face; the plate is a U round the pitch
output (an arc about the pitch axis, so the output turns in a constant gap). Three gussets (two side ones, one web under
the hub) carry the deck into the plate. Two mount arms carry the hip piece (R_hip_cheek_shell). Rounded everywhere:
plan corners in the 2D outlines, then `bevel_3d` on every 3D edge of the body before the sleeve bores are cut (sleeve
bores, the hub-centre pocket rim on the horn face and the arm floors' locating bores stay sharp: mating faces). Printed up -z
(PRINT_UP, T-7d5w9w; +y before): the four yaw sleeve bores stand along the layers and are round, the three front M2 bores lie
across them and are flat-topped teardrops toward -z (SLEEVE_TEAR_TOP).

Departure from the kit: the ST3025 is gripped on one face only (its horn-end face, 3 x M2 into its +z holes, M-kdwtjn):
the case has no idler on the other side and the pitch output passes through the plate; the interfaces are fixed (the
case, its holes and the hip piece's mount stay where they are, T-zqs8fr).

  yaw horn   4 x ST3215.horn+y.n (aluminium, tapped through the 2.5 mm flange, reference engagement 2.5 mm): the head seat
             sits at opening - (L - point - reference engagement) of the standard length L (screw_plan.choose_length); the
             deck's underside is that seat plane. One set tube YAW_TUBE (4.5 x 3.1) runs down from the horn face and the
             shorter set screw's head sits on its end in a counterbore up from the deck's underside. The drum (DRUM_R
             above the deck, under the spine chassis's hole) and the deck's hub disc (hub_radius: bolt circle + sleeve + 2.75)
             carry the sleeves; a centre pocket (HUB_POCKET_R) takes the horn's centre screw head.
  windows    the two screws on the plate's plane (yaw axes (59, -5) / (59, 9)) sit in windows through the plate under the
             deck (WINDOW_CLEAR round the M3 head); their ball-end hex key comes in tilted toward +x, past the plate below.
  front      ST3025.case+z holes (aluminium M2, depth 4.5, reference engagement 3.0) listed in connector_screws.json: the
             plate's inner face 0.02 mm off the case face (a relief round the case beside it), the M2 sleeve through the
             plate, the button heads seat on the plate's outer face (PLATE_X[1]).
  mount      two arms for the hip piece (R_hip_cheek_shell; values pelvis_form.bom.yaml MOUNT_*, mount_arms): from the
             plate's front / back end inboard over the piece's front / back ceiling, each with an ISO 4032 M3 pocket open
             toward -x, captive-nut lips, a teardrop clearance bore for the piece's ISO 10642 M3 from below and a round
             floor bore round the piece's locating sleeve.
  print      up -z (the horn face and the drum's top on the bed; see the definition's process up_source).
  recreate:  .venv/bin/python -B robot/body/motor-refit/hip_yaw_screws.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/motor-refit/hip_yaw_screws.py apply   (patch the roll-flip variant manifest)
"""
from __future__ import annotations

import argparse
import math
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
from design_kit import connector as K  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("hip-yaw-screws")   # configured values: robot/body/motor-refit/hip_yaw_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/hip-yaw-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): set tubes, button-head screws and their lengths
SET_HEAD, SET_LENGTHS = HS.load()["screws"]["head"], HS.load()["screws"]["lengths_mm"]
PART, SLEEVES = "hip_yaw_to_pitch_combined", "hip_yaw_to_pitch_combined_steel_sleeves"   # the manifest part names (after R_ / L_)

# configured values (hip_yaw_screws.bom.yaml config: the design decisions; unit and doc there)
R_SLEEVE_YAW, R_SLEEVE_FRONT = CFG["R_SLEEVE_YAW"], CFG["R_SLEEVE_FRONT"]
HUB_STACK, HUB_POCKET_R, POCKET_FLOOR_T = CFG["HUB_STACK"], CFG["HUB_POCKET_R"], CFG["POCKET_FLOOR_T"]
YAW_TUBE = CFG["YAW_TUBE"]
PRINT_UP = np.asarray(CFG["PRINT_UP"], float)    # the print direction (the definition's process.up): teardrop roofs point along it
DRUM_R, DECK_TOP, DECK_X1, DECK_CUT = CFG["DRUM_R"], CFG["DECK_TOP"], CFG["DECK_X1"], CFG["DECK_CUT"]
PLATE_X, PLATE_Y, PLATE_BOTTOM = CFG["PLATE_X"], CFG["PLATE_Y"], CFG["PLATE_BOTTOM"]
FRONT_PAD = CFG["FRONT_PAD"]
PAD_ROOT_R = 0.5           # mm: concave round of the pad on the plate
ARCH_R, CASE_RELIEF = CFG["ARCH_R"], CFG["CASE_RELIEF"]
WINDOW_CLEAR, WINDOW_BOTTOM = CFG["WINDOW_CLEAR"], CFG["WINDOW_BOTTOM"]
GUSSET_FOOT_Z, GUSSET_REACH_X, RIB_INSET = CFG["GUSSET_FOOT_Z"], CFG["GUSSET_REACH_X"], CFG["RIB_INSET"]
PLAN_R, OPENING_R, EDGE_R = CFG["PLAN_R"], CFG["OPENING_R"], CFG["EDGE_R"]
FOOT_ROUND, EAR_R, FOOT_SLOPE = CFG["FOOT_ROUND"], CFG["EAR_R"], CFG["FOOT_SLOPE"]
ARM_EDGE_R, ARM_END_R, ARM_SCREW_CHAMFER = CFG["ARM_EDGE_R"], CFG["ARM_END_R"], CFG["ARM_SCREW_CHAMFER"]
ARM_SLEEVE_CLEAR, NUT_LIP = CFG["ARM_SLEEVE_CLEAR"], CFG["NUT_LIP"]
SLEEVE_TEAR_TOP, SLEEVE_GABLE_DEG = CFG["SLEEVE_TEAR_TOP"], CFG["SLEEVE_GABLE_DEG"]
BED_CHAMFER = CFG["BED_CHAMFER"]
STAGES = {}                 # construction: intermediate solids of the last build_right (inspection)


YAW_CBORE_CLEAR = 0.25      # radial clearance of the yaw heads' counterbores over the button head (as the front M2 heads')


def set_tubes(thread: str, span: float, most: int = 3) -> dict:
    """Set tubes end to end that fill a span exactly (within 0.01 mm): the fewest pieces, then the fewest kinds, then the
    longest first; else the hardware set's tube (HS.tube: one or two equal pieces, the rest a recess under the head).
    -> dict(od, id, lengths [mm, from the clamp face], recess)."""
    import itertools
    hs = HS.load()["tubes"]
    d, Ls = hs["sizes"][thread], sorted(hs["lengths_mm"], reverse=True)
    for n in range(1, most + 1):
        fits = [c for c in itertools.combinations_with_replacement(Ls, n) if abs(sum(c) - span) <= 0.01]
        if fits:
            c = min(fits, key=lambda c: (len(set(c)), [-x for x in c]))
            return dict(od=d["outer_dia_mm"], id=d["inner_dia_mm"], lengths=list(c), recess=0.0)
    t = HS.tube(thread, span)
    return dict(od=t["od"], id=t["id"], lengths=[t["length"]] * t["pieces"], recess=t["recess"])


def window_stack(length, point, ref):
    """Clamped stack that gives exactly the reference engagement for a standard length (screw_plan.choose_length)."""
    return length - point - ref


def teardrop_z(x, y, z0, z1, r):
    """A bore along z of radius r with a 45 deg teardrop roof toward +y (the print's up, +y, on both sides: the mirror is in x);
    a round bore when the print's up is along z (the bore then stands along the layers)."""
    import numpy as np
    if abs(PRINT_UP[2]) > 0.999:
        return C.cylinder((x, y, z0), (x, y, z1), r)
    T = np.eye(4); c = np.sqrt(0.5); T[:2, :2] = [[c, -c], [c, c]]; T[0, 3], T[1, 3] = x, y + r * c
    return C.fuse(C.cylinder((x, y, z0), (x, y, z1), r), C.transform(C.box((-r / 2, -r / 2, z0), (r / 2, r / 2, z1)), T))


def sleeve_teardrop(p0, p1, r, top, corner_r=0.5, gable_deg=None):
    """Pressed-sleeve bore of radius r from p0 to p1, lying across the layers, with a flat-topped teardrop roof toward the
    print's up (+y on both sides: the mirror is in x): 45 deg flanks tangent to the circle, flat roof r + top from the axis,
    its two corners rounded corner_r (no sharp edge inside the bore). The sleeve keeps its press contact on the circle below
    the two tangent points (270 deg); the roof prints without support (the roll-flip connectors' rf_teardrop,
    robot/body/leg/build_upper_hip_connectors.py). With gable_deg the roof is instead two faces at that overhang angle (from
    the vertical, under the material's limit) tangent to the circle and meeting in a sharp ridge r / cos(90 - gable_deg) from
    the axis: lower than any flat roof the overhang check reads clear of the sleeve. A build123d Solid."""
    from build123d import Circle, Plane, Polygon
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = PRINT_UP - d * float(PRINT_UP @ d)
    if np.linalg.norm(u) < 1e-6:                        # the bore stands along the print's up: round, no roof
        return K.cyl(tuple(a), tuple(b), r)
    u /= np.linalg.norm(u)
    h = r + top                                          # roof height; flank half-width there r sqrt 2 - h
    w, k = r * math.sqrt(2.0) - h, r / math.sqrt(2.0)
    if gable_deg is None:
        prof = (Circle(r) + Polygon((0.0, 0.0), (k, k), (w, h), (-w, h), (-k, k), align=None)).clean().faces()[0]
        prof = K.fillet_2d(prof, corner_r, skip_xy=[(k, k), (-k, k)])
    else:
        th = math.radians(90.0 - gable_deg)                 # tangent points' polar angle from up
        tx, ty = r * math.sin(th), r * math.cos(th)
        prof = (Circle(r) + Polygon((0.0, 0.0), (tx, ty), (0.0, r / math.cos(th)), (-tx, ty), align=None)).clean().faces()[0]
    # sketch plane: origin a, normal d, local y = u (x_dir = u x d, so z x x = u)
    pl = Plane(origin=tuple(map(float, a)), x_dir=tuple(map(float, np.cross(u, d))), z_dir=tuple(map(float, d)))
    return K.extrude_z(prof, 0.0, float(np.linalg.norm(b - a))).moved(pl.location)


def fillet_loop(P, axis, at, r):
    """Fillet (radius r) every edge of the planar faces of P lying in the plane {axis} = at."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    mk = BRepFilletAPI_MakeFillet(P)
    ex = TopExp_Explorer(P, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face_s(ex.Current()); a = BRepAdaptor_Surface(f)
        if a.GetType() == GeomAbs_Plane:
            o = a.Plane().Location()
            n = a.Plane().Axis().Direction()
            if abs(abs((n.X(), n.Y(), n.Z())[axis]) - 1.0) < 1e-6 and abs((o.X(), o.Y(), o.Z())[axis] - at) < 1e-6:
                ee = TopExp_Explorer(f, TopAbs_EDGE)
                while ee.More():
                    mk.Add(r, TopoDS.Edge_s(ee.Current())); ee.Next()
        ex.Next()
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError(f"fillet_loop: r {r} at {'xyz'[axis]} {at} failed")
    return mk.Shape()


def cone(p0, p1, r0, r1):
    """build123d solid of a truncated cone from p0 (radius r0) to p1 (radius r1)."""
    from build123d import Solid
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = b - a
    return Solid(BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*a), gp_Dir(*d)), float(r0), float(r1), float(np.linalg.norm(d))).Shape())


def mount_arms():
    """The arms that carry the hip piece (R_hip_cheek_shell, pelvis_form.py mount_*; owner of the values: pelvis_form.bom.yaml
    MOUNT_*, T-zqs8fr 2026-11-28): per site a bar of rounded section (ARM_EDGE_R on its four long edges) from the screw (round
    end MOUNT_ARM_R) to the plate's outboard face, from the clamp face (on the piece's boss) up over the nut: a MOUNT_NUT_WALL
    floor, an ISO 4032 M3 pocket open toward -x (flats facing +-y) with a captive-nut lip on each wall, and a roof with the
    teardrop M3 clearance bore. The floor's bore round the piece's pressed sleeve (it stands through the floor to the nut:
    clamp head -> sleeve -> nut, steel only, and locates the piece) is returned apart, cut after the edge rounds.
    Returns (bars, cutters before the rounds, cutters after them, the nut pockets' insides as boxes (lo, hi)), OCC shapes."""
    import screw_plan as SP
    pf = BOM_CONFIG.section("pelvis-form")
    hs, th, ns = pf["MOUNT_HEAD"]
    nut = SP.standards()["nut_standards"][ns][th]
    cl = pf["MOUNT_NUT_CLEAR"]
    af = nut["s"] + cl                                   # pocket across flats (+-y)
    ac = af * 2.0 / 3 ** 0.5                             # and across corners (+-x)
    lip_r, lip_x = 1.0, 2.6                              # captive-nut lip: its radius, its axis inboard of the screw (mm)
    bars, pre, post, inside = [], [], [], []
    for i, ((x, y), zf) in enumerate(zip(pf["MOUNT_XY"], pf["MOUNT_FACE_Z"])):
        R, ya = pf["MOUNT_ARM_R"], pf["MOUNT_ARM_Y"][i]
        zn = zf + pf["MOUNT_NUT_WALL"]
        top = zn + nut["m"] + cl + pf["MOUNT_ROOF"]
        y0, y1 = (y - R, max(y + R, ya)) if i == 0 else (min(y - R, ya), y + R)
        x1 = min(pf["MOUNT_ARM_X1"], PLATE_X[1])   # ends in the plate's outboard face
        # x-z section: a rectangle, its corners rounded ARM_EDGE_R except the screw end's top one, a 45 deg chamfer
        # ARM_SCREW_CHAMFER: the nut pocket's mouth on that end face keeps 0.4 mm of flat over its 1.6 mm roof, and the free
        # end's round turns the chamfer into two 135 deg corners of the bed face's outline (a round under ARM_END_R + 0.3 left
        # a 90 deg one)
        from build123d import Polygon
        c = ARM_SCREW_CHAMFER
        sec = Polygon((x - R, zf), (x1, zf), (x1, top), (x - R + c, top), (x - R, top - c), align=None).faces()[0]
        sec = K.fillet_2d(sec, ARM_EDGE_R, skip_xy=[(x - R + c, top), (x - R, top - c)])
        arm = K.extrude_y(sec, y0, y1).wrapped
        ye = y0 if i == 0 else y1                        # the free end: its outline rounded ARM_END_R (< ARM_EDGE_R, so the
        bars.append(fillet_loop(arm, 1, ye, ARM_END_R))  # bed face keeps round corners)
        pocket = C.box((x - R - 1.0, y - af / 2, zn), (x + ac / 2, y + af / 2, zn + nut["m"] + cl))
        # captive nut: the lip stands NUT_LIP into the slot (the nut's flats pass it only when pushed); clear of the seated nut
        lips = [C.cylinder((x - lip_x, y + sg * (af / 2 + lip_r - NUT_LIP), zn - 0.1),
                           (x - lip_x, y + sg * (af / 2 + lip_r - NUT_LIP), zn + nut["m"] + cl + 0.1), lip_r)
                for sg in (-1.0, 1.0)]
        pre += [C.cut(pocket, *lips), teardrop_z(x, y, zn, top + 1.0, pf["MOUNT_BORE"] / 2)]
        # the pocket's inside (its mouth face excluded): the nut's seating faces and the lips stay sharp
        inside.append(((x - R + 0.05, y - af / 2 - 0.05, zn - 0.05), (x + ac / 2 + 0.05, y + af / 2 + 0.05, zn + nut["m"] + cl + 0.05)))
        # the floor's bore round the piece's sleeve: a teardrop toward the print's up (+y) cut flat 0.4 mm over the round,
        # so no support stands in it against the sleeve (the round bore's roof took 6.8 mm2 of support on the sleeve's face;
        # the 1.2 mm flat roof is a bridge 0.6 mm off the sleeve)
        rb = pf["MOUNT_SLEEVE"][0] / 2 + ARM_SLEEVE_CLEAR
        from build123d import Circle, Polygon as Poly, Pos, Rectangle
        k = rb / 2 ** 0.5                                # the 45 deg tangent points
        if abs(PRINT_UP[2]) > 0.999:                     # printed along z: the bore stands along the layers, round
            tear = (Pos(x, y) * Circle(rb)).faces()[0]
        else:
            tear = (Pos(x, y) * Circle(rb) + Poly((x - k, y + k), (x + k, y + k), (x, y + rb * 2 ** 0.5), align=None)).clean()
            tear = (tear & (Pos(x, y + rb + 0.4 - 2 * rb) * Rectangle(4 * rb, 4 * rb))).faces()[0]
            # the flat roof's two corners rounded 0.5 (no sharp edge in the bore)
            tear = K.fillet_2d(tear, 0.5, skip_xy=[(x - k, y + k), (x + k, y + k)])
        post.append(K.extrude_z(tear, zf - 1.0, zn + 0.1).wrapped)
        print(f"mount arm {i}: axis ({x}, {y}), clamp face z {zf}, nut seat z {zn:.2f}, top z {top:.2f}", flush=True)
    return bars, pre, post, inside


# ---------------------------------------------------------------------------------------------- edge rounds
# The kit's bevel_3d fillets each OCC contour on its own and keeps it only when it builds; on this part (plate, deck, drum,
# gussets, windows) most contours failed that way (175 of 210 edges left sharp). round_edges fillets all edges in one OCC
# fillet when that builds and otherwise the largest set it finds greedily, then retries what is left at half and a quarter
# of the radius; convexity is taken from the solid (a point in the bisector of the two faces), not from the face types.
def edge_info(shape, min_dev=20.0, skip_cyl_r=0.99, keep_out=(), select=None):
    """[(edge, convex, dev)] for every edge between two faces deviating > min_dev deg (no edge of a cylinder under skip_cyl_r;
    with `select`, only the edges whose midpoint it accepts)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.gp import gp_Pnt, gp_Vec
    ef = TopTools_IndexedDataMapOfShapeListOfShape(); TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef)
    out = []

    def normal(f, p):
        pr = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(f)); u, v = pr.LowerDistanceParameters()
        q, n = gp_Pnt(), gp_Vec(); BRepGProp_Face(f).Normal(u, v, q, n)
        a = np.array([n.X(), n.Y(), n.Z()]); return a / np.linalg.norm(a)
    for i in range(1, ef.Extent() + 1):
        e = TopoDS.Edge_s(ef.FindKey(i))
        L = ef.FindFromIndex(i)
        if BRep_Tool.Degenerated_s(e) or L.Extent() != 2:
            continue
        f1, f2 = TopoDS.Face_s(L.First()), TopoDS.Face_s(L.Last())
        if f1.IsSame(f2):
            continue
        if any(BRepAdaptor_Surface(f).GetType() == GeomAbs_Cylinder and BRepAdaptor_Surface(f).Cylinder().Radius() < skip_cyl_r for f in (f1, f2)):
            continue
        c = BRepAdaptor_Curve(e); p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        n1, n2 = normal(f1, p), normal(f2, p)
        dev = math.degrees(math.acos(np.clip(n1 @ n2, -1, 1)))
        if dev < min_dev:
            continue
        P = np.array([p.X(), p.Y(), p.Z()])
        if any(np.all(P > np.asarray(lo)) and np.all(P < np.asarray(hi)) for lo, hi in keep_out):
            continue
        if select is not None and not select(P):
            continue
        tp, tv = gp_Pnt(), gp_Vec(); c.D1(0.5 * (c.FirstParameter() + c.LastParameter()), tp, tv)
        t = np.array([tv.X(), tv.Y(), tv.Z()]); t /= np.linalg.norm(t)
        ds = []
        for f, n in ((f1, n1), (f2, n2)):
            d = np.cross(n, t); d /= np.linalg.norm(d)
            on = []
            for sg in (1.0, -1.0):
                q = P + sg * 0.02 * d
                fc = BRepClass_FaceClassifier(f, gp_Pnt(*q), 1e-4)
                on.append(fc.State() == TopAbs_IN)
            ds.append(d if on[0] and not on[1] else (-d if on[1] and not on[0] else d))
        m = P + 0.02 * (ds[0] + ds[1])
        cl = BRepClass3d_SolidClassifier(shape, gp_Pnt(*m), 1e-6)
        out.append((e, cl.State() == TopAbs_IN, dev, P))
    return out


def _try_fillet(cur, items, rc, rv, scale):
    """The shape with the given edges filleted (convex rc, concave rv, times scale), or None when OCC fails or the result is
    invalid. Each attempt runs first in a forked child: an OCC fillet can crash the process (it did on the arm's nut
    pocket lips), so the parent builds it only after the child came back clean."""
    import os
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepCheck import BRepCheck_Analyzer

    def make():
        mk = BRepFilletAPI_MakeFillet(cur)
        for e, cv, dev, P in items:
            mk.Add((rc if cv else rv) * scale, e)
        try:
            mk.Build()
            if mk.IsDone():
                sh = mk.Shape()
                if BRepCheck_Analyzer(sh).IsValid():
                    return sh
        except Exception:
            pass
        return None
    sys.stdout.flush(); sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        ok = make() is not None
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
        return None
    return make()


def touching(items):
    """The edges of edge_info's rows in groups that share vertices."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopAbs import TopAbs_VERTEX
    ids, groups = TopTools_IndexedMapOfShape(), []
    for it in items:
        m = TopTools_IndexedMapOfShape(); TopExp.MapShapes_s(it[0], TopAbs_VERTEX, m)
        vs = {ids.Add(m.FindKey(i)) for i in range(1, m.Extent() + 1)}
        hit = [g for g in groups if g[0] & vs]
        groups = [g for g in groups if not g[0] & vs] + [(set().union(vs, *(g[0] for g in hit)), [q for g in hit for q in g[1]] + [it])]
    return [g[1] for g in groups]


def round_edges(solid_b123d, r_convex, r_concave, min_dev=20.0, skip_cyl_r=0.99, keep_out=(), chunk=12,
                log=lambda m: print(m, flush=True), select=None):
    """Fillet every sharp edge (convex r_convex, concave r_concave): all in one OCC fillet when it builds, else per group of
    touching edges (a refused edge spoils only its own group): the group in one fillet, else the largest set in it found
    greedily (chunks, then single edges; three edge orders, the one that keeps most); the edges left are retried at 1/2, 1/4
    and 1/8 of the radius on the result. Returns (solid, edges left [(point, dev)])."""
    from build123d import Solid
    cur = solid_b123d.wrapped

    def greedy(order, scale):
        keep = []
        for k in range(0, len(order), chunk):
            part = order[k:k + chunk]
            if _try_fillet(cur, keep + part, r_convex, r_concave, scale) is not None:
                keep += part
                continue
            for it in part:
                if _try_fillet(cur, keep + [it], r_convex, r_concave, scale) is not None:
                    keep.append(it)
        return keep

    def best_of(items, scale):
        best = []
        for order in (items, items[::-1], sorted(items, key=lambda t: t[1])):   # as found, reversed, concave first
            keep = greedy(order, scale)
            if len(keep) > len(best):
                best = keep
            if len(best) == len(items):
                break
        return best
    for scale in (1.0, 0.5, 0.25, 0.12):
        info = edge_info(cur, min_dev, skip_cyl_r, keep_out, select)
        if not info:
            break
        sh = _try_fillet(cur, info, r_convex, r_concave, scale)
        if sh is None:
            groups = touching(info)
            if len(groups) > 1:
                best = [it for g in groups for it in (g if _try_fillet(cur, g, r_convex, r_concave, scale) is not None else
                                                      best_of(g, scale) if len(g) > 1 else [])]
                sh = _try_fillet(cur, best, r_convex, r_concave, scale) if best else None
            if len(groups) == 1 or (best and sh is None):
                best = best_of(info, scale)
                sh = _try_fillet(cur, best, r_convex, r_concave, scale) if best else None
            log(f"round_edges x{scale}: {len(best)} of {len(info)} edges" + (": " + ", ".join(
                f"{'convex' if cv else 'concave'} {dev:.0f} deg at {np.round(P, 2).tolist()}" for _, cv, dev, P in best) if scale < 1.0 else ""))
        else:
            log(f"round_edges x{scale}: all {len(info)} edges" + (": " + ", ".join(
                f"{'convex' if cv else 'concave'} {dev:.0f} deg at {np.round(P, 2).tolist()}" for _, cv, dev, P in info) if scale < 1.0 else ""))
        if sh is not None:
            cur = sh
    left = [(P, dev) for e, cv, dev, P in edge_info(cur, min_dev, skip_cyl_r, keep_out, select)]
    return Solid(cur), left


def _b(sh):
    """build123d Solid of an OCC shape (its largest solid)."""
    from build123d import Solid
    return Solid(C.largest_solid(sh))


def build_right():
    import numpy as np
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as F
    man = json.loads(SHELL_PASS.read_text())
    body = F.Body(man)
    iface = I.instances(body, man)
    st = SP.standards()
    pt = st["point_mm"]
    groups = SP.connectors()["hip_yaw_to_pitch_combined"]["groups"]      # which defined holes: connector_screws.json
    yaw = SP.hole_positions(iface, "R_yaw_upper_horn_reference", groups["A14_yaw"]["holes"])
    front = SP.hole_positions(iface, "R_hip_pitch_ST3025_case", groups["A14_front"]["holes"])
    pitch = body.joints["R_hip_pitch"]["origin_world_mm"]                # the pitch axis runs along x through (y, z)
    py, pz = float(pitch[1]), float(pitch[2])
    axes = [tuple(round(float(v), 2) for v in h["opening"][:2]) for h in yaw]
    hub = tuple(np.mean(axes, axis=0).round(3))                          # the yaw axis: centre of the bolt circle
    bolt_r = float(np.mean([np.hypot(x - hub[0], y - hub[1]) for x, y in axes]))
    yaw_top = round(float(yaw[0]["opening"][2]), 3)                      # the horn face

    # ---- yaw horn: the set's M3 button head (ISO 7380-1; ISO 4762 before the hardware set, T-nbjes7), the shortest set length
    # whose clamped stack (horn face to the deck's underside, the head seat) is at least HUB_STACK
    h0 = yaw[0]
    ref, depth = h0["reference_engagement_mm"], h0["depth_mm"]
    lens = SET_LENGTHS["M3"]
    L = min(l for l in lens if window_stack(l, pt, ref) >= HUB_STACK)
    stack = window_stack(L, pt, ref)
    seat = round(yaw_top - stack, 2)                                     # the deck's underside
    head_r = st["head_types"][SET_HEAD]["M3"]["dk"] / 2                 # 2.85 (the ISO 4762 head: 2.75)
    print(f"yaw: M3x{L:g}, ref engagement {ref}, hole depth {depth}, stack {stack:.2f}, head seat z {seat:.2f}, hub {hub}, "
          f"bolt circle r {bolt_r:.2f}", flush=True)

    # ---- front: M2 ISO 7380-1 into the defined case holes
    f0 = front[0]
    ref_f, depth_f = f0["reference_engagement_mm"], f0["depth_mm"]
    lens_f = SET_LENGTHS["M2"]
    x_face = f0["opening"][0] + 0.02                       # the case face reads 56.64-56.65: the plate 0.02 off it
    ss_f = set_tubes("M2", PLATE_X[1] - x_face, most=1)        # the front sleeve: a set tube from the case face (T-nbjes7);
    seat_f = x_face + sum(ss_f["lengths"])                      # the head sits on its end, in a counterbore under the plate's face
    # the upper holes' tubes run through the pad (FRONT_PAD), their heads on the tubes' ends, the pad's face
    pad_t, FRONT_PAD_YZ = FRONT_PAD
    pza, pzb = min(q[1] for q in FRONT_PAD_YZ), max(q[1] for q in FRONT_PAD_YZ)
    on_pad = lambda h: pza < h["opening"][2] < pzb  # noqa: E731
    seat_pad = x_face + sum(set_tubes("M2", pad_t, most=1)["lengths"])
    stack_f = seat_f - x_face
    # the yaw stack: one set tube YAW_TUBE from the horn face, the head on its end in a counterbore up from the deck's underside
    # (T-7d5w9w; the set tubes 6 + 6 end to end before, T-nbjes7: the lower tube's end lay inside the upper one's bore, where no
    # press tip reaches it, and the joint read as loose tubes). The set screw whose engagement past the tube reaches the
    # reference: M3x12 on the 8 mm tube engages 3.5 mm, 1.0 past the horn's 2.5 mm flange, its point where the M3x16 on 6 + 6
    # had it (0.7 mm from the yaw servo case)
    assert YAW_TUBE in HS.load()["tubes"]["lengths_mm"] and YAW_TUBE < stack, "yaw tube: a set length shorter than the stack"
    ss_y = dict(od=2 * R_SLEEVE_YAW[0], id=2 * R_SLEEVE_YAW[1], lengths=[YAW_TUBE], recess=round(stack - YAW_TUBE, 3))
    L_yaw = min(l for l in lens if l - pt - YAW_TUBE >= ref)
    print(f"yaw: set tube {YAW_TUBE:g}, M3x{L_yaw:g} engaged {L_yaw - pt - YAW_TUBE:.2f}, head counterbore {ss_y['recess']:.2f} deep", flush=True)
    Lf = min(l for l in lens_f if l - pt - stack_f >= ref_f)
    print(f"front: M2x{Lf:g}, ref engagement {ref_f}, depth {depth_f}, stack {stack_f:.2f}, seat x {seat_f:.2f}", flush=True)

    # ---- 1. plate: y-z outline (U round the pitch output) extruded across x; foot corners FOOT_ROUND [front, back], arch ends 1.0
    from build123d import Circle, Polygon, Pos, Rectangle
    y0, y1 = PLATE_Y
    ys, zs = FOOT_SLOPE                                                   # the front leg's edge slopes back from z zs to y ys at its bottom
    rect = Polygon((y0, zs), (ys, PLATE_BOTTOM), (y1, PLATE_BOTTOM), (y1, DECK_TOP), (y0, DECK_TOP), align=None)
    face = (rect - Pos(py, pz) * Circle(ARCH_R)).faces()[0]
    top = [(y0, DECK_TOP), (y1, DECK_TOP)]                                # square: the deck's corners continue them
    arch_ends = [(py + s * float(np.sqrt(ARCH_R ** 2 - (PLATE_BOTTOM - pz) ** 2)), PLATE_BOTTOM) for s in (-1, 1)]
    foot = [(ys, PLATE_BOTTOM), (y1, PLATE_BOTTOM)]                     # front (-y), back (+y) bottom corners
    for k_, rf in enumerate(FOOT_ROUND):
        face = K.fillet_2d(face, rf, r_inner=rf, skip_xy=top + arch_ends + [foot[1 - k_], (y0, zs)])
    face = K.fillet_2d(face, OPENING_R, r_inner=OPENING_R, skip_xy=top + foot)
    plate = K._common().extrude_xy_to_x(face, *PLATE_X)
    # relief round the case's horn-end face: the plate's inner face 0.02 off it there, PLATE_X[0] beside it
    case = body.mesh("R_hip_pitch_ST3025_case").bounds
    my, ztop = CASE_RELIEF
    # its walls slope 45 deg from the plate's inner face to the relief's floor (a 0.86 mm step takes no 1.0 mm concave round)
    d = x_face - PLATE_X[0]
    ya, yb = case[0][1] - my, case[1][1] + my
    xo = PLATE_X[0] - 1.0
    trap_y = Polygon((xo, ya - d - 1.0), (x_face, ya), (x_face, yb), (xo, yb + d + 1.0), align=None).faces()[0]
    trap_z = Polygon((xo, PLATE_BOTTOM - 1.0), (x_face, PLATE_BOTTOM - 1.0), (x_face, ztop), (xo, ztop + d + 1.0), align=None).faces()[0]
    relief = K.largest(K.boolean("common", K.extrude_z(trap_y, PLATE_BOTTOM - 1.0, ztop + d + 1.0),
                                 [K.extrude_y(trap_z, ya - d - 1.0, yb + d + 1.0)]))
    # windows: the two screws on the plate's plane, their heads under the deck, WINDOW_CLEAR round them
    win = [(x, y) for x, y in axes if abs(x - hub[0]) < 1.0]
    wins = [K._common().extrude_xy_to_x(K.rounded_rect(y - head_r - WINDOW_CLEAR, y + head_r + WINDOW_CLEAR, WINDOW_BOTTOM,
                                                     seat + 3.0, OPENING_R), PLATE_X[0] - 1.0, PLATE_X[1] + 1.0) for x, y in win]
    plate = K.largest(K.boolean("cut", plate, [relief] + wins))

    # ---- 2. deck: x-y outline (the plate's top, out to DECK_X1, its +x corners cut, and the hub disc hub_radius about the
    # yaw axis), plan corners PLAN_R, from the seat plane to DECK_TOP; the drum DRUM_R above it up to the horn face
    from build123d import Polygon
    (cx0, cy0), (cx1, cy1) = DECK_CUT
    mir = lambda yy: 2 * hub[1] - yy
    poly = Polygon((PLATE_X[0], y0), (cx0, cy0), (cx1, cy1), (DECK_X1, cy1), (DECK_X1, mir(cy1)), (cx1, mir(cy1)),
                   (cx0, y1), (PLATE_X[0], y1), align=None)
    # the kit's hub radius, or more: the deck's ring round the drum keeps room for the drum's root round and the disc's
    # edge round (EDGE_R concave + convex)
    hub_disc_r = max(K.hub_radius(bolt_r, "M3"), DRUM_R + EDGE_R[0] + EDGE_R[1] + 0.05)
    deck_face = (poly + Pos(*hub) * Circle(hub_disc_r)).clean().faces()[0]
    # the hub disc meets the plate's inboard face in two concave vertical edges, left to the 3D rounds (a plan fillet there
    # runs tangent into that face and its end does not fillet against the plate below)
    meet = [(PLATE_X[0], hub[1] + s_ * float(np.sqrt(hub_disc_r ** 2 - (hub[0] - PLATE_X[0]) ** 2))) for s_ in (-1, 1)]
    deck_face = K.fillet_2d(deck_face, PLAN_R, r_inner=PLAN_R, skip_xy=[(PLATE_X[0], y0), (PLATE_X[0], y1)] + meet)
    deck = K.extrude_z(deck_face, seat, DECK_TOP)
    drum = K.cyl((hub[0], hub[1], DECK_TOP - 0.5), (hub[0], hub[1], yaw_top), DRUM_R)
    deck_prism = K.extrude_z(deck_face, PLATE_BOTTOM, DECK_TOP)

    # ---- 3. gussets: side ones beside the windows, the web under the hub between them (x-z triangles across y), kept
    # inside the deck's outline
    def tri(foot_z, reach_x, ya, yb):
        # hypotenuse through (plate face, foot_z) and (reach_x, seat), carried 0.5 mm into the plate and 0.25 into the deck
        k = (seat - foot_z) / (reach_x - PLATE_X[1])
        prof = Polygon((PLATE_X[1] - 0.5, foot_z - 0.5 * k), (PLATE_X[1] - 0.5, seat + 0.25), (reach_x + 0.25 / k, seat + 0.25),
                       align=None)
        return K.largest(K.boolean("common", K.extrude_y(prof.faces()[0], ya, yb), [deck_prism]))
    wy = [(y - head_r - WINDOW_CLEAR, y + head_r + WINDOW_CLEAR) for _, y in sorted(win, key=lambda p: p[1])]
    gussets = [tri(GUSSET_FOOT_Z, GUSSET_REACH_X, y0, wy[0][0] - RIB_INSET), tri(GUSSET_FOOT_Z, GUSSET_REACH_X, wy[1][1] + RIB_INSET, y1),
               ]

    # ---- 4. one body with the hub-centre pocket; the ear: the plate's +y inboard vertical edge rounded EAR_R (room to the
    # spine chassis tab at standing: the round takes the corner back EAR_R (sqrt 2 - 1) on the diagonal, 0.70 mm at 1.7, as
    # the 1.0 mm chamfer of the refit did)
    # the pocket's floor POCKET_FLOOR_T over the yaw heads' counterbores (their top: the tube's lower end), which pass it at 0.65 mm
    pocket = K.cyl((hub[0], hub[1], seat + ss_y["recess"] + POCKET_FLOOR_T), (hub[0], hub[1], yaw_top + 1.0), HUB_POCKET_R)
    P = _b(C.unify(K.largest(K.boolean("cut", K.largest(K.boolean("fuse", plate, [deck, drum] + gussets)), [pocket])).wrapped))
    ear = [e for e in P.edges() if abs(e.center().X - PLATE_X[0]) < 1e-3 and abs(e.center().Y - y1) < 1e-3 and e.length > 10.0]
    P = P.fillet(EAR_R, ear)
    # ---- 5. every 3D edge rounded (convex EDGE_R[0], concave EDGE_R[1]): the body, each arm with its pocket and bores, then
    # the joints of the arms to the body; the sleeve bores below are cut after it (their faces stay flat for the press)
    STAGES["body_raw"] = P
    P = round_edges(STAGES["body_raw"], *EDGE_R)[0]
    # the front screws' pad (FRONT_PAD): on the plate from end to end, the gussets rise out of it
    pad = K._common().extrude_xy_to_x(K.fillet_2d(Polygon(*FRONT_PAD_YZ, align=None).faces()[0], OPENING_R, r_inner=OPENING_R,
                                                  skip_xy=[q for q in FRONT_PAD_YZ if q[0] in (y0, y1)]), PLATE_X[1] - 0.5, seat_pad)
    P = _b(C.unify(K.largest(K.boolean("fuse", P, [pad])).wrapped))
    # its root PAD_ROOT_R, in a call of its own: it stands 1.9 proud, too little for EDGE_R's rounds (one refused root made the
    # whole body's call fall back to edge by edge, 0.6 -> 35 s)
    P, left = round_edges(P, EDGE_R[0], PAD_ROOT_R, select=lambda q: q[0] > PLATE_X[1] - 0.05 and q[0] < seat_pad + 0.05
                          and pza - 0.6 < q[2] < pzb + 0.6)
    assert not left, "front pad edges left sharp"
    STAGES["body"] = P
    bars, arm_pre, arm_post, nut_in = mount_arms()
    STAGES["nut_pockets"] = nut_in
    arms = []
    for i, b in enumerate(bars):
        a_ = C.cut(b, *arm_pre[2 * i: 2 * i + 2])
        arms.append(round_edges(_b(C.unify(a_)), *EDGE_R, keep_out=nut_in)[0])
    STAGES["arms"] = arms
    P = K.largest(K.boolean("fuse", P, arms))
    P, left = round_edges(_b(C.unify(P.wrapped)), *EDGE_R, keep_out=nut_in)
    STAGES["rounded"] = P
    print(f"edges left sharp before the bores: {len(left)}", flush=True)
    for q, dev in left:
        print(f"  sharp {dev:5.1f} deg at {np.round(q, 2).tolist()}", flush=True)

    # ---- 6. sleeve bores and sleeves: every bore lies across the layers (print up +y), so each is a flat-topped teardrop
    # toward +y (no support in a press bore, owner M-92z2jd)
    cut, new_sleeves, bores = [], [], []          # bores: (end a, end b, radius) of each sleeve
    for h in yaw:
        x, y, z0 = (round(v, 2) for v in h["opening"])
        # the bore whose roof (+y) points at the hub-centre pocket: the gable roof (a flat roof 0.35 over the sleeve left
        # under 2 lines to the pocket)
        faces_pocket = abs(x - hub[0]) < 1.0 and y < hub[1]
        cut.append(sleeve_teardrop((x, y, seat - 1.0), (x, y, z0 + 1.0), R_SLEEVE_YAW[0], SLEEVE_TEAR_TOP,
                                   gable_deg=SLEEVE_GABLE_DEG if faces_pocket else None))
        z_ends = [z0 - float(sum(ss_y["lengths"][:i])) for i in range(len(ss_y["lengths"]) + 1)]   # from the horn face down
        assert abs(z_ends[-1] - (seat + ss_y["recess"])) < 0.01 + 1e-6, "yaw sleeves: the set tubes do not reach the head seat"
        if ss_y["recess"] > 1e-3:   # the head's counterbore from the deck's underside up to the tubes' end
            cut.append(K.cyl((x, y, z_ends[-1] + 0.001), (x, y, seat - 1.0), head_r + YAW_CBORE_CLEAR))
        for za, zb in zip(z_ends[:-1], z_ends[1:]):
            new_sleeves.append(K.sleeve((x, y, zb), (x, y, za), *R_SLEEVE_YAW).wrapped)
        bores.append(((x, y, seat), (x, y, z0), R_SLEEVE_YAW[0]))
        # the bore's mouth on the horn face (the bed, up -z) chamfered BED_CHAMFER x 45 deg against the first layer's squish (elephant
        # foot), so the pressed tube starts true and its end sits flush; the face round it stays flat (the press land)
        c = BED_CHAMFER
        cut.append(cone((x, y, z0 + 0.5), (x, y, z0 - c), R_SLEEVE_YAW[0] + c + 0.5, R_SLEEVE_YAW[0]))
    for h in front:
        _, y, z = h["opening"]
        seat_h = seat_pad if on_pad(h) else seat_f
        cut.append(sleeve_teardrop((x_face - 1.0, y, z), (seat_h + 1.0, y, z), R_SLEEVE_FRONT[0], SLEEVE_TEAR_TOP))
        if not on_pad(h) and PLATE_X[1] - seat_f > 1e-3:   # the head's counterbore from the plate's face down to the sleeve's end
            cut.append(K.cyl((seat_f - 0.001, y, z), (PLATE_X[1] + 1.0, y, z), st["head_types"][SET_HEAD]["M2"]["dk"] / 2 + 0.25))
        new_sleeves.append(K.sleeve((x_face, y, z), (seat_h, y, z), *R_SLEEVE_FRONT).wrapped)
        bores.append(((x_face, y, z), (seat_h, y, z), R_SLEEVE_FRONT[0]))
    P = K.largest(K.boolean("cut", P, cut + [_b(t) for t in arm_post]))
    P = _b(C.unify(P.wrapped))

    # the teardrop roofs' mouths rounded (EDGE_R): the edges off the sleeve's circle on the roof side; the circle's own
    # edges stay sharp (the sleeve's end sits flush there)
    def on_roof(Pt):
        for a, b, r in bores:
            a, b = np.asarray(a, float), np.asarray(b, float)
            L = float(np.linalg.norm(b - a)); d = (b - a) / L
            t = float((Pt - a) @ d)
            q = Pt - a - t * d
            u = PRINT_UP - d * float(PRINT_UP @ d)       # the roof's side: the print's up across the bore
            if np.linalg.norm(u) < 1e-6:
                continue                                 # a bore along the print's up is round: no roof
            u = u / np.linalg.norm(u)
            if 0.3 < t < L - 0.3 and float(np.linalg.norm(q - (q @ u) * u)) < 0.05:
                continue                                 # a gable roof's ridge inside the bore stays sharp
            if -1.05 <= t <= L + 1.05 and float(q @ u) > 0.0 and r + 0.05 < float(np.linalg.norm(q)) < r * math.sqrt(2.0) + 0.3:
                return True
        return False
    # the yaw heads' counterbore mouths on the deck's underside (the print's top) rounded EDGE_R as well (owner M-444xnf: an edge
    # without a job is rounded; the head sits inside the counterbore, so its mouth has none)
    cb_r = head_r + YAW_CBORE_CLEAR

    def on_cbore_mouth(Pt):
        return abs(float(Pt[2]) - seat) < 0.05 and any(cb_r - 0.05 < float(np.hypot(Pt[0] - h["opening"][0], Pt[1] - h["opening"][1])) < cb_r + 0.05
                                                         for h in yaw)
    P, left = round_edges(P, *EDGE_R, keep_out=nut_in, select=lambda Pt: on_roof(Pt) or on_cbore_mouth(Pt))
    print(f"teardrop and counterbore mouth edges left sharp: {len(left)}", flush=True)
    P = C.largest_solid(C.unify(P.wrapped))
    out = dict(part=P, sleeves=MR.compound(new_sleeves))
    out["plan"] = dict(yaw_length=L_yaw, yaw_stack=stack - ss_y["recess"], yaw_seat_z=seat + ss_y["recess"], deck_underside_z=seat, front_length=Lf, front_stack=stack_f, front_seat_x=seat_f)
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        for base, key, kind in ((PART, "part", "printed"), (SLEEVES, "sleeves", "purchased")):
            sh = r[key] if side == "R" else C.mirror_x(r[key])
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "hip-yaw-screws", basis="native STEP volume",
                                              fallback="PRINTED_MATERIAL" if kind == "printed" else "HARDWARE_MATERIAL"))
            recs[nm] = rec
    (OUT / "records.json").write_text(json.dumps(dict(plan=r["plan"], records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)


def apply(variant: Path = VARIANT, out: Path | None = None):
    """Patch a roll-flip variant manifest in place (or into `out`): the hip yaw-to-pitch part + sleeves of both sides from
    records.json, the legacy A14 screws replaced by the ones generated from their defined holes."""
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    man = json.loads(variant.read_text())
    man["parts"] = patch_parts(man["parts"], man)
    (out or variant).write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", out or variant, len(man["parts"]), "parts")


def swap_parts(parts):
    """The manifest part list with the yaw-to-pitch connector + sleeves of both sides replaced by the built ones (offset 0)."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING hip yaw-to-pitch: {(OUT / 'records.json').relative_to(ROOT)} missing, the OLD connector stays in the "
              "manifest; run `.venv/bin/python -B robot/body/motor-refit/hip_yaw_screws.py build` first")
        return parts
    built = json.loads((OUT / "records.json").read_text())
    recs, plan = built["records"], built["plan"]
    res = []
    for p in parts:
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("placement_offset_mm", None)
            q["hip_yaw_screws"] = "built by robot/body/motor-refit/hip_yaw_screws.py"
            if p["name"][2:] == PART:
                x = plan["front_seat_x"] if p["name"].startswith("R_") else -plan["front_seat_x"]
                q["screw_seat_planes"] = {"A14_front": [0, x], "A14_yaw": [2, plan["yaw_seat_z"]]}
                # The M3 button screw can extend through the yaw horn's tapped flange.
                q["screw_lengths_mm"] = {"A14_yaw": plan["yaw_length"]}
            res.append(q)
        else:
            res.append(p)
    return res


def patch_parts(parts, man):
    import roll_flip_checks as RF
    res = [p for p in swap_parts(parts) if not p["name"][2:].startswith(("A14_yaw_M3x14_", "A14_front_PA2x4_"))]
    rows, _ = RF.hip_screws(res, man, only=(PART,))
    return res + rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "apply"])
    ap.add_argument("--variant", default=str(VARIANT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build() if a.phase == "build" else apply(Path(a.variant), Path(a.out) if a.out else None)
