"""Design kit, connectors: the B-rep building pieces of docs/design/design-kit.md section 3 (U / H / I / Y connectors
that grip each actuator from two sides, flat members, arcs about the joint axis, rounded everywhere).

The reference builder is robot/body/arm/shoulder_clevis.py (the blue and green shoulder U). A connector is built from:

  arms       flat plates on the actuator's horn face and idler face: a 2D outline (`hub_fan`, `rounded_rect`, or any face),
             rounded with `fillet_2d` (plan radii 1-3 mm, larger inside), extruded across the face normal (`extrude_y` /
             `extrude_z`)
  bar        what joins the arms: a plain plate, or an arc about the axis the connector turns about (`arc_band`), so it
             sweeps a thin shell of revolution a closed cover can hug
  hubs       about an axis: radius = bolt circle + sleeve outer radius + wall (`hub_radius`)
  roots      `root_fillet`: a concave fillet block along the corner between an arm's inner face and the bar
  sleeves    a pressed 304 sleeve in every clamped printed hole (`SLEEVES`, `sleeve`), the bore = the sleeve's outer
             radius (`bore`)
  edges      `bevel_3d` (r_outer ~0.4 touch, r_inner ~0.75 stress, sleeve bores kept)

The OCC helpers work on build123d solids. Nothing here knows a part, link or joint; positions, faces and axes come in
as arguments. Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

# 304 stainless compression sleeves (outer radius, bore radius, mm): every clamped printed hole carries one (owner
# 2026-11-18); the hole in the print is cut at the outer radius and the sleeve is pressed in (pressable: flat counter
# face and a path for the heated press, owner 2026-11-17)
SLEEVES = {"M3": (2.25, 1.60),    # 4.5 x 3.2
           "M2": (1.80, 1.10)}    # 3.6 x 2.2
HUB_WALL = 2.75                   # printed wall outside a sleeve on a hub (shoulder U: r 7 + 2.25 + 2.75 = 12)
PLAN_RADIUS = (1.0, 3.0)          # 2D plan corner radii in use (arc ends 1.0, arms and plates 3.0)
ROOT_FILLET = (1.2, 1.5)          # arm-to-bar root fillets in use
RUN_CLEAR = 1.5                   # separate bodies moving against each other: 1.5-2 mm (owner); never a slit under 1 mm
SEAT_FIT = 0.1                    # an arm seated on a horn / idler face, per side


def hub_radius(bolt_circle_r, thread="M3", wall=HUB_WALL):
    """Hub radius about an axis that carries sleeves on a bolt circle: bolt circle + sleeve outer radius + wall."""
    return bolt_circle_r + SLEEVES[thread][0] + wall


# ---------------------------------------------------------------------------------------------- OCC primitives
def _occ():
    from build123d import Solid, Compound
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    return locals()


def box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box (any order of the bounds)."""
    o = _occ()
    return o["Solid"](o["BRepPrimAPI_MakeBox"](o["gp_Pnt"](min(x0, x1), min(y0, y1), min(z0, z1)),
                                               o["gp_Pnt"](max(x0, x1), max(y0, y1), max(z0, z1))).Shape())


def cyl(p0, p1, r):
    """Cylinder of radius r from p0 to p1."""
    o = _occ()
    v = np.asarray(p1, float) - np.asarray(p0, float); L = float(np.linalg.norm(v)); d = v / L
    ax = o["gp_Ax2"](o["gp_Pnt"](*map(float, p0)), o["gp_Dir"](*map(float, d)))
    return o["Solid"](o["BRepPrimAPI_MakeCylinder"](ax, float(r), L).Shape())


def boolean(kind, a, others):
    """'fuse' / 'cut' / 'common' of solid a with each of `others` in turn; a Compound."""
    o = _occ()
    op = {"fuse": o["BRepAlgoAPI_Fuse"], "cut": o["BRepAlgoAPI_Cut"], "common": o["BRepAlgoAPI_Common"]}[kind]
    cur = a.wrapped
    for s in others:
        b = op(cur, s.wrapped); b.Build(); cur = b.Shape()
    return o["Compound"](cur)


def cut_all(a, tools):
    """Solid a less all of `tools` in one boolean (one BRepAlgoAPI_Cut with every tool); a Compound. The same solid as
    boolean("cut", a, tools), which cuts them one at a time: on the spine chassis (84 bores and pockets) 1 s instead of 53 s,
    same volume, area, faces and edges (measured 2026-12-20)."""
    from build123d import Compound
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.TopTools import TopTools_ListOfShape
    if not tools:
        return Compound(a.wrapped)
    args, tl = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(a.wrapped)
    for t in tools:
        tl.Append(t.wrapped)
    op = BRepAlgoAPI_Cut()
    op.SetArguments(args)
    op.SetTools(tl)
    op.Build()
    if not op.IsDone():
        raise RuntimeError(f"cut_all: OCC refused the cut with {len(tools)} tools")
    return Compound(op.Shape())


def largest(sh):
    """The largest solid of a shape (a volume only when there is a choice: the chassis spent 21 of 72 s on volumes of
    shapes with one solid, design kit section 6 item 32)."""
    sols = sh.solids()
    return sols[0] if len(sols) == 1 else max(sols, key=lambda s: s.volume)


def transformed(shape, T):
    """shape moved by the 4x4 rigid transform T (rotation orthonormalised)."""
    from build123d import Compound
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    U, _, Vt = np.linalg.svd(T[:3, :3]); R = U @ Vt; t = T[:3, 3]
    tr = gp_Trsf()
    tr.SetValues(*[float(v) for v in (R[0, 0], R[0, 1], R[0, 2], t[0], R[1, 0], R[1, 1], R[1, 2], t[1], R[2, 0], R[2, 1], R[2, 2], t[2])])
    return largest(Compound(BRepBuilderAPI_Transform(shape.wrapped, tr, True).Shape()))


def mirror_x(sh):
    """The left part of a right part (x -> -x)."""
    from build123d import Plane
    return sh.mirror(Plane.YZ)


# ---------------------------------------------------------------------------------------------- sleeves and bores
def sleeve(p_in, p_out, ro, ri):
    """Steel sleeve from p_in to p_out (flush with both faces of the part), outer radius ro, bore radius ri."""
    a, b = np.asarray(p_in, float), np.asarray(p_out, float); d = (b - a) / np.linalg.norm(b - a)
    return largest(boolean("cut", cyl(a, b, ro), [cyl(a - 0.5 * d, b + 0.5 * d, ri)]))


def bore(p_in, p_out, thread="M3", over=1.0):
    """The printed hole a sleeve is pressed into: its outer radius, `over` mm past both faces."""
    a, b = np.asarray(p_in, float), np.asarray(p_out, float); d = (b - a) / np.linalg.norm(b - a)
    return cyl(a - over * d, b + over * d, SLEEVES[thread][0])


# ---------------------------------------------------------------------------------------------- 2D outlines
def _common():
    if str(ROOT / "robot/body/leg") not in sys.path:
        sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import common as C   # fillet_2d_face, bevel_3d_edges, extrude_xy_to_y / _z (the shared builder helpers)
    return C


def fillet_2d(face, r, r_inner=None, skip_xy=()):
    """Round every corner of a planar face: convex corners r, concave corners r_inner (default 1.5 r)."""
    return _common().fillet_2d_face(face, r, skip_xy=skip_xy, r_inner=r_inner)


def extrude_y(face_xz, y0, y1):
    """Extrude a face sketched in (x, z) across y0..y1 (an arm on a face normal to y)."""
    return _common().extrude_xy_to_y(face_xz, y0, y1)


def extrude_z(face_xy, z0, z1):
    """Extrude a face sketched in (x, y) across z0..z1."""
    return _common().extrude_xy_to_z(face_xy, z0, z1)


def bevel_3d(solid, r_outer=0.42, r_inner=0.75, min_cyl_r=4.6):
    """3D edge rounding: r_outer on convex edges, r_inner on concave ones; bores under min_cyl_r kept."""
    return _common().bevel_3d_edges(solid, r_outer=r_outer, r_inner=r_inner, min_cyl_r=min_cyl_r)


def rounded_rect(a0, a1, b0, b1, r):
    """Rounded rectangle a0..a1 x b0..b1 (a face) with corner radius r."""
    from build123d import Pos, RectangleRounded
    return (Pos(0.5 * (a0 + a1), 0.5 * (b0 + b1)) * RectangleRounded(a1 - a0, b1 - b0, r)).faces()[0]


def wedge(cx, cz, r, psi0, psi1, n=7):
    """Sector polygon about (cx, cz) out to r over psi0..psi1 (deg; psi from +second axis toward +first axis)."""
    from build123d import Polygon
    t = np.radians(np.linspace(psi0, psi1, n))
    return Polygon(*([(cx, cz)] + [(cx + r * np.sin(a), cz + r * np.cos(a)) for a in t]), align=None)


def arc_band(cx, cz, r_in, thickness, psi0, psi1, corner_r=1.0):
    """The cross-section of an arc bar about an axis through (cx, cz) (in the sketch plane): the ring r_in ..
    r_in + thickness over psi0..psi1, corners rounded corner_r. A face; extrude it along the axis."""
    from build123d import Circle, Pos
    ro = r_in + thickness
    band = (Pos(cx, cz) * Circle(ro) - Pos(cx, cz) * Circle(r_in)) & wedge(cx, cz, 2 * ro, psi0, psi1)
    return fillet_2d(band.faces()[0], corner_r, r_inner=corner_r)


def hub_fan(cx, cz, hub_r, fan_r, psi0, psi1, r=2.0, r_inner=4.0):
    """An arm outline: a hub of hub_r about (cx, cz) plus a fan out to fan_r over psi0..psi1 (it meets an arc bar of
    outer radius fan_r), rounded r outside and r_inner inside. A face."""
    from build123d import Circle, Pos
    fan = (Pos(cx, cz) * Circle(fan_r)) & wedge(cx, cz, 2 * fan_r, psi0, psi1)
    return fillet_2d((fan + Pos(cx, cz) * Circle(hub_r)).clean().faces()[0], r, r_inner=r_inner)


def root_fillet(corner_x, face_y, side, r, z0, z1):
    """Concave fillet block of radius r in the corner between a face normal to y at face_y (the arm's inner face, the
    bar on the side -side of it in y) and a plane normal to x at corner_x (the bar top, material below x): the box
    corner_x - r .. corner_x x face_y - side r .. face_y minus the cylinder along z at (corner_x - r, face_y - side r).
    Built in the frame the caller gives (move it with `transformed`)."""
    xc, yc = corner_x - r, face_y - side * r
    blk = box(xc, corner_x, yc, face_y, z0, z1)
    return largest(boolean("cut", blk, [cyl((xc, yc, z0 - 1.0), (xc, yc, z1 + 1.0), r)]))


# ---------------------------------------------------------------------------------------------- rounding by construction
# A part is rounded while it is built, not by a fillet pass over the finished part: profiles are 2D-filleted before they
# are extruded or revolved, each simple solid has its free edges filleted before it meets the next one (one OCC call per
# solid, where every edge of a chain has the same convexity), and every cutter is a solid of revolution whose floor and
# transitions are rounded in its 2D profile. Mating faces (seats on a horn, sleeve bores) stay sharp.
def unify(sh):
    """Coplanar / cocylindrical faces of a solid merged into one (no split faces where pieces were fused flush)."""
    from build123d import Compound
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(sh.wrapped, True, True, True)
    u.Build()
    return largest(Compound(u.Shape()))


def _face_normal(face, pnt):
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec
    pr = GeomAPI_ProjectPointOnSurf(pnt, BRep_Tool.Surface_s(face))
    if pr.NbPoints() == 0:
        return None
    u, v = pr.LowerDistanceParameters()
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(u, v, p, n)
    a = np.array([n.X(), n.Y(), n.Z()])
    return a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-12 else None


def edge_mid(e):
    """Midpoint of an OCC edge (array)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(e)
    q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
    return np.array([q.X(), q.Y(), q.Z()])


def sharp_edges(sh, deg=20.0, where=None):
    """[(edge, convex)] of the edges whose two faces meet at more than deg (the design checks' edges rule), optionally only
    those whose midpoint p has where(p); convex = the material angle is under 180 deg: a probe off the edge along n1 - n2
    (the face normals at its midpoint) lands in material only at a concave edge."""
    import math
    from OCP.BRep import BRep_Tool
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.gp import gp_Pnt
    ef = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(sh.wrapped, TopAbs_EDGE, TopAbs_FACE, ef)
    out = []
    cl = None                                       # the solid loaded into the classifier once, each probe Perform'ed on it
    for i in range(1, ef.Extent() + 1):
        e = TopoDS.Edge_s(ef.FindKey(i)); lst = ef.FindFromIndex(i)
        if BRep_Tool.Degenerated_s(e) or lst.Extent() != 2:
            continue
        f1, f2 = TopoDS.Face_s(lst.First()), TopoDS.Face_s(lst.Last())
        if f1.IsSame(f2):
            continue
        m = edge_mid(e)
        if where is not None and not where(m):      # before the normals: most calls keep a few edges of a large solid
            continue
        pm = gp_Pnt(*map(float, m))
        n1, n2 = _face_normal(f1, pm), _face_normal(f2, pm)
        if n1 is None or n2 is None or math.degrees(math.acos(np.clip(float(n1 @ n2), -1, 1))) <= deg:
            continue
        d = (n1 - n2) / np.linalg.norm(n1 - n2)
        if cl is None:
            cl = BRepClass3d_SolidClassifier(sh.wrapped)
        cl.Perform(gp_Pnt(*map(float, m + 0.02 * d)), 1e-7)
        out.append((e, cl.State() != TopAbs_IN))
    return out


def fillet_edges(sh, items):
    """One OCC fillet call: items = [(edge, radius)]. None when OCC cannot build it."""
    from build123d import Compound
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    if not items:
        return sh
    mk = BRepFilletAPI_MakeFillet(sh.wrapped)
    for e, r in items:
        mk.Add(float(r), e)
    mk.Build()
    if not mk.IsDone():
        return None
    out = largest(Compound(mk.Shape()))
    return out if out.is_valid else None


def round_edges(sh, convex_r, concave_r=None, where=None, what="solid"):
    """Every sharp edge of sh (optionally only where(midpoint)) filleted in one call: convex_r on convex edges, concave_r
    (default convex_r) on concave ones. Raises when OCC cannot build it (the caller changes the construction, never
    leaves the part sharp)."""
    es = sharp_edges(sh, where=where)
    out = fillet_edges(sh, [(e, convex_r if cv else (concave_r or convex_r)) for e, cv in es])
    if out is None:
        raise RuntimeError(f"{what}: rounding {len(es)} sharp edges failed")
    return out


def _sketch(prof, rounds):
    """Closed polygon face in the sketch plane, vertex i rounded rounds[i] (2D, tangent)."""
    import build123d as bd
    with bd.BuildSketch() as sk:
        bd.Polygon(*prof, align=None)
        for r in sorted(set(rounds.values())):
            want = [prof[i] for i, ri in rounds.items() if ri == r]
            vs = [v for v in sk.vertices() if any(abs(v.X - a) < 1e-6 and abs(v.Y - b) < 1e-6 for a, b in want)]
            if vs:
                bd.fillet(vs, r)
    return sk.sketch.faces()[0]


def revolved(p0, axis, prof, rounds=None, ref=None, angle_deg=360.0):
    """Solid of revolution about the line p0 + t axis: prof = closed polygon of (radius, t) (radius >= 0), vertex i rounded
    rounds[i] in 2D. A partial revolve (angle_deg < 360) starts at the direction ref (normal to axis) and turns right-handed
    about axis. Cutters (bores with a rounded floor, pockets with a rounded roof) and rounded discs are built with it."""
    from build123d import Solid
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    d = np.asarray(axis, float); d /= np.linalg.norm(d)
    if ref is None:
        ref = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 0, 1.0])
    u = np.asarray(ref, float) - (np.asarray(ref, float) @ d) * d; u /= np.linalg.norm(u)
    w = np.cross(u, d)                     # local X = u (radius), Y = d (axis), Z = u x d; +angle about +Y turns X toward -Z = d x u
    face = _sketch(prof, rounds or {})
    rev = BRepPrimAPI_MakeRevol(face.wrapped, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)), np.radians(angle_deg)).Shape()
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = u, d, w, p0
    return transformed(Solid(rev), M)


def teardrop(cx, cz, r, up=(1.0, 0.0), top=None, tip_r=0.5):
    """Horizontal-hole outline (a face in the sketch plane): the circle r about (cx, cz) with a 45 deg roof toward the 2D
    print-up direction `up`, so the hole prints without support. The roof's apex lies r sqrt 2 off the centre; with `top`
    (r < top < r sqrt 2) it is cut flat at that distance (a short bridge between the two 45 deg faces, for holes with
    little wall above them). Roof corners rounded tip_r."""
    from build123d import Face, Polyline, ThreePointArc, Vector, Wire
    u = np.asarray(up, float); u /= np.linalg.norm(u); v = np.array([-u[1], u[0]])
    c = np.array([cx, cz], float); s = np.sqrt(0.5); h = r * np.sqrt(2.0)
    qa, qb = c + r * s * (u + v), c + r * s * (u - v)
    roof = [c + h * u] if top is None else [c + top * u - (h - top) * v, c + top * u + (h - top) * v]
    V = lambda q: Vector(float(q[0]), float(q[1]), 0.0)
    arc = ThreePointArc(V(qa), V(c - r * u), V(qb))
    lines = Polyline(*[V(q) for q in [qb] + roof + [qa]])
    f = Face(Wire(arc.edges() + lines.edges()))
    if tip_r:
        f = f.fillet_2d(tip_r, [min(f.vertices(), key=lambda q: (q.X - t[0]) ** 2 + (q.Y - t[1]) ** 2) for t in roof])
    return f
