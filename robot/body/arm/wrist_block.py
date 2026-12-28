"""Wrist block, round by design (owner 2026-12-20: redesign the arm parts whose final build was a fillet search; Idle
T-4j8xsp under T-d55sfd).

The printed body of R_forearm_wrist_block, built from the design kit (design_kit/rounding.py) instead of fusing members and
then rounding them edge by edge (stage4_y.py's old wrist block took 5-7 min, almost all of it in that search):
  base   the palm foot (stage 4's old floor outline), a ruled loft out to the slab's plan (45 deg at the lateral side), the
         slab up to just under the case's bottom end. The foot's front face runs straight up to the slab (one plane: a flare
         that turns from concave to convex round the loop is an edge OCC cannot round)
  pads   the forearm covers' two mounts, one per side: a stepped (y, z) profile (the 178 seat down to the bed, the step, the
         187 seat up to the pad top) extruded over the pad's x span, its free corners rounded in 2D, its inner face on the
         slab's face (front 1.39, back 0.89 mm off the case's outline)
  legs   four, up the case's faces to its lower M2 holes: each a (y, z) profile from a line in the slab up round a disc about
         its hole, its outer side vertical on the slab's face, extruded across the leg's thickness; the outer faces and corners
         are the slab's (built past them and cut back)
  well   open to the top from the floor (the wrist nuts and cover nuts go in from above before the servo); floor rounded on
         the cutter, rim rounded with the body
The fused body has its concave and convex edges rounded together in one fillet call; the bed outline stays
sharp (first layers). The hardware holes (palm sleeves, nut slots, cover sleeves and nut pockets, case M2 sleeves) are cut
afterwards by stage4_y.py; their edges are seats and mating faces of the hardware.
Printed palm face on the bed (up +z). Body frame (+x R side, -y face, +z up), mm; the left block is the x mirror."""
from __future__ import annotations

import numpy as np

LEVEL = "final"                  # arm.py install sets "draft": the 3D rounds are skipped
EDGE_R = (0.4, 1.2)              # 3D rounds of the body's edges: convex (every edge), concave (every join)
PAD_R2D = {"step": 0.3, "ledge": 0.4, "top": 1.0, "inner_top": 1.0}   # the pad profile's 2D corners (the step's concave
                                 # corner stays above z 150.36, the forearm cover's 178 boss reach: arm_shell.py fore_mounts)
WELL_FLOOR_R = 1.0               # the well cutter's floor rim, rounded on the cutter (a concave round in the part)
PAD_INSIDE = 8.0                 # the pads start this far inside the 178 seat (in the base)
SLAB_CORNER_R = (1.0, 0.6)       # the slab's plan corners, front / back (the legs' outer corners on them). Back r 1 thinned the
                                 # lateral back leg's boss to 0.69 mm and met the medial back head pocket's rim in one point (no
                                 # closed mesh); 0.6 is the least OCC rounds (0.4-0.5 fail): boss 0.98 (was 1.16; owner
                                 # approved 2026-12-21). Forearm covers: 0.04 mm off the lateral front corner at the flare's top
                                 # (z 150), 0.1 off the back ones (0 before)
BACK_PAD_R = (0.3, 0.3)          # convex, concave rounds where the back pad stands 0.65 proud of the slab's back face (with
                                 # 0.4 / 0.25 OCC failed; 0.3 / 0.25 and 0.4 / 0.2 round)
LEG_R = 3.0                      # the legs round their case holes (M2 sleeve r 1.75: 1.25 boss wall)
LEG_CORNER_R = 1.0               # 2D: where a leg's outer side (the slab's face) turns into the arc round its hole
LEG_PAST = 0.5                   # the legs are built this far past the slab's faces, then cut back to them


def _ext_x(face, x0, x1):
    from design_kit import rounding as R
    return R.extrude(face, "x", x0, x1)


def _leg_face(ya, yb, zb, yc, zc, r):
    """A leg's (y, z) profile (a 2D face in the sketch plane of an x extrusion): from the segment ya..yb at zb (in the slab) up
    round the circle (yc, zc, r). The side at ya: vertical up to the circle's height when ya lies outside the circle (then a
    tangent into it, that corner rounded in 2D), else the tangent from (ya, zb); the side at yb: the tangent from (yb, zb)."""
    import build123d as bd
    from design_kit.shape_helpers import fillet_2d_face
    s = 1.0 if ya > yc else -1.0                   # the slab's face side of the circle

    def tangent(py, pz, sign):                     # tangent point from (py, pz), on the side `sign` (+1: larger y)
        d = np.array([py - yc, pz - zc]); L = float(np.hypot(*d))
        th, ph = np.arctan2(d[1], d[0]), np.arccos(r / L)
        ts = [(yc + r * np.cos(th + k * ph), zc + r * np.sin(th + k * ph)) for k in (-1.0, 1.0)]
        return max(ts, key=lambda q: (sign * q[0], q[1]))
    P = lambda y, z: bd.Vector(float(y), float(z), 0.0)  # noqa: E731
    tb = tangent(yb, zb, -s)
    if abs(ya - yc) > r + 1e-6:                    # outside: vertical up to (ya, zc), then a tangent from there over the top
        ta = tangent(ya, zc, s)
        pts_a = [P(ya, zb), P(ya, zc), P(*ta)]
    else:
        ta = tangent(ya, zb, s); pts_a = [P(ya, zb), P(*ta)]
    top = P(yc, zc + r)
    edges = [bd.Edge.make_line(P(yb, zb), P(ya, zb))]
    edges += [bd.Edge.make_line(a_, b_) for a_, b_ in zip(pts_a[:-1], pts_a[1:])]
    edges += [bd.Edge.make_three_point_arc(P(*ta), top, P(*tb)), bd.Edge.make_line(P(*tb), P(yb, zb))]
    f = bd.Face(bd.Wire(edges))
    if len(pts_a) == 3:                            # the corner round as large as the tangent's length allows (0.77 mm long on
        d = np.array([ta[0] - ya, ta[1] - zc]); seg = float(np.linalg.norm(d))      # the back legs)
        dev = float(np.arccos(np.clip(d[1] / seg, -1.0, 1.0)))                     # its turn off the vertical side
        f = fillet_2d_face(f, min(LEG_CORNER_R, 0.8 * seg / np.tan(dev / 2.0)), skip_xy=[(ya, zb), (yb, zb)])
    return f


def build(itf):
    """The printed block before its hardware holes (a build123d Solid, R side). itf (stage4_y.py build_wrist_block):
      palm_z, top_z, flare_z (z0, z1), narrow ((x0, x1), (y0, y1), corner r): the foot in the palm's pocket,
      slab ((x0, x1), (y0, y1)): the plan under the case (the legs' outer faces and the pads' inner faces lie on it),
      pad_x (x0, x1), pad_step_z, pad_top_z, pads [(y of the 178 seat, y of the 187 seat)],
      legs [((x0, x1), ya, yb, yc, zc)]: from ya (the slab's face) .. yb (its inner side) up round its case hole (yc, zc),
      well ((x0, x1), (y0, y1), corner r), floor_z."""
    import build123d as bd
    from design_kit import connector as KC
    from design_kit import rounding as R
    pz, tz = itf["palm_z"], itf["top_z"]
    (n_x, n_y, n_r), (s_x, s_y) = itf["narrow"], itf["slab"]
    f0, f1 = itf["flare_z"]

    def wire(xs, ys, r, z):
        return (bd.Pos(0, 0, z) * KC.rounded_rect(xs[0], xs[1], ys[0], ys[1], r)).outer_wire()
    # the slab's plan: front corners SLAB_CORNER_R[0], back SLAB_CORNER_R[1]
    plan = KC._sketch([(s_x[0], s_y[0]), (s_x[1], s_y[0]), (s_x[1], s_y[1]), (s_x[0], s_y[1])],
                      {0: SLAB_CORNER_R[0], 1: SLAB_CORNER_R[0], 2: SLAB_CORNER_R[1], 3: SLAB_CORNER_R[1]})
    base = R.fuse(KC.extrude_z(KC.rounded_rect(n_x[0], n_x[1], n_y[0], n_y[1], n_r), pz, f0),
                  bd.Solid.make_loft([wire(n_x, n_y, n_r, f0), (bd.Pos(0, 0, f1) * plan).outer_wire()], ruled=True),
                  KC.extrude_z(plan, f1, tz))
    members = []
    sz, top = itf["pad_step_z"], itf["pad_top_z"]
    for yl, yu in itf["pads"]:
        s = float(np.sign(yl))                       # -1 front, +1 back
        yi = yl - s * PAD_INSIDE
        yc = s_y[0] if s < 0 else s_y[1]             # the inner face: on the slab's face
        prof = [(yi, pz), (yl, pz), (yl, sz), (yu, sz), (yu, top), (yc, top), (yc, tz - 1.0), (yi, tz - 1.0)]
        members.append(_ext_x(_pad_face(prof), *itf["pad_x"]))
    tall = KC.extrude_z(plan, tz - 1.0, top + 10.0)   # the legs' outer faces and corners are the slab's
    xm = 0.5 * (s_x[0] + s_x[1])
    for (x0, x1), ya, yb, yc, zc in itf["legs"]:
        # built LEG_PAST beyond the slab's faces and cut back to them (coincident faces left the cut empty): the outer side
        # vertical up to the hole, then a tangent into the arc round it, cut where it crosses the slab's face
        sy = 1.0 if ya > yc else -1.0
        xs = (x0, x1 + LEG_PAST) if x1 > xm else (x0 - LEG_PAST, x1)
        leg = _ext_x(_leg_face(ya + sy * LEG_PAST, yb, tz - 1.0, yc, zc, LEG_R), *xs)
        members.append(KC.largest(KC.boolean("common", leg, [tall])))
    body = R.fuse(base, *members)
    (wx, wy, wr), fz = itf["well"], itf["floor_z"]
    well = KC.extrude_z(KC.rounded_rect(wx[0], wx[1], wy[0], wy[1], wr), fz, itf["pad_top_z"] + 5.0)
    well = KC.round_edges(well, WELL_FLOOR_R, where=lambda m: m[2] < fz + 0.05, what="wrist block well cutter floor")
    body = KC.unify(KC.largest(KC.boolean("cut", body, [well])))
    if LEVEL != "draft":
        cvx, ccv, keep = radii(itf)
        body = R.round_body(body, cvx, ccv, keep=keep, what="wrist block body")
    return body


def radii(itf):
    """(convex radius, concave radius, keep) of the body's 3D rounds, the radii functions of the edge's midpoint (BACK_PAD_R
    along the back pad's x ends, from the foot's back face to its 178 seat); the bed outline is kept (first layers)."""
    (px0, px1), sz = itf["pad_x"], itf["pad_step_z"]
    yb, yl_back = itf["narrow"][1][1], max(yl for yl, _ in itf["pads"])    # the foot's back face .. the 178 seat

    def near(m):
        return min(abs(m[0] - px0), abs(m[0] - px1)) < 0.6 and yb - 0.5 < m[1] < yl_back + 0.5 and m[2] < sz + 0.5
    return ((lambda m: BACK_PAD_R[0] if near(m) else EDGE_R[0]), (lambda m: BACK_PAD_R[1] if near(m) else EDGE_R[1]),
            (lambda m: m[2] < itf["palm_z"] + 0.05))


def _pad_face(prof):
    """The pad's stepped (y, z) profile with its corners rounded in 2D: the step's concave corner (index 2), the ledge
    (3), the 187 seat's top (4) and the inner top (5); the bed corner (1) and the corners inside the base stay sharp."""
    from build123d import Face
    from design_kit import connector as KC
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    f = KC._sketch(prof, {2: PAD_R2D["step"], 3: PAD_R2D["ledge"], 4: PAD_R2D["top"], 5: PAD_R2D["inner_top"]})
    # The rounded sketch's edges each carry a chain of placements. Extruded so, OCC resolved them in an order that changed from
    # run to run: 2e-15 mm in a line's origin, enough to turn the final mesh's triangles (same solid). So the same curves again,
    # without placements.
    def plain(e):
        c = BRepAdaptor_Curve(e.wrapped)
        n = BRepBuilderAPI_MakeEdge(BRep_Tool.Curve_s(e.wrapped, 0.0, 1.0), c.FirstParameter(), c.LastParameter()).Edge()
        n.Orientation(e.wrapped.Orientation())
        return n
    wire = BRepBuilderAPI_MakeWire()
    for e in f.outer_wire().edges():
        wire.Add(plain(e))
    face = BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(f.wrapped), wire.Wire(), True).Face()
    face.Orientation(f.wrapped.Orientation())
    return Face(face)
