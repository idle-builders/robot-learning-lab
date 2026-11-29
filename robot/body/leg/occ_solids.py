"""Plain OpenCascade solid helpers (boxes, cylinders, prisms, boolean chains, the largest solid of a shape) shared by the
roll-flip connector builder (build_upper_hip_connectors.py) and the complete-body assembly
(robot/body/assembly/assemble_complete_fdm_body.py). A module of its own so the assembly does not read the connector
builder: an edit of the builder no longer reruns the assembly and everything after it."""
from __future__ import annotations

import numpy as np
from build123d import Compound, Edge, Face, Plane, Shape, Solid, Vector, Wire
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt


def mirror_x(s):
    return s.mirror(Plane.YZ)


def occ_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Solid:
    p1 = gp_Pnt(float(min(x0, x1)), float(min(y0, y1)), float(min(z0, z1)))
    p2 = gp_Pnt(float(max(x0, x1)), float(max(y0, y1)), float(max(z0, z1)))
    return Solid(BRepPrimAPI_MakeBox(p1, p2).Shape())


def occ_cyl(p0: tuple[float, float, float], p1: tuple[float, float, float], r: float) -> Solid:
    v = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        raise ValueError("Zero-length cylinder")
    d = v / L
    ax = gp_Ax2(gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])), gp_Dir(float(d[0]), float(d[1]), float(d[2])))
    return Solid(BRepPrimAPI_MakeCylinder(ax, float(r), L).Shape())


def poly_prism_x(pts_yz: list[tuple[float, float]], x0: float, x1: float, sx: float = 1.0) -> Solid:
    xa, xb = min(sx * x0, sx * x1), max(sx * x0, sx * x1)
    edges = [
        Edge.make_line(
            (xa, float(pts_yz[i][0]), float(pts_yz[i][1])),
            (xa, float(pts_yz[(i + 1) % len(pts_yz)][0]), float(pts_yz[(i + 1) % len(pts_yz)][1])),
        )
        for i in range(len(pts_yz))
    ]
    return Solid.extrude(Face(Wire(edges)), Vector(xb - xa, 0.0, 0.0))


def poly_prism_y(pts_xz: list[tuple[float, float]], y0: float, y1: float, sx: float = 1.0) -> Solid:
    ya, yb = min(float(y0), float(y1)), max(float(y0), float(y1))
    pts = [(sx * float(x), float(z)) for x, z in pts_xz]
    edges = [
        Edge.make_line(
            (pts[i][0], ya, pts[i][1]),
            (pts[(i + 1) % len(pts)][0], ya, pts[(i + 1) % len(pts)][1]),
        )
        for i in range(len(pts))
    ]
    return Solid.extrude(Face(Wire(edges)), Vector(0.0, yb - ya, 0.0))


def fuse_all(shapes: list[Shape]) -> Shape:
    cur = shapes[0].wrapped
    for s in shapes[1:]:
        op = BRepAlgoAPI_Fuse(cur, s.wrapped)
        op.Build()
        cur = op.Shape()
    return Compound(cur)


def cut_all(base: Shape, cutters: list[Shape]) -> Shape:
    cur = base.wrapped
    for c in cutters:
        op = BRepAlgoAPI_Cut(cur, c.wrapped)
        op.Build()
        cur = op.Shape()
    return Compound(cur)


def occ_common(a: Shape, b: Shape) -> Shape:
    op = BRepAlgoAPI_Common(a.wrapped, b.wrapped)
    op.Build()
    return Compound(op.Shape())


def largest_solid(sh: Shape) -> Solid:
    exp = TopExp_Explorer(sh.wrapped, TopAbs_SOLID)
    best_s = None
    best_v = -1.0
    while exp.More():
        s = TopoDS.Solid_s(exp.Current())
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(s, g)
        v = abs(float(g.Mass()))
        if v > best_v:
            best_v = v
            best_s = s
        exp.Next()
    return Solid(best_s)
