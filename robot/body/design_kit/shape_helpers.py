"""Plane-face and extrusion helpers of the design kit, without the leg's configuration.

A copy of fillet_2d_face, bevel_3d_edges, extrude_xy_to_y / _z (and _face_outward_normal_at) from robot/body/leg/common.py,
which reads the leg/hip configuration when imported: through design_kit/connector.py `_common()` every arm component
then depended on the leg's settings. The arm components (robot/body/components/arm.py) point `_common` here.
@lore: a deliberate duplicate, so the 24 chain builders that read connector.py or leg/common.py were not rebuilt for
it (2026-12-19). When connector.py is next edited anyway, make `_common()` import this module and leg/common.py import
these from here, then drop the copies there. Until then keep the bodies identical to leg/common.py.
"""
from __future__ import annotations

import numpy as np


def _face_outward_normal_at(face, pt):
    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_REVERSED

    surf = BRepAdaptor_Surface(face)
    st = surf.GetType()
    rev = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    if st == GeomAbs_Plane:
        d = surf.Plane().Axis().Direction()
        return np.array([d.X(), d.Y(), d.Z()], dtype=float) * rev
    if st == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        ax_p = cyl.Location()
        ax_d = cyl.Axis().Direction()
        a = np.array([ax_d.X(), ax_d.Y(), ax_d.Z()], dtype=float)
        v = np.array([pt.X() - ax_p.X(), pt.Y() - ax_p.Y(), pt.Z() - ax_p.Z()], dtype=float)
        rad = v - np.dot(v, a) * a
        n = np.linalg.norm(rad)
        if n > 1e-9:
            return (rad / n) * rev
    return np.array([0.0, 0.0, 1.0], dtype=float)


def fillet_2d_face(f, r_default: float = 2.0, skip_xy=(), r_inner: float | None = None):
    """Fillet all non-tangent 2D vertices of an outer/inner planar Face before extrusion.

    Automatically distinguishes convex (outside) vs concave (inside) 2D corners using a
    point-in-face test along the corner bisector:
    - Convex (outside) corners receive `r_default` (small/clean rounding on outside corners).
    - Concave (inside) corners receive `r_inner` (larger rounding on inside corners, default `1.5 * r_default`).
    Vertices within 0.22 mm of any coordinate in `skip_xy` or already G1-tangent (`|d0 + d1| <= 0.08`) are preserved.
    """
    from build123d import Vector, fillet
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt

    if r_inner is None:
        r_inner = round(max(r_default * 1.45, r_default + 0.8), 3)

    w = f.outer_wire()
    eds = list(w.edges())
    outer_xy = []
    inner_xy = []
    for v in f.vertices():
        if any((v.X - sx) ** 2 + (v.Y - sy) ** 2 < 0.05 for sx, sy in skip_xy):
            continue
        v_eds = [
            e
            for e in eds
            if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())
        ]
        if len(v_eds) == 2:
            p0 = v_eds[0].position_at(
                0.05
                if (v_eds[0].vertices()[0].X - v.X) ** 2
                + (v_eds[0].vertices()[0].Y - v.Y) ** 2
                < 1e-6
                else 0.95
            )
            p1 = v_eds[1].position_at(
                0.05
                if (v_eds[1].vertices()[0].X - v.X) ** 2
                + (v_eds[1].vertices()[0].Y - v.Y) ** 2
                < 1e-6
                else 0.95
            )
            d0 = (p0 - Vector(v.X, v.Y, v.Z)).normalized()
            d1 = (p1 - Vector(v.X, v.Y, v.Z)).normalized()
            if (d0 + d1).length > 0.08:
                b_dir = (d0 + d1).normalized()
                pt_test = gp_Pnt(float(v.X + 0.15 * b_dir.X), float(v.Y + 0.15 * b_dir.Y), float(v.Z))
                clf = BRepClass_FaceClassifier(f.wrapped, pt_test, 1e-4)
                if clf.State() == TopAbs_IN:
                    outer_xy.append((v.X, v.Y))
                else:
                    inner_xy.append((v.X, v.Y))

    def _fillet_targets(face_in, target_xys: list[tuple[float, float]], radii_try: tuple[float, ...]):
        if not target_xys:
            return face_in
        # First try batch fillet of all matching vertices
        w_cur = face_in.outer_wire()
        eds_cur = list(w_cur.edges())
        matched = [
            v
            for v in face_in.vertices()
            if any((v.X - tx) ** 2 + (v.Y - ty) ** 2 < 0.04 for tx, ty in target_xys)
            and len([e for e in eds_cur if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())]) == 2
        ]
        if not matched:
            return face_in
        for r_t in radii_try:
            try:
                res = fillet(matched, r_t)
                if res.faces():
                    return res.faces()[0]
            except Exception:
                pass
        # Fallback: fillet vertex-by-vertex so one tight edge never blocks the other corners
        f_work = face_in
        for tx, ty in target_xys:
            w_c = f_work.outer_wire()
            eds_c = list(w_c.edges())
            v_cand = [
                v
                for v in f_work.vertices()
                if (v.X - tx) ** 2 + (v.Y - ty) ** 2 < 0.04
                and len([e for e in eds_c if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())]) == 2
            ]
            if not v_cand:
                continue
            for r_t in radii_try:
                try:
                    res = fillet(v_cand[0], r_t)
                    if res.faces():
                        f_work = res.faces()[0]
                        break
                except Exception:
                    pass
        return f_work

    cur_f = _fillet_targets(f, inner_xy, (r_inner, r_default, r_default * 0.75, 1.2, 0.8))
    cur_f = _fillet_targets(cur_f, outer_xy, (r_default, r_default * 0.8, 1.5, 1.2, 0.8))
    return cur_f


def bevel_3d_edges(sol, r_outer: float = 0.42, r_inner: float = 0.75, min_cyl_r: float = 4.6):
    """Apply 3D OpenCascade edge fillets/bevels to every structural 3D edge of a Solid,
    using smaller rounding (`r_outer = 0.42 mm`) on outside convex edges and larger rounding
    (`r_inner = 0.75 mm`) on inside concave pocket/step edges, while preserving precision
    fastener bores/counterbores (`R < min_cyl_r`).
    """
    import math
    from build123d import Solid
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    def _shape_clean_for_meshing(sh_occ) -> bool:
        exp_f = TopExp_Explorer(sh_occ, TopAbs_FACE)
        while exp_f.More():
            f = TopoDS.Face_s(exp_f.Current())
            g = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, g)
            area = float(g.Mass())
            st = BRepAdaptor_Surface(f).GetType()
            if st == GeomAbs_Plane and area < 0.26:
                return False
            if area < 0.04:
                return False
            exp_f.Next()
        exp_e = TopExp_Explorer(sh_occ, TopAbs_EDGE)
        while exp_e.More():
            ed = TopoDS.Edge_s(exp_e.Current())
            if not BRep_Tool.Degenerated_s(ed):
                g = GProp_GProps()
                BRepGProp.LinearProperties_s(ed, g)
                if float(g.Mass()) < 0.16:
                    return False
            exp_e.Next()
        return True

    base_sol = sol.solids()[0] if hasattr(sol, "solids") and len(sol.solids()) > 0 else sol
    cur = base_sol.wrapped
    ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(cur, TopAbs_EDGE, TopAbs_FACE, ef_map)
    mk = BRepFilletAPI_MakeFillet(cur)

    for i in range(1, ef_map.Extent() + 1):
        edge = TopoDS.Edge_s(ef_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        g = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, g)
        if float(g.Mass()) < 0.70:
            continue
        faces = ef_map.FindFromIndex(i)
        if faces.Extent() != 2:
            continue
        f1 = TopoDS.Face_s(faces.First())
        f2 = TopoDS.Face_s(faces.Last())
        s1 = BRepAdaptor_Surface(f1)
        s2 = BRepAdaptor_Surface(f2)
        t1, t2 = s1.GetType(), s2.GetType()
        if t1 == GeomAbs_Cylinder and s1.Cylinder().Radius() < min_cyl_r:
            continue
        if t2 == GeomAbs_Cylinder and s2.Cylinder().Radius() < min_cyl_r:
            continue
        c = BRepAdaptor_Curve(edge)
        u_mid = 0.5 * (c.FirstParameter() + c.LastParameter())
        pt_mid = gp_Pnt()
        vec_tan = gp_Vec()
        c.D1(u_mid, pt_mid, vec_tan)
        n1 = _face_outward_normal_at(f1, pt_mid)
        n2 = _face_outward_normal_at(f2, pt_mid)
        ang = math.degrees(math.acos(np.clip(float(np.dot(n1, n2)), -1.0, 1.0)))
        if 55.0 <= ang <= 120.0:
            is_concave = (t1 == GeomAbs_Cylinder and f1.Orientation() == TopAbs_REVERSED) or (
                t2 == GeomAbs_Cylinder and f2.Orientation() == TopAbs_REVERSED
            )
            try:  # an edge OCC cannot fillet is skipped (never raised by the selected parts)
                mk.Add(r_inner if is_concave else r_outer, edge)
            except Exception:
                pass

    contours = []
    for ic in range(1, mk.NbContours() + 1):
        eds = [mk.Edge(ic, ie) for ie in range(1, mk.NbEdges(ic) + 1)]
        try:
            r_c = float(mk.Radius(ic))
        except Exception:
            r_c = r_outer
        contours.append((r_c, eds))
    for r_c, eds in contours:
        for r_try in (r_c, r_outer):
            m2 = BRepFilletAPI_MakeFillet(cur)
            for e in eds:
                try:
                    m2.Add(r_try, e)
                except Exception:
                    pass
            try:
                m2.Build()
                if m2.IsDone():
                    s_try = Solid(m2.Shape())
                    if s_try.is_valid:
                        cur = m2.Shape()
                        break
            except Exception:
                pass
    return Solid(cur)


def extrude_xy_to_y(f_xz, y0: float, y1: float, sx: float = 1.0):
    """Extrude a 2D face sketched in (sx*X, Z) across Y in [y0, y1]."""
    from build123d import Axis, Solid, Vector

    ya, yb = min(float(y0), float(y1)), max(float(y0), float(y1))
    s = Solid.extrude(f_xz, Vector(0, 0, yb - ya))
    return Solid(s.rotate(Axis.X, 90).translate((0.0, yb, 0.0)).wrapped)


def extrude_xy_to_z(f_xy, z0: float, z1: float):
    """Extrude a 2D face sketched in (X, Y) across Z in [z0, z1]."""
    from build123d import Solid, Vector

    za, zb = min(float(z0), float(z1)), max(float(z0), float(z1))
    return Solid(Solid.extrude(f_xy, Vector(0, 0, zb - za)).translate((0.0, 0.0, za)).wrapped)


