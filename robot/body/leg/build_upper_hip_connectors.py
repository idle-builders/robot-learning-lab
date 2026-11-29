"""Roll-flip hip connectors (owner D-12 / D-13, M-hh3cae, M-fkyw37, M-zm6qeg): Stage 4, the H-cage thigh that carries the
turned roll case and the knee case (2 + 2 screws on each), and Stage 5, the hip pitch-to-roll connector from the pitch
output wheel to the roll horn and idler, with their pressed 304 sleeves, as native B-rep STEP + STL in
artifacts/robot/body/leg/roll-flip (generator roll-flip-cad, robot/body/leg/build_upper_hip_connectors.bom.yaml; its config:
holds the configured values). The plain OCC solid helpers live in robot/body/leg/occ_solids.py (shared with
robot/body/assembly/assemble_complete_fdm_body.py, which does not read this builder).
The truss_box / topopt Stage 4-6 study families this file used to build were abandoned (Git history before 2026-11-29).

  python3 infra/tools/memguard.py --timeout-s 3600 -- .venv/bin/python -B robot/body/leg/build_upper_hip_connectors.py --roll-flip
"""
from pathlib import Path
import math
import numpy as np
from build123d import (
    Axis,
    Circle,
    Compound,
    Edge,
    Face,
    Plane,
    Polygon,
    Pos,
    RectangleRounded,
    Shape,
    Solid,
    Vector,
    Wire,
    export_step,
    export_stl,
)
from common import (
    ROOT,
    ART,
    MATERIALS,
    write_json,
    rel,
    sha,
    fillet_2d_face,
    bevel_3d_edges,
    extrude_xy_to_x,
    extrude_xy_to_y,
)
from occ_solids import (  # noqa: F401  (also used as B.<name> by roll_flip_checks.py / thigh_shell.py)
    cut_all,
    fuse_all,
    largest_solid,
    mirror_x,
    occ_box,
    occ_common,
    occ_cyl,
    poly_prism_x,
    poly_prism_y,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("build-upper-hip-connectors")   # configured values: robot/body/leg/build_upper_hip_connectors.bom.yaml config:


def rf_unify(sol: Solid) -> Solid:
    """Merge coplanar / co-cylindrical faces split by the booleans (ShapeUpgrade_UnifySameDomain): the split seams left
    sliver faces and 0.1-0.2 mm micro-edges on one flat face (geometry check)."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(sol.wrapped, True, True, False)
    u.Build()
    out = largest_solid(Compound(u.Shape()))
    return out if out.is_valid else sol


def _rf_small_features(shape) -> tuple[int, int]:
    """(micro-edges, sliver faces) as the geometry check counts them: straight edges under 0.3 mm between two planar faces
    whose normals differ by more than 10 deg, and planar faces under 0.25 mm2."""
    import math as _m
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

    def plane_normal(f):
        a = BRepAdaptor_Surface(f, True)
        if a.GetType() != GeomAbs_Plane:
            return None
        d = a.Plane().Axis().Direction()
        n = np.array([d.X(), d.Y(), d.Z()])
        return -n if f.Orientation() == TopAbs_REVERSED else n
    slivers = 0
    fm = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fm)
    for i in range(1, fm.Extent() + 1):
        f = TopoDS.Face_s(fm.FindKey(i))
        if plane_normal(f) is not None:
            g = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, g)
            slivers += g.Mass() < 0.25
    micro = 0
    ef = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef)
    for i in range(1, ef.Extent() + 1):
        e = TopoDS.Edge_s(ef.FindKey(i))
        if BRep_Tool.Degenerated_s(e) or ef.FindFromIndex(i).Extent() != 2 or BRepAdaptor_Curve(e).GetType() != GeomAbs_Line:
            continue
        g = GProp_GProps()
        BRepGProp.LinearProperties_s(e, g)
        if g.Mass() >= 0.3:
            continue
        lst = ef.FindFromIndex(i)
        n1, n2 = plane_normal(TopoDS.Face_s(lst.First())), plane_normal(TopoDS.Face_s(lst.Last()))
        if n1 is not None and n2 is not None and _m.degrees(_m.acos(np.clip(float(n1 @ n2), -1.0, 1.0))) > 10.0:
            micro += 1
    return micro, slivers


def _rf_meshes_closed(shape, tol: float = 0.03) -> bool:
    """True when a copy of the shape tessellates at tol into one closed manifold (as the checks' core.step_mesh needs:
    some fillet results leave faces OCC cannot triangulate, and the checks then fall back to a voxel fill)."""
    import manifold3d as M
    import trimesh
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    try:
        v, f = Solid(BRepBuilderAPI_Copy(shape).Shape()).tessellate(tol, 0.2)
        t = trimesh.Trimesh(np.array([(p.X, p.Y, p.Z) for p in v]), np.array(f), process=True)
        mf = M.Manifold(M.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
        return mf.status().name == "NoError" and not mf.is_empty()
    except Exception:
        return False


def _rf_step_roundtrip_ok(shape) -> bool:
    """True when the shape written to STEP and read back is one valid solid of the same volume (within 0.1 %) that
    tessellates closed at 0.03 mm: some fillet results pass BRepCheck in memory but come back from STEP inside out
    (1.65e10 mm3, invalid), others come back with a B-spline face OCC cannot triangulate at 0.03 (the checks then fall back
    to a 0.1 mm tessellation of the whole part: a 0.75 round where a shell post meets the rear rib, 2026-11-29)."""
    import os
    import tempfile
    from build123d import import_step
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        s0 = Solid(shape)
        export_step(Compound(children=[largest_solid(s0)]), path)
        back = import_step(path).solids()
        return (len(back) == 1 and back[0].is_valid
                and abs(back[0].volume - abs(largest_solid(s0).volume)) <= 1e-3 * abs(largest_solid(s0).volume)
                and _rf_meshes_closed(back[0].wrapped))
    except Exception:
        return False
    finally:
        os.unlink(path)


RF_FILLET_CPU_S = 600      # CPU seconds one forked OCC fillet may use before it counts as hung (a CPU-time limit, not a wall clock:
                           # the outcome does not depend on how loaded the machine is; 2026-11-29 a 120 s wall limit rounded 329 vs
                           # 317 edges of the same Stage 4 under different loads)
RF_FILLET_STATS = {"calls": 0, "cpu_s_max_done": 0.0, "cpu_limited": 0, "crashed": 0, "occ_failed": 0, "rejected": 0}


def _rf_fillet_forked(shape, edges: list, radii: list):
    """BRepFilletAPI_MakeFillet of `edges` (radius per edge) in a forked child: OCC's fillet can crash the process on
    some edge sets (segfault, seen on the H-cage) or hang. The child runs under a CPU-time limit (RF_FILLET_CPU_S,
    RLIMIT_CPU: the kernel stops it after that much CPU, however long it waits for a core), so whether a call counts as
    hung is a property of the call, not of the machine's load. The child writes the result as binary BRep, the parent
    reads it back. None when OCC fails, crashes or hangs, or when the result is invalid, does not tessellate closed at
    0.03 mm, has more micro-edges or sliver faces (_rf_small_features) than the input, or does not come back from STEP as
    the same valid solid."""
    import os
    import resource
    import tempfile
    from OCP.BinTools import BinTools
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopoDS import TopoDS_Shape
    fd, path = tempfile.mkstemp(suffix=".bbrep")
    os.close(fd)
    pid = os.fork()
    if pid == 0:
        code = 3
        try:
            used = sum(resource.getrusage(resource.RUSAGE_SELF)[:2])     # the parent's CPU so far is inherited in the count
            resource.setrlimit(resource.RLIMIT_CPU, (int(used + RF_FILLET_CPU_S) + 1, resource.RLIM_INFINITY))
            mk = BRepFilletAPI_MakeFillet(shape)
            for e, r in zip(edges, radii):
                mk.Add(float(r), e)
            mk.Build()
            if mk.IsDone() and BRepCheck_Analyzer(mk.Shape()).IsValid():
                BinTools.Write_s(mk.Shape(), path)
                code = 0
        except BaseException:
            code = 4
        os._exit(code)
    _, st, ru = os.wait4(pid, 0)
    RF_FILLET_STATS["calls"] += 1
    cpu = ru.ru_utime + ru.ru_stime
    if os.WIFSIGNALED(st) and os.WTERMSIG(st) in (24, 9):                # SIGXCPU (then SIGKILL at the hard limit)
        RF_FILLET_STATS["cpu_limited"] += 1
    elif os.WIFSIGNALED(st):
        RF_FILLET_STATS["crashed"] += 1
    elif os.WEXITSTATUS(st) != 0:
        RF_FILLET_STATS["occ_failed"] += 1
    else:
        RF_FILLET_STATS["cpu_s_max_done"] = round(max(RF_FILLET_STATS["cpu_s_max_done"], cpu), 2)
    out = None
    if os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0:
        out = TopoDS_Shape()
        BinTools.Read_s(out, path)
        # checked here, not in the child: OCC's parallel meshing hangs in a forked child
        if not (BRepCheck_Analyzer(out).IsValid() and _rf_meshes_closed(out)
                and all(a <= b for a, b in zip(_rf_small_features(out), _rf_small_features(shape)))
                and _rf_step_roundtrip_ok(out)):
            out = None
            RF_FILLET_STATS["rejected"] += 1
    os.unlink(path)
    return out


def rf_round_free_edges(sol: Solid, neighbours: list, up, r_outer: float | None = None, r_inner: float | None = None,
                        bore_r: float = 4.5, sleeves: list | None = None) -> Solid:
    """Round every sharp edge (faces meeting at more than 20 deg) the 3D bevel left (design kit: r_outer 0.4 convex,
    r_inner 0.75 concave), except where the edge has a job: a concave edge on a cylinder of radius <= bore_r (a bore
    floor, a head seat, the knee spot faces' floor where the press tip lands; also where a round or a 2D profile fillet
    runs out against a face, reported apart: is_bore tells a hole, RF_BORE_MIN_SPAN_DEG), an edge in a
    sleeve's press land (within 0.3 mm of a sleeve end's plane and within the press check's counter-face annulus,
    press_tools.json anvil_face_dia_mm / 2, plus r_outer of its axis: a round there reads as recess under the spacer
    block, the shell posts' nut-face rims 4 %), an edge on a mating face (within 0.3 mm of a neighbour; a concave edge within 0.8 mm, or within 2.7 mm of a sleeve where the press tip lands, whose fillet would grow
    into the neighbour's corner: the case-ear key pockets, the knee-case slot) and on the print bed (the part's lowest
    plane along `up` and the first 1.05 mm above it: the first layers keep their outline and the ceilings there their support). The edges are rounded in groups of connected edges (up to 8: a
    corner with its edges in one fillet) at the convex / concave radius, else 0.4, else 0.25; larger groups and the groups
    that fail go by OCC contour (tangent chain) at its radius, else 0.25, else 0.15; three passes (a last pass of every
    edge left one at a time at 0.4 / 0.25 / 0.15 / 0.1, tried 2026-11-29, rounded 2 more of Stage 4 for 5 more minutes).
    OCC fails on some edges, which stay sharp; the edges check counts what is left, and RF_SHARP_EDGES_KEPT says why each
    sharp edge is left (cad-manifest sharp_edges_kept)."""
    import math as _m
    import os
    from scipy.spatial import cKDTree
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.gp import gp_Pnt, gp_Vec

    r_outer = RF_EDGE_ROUND[0] if r_outer is None else r_outer
    r_inner = RF_EDGE_ROUND[1] if r_inner is None else r_inner
    up = np.asarray(up, float) / np.linalg.norm(up)

    def mesh(sh, tol=0.05):
        v, f = sh.tessellate(tol, 0.3)
        return trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f, process=True)

    nb = [mesh(s) for s in neighbours]
    nb_pts = np.vstack([np.vstack([trimesh.sample.sample_surface_even(m, max(int(m.area / 0.1 ** 2), 100), seed=1)[0], m.vertices])
                        for m in nb]) if nb else np.zeros((1, 3)) + 1e9
    nb_tree = cKDTree(nb_pts)
    # the sleeves' surfaces: a concave edge within 2.7 mm of one stays sharp (a fillet in the dia 8 press tip's landing,
    # e.g. a spot face's floor corner, stands in the tip's path)
    sl = [mesh(s) for s in (sleeves or [])]
    sl_tree = cKDTree(np.vstack([np.vstack([trimesh.sample.sample_surface_even(m, max(int(m.area / 0.1 ** 2), 100), seed=1)[0], m.vertices])
                                 for m in sl])) if sl else None
    # the sleeves' ends (point on the axis, axis): the press land about each stays flat (spacer block / press tip)
    import json as _json
    land_r = _json.loads((RF_CHECK_DATA / "press_tools.json").read_text())["anvil_face_dia_mm"] / 2.0 + r_outer
    sl_ends = []
    for s in sleeves or []:
        cyl = max((BRepAdaptor_Surface(f.wrapped, True) for f in s.faces()
                   if BRepAdaptor_Surface(f.wrapped, True).GetType() == GeomAbs_Cylinder), key=lambda a: a.Cylinder().Radius())
        ax = cyl.Cylinder().Axis()
        o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
        d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        t = (np.array([[v.X, v.Y, v.Z] for v in s.vertices()]) - o) @ d
        sl_ends += [(o + d * t.min(), d), (o + d * t.max(), d)]

    def in_press_land(P):
        for e, d in sl_ends:
            a = (P - e) @ d
            if np.all(np.abs(a) < 0.3) and float(np.linalg.norm((P - e) - np.outer(a, d), axis=1).max()) < land_r:
                return True
        return False

    def is_bore(f):
        """A hole face: a cylinder of radius <= bore_r, spanning >= RF_BORE_MIN_SPAN_DEG, whose outward normal points at its axis."""
        a = BRepAdaptor_Surface(f, True)
        if a.GetType() != GeomAbs_Cylinder or a.Cylinder().Radius() > bore_r:
            return False
        u0, u1 = a.FirstUParameter(), a.LastUParameter()
        if u1 - u0 < _m.radians(RF_BORE_MIN_SPAN_DEG):
            return False
        q, n = gp_Pnt(), gp_Vec()
        BRepGProp_Face(f).Normal(0.5 * (u0 + u1), 0.5 * (a.FirstVParameter() + a.LastVParameter()), q, n)
        ax = a.Cylinder().Axis()
        o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
        d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        r = np.array([q.X(), q.Y(), q.Z()]) - o
        r -= d * float(r @ d)
        return float(np.array([n.X(), n.Y(), n.Z()]) @ r) < 0.0

    def normal(face, p):
        pr = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(face))
        if pr.NbPoints() == 0:
            return None
        u, v = pr.LowerDistanceParameters()
        q, n = gp_Pnt(), gp_Vec()
        BRepGProp_Face(face).Normal(u, v, q, n)
        a = np.array([n.X(), n.Y(), n.Z()])
        return a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-12 else None

    def candidates(shape, reasons=None):
        """The edges to round [(edge, midpoint, radius)]; with `reasons` (a list) every sharp edge (20..165 deg) is also
        listed there as (reason, convex, length mm, midpoint): why it stays sharp, or 'rounding_failed' for a candidate."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp

        def keep(why, cvx, e, P):
            if reasons is not None:
                g = GProp_GProps()
                BRepGProp.LinearProperties_s(e, g)
                reasons.append((why, cvx, round(float(g.Mass()), 3), np.round(P[2], 2).tolist()))
        sm = mesh(Solid(BRepBuilderAPI_Copy(shape).Shape()), 0.02)   # a copy: meshing at 0.02 left the B-rep invalid for BRepCheck
        bed_h = float((sm.vertices @ up).min())
        mid = sm.vertices[sm.face_adjacency_edges].mean(1)
        crease = sm.face_adjacency_angles > _m.radians(5.0)
        ctree = cKDTree(mid[crease])
        ef = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef)
        out = []
        for i in range(1, ef.Extent() + 1):
            e = TopoDS.Edge_s(ef.FindKey(i))
            if BRep_Tool.Degenerated_s(e) or ef.FindFromIndex(i).Extent() != 2:
                continue
            lst = ef.FindFromIndex(i)
            f1, f2 = TopoDS.Face_s(lst.First()), TopoDS.Face_s(lst.Last())
            if f1.IsSame(f2):
                continue
            on_cyl = any(BRepAdaptor_Surface(f, True).GetType() == GeomAbs_Cylinder and BRepAdaptor_Surface(f, True).Cylinder().Radius() <= bore_r
                         for f in (f1, f2))
            c = BRepAdaptor_Curve(e)
            ts = np.linspace(c.FirstParameter(), c.LastParameter(), 5)
            P = np.array([[q.X(), q.Y(), q.Z()] for q in (c.Value(t) for t in ts)])
            if np.linalg.norm(P[-1] - P[0]) < 1e-9 and np.linalg.norm(P[2] - P[0]) < 0.02:
                continue
            pm = c.Value(ts[2])
            n1, n2 = normal(f1, pm), normal(f2, pm)
            if n1 is None or n2 is None:
                continue
            dev = _m.degrees(_m.acos(np.clip(float(n1 @ n2), -1.0, 1.0)))
            if dev < 20.0 or dev > 165.0:
                continue
            h = P @ up
            convex = bool(sm.face_adjacency_convex[crease][ctree.query(P[2])[1]])
            if np.all(h - bed_h < 1.05):         # on the bed or in its first layers (the end walls' tops 1 mm above it):
                keep("bed_and_first_1.05_mm", convex, e, P)   # a fillet there leaves the ceilings beside it unsupported
                continue
            if in_press_land(P):                 # the spacer block / press tip bears here
                keep("sleeve_press_land", convex, e, P)
                continue
            if on_cyl and not convex:    # a bore's floor or a counterbore's head seat; or where a round or a 2D profile fillet
                # (a quarter cylinder) runs out against a face: rounding those (tried 2026-11-29) gave B-spline faces that do
                # not tessellate after STEP and a 0.01 mm wall, for 7 fewer sharp edges of 317
                keep("bore_floor_or_head_seat" if (is_bore(f1) or is_bore(f2)) else "round_or_profile_fillet_runout", convex, e, P)
                continue
            d_nb = float(nb_tree.query(P)[0].min())
            if d_nb < (0.3 if convex else 0.8):
                keep("mating_face" if d_nb < 0.3 else "concave_within_0.8_mm_of_a_mating_part", convex, e, P)
                continue
            if not convex and sl_tree is not None and float(sl_tree.query(P)[0].min()) < 2.7:
                keep("concave_within_2.7_mm_of_a_sleeve_press_tip_landing", convex, e, P)
                continue
            keep("rounding_failed", convex, e, P)
            out.append((e, P[2], r_outer if convex else r_inner))
        return out

    def mids(shape):
        from OCP.TopTools import TopTools_IndexedMapOfShape
        m = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_EDGE, m)
        es, ps = [], []
        for i in range(1, m.Extent() + 1):
            e = TopoDS.Edge_s(m.FindKey(i))
            if BRep_Tool.Degenerated_s(e):
                continue
            c = BRepAdaptor_Curve(e)
            q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
            es.append(e)
            ps.append((q.X(), q.Y(), q.Z()))
        return es, cKDTree(np.array(ps))

    for k in RF_FILLET_STATS:
        RF_FILLET_STATS[k] = 0
    cur, failed = sol.wrapped, []
    for _ in range(3):
        E = [x for x in candidates(cur) if not any(np.linalg.norm(x[1] - f) < 0.05 for f in failed)]
        if not E:
            break
        ends = []
        for e, _, _ in E:
            c = BRepAdaptor_Curve(e)
            for t in (c.FirstParameter(), c.LastParameter()):
                q = c.Value(t)
                ends.append((q.X(), q.Y(), q.Z()))
        parent = list(range(len(E)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, j in cKDTree(np.array(ends)).query_pairs(1e-3):
            a, b = find(i // 2), find(j // 2)
            if a != b:
                parent[a] = b
        groups = {}
        for i in range(len(E)):
            groups.setdefault(find(i), []).append(i)
        done = 0
        for g in sorted(groups.values(), key=lambda g: (-len(g), tuple(np.round(E[g[0]][1], 3)))):
            es, tree = mids(cur)
            sel = [(es[j], E[i][2], i) for i in g for d, j in [tree.query(E[i][1])] if d < 1e-3]
            if not sel:
                continue
            sh = None
            for radii in (([r for _, r, _ in sel], [r_outer] * len(sel), [0.25] * len(sel)) if len(sel) <= 8 else ()):
                sh = _rf_fillet_forked(cur, [e for e, _, _ in sel], radii)
                if sh is not None:
                    break
            if sh is not None:
                cur, done = sh, done + len(sel)
                continue
            # the group's OCC contours (tangent chains) one by one, each at its radius, else 0.25, else 0.15
            mk = BRepFilletAPI_MakeFillet(cur)
            for e, r, _ in sel:
                mk.Add(r, e)
            contours = []
            for ic in range(1, mk.NbContours() + 1):
                ps = []
                for ie in range(1, mk.NbEdges(ic) + 1):
                    c = BRepAdaptor_Curve(mk.Edge(ic, ie))
                    q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
                    ps.append(np.array([q.X(), q.Y(), q.Z()]))
                try:
                    rc = float(mk.Radius(ic))
                except Exception:          # mixed convex / concave radii along one tangent chain
                    rc = r_outer
                contours.append((rc, ps))
            for r, ps in contours:
                es, tree = mids(cur)
                cs = [es[j] for p in ps for d, j in [tree.query(p)] if d < 1e-3]
                if not cs:
                    continue
                for rr in (r, 0.25, 0.15):
                    sh = _rf_fillet_forked(cur, cs, [rr] * len(cs))
                    if sh is not None:
                        cur, done = sh, done + len(cs)
                        break
                else:
                    failed.extend(ps)
        if os.environ.get("RF_ROUND_LOG"):
            print(f"rf_round_free_edges: {len(E)} edges in {len(groups)} groups, {done} rounded, {len(failed)} kept", flush=True)
        if done == 0:
            break
    out = largest_solid(Compound(cur))
    if not _rf_step_roundtrip_ok(out.wrapped):      # never hand on a part that STEP does not carry: keep the bevelled one
        print("rf_round_free_edges: the rounded part does not survive a STEP round trip; the bevelled part is kept", flush=True)
        out = sol
    # every edge left sharp, by why (cad-manifest sharp_edges_kept; the edges check counts the same edges from the STEP)
    rs = []
    candidates(out.wrapped, rs)
    from collections import Counter
    RF_SHARP_EDGES_KEPT.clear()
    for (why, cvx), n in sorted(Counter((w, c) for w, c, _, _ in rs).items()):
        RF_SHARP_EDGES_KEPT[f"{why} ({'convex' if cvx else 'concave'})"] = dict(
            edges=n, length_mm=round(sum(L for w, c, L, _ in rs if (w, c) == (why, cvx)), 1))
    RF_SHARP_EDGES_KEPT["_rounding_failed_at_mm"] = [m for w, _, _, m in rs if w == "rounding_failed"]
    # outcome counts only in the generator's output (deterministic); the measured CPU time goes to stdout
    RF_SHARP_EDGES_KEPT["_fillet_calls"] = dict({k: v for k, v in RF_FILLET_STATS.items() if k != "cpu_s_max_done"},
                                               cpu_limit_s=RF_FILLET_CPU_S)
    print(f"rf_round_free_edges: {RF_FILLET_STATS['calls']} fillet calls, the slowest that finished "
          f"{RF_FILLET_STATS['cpu_s_max_done']} CPU s (limit {RF_FILLET_CPU_S})", flush=True)
    return out


def export_part_and_mesh(shape: Shape, step_path: Path, stl_path: Path):
    step_path.parent.mkdir(parents=True, exist_ok=True)
    sol = largest_solid(shape)
    comp = Compound(children=[sol])
    export_step(comp, step_path)
    export_stl(comp, stl_path, tolerance=0.035, angular_tolerance=0.09)
    return sol


def export_compound_and_mesh(shapes: list[Shape], step_path: Path, stl_path: Path):
    step_path.parent.mkdir(parents=True, exist_ok=True)
    comp = Compound(children=[largest_solid(s) for s in shapes])
    export_step(comp, step_path)
    export_stl(comp, stl_path, tolerance=0.035, angular_tolerance=0.09)
    return comp


# ----------------------------------------------------------------------------------------------------------------------
# Roll-flip variant (Idle T-fs5v6d, owner decisions D-12 / D-13, hip-shell DECISIONS.md F-03 variant B).
#
# The hip-roll STS3250 case rides with the thigh (R_roll_link), turned -90 deg about its own shaft (Ry(-90) about the
# roll axis, URDF sign convention, as in robot/body/hip-shell/sections/roll_options.py) so it hangs down into the thigh.
# Its horn and idler stay where they are and are bolted to the pitch link. Roll axis, position and range are unchanged.
#   Stage 4 (thigh, R_roll_link), H-cage (owner 2026-11-19): front and rear plates on the case's ear faces (the old
#     Stage 5 cradle data rotated with the case; 2 lower ear screws each, upper edge cut back under the swept Stage 5
#     arms), an inboard and an outboard wall on the case's end faces, a bridge over the knee case to a lateral knee
#     cheek, the medial ST3025 cheek on the medial end of the current thigh's end block (exact motor-refit B-rep);
#     2 + 2 screws on the knee case; every screw at its defined hole (connector_screws.json, standard-parts.json) and
#     through a steel sleeve; 4 shell posts.
#   Stage 5 (pitch link):  a lateral plate on the hip-pitch ST3025 output wheel (x 63..71), whose lower edge follows
#     an arc 18 mm about the roll axis, and two arms (the old thigh arm layers) bolted to the roll horn and idler.
# Built in the current assembly frame (shell-pass, after the motor refit and the 12 mm narrower hips), not in this
# builder's r2 frame. The selected design and its artifacts are untouched; outputs go to ART / "roll-flip".
#
#   python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/leg/build_upper_hip_connectors.py --roll-flip
# ----------------------------------------------------------------------------------------------------------------------
RF_ART = ART / "roll-flip"
RF_SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
# Configured values (robot/body/leg/build_upper_hip_connectors.bom.yaml config:, each with unit and doc): joint frame,
# mating faces, member dimensions, clearances, holes / sleeves / screws, print directions, the poses to clear.
RF_AX, RF_AZ = CFG["RF_AX"], CFG["RF_AZ"]
RF_TURN_DEG = CFG["RF_TURN_DEG"]
RF_PITCH_HUB = CFG["RF_PITCH_HUB"]
RF_ROLL_SWEEP = CFG["RF_ROLL_SWEEP"]
RF_Y_F_IN, RF_Y_F_OUT = CFG["RF_Y_F_IN"], CFG["RF_Y_F_OUT"]
RF_Y_R_IN, RF_Y_R_OUT = CFG["RF_Y_R_IN"], CFG["RF_Y_R_OUT"]
RF_CASE_END_X = CFG["RF_CASE_END_X"]
RF_KNEE_FACE_X, RF_KNEE_LAT_FACE_X = CFG["RF_KNEE_FACE_X"], CFG["RF_KNEE_LAT_FACE_X"]
RF5_WHEEL_FACE_X = CFG["RF5_WHEEL_FACE_X"]
RF5_HUB_R, RF5_HUB_TOP_X = CFG["RF5_HUB_R"], CFG["RF5_HUB_TOP_X"]
RF5_CENTRE_HEAD_X = CFG["RF5_CENTRE_HEAD_X"]
RF5_STUB_R, RF5_STUB_Y = CFG["RF5_STUB_R"], CFG["RF5_STUB_Y"]
# Stage 4 (H-cage, owner 2026-11-19 / M-hh3cae): plates on the case ear faces (2 lower ear screws each, cut back under the
# swept Stage 5 arms), inboard / outboard walls on the case end faces, a bridge over the knee case to the lateral cheek, the
# medial cheek on the kept end block; the knee wings mirror each other about the knee case's mid-plane (owner 2026-11-20),
# so all four knee screws are one screw; every screw at its defined hole (connector_screws.json) through a steel sleeve.
RF_RIB, RF_RIB_F, RF_RIB_TOP = CFG["RF_RIB"], CFG["RF_RIB_F"], CFG["RF_RIB_TOP"]
RF_PLATE_Z0, RF_PLATE_TOP = CFG["RF_PLATE_Z0"], CFG["RF_PLATE_TOP"]
RF_OUT_WALL_X, RF_IN_WALL_X = CFG["RF_OUT_WALL_X"], CFG["RF_IN_WALL_X"]
RF_OUT_WALL_TOP = RF_PLATE_TOP - 1.0  # both end walls stop 1 mm under the plates' top: a flush top put a 3-face corner
                                     # (plate inner face, wall face, shared top) under the 3D bevel, which crashed OCC
RF_IN_WINDOW = (*CFG["RF_IN_WINDOW"], RF_OUT_WALL_TOP - 3.0)   # inboard wall window: y size, z from .. to (rounded 3.5)
RF_OUT_WINDOW = CFG["RF_OUT_WINDOW"]
RF_BRIDGE_Z1 = CFG["RF_BRIDGE_Z1"]
RF_KNEE_KEEP = CFG["RF_KNEE_KEEP"]
RF_KNEE_SLIT_X1, RF_END_X0 = CFG["RF_KNEE_SLIT_X1"], CFG["RF_END_X0"]
RF_CHEEK_X0, RF_CHEEK_Y, RF_CHEEK_Z0 = CFG["RF_CHEEK_X0"], CFG["RF_CHEEK_Y"], CFG["RF_CHEEK_Z0"]
RF_LAT_CHEEK_X1, RF_LAT_BAND, RF_LAT_HEAD_K = CFG["RF_LAT_CHEEK_X1"], CFG["RF_LAT_BAND"], CFG["RF_LAT_HEAD_K"]
RF_SHELL_CLEAR = CFG["RF_SHELL_CLEAR"]
RF_SPOT_D, RF_SHIN_CHAMFER = CFG["RF_SPOT_D"], CFG["RF_SHIN_CHAMFER"]
RF_KEY_CLEAR, RF_KEY_RELIEF_R, RF_FLOOR_WINDOW_INSET = CFG["RF_KEY_CLEAR"], CFG["RF_KEY_RELIEF_R"], CFG["RF_FLOOR_WINDOW_INSET"]
# Shell posts: (x, z), tip y (the shell boss sits on it), nut y (make_captive_nut_pocket centre, moved RF_POST_NUT_SHIFT
# deeper so the nut sits behind a solid tip wall; the pocket's insertion slot opens +z through the post top)
RF_POST_R = CFG["RF_POST_R"]
RF_NUT_POCKET_H, RF_POST_NUT_SHIFT = CFG["RF_NUT_POCKET_H"], CFG["RF_POST_NUT_SHIFT"]
RF_POST_BORE_FREE, RF_POST_BORE_INTO_PLATE = CFG["RF_POST_BORE_FREE"], CFG["RF_POST_BORE_INTO_PLATE"]
RF_POSTS = [(tuple(xz), CFG["RF_POST_TIP_Y"][0], CFG["RF_POST_NUT_Y"][0] + RF_POST_NUT_SHIFT[0]) for xz in CFG["RF_POST_XZ"]]  # front
RF_POSTS_R = [(tuple(xz), CFG["RF_POST_TIP_Y"][1], CFG["RF_POST_NUT_Y"][1] - RF_POST_NUT_SHIFT[1]) for xz in CFG["RF_POST_XZ"]]  # rear
RF_YELLOW_MARGIN = CFG["RF_YELLOW_MARGIN"]
RF_BED_EDGE_CHAMFER, RF_EAR_TEAR_TOP, RF_PRINT_UP = CFG["RF_BED_EDGE_CHAMFER"], CFG["RF_EAR_TEAR_TOP"], CFG["RF_PRINT_UP"]
RF_SLEEVE_R, RF_SLEEVE_BORE_R = CFG["RF_SLEEVE_R"], CFG["RF_SLEEVE_BORE_R"]
# Stage 5: a lateral plate on the pitch output wheel, arms on the roll horn / idler; every clamp face and head seat follows
# the defined holes and the chosen screw lengths (rf5_screws: stack = L - point - reference engagement).
RF_PLATE_X = CFG["RF_PLATE_X"]
RF_ARM_F, RF_ARM_R, RF_ARM_THICKEN = CFG["RF_ARM_F"], CFG["RF_ARM_R"], CFG["RF_ARM_THICKEN"]
RF_PITCH_HUB_R, RF_ROLL_HUB_R = CFG["RF_PITCH_HUB_R"], CFG["RF_ROLL_HUB_R"]
RF_FRONT_HUB_TOP = CFG["RF_FRONT_HUB_TOP"]
RF_ROLL_CENTRE_R, RF_ROLL_CENTRE_R_REAR = CFG["RF_ROLL_CENTRE_R"], CFG["RF_ROLL_CENTRE_R_REAR"]
RF_WING_TOP, RF_CLEAR_R = CFG["RF_WING_TOP"], CFG["RF_CLEAR_R"]
RF5_SCREW_L = CFG["RF5_SCREW_L"]
RF5_LAND_R, RF5_HUB_CLEAR, RF5_HUB_RECESS_R = CFG["RF5_LAND_R"], CFG["RF5_HUB_CLEAR"], CFG["RF5_HUB_RECESS_R"]
RF5_CENTRE_ACCESS_R, RF5_CBORE_R = CFG["RF5_CENTRE_ACCESS_R"], CFG["RF5_CBORE_R"]
RF5_SLEEVE_R, RF5_SLEEVE_BORE_R = CFG["RF5_SLEEVE_R"], CFG["RF5_SLEEVE_BORE_R"]
RF5_CLAMP_R = RF_ROLL_HUB_R          # inner clamp disc on the horn / idler face (0.5 mm) and the rear outer head-seat pad
RF5_SEAT_R = RF_ROLL_HUB_R           # (0.35 mm): run out to the arm hub's edge (at r 12.1 they left 0.3 mm rims)
RF5_RUN_FIT = CFG["RF5_RUN_FIT"]
RF5_REAR_CHAMFER_YZ = list(CFG["RF5_REAR_CHAMFER_YZ"])
RF5_ARM_CORNER_CHAMFER, RF5_ARM_GUSSET = CFG["RF5_ARM_CORNER_CHAMFER"], CFG["RF5_ARM_GUSSET"]
RF5_STUB_CLEAR = CFG["RF5_STUB_CLEAR"]
RF5_TEAR_TOP, RF5_PRINT_UP = CFG["RF5_TEAR_TOP"], CFG["RF5_PRINT_UP"]
RF_EDGE_ROUND = CFG["RF_EDGE_ROUND"]   # (convex, concave) 3D edge radii of both connectors
# Construction internals (owner rule 2026-11-24: one CAD operation's values stay in code)
RF_R2_AX = 64.0                      # the roll axis' x in this builder's old r2 frame (rf_rot turns the old cradle data)
RF_RIB_LIFT = 0.5                    # rib bottom this far above the plate's lower edge (flush, the edge bevel met the rib
                                     # ends in 0.07 mm2 faces and 0.09-0.21 mm edges)
RF_NECK_FILLET_ALLOW = 0.5           # the arms' r 5 inner fillet (hub -> neck) reaches below the neck's lower edge z RF_AZ + 2
RF_KEY_RELIEF_UP_REAR = True         # rear key pocket: reliefs up the side walls (T-bone); the corner-centred relief came
                                     # 0.89 mm from the rear lower case-ear sleeve bores below it
RF5_HUB_FLAT_FILLET = 1.5            # inside corner of the front hub flat at the neck's inboard edge (the flat cut it sharp,
                                     # FEM peak 81-98 MPa there)
RF5_REAR_RELIEF_DEG, RF5_REAR_RELIEF_W = 35.0, 0.8   # counter-chamfer behind the rear arm's inner face (rf5_rear_relief):
                                     # the rear chamfer met the inner face in a 57 deg knife edge; screened 2026-11-22
                                     # (w 0.6..1.5, 30..55 deg), other values left untriangulated patches, slits or slivers
RF5_GUSSET_ENDS_R = [1.5, 2.0]       # 2D fillet radii at the gusset's foot (convex) and at the plate face (concave): a
                                     # separate prism left a corner patch OCC could not triangulate
RF5_SLOT_FLARE = 0.6                 # lead-in of the rear stub slot at the arm's lower edge, per side
RF_BORE_MIN_SPAN_DEG = 150.0         # rf_round_free_edges' report: a hole face spans at least this (bores >= 180, teardrops
                                     # 270); the 90 deg quarter cylinders of rounds and 2D profile fillets (r 0.15-5) are not holes
RF_POST_CAP_BED_GAP = 0.3            # the shell posts' tip-wall cap (rf_post_body) ends this far under the bed plane: on the bed
                                     # it would be a 2.6 x 1.6 mm island with an unchamfered edge on the mating tip face


def rf5_screws() -> dict:
    """The Stage 5 screws (right leg) at their defined holes: per group the chosen standard length, the stack that gives the
    reference engagement, and per hole the opening, axis, clamp point (= opening, the face the part rests on) and head seat
    (opening + stack along the axis)."""
    import sys
    sp_dir = str(ROOT / "robot/body/fastening")
    if sp_dir not in sys.path:
        sys.path.insert(0, sp_dir)
    import screw_plan as SP
    st = SP.standards()
    conn = SP.connectors()["hip_pitch_to_roll_roll_flip"]["groups"]
    out = {}
    for g, holes in rf_defined_holes_cached("hip_pitch_to_roll_roll_flip").items():
        L = RF5_SCREW_L[g]
        head = conn[g].get("head", "ISO 7380-1")
        rows = []
        for h in holes:
            stack = L - st["point_mm"] - h["reference_engagement_mm"]
            o, ax = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
            rows.append(dict(hole_id=h["hole_id"], opening=o, axis_out=ax, depth_mm=h["depth_mm"], thread=h["thread"],
                             reference_engagement_mm=h["reference_engagement_mm"], stack_mm=round(stack, 3),
                             tip_margin_mm=round(h["depth_mm"] - h["reference_engagement_mm"], 3), seat=o + ax * stack))
        out[g] = dict(length_mm=L, head=head, holes=rows)
    return out


def rf_teardrop(p0, p1, r: float, up, top: float | None = None) -> Solid:
    """Horizontal bore of radius r from p0 to p1 with a flat-topped teardrop roof toward `up` (print direction, a unit axis
    vector perpendicular to the bore): 45 deg flanks tangent to the circle, flat roof r + RF5_TEAR_TOP from the axis, so the
    sleeve still seats on the circle below the two tangent points (270 deg)."""
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.asarray(up, float); u = u - d * float(u @ d); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    h = r + (RF5_TEAR_TOP if top is None else top)   # roof height; flank half-width there: r * sqrt(2) - h
    w = r * math.sqrt(2.0) - h
    k = r / math.sqrt(2.0)
    q = [(0.0, 0.0), (k, k), (w, h), (-w, h), (-k, k)]          # (along v, along u) in the bore's end plane
    pts = [a + v * s + u * t for s, t in q]
    edges = [Edge.make_line(tuple(map(float, pts[i])), tuple(map(float, pts[(i + 1) % len(pts)]))) for i in range(len(pts))]
    roof = Solid.extrude(Face(Wire(edges)), Vector(*map(float, b - a)))
    return largest_solid(fuse_all([occ_cyl(tuple(a), tuple(b), r), roof]))


def rf5_arm_bore(p0, p1) -> Solid:
    """Horn / idler sleeve bore of a Stage 5 arm (along y): a teardrop toward the print direction, except where that roof
    would point at the arm's centre hole (the bore at x RF_AX + 7: its roof left a 0.75 mm web), there a plain bore."""
    roof_to_centre = float(np.dot(np.array(RF5_PRINT_UP, float), np.array([RF_AX - p0[0], 0.0, RF_AZ - p0[2]]))) > 1.0
    return occ_cyl(tuple(p0), tuple(p1), RF5_SLEEVE_R) if roof_to_centre else rf_teardrop(p0, p1, RF5_SLEEVE_R, RF5_PRINT_UP)


def rf5_hub_flat(y0: float, y1: float) -> Solid:
    """Front arm hub flat (RF_FRONT_HUB_TOP, yaw-link column at hip pitch -90): x 50 .. 60.5 above the flat, its corner at
    the neck's inboard edge rounded RF5_HUB_FLAT_FILLET (a fillet left on the part)."""
    f = fillet_2d_face(Polygon((50.0, RF_FRONT_HUB_TOP), (60.5, RF_FRONT_HUB_TOP), (60.5, RF_AZ + 20.0), (50.0, RF_AZ + 20.0),
                               align=None).faces()[0], RF5_HUB_FLAT_FILLET,
                       skip_xy=[(50.0, RF_FRONT_HUB_TOP), (60.5, RF_AZ + 20.0), (50.0, RF_AZ + 20.0)])
    return extrude_xy_to_y(f, y0, y1)


def rf_rot(x_r2: float, z: float) -> tuple[float, float]:
    """Old (r2 frame, case horizontal) x, z -> current frame x, z of the case turned RF_TURN_DEG about its shaft."""
    dx, dz = x_r2 - RF_R2_AX, z - RF_AZ
    a = math.radians(RF_TURN_DEG)
    return (RF_AX + math.cos(a) * dx + math.sin(a) * dz, RF_AZ - math.sin(a) * dx + math.cos(a) * dz)


def rf_rot_box(x0, x1, y0, y1, z0, z1) -> Solid:
    pts = [rf_rot(x, z) for x in (x0, x1) for z in (z0, z1)]
    xs, zs = [p[0] for p in pts], [p[1] for p in pts]
    return occ_box(min(xs), max(xs), y0, y1, min(zs), max(zs))


def rf_current_step(name: str) -> Solid:
    """A part of the current assembly (shell-pass manifest) as its native B-rep, placed in the current frame."""
    import json
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from infra.storage.blob_store import ensure
    from build123d import import_step, Location
    p = {q["name"]: q for q in json.loads(RF_SHELL_PASS.read_text())["parts"]}[name]
    path = p.get("native_step") or p.get("native_step_unmodified")
    sh = import_step(str(ensure(ROOT / path)))
    off = p.get("native_step_offset_mm") or [0.0, 0.0, 0.0]
    return largest_solid(sh.moved(Location(tuple(float(v) for v in off))))


# The hip-roll servo is the Feetech STS3250 bought for it (owner M-9rs2qt: hip roll = strong tier; M-92z2jd: bought parts use
# the STEPs of the actuators bought), its own STEP members: case (all case solids: exterior and case screws), horn, output
# shaft (less the horn: the STEP models the horn's spline on the shaft as an 8.2 mm3 overlap) and idler. They are placed with
# the transform registered on the shell-pass rows (the ST3215 vendor STEP the body was built on, same case frame and hole
# pattern, fit rms 0.04 mm; robot/body/fastening/interfaces.py), the case turned RF_TURN_DEG about the roll axis with the
# thigh, horn and idler turned about the output axis to their registered holes. The left servo is the same part, not a
# mirror: x-mirrored placement composed with the STEP's own z mirror (the case is symmetric about its z = 0 plane, the
# registration of the left row finds that proper transform at rms 0.06 mm), so its holes swap .1 <-> .2, .3 <-> .4.
RF_STS_KEY = "STS3250"                                   # standard-parts.json motors key (step, members, holes)
RF_SERVO_REF = {"case": "R_roll_servo_case_reference", "horn": "R_roll_upper_horn_reference",   # construction (names): the
                "idler": "R_roll_passive_idler_reference"}                                       # shell-pass rows registered
RF_SERVO_MEMBERS = ("case", "horn", "shaft", "idler")
RF_SERVO_LINK = {"case": "roll_link", "horn": "pitch_link", "shaft": "pitch_link", "idler": "pitch_link"}
_RF_SERVO = {}


def rf_servo_name(side: str, member: str) -> str:
    return f"{side}_roll_{RF_STS_KEY}_{member}"


def _rf_sts_defs() -> dict:
    import json
    return json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"][RF_STS_KEY]


def _rf_axis_rot(o, a, deg: float) -> np.ndarray:
    """4x4 rotation by deg about the line through o along a."""
    a = np.asarray(a, float) / np.linalg.norm(a); t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(o, float) - R @ np.asarray(o, float)
    return M


def rf_servo_transforms() -> dict:
    """{(side, member): 4x4} STEP-frame -> body-frame placement at standing of each STS3250 member (side "R" / "L")."""
    if _RF_SERVO:
        return _RF_SERVO
    import json
    import sys
    for d in (ROOT / "robot/body/fastening", ROOT / "robot/body"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import interfaces as I
    from checks import bodylib as BL
    man = json.loads(RF_SHELL_PASS.read_text())
    need = set(RF_SERVO_REF.values())
    sub = dict(man, parts=[p for p in man["parts"] if p["name"] in need or p.get("motor")])
    reg = {}
    for r in I.instances(BL.Body(sub), sub)["instances"]:
        if r["part"] in need:
            T = np.array(r["transform"], float); U, _, Vt = np.linalg.svd(T[:3, :3]); T[:3, :3] = U @ Vt
            reg[next(m for m, n in RF_SERVO_REF.items() if n == r["part"])] = T
    # the case on the body's grid: the registration carries 2 um / 0.006 deg of fit noise (t 30.5029, -2.3982, 190.0019), which
    # put the ear faces 0.002 mm off the plates' design faces (-8.8 / 23.2: a 0.025 mm3 sleeve overlap, a 0.001 mm gap)
    Tc = reg["case"].copy()
    if np.abs(Tc[:3, :3] - np.round(Tc[:3, :3])).max() < 1e-3:
        Tc[:3, :3] = np.round(Tc[:3, :3])
    Tc[:3, 3] = np.round(Tc[:3, 3], 2)
    reg["case"] = Tc
    defs = _rf_sts_defs()
    o_c, a_c = (np.array(v, float) for v in defs["output_axis"])
    out = {("R", "case"): _rf_axis_rot((RF_AX, 0.0, RF_AZ), (0.0, 1.0, 0.0), RF_TURN_DEG) @ Tc, ("R", "shaft"): Tc}
    for mem in ("horn", "idler"):
        hs = [np.array(h["opening_mm"], float) for h in defs["mount_holes"] if h["member"] == mem and not h.get("centre")]
        want = [reg[mem][:3, :3] @ h + reg[mem][:3, 3] for h in hs]
        best = None
        for th in np.arange(0.0, 360.0, 0.05):     # the member on the case transform, turned about the output axis until each
            Tm = Tc @ _rf_axis_rot(o_c, a_c, th)    # hole is where the registered member has the same hole (labels kept)
            e = sum(float(np.linalg.norm(Tm[:3, :3] @ h + Tm[:3, 3] - w)) for h, w in zip(hs, want))
            if best is None or e < best[0] - 1e-9:
                best = (e, Tm, th)
        Tm = Tc @ _rf_axis_rot(o_c, a_c, round(best[2] / 90.0) * 90.0) if abs(best[2] - round(best[2] / 90.0) * 90.0) < 0.5 else best[1]
        best = (best[0], Tm)       # a quarter turn of the case when it is one within the fit noise (exact faces and holes)
        out[("R", mem)] = best[1]
    Mx, Mz = np.diag([-1.0, 1.0, 1.0, 1.0]), np.diag([1.0, 1.0, -1.0, 1.0])
    for m in RF_SERVO_MEMBERS:
        out[("L", m)] = Mx @ out[("R", m)] @ Mz
    _RF_SERVO.update(out)
    return _RF_SERVO


def _rf_placed(sol: Solid, T) -> Solid:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    tr = gp_Trsf()
    tr.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    return Solid(BRepBuilderAPI_Transform(sol.wrapped, tr, True).Shape())


def rf_servo_solids(side: str = "R") -> dict:
    """{member: [solids]} of the placed STS3250 (rf_servo_transforms); the shaft less the placed horn."""
    key = ("solids", side)
    if key in _RF_SERVO:
        return _RF_SERVO[key]
    from build123d import import_step
    defs = _rf_sts_defs()
    sol = import_step(str(ROOT / defs["step"])).solids()
    T = rf_servo_transforms()
    members = {"horn": defs["members"]["horn"], "idler": defs["members"]["idler"], "shaft": defs["members"]["shaft"][:1]}
    members["case"] = [i for i in range(len(sol)) if not any(i in v for v in defs["members"].values())]
    out = {m: [_rf_placed(sol[i], T[(side, m)]) for i in members[m]] for m in RF_SERVO_MEMBERS}
    out["shaft"] = [largest_solid(cut_all(out["shaft"][0], out["horn"]))]
    out["_solid_index"] = members
    _RF_SERVO[key] = out
    return out


def rf_servo_face_y(member: str) -> float:
    """y of the right servo's horn / idler hole openings (its mating face) in the body frame."""
    T = rf_servo_transforms()[("R", member)]
    return float(np.mean([(T[:3, :3] @ np.array(h["opening_mm"], float) + T[:3, 3])[1]
                          for h in _rf_sts_defs()["mount_holes"] if h["member"] == member and not h.get("centre")]))


def rf_case_turned() -> Shape:
    """The right STS3250 roll case (all its solids) as it hangs in the thigh, turned RF_TURN_DEG about the roll axis."""
    return Compound(children=rf_servo_solids("R")["case"])


def rf_ear_boss_outline(case: Shape, y_root: float) -> Face:
    """Outer outline (x, z) of the case's ear boss at its root (just outside the ear face y_root), as a face in the plane
    y = y_root. The bosses are drafted, so the root is the largest section."""
    sl = occ_common(case, occ_box(30.0, 80.0, y_root - 0.01, y_root + 0.01, 140.0, 184.0))   # below the shaft stub
    fs = [f for f in sl.faces() if abs(f.normal_at(f.center()).Y) > 0.99 and abs(f.center().Y - (y_root - 0.01)) < 1e-3]
    big = max(fs, key=lambda f: f.area)
    return Face(big.outer_wire())


def rf_key_pocket(case: Shape, y_root: float, y_in: float, y_floor: float, grow: float | None = None,
                  relief_up: bool = False) -> Solid:
    """Pocket for an ear boss: the bounding rectangle (x, z) of its root outline grown by RF_KEY_CLEAR per side (or by
    `grow`, negative = inside; a lightening window, corners rounded 2.0), square with dog-bone reliefs RF_KEY_RELIEF_R at
    the lower corners (the flat sides key, the corners stay clear), from y_in (inside the case envelope) to y_floor, open
    upward. A box, not the outline offset: the offset outline's edges make the part unmeshable for gmsh. relief_up: each
    relief is centred RF_KEY_RELIEF_R above its corner (the corner on the circle, the floor runs into it tangentially), so
    it cuts into the side wall only and not below the floor."""
    # bounding box over sections from the root out to past the boss tip: the root is not the largest section everywhere (the
    # boss's lower face reaches 0.57 / 0.50 mm lower 0.0-0.8 mm out from the root: an exact 0.05 + 0.07 mm3 overlap with the
    # pocket's lower wall, front and rear)
    out = 1.0 if y_floor > y_root else -1.0
    bbs = []
    for t in np.concatenate([[-0.04, -0.02], np.linspace(0.0, 1.5, 16)]):   # from 0.01 mm off the ear face (the root fillet)
        try:
            bbs.append(rf_ear_boss_outline(case, y_root + out * t).bounding_box())
        except ValueError:          # past the boss tip: no section
            break
    b = type("BB", (), {})()
    b.min = Vector(min(q.min.X for q in bbs), 0.0, min(q.min.Z for q in bbs))
    b.max = Vector(max(q.max.X for q in bbs), 0.0, max(q.max.Z for q in bbs))
    g = RF_KEY_CLEAR if grow is None else grow
    x0, x1, z0, z1 = b.min.X - g, b.max.X + g, b.min.Z - g, b.max.Z + g
    if grow is not None:     # a lightening window: stays 3 mm under the plates' upper edge (the hub keep-out arc)
        z1 = min(z1, RF_AZ - (RF_ROLL_HUB_R + RF_YELLOW_MARGIN) - 3.0)
    else:                    # the key pocket runs out through the plate's upper edge: the cage rises onto the hanging
        z1 = RF_AZ           # case from below (+z), so the bosses must pass up the pockets (a closed top blocked it)
    ya, yb = min(y_in, y_floor), max(y_in, y_floor)
    if grow is not None:
        f = Pos(0.5 * (x0 + x1), 0.5 * (z0 + z1)) * RectangleRounded(x1 - x0, z1 - z0, 2.0)
        return extrude_xy_to_y(f.faces()[0], ya, yb)
    # key pocket: square corners with dog-bone reliefs at the two lower ones. The bosses' lower corners are sharp at their
    # tips and r < 1 at the root, so the old r 1.0 pocket corners cut into them (exact OCC common 0.05 + 0.07 mm3, front / rear)
    # a relief that would reach within 0.15 mm of (or past) the inboard wall's face (the case-envelope cut, x_env): the pocket
    # side runs out to that face instead (coplanar, no relief there): the STS3250's wider rear boss put the relief 0.014 mm
    # past it (a 0.002 mm2 face and a 0.22 mm micro-edge)
    x_env = rf_rot(75.0, 175.0)[0]
    xs = [x0, x1]
    if x0 - RF_KEY_RELIEF_R < x_env + 0.15:
        x0, xs = x_env, [x1]
    box = occ_box(x0, x1, ya, yb, z0, z1)
    zc = z0 + (RF_KEY_RELIEF_R if relief_up else 0.0)
    return largest_solid(fuse_all([box] + [occ_cyl((xc, ya, zc), (xc, yb, zc), RF_KEY_RELIEF_R) for xc in xs]))


def rf_yellow_keepout_xz() -> Face:
    """(x, z) region the plates stay out of: the Stage 5 arms (hub r RF_ROLL_HUB_R about the roll axis, neck from z
    RF_AZ + 2 up between x 60.5 and RF_PLATE_X[1]) swept over RF_ROLL_SWEEP, grown by RF_YELLOW_MARGIN. In the thigh frame
    the arms turn by -roll; at roll RF_ROLL_SWEEP[0] the neck's outboard face (x RF_PLATE_X[1]) and lower edge (z RF_AZ + 2)
    are lowest. The union over the sweep lies in the hub disk plus the 90 deg wedge above the point where those two
    faces meet at that roll (both faces offset by the margin)."""
    m = RF_YELLOW_MARGIN
    th = math.radians(-RF_ROLL_SWEEP[0])
    nb = (math.sin(th), math.cos(th))           # lower edge normal (into the neck) at the extreme roll
    no = (math.cos(th), -math.sin(th))          # outboard face normal (out of the neck)
    db, do = 2.0 - RF_NECK_FILLET_ALLOW - m, (RF_PLATE_X[1] - RF_AX) + m
    vx, vz = RF_AX + db * nb[0] + do * no[0], RF_AZ + db * nb[1] + do * no[1]
    L = 80.0
    wedge = Polygon((vx, vz), (vx + L * nb[0], vz + L * nb[1]), (vx + L * (nb[0] - no[0]), vz + L * (nb[1] - no[1])),
                    (vx - L * no[0], vz - L * no[1]), align=None)
    return (wedge + Pos(RF_AX, RF_AZ) * Circle(RF_ROLL_HUB_R + m)).clean().faces()[0]


def rf_post_nut_face(tip: float, nut: float) -> float:
    """y of the tip-side face of a shell post's nut pocket (the face the nut bears on under pull-off)."""
    return nut + (0.10 + RF_NUT_POCKET_H) * (-1.0 if nut > tip else 1.0)


def rf_sleeve(p0, p1) -> Solid:
    """Steel sleeve dia 2 * RF_SLEEVE_R, bore 2 * RF_SLEEVE_BORE_R, from p0 to p1 (flush with both faces)."""
    import numpy as _np
    a, b = _np.array(p0, float), _np.array(p1, float)
    d = (b - a) / _np.linalg.norm(b - a)
    return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), RF_SLEEVE_R),
                                 [occ_cyl(tuple(a - 0.5 * d), tuple(b + 0.5 * d), RF_SLEEVE_BORE_R)]))


def rf_post_nut_pocket(px: float, pz: float, y_a: float, y_b: float) -> Solid:
    """Captive M3 nut pocket of a shell post (common.make_captive_nut_pocket's U-slot, open +z, along y), with the slot's
    lower corners at (+-3.38, -0.9) instead of (+-3.38, -1.6): those corners came within 1.06 mm of the post's r 4.8 skin
    (walls check, under two lines of the 0.6 nozzle); now >= 1.3 mm, the ISO 4032 nut still clears every pocket face by 0.2.
    It runs from the tip wall's nut face y_a to the rib face y_b (2.82 mm, the nut floats 0.42 and is pulled onto the tip
    wall): a 2.60 pocket left a 0.22 mm strip of post before the rib whose notch floor cut the screw bore in 0.06 mm wedges."""
    cx, cz = float(px), float(pz)
    pts = [(3.38, 8.5), (-3.38, 8.5), (-3.38, -0.9), (-1.69, -2.95), (1.69, -2.95), (3.38, -0.9)]
    f = fillet_2d_face(Polygon(*[(cx + u, cz + v) for u, v in pts], align=None).faces()[0], 0.45,
                       skip_xy=[(cx + 3.38, cz + 8.5), (cx - 3.38, cz + 8.5)])
    return extrude_xy_to_y(f, min(y_a, y_b), max(y_a, y_b))


def rf_post_body(px: float, pz: float, y_a: float, y_b: float, y_wall: tuple[float, float]) -> Solid:
    """Shell post (RF_POST_R about (px, pz), along y from y_a to y_b) with a teardrop cap on its tip wall (y_wall: the span
    from the tip face to the nut face): 45 deg flanks tangent to the post and a flat RF_POST_CAP_BED_GAP under the bed
    plane RF_PLATE_TOP (print up -z, so the cap is the tip wall's underside in print). The round crest stood 0.7 mm under
    the bed and printed as one 1.2 mm wide layer (small_features: under two lines of the 0.62 mm line); the cap's flat is
    3.2 mm wide. It also closes the top of the dia 10 press annulus on the nut face (the post r 4.8 left it 10 % open), and
    stays 0.9 mm and more from the thigh shells' bosses. The rest of the post (notch span, rib, plate) keeps the round."""
    r, k = RF_POST_R, RF_POST_R / math.sqrt(2.0)
    h = RF_PLATE_TOP - RF_POST_CAP_BED_GAP - pz
    w = r * math.sqrt(2.0) - h
    assert w > 0.62, "post cap: flat narrower than one line"
    cap = poly_prism_y([(px - k, pz + k), (px + k, pz + k), (px + w, pz + h), (px - w, pz + h)], *y_wall)
    return largest_solid(fuse_all([occ_cyl((px, y_a, pz), (px, y_b, pz), r), cap]))


def rf_post_sleeve(p0, p1) -> Solid:
    """Steel sleeve dia 2 * RF5_SLEEVE_R, bore 2 * RF5_SLEEVE_BORE_R (the M3 sleeve) in a shell post's tip wall, p0 -> p1."""
    import numpy as _np
    a, b = _np.array(p0, float), _np.array(p1, float)
    d = (b - a) / _np.linalg.norm(b - a)
    return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), RF5_SLEEVE_R),
                                 [occ_cyl(tuple(a - 0.5 * d), tuple(b + 0.5 * d), RF5_SLEEVE_BORE_R)]))


def rf_cheek_face(y0: float, y1: float, z0: float, z1: float, wide=None) -> Face:
    """(y, z) profile of a knee cheek: rear-lower corner chamfered RF_SHIN_CHAMFER (shin swept to knee 110), lower corners
    rounded, top corners left sharp (they join the parts above). wide = (y0w, y1w, z_w): wider from z_w up."""
    c = RF_SHIN_CHAMFER
    if wide is None:
        pts = [(y0, z0), (y1 - c, z0), (y1, z0 + c), (y1, z1), (y0, z1)]
        skip = [(y1, z1), (y0, z1)]
    else:
        y0w, y1w, zw = wide
        pts = [(y0, z0), (y1 - c, z0), (y1, z0 + c), (y1, zw), (y1w, zw + 3.0), (y1w, z1), (y0w, z1), (y0w, zw + 3.0), (y0, zw)]
        skip = [(y1w, z1), (y0w, z1)]
    return fillet_2d_face(Polygon(*pts, align=None).faces()[0], 2.0, skip_xy=skip)


def rf_defined_holes(connector: str = "thigh_roll_flip") -> dict:
    """The screw groups of one connector of robot/body/fastening/connector_screws.json (thigh_roll_flip = Stage 4,
    hip_pitch_to_roll_roll_flip = Stage 5) with their defined holes (official standard-part definitions,
    robot/actuators/interfaces/standard-parts.json) on the right leg: the roll servo's from its placed STS3250 members
    (rf_servo_transforms: the case turned with the thigh, horn and idler where they are), the others registered on the
    shell-pass instances (robot/body/fastening/interfaces.py). {group: [hole]}, each hole with opening / axis_out (body
    frame, mm), depth, thread, reference engagement."""
    import json
    import sys
    for d in (ROOT / "robot/body/fastening", ROOT / "robot/body"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as BL
    conn = SP.connectors()[connector]["groups"]
    servo = {rf_servo_name("R", m): m for m in RF_SERVO_MEMBERS}
    need = {g["standard_part"].replace("{S}", "R_") for g in conn.values()} - set(servo)
    iface = None
    if need:
        man = json.loads(RF_SHELL_PASS.read_text())
        sub = dict(man, parts=[p for p in man["parts"] if p["name"] in need or p.get("motor")])
        iface = I.instances(BL.Body(sub), sub)
    defs = _rf_sts_defs()
    out = {}
    for gname, g in conn.items():
        sp = g["standard_part"].replace("{S}", "R_")
        rows = []
        if sp in servo:
            T = rf_servo_transforms()[("R", servo[sp])]
            by = {h["hole_id"]: h for h in defs["mount_holes"]}
            for lab in g["holes"]:
                h = by[lab]
                ax = T[:3, :3] @ np.array(h["axis_out"], float)
                rows.append(dict(hole_id=lab, opening=T[:3, :3] @ np.array(h["opening_mm"], float) + T[:3, 3],
                                 axis_out=ax / np.linalg.norm(ax), depth_mm=h["modelled_depth_mm"], thread=h["thread"],
                                 reference_engagement_mm=h["reference_engagement_mm"]))
        else:
            for h in SP.hole_positions(iface, sp, g["holes"]):
                ax = np.asarray(h["axis_out"], float)
                rows.append(dict(hole_id=h["label"], opening=np.asarray(h["opening"], float), axis_out=ax / np.linalg.norm(ax),
                                 depth_mm=h["depth_mm"], thread=h["thread"], reference_engagement_mm=h["reference_engagement_mm"]))
        out[gname] = rows
    return out


def _thigh_shell():
    """robot/body/leg/thigh_shell.py (its SURF skin), imported late: it imports this builder."""
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import thigh_shell
    return thigh_shell


def rf_shell_xmax(y: float, z: float, r: float) -> float:
    """Largest x (lateral, right leg) at (y, z) whose disc of radius r stays inside the committed shell's outer skin.
    The spline skin alone (lower=False): the lower section (thigh_shell LOW_*, 2026-11-23) flares the sides out to the
    shin covers below the widest ring, so it lies outside the spline at the knee screws; the head seats and the lateral
    cheek band stay where the approved spline put them (lateral seat x 74.41), the shell simply stands further off."""
    T = _thigh_shell()
    ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    lo, hi = 50.0, 100.0
    for _ in range(36):
        x = 0.5 * (lo + hi)
        Q = np.c_[x + r * np.cos(ang), y + r * np.sin(ang), np.full(len(ang), z)]
        lo, hi = (x, hi) if T.level(T.surface(Q[:, 2], lower=False), Q).max() <= 1.0 else (lo, x)
    return lo


def rf_lat_seat_x() -> float:
    """Head seat (x) of the lateral knee screws: the head top (RF_LAT_HEAD_K above the seat) stays RF_SHELL_CLEAR inside
    the shell's inner wall over the whole head disc (dia 3.5), for both screws (one seat plane, one screw length)."""
    T = _thigh_shell()
    r = T.WALL + RF_SHELL_CLEAR
    xs = []
    for g, holes in rf_defined_holes_cached().items():
        if g != "knee_case_lateral":
            continue
        for h in holes:
            _, y, z = h["opening"]
            xs += [rf_shell_xmax(y + 1.75 * math.cos(t), z + 1.75 * math.sin(t), r) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    return round(min(xs) - RF_LAT_HEAD_K, 3)


def rf_med_seat_x() -> float:
    """Head seat (x) of the medial knee screws: the mirror of rf_lat_seat_x() about the knee case's mid-plane (midway
    between the medial and lateral hole openings), so both wings clamp the same stack and take the same screw."""
    H = rf_defined_holes_cached()
    xm = float(np.mean([h["opening"][0] for h in H["knee_case"]]))
    xl = float(np.mean([h["opening"][0] for h in H["knee_case_lateral"]]))
    return round(xm - (rf_lat_seat_x() - xl), 3)


def rf_lat_cheek_section_xz() -> list[tuple[float, float]]:
    """XZ outline (x lateral, z up) of the region the lateral cheek and the bridge may fill (RF_LAT_BAND): seat plane, 45 deg
    chamfer out, band face, 45 deg chamfer in to the outboard wall face at the bridge top; everything inboard of x 60 kept."""
    xf = rf_lat_seat_x()
    zc, c = RF_LAT_BAND
    xw = RF_OUT_WALL_X[1]
    zu = RF_BRIDGE_Z1 - (xf + c - xw)
    assert zu > zc + c + 1.0, "lateral cheek band: the two chamfers meet"
    return [(60.0, 120.0), (xf, 120.0), (xf, zc), (xf + c, zc + c), (xf + c, zu), (xw, RF_BRIDGE_Z1), (xw, 175.0), (60.0, 175.0)]


def rf_lat_cheek_envelope_margin() -> dict:
    """Smallest distance (mm, along x) from the lateral cheek's section corners to the shell envelope (skin - WALL -
    RF_SHELL_CLEAR) over the cheek's y span, and where; > 0 = inside."""
    T = _thigh_shell()
    r = T.WALL + RF_SHELL_CLEAR
    sec = rf_lat_cheek_section_xz()[1:6]
    worst = (1e9, None)
    for (xa, za), (xb, zb) in zip(sec[:-1], sec[1:]):
        for s in np.linspace(0.0, 1.0, 6):
            x, z = xa + s * (xb - xa), max(RF_CHEEK_Z0, za + s * (zb - za))
            for y in np.linspace(RF_CHEEK_Y[0], RF_CHEEK_Y[1], 8):
                m = rf_shell_xmax(float(y), float(z), r) - x
                if m < worst[0]:
                    worst = (m, [round(x, 2), round(float(y), 2), round(z, 2)])
    return {"min_mm": round(float(worst[0]), 3), "at_mm": worst[1]}


def rf_defined_holes_cached(connector: str = "thigh_roll_flip") -> dict:
    if connector not in _RF_HOLES:
        _RF_HOLES[connector] = rf_defined_holes(connector)
    return _RF_HOLES[connector]


_RF_HOLES = {}
RF_SHARP_EDGES_KEPT = {}   # rf_round_free_edges: the last part's edges left sharp, by why
_RF_BUILT = {}       # the right Stage 4 / 5 of this run (solid, sleeves), mirrored for the left


def rf_screws() -> list[dict]:
    """Every Stage 4 screw (right leg), at its defined hole (rf_defined_holes): the sleeve spans the part's thickness
    along the hole axis, from the clamping face (the case face) to the outer face where the head seats. The screw itself
    (thread, standard length) is generated by robot/body/fastening/screw_plan.py when the manifest is built."""
    faces = {"A13_roll_case_front": (RF_Y_F_IN, RF_Y_F_OUT - RF_RIB_F), "A13_roll_case_rear": (RF_Y_R_IN, RF_Y_R_OUT + RF_RIB),
             "knee_case": (RF_KNEE_FACE_X, rf_med_seat_x()), "knee_case_lateral": (RF_KNEE_LAT_FACE_X, rf_lat_seat_x())}
    rows = []
    for g, holes in rf_defined_holes_cached().items():
        f_in, f_out = faces[g]
        for h in holes:
            o, ax = h["opening"], h["axis_out"]
            k = int(np.argmax(np.abs(ax)))
            p_in, p_out = o.copy(), o.copy()
            p_in[k], p_out[k] = f_in, f_out
            rows.append(dict(group=g, hole_id=h["hole_id"], opening=np.round(o, 3).tolist(), axis_out=np.round(ax, 4).tolist(),
                             depth_mm=h["depth_mm"], thread=h["thread"], reference_engagement_mm=h["reference_engagement_mm"],
                             mate="roll_case" if g.startswith("A13") else "knee_ST3025_case",
                             head=np.round(p_out, 3).tolist(), sleeve=[np.round(p_out, 3).tolist(), np.round(p_in, 3).tolist()],
                             stack_from_opening_mm=round(float(abs(p_out[k] - o[k])), 3)))
    return rows


def rf_bolts_used() -> dict:
    """(x, z) of the roll-case ear screws in use (defined holes), per face."""
    r = rf_screws()
    return {"front": [(s["opening"][0], s["opening"][2]) for s in r if s["group"] == "A13_roll_case_front"],
            "rear": [(s["opening"][0], s["opening"][2]) for s in r if s["group"] == "A13_roll_case_rear"]}


def rf_post_notch(px: float, pz: float, y_a: float, y_b: float) -> Solid:
    """Top of a shell post over its nut pocket's y span (y_a: the rib face, y_b: the pocket's far end): the insertion slot
    (half width 3.38) left 0.01 mm walls where it leaves the post cylinder (r 4.8) at the top; flat-cut down to where the
    walls beside the slot are two lines of the 0.6 nozzle, 1.24 mm (chord half width 4.62; 0.6 until 2026-11-22: under one
    line). The nut (top vertex 2.75 above the axis) stands above the cut in the U of the slot walls."""
    z_cut = pz + math.sqrt(RF_POST_R ** 2 - (3.38 + 1.24) ** 2)
    return occ_box(px - 6.0, px + 6.0, y_a, y_b, z_cut, pz + 10.0)


def rf_spot_face(x0: float, x1: float, y: float, z: float) -> Solid:
    """Knee-screw spot face (dia RF_SPOT_D, press-tip landing) from x0 to x1, cut back where it would break out of the
    cheek's lower edge and its near side edge (it reaches 0.5 mm past both and left 31.6 deg knife edges and 0.08 mm
    slivers): circle + the strip below its centre (one diameter wide) + the strip on the near-edge side up to its top, so
    the step meets both edges at 90 deg. The near side is the cheek edge closer to the screw (rear for y > the cheek's
    middle)."""
    r = RF_SPOT_D / 2
    cy0, cy1 = RF_CHEEK_Y
    sg = 1.0 if y > 0.5 * (cy0 + cy1) else -1.0
    far = 30.0 * sg
    return largest_solid(fuse_all([occ_cyl((x0, y, z), (x1, y, z), r),
                                   occ_box(x0, x1, y - sg * r, y + far, z - 30.0, z),
                                   occ_box(x0, x1, y, y + far, z - 30.0, z + r)]))


def build_stage4_thigh_roll_flip(side: str) -> tuple[Solid, list[Solid]]:
    """Stage 4 thigh for the hanging roll case, H-cage: plates on the roll case's ear faces (2 lower ear screws each),
    an outboard wall and a bridge to a lateral knee cheek, the medial knee cheek on the kept end block; 2 + 2 screws per
    actuator, every one with a sleeve."""
    if side == "L":
        r_res, r_slv = _RF_BUILT.get("stage4") or build_stage4_thigh_roll_flip("R")
        return mirror_x(r_res), [mirror_x(s) for s in r_slv]
    yf_in, yf_out = RF_Y_F_IN, RF_Y_F_OUT
    yr_in, yr_out = RF_Y_R_IN, RF_Y_R_OUT
    z0 = RF_PLATE_Z0
    xw0, xw1 = RF_OUT_WALL_X
    case = rf_case_turned()

    # 1. Front and rear plates on the case ear faces (XZ profile), upper edge cut back under the swept Stage 5 arms
    #    (rf_yellow_keepout_xz); the outward rib (below RF_RIB_TOP) is flush with the plate's lower edge.
    #    The outboard top corner stays square in XZ (the outboard wall ends flush with it; the 3D bevel rounds it).
    pl = Polygon((31.0, z0), (xw1, z0), (xw1, RF_PLATE_TOP), (31.0, RF_PLATE_TOP), align=None)
    pl_face = fillet_2d_face(max((pl - rf_yellow_keepout_xz()).clean().faces(), key=lambda f: f.area), 2.5,
                             skip_xy=[(xw1, RF_PLATE_TOP)])
    zr = z0 + RF_RIB_LIFT
    rib = Polygon((32.5, zr), (xw1 - 1.5, zr), (xw1 - 1.5, RF_RIB_TOP), (32.5, RF_RIB_TOP), align=None)
    rib_face = fillet_2d_face(rib.faces()[0], 2.5, skip_xy=[(32.5, zr), (xw1 - 1.5, zr)])
    plate_f = extrude_xy_to_y(pl_face, yf_out, yf_in)
    plate_r = extrude_xy_to_y(pl_face, yr_in, yr_out)
    rib_f = extrude_xy_to_y(rib_face, yf_out - RF_RIB_F, yf_out)
    rib_r = extrude_xy_to_y(rib_face, yr_out, yr_out + RF_RIB)

    # 2. Inboard wall (YZ profile) on the case's inboard end face (the old Stage 5 deck, turned): x 38.0..43.4
    w_face = Polygon((yf_in - 0.6, z0), (yr_in + 0.6, z0), (yr_in + 0.6, RF_OUT_WALL_TOP), (yf_in - 0.6, RF_OUT_WALL_TOP),
                     align=None).faces()[0]
    wy, wz0, wz1 = RF_IN_WINDOW
    w_face = (w_face - Pos(7.2, 0.5 * (wz0 + wz1)) * RectangleRounded(wy, wz1 - wz0, 3.5).faces()[0]).clean().faces()[0]
    wall = extrude_xy_to_x(w_face, RF_IN_WALL_X[0], rf_rot(75.0, 175.0)[0])   # ends on the case-envelope cut's face (x 43.45)

    body = fuse_all([plate_f, plate_r, rib_f, rib_r, wall])

    # 3. Cutters: case envelope between the ear faces, ear-boss pockets (the bosses key the roll torque: their root
    #    outline + RF_KEY_CLEAR), front window, horn / idler
    cutters = [
        rf_rot_box(27.0, 75.0, yf_in, yr_in, 175.0, 202.55),                      # case envelope between the ear faces
        rf_key_pocket(case, yf_in - 0.05, yf_in + 1.0, -10.0),                    # front boss (tip y -9.9)
        # front window (case screw): only without the floor windows, which open the same place (the two outlines 0.005 mm
        # apart left micro-edges and sliver faces)
        *([rf_rot_box(38.0, 46.5, yf_out - RF_RIB_F - 1.0, yf_in + 1.0, 185.0, 195.0)] if RF_FLOOR_WINDOW_INSET is None else []),
        rf_key_pocket(case, yr_in + 0.05, yr_in - 1.0, 25.5, relief_up=RF_KEY_RELIEF_UP_REAR),   # rear boss (tip y 25.1; rib kept closed)
        *([] if RF_FLOOR_WINDOW_INSET is None else            # lightening: windows through the pocket floors, inside the key walls
          [rf_key_pocket(case, yf_in - 0.05, yf_in + 1.0, yf_out - RF_RIB_F - 1.0, -RF_FLOOR_WINDOW_INSET),
           rf_key_pocket(case, yr_in + 0.05, yr_in - 1.0, yr_out + RF_RIB + 1.0, -RF_FLOOR_WINDOW_INSET)]),
        occ_cyl((RF_AX, yf_out - RF_RIB_F - 2.0, RF_AZ), (RF_AX, yr_out + RF_RIB + 2.0, RF_AZ), 10.15),  # horn / idler
    ]
    sleeves = []
    screws = rf_screws()
    # Sleeves run through the whole plate (rib included), flush with its outer face: the heated press tip lands on a flat
    # outer face with no counterbore (pressability rule, Idle M-evmrv6); screw heads seat on that face.
    for s in screws:
        if s["mate"] != "roll_case":
            continue
        (ax_, ay_, az_), (bx_, by_, bz_) = s["sleeve"]
        d = 1.0 if by_ > ay_ else -1.0
        cutters.append(rf_teardrop((ax_, ay_ - 1.5 * d, az_), (bx_, by_ + 1.0 * d, bz_), RF_SLEEVE_R, RF_PRINT_UP, top=RF_EAR_TEAR_TOP))
        sleeves.append(rf_sleeve(s["sleeve"][0], s["sleeve"][1]))
    new_sol = largest_solid(cut_all(body, cutters))

    # 4. Outboard wall on the case's outboard end face (x RF_CASE_END_X) and the bridge over the knee case top to the
    #    lateral cheek; fused after the case-envelope cutter (which reaches x 71)
    o_face = Polygon((yf_in - 0.6, z0), (yr_in + 0.6, z0), (yr_in + 0.6, RF_OUT_WALL_TOP), (yf_in - 0.6, RF_OUT_WALL_TOP),
                     align=None).faces()[0]
    o_face = (o_face - Pos(7.2, RF_BRIDGE_Z1 + 1.0 + RF_OUT_WINDOW[1] / 2) * RectangleRounded(*RF_OUT_WINDOW, 3.5).faces()[0]).clean().faces()[0]
    cy0, cy1 = RF_CHEEK_Y
    late = [extrude_xy_to_x(o_face, xw0, xw1),
            # the bridge is 1.0 mm narrower than the cheek and ends inside it (no coplanar side / end faces to fillet; 0.5 left
            # 0.1 mm edges against the cheek's 0.4 bevel)
            extrude_xy_to_x(Polygon((cy0 + 1.0, z0), (cy1 - 1.0, z0), (cy1 - 1.0, RF_BRIDGE_Z1), (cy0 + 1.0, RF_BRIDGE_Z1),
                                    align=None).faces()[0], xw0, RF_KNEE_LAT_FACE_X + 2.15),
            # lateral knee cheek on the case's lateral face, hung from the bridge
            extrude_xy_to_x(rf_cheek_face(cy0, cy1, RF_CHEEK_Z0, RF_BRIDGE_Z1), RF_KNEE_LAT_FACE_X, RF_LAT_CHEEK_X1)]
    # bridge + cheek cut to the flat section (RF_LAT_BAND) as one piece, so its outer faces are single planes
    late = [late[0], largest_solid(occ_common(fuse_all(late[1:]), poly_prism_y(rf_lat_cheek_section_xz(), -40.0, 50.0)))]
    new_sol = bevel_3d_edges(largest_solid(fuse_all([new_sol, *late])), r_outer=RF_EDGE_ROUND[0], r_inner=RF_EDGE_ROUND[1])

    # 5. Knee interface. Medial: the end of the current (motor-refit) thigh's end block (above z 155.5) and the medial
    #    cheek on the knee case's medial face (x 29.0 .. 33.15), the same profile as the lateral cheek (step 4). Screws along
    #    x, heads in spot faces on the cheeks' outer faces (step 7), each through a sleeve.
    # the end block of the motor-refit thigh as a plain box with its knee-case pocket between the plates' inner faces (the
    # kept B-rep carried a 0.1 mm slit at z 158.2, its pocket walls 0.15 / 0.35 mm off the plate faces and 0.3 mm steps at the
    # arm stubs: micro-edges, sliver faces and a 38 mm2 gap under one line)
    knee = cut_all(occ_box(RF_END_X0, RF_KNEE_KEEP[1], -15.3, 28.55, RF_KNEE_KEEP[4], RF_KNEE_KEEP[5]),
                   [occ_box(RF_KNEE_SLIT_X1, RF_KNEE_KEEP[1] + 1.0, yf_in, yr_in, RF_KNEE_KEEP[4] - 1.0, 158.5)])
    cheek = [extrude_xy_to_x(rf_cheek_face(cy0, cy1, RF_CHEEK_Z0, 154.0), RF_CHEEK_X0, RF_KNEE_FACE_X),
             occ_box(RF_END_X0, RF_KNEE_FACE_X, yf_out - RF_RIB_F, 20.0, 153.0, 156.0),   # front end on the rib face (was -13.0: 0.05 mm edge)
             poly_prism_y([(RF_CHEEK_X0, 150.0), (RF_END_X0, 150.0), (RF_END_X0, 158.0), (RF_CHEEK_X0, 154.0)], cy0, cy1),
             occ_box(RF_KNEE_FACE_X, 34.5, RF_Y_F_OUT, cy0, 153.0, 156.0),   # flush with the front plate face (no 0.14 mm edge)
             occ_box(RF_KNEE_FACE_X, 34.5, cy1, 20.0, 153.0, 156.0)]
    # the front strip (x .. 34.5, y .. cy0) reached 0.325 mm into the knee-case slot (x from RF_KNEE_SLIT_X1, from the front
    # plate's inner face yf_in) up to z 156: a 0.11 mm2 sliver ledge; the slot runs down through it there. (The rear strip
    # stays: trimmed the same way its 0.65 mm front face took a round that left a 0.006 mm wall at the cheek's rear corner.)
    knee = largest_solid(cut_all(fuse_all([knee, *cheek]), [occ_box(RF_KNEE_SLIT_X1, RF_KNEE_KEEP[1] + 1.0, yf_in, cy0, 152.0, 158.5)]))
    # the old arm stubs of the kept end block stand 1.55 / 1.35 mm proud of the plate ribs next to the inboard case-ear
    # sleeves: trim them back to the rib faces there, so the dia 8 press tip lands on a flat face (Idle M-evmrv6)
    knee = largest_solid(cut_all(knee, [occ_box(40.0, 43.5, yf_out - RF_RIB_F - 5.0, yf_out - RF_RIB_F, 150.0, 164.0),
                                        occ_box(40.0, 43.5, yr_out + RF_RIB, yr_out + RF_RIB + 5.0, 150.0, 164.0)]))

    # 6. Shell posts (thigh covers): outer shape and tips unchanged; the post runs back into the plate (not only into the
    #    rib), so the nut pocket behind the tip wall has solid post behind it above the rib top too
    #    The tip wall between the shell boss and the nut carries a steel sleeve (4.5 / 3.2, tip face -> nut face): it is
    #    clamped under the shell screw (owner 2026-11-18: every clamped printed hole carries one), the shell's own sleeve
    #    seats on it and the nut bears on it
    posts, post_cut = [], []
    for (px, pz), tip, nut in RF_POSTS:
        nf = rf_post_nut_face(tip, nut)
        posts.append(bevel_3d_edges(rf_post_body(px, pz, tip, yf_out + 0.3, (tip, nf)), r_outer=0.35, min_cyl_r=4.5))
        post_cut += [rf_teardrop((px, tip - 2.0, pz), (px, yf_out + RF_POST_BORE_INTO_PLATE, pz), 1.70, RF_PRINT_UP, top=RF_EAR_TEAR_TOP),
                     occ_cyl((px, tip - 2.0, pz), (px, nf + 0.01, pz), RF5_SLEEVE_R),
                     rf_post_nut_pocket(px, pz, nf, yf_out - RF_RIB_F),
                     rf_post_notch(px, pz, yf_out - RF_RIB_F, nf)]
        sleeves.append(rf_post_sleeve((px, tip, pz), (px, nf, pz)))
    for (px, pz), tip, nut in RF_POSTS_R:
        nf = rf_post_nut_face(tip, nut)
        # from the plate's inner face (was 0.3 inside its outer face: the post's start disc met the plate's top bevel in a
        # 0.001 mm2 face and a 0.13 mm edge on the key pocket wall); the key pocket is cut out of it again below
        posts.append(bevel_3d_edges(rf_post_body(px, pz, yr_in, tip, (nf, tip)), r_outer=0.35, min_cyl_r=4.5))
        post_cut += [rf_teardrop((px, nf - RF_POST_BORE_FREE, pz), (px, tip + 2.0, pz), 1.70, RF_PRINT_UP, top=RF_EAR_TEAR_TOP),
                     occ_cyl((px, nf - 0.01, pz), (px, tip + 2.0, pz), RF5_SLEEVE_R),
                     rf_post_nut_pocket(px, pz, nf, yr_out + RF_RIB),
                     rf_post_notch(px, pz, yr_out + RF_RIB, nf)]
        sleeves.append(rf_post_sleeve((px, nf, pz), (px, tip, pz)))
    post_cut.append(rf_key_pocket(case, yr_in + 0.05, yr_in - 1.0, 25.5, relief_up=RF_KEY_RELIEF_UP_REAR))   # the rear posts reach into the rear boss pocket
    # knee screw sleeve bores through both cheeks (cut after the fuse: the medial cheek is the end block's); like the
    # case-ear and shell-post bores, flat-topped teardrops toward the print direction (design kit: horizontal holes)
    for s in screws:
        if s["mate"] != "knee_ST3025_case":
            continue
        (ax_, ay_, az_), (bx_, by_, bz_) = s["sleeve"]
        d = 1.0 if bx_ > ax_ else -1.0
        post_cut.append(rf_teardrop((ax_ - 1.5 * d, ay_, az_), (bx_ + 1.0 * d, by_, bz_), RF_SLEEVE_R, RF_PRINT_UP, top=RF_EAR_TEAR_TOP))
        sleeves.append(rf_sleeve(s["sleeve"][0], s["sleeve"][1]))
    res = largest_solid(cut_all(fuse_all([new_sol, knee, *posts]), post_cut))
    # 7. The lateral screw heads seat on the lateral cheek's flat outer face (the plane rf_lat_seat_x(), step 4); the medial
    #    ones in press-tip-wide spot faces at rf_med_seat_x(), the mirror of that plane (the medial cheek's outer face x 29.0
    #    is flat already, 2.98 mm proud of the seat)
    seat_m = rf_med_seat_x()
    spots = [rf_spot_face(RF_CHEEK_X0 - 5.0, seat_m, s["opening"][1], s["opening"][2]) for s in screws if s["group"] == "knee_case"]
    # 45 deg chamfer along the plates' top inner edges (z RF_PLATE_TOP, on the case-ear faces): the top is the print bed
    # (up -z) and the bevel left 5-6 mm of that bed outline square on the mating ear face (elephant foot)
    c = RF_BED_EDGE_CHAMFER
    bed = [poly_prism_x([(yf_in + 0.01, RF_PLATE_TOP - c), (yf_in + 0.01, RF_PLATE_TOP + 0.01), (yf_in - c, RF_PLATE_TOP + 0.01)], 30.0, 80.0),
           poly_prism_x([(yr_in - 0.01, RF_PLATE_TOP - c), (yr_in + c, RF_PLATE_TOP + 0.01), (yr_in - 0.01, RF_PLATE_TOP + 0.01)], 30.0, 80.0)]
    res = rf_unify(largest_solid(cut_all(res, spots + bed)))
    # 8. Round what the 3D bevel of step 4 left sharp (the knee block, posts, spot faces and their joins), keeping the
    #    mating, bore and bed edges (rf_round_free_edges)
    res = rf_round_free_edges(res, [case, rf_current_step("R_knee_ST3025_case"), *sleeves], RF_PRINT_UP, sleeves=sleeves)
    _RF_BUILT["stage4"] = (res, sleeves)
    _RF_BUILT["stage4_sharp"] = dict(RF_SHARP_EDGES_KEPT)          # the left part mirrors this one (no second build)
    return res, sleeves


def build_stage5_pitch_to_roll_roll_flip(side: str) -> tuple[Solid, list[Solid]]:
    """Stage 5 yoke for the flipped roll motor: pitch output wheel -> lateral plate -> arms on the roll horn / idler.
    Every clamp face and head seat follows the defined holes and the chosen screw lengths (rf5_screws)."""
    if side == "L":
        r_res, r_slv = _RF_BUILT.get("stage5") or build_stage5_pitch_to_roll_roll_flip("R")
        return mirror_x(r_res), [mirror_x(s) for s in r_slv]
    S = rf5_screws()
    pitch, horn, idler = S["A13_pitch_horn"]["holes"], S["A9_roll_horn"]["holes"], S["A9_roll_idler"]["holes"]
    # arms: inner face RF5_RUN_FIT off the STS3250 horn / idler face (the defined holes' openings: a running fit, so the
    # servo unit slides up between the arms), outer face at the nominal head seat (opening + stack): in the free state each
    # screw engages its full reference (the horn's 2.5 / the idler's 2.1 mm flange); tightened, the arm closes the running
    # fit and the screw's point goes RF5_RUN_FIT further past the flange
    c = RF5_RUN_FIT
    yfi = rf_servo_face_y("horn") - c; yfo = float(np.mean([h["seat"][1] for h in horn]))
    yri = rf_servo_face_y("idler") + c; yro = float(np.mean([h["seat"][1] for h in idler]))
    hy, hz = RF_PITCH_HUB
    x0, x1 = RF_PLATE_X
    x_face = RF5_WHEEL_FACE_X                                       # the wheel's measured face (land face)
    x_seat = float(np.mean([h["seat"][0] for h in pitch]))          # pitch screw head seat (counterbore floor)
    # lower edge of the plate: outside RF_CLEAR_R about the roll axis at its inner face x0 (the binding point)
    z_low = round(RF_AZ + math.sqrt(RF_CLEAR_R**2 - (x0 - RF_AX) ** 2) + 0.4, 2)

    # 1. Lateral plate (YZ profile) on the ST3025 output wheel, spreading fore-aft to the two arm layers
    wfo, wro = RF_ARM_F[0] - RF_ARM_THICKEN, RF_ARM_R[2] + RF_ARM_THICKEN      # plate wings to the arms' old outer faces
    # a head seat inside the old outer face (front: 0.2 mm) moves the whole arm's outer face (and the plate wing) to it:
    # a recess disc of the hub's radius left a 0.2 mm step around the neck and a notch at the hub flat (FEM peak)
    wfo = max(wfo, yfo)
    lp = Polygon((wfo, z_low), (wro, z_low), (wro, RF_WING_TOP), (hy + 7.5, hz + 6.0), (hy - 7.5, hz + 6.0), (wfo, RF_WING_TOP), align=None)
    lp_face = fillet_2d_face((lp + Pos(hy, hz) * Circle(RF_PITCH_HUB_R)).clean().faces()[0], 2.5, r_inner=4.0)
    plate = extrude_xy_to_x(lp_face, x0, x1)
    # land: the plate's inner face reaches the wheel face about the pitch axis (clamps on the tapped face, not the hub)
    land = occ_cyl((x_face, hy, hz), (x0 + 0.5, hy, hz), RF5_LAND_R)
    assert hz - RF5_LAND_R >= RF_AZ + math.sqrt(RF_CLEAR_R**2 - (x_face - RF_AX) ** 2) + 0.4, "land inside the case sweep"

    # 2. Arms (XZ profile, the old thigh arm layers) around the roll horn / idler, rising outboard into the plate.
    #    Inboard edge of the rising neck at x 60.5: clear of the yaw link's columns and pitch-case plate (x <= 60.05).
    top = z_low + 5.0  # below the plate wing's rounded top corner (no grazing faces)
    # the lower outboard corner is a 45 deg chamfer RF5_ARM_CORNER_CHAMFER: square, the hub's r 5 inner fillet left a 0.4 mm
    # flat before it that the 3D bevel ate down to a 0.0014 mm edge and a 0.005 mm2 face (and the inner neck fillet fell back to r 2.2)
    cc = RF5_ARM_CORNER_CHAMFER
    # the gusset (RF5_ARM_GUSSET) is the profile's top: a 45 deg slope from the neck's inboard edge (60.5, top) to the plate's inner
    # face x0, then up that face (buried in the plate) so both ends take tangent 2D fillets
    g = RF5_ARM_GUSSET
    if g:
        tops = [(x1, top + g + 2.0), (x0, top + g + 2.0), (x0, top + g), (x0 - g, top)]
        assert abs((x0 - g) - 60.5) < 1e-6, "gusset foot off the neck's inboard edge"
    else:
        tops = [(x1, top), (60.5, top)]
    arm = Polygon((RF_AX + 10.5, RF_AZ + 2.0), (x1 - cc, RF_AZ + 2.0), (x1, RF_AZ + 2.0 + cc), *tops, (60.5, RF_AZ + 9.0),
                  align=None)  # counter-clockwise, or the union with the hub stays 2 faces
    arm_face = fillet_2d_face((arm + Pos(RF_AX, RF_AZ) * Circle(RF_ROLL_HUB_R)).clean().faces()[0], 2.2, r_inner=5.0,
                              skip_xy=tops)
    if g:
        ends = [(x0, top + g), (x0 - g, top)]
        keep = [(v.X, v.Y) for v in arm_face.vertices() if min((v.X - a) ** 2 + (v.Y - b) ** 2 for a, b in ends) > 0.05]
        arm_face = fillet_2d_face(arm_face, RF5_GUSSET_ENDS_R[0], r_inner=RF5_GUSSET_ENDS_R[1], skip_xy=keep)
    # old arm faces outside the clamp discs (envelope); clamp disc on the horn / idler face; head-seat disc on the outer face
    efo, efi = max(RF_ARM_F[0] - RF_ARM_THICKEN, yfo), RF_ARM_F[2]
    eri, ero = RF_ARM_R[0], RF_ARM_R[2] + RF_ARM_THICKEN
    arm_f = extrude_xy_to_y(arm_face, efo, efi)
    arm_r = extrude_xy_to_y(arm_face, eri, ero)
    # the sub-mm clamp / seat steps are added after the 3D bevel (a 0.4 fillet on a 0.2-0.5 mm step fails and takes the
    # arm outline's fillets with it): bosses fused, recesses cut, then the holes cut again through them
    steps_add, steps_cut = [], []
    for y_clamp, y_env, sgn in ((yfi, efi, 1.0), (yri, eri, -1.0)):   # sgn: inward (toward the horn / idler) along y
        if (y_clamp - y_env) * sgn > 0.01:     # clamp face inside the old face: a clamp disc
            steps_add.append(occ_cyl((RF_AX, y_env - sgn * 0.5, RF_AZ), (RF_AX, y_clamp, RF_AZ), RF5_CLAMP_R))
        elif (y_clamp - y_env) * sgn < -0.01:  # outside: a recess
            steps_cut.append(occ_cyl((RF_AX, y_clamp, RF_AZ), (RF_AX, y_env + sgn * 1.0, RF_AZ), RF5_CLAMP_R))
    for y_seat, y_env, sgn in ((yfo, efo, -1.0), (yro, ero, 1.0)):     # sgn: outward direction along y
        if (y_seat - y_env) * sgn > 0:     # head seat outside the old face: a pad
            steps_add.append(occ_cyl((RF_AX, y_env - sgn * 0.5, RF_AZ), (RF_AX, y_seat, RF_AZ), RF5_SEAT_R))
        elif (y_seat - y_env) * sgn < 0:   # inside: a recess
            steps_cut.append(occ_cyl((RF_AX, y_seat, RF_AZ), (RF_AX, y_env + sgn * 1.0, RF_AZ), RF5_SEAT_R))

    # the larger pitch hub must not reach below the plate's lower edge (case sweep, RF_CLEAR_R)
    plate = largest_solid(cut_all(fuse_all([plate, land]), [occ_box(x_face - 1.0, x1 + 1.0, wfo - 1.0, wro + 1.0, z_low - 20.0, z_low)]))
    # front arm hub flattened at RF_FRONT_HUB_TOP where the yaw link's anterior column passes at hip pitch -90
    arm_f = largest_solid(cut_all(arm_f, [rf5_hub_flat(efo - 1.0, yfi + 1.0)]))
    # the arm profile carries the gusset in the inside corner where each arm's top meets the plate's inner face x0
    # (FEM hot spot of the roll stall at [62.9, -12.2 / 25.2, 212])
    body = fuse_all([plate, arm_f, arm_r])
    cutters = [
        occ_cyl((RF_AX, min(yfo, efo) - 2.0, RF_AZ), (RF_AX, yfi + 2.0, RF_AZ), RF_ROLL_CENTRE_R),
        occ_cyl((RF_AX, yri - 2.0, RF_AZ), (RF_AX, max(yro, ero) + 2.0, RF_AZ), RF_ROLL_CENTRE_R_REAR),
        occ_cyl((x_face - 1.0, hy, hz), (RF5_CENTRE_HEAD_X, hy, hz), 3.25),      # output wheel centre screw head
        occ_cyl((x_face - 1.0, hy, hz), (x1 + 1.0, hy, hz), RF5_CENTRE_ACCESS_R),  # driver access to it
        occ_cyl((x_face - 1.0, hy, hz), (RF5_HUB_TOP_X + RF5_HUB_CLEAR[1], hy, hz), RF5_HUB_RECESS_R),   # hub recess (into the bores)
        # rear top corner of the plate wing: out of the swept center_back_shell (RF5_REAR_CHAMFER_YZ); cut once, before the bevel
        (rear_chamfer := extrude_xy_to_x(fillet_2d_face(Polygon(*RF5_REAR_CHAMFER_YZ, (RF5_REAR_CHAMFER_YZ[-1][0], 240.0), (RF5_REAR_CHAMFER_YZ[0][0], 240.0),
                                               align=None).faces()[0], 3.0, skip_xy=[RF5_REAR_CHAMFER_YZ[0], RF5_REAR_CHAMFER_YZ[-1],
                                               (RF5_REAR_CHAMFER_YZ[-1][0], 240.0), (RF5_REAR_CHAMFER_YZ[0][0], 240.0)]), 59.0, 72.0)),
        (rear_relief := rf5_rear_relief(eri, x0)),
    ]
    sleeves = []
    for h in pitch:  # 4 ST3025 wheel M3: sleeve from the wheel face to the counterbore floor, head in the counterbore
        _, by_c, bz_c = h["opening"]
        cutters.append(occ_cyl((x_face - 1.0, by_c, bz_c), (x_seat + 0.5, by_c, bz_c), RF5_SLEEVE_R))
        cutters.append(occ_cyl((x_seat, by_c, bz_c), (x1 + 28.0, by_c, bz_c), RF5_CBORE_R))
        sleeves.append(largest_solid(cut_all(occ_cyl((x_face, by_c, bz_c), (x_seat, by_c, bz_c), RF5_SLEEVE_R),
                                             [occ_cyl((x_face - 0.5, by_c, bz_c), (x_seat + 0.5, by_c, bz_c), RF5_SLEEVE_BORE_R)])))
    # 4 roll horn M3 (front, -Y drivers) + 3 roll idler M3 (rear, +Y drivers; connector_screws.json): sleeves through the
    # whole arm, flush with both faces (flat press-tip landing, heads on the outer face)
    for hf in horn:
        bx_c, _, bz_c = hf["opening"]
        cutters.append(rf5_arm_bore((bx_c, yfo - 2.0, bz_c), (bx_c, yfi + 1.0, bz_c)))
        sleeves.append(largest_solid(cut_all(occ_cyl((bx_c, yfo, bz_c), (bx_c, yfi, bz_c), RF5_SLEEVE_R),
                                             [occ_cyl((bx_c, yfo - 0.5, bz_c), (bx_c, yfi + 0.5, bz_c), RF5_SLEEVE_BORE_R)])))
    for hr in idler:
        bx_c, _, bz_c = hr["opening"]
        cutters.append(rf5_arm_bore((bx_c, yri - 1.0, bz_c), (bx_c, yro + 2.0, bz_c)))
        sleeves.append(largest_solid(cut_all(occ_cyl((bx_c, yri, bz_c), (bx_c, yro, bz_c), RF5_SLEEVE_R),
                                             [occ_cyl((bx_c, yri - 0.5, bz_c), (bx_c, yro + 0.5, bz_c), RF5_SLEEVE_BORE_R)])))
    res = bevel_3d_edges(largest_solid(cut_all(body, cutters)), r_outer=RF_EDGE_ROUND[0], r_inner=RF_EDGE_ROUND[1])
    # the front hub flat (RF_FRONT_HUB_TOP, yaw-link column at hip pitch -90) also trims the front clamp disc
    hub_flat = rf5_hub_flat(efo - 1.0, yfi + 1.0)
    # re-cut the holes through the added steps; not the rear chamfer (a re-cut after the bevel left its 58 deg corner with the
    # wing's top edge sharp)
    recut = [c for c in cutters if c is not rear_chamfer and c is not rear_relief]
    res = rf_unify(largest_solid(cut_all(fuse_all([res, *steps_add]), steps_cut + recut + [hub_flat, rf5_stub_slot(yri)])))
    # round what the 3D bevel left sharp (the clamp / seat steps, hub flat, stub slot), keeping the mating, bore and bed edges
    sv = rf_servo_solids("R")
    mates = [*sv["horn"], *sv["idler"], rf_current_step("R_hip_pitch_ST3025_output")]
    res = rf_round_free_edges(res, [*mates, rf_case_turned(), *sleeves], RF5_PRINT_UP, sleeves=sleeves)
    _RF_BUILT["stage5"] = (res, sleeves)
    _RF_BUILT["stage5_sharp"] = dict(RF_SHARP_EDGES_KEPT)
    return res, sleeves


def rf5_rear_relief(y_face: float, x_plate: float) -> Solid:
    """Counter-chamfer (RF5_REAR_RELIEF_DEG; YZ prism over x 59 .. the plate's inner face) from the rear chamfer
    RF5_REAR_RELIEF_W behind the rear arm's inner face y_face down to that face: no knife edge where the chamfer crosses the
    arm's gusset top."""
    (ya, za), (yb, zb) = RF5_REAR_CHAMFER_YZ[0], RF5_REAR_CHAMFER_YZ[1]
    yr = y_face + RF5_REAR_RELIEF_W
    zr = za + (yr - ya) * (zb - za) / (yb - ya)                       # on the chamfer
    dz = 3.0 * math.tan(math.radians(RF5_REAR_RELIEF_DEG))
    face = Polygon((yr, zr), (yr - 3.0, zr - dz), (yr - 3.0, 240.0), (yr, 240.0), align=None).faces()[0]
    return extrude_xy_to_x(face, 59.0, x_plate)


def rf5_stub_slot(y_face: float) -> Solid:
    """Insertion slot for the roll case's rear stub in the rear arm's inner face (owner 2026-11-22 "Yeah fix that", lead
    option 1): the stub (r RF5_STUB_R about the roll axis, out to y RF5_STUB_Y) stands past the arm face y_face, so the
    servo unit rising along +z met the arm's lower edge 15.3 mm before its seat. The slot runs straight up from below the
    arm to the axis (it ends inside the centre hole, r RF_ROLL_CENTRE_R_REAR > the slot half width), floor RF5_STUB_CLEAR[1]
    beyond the stub, half width r + RF5_STUB_CLEAR[0]; its entry at the arm's lower edge flares out RF5_SLOT_FLARE per side
    (lead-in). The idler screw that sat on this path ((56, 183), STS3250.idler-y.3) is dropped (connector_screws.json)."""
    w = RF5_STUB_R + RF5_STUB_CLEAR[0]
    z_edge = RF_AZ - RF_ROLL_HUB_R                       # arm hub's lowest point
    f = RF5_SLOT_FLARE
    xz = [(RF_AX - w - f, z_edge - 2.0), (RF_AX - w - f, z_edge - f), (RF_AX - w, z_edge + 2.0 * f), (RF_AX - w, RF_AZ),
          (RF_AX + w, RF_AZ), (RF_AX + w, z_edge + 2.0 * f), (RF_AX + w + f, z_edge - f), (RF_AX + w + f, z_edge - 2.0)]
    return poly_prism_y(xz, y_face - 1.0, RF5_STUB_Y + RF5_STUB_CLEAR[1])


def rf5_screw_rows() -> list[dict]:
    """The Stage 5 screws for the cad-manifest (right leg): hole, length, stack, sleeve span, expected engagement."""
    rows = []
    for g, d in rf5_screws().items():
        for h in d["holes"]:
            rows.append(dict(group=g, hole_id=h["hole_id"], head_standard=d["head"], thread=h["thread"], length_mm=d["length_mm"],
                             opening=np.round(h["opening"], 3).tolist(), axis_out=np.round(h["axis_out"], 4).tolist(),
                             head=np.round(h["seat"], 3).tolist(), stack_from_opening_mm=h["stack_mm"],
                             engagement_mm=h["reference_engagement_mm"], reference_engagement_mm=h["reference_engagement_mm"],
                             depth_mm=h["depth_mm"], tip_margin_mm=h["tip_margin_mm"]))
    return rows


RF_CHECK_DATA = ROOT / "robot/body/checks/data"


def rf_density(material: str) -> float:
    """g/mm3 of a material in checks/data/materials.json (the table the shared `mass` check uses)."""
    import json
    return json.loads((RF_CHECK_DATA / "materials.json").read_text())[material]["density_g_cm3"] * 1e-3


def rf_part_material(pname: str) -> str:
    """`process.material` of a printed part from its body definition (robot/**/<builder>.bom.yaml, via robot/body/bom/
    definitions.py), else checks/data/part_settings.json. No manifest is read: the roll-flip variant manifest is the output
    of a later chain step (roll_flip_checks.py manifest), so a clean chain has none yet when this builder runs."""
    import json
    import sys
    bom = str(ROOT / "robot/body/bom")
    if bom not in sys.path:
        sys.path.insert(0, bom)
    import definitions as DEF
    e = DEF.load().claims([pname]).get(pname) or {}
    mat = (e.get("process") or {}).get("material")
    if not mat:
        mat = ((json.loads((RF_CHECK_DATA / "part_settings.json").read_text()).get(pname) or {}).get("process") or {}).get("material")
    if not mat:
        raise SystemExit(f"{pname}: no process.material in its body definition or part_settings.json")
    return mat


def rf_polymer_density(pname: str) -> tuple[str, float]:
    """(material, g/mm3) of a printed part from its `process.material` setting as the checks read it (rf_part_material)."""
    mat = rf_part_material(pname)
    return mat, rf_density(mat)


def rf_yellow_clearance(s4: Shape, s5: list, step_deg: float = 1.0) -> dict:
    """Minimum distance (mm) from the Stage 4 surface to the Stage 5 parts (pitch link) turned about the roll axis over
    RF_ROLL_SWEEP (thigh frame: Stage 5 turns by -roll), and over the manifest range -30..25; surface samples 0.2 mm."""
    import trimesh
    from scipy.spatial import cKDTree

    def mesh(sh):
        v, f = sh.tessellate(0.02, 0.2)
        return trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f, process=True)
    m4 = mesh(s4)
    q4 = np.vstack([trimesh.sample.sample_surface_even(m4, int(m4.area / 0.2 ** 2), seed=1)[0], m4.vertices])
    T = cKDTree(q4)
    pts = []
    for sh in s5:
        m = mesh(sh)
        pts.append(np.vstack([trimesh.sample.sample_surface_even(m, int(m.area / 0.2 ** 2), seed=1)[0], m.vertices]))
    P = np.vstack(pts) - [RF_AX, 0.0, RF_AZ]
    out = {}
    for lo, hi, key in ((RF_ROLL_SWEEP[0], RF_ROLL_SWEEP[1], "sweep"), (-30.0, 25.0, "manifest_range")):
        best = (np.inf, None, None)
        for q in np.arange(lo, hi + 1e-9, step_deg):
            a = math.radians(-q)        # Ry(a) (URDF sign) of the Stage 5 about the roll axis in the thigh frame
            R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            X = P @ R.T + [RF_AX, 0.0, RF_AZ]
            d, _ = T.query(X, distance_upper_bound=8.0)
            j = int(np.argmin(d))
            if d[j] < best[0]:
                best = (float(d[j]), float(q), X[j])
        out[key] = {"roll_deg": [lo, hi], "min_mm": round(best[0], 3), "at_roll_deg": best[1], "at_mm": np.round(best[2], 2).tolist()}
    return out


def build_roll_flip(stage5_only: bool = False):
    """All four roll-flip connectors, or (stage5_only) only Stage 5: the Stage 4 files and its cad-manifest rows stay as
    they are (its STEP is read back for the Stage 4 to Stage 5 clearance)."""
    import json
    rho = {"Steel_Sleeve": MATERIALS["Steel_Sleeve"]["density_g_cm3"] * 1e-3}
    parts_dir = RF_ART / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    prev = json.loads((RF_ART / "cad-manifest.json").read_text()) if stage5_only else None
    configs = [
        ("stage4_thigh_roll_flip", "R", "R_thigh_roll_flip", "R_roll_link", lambda: build_stage4_thigh_roll_flip("R")),
        ("stage4_thigh_roll_flip", "L", "L_thigh_roll_flip", "L_roll_link", lambda: build_stage4_thigh_roll_flip("L")),
        ("stage5_hip_pitch_to_roll_roll_flip", "R", "R_hip_pitch_to_roll_roll_flip", "R_pitch_link", lambda: build_stage5_pitch_to_roll_roll_flip("R")),
        ("stage5_hip_pitch_to_roll_roll_flip", "L", "L_hip_pitch_to_roll_roll_flip", "L_pitch_link", lambda: build_stage5_pitch_to_roll_roll_flip("L")),
    ]
    rows, built = [], {}
    if stage5_only:
        from build123d import import_step
        configs = [c for c in configs if c[0].startswith("stage5")]
        rows = [r for r in prev["parts"] if r["stage"].startswith("stage4")]
        built["R_thigh_roll_flip"] = (largest_solid(import_step(str(parts_dir / "R_thigh_roll_flip.step"))), [])
    for stage, side, pname, link, fn in configs:
        sol, sleeves = fn()
        built[pname] = (sol, sleeves)
        step_p, stl_p = parts_dir / f"{pname}.step", parts_dir / f"{pname}.stl"
        sol = export_part_and_mesh(sol, step_p, stl_p)
        sl_name = f"{pname}_steel_sleeves"
        sl_step, sl_stl = parts_dir / f"{sl_name}.step", parts_dir / f"{sl_name}.stl"
        sl_comp = export_compound_and_mesh(sleeves, sl_step, sl_stl)
        bb, sbb = sol.bounding_box(), sl_comp.bounding_box()
        vol, sl_vol = float(sol.volume), float(sum(s.volume for s in sleeves))
        c = sol.center()
        mat, rho_p = rf_polymer_density(pname)
        rows.append({
            "stage": stage, "side": side, "name": pname, "owning_link": link, "role": "printed_structural_connector",
            "native_step": rel(step_p), "native_step_sha256": sha(step_p), "mesh": rel(stl_p), "mesh_sha256": sha(stl_p),
            "native_valid": bool(sol.is_valid), "native_solids": len(sol.solids()), "volume_mm3": round(vol, 2),
            "centroid_mm": [round(c.X, 3), round(c.Y, 3), round(c.Z, 3)],
            # polymer mass = solid volume x the density of the part's material setting (manifest mass_kg reads this)
            "polymer_material": mat, "polymer_density_g_cm3": round(rho_p * 1e3, 4), "polymer_mass_g": round(vol * rho_p, 3),
            "bounds_mm": [[round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)], [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]],
            "sleeves": {"name": sl_name, "native_step": rel(sl_step), "native_step_sha256": sha(sl_step), "mesh": rel(sl_stl),
                        "mesh_sha256": sha(sl_stl), "count": len(sleeves), "volume_mm3": round(sl_vol, 3),
                        "mass_g": round(sl_vol * rho["Steel_Sleeve"], 3),
                        "bounds_mm": [[round(sbb.min.X, 3), round(sbb.min.Y, 3), round(sbb.min.Z, 3)], [round(sbb.max.X, 3), round(sbb.max.Y, 3), round(sbb.max.Z, 3)]]},
            "total_stage_mass_g": round(vol * rho_p + sl_vol * rho["Steel_Sleeve"], 3),
            # right part's sharp edges by why they stay sharp (rf_round_free_edges; the left part mirrors it)
            "sharp_edges_kept": _RF_BUILT.get(f"{stage[:6]}_sharp"),
        })
        print(f"Built {pname:34s}: valid={sol.is_valid}, solids={len(sol.solids())}, polymer={vol * rho_p:.2f} g ({mat}), "
              f"sleeves={len(sleeves)} ({sl_vol * rho['Steel_Sleeve']:.2f} g)", flush=True)
    servos = prev.get("servos", []) if stage5_only else rf_export_servos(parts_dir)
    yellow = rf_yellow_clearance(built["R_thigh_roll_flip"][0], [built["R_hip_pitch_to_roll_roll_flip"][0], *built["R_hip_pitch_to_roll_roll_flip"][1]])
    print(f"Stage 4 to the swept Stage 5 (roll {RF_ROLL_SWEEP[0]:+.0f}..{RF_ROLL_SWEEP[1]:+.0f}): {yellow}", flush=True)
    manifest = {
        "family": "cove50-upper-hip-fdm-roll-flip",
        "idle_task": "T-fs5v6d (parent T-czv2d8)",
        "owner_decisions": ["D-12", "D-13"], "feasibility": "robot/body/hip-shell/DECISIONS.md F-03 variant B",
        "frame": "current assembly frame (artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json); left = mirror x",
        "roll_case_turn": {"axis_point_mm": [RF_AX, None, RF_AZ], "axis": [0, 1, 0], "deg": RF_TURN_DEG,
                           "convention": "Ry(deg) about the roll axis, URDF sign (roll_options.Ry)"},
        "case_ear_bolts_xz_mm": rf_bolts_used(),
        "screws": {"rows": rf_screws(), "note": "right leg (left = mirror x); head = point on the seat face, axis head -> tip; "
                   "every screw has a steel sleeve over the part's thickness ('sleeve' span); PA2 self-tapping into the case hole"},
        "stage5_screws": {"rows": rf5_screw_rows(), "lengths_mm": RF5_SCREW_L, "land_r_mm": RF5_LAND_R,
                          "arm_clamp_disc_r_mm": RF5_CLAMP_R, "arm_head_seat_disc_r_mm": RF5_SEAT_R,
                          "hub_pocket": {"r_mm": RF5_HUB_RECESS_R, "to_x_mm": RF5_HUB_TOP_X + RF5_HUB_CLEAR[1]},
                          "mating_faces_mm": {"horn_y": round(rf_servo_face_y("horn"), 3), "idler_y": round(rf_servo_face_y("idler"), 3), "pitch_wheel_x": RF5_WHEEL_FACE_X},
                          "running_fit_per_side_mm": RF5_RUN_FIT, "rear_chamfer_yz_mm": RF5_REAR_CHAMFER_YZ, "rear_relief_w_mm": RF5_REAR_RELIEF_W, "rear_relief_deg": RF5_REAR_RELIEF_DEG,
                          "counterbore_r_mm": RF5_CBORE_R, "sleeve_od_id_mm": [2 * RF5_SLEEVE_R, 2 * RF5_SLEEVE_BORE_R],
                          "note": "right leg (left = mirror x); head = head seat point, stack = L - point - reference engagement "
                                  "(screw_plan.choose_length window), so each screw engages exactly its hole's reference"},
        "h_cage": {"owner": "2026-11-19 (H connector, 2 + 2 screws per actuator, upper roll-case screws removed)",
                   "plate_lower_edge_z": RF_PLATE_Z0, "plate_top_z": RF_PLATE_TOP,
                   "post_nut_pockets": {"shift_front_rear_mm": list(RF_POST_NUT_SHIFT), "pocket_h_mm": RF_NUT_POCKET_H,
                                        "tip_wall_mm": [round(abs(rf_post_nut_face(t, n) - t), 3) for _, t, n in (RF_POSTS[0], RF_POSTS_R[0])],
                                        "insertion": "slot open +z through the post top"}, "outboard_wall_x": list(RF_OUT_WALL_X), "bridge_z": [RF_PLATE_Z0, RF_BRIDGE_Z1],
                   "lateral_cheek_x": [RF_KNEE_LAT_FACE_X, "flat section"], "lateral_cheek_section_xz": [[round(a, 3), round(b, 3)] for a, b in rf_lat_cheek_section_xz()[1:6]],
                   "lateral_cheek_band_z_c_mm": list(RF_LAT_BAND), "lateral_cheek_envelope_margin": rf_lat_cheek_envelope_margin(),
                   "lateral_seat_x": rf_lat_seat_x(),
                   "medial_cheek_x": [RF_CHEEK_X0, RF_KNEE_FACE_X], "medial_seat_x": rf_med_seat_x(),
                   "shell_clear_mm": RF_SHELL_CLEAR, "shin_chamfer_mm": RF_SHIN_CHAMFER,
                   "key_pocket_clearance_mm": RF_KEY_CLEAR, "roll_sweep_deg": list(RF_ROLL_SWEEP),
                   "yellow_margin_mm": RF_YELLOW_MARGIN, "yellow_clearance": yellow},
        "parts": rows,
        "servos": servos,
        "source_code": {"path": rel(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())},
    }
    write_json(RF_ART / "cad-manifest.json", manifest)
    return manifest


def rf_export_servos(parts_dir: Path) -> list[dict]:
    """The placed STS3250 members of both hip-roll servos (rf_servo_solids) as STEP + STL, one cad-manifest row each."""
    rows = []
    for side in ("R", "L"):
        sv = rf_servo_solids(side)
        for m in RF_SERVO_MEMBERS:
            n = rf_servo_name(side, m)
            step_p, stl_p = parts_dir / f"{n}.step", parts_dir / f"{n}.stl"
            comp = Compound(children=sv[m])
            export_step(comp, step_p)
            export_stl(comp, stl_p, tolerance=0.02, angular_tolerance=0.1)
            bb = comp.bounding_box()
            rows.append(dict(name=n, side=side, member=m, owning_link=f"{side}_{RF_SERVO_LINK[m]}", native_step=rel(step_p),
                             native_step_sha256=sha(step_p), mesh=rel(stl_p), mesh_sha256=sha(stl_p), solids=len(sv[m]),
                             step_solids=list(sv["_solid_index"][m]), volume_mm3=round(float(sum(x.volume for x in sv[m])), 2),
                             bounds_mm=[[round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)],
                                        [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]],
                             transform=np.round(rf_servo_transforms()[(side, m)], 6).tolist()))
    return rows


RF_SERVO_OLD = {"case": "roll_servo_case_reference", "horn": "roll_upper_horn_reference",   # construction (names): the rows
                "idler": "roll_passive_idler_reference"}                                    # the STS3250 members replace


def swap_roll_servos(parts: list) -> list:
    """compose entry `roll-servos` (build_upper_hip_connectors.bom.yaml): the shell-pass hip-roll rows (the ST3215 vendor STEP
    the body was built on) replaced by the STS3250 STEP members roll-flip-cad placed (cad-manifest `servos`). Each new row
    copies its old row (the shaft its horn's) for the display and identity fields; the case keeps the servo's catalogue mass
    and motor, the members inside it carry none."""
    import copy
    import json
    cad = json.loads((RF_ART / "cad-manifest.json").read_text())
    servos = cad.get("servos") or []
    if not servos:
        print("WARNING roll-servos: cad-manifest.json has no servos: run build_upper_hip_connectors.py --roll-flip")
        return parts
    by = {p["name"]: p for p in parts}
    old = {f"{s}_{b}" for s in "RL" for b in RF_SERVO_OLD.values()}
    out = [p for p in parts if p["name"] not in old]
    for r in servos:
        src = by.get(f"{r['side']}_{RF_SERVO_OLD.get(r['member'], RF_SERVO_OLD['horn'])}")
        q = copy.deepcopy(src) if src else {}
        for k in ("native_solid_count", "native_validity", "volume_mm3", "native_step_offset_mm", "placement_offset_mm", "source",
                  "mesh_native_bound_max_difference_mm", "roll_flip", "held_parts", "mirrored_from"):
            q.pop(k, None)
        if r["member"] != "case":
            q.pop("motor", None); q.pop("mass_kg", None); q.pop("mass_basis", None)
        q.update(name=r["name"], physical_part_id=r["name"], bom_group=f"{r['side']}_roll_{RF_STS_KEY}", owning_link=r["owning_link"],
                 native_step=r["native_step"], native_step_sha256=r["native_step_sha256"], mesh=r["mesh"], mesh_sha256=r["mesh_sha256"],
                 mesh_units="mm", bounds_mm=r["bounds_mm"], volume_mm3=r["volume_mm3"], native_solid_count=r["solids"],
                 material="Feetech STS3250 STEP member " + r["member"],
                 role={"case": "purchased_servo_case_family_reference", "shaft": "servo_output_shaft"}.get(
                     r["member"], "purchased_servo_output_family_reference"),
                 roll_servo=(f"Feetech STS3250 STEP member {r['member']} (solids {r['step_solids']}) placed by "
                             "build_upper_hip_connectors.py rf_servo_transforms (registered on the ST3215 shell-pass rows; "
                             + ("turned with the thigh" if r["member"] == "case" else "on the pitch link") + ")"))
        out.append(q)
    return out


if __name__ == "__main__":
    import sys
    build_roll_flip(stage5_only="--stage5-only" in sys.argv)    # --roll-flip (the generator's flag) is the only mode
