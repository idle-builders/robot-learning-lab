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
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fastening"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): set tube lengths, the M3 washer, the DIN 988 shims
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
    Rectangle,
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


def rf_cut_checked(sol: Solid, cutters: list, name: str) -> Solid:
    """Cut the bores and check that every cutter that overlaps the part removed material: OCC can return the part unchanged
    when a cut fails (2026-11-30: Stage 4's shell-post bores stayed 5 mm short after an invalid fillet pass)."""
    out = rf_unify(largest_solid(cut_all(sol, cutters)))
    for k, c in enumerate(cutters):
        lap = occ_common(sol, c)
        v = lap.volume if lap is not None else 0.0
        if v > 0.5:
            left = occ_common(out, c)
            lv = left.volume if left is not None else 0.0
            assert lv < 0.05 * v, f"{name}: cutter {k} left {lv:.1f} of {v:.1f} mm3 uncut"
    return out


def rf_valid(sol: Solid, name: str) -> Solid:
    """The part must be a valid B-rep at this step; an invalid one stops the build. No automatic repair: ShapeFix made an
    invalid Stage 4 'valid' by closing its shell-post screw bores (2026-11-30, RF_SHELL_CLEAR 0.36: bores 5 mm short,
    the thigh shell then chose shorter screws)."""
    assert sol.is_valid and _rf_sound(sol.wrapped), f"{name}: invalid or unsound B-rep (fix the construction step before it; no automatic repair)"
    return sol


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
        from design_kit.mesh import tessellate     # build123d's tessellate read into numpy (design kit section 6, item 33)
        v, f = tessellate(Solid(BRepBuilderAPI_Copy(shape).Shape()), tol, 0.2)
        t = trimesh.Trimesh(v, f, process=True)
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


def _rf_sound(shape) -> bool:
    """A valid B-rep OCC can still compute with: a point far outside classifies as outside, and the shape copies through a
    mirror. A fillet can leave a pcurve with knots too close that BRepCheck accepts but that makes OCC's classifier call
    the whole space 'inside' and every later cut a no-op (2026-11-30: Stage 4's shell-post bores never cut, the left part
    not mirrorable)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    from OCP.TopAbs import TopAbs_OUT
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    try:
        ex = TopExp_Explorer(shape, TopAbs_SOLID)
        while ex.More():
            cl = BRepClass3d_SolidClassifier(ex.Current())
            cl.Perform(gp_Pnt(1e4, 1e4, 1e4), 1e-6)
            if cl.State() != TopAbs_OUT:
                return False
            ex.Next()
        tr = gp_Trsf()
        tr.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
        BRepBuilderAPI_Transform(shape, tr, True).Shape()
        return True
    except Exception:
        return False


def _rf_fillet_forked(shape, edges: list, radii: list, check: bool = True):
    """BRepFilletAPI_MakeFillet of `edges` (radius per edge) in a forked child: OCC's fillet can crash the process on
    some edge sets (segfault, seen on the H-cage) or hang. The child runs under a CPU-time limit (RF_FILLET_CPU_S,
    RLIMIT_CPU: the kernel stops it after that much CPU, however long it waits for a core), so whether a call counts as
    hung is a property of the call, not of the machine's load. The child writes the result as binary BRep, the parent
    reads it back. None when OCC fails, crashes or hangs, or when the result is invalid, does not tessellate closed at
    0.03 mm, has more micro-edges or sliver faces (_rf_small_features) than the input, or does not come back from STEP as
    the same valid solid (with check=False only when OCC fails, crashes or hangs, or the result is invalid)."""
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
        if check and not (BRepCheck_Analyzer(out).IsValid() and _rf_meshes_closed(out)
                and all(a <= b for a, b in zip(_rf_small_features(out), _rf_small_features(shape)))
                and _rf_step_roundtrip_ok(out) and _rf_sound(out)):
            out = None
            RF_FILLET_STATS["rejected"] += 1
    os.unlink(path)
    return out


def rf_edge_classifier(neighbours: list, up, sleeves: list | None = None, keep_boxes: tuple = (), bed_h: float | None = None,
                       r_outer: float | None = None, r_inner: float | None = None, bore_r: float = 4.5, round_boxes: tuple = ()):
    """The edge jobs of one part (design kit: every sharp edge is rounded, r_outer convex, r_inner concave, unless it has
    a job). Returns classify(shape, reasons=None) -> [(edge, midpoint, radius)], the edges to round. With `reasons` (a
    list), every sharp edge (faces meeting at 20..165 deg) is also listed there as (reason, convex, length mm, midpoint):
    the job that keeps it sharp, or 'rounding_failed' for an edge to round. The jobs (they go to the tooling task T-qcem3q,
    which teaches the edges check to read them):
      bed_and_first_1.05_mm   the part's lowest plane along `up` (bed_h, else the shape's own) and the first 1.05 mm above
                              it: the first layers keep their outline and the ceilings there their support
      sleeve_press_land       within 0.3 mm of a sleeve end's plane and within the press check's counter-face annulus
                              (press_tools.json anvil_face_dia_mm / 2, plus r_outer) of its axis: the spacer block / press
                              tip bears there
      bore_floor_or_head_seat a concave edge on a bore (cylinder of radius <= bore_r spanning >= RF_BORE_MIN_SPAN_DEG whose
                              outward normal points at its axis): a bore floor, a head seat
      mating_face             within 0.3 mm of a neighbour (a concave edge within 0.8 mm: its round would grow into the
                              neighbour's corner)
      concave_within_2.7_mm_of_a_sleeve_press_tip_landing   (the dia 8 press tip lands there: the edge lies within 2.7 mm of
                              a sleeve, at or beyond one of its end planes (outward, 0.3 mm tolerance) and within the sleeve's
                              radius + 2.7 of its axis; a corner behind both end planes, beside the sleeve's length, is no landing
                              and is rounded: the Stage 5 land's root on the plate, 1.75 mm off the pitch sleeves)
      <keep box reason>       inside one of keep_boxes ((lo, hi, reason)): e.g. a captive nut's pocket, whose flats and
                              seat the nut bears on
    An edge wholly inside one of round_boxes ((lo, hi)) is rounded even where a neighbour lies within the mating distance
    (a pocket's mouth that faces no mating face: rounded with its neighbours, so their rounds do not run out against it).
    Concave edges on a small cylinder that is not a bore (where a round or a 2D profile fillet runs out against a face)
    are rounded like every other edge ('round_or_profile_fillet_runout' when that fails). Neighbours and sleeves are build123d
    shapes; neighbours may also be trimesh meshes (a body manifest's parts, as the ankle coupler and foot builders pass)."""
    import math as _m
    import json as _json
    from scipy.spatial import cKDTree
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepGProp import BRepGProp, BRepGProp_Face
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.gp import gp_Pnt, gp_Vec

    r_outer = RF_EDGE_ROUND[0] if r_outer is None else r_outer
    r_inner = RF_EDGE_ROUND[1] if r_inner is None else r_inner
    up = np.asarray(up, float) / np.linalg.norm(up)

    def mesh(sh, tol=0.05):
        if isinstance(sh, trimesh.Trimesh):
            return sh
        if hasattr(sh, "tm"):                         # knee_shin_screws._MeshNeighbour: its trimesh's vertices and faces
            return trimesh.Trimesh(np.asarray(sh.tm.vertices, float), np.asarray(sh.tm.faces), process=True)
        from design_kit.mesh import tessellate         # build123d's tessellate read into numpy (design kit section 6, item 33)
        v, f = tessellate(sh, tol, 0.3)
        return trimesh.Trimesh(v, f, process=True)

    def cloud(shapes):
        ms = [mesh(s) for s in shapes]
        from design_kit.mesh import sample_surface_even     # trimesh's, its close pairs on a faster tree (the same points)
        return cKDTree(np.vstack([np.vstack([sample_surface_even(m, max(int(m.area / 0.1 ** 2), 100), seed=1)[0],
                                             m.vertices]) for m in ms])) if ms else None
    nb_tree = cloud(neighbours)
    sl_tree = cloud(sleeves or [])
    land_r = _json.loads((RF_CHECK_DATA / "press_tools.json").read_text())["anvil_face_dia_mm"] / 2.0 + r_outer
    sl_ends = []
    for s in sleeves or []:
        cyl = max((BRepAdaptor_Surface(f.wrapped, True) for f in s.faces()
                   if BRepAdaptor_Surface(f.wrapped, True).GetType() == GeomAbs_Cylinder), key=lambda a: a.Cylinder().Radius())
        ax = cyl.Cylinder().Axis()
        o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
        d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        t = (np.array([[v.X, v.Y, v.Z] for v in s.vertices()]) - o) @ d
        sl_ends += [(o + d * t.min(), -d, cyl.Cylinder().Radius()), (o + d * t.max(), d, cyl.Cylinder().Radius())]   # outward

    def in_press_land(P):
        for e, d, _ in sl_ends:
            a = (P - e) @ d
            if np.all(np.abs(a) < 0.3) and float(np.linalg.norm((P - e) - np.outer(a, d), axis=1).max()) < land_r:
                return True
        return False

    def at_tip_landing(P):
        """Within 2.7 mm of a sleeve's end, on its outward side: where the press tip comes in."""
        for e, d, r in sl_ends:
            a = (P - e) @ d
            if np.all(a > -0.3) and float(np.linalg.norm((P - e) - np.outer(a, d), axis=1).max()) < r + 2.7:
                return True
        return False

    def is_bore(f):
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

    def classify(shape, reasons=None):
        def keep(why, cvx, e, P):
            if reasons is not None:
                g = GProp_GProps()
                BRepGProp.LinearProperties_s(e, g)
                reasons.append((why, cvx, round(float(g.Mass()), 3), np.round(P[2], 2).tolist()))
        sm = mesh(Solid(BRepBuilderAPI_Copy(shape).Shape()), 0.02)   # a copy: meshing at 0.02 left the B-rep invalid for BRepCheck
        bed = float((sm.vertices @ up).min()) if bed_h is None else bed_h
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
            convex = bool(sm.face_adjacency_convex[crease][ctree.query(P[2])[1]])
            if np.all(P @ up - bed < 1.05):
                keep("bed_and_first_1.05_mm", convex, e, P)
                continue
            if in_press_land(P):
                keep("sleeve_press_land", convex, e, P)
                continue
            if not convex and (is_bore(f1) or is_bore(f2)):
                keep("bore_floor_or_head_seat", convex, e, P)
                continue
            box = next((why for lo, hi, why in keep_boxes if np.all(P > np.asarray(lo)) and np.all(P < np.asarray(hi))), None)
            if box:
                keep(box, convex, e, P)
                continue
            forced = any(np.all(P > np.asarray(lo)) and np.all(P < np.asarray(hi)) for lo, hi in round_boxes)
            d_nb = float(nb_tree.query(P)[0].min()) if nb_tree is not None and not forced else 1e9
            if d_nb < (0.3 if convex else 0.8):
                keep("mating_face" if d_nb < 0.3 else "concave_within_0.8_mm_of_a_mating_part", convex, e, P)
                continue
            if not convex and sl_tree is not None and float(sl_tree.query(P)[0].min()) < 2.7 and at_tip_landing(P):
                keep("concave_within_2.7_mm_of_a_sleeve_press_tip_landing", convex, e, P)
                continue
            on_cyl = any(BRepAdaptor_Surface(f, True).GetType() == GeomAbs_Cylinder and BRepAdaptor_Surface(f, True).Cylinder().Radius() <= bore_r
                         for f in (f1, f2))
            keep("round_or_profile_fillet_runout" if (on_cyl and not convex) else "rounding_failed", convex, e, P)
            out.append((e, P[2], r_outer if convex else r_inner))
        return out
    classify.r_outer, classify.r_inner = r_outer, r_inner      # rf_round_once tells convex from concave by the radius
    return classify


def rf_round(sol: Solid, classify, chunk: int = 8, scales=(1.0, 0.5, 0.25), log: bool = True, cycles: int = 2) -> Solid:
    """Round every edge `classify` names (design kit; after the hip yaw bracket's round_edges, robot/body/motor-refit/
    hip_yaw_screws.py): all of them in one OCC fillet when that builds, else the largest set found greedily from the same
    starting solid, so the fillets meeting at a corner are built together and no round runs out against an edge rounded
    later. The greedy search goes by corners: the edges that share a vertex form one group (a corner is filleted whole or
    not at all), groups in chunks in a fixed order, a failing chunk group by group, a failing group edge by edge. The
    edges left are retried at half and a quarter of the radius on the result, and the whole cycle again (up to `cycles`) while
    the last one rounded something: an edge OCC refused next to a sharp neighbour often rounds once that neighbour is round
    (legs warnings pass 2026-12-17). Every attempt runs in a forked child under a
    CPU-time limit (_rf_fillet_forked) and is kept only when valid, closed, no richer in micro-edges / sliver faces and
    carried by STEP."""
    import time
    from scipy.spatial import cKDTree
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    def groups_of(E):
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
        for i, j in sorted(cKDTree(np.array(ends)).query_pairs(1e-3)):
            a, b = find(i // 2), find(j // 2)
            if a != b:
                parent[max(a, b)] = min(a, b)
        G = {}
        for i in range(len(E)):
            G.setdefault(find(i), []).append(E[i])
        return [G[k] for k in sorted(G)]

    def attempt(cur, items, scale):
        return _rf_fillet_forked(cur, [e for e, _, _ in items], [r * scale for _, _, r in items])

    cur, cycle_start = sol.wrapped, None
    for i, scale in enumerate(scales * cycles):
        if i % len(scales) == 0:
            if cur is cycle_start:
                break                                     # the last cycle accepted no fillet
            cycle_start = cur
        E = classify(cur)
        if not E:
            break
        t0 = time.time()
        sh = attempt(cur, E, scale)
        n_ok = len(E) if sh is not None else 0
        if sh is None:
            keep, last = [], None
            G = groups_of(E)
            for k in range(0, len(G), chunk):
                part = [it for g in G[k:k + chunk] for it in g]
                s = attempt(cur, keep + part, scale)
                if s is not None:
                    keep, last = keep + part, s
                    continue
                for g in G[k:k + chunk]:
                    s = attempt(cur, keep + g, scale)
                    if s is not None:
                        keep, last = keep + g, s
                        continue
                    if len(g) > 1:
                        for it in g:
                            s = attempt(cur, keep + [it], scale)
                            if s is not None:
                                keep, last = keep + [it], s
            sh, n_ok = last, len(keep)
        if log:
            print(f"rf_round x{scale}: {n_ok} of {len(E)} edges rounded ({time.time() - t0:.0f} s, {RF_FILLET_STATS['calls']} calls)",
                  flush=True)
        if sh is not None:
            cur = sh
    return largest_solid(Compound(cur))


def _rf_bounds_round(shape, edge, r_max: float = 1.0) -> bool:
    """True when one of the edge's two faces is a round (a cylinder, torus or sphere of radius <= r_max): where a round runs
    out against a face kept sharp, OCC can end it in a short edge between them. This only prevents another fillet
    attempt. The independent edges check still counts sharp run-outs without a job (T-hnzdar)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Sphere, GeomAbs_Torus
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    if not m.Contains(edge):
        return False
    for f in m.FindFromKey(edge):
        a = BRepAdaptor_Surface(TopoDS.Face_s(f))
        t = a.GetType()
        r = (a.Cylinder().Radius() if t == GeomAbs_Cylinder else a.Torus().MinorRadius() if t == GeomAbs_Torus
             else a.Sphere().Radius() if t == GeomAbs_Sphere else None)
        if r is not None and r <= r_max + 1e-9:
            return True
    return False


def rf_round_once(sol: Solid, classify, what: str, radii: tuple = (), skip: tuple = ()) -> Solid:
    """Round by design (robot/body/design_kit/rounding.py, owner 2026-12-20): every edge `classify` names in one OCC fillet
    call, or where OCC does not build that, the concave ones in one call and then the convex ones in one. No search and no
    retries at smaller radii: raises when OCC builds neither, and the construction is changed instead (no profile corner,
    cutter or step within about a round's radius of another feature). `radii` ((lo, hi, r) boxes) sets a design radius for
    the edges whose midpoint lies in a box (a shallow step whose depth holds no full round, corners OCC blends only at one
    radius). The result is checked once: valid, tessellates closed, sound, and the same solid after a STEP round trip.
    Short edges where a round runs out against a face kept sharp are accepted (_rf_bounds_round); their midpoints are kept in
    RF_RUNOUTS[what], and a later call on the same part passes them as `skip` so it does not try them again."""
    def rad(P, r):
        return next((rb for lo, hi, rb in radii if np.all(np.asarray(P) > lo) and np.all(np.asarray(P) < hi)), r)
    assert classify.r_outer != classify.r_inner, "rf_round_once tells convex from concave edges by their radius"

    def ok(s, ref):
        return s is not None and 0.95 * ref.volume < s.volume < 1.05 * ref.volume

    def named(sh):
        return [it for it in classify(sh.wrapped) if not any(np.linalg.norm(np.asarray(it[1]) - np.asarray(q)) < 0.01 for q in skip)]

    def fillet(sh, E):        # one OCC call in a forked child (OCC's fillet can crash the process on some edge sets)
        if not E:
            return sh
        o = _rf_fillet_forked(sh.wrapped, [e for e, _, _ in E], [rad(P, r) for _, P, r in E], check=False)
        return largest_solid(Compound(o)) if o is not None else None
    out = fillet(sol, named(sol))
    if not ok(out, sol):
        out = sol
        for convex in (False, True):
            E = [(e, P, r) for e, P, r in named(out) if (r == classify.r_outer) == convex]
            nxt = fillet(out, E)
            if not ok(nxt, out):
                at = "; ".join(str(np.round(P, 2).tolist()) for _, P, _ in E[:12])
                raise RuntimeError(f"{what}: rounding {len(E)} {'convex' if convex else 'concave'} edges in one call failed (at {at})")
            out = nxt
    out = largest_solid(out)
    left = named(out)
    runouts = [it for it in left if _rf_bounds_round(out.wrapped, it[0])]
    RF_RUNOUTS[what] = [np.asarray(P).tolist() for _, P, _ in runouts] + [list(q) for q in skip]
    left = [it for it in left if not any(it is q for q in runouts)]
    if left:
        at = "; ".join(str(np.round(P, 2).tolist()) for _, P, _ in left[:12])
        raise RuntimeError(f"{what}: {len(left)} edges still sharp after the rounds (at {at})")
    for good, msg in ((out.is_valid, "is valid"), (_rf_meshes_closed(out.wrapped), "tessellates closed"),
                      (_rf_sound(out.wrapped), "classifies and mirrors"), (_rf_step_roundtrip_ok(out.wrapped), "comes back from STEP")):
        if not good:
            raise RuntimeError(f"{what}: the rounded part no longer {msg}")
    return out


RF_RUNOUTS = {}    # rf_round_once: the accepted run-out edges' midpoints, by call


def rf_sharp_report(sol: Solid, classify) -> dict:
    """Every edge of the part left sharp, by why (cad-manifest sharp_edges_kept; the edges check counts the same edges
    from the STEP): 'rounding_failed' / 'round_or_profile_fillet_runout' are exposed sharp edges, the others have a job."""
    from collections import Counter
    rs = []
    classify(sol.wrapped, rs)
    out = {}
    for (why, cvx), n in sorted(Counter((w, c) for w, c, _, _ in rs).items()):
        out[f"{why} ({'convex' if cvx else 'concave'})"] = dict(edges=n, length_mm=round(sum(L for w, c, L, _ in rs if (w, c) == (why, cvx)), 1))
    out["_exposed_at_mm"] = [m for w, _, _, m in rs if w in ("rounding_failed", "round_or_profile_fillet_runout")]
    out["_fillet_calls"] = dict({k: v for k, v in RF_FILLET_STATS.items() if k != "cpu_s_max_done"}, cpu_limit_s=RF_FILLET_CPU_S)
    print(f"sharp edges: {dict(Counter(w for w, _, _, _ in rs))}; {RF_FILLET_STATS['calls']} fillet calls, the slowest that "
          f"finished {RF_FILLET_STATS['cpu_s_max_done']} CPU s (limit {RF_FILLET_CPU_S})", flush=True)
    return out


def rf_round_part(shape, neighbours: list, up, sleeves: list, keep_boxes: tuple = (), bed_h: float | None = None,
                  r_outer: float | None = None, r_inner: float | None = None, what: str = "part"):
    """Round every free sharp edge of an edited part (an OCC shape; the ankle coupler and foot plate builders): the job rules
    and the greedy fillet of the roll-flip connectors (rf_edge_classifier, rf_round), after every bore is cut, so the rims
    outside the press lands are rounded too. Coplanar faces split by the edits are merged first (rf_unify). Returns (OCC
    shape, rf_sharp_report)."""
    classify = rf_edge_classifier(neighbours, up, sleeves=sleeves, keep_boxes=keep_boxes, bed_h=bed_h, r_outer=r_outer, r_inner=r_inner)
    res = rf_valid(rf_round(rf_valid(rf_unify(largest_solid(Compound(shape))), f"{what} before rounds"), classify), what)
    return res.wrapped, rf_sharp_report(res, classify)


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
#   Stage 4 (thigh, R_roll_link), an H-cage on the design kit (owner 2026-11-19; rebuilt rounded by construction
#     2026-11-29): front and rear plates on the case's ear faces (2 lower ear screws each, upper edge cut back under
#     the swept Stage 5 arms) and an inboard and an outboard wall on the case's end faces, a ring round the case; two
#     knee wings that mirror each other about the knee case's mid-plane (a bridge over the knee case from the wall, a
#     flat cheek down the case's end face); 2 + 2 screws on the knee case; every screw at its defined hole
#     (connector_screws.json, standard-parts.json) and through a steel sleeve; 4 shell posts with captive nuts.
#   Stage 5 (pitch link), a Y: a lateral plate on the hip-pitch ST3025 output wheel (x 63..71), whose lower edge
#     follows an arc 18 mm about the roll axis, forking into two flat arms bolted to the roll horn and idler.
#   Both: flat members fused, the non-bore features cut, every edge rounded in one fillet call except those with a job
#     (rf_edge_classifier, rf_round_once: round by design, no search), the sleeve bores cut last.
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
# swept Stage 5 arms), inboard / outboard walls on the case end faces, the knee wings mirrored about the knee case's
# mid-plane (owner 2026-11-20), so all four knee screws are one screw; every screw at its defined hole
# (connector_screws.json) through a steel sleeve.
RF_RIB, RF_RIB_F = CFG["RF_RIB"], CFG["RF_RIB_F"]
RF_PLATE_Z0, RF_PLATE_TOP = CFG["RF_PLATE_Z0"], CFG["RF_PLATE_TOP"]
RF_REAR_PLATE_Z0 = CFG["RF_REAR_PLATE_Z0"]
RF_OUT_WALL_X, RF_IN_WALL_X = CFG["RF_OUT_WALL_X"], CFG["RF_IN_WALL_X"]
RF_OUT_WALL_TOP = RF_PLATE_TOP - 1.0  # both end walls stop 1 mm under the plates' top: a flush top put a 3-face corner
                                     # (plate inner face, wall face, shared top) under the 3D bevel, which crashed OCC
RF_IN_WINDOW = (*CFG["RF_IN_WINDOW"], RF_OUT_WALL_TOP - 3.0)   # inboard wall window: y size, z from .. to (rounded 3.5)
RF_OUT_WINDOW = CFG["RF_OUT_WINDOW"]
RF_BRIDGE_Z1 = CFG["RF_BRIDGE_Z1"]
RF_CHEEK_Y, RF_CHEEK_Z0 = CFG["RF_CHEEK_Y"], CFG["RF_CHEEK_Z0"]
RF_LAT_BAND, RF_LAT_HEAD_K = CFG["RF_LAT_BAND"], CFG["RF_LAT_HEAD_K"]
RF_SHELL_CLEAR = CFG["RF_SHELL_CLEAR"]
RF_SHIN_CHAMFER = CFG["RF_SHIN_CHAMFER"]
RF_KEY_CLEAR, RF_KEY_RELIEF_R, RF_FLOOR_WINDOW_INSET = CFG["RF_KEY_CLEAR"], CFG["RF_KEY_RELIEF_R"], CFG["RF_FLOOR_WINDOW_INSET"]
RF_KEY_FLOOR_ROOF_DEG = CFG["RF_KEY_FLOOR_ROOF_DEG"]
# Shell posts: (x, z), tip y (the shell boss sits on it), nut y (make_captive_nut_pocket centre, moved RF_POST_NUT_SHIFT
# deeper so the nut sits behind a solid tip wall; the pocket's insertion slot opens +z through the post top)
RF_POST_R = CFG["RF_POST_R"]
RF_NUT_POCKET_H, RF_POST_NUT_SHIFT = CFG["RF_NUT_POCKET_H"], CFG["RF_POST_NUT_SHIFT"]
RF_POST_BORE_FREE, RF_POST_BORE_INTO_PLATE = CFG["RF_POST_BORE_FREE"], CFG["RF_POST_BORE_INTO_PLATE"]
RF_POSTS = [(tuple(xz), CFG["RF_POST_TIP_Y"][0], CFG["RF_POST_NUT_Y"][0] + RF_POST_NUT_SHIFT[0]) for xz in CFG["RF_POST_XZ"]]  # front
RF_POSTS_R = [(tuple(xz), CFG["RF_POST_TIP_Y"][1], CFG["RF_POST_NUT_Y"][1] - RF_POST_NUT_SHIFT[1]) for xz in CFG["RF_POST_XZ"]]  # rear
# the rear posts take a brass heat-set insert (hardware set M3 x 4) flush with the tip instead of the tip-wall sleeve and nut
# (RF_POST_INSERT_REAR, hardware set T-nbjes7): the bore is the insert's hole, its end rounded, RF_POST_INSERT_DEPTH deep
RF_POST_INSERT_REAR = CFG["RF_POST_INSERT_REAR"]
RF_POST_INSERT_HOLE_D, RF_POST_INSERT_DEPTH = CFG["RF_POST_INSERT_HOLE_D"], CFG["RF_POST_INSERT_DEPTH"]
RF_POST_INSERT_LEN = HS.load()["inserts"]["sizes"]["M3"]["length_mm"]     # 4.0 (brass M3 x 4, hardware-set.json)
RF_M3_MINOR_D = 2.459                # ISO 724 M3 minor diameter: the insert's modelled bore (robot/body/neck-head/head_carrier_posts.json)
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
RF5_SCREW_L, RF5_ARM_FACE_L, RF5_IDLER_CBORE_R = CFG["RF5_SCREW_L"], CFG["RF5_ARM_FACE_L"], CFG["RF5_IDLER_CBORE_R"]
RF5_SHELL_SWEEP_R = CFG["RF5_SHELL_SWEEP_R"]
RF5_LAND_R, RF5_HUB_CLEAR, RF5_HUB_RECESS_R = CFG["RF5_LAND_R"], CFG["RF5_HUB_CLEAR"], CFG["RF5_HUB_RECESS_R"]
RF5_CENTRE_ACCESS_R, RF5_CBORE_R = CFG["RF5_CENTRE_ACCESS_R"], CFG["RF5_CBORE_R"]
RF5_SLEEVE_R, RF5_SLEEVE_BORE_R = CFG["RF5_SLEEVE_R"], CFG["RF5_SLEEVE_BORE_R"]
RF_HEAD_R, RF_CBORE_CLEAR = 1.75, 0.25              # M2 head disc dia 3.5 (RF_LAT_HEAD_K); counterbore clearance over head / sleeve
RF5_RUN_FIT = CFG["RF5_RUN_FIT"]
RF_LAT_SEAT_X = CFG["RF_LAT_SEAT_X"]
# the stage 5 clamp stacks from the hardware set (T-nbjes7): DIN 988 3 x 6 shims 0.2 / 0.3 and the ISO 7092 M3 washer
RF5_SHIMS = tuple(sorted(d["thickness_mm"] for d in HS.load()["shims"]["sizes"]))
RF5_SHIM_OD, RF5_SHIM_ID = HS.load()["shims"]["sizes"][0]["outer_dia_mm"], HS.load()["shims"]["sizes"][0]["inner_dia_mm"]
RF5_WASHER = HS.load()["washers"]["sizes"]["M3"]     # inner 3.2, outer 6.0, 0.5 thick
# the horn arm's washers sit in a 0.5 mm recess of its outer face (as the blue U roll arm's, arm commit a1dc8c3c8): a disc
# RF5_HORN_RECESS[0] about the horn's bolt circle centre and a lobe RF5_HORN_RECESS[1] round each tube, room for the 8 mm press tip
RF5_HORN_RECESS = (6.0, 4.15)
RF5_RECESS_ROUNDS = (0.3, 0.15, 0.3)  # the recess outline's cusps (2D), its floor and its mouth flare (in the cutter): the floor
                                     # round leaves the lobes flat to r 4.0 for the press tip (dia 8); 0.15 + 0.3 under the 0.5 depth
RF5_REAR_CHAMFER_YZ = list(CFG["RF5_REAR_CHAMFER_YZ"])
RF5_ARM_CORNER_CHAMFER, RF5_ARM_GUSSET = CFG["RF5_ARM_CORNER_CHAMFER"], CFG["RF5_ARM_GUSSET"]
RF5_STUB_CLEAR = CFG["RF5_STUB_CLEAR"]
RF5_TEAR_TOP, RF5_PRINT_UP = CFG["RF5_TEAR_TOP"], CFG["RF5_PRINT_UP"]
RF_EDGE_ROUND = CFG["RF_EDGE_ROUND"]   # (convex, concave) 3D edge radii of both connectors
# Construction internals (owner rule 2026-11-24: one CAD operation's values stay in code)
RF_R2_AX = 64.0                      # the roll axis' x in this builder's old r2 frame (rf_rot turns the old cradle data)
RF_NECK_FILLET_ALLOW = 0.5           # the arms' r 5 inner fillet (hub -> neck) reaches below the neck's lower edge z RF_AZ + 2
RF_ROOF_ROUND = 1.0                  # 2D round of the rear key pocket roof's apex and of its kinks into the corner reliefs
RF_ROOF_END_ROUND = 0.2              # the roof cutter's edges on the pocket's end wall (under RF_KEY_RELIEF_R: they run on
                                     # along the reliefs' arcs)
RF_KEY_RELIEF_UP_REAR = True         # rear key pocket: reliefs up the side walls (T-bone); the corner-centred relief came
                                     # 0.89 mm from the rear lower case-ear sleeve bores below it
RF_KEY_OPEN_BELOW_FRONT = True       # front key pocket runs out through the plates' lower edge: the strip under it (y -10..-8.8,
                                     # z 153.4..154.84) was 1.44 mm under its reliefs (0.99 with corner reliefs, walls) and its top
                                     # a print ceiling 0.05 mm under the boss (support on a mating face, 15.8 mm2); no room to
                                     # lower it (knee case top + 0.4), and the bosses key on their flat sides only
RF5_HUB_FLOOR_ROUND = 1.0            # the hub pocket's floor corner, rounded in its cutter (2.3 mm from the hub at r 6.8)
RF5_ROOT_GUSSET = 3.0                # leg of the gusset between the plate's underside and the front arm's inner face (T-8xkzgx)
RF5_NECK_PAD = 1.1                   # above its hub the front arm, and the plate's front end with it, stand this much further forward (T-8xkzgx:
                                     # the horn arm alone carries the roll stall; its neck 10.5 x 4.0 read 1.3): over the hip's whole pitch and
                                     # roll range the thigh shell and the yaw link stay 2.5 mm in front of the old face
RF5_NECK_RAMP_Z = (202.3, 203.8)     # ... on a slope over these z
RF5_HUB_FLAT_FILLET = 5.0            # inside corner of the front hub flat at the neck's inboard edge (the flat cut it sharp,
                                     # FEM peak 81-98 MPa there)
RF5_GUSSET_ENDS_R = [3.0, 2.0]       # 2D fillet radii at the gusset's foot (convex) and at the plate face (concave): the rear
                                     # chamfer crosses the foot; at 1.5 its cut through the round left 2 edges OCC would not
                                     # round (2026-11-29: 0.4 and 3.0 both round every edge, 3.0 the calmer)
RF5_SLOT_FLOOR_R = 0.3             # the rear stub slot cutter's floor edges (rf5_stub_slot): the slot is 0.75 mm deep
RF_BORE_MIN_SPAN_DEG = 150.0         # rf_edge_classifier: a hole face spans at least this (bores >= 180, teardrops
                                     # 270); the 90 deg quarter cylinders of rounds and 2D profile fillets (r 0.15-5) are not holes
RF_TEAR_ROOF_R = 0.3                 # the two roof corners of a teardrop bore, in its section (rf_teardrop)
RF_WINDOW_AVOID_R = 1.0              # the corners where a plate floor's window keeps out of a shell post's foot, in its outline
RF4_EDGE_CONVEX = 0.25               # Stage 4's convex 3D rounds (RF_EDGE_ROUND[1] stays its concave): one radius on every convex
                                     # chain, so the chains meet at their corners in spherical blends (0.4 met the posts' 0.25 rims)
RF4_SLOPE_CORNER_R = 1.0             # the fill round in the reflex corner of the end block's slope and the inboard wall / plate ends
RF4_MEDIAL_R = 0.4                   # Stage 4's medial end, convex and concave (rf_round_once radii; one call builds at 0.35-0.5)
RF_POST_FOOT_R = 0.25                # the round where a shell post meets its plate and the plate's outer-face rim (rf_round_once
                                     # radii): the posts stand 0.55-0.73 mm from the plates' ends (x 40.4 / 71.6), too close for the
                                     # part's 0.75 + 0.4 (OCC crashed on it, T-p7jf7p); 0.25 + 0.25 leaves 0.05
RF_POST_KINK_R = 2.0                 # the kinks where a shell post's block meets its round section, in the section (rf_post_body)
RF_BORE_END_R = 0.3                  # the blind ends of the shell posts' screw bores, rounded in the cutter (rf_blind; under the
                                     # rear bores' 0.38 mm depth into the plate)


def rf5_set_stack(span: float) -> dict:
    """The clamp stack of a Stage 5 screw from its head seat to the clamp face (span, mm) in hardware-set items only
    (T-nbjes7): one or two set tubes (M3 lengths), at most one ISO 7092 M3 washer and one DIN 988 shim, summing to the span
    within 0.01 mm; the fewest items, then the fewest tube pieces. -> dict(tubes [mm, clamp face first], washer mm, shim mm)."""
    Ls = HS.load()["tubes"]["lengths_mm"]
    tubes = [(L,) for L in Ls] + [(a, b) for i, a in enumerate(Ls) for b in Ls[:i + 1]]
    best = None
    for t in tubes:
        for w in (0.0, RF5_WASHER["thickness_mm"]):
            for sh in (0.0, *RF5_SHIMS):
                if abs(sum(t) + w + sh - span) <= 0.01:
                    key = (len(t) + (w > 0) + (sh > 0), len(t))
                    if best is None or key < best[0]:
                        best = (key, dict(tubes=list(t), washer=w, shim=sh))
    if best is None:
        raise ValueError(f"no hardware-set stack fills a {span:.3f} mm Stage 5 span")
    return best[1]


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
    sleeve still seats on the circle below the two tangent points (270 deg); the roof's two corners rounded RF_TEAR_ROOF_R
    in the section (no sharp edge inside the bore)."""
    from build123d import Plane
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.asarray(up, float); u = u - d * float(u @ d); u /= np.linalg.norm(u)
    v = np.cross(u, d)                                 # (v, u, d) right-handed: v = the section's x, u its y
    h = r + (RF5_TEAR_TOP if top is None else top)     # roof height; flank half-width there: r * sqrt(2) - h
    w = r * math.sqrt(2.0) - h
    k = r / math.sqrt(2.0)
    sec = (Circle(r) + Polygon((0.0, 0.0), (k, k), (w, h), (-w, h), (-k, k), align=None)).clean().faces()[0]
    sec = fillet_2d_face(sec, RF_TEAR_ROOF_R, skip_xy=[(k, k), (-k, k)])
    f = Plane(origin=tuple(map(float, a)), x_dir=tuple(map(float, v)), z_dir=tuple(map(float, d))) * sec
    return Solid.extrude(f, Vector(*map(float, b - a)))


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


def rf_current_step_all(name: str) -> Shape:
    """Every solid of a part of the current assembly (shell-pass manifest), placed in the current frame (the knee case's
    STEP is several solids; its largest is only x 32.4..48.55 of the case's 32.4..76.15)."""
    import json
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from infra.storage.blob_store import ensure
    from build123d import import_step, Location
    p = {q["name"]: q for q in json.loads(RF_SHELL_PASS.read_text())["parts"]}[name]
    sh = import_step(str(ensure(ROOT / (p.get("native_step") or p.get("native_step_unmodified")))))
    off = p.get("native_step_offset_mm") or [0.0, 0.0, 0.0]
    return Compound(children=[s.moved(Location(tuple(float(v) for v in off))) for s in sh.solids()])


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
    y = y_root. The bosses are drafted, so the root is the largest section.
    The section is cut from the case solids whose box reaches the slab (the rest add nothing inside it) and kept for the same
    case and y: the thigh cut its 18 sections of each root from the whole case 3 times, 44 of 99 s (design kit section 6, item 31)."""
    for c, y, face in _RF_BOSS_SECTIONS:
        if y == y_root and c.wrapped.IsSame(case.wrapped):
            return face
    lo, hi = np.array([30.0, y_root - 0.01, 140.0]), np.array([80.0, y_root + 0.01, 184.0])      # below the shaft stub
    boxes = next((b for c, b in _RF_CASE_BOXES if c.wrapped.IsSame(case.wrapped)), None)
    if boxes is None:                     # OCC's quick box (it encloses the solid; the optimal one took 43 s over the calls)
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        boxes = []
        for s in case.solids():
            bb = Bnd_Box()
            BRepBndLib.Add_s(s.wrapped, bb)
            boxes.append((s, np.array(bb.Get()[:3]), np.array(bb.Get()[3:])))
        _RF_CASE_BOXES.append((case, boxes))
    near = [s for s, b0, b1 in boxes if np.all(b0 <= hi) and np.all(b1 >= lo)]
    if not near:
        raise ValueError("no case solid reaches the section")          # as max() over no faces: past the boss tip
    sl = occ_common(Compound(children=near), occ_box(*map(float, (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))))
    fs = [f for f in sl.faces() if abs(f.normal_at(f.center()).Y) > 0.99 and abs(f.center().Y - (y_root - 0.01)) < 1e-3]
    big = max(fs, key=lambda f: f.area)
    out = Face(big.outer_wire())
    _RF_BOSS_SECTIONS.append((case, y_root, out))
    return out


_RF_BOSS_SECTIONS = []    # rf_ear_boss_outline: (case, y_root, outline) already cut
_RF_CASE_BOXES = []       # rf_ear_boss_outline: (case, [(solid, box min, box max)])


def rf_key_pocket(case: Shape, y_root: float, y_in: float, y_floor: float, grow: float | None = None,
                  relief_up: bool = False, roof_deg: float | None = None, open_below: bool = False, avoid=()) -> Solid:
    """Pocket for an ear boss: the bounding rectangle (x, z) of its root outline grown by RF_KEY_CLEAR per side (or by
    `grow`, negative = inside; a lightening window, corners rounded 2.0), square with dog-bone reliefs RF_KEY_RELIEF_R at
    the lower corners (the flat sides key, the corners stay clear), from y_in (inside the case envelope) to y_floor, open
    upward. A box, not the outline offset: the offset outline's edges make the part unmeshable for gmsh. relief_up: each
    relief is centred RF_KEY_RELIEF_R above its corner (the corner on the circle, the floor runs into it tangentially), so
    it cuts into the side wall only and not below the floor. roof_deg: the lower wall, a print ceiling (up -z), is a roof
    instead of a flat: from RF_KEY_CLEAR under the boss at both corners it falls at roof_deg from level to the middle, so it
    prints without support and keeps the corners' walls over the case-ear sleeve bores below them (a flat floor out of the
    0.3 mm mating band left 0.90 mm there; M-92z2jd). open_below: the pocket runs out through the plates' lower edge RF_PLATE_Z0 (no lower wall, no
    lower corners, no reliefs). avoid ((x, z, r) circles, a window only): the window keeps out of them, the corners that
    leaves rounded RF_WINDOW_AVOID_R in its outline (cut as solids they left sharp corners, T-p7jf7p)."""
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
    if grow is None and open_below:
        z0 = RF_PLATE_Z0 - 1.0
    if grow is not None:     # a lightening window: stays 3 mm under the plates' upper edge (the hub keep-out arc)
        z1 = min(z1, RF_AZ - (RF_ROLL_HUB_R + RF_YELLOW_MARGIN) - 3.0)
    else:                    # the key pocket runs out through the plate's upper edge: the cage rises onto the hanging
        z1 = RF_AZ           # case from below (+z), so the bosses must pass up the pockets (a closed top blocked it)
    ya, yb = min(y_in, y_floor), max(y_in, y_floor)
    if grow is not None:
        f = Pos(0.5 * (x0 + x1), 0.5 * (z0 + z1)) * RectangleRounded(x1 - x0, z1 - z0, 2.0)
        for (cx, cz, cr) in avoid:
            f = f - Pos(cx, cz) * Circle(cr)
        f = max(f.clean().faces(), key=lambda q: q.area)
        if avoid:
            f = fillet_2d_face(f, RF_WINDOW_AVOID_R, r_inner=RF_WINDOW_AVOID_R)
        return extrude_xy_to_y(f, ya, yb)
    # key pocket: square corners with dog-bone reliefs at the two lower ones. The bosses' lower corners are sharp at their
    # tips and r < 1 at the root, so the old r 1.0 pocket corners cut into them (exact OCC common 0.05 + 0.07 mm3, front / rear)
    # a relief that would reach within 0.15 mm of (or past) the inboard wall's face (the case-envelope cut, x_env): the pocket
    # side runs out to that face instead (coplanar, no relief there): the STS3250's wider rear boss put the relief 0.014 mm
    # past it (a 0.002 mm2 face and a 0.22 mm micro-edge)
    if open_below:
        return occ_box(x0, x1, ya, yb, z0, z1)
    x_env = RF_IN_WALL_X[1]
    xs = [x0, x1]
    if x0 - RF_KEY_RELIEF_R < x_env + 0.15:
        x0, xs = x_env, [x1]
    zc = z0 + (RF_KEY_RELIEF_R if relief_up else 0.0)
    if roof_deg:
        return rf_roof_pocket(x0, x1, z0, z1, ya, yb, xs, zc, roof_deg, y_end=y_floor)
    box = occ_box(x0, x1, ya, yb, z0, z1)
    return largest_solid(fuse_all([box] + [occ_cyl((xc, ya, zc), (xc, yb, zc), RF_KEY_RELIEF_R) for xc in xs]))


def rf_roof_pocket(x0: float, x1: float, z0: float, z1: float, ya: float, yb: float, xs: list, zc: float, roof_deg: float,
                   y_end: float) -> Solid:
    """A key pocket whose lower wall is a roof, rounded by construction: one XZ outline (the pocket rectangle, its
    reliefs and the roof triangle from the corners (x0 / x1, z0) down to the middle), its apex and the two kinks where the
    reliefs run into the roof rounded in 2D (RF_ROOF_ROUND), extruded along y, and the cutter's edges on its end face at
    y_end (all of them: a round that stops above the corners leaves sharp run-outs) rounded RF_ROOF_END_ROUND, so the part's concave edges where the roof meets the pocket's end wall
    come rounded too. Fillets on the part itself were rejected as unsound there (_rf_sound, 2026-11-30)."""
    xm, d = 0.5 * (x0 + x1), 0.5 * (x1 - x0) * math.tan(math.radians(roof_deg))
    f = Pos(0.5 * (x0 + x1), 0.5 * (z0 + z1)) * Rectangle(x1 - x0, z1 - z0) + Polygon((x0, z0), (xm, z0 - d), (x1, z0), align=None)
    for xc in xs:
        f = f + Pos(xc, zc) * Circle(RF_KEY_RELIEF_R)
    f = f.clean().faces()[0]
    keep = [(xm, z0 - d)] + [(xc, z0) for xc in (x0, x1)]                    # the vertices to round
    skip = [(v.X, v.Y) for v in f.vertices() if min((v.X - a) ** 2 + (v.Y - b) ** 2 for a, b in keep) > 0.05]
    f = fillet_2d_face(f, RF_ROOF_ROUND, skip_xy=skip, r_inner=RF_ROOF_ROUND)
    cut = extrude_xy_to_y(f, ya, yb)
    end = [e for e in cut.edges() if abs(e.center().Y - y_end) < 1e-6]
    try:
        cut = cut.fillet(RF_ROOF_END_ROUND, end)
    except Exception as ex:
        raise RuntimeError(f"rf_roof_pocket: end-face round of the roof cutter failed ({ex})")
    assert cut.is_valid and _rf_sound(cut.wrapped), "rf_roof_pocket: unsound cutter"
    return cut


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
    """y of the tip-side face of a shell post's nut pocket (the face the nut bears on under pull-off): the tip wall is as thick
    as the set tube it carries (hardware set, T-nbjes7: the longest set length within the pocket's nominal place, so the
    pocket only grows toward the tip; front 2.5 -> 2.0, the nut 0.5 nearer the tip)."""
    nominal = nut + (0.10 + RF_NUT_POCKET_H) * (-1.0 if nut > tip else 1.0)
    ss = HS.tube("M3", abs(nominal - tip))
    return tip + math.copysign(ss["length"] * ss["pieces"], nominal - tip)


def rf_post_insert(p0, p1) -> Solid:
    """The brass heat-set insert of a rear shell post (hardware set M3 x 4) as a solid: a tube of its hole diameter
    RF_POST_INSERT_HOLE_D with the M3 minor diameter as bore, from the post tip p0 (flush) inward to p1 (as the neck
    anchor's and head unit's inserts are modelled)."""
    a, b = np.array(p0, float), np.array(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), RF_POST_INSERT_HOLE_D / 2.0),
                                 [occ_cyl(tuple(a - 0.5 * d), tuple(b + 0.5 * d), RF_M3_MINOR_D / 2.0)]))


def rf_sleeve(p0, p1, r: float = None, ri: float = None) -> Solid:
    """Steel sleeve dia 2 r (default RF_SLEEVE_R), bore 2 ri (RF_SLEEVE_BORE_R), from p0 to p1."""
    r, ri = (RF_SLEEVE_R if r is None else r), (RF_SLEEVE_BORE_R if ri is None else ri)
    import numpy as _np
    a, b = _np.array(p0, float), _np.array(p1, float)
    d = (b - a) / _np.linalg.norm(b - a)
    return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), r),
                                 [occ_cyl(tuple(a - 0.5 * d), tuple(b + 0.5 * d), ri)]))


def rf_post_nut_pocket(px: float, pz: float, y_a: float, y_b: float) -> Solid:
    """Captive M3 nut pocket of a shell post (common.make_captive_nut_pocket's U-slot, open +z, along y), with the slot's
    lower corners at (+-3.38, -0.9) instead of (+-3.38, -1.6): those corners came within 1.06 mm of the post's r 4.8 skin
    (walls check, under two lines of the 0.6 nozzle); now >= 1.3 mm, the ISO 4032 nut still clears every pocket face by 0.2.
    It runs from the tip wall's nut face y_a to the rib face y_b (front y -16.35 to -12.95, 3.40 mm
    with the 2 mm tip sleeve). The screw pulls the nut against the tip wall."""
    cx, cz = float(px), float(pz)
    t = RF_PLATE_TOP + 1.0 - cz            # open up through the post's block and out of the bed (rf_post_body)
    pts = [(3.38, t), (-3.38, t), (-3.38, -0.9), (-1.69, -2.95), (1.69, -2.95), (3.38, -0.9)]
    f = fillet_2d_face(Polygon(*[(cx + u, cz + v) for u, v in pts], align=None).faces()[0], 0.45,
                       skip_xy=[(cx + 3.38, cz + t), (cx - 3.38, cz + t)])
    return extrude_xy_to_y(f, min(y_a, y_b), max(y_a, y_b))


def rf_post_body(px: float, pz: float, y_tip: float, y_nut: float, y_in: float) -> Solid:
    """Shell post (RF_POST_R about (px, pz), along y) from its tip face y_tip into the plate (y_in), one section all along:
    the round and a block up to the bed plane RF_PLATE_TOP (print up -z), as wide as the round is where the walls beside the
    captive nut's slot (half width 3.38) are two lines of the 0.6 nozzle, 1.24 mm (chord half width 4.62 at
    rf_post_flat_z), so the post stands on the bed on a 9.2 mm wide foot; the 16 deg kinks where the block's sides meet the
    round rounded RF_POST_KINK_R in the section, its corners on the bed sharp. The nut's slot (rf_post_nut_pocket) runs up
    through the block out of the bed, its walls 1.24 thick. Round by construction (T-p7jf7p): before, the nut span had the
    round cut flat at that height and the tip wall the block; the flat's rounds and the block's sides met the round at one
    point and left slivers on the nut face, and the flat's 0.24 mm between its round and the slot blocked the post's foot
    round. y_nut is unused (the section is the same either side of the nut)."""
    r, z_cut = RF_POST_R, rf_post_flat_z(pz)
    w = math.sqrt(r ** 2 - (z_cut - pz) ** 2)       # the round's half width at z_cut: the block's sides meet it there
    sec = ((Pos(px, pz) * Circle(r)) + (Pos(px, 0.5 * (pz + RF_PLATE_TOP)) * Rectangle(2.0 * w, RF_PLATE_TOP - pz))).clean()
    sec = fillet_2d_face(max(sec.faces(), key=lambda f: f.area), RF_POST_KINK_R, r_inner=RF_POST_KINK_R,
                         skip_xy=[(px - w, RF_PLATE_TOP), (px + w, RF_PLATE_TOP)])
    return extrude_xy_to_y(sec, y_tip, y_in)


def rf_post_flat_z(pz: float) -> float:
    """Height where the round meets the block before blending, leaving two print lines beside the slot."""
    return pz + math.sqrt(RF_POST_R ** 2 - (3.38 + 1.24) ** 2)


def rf_blind(cutter: Solid, p_end, axis, r: float) -> Solid:
    """A bore cutter with the edges of its blind end (the planar face at p_end, normal along axis) rounded r: the bore's
    floor comes out rounded by construction."""
    p, d = np.asarray(p_end, float), np.asarray(axis, float) / np.linalg.norm(axis)
    cutter = rf_unify(cutter)                 # one end face (the bore's disc and the roof prism's end merged)
    es = [e for e in cutter.edges() if all(abs(float((np.array(v.to_tuple()) - p) @ d)) < 1e-6 for v in e.vertices())]
    for rr in (r, 0.6 * r, 0.3 * r):
        try:
            return cutter.fillet(rr, es)
        except ValueError:
            pass
    raise ValueError(f"rf_blind: no round of the bore end at {p.tolist()}")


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
    """Head seat (x) of the lateral knee screws: RF_LAT_SEAT_X, fixed (2026-12-04). It used to follow the thigh shell's inner
    wall (head top RF_SHELL_CLEAR inside it); since the shell is fitted tight round what it covers, knee screw heads
    included, the seat is the input and the shell follows it (the approved place, x 74.471)."""
    return RF_LAT_SEAT_X


def rf_med_seat_x() -> float:
    """Head seat (x) of the medial knee screws: the mirror of rf_lat_seat_x() about the knee case's mid-plane (midway
    between its medial and lateral clamp faces RF_KNEE_FACE_X / RF_KNEE_LAT_FACE_X), so both wings hold the same set tube
    and take the same screw (hardware set, T-nbjes7: mirrored about the hole openings, 0.007 mm off the faces, the medial
    span read 1.986, under the 2 mm set tube)."""
    return round(RF_KNEE_FACE_X - (rf_lat_seat_x() - RF_KNEE_LAT_FACE_X), 3)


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
            span = float(abs(p_out[k] - p_in[k]))
            ss = HS.tube(h["thread"], span)
            p_face, p_out = p_out, p_in.copy()          # the sleeve: flush on the clamp face, a set tube long (T-nbjes7);
            p_out[k] = p_in[k] + math.copysign(ss["length"] * ss["pieces"], f_out - f_in)   # the head seats on its end
            rows.append(dict(group=g, hole_id=h["hole_id"], opening=np.round(o, 3).tolist(), axis_out=np.round(ax, 4).tolist(),
                             depth_mm=h["depth_mm"], thread=h["thread"], reference_engagement_mm=h["reference_engagement_mm"],
                             mate="roll_case" if g.startswith("A13") else "knee_ST3025_case",
                             head=np.round(p_out, 3).tolist(), sleeve=[np.round(p_out, 3).tolist(), np.round(p_in, 3).tolist()],
                             sleeve_shop=ss, face=np.round(p_face, 3).tolist(),
                             stack_from_opening_mm=round(float(abs(p_out[k] - o[k])), 3)))
    return rows


def rf_bolts_used() -> dict:
    """(x, z) of the roll-case ear screws in use (defined holes), per face."""
    r = rf_screws()
    return {"front": [(s["opening"][0], s["opening"][2]) for s in r if s["group"] == "A13_roll_case_front"],
            "rear": [(s["opening"][0], s["opening"][2]) for s in r if s["group"] == "A13_roll_case_rear"]}


def rf_knee_mid_x() -> float:
    """x of the knee case's mid-plane: midway between its medial and lateral defined hole openings (the two knee wings
    mirror each other about it, owner 2026-11-20)."""
    H = rf_defined_holes_cached()
    return 0.5 * (float(np.mean([h["opening"][0] for h in H["knee_case"]])) + float(np.mean([h["opening"][0] for h in H["knee_case_lateral"]])))


def rf_knee_wing_xz(side: str) -> list[tuple[float, float]]:
    """XZ outline of a knee wing. Lateral (an L): the bridge over the knee case top from inside the outboard wall, the cheek
    from the case face RF_KNEE_LAT_FACE_X to the head-seat plane rf_lat_seat_x() below RF_LAT_BAND, chamfered out to the
    band face, chamfered in to the plates' end plane at the bridge top (rf_lat_cheek_section_xz). Medial: the cheek alone,
    the same section mirrored about the knee mid-plane (rf_knee_mid_x) from the medial case face RF_KNEE_FACE_X up into the
    medial end block (rf_med_block_xz), which takes the bridge's place."""
    xm = rf_knee_mid_x()
    sec = rf_lat_cheek_section_xz()[1:6]          # (xf, 120), (xf, zc), (xf + c, zc + c), (xf + c, zu), (xw, z_bridge_top)
    z0, z1 = RF_PLATE_Z0, RF_BRIDGE_Z1
    if side == "lat":
        x_in = RF_OUT_WALL_X[0] + 1.0
        out = [(x, z) for x, z in sec[1:]]
        xf = out[0][0]
        return [(x_in, z0), (RF_KNEE_LAT_FACE_X, z0), (RF_KNEE_LAT_FACE_X, RF_CHEEK_Z0), (xf, RF_CHEEK_Z0), *out, (x_in, z1)]
    xf = rf_med_seat_x()                              # the mirror of the lateral seat plane (the medial sleeves end in it)
    out = [(xf, sec[1][1]), (xf - (sec[2][0] - sec[1][0]), sec[2][1])]   # seat plane, chamfer out to the band face
    xb = out[1][0]
    # the wing's top runs into the block, under the round (2.0, rf_med_block_xz) where the block's slope leaves its outer face
    # (x xb, z zs): 1 mm, or 0.3 mm under the round's foot where that is lower (the 2 mm set-tube wing moved xb 0.69 out and the
    # round's foot to z 154.37, onto the old z0 + 1 top: three micro-edges there)
    zs = RF_BRIDGE_Z1 - (RF_KNEE_FACE_X - xb)
    zt = min(z0 + 1.0, zs - 2.0 * math.tan(math.radians(22.5)) - 0.3)
    return [(RF_KNEE_FACE_X, zt), (RF_KNEE_FACE_X, RF_CHEEK_Z0), (xf, RF_CHEEK_Z0), *out, (xb, zt)]


def rf_med_block_xz() -> list[tuple[float, float]]:
    """XZ section of the medial end block (across the cage's whole width, plate outer face to plate outer face): its outer
    face the medial cheek's band face (the plates end in it), from the plates' lower edge up to where a 45 deg slope through
    (the medial case face, RF_BRIDGE_Z1) starts (the lateral bridge's height at the case face), the slope up-in to the
    inboard wall's outer face, then into the wall. A slope, not a flat top: a flat top between the cheek and the wall
    printed as a 171 mm2 floating ceiling (print up -z)."""
    z0 = RF_PLATE_Z0
    xb = rf_knee_wing_xz("med")[-1][0]
    xw, x_in = RF_IN_WALL_X[0], RF_IN_WALL_X[0] + 1.5
    zs = RF_BRIDGE_Z1 - (RF_KNEE_FACE_X - xb)
    zw = zs + (xw - xb)
    return [(xb, z0), (x_in, z0), (x_in, zw), (xw, zw), (xb, zs)]


def rf_bed_chamfer_mouth(pocket: Solid, c: float) -> Solid:
    """45 deg chamfer cutter of size c round a pocket's mouth on the bed plane RF_PLATE_TOP (print up -z; elephant foot on
    the faces a mate keys on): a frustum from the pocket's plan rectangle c under the bed to that rectangle grown by c on the
    bed."""
    sl = occ_common(pocket, occ_box(-1e3, 1e3, -1e3, 1e3, RF_PLATE_TOP - 0.6, RF_PLATE_TOP - 0.5)).bounding_box()
    x0, x1, y0, y1 = sl.min.X, sl.max.X, sl.min.Y, sl.max.Y

    def rect(g, z):
        return Wire.make_polygon([(x0 - g, y0 - g, z), (x1 + g, y0 - g, z), (x1 + g, y1 + g, z), (x0 - g, y1 + g, z)], close=True)
    return Solid.make_loft([rect(0.0, RF_PLATE_TOP - c), rect(c + 0.01, RF_PLATE_TOP + 0.01)])


def rf_plate_x() -> tuple[float, float]:
    """x span of the ear plates: from the medial end block's outer face (rf_med_block_xz) to the outboard wall's outer face
    (each plate's end runs on in that plane; the lateral wing's upper chamfer ends there)."""
    return rf_med_block_xz()[0][0], RF_OUT_WALL_X[1]


def build_stage4_thigh_roll_flip(side: str) -> tuple[Solid, list[Solid]]:
    """Stage 4 thigh, the H-cage (design kit section 3: an H, owner 2026-11-19 / M-hh3cae), rounded by construction.
    Kit pattern: two flat ear plates on the roll case's ear faces (front / rear, 2 lower ear screws each, the upper edge an
    arc band's outline about the roll axis under the swept Stage 5 arms, rf_yellow_keepout_xz), an inboard and an outboard
    wall on the case's end faces (a ring round the case, each with a rounded window), and two knee wings that mirror each
    other about the knee case's mid-plane (rf_knee_wing_xz: a bridge over the knee case top from the wall, a flat cheek down
    the case's end face, 2 screws each into the knee case's defined holes, heads on the cheek's flat seat face); 4 shell
    posts with captive nuts on the plates. Every screw at its defined hole through a pressed steel sleeve.
    Built as plain flat members (2D outlines with plan radii, extruded), fused, the non-bore features cut, then every edge
    rounded in one fillet call (rf_round_once: r RF4_EDGE_CONVEX convex, RF_EDGE_ROUND[1] concave, design radii at the medial
    end and the shell posts' feet) except the edges that have a job (rf_edge_classifier: bed, mating faces, press lands,
    bore floors, the captive nut's pocket); the sleeve bores are cut last and their rims rounded in one more call."""
    if side == "L":
        r_res, r_slv = _RF_BUILT.get("stage4") or build_stage4_thigh_roll_flip("R")
        return mirror_x(r_res), [mirror_x(s) for s in r_slv]
    yf_in, yr_in = RF_Y_F_IN, RF_Y_R_IN
    yf_o, yr_o = RF_Y_F_OUT - RF_RIB_F, RF_Y_R_OUT + RF_RIB      # the plates' outer faces (plate + rib as one flat plate)
    z0 = RF_PLATE_Z0
    xw0, xw1 = RF_OUT_WALL_X
    xp0, xp1 = rf_plate_x()
    case = rf_case_turned()

    # 1. ear plates: XZ outline, the upper edge cut back under the swept Stage 5 arms (plan radius 2.5 there); the four
    #    corners square: the walls end in them (rounded with the part's 3D edges)
    #    inboard the plates end on the medial end block's 45 deg slope and the inboard wall's outer face (owner 2026-12-04: the
    #    plates' ends standing up inboard of the wall were two fins that kept the shell's inboard top away from the motor)
    mb = rf_med_block_xz()
    (xb_, zs_), (xw_, zw_) = mb[4], mb[3]
    pl = Polygon((xp0, z0), (xp1, z0), (xp1, RF_PLATE_TOP), (xw_, RF_PLATE_TOP), (xw_, zw_), (xb_, zs_), align=None)
    pl_face = fillet_2d_face(max((pl - rf_yellow_keepout_xz()).clean().faces(), key=lambda f: f.area), 2.5,
                             skip_xy=[(xp1, RF_PLATE_TOP), (xw_, RF_PLATE_TOP), (xw_, zw_), (xb_, zs_), (xp0, z0), (xp1, z0)])

    def block_corner(f):
        """the plate's corner where the end block's slope leaves its outer face, rounded as the block's (2.0): sharp, it stood
        out of the block's round as a 0.09 mm2 sliver OCC could not round (T-p7jf7p)"""
        keep = [(v.X, v.Y) for v in f.vertices() if (v.X - xb_) ** 2 + (v.Y - zs_) ** 2 > 0.05]
        return fillet_2d_face(f, 2.0, skip_xy=keep)
    pl_face = block_corner(pl_face)
    plate_f = extrude_xy_to_y(pl_face, yf_o, yf_in)
    # the rear plate reaches lower (RF_REAR_PLATE_Z0: nothing passes under it; the rear case-ear sleeves' press spacer annulus)
    z0r = RF_REAR_PLATE_Z0
    plr = Polygon((xp0, z0r), (xp1, z0r), (xp1, RF_PLATE_TOP), (xw_, RF_PLATE_TOP), (xw_, zw_), (xb_, zs_), align=None)
    plr_face = fillet_2d_face(max((plr - rf_yellow_keepout_xz()).clean().faces(), key=lambda f: f.area), 2.5,
                              skip_xy=[(xp1, RF_PLATE_TOP), (xw_, RF_PLATE_TOP), (xw_, zw_), (xb_, zs_), (xp0, z0r), (xp1, z0r)])
    plate_r = extrude_xy_to_y(block_corner(plr_face), yr_in, yr_o)

    # 2. walls on the case's end faces (YZ outline, 1 mm into each plate, top 1 mm under the plates' top: off the bed next to
    #    the case), each with a rounded window
    def wall(x0, x1, win_zc, win_wh):
        f = Polygon((yf_in - 1.0, z0), (yr_in + 1.0, z0), (yr_in + 1.0, RF_OUT_WALL_TOP), (yf_in - 1.0, RF_OUT_WALL_TOP), align=None).faces()[0]
        f = (f - Pos(0.5 * (yf_in + yr_in), win_zc) * RectangleRounded(*win_wh, min(3.5, 0.5 * min(win_wh) - 0.25)).faces()[0]).clean().faces()[0]
        return extrude_xy_to_x(f, x0, x1)
    wy, wz0, wz1 = RF_IN_WINDOW
    wall_in = wall(RF_IN_WALL_X[0], RF_IN_WALL_X[1], 0.5 * (wz0 + wz1), (wy, wz1 - wz0))
    wall_out = wall(xw0, xw1, RF_BRIDGE_Z1 + 1.0 + RF_OUT_WINDOW[1] / 2, RF_OUT_WINDOW)

    # 3. knee wings: the cheek's YZ outline (front flush with the front plate's inner face, the shin chamfer at the rear-lower
    #    corner) across the wing's XZ L; plan corners 2.0 on the chamfers of the L (the cheek's lower outer corner, 1.26 mm
    #    thick, is left to the 3D rounds)
    cy0, cy1 = RF_CHEEK_Y
    wings = []
    for sd in ("lat", "med"):
        xz = rf_knee_wing_xz(sd)
        keep = [xz[0], xz[1], xz[2], xz[3], xz[-2], xz[-1]] if sd == "lat" else [xz[0], xz[1], xz[2], xz[-1]]
        lf = fillet_2d_face(Polygon(*xz, align=None).faces()[0], 2.0, skip_xy=keep)
        x_lo, x_hi = min(x for x, _ in xz) - 1.0, max(x for x, _ in xz) + 1.0
        wings.append(largest_solid(occ_common(extrude_xy_to_x(rf_cheek_face(cy0, cy1, RF_CHEEK_Z0, RF_BRIDGE_Z1), x_lo, x_hi),
                                              extrude_xy_to_y(lf, cy0, cy1))))
    # the medial end block (rf_med_block_xz) across the whole cage width: the plates end in its outer face; the corner where
    # the slope leaves the outer face rounded 2.0 in the section
    bx = rf_med_block_xz()
    wings.append(extrude_xy_to_y(fillet_2d_face(Polygon(*bx, align=None).faces()[0], 2.0, skip_xy=bx[:4]), yf_o, yr_o))

    # 4. shell posts (thigh covers) on the plates' outer faces: outer shape and tips unchanged
    posts, post_cut, nut_boxes = [], [], []
    for (px, pz), tip, nut in RF_POSTS:
        nf = rf_post_nut_face(tip, nut)
        posts.append(rf_post_body(px, pz, tip, nf, yf_o + 0.3))
        post_cut.append(rf_post_nut_pocket(px, pz, nf, yf_o))
        nut_boxes.append(((px, nf, pz)))
    for (px, pz), tip, nut in RF_POSTS_R:
        if RF_POST_INSERT_REAR:          # the insert post: round from the tip into the plate, no nut pocket
            posts.append(rf_post_body(px, pz, tip, yr_o - 0.3, yr_o - 0.3))
            continue
        nf = rf_post_nut_face(tip, nut)
        posts.append(rf_post_body(px, pz, tip, nf, yr_o - 0.3))
        post_cut.append(rf_post_nut_pocket(px, pz, nf, yr_o))
        nut_boxes.append(((px, nf, pz)))

    # 5. the non-bore features: ear-boss key pockets (the bosses key the roll torque) with lightening windows through their
    #    floors (cut before the posts are fused: a post stands over part of a window), the posts' captive-nut pockets, the
    #    45 deg bed chamfer along the plates' inner top edges on the case-ear faces (elephant foot on the mating face)
    # the reflex corner where the end block's slope meets the inboard wall's outer face and the plates' ends (x xw_, z zw_),
    # across the whole width: rounded RF4_SLOPE_CORNER_R by a fill strip (a 2D fillet's area, extruded along y), so the plates'
    # rims run on round it in one tangent chain (a concave edge there met their convex rims at two mixed corners)
    k = math.tan(math.radians(67.5))
    t_c, d_c = RF4_SLOPE_CORNER_R / k, RF4_SLOPE_CORNER_R / math.sin(math.radians(67.5))
    bis = np.array([-1.0 / math.sqrt(2.0), 1.0 - 1.0 / math.sqrt(2.0)]); bis /= np.linalg.norm(bis)
    cc = np.array([xw_, zw_]) + d_c * bis
    fill = (Polygon((xw_, zw_), (xw_, zw_ + t_c), (xw_ - t_c / math.sqrt(2.0), zw_ - t_c / math.sqrt(2.0)), align=None)
            - Pos(*cc) * Circle(RF4_SLOPE_CORNER_R)).clean()
    corner_fill = extrude_xy_to_y(max(fill.faces(), key=lambda f: f.area), yf_o, yr_o)
    post_clear = [(px, pz, RF_POST_R + 1.24) for (px, pz) in CFG["RF_POST_XZ"]]
    body = cut_all(fuse_all([plate_f, plate_r, wall_in, wall_out, *wings, corner_fill]), [
        rf_key_pocket(case, yf_in - 0.05, yf_in + 1.0, -10.0, open_below=RF_KEY_OPEN_BELOW_FRONT),
        rf_key_pocket(case, yr_in + 0.05, yr_in - 1.0, 25.5, relief_up=RF_KEY_RELIEF_UP_REAR, roof_deg=RF_KEY_FLOOR_ROOF_DEG),
        # the windows keep clear of the shell posts' feet (RF_POST_R + 2 lines of wall): a post stood half over a window
        *([] if RF_FLOOR_WINDOW_INSET is None else
          [rf_key_pocket(case, yf_in - 0.05, yf_in + 1.0, yf_o - 1.0, -RF_FLOOR_WINDOW_INSET, avoid=post_clear),
           rf_key_pocket(case, yr_in + 0.05, yr_in - 1.0, yr_o + 1.0, -RF_FLOOR_WINDOW_INSET, avoid=post_clear)])])
    body = fuse_all([largest_solid(body), *posts])
    c = RF_BED_EDGE_CHAMFER
    xa, xb = xp0 - 1.0, xp1 + 1.0
    cutters = [
        *post_cut,
        poly_prism_x([(yf_in + 0.01, RF_PLATE_TOP - c), (yf_in + 0.01, RF_PLATE_TOP + 0.01), (yf_in - c, RF_PLATE_TOP + 0.01)], xa, xb),
        poly_prism_x([(yr_in - 0.01, RF_PLATE_TOP - c), (yr_in + c, RF_PLATE_TOP + 0.01), (yr_in - 0.01, RF_PLATE_TOP + 0.01)], xa, xb),
        # and round the key pockets' mouths on the bed (the walls the ear bosses key on: their bed edges were unchamfered)
        *[rf_bed_chamfer_mouth(rf_key_pocket(case, *a), c) for a in ((yf_in - 0.05, yf_in + 1.0, -10.0),
                                                                     (yr_in + 0.05, yr_in - 1.0, 25.5))],
    ]
    raw = rf_unify(largest_solid(cut_all(body, cutters)))
    _RF_BUILT["stage4_raw"] = raw

    # 6. sleeves and their bores (cut after the rounds: their rims are the press lands): case-ear and knee screws through
    #    flat-topped teardrops toward the print direction, the shell posts' tip walls
    sleeves, bores = [], []
    screws = rf_screws()
    for s in screws:
        (ax_, ay_, az_), (bx_, by_, bz_) = s["sleeve"]
        a, b = np.array([ax_, ay_, az_]), np.array([bx_, by_, bz_])
        d = (b - a) / np.linalg.norm(b - a)
        ss = s["sleeve_shop"]
        bores.append(rf_teardrop(tuple(a - 1.5 * d), tuple(b + 1.0 * d), ss["od"] / 2.0, RF_PRINT_UP, top=RF_EAR_TEAR_TOP))
        if ss["recess"] > 1e-3:     # the head sinks onto the shorter shop sleeve: a counterbore from the part's face down to it
            bores.append(occ_cyl(tuple(a + 0.001 * d), tuple(a - (ss["recess"] + 1.0) * d), max(ss["od"] / 2.0, RF_HEAD_R) + RF_CBORE_CLEAR))
        sleeves.append(rf_sleeve(s["sleeve"][0], s["sleeve"][1], ss["od"] / 2.0, ss["id"] / 2.0))
    for (px, pz), tip, nut in RF_POSTS:
        nf = rf_post_nut_face(tip, nut)
        y_end = RF_Y_F_OUT + RF_POST_BORE_INTO_PLATE
        bores += [rf_blind(rf_teardrop((px, tip - 2.0, pz), (px, y_end, pz), 1.70, RF_PRINT_UP, top=RF_EAR_TEAR_TOP), (px, y_end, pz), (0, 1, 0), RF_BORE_END_R),
                  occ_cyl((px, tip - 2.0, pz), (px, nf + 0.01, pz), RF5_SLEEVE_R)]
        sleeves.append(rf_post_sleeve((px, tip, pz), (px, nf, pz)))
    for (px, pz), tip, nut in RF_POSTS_R:
        if RF_POST_INSERT_REAR:
            # the insert's hole from the tip RF_POST_INSERT_DEPTH in (the insert RF_POST_INSERT_LEN flush with the tip, the rest
            # takes the melt and the M3x6's point), its end rounded; the hole ends where the old screw bore did (0.38 into the
            # plate, 1.2 mm over the rear key pocket's floor at y 25.5)
            y_end = tip - RF_POST_INSERT_DEPTH
            bores.append(rf_blind(occ_cyl((px, tip + 2.0, pz), (px, y_end, pz), RF_POST_INSERT_HOLE_D / 2.0), (px, y_end, pz), (0, -1, 0),
                                  RF_BORE_END_R))
            sleeves.append(rf_post_insert((px, tip, pz), (px, tip - RF_POST_INSERT_LEN, pz)))
            continue
        nf = rf_post_nut_face(tip, nut)
        # the screw's free end: from the nut pocket (the tip wall's bore is the sleeve's) RF_POST_BORE_FREE beyond the nut face,
        # 0.38 mm into the plate (deeper it would open into the rear key pocket, to y 25.5): a round bore there, its end rounded
        # (a teardrop's flanks left 0.08 mm strips over so shallow a recess)
        y_end = nf - RF_POST_BORE_FREE
        bores += [rf_blind(occ_cyl((px, yr_o + 1.0, pz), (px, y_end, pz), 1.70), (px, y_end, pz), (0, -1, 0), RF_BORE_END_R),
                  occ_cyl((px, nf - 0.01, pz), (px, tip + 2.0, pz), RF5_SLEEVE_R)]
        sleeves.append(rf_post_sleeve((px, nf, pz), (px, tip, pz)))

    # the captive nuts' pockets: the flats and the seat the nut bears on stay sharp, up to where the slot runs out of the bed
    boxes = []
    for (px, nf, pz), y_plate in zip(nut_boxes, [yf_o] * len(RF_POSTS) + ([] if RF_POST_INSERT_REAR else [yr_o] * len(RF_POSTS_R))):
        boxes.append(((px - 3.43, min(nf, y_plate) - 0.05, pz - 3.0), (px + 3.43, max(nf, y_plate) + 0.05, RF_PLATE_TOP + 0.1), "captive_nut_pocket"))
    classify = rf_edge_classifier([case, rf_current_step_all("R_knee_ST3025_case"), *sleeves], RF_PRINT_UP, sleeves=sleeves,
                                  keep_boxes=tuple(boxes), bed_h=-RF_PLATE_TOP, r_outer=RF4_EDGE_CONVEX)
    feet = tuple(((px - RF_POST_R - 1.5, y - 0.2, pz - RF_POST_R - 1.5), (px + RF_POST_R + 1.5, y + 0.2, RF_PLATE_TOP + 0.1),
                  RF_POST_FOOT_R) for (px, pz) in CFG["RF_POST_XZ"] for y in (yf_o, yr_o))
    # the medial end (end block, plates' ends, knee wing, the rear plate's step): its outline steps (wing, plates, block at
    # three heights) meet in concave-convex corners, which OCC blends only at one radius for both kinds (0.35-0.5 build)
    medial = ((xp0 - 1.5, yf_o - 1.0, RF_CHEEK_Z0 - 1.5), (RF_KNEE_FACE_X + 1.35, yr_o + 1.3, zs_ + 1.3), RF4_MEDIAL_R)
    res = rf_round_once(raw, classify, "stage4 body", radii=feet + (medial,))   # valid before the bores: a cut into an invalid B-rep can fail
    res = rf_cut_checked(res, bores, "stage4")          # silently (2026-11-30: the post bores stayed 5 mm short)
    res = rf_round_once(res, classify, "stage4 bore rims", skip=tuple(RF_RUNOUTS["stage4 body"]))   # the bore rims
    _RF_BUILT["stage4"] = (res, sleeves)
    _RF_BUILT["stage4_sharp"] = rf_sharp_report(res, classify)          # the left part mirrors this one (no second build)
    return res, sleeves


def build_stage5_pitch_to_roll_roll_flip(side: str) -> tuple[Solid, list[Solid]]:
    """Stage 5, the hip pitch-to-roll connector (design kit section 3: a Y), rounded by construction. Kit pattern: one hub,
    a flat lateral plate on the hip-pitch ST3025 output wheel (4 x M3 into its defined holes, heads in counterbores on the
    plate's outer face), forks into a U: two flat arms (XZ outline: a hub of RF_ROLL_HUB_R about the roll axis and a neck
    rising outboard into the plate, a 45 deg gusset in the corner at the plate) that grip the roll STS3250 from both sides,
    on its horn (4 x M3) and on its idler (3 x M3), each arm's inner face RF5_RUN_FIT off the servo face (the unit slides up
    between the arms) and its outer face the head-seat plane of the chosen screw length (rf5_screws), one flat face each.
    Built as plain flat members (2D outlines with plan radii, extruded), fused, the non-bore features cut, then every edge
    rounded in two fillet calls, concave then convex (rf_round_once), except the edges that have a job (rf_edge_classifier);
    the sleeve bores are cut last and their rims rounded in one more call."""
    if side == "L":
        r_res, r_slv = _RF_BUILT.get("stage5") or build_stage5_pitch_to_roll_roll_flip("R")
        _RF_BUILT["stage5_shims_L"] = [mirror_x(s) for s in _RF_BUILT.get("stage5_shims", [])]
        return mirror_x(r_res), [mirror_x(s) for s in r_slv]
    S = rf5_screws()
    pitch, horn, idler = S["A13_pitch_horn"]["holes"], S["A9_roll_horn"]["holes"], S["A9_roll_idler"]["holes"]
    c = RF5_RUN_FIT
    yfi = rf_servo_face_y("horn") - c; yfo = float(np.mean([h["seat"][1] for h in horn]))
    yri = rf_servo_face_y("idler") + c; yro = float(np.mean([h["seat"][1] for h in idler]))
    hy, hz = RF_PITCH_HUB
    x0, x1 = RF_PLATE_X
    x_face = RF5_WHEEL_FACE_X                                       # the wheel's measured face (land face)
    x_seat = float(np.mean([h["seat"][0] for h in pitch]))          # pitch screw head seat (on the washer)
    # lower edge of the plate: outside RF_CLEAR_R about the roll axis at its inner face x0 (the binding point)
    z_low = round(RF_AZ + math.sqrt(RF_CLEAR_R**2 - (x0 - RF_AX) ** 2) + 0.4, 2)
    # each arm's faces: inner = the clamp face (the servo face less the running fit), outer = the head-seat plane of the chosen
    # screws (front 0.2 mm inside the old envelope RF_ARM_F[0] - RF_ARM_THICKEN, rear 0.35 mm outside RF_ARM_R[2] +
    # RF_ARM_THICKEN): one plane each, no sub-mm clamp discs or seat pads
    # hardware set (T-nbjes7): each arm's span from the head seat to the clamp face (horn 4.8, idler 5.2) is filled with set
    # items (rf5_set_stack), the faces, seats and screws as before: a DIN 988 shim under the heads on the arm's outer face,
    # then (horn) an ISO 7092 M3 washer in a counterbore of that face, then the set tubes to the inner face (horn 4; idler
    # 3 + 2 end to end). Before: the shop 4.5 / 5.0 sleeves with shims 0.3 / 0.2
    def set_arm(y_out, y_in):
        sg = math.copysign(1.0, y_in - y_out)             # outer face -> inner face
        st = rf5_set_stack(abs(y_in - y_out))
        y_o = y_out + sg * st["shim"]
        return y_o, y_in, st
    efo, efi, st_f = set_arm(yfo, yfi)
    ero, eri, st_r = set_arm(yro, yri)
    # the rear arm's outer face stays where an RF5_ARM_FACE_L idler screw seats; the shorter RF5_SCREW_L screw seats in a
    # counterbore of that face on one set tube (T-7d5w9w: idler 3 + 2 end to end -> one 3 mm tube + shim under an M3x6, its
    # head 2.0 mm deeper, the engagement as before; the inner tube of a stack had no path for the press tip)
    d_face_r = RF5_ARM_FACE_L["A9_roll_idler"] - RF5_SCREW_L["A9_roll_idler"]
    ero_face = ero + math.copysign(d_face_r, ero - eri)
    shim_f, shim_r = st_f["shim"], st_r["shim"]
    st_p = rf5_set_stack(abs(x_seat - x_face))                     # pitch: tube 8 + washer 0.5 (was the shop 8.5 sleeve)
    x_cb = x_face + sum(st_p["tubes"])                              # the counterbore floor: the tube's end, the washer on it

    efn = efo - RF5_NECK_PAD                                        # the plate's front end

    # 1. lateral plate (YZ outline) on the ST3025 output wheel, spreading fore-aft to the two arms' outer faces
    lp = Polygon((efn, z_low), (ero_face, z_low), (ero_face, RF_WING_TOP), (hy + 7.5, hz + 6.0), (hy - 7.5, hz + 6.0), (efn, RF_WING_TOP), align=None)
    lp_face = fillet_2d_face((lp + Pos(hy, hz) * Circle(RF_PITCH_HUB_R)).clean().faces()[0], 2.5, r_inner=4.0)
    plate = extrude_xy_to_x(lp_face, x0, x1)
    # land: the plate's inner face reaches the wheel face about the pitch axis (clamps on the tapped face, not the hub)
    land = occ_cyl((x_face, hy, hz), (x0 + 0.5, hy, hz), RF5_LAND_R)
    assert hz - RF5_LAND_R >= RF_AZ + math.sqrt(RF_CLEAR_R**2 - (x_face - RF_AX) ** 2) + 0.4, "land inside the case sweep"
    plate = largest_solid(cut_all(fuse_all([plate, land]), [occ_box(x_face - 1.0, x1 + 1.0, efn - 1.0, ero_face + 1.0, z_low - 20.0, z_low)]))
    # a 45 deg gusset under the plate against the front arm's inner face (RF5_ROOT_GUSSET): the horn arm alone carries the roll stall
    if RF5_ROOT_GUSSET:
        gg = RF5_ROOT_GUSSET
        tri_ = Polygon((efi - 1.0, z_low + 1.0), (efi - 1.0, z_low - gg), (efi, z_low - gg), (efi + gg, z_low), (efi + gg, z_low + 1.0), align=None)
        plate = largest_solid(fuse_all([plate, extrude_xy_to_x(max(tri_.faces(), key=lambda q: q.area), x0, x1)]))
    # the plate's and the land's lower inboard edge stays outside RF5_SHELL_SWEEP_R about the roll axis, before the arms join
    # (they keep their outline): the thigh shells' top rim (roll link) swings there over the roll range (T-7d5w9w: 0.7 mm3 into
    # the front shell at roll -36, 1.9 mm3 at -33)
    plate = largest_solid(cut_all(plate, [occ_common(occ_cyl((RF_AX, efo - 1.0, RF_AZ), (RF_AX, ero_face + 1.0, RF_AZ), RF5_SHELL_SWEEP_R),
                                                     occ_box(x_face - 1.0, x1 + 1.0, efo - 1.0, ero_face + 1.0, RF_AZ, RF_AZ + RF5_SHELL_SWEEP_R + 1.0))]))

    # 2. arms (XZ outline) round the roll horn / idler, rising outboard into the plate; the neck's inboard edge at x 60.5
    #    clears the yaw link's columns and pitch-case plate (x <= 60.05); the gusset (RF5_ARM_GUSSET) is the outline's top, a
    #    45 deg slope from the neck's inboard edge to the plate's inner face, then up that face (buried in the plate)
    top = z_low + 5.0
    cc, g = RF5_ARM_CORNER_CHAMFER, RF5_ARM_GUSSET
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
    arm_f = largest_solid(cut_all(extrude_xy_to_y(arm_face, efo, efi), [rf5_hub_flat(efo - 1.0, efi + 1.0)]))
    if RF5_NECK_PAD:      # above the hub the front arm runs out to the plate's front end efn, on a slope from its hub's face
        z0_, z1_ = RF5_NECK_RAMP_Z
        ramp = Polygon((efn - 1.0, z0_ - 20.0), (efo + 0.01, z0_ - 20.0), (efo + 0.01, z0_), (efn, z1_), (efn - 1.0, z1_ + (z1_ - z0_) / (efo - efn)), align=None)
        neck = cut_all(extrude_xy_to_y(arm_face, efn, efo + 0.01), [rf5_hub_flat(efn - 1.0, efo + 1.0),
                                                                     extrude_xy_to_x(max(ramp.faces(), key=lambda q: q.area), 30.0, x1 + 5.0)])
        arm_f = largest_solid(fuse_all([arm_f, largest_solid(neck)]))
    arm_r = extrude_xy_to_y(arm_face, eri, ero_face)

    # 3. the non-bore features: centre holes of the arms, the wheel's centre screw head pocket and the driver access to it,
    #    the hub recess, the pitch screws' counterbores, the rear top corner out of the swept centre_back_shell (with its
    #    counter-chamfer), the rear stub's insertion slot
    # the hub pocket's floor corner rounded in the cutter (RF5_HUB_FLOOR_ROUND): the floor faces the hub top 0.3 mm off, but
    # its corner at r RF5_HUB_RECESS_R is 2.3 mm from the hub; left sharp, its 4 arcs between the sleeve bores read as free edges
    x_floor = RF5_HUB_TOP_X + RF5_HUB_CLEAR[1]
    hub_pocket = occ_cyl((x_face - 1.0, hy, hz), (x_floor, hy, hz), RF5_HUB_RECESS_R)
    hub_pocket = hub_pocket.fillet(RF5_HUB_FLOOR_ROUND, [e for e in hub_pocket.edges() if abs(e.center().X - x_floor) < 1e-6])
    cutters = [
        occ_cyl((RF_AX, efo - 2.0, RF_AZ), (RF_AX, efi + 2.0, RF_AZ), RF_ROLL_CENTRE_R),
        # (the rear arm has no centre hole of its own: the stub slot's round end is the case stub's running clearance, and
        # the stub's tip stops RF5_STUB_CLEAR[1] short of the slot's floor; a hole on past the floor had no job, and where its
        # wall met the slot's it left a 14 deg cusp OCC could not round, T-eme73g)
        occ_cyl((x_face - 1.0, hy, hz), (RF5_CENTRE_HEAD_X, hy, hz), 3.25),
        occ_cyl((x_face - 1.0, hy, hz), (x1 + 1.0, hy, hz), RF5_CENTRE_ACCESS_R),
        hub_pocket,
        *[occ_cyl((x_cb, h["opening"][1], h["opening"][2]), (x1 + 28.0, h["opening"][1], h["opening"][2]), RF5_CBORE_R) for h in pitch],
        extrude_xy_to_x(fillet_2d_face(Polygon(*RF5_REAR_CHAMFER_YZ, (RF5_REAR_CHAMFER_YZ[-1][0], 240.0), (RF5_REAR_CHAMFER_YZ[0][0], 240.0),
                                               align=None).faces()[0], 3.0, skip_xy=[RF5_REAR_CHAMFER_YZ[0], RF5_REAR_CHAMFER_YZ[-1],
                                               (RF5_REAR_CHAMFER_YZ[-1][0], 240.0), (RF5_REAR_CHAMFER_YZ[0][0], 240.0)]), 59.0, 72.0),
        rf5_stub_slot(yri),
    ]
    raw = rf_unify(largest_solid(cut_all(fuse_all([plate, arm_f, arm_r]), cutters)))
    _RF_BUILT["stage5_raw"] = raw

    # 4. sleeves and their bores (cut after the rounds): 4 ST3025 wheel M3 from the wheel face to the counterbore floor; 4
    #    roll horn M3 (front, -Y drivers) + 3 roll idler M3 (rear, +Y drivers) through the whole arm, flush with both faces
    sleeves, bores = [], []

    def tube(a, b):        # a set tube (M3 4.5 / 3.1) from a to b
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), RF5_SLEEVE_R), [occ_cyl(tuple(a - 0.5 * d), tuple(b + 0.5 * d), RF5_SLEEVE_BORE_R)]))

    def ring(a, b, ro, ri):   # a washer / shim from a to b
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        return largest_solid(cut_all(occ_cyl(tuple(a), tuple(b), ro), [occ_cyl(tuple(a - d), tuple(b + d), ri)]))

    def tubes_from(p_clamp, axis, lengths):   # the set tubes end to end from the clamp face outward along axis
        out, p = [], np.asarray(p_clamp, float)
        for L in lengths:
            out.append(tube(p, p + L * np.asarray(axis, float))); p = p + L * np.asarray(axis, float)
        return out, p
    shims = []                                # the loose steel rings under the heads: DIN 988 shims and ISO 7092 washers
    for h in pitch:
        _, by_c, bz_c = h["opening"]
        bores.append(occ_cyl((x_face - 1.0, by_c, bz_c), (x_cb + 0.5, by_c, bz_c), RF5_SLEEVE_R))
        ts, p_end = tubes_from((x_face, by_c, bz_c), (1.0, 0.0, 0.0), st_p["tubes"])
        sleeves += ts
        if st_p["washer"]:
            shims.append(ring(p_end, (x_seat, by_c, bz_c), RF5_WASHER["outer_dia_mm"] / 2.0, RF5_WASHER["inner_dia_mm"] / 2.0))
    for y_s, sh, sg, hs in ((yfo, shim_f, 1.0, horn), (yro, shim_r, -1.0, idler)):
        for h in hs:
            if sh > 1e-6:
                bx_c, _, bz_c = h["opening"]
                shims.append(ring((bx_c, y_s, bz_c), (bx_c, y_s + sg * sh, bz_c), RF5_SHIM_OD / 2.0, RF5_SHIM_ID / 2.0))
    recess = []
    for hf in horn:
        bx_c, _, bz_c = hf["opening"]
        bores.append(rf5_arm_bore((bx_c, efo - 2.0, bz_c), (bx_c, efi + 1.0, bz_c)))
        ts, p_end = tubes_from((bx_c, efi, bz_c), (0.0, -1.0, 0.0), st_f["tubes"])
        sleeves += ts
        if st_f["washer"]:            # the washer in the recess of the arm's outer face, on the tube's end
            # the lobe keeps two lines of wall (1.3) under the front hub flat RF_FRONT_HUB_TOP: the upper tube's lobe (z 197) is
            # 3.6, the press tip (dia 8) then rests 0.4 mm on its rim (r 4.15 left a 0.71 mm wall under the flat)
            recess.append(((bx_c, bz_c), min(RF5_HORN_RECESS[1], RF_FRONT_HUB_TOP - bz_c - 1.3)))
            shims.append(ring(p_end, (bx_c, efo, bz_c), RF5_WASHER["outer_dia_mm"] / 2.0, RF5_WASHER["inner_dia_mm"] / 2.0))
    if recess:
        # one outline (the disc and the lobes, their cusps rounded in 2D), its floor rounded and its mouth flared in the cutter
        # (RF5_RECESS_ROUNDS): the recess is 0.5 deep, too shallow for the part's 0.75 / 0.4 rounds at both its floor and rim
        from design_kit import rounding as R
        hcx, hcz = float(np.mean([h["opening"][0] for h in horn])), float(np.mean([h["opening"][2] for h in horn]))
        y_floor = efo + st_f["washer"]
        sk = R.circle((hcx, hcz), RF5_HORN_RECESS[0])
        for c, r in recess:
            sk = sk + R.circle(c, r)
        bores.append(R.recess(R.rounded(sk, 1.0, RF5_RECESS_ROUNDS[0]), "y", y_floor, efo, floor_r=RF5_RECESS_ROUNDS[1],
                              flare=RF5_RECESS_ROUNDS[2]))
    for hr in idler:
        bx_c, _, bz_c = hr["opening"]
        bores.append(rf5_arm_bore((bx_c, eri - 1.0, bz_c), (bx_c, ero_face + 2.0, bz_c)))
        if abs(d_face_r) > 1e-6:      # the head and its shim in a counterbore from the tube's end out through the outer face
            bores.append(occ_cyl((bx_c, ero, bz_c), (bx_c, ero_face + math.copysign(2.0, ero - eri), bz_c), RF5_IDLER_CBORE_R))
        ts, p_end = tubes_from((bx_c, eri, bz_c), (0.0, 1.0, 0.0), st_r["tubes"])
        sleeves += ts
        if st_r["washer"]:
            bores.append(occ_cyl((bx_c, ero + 2.0, bz_c), tuple(p_end), RF5_HORN_RECESS[1]))
            shims.append(ring(p_end, (bx_c, ero, bz_c), RF5_WASHER["outer_dia_mm"] / 2.0, RF5_WASHER["inner_dia_mm"] / 2.0))
    _RF_BUILT["stage5_shims"] = shims
    _RF_BUILT["stage5_stacks"] = dict(pitch=st_p, horn=st_f, idler=st_r)
    sv = rf_servo_solids("R")
    mates = [*sv["horn"], *sv["idler"], *sv["shaft"], rf_current_step_all("R_hip_pitch_ST3025_output")]
    # the stub slot (rf5_stub_slot): its mouth on the arm's inner face faces the stub, not the idler's clamp face, and is
    # rounded with the edges where the slot runs out of the hub (kept sharp as a mating face, their rounds ran out against it)
    w_s, y_s = RF_ROLL_CENTRE_R_REAR + 1.0, RF5_STUB_Y + RF5_STUB_CLEAR[1]
    slot_box = ((RF_AX - w_s, eri - 0.1, RF_AZ - RF_ROLL_HUB_R - 1.0), (RF_AX + w_s, y_s + 0.1, RF_AZ + w_s))
    classify = rf_edge_classifier([*mates, rf_case_turned(), *sleeves], RF5_PRINT_UP, sleeves=sleeves, round_boxes=(slot_box,))
    res = rf_round_once(raw, classify, "stage5 body")
    res = rf_cut_checked(res, bores, "stage5")
    res = rf_round_once(res, classify, "stage5 bore rims", skip=tuple(RF_RUNOUTS["stage5 body"]))   # the bore rims
    _RF_BUILT["stage5"] = (res, sleeves)
    _RF_BUILT["stage5_sharp"] = rf_sharp_report(res, classify)
    return res, sleeves


def rf5_stub_slot(y_face: float) -> Solid:
    """Insertion slot for the roll case's rear stub in the rear arm's inner face (owner 2026-11-22 "Yeah fix that", lead
    option 1): the stub (r RF5_STUB_R about the roll axis, out to y RF5_STUB_Y) stands past the arm face y_face, so the
    servo unit rising along +z met the arm's lower edge 15.3 mm before its seat. The slot runs straight up from below the
    arm and ends in a half circle about the axis (r RF_ROLL_CENTRE_R_REAR, the stub's running clearance; the arm has no
    other centre hole), floor RF5_STUB_CLEAR[1] beyond the stub's tip. The cutter's edges round its floor (RF5_SLOT_FLOOR_R, a rounded
    pocket by construction); its entry at the arm's lower edge is rounded with the part's other edges (the lead-in). The
    idler screw that sat on this path ((56, 183), STS3250.idler-y.3) is dropped (connector_screws.json)."""
    w = RF_ROLL_CENTRE_R_REAR                            # >= RF5_STUB_R + RF5_STUB_CLEAR[0]: the stub runs in its round end
    assert w >= RF5_STUB_R + RF5_STUB_CLEAR[0]
    z_edge = RF_AZ - RF_ROLL_HUB_R                       # arm hub's lowest point
    y1 = RF5_STUB_Y + RF5_STUB_CLEAR[1]
    sk = Pos(RF_AX, RF_AZ) * Circle(w) + Polygon((RF_AX - w, RF_AZ), (RF_AX - w, z_edge - 3.0), (RF_AX + w, z_edge - 3.0),
                                                 (RF_AX + w, RF_AZ), align=None)
    cut = extrude_xy_to_y(max(sk.clean().faces(), key=lambda f: f.area), y_face - 1.0, y1)
    floor = [e for e in cut.edges() if abs(e.center().Y - y1) < 1e-6]
    return cut.fillet(RF5_SLOT_FLOOR_R, floor)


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
        from design_kit.mesh import tessellate
        v, f = tessellate(sh, 0.02, 0.2)
        return trimesh.Trimesh(v, f, process=True)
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
        shims = _RF_BUILT.get("stage5_shims" if side == "R" else "stage5_shims_L", []) if stage.startswith("stage5") else []
        shim_row = None
        if shims:
            sh_name = f"{pname}_shims"
            sh_step, sh_stl = parts_dir / f"{sh_name}.step", parts_dir / f"{sh_name}.stl"
            sh_comp = export_compound_and_mesh(shims, sh_step, sh_stl)
            hb, sh_vol = sh_comp.bounding_box(), float(sum(x.volume for x in shims))
            shim_row = {"name": sh_name, "native_step": rel(sh_step), "native_step_sha256": sha(sh_step), "mesh": rel(sh_stl),
                        "mesh_sha256": sha(sh_stl), "count": len(shims), "volume_mm3": round(sh_vol, 3), "mass_g": round(sh_vol * rho["Steel_Sleeve"], 3),
                        "bounds_mm": [[round(hb.min.X, 3), round(hb.min.Y, 3), round(hb.min.Z, 3)], [round(hb.max.X, 3), round(hb.max.Y, 3), round(hb.max.Z, 3)]]}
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
            "shims": shim_row,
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
                   "every screw has a steel sleeve over the part's thickness ('sleeve' span, a set tube from the clamp face); M2 machine screws into the tapped case holes"},
        "stage5_screws": {"rows": rf5_screw_rows(), "lengths_mm": RF5_SCREW_L, "land_r_mm": RF5_LAND_R,
                          "hub_pocket": {"r_mm": RF5_HUB_RECESS_R, "to_x_mm": RF5_HUB_TOP_X + RF5_HUB_CLEAR[1]},
                          "mating_faces_mm": {"horn_y": round(rf_servo_face_y("horn"), 3), "idler_y": round(rf_servo_face_y("idler"), 3), "pitch_wheel_x": RF5_WHEEL_FACE_X},
                          "running_fit_per_side_mm": RF5_RUN_FIT, "rear_chamfer_yz_mm": RF5_REAR_CHAMFER_YZ,
                          "counterbore_r_mm": RF5_CBORE_R, "sleeve_od_id_mm": [2 * RF5_SLEEVE_R, 2 * RF5_SLEEVE_BORE_R],
                          "note": "right leg (left = mirror x); head = head seat point, stack = L - point - reference engagement "
                                  "(screw_plan.choose_length window), so each screw engages exactly its hole's reference"},
        "h_cage": {"owner": "2026-11-19 (H connector, 2 + 2 screws per actuator, upper roll-case screws removed)",
                   "plate_lower_edge_z": RF_PLATE_Z0, "rear_plate_lower_edge_z": RF_REAR_PLATE_Z0, "plate_top_z": RF_PLATE_TOP,
                   "post_nut_pockets": {"shift_front_rear_mm": list(RF_POST_NUT_SHIFT), "nominal_pocket_h_mm": RF_NUT_POCKET_H,
                                        "pocket_h_mm": round(RF_Y_F_OUT - RF_RIB_F - rf_post_nut_face(*RF_POSTS[0][1:]), 3),
                                        "tip_wall_mm": [round(abs(rf_post_nut_face(t, n) - t), 3) for _, t, n in RF_POSTS[:1]]
                                        + ([] if RF_POST_INSERT_REAR else [round(abs(rf_post_nut_face(t, n) - t), 3) for _, t, n in RF_POSTS_R[:1]]),
                                        "insertion": "slot open +z through the post top",
                                        "rear": (f"brass M3 x {RF_POST_INSERT_LEN:g} heat-set insert flush with the tip (hole {RF_POST_INSERT_HOLE_D:g} x "
                                                 f"{RF_POST_INSERT_DEPTH:g}), no nut" if RF_POST_INSERT_REAR else "nut as the front")}, "outboard_wall_x": list(RF_OUT_WALL_X), "bridge_z": [RF_PLATE_Z0, RF_BRIDGE_Z1],
                   "lateral_cheek_x": [RF_KNEE_LAT_FACE_X, "flat section"], "lateral_cheek_section_xz": [[round(a, 3), round(b, 3)] for a, b in rf_lat_cheek_section_xz()[1:6]],
                   "lateral_cheek_band_z_c_mm": list(RF_LAT_BAND), "lateral_cheek_envelope_margin": rf_lat_cheek_envelope_margin(),
                   "lateral_seat_x": rf_lat_seat_x(),
                   "medial_wing_section_xz": [[round(a, 3), round(b, 3)] for a, b in rf_knee_wing_xz("med")], "medial_seat_x": rf_med_seat_x(),
                   "knee_mid_x": round(rf_knee_mid_x(), 3), "plate_x": [round(v, 3) for v in rf_plate_x()],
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
