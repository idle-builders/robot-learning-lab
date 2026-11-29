"""Stage-2 pelvis battery cradle as native B-rep after the narrower hips (Idle T-dgz6qv).

robot/body/ape-proportions/hips.py moves the legs 12 mm inward and cuts the cradle ON THE MESH (hips.cut_cradle: the hip parts swept
over hip yaw -45..45 and yaw x pitch -65..45, each grown ~CLEARANCE mm); the STEP is dropped by the morph and the selected body
carried only that mesh. This script does the same cut on the cradle's STEP (the motor-refit build, a B-rep): the same links, the
same pose grid (hips.sweeps), the same parts and growth, with a B-rep tool per swept copy that is the part's convex hull
(a polyhedron of exact planar faces) clipped to the cradle's bounding box. Convex hulls over-cut hollow places of the hip
parts (the mesh cut follows them); the measure is in the record (volume and symmetric difference against the mesh cut).

  .venv/bin/python -B robot/body/torso/pelvis_cradle.py build [--max-tools N]   writes artifacts/robot/body/torso/pelvis-cradle
  .venv/bin/python -B robot/body/torso/pelvis_cradle.py apply                   patches the roll-flip manifest (swap_parts)

The hip parts' placement is the manifest after hips.apply (artifacts/robot/body/ape-proportions/assembly-parts.json); the cradle input is
the STEP that manifest names as native_step_unmodified.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for sub in ("robot/body/motor-refit", "robot/body", "robot/body/ape-proportions"):
    sys.path.insert(0, str(ROOT / sub))

OUT = ROOT / "artifacts/robot/body/torso/pelvis-cradle"
HIPS = ROOT / "artifacts/robot/body/ape-proportions/assembly-parts.json"      # the manifest after hips.apply
VARIANT = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("pelvis-cradle")   # configured values: robot/body/torso/pelvis_cradle.bom.yaml config:
NAME = "combined__stage2_lower_pelvis_battery_cradle"   # the manifest part this builder rebuilds (its material: the part entry's process.material)
SLEEVES = f"{NAME}_steel_sleeves"
BOX_PAD = 1.0                           # mm: tool clip box around the cradle's bounds
SMALL_FACE_MM = 1e-3                    # faces and edges smaller than this are removed from the cut cradle (STEP round trip stays valid)
# mm: cradle sleeve centres of the old centre shells' mounts the core tools do not reach (the back shell's low M3x8 under the
# cells), dropped with those shells (T-zqs8fr); the front shell's two post-tab sleeves at x +-16, z 252 go with the core tools
RETIRED_SLEEVES = ((0.0, 25.8, 204.0),)
PRUNE_MM3 = 0.2                         # a swept copy that removes less than this from the cradle is left out of the B-rep cut


def _bodylib():
    sys.path.insert(0, str(ROOT / "robot/body/checks"))
    from checks import bodylib as BL
    return BL


# ------------------------------------------------------------------------------------------------- polyhedra as B-rep
def hull_planes(mesh):
    """Outward planes (n, d: n.x <= d) of the convex hull of a mesh, one per coplanar facet."""
    h = mesh.convex_hull
    n = np.asarray(h.face_normals); d = np.einsum("ij,ij->i", n, h.vertices[h.faces[:, 0]])
    _, i = np.unique(np.round(np.hstack([n, d[:, None]]), 5), axis=0, return_index=True)   # coplanar triangles share one plane
    return n[i], d[i]


def _interior(n, d):
    """Chebyshev centre of the polytope n.x <= d and its inscribed radius."""
    from scipy.optimize import linprog
    a = np.hstack([n, np.ones((len(n), 1))])
    r = linprog([0, 0, 0, -1], A_ub=a, b_ub=d, bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    return (r.x[:3], r.x[3]) if r.status == 0 else (None, 0.0)


def clip_hull(n, d):
    """Vertices and outward-oriented triangles of the convex polytope n.x <= d (planes with outward normals), or None when it
    is empty or flat. Vertices closer than 1e-3 mm are merged."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    c, r = _interior(n, d)
    if c is None or r < 1e-3:
        return None
    hs = np.hstack([n, -d[:, None]])
    try:
        v = HalfspaceIntersection(hs, c).intersections
    except Exception:  # noqa: BLE001  (qhull wide merge on a nearly degenerate clip: retry with joggled input)
        try:
            v = HalfspaceIntersection(hs, c, qhull_options="QJ").intersections
        except Exception:  # noqa: BLE001
            return "failed"
    v = _dedupe(v, 1e-3)
    if len(v) < 4:
        return None
    try:
        hull = ConvexHull(v)
    except Exception:  # noqa: BLE001  (flat or degenerate after merging)
        return None
    tri = hull.simplices.copy()
    flip = np.einsum("ij,ij->i", np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), hull.equations[:, :3]) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return v, tri


def brep(v, tri):
    """B-rep solid of a closed triangle polyhedron (planar triangle faces, sewn)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    sew = BRepBuilderAPI_Sewing(1e-4)
    for t in tri:
        poly = BRepBuilderAPI_MakePolygon(*[gp_Pnt(*[float(x) for x in v[i]]) for i in t], True)
        sew.Add(BRepBuilderAPI_MakeFace(poly.Wire(), True).Face())
    sew.Perform()
    e = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not e.More():
        return None
    sol = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(e.Current())).Solid()
    fx = ShapeFix_Shape(sol); fx.Perform()
    return fx.Shape()


def _dedupe(v, tol):
    """Points with those within tol of an earlier one merged into it."""
    from scipy.spatial import cKDTree
    t = cKDTree(v); keep = np.ones(len(v), bool)
    for i, j in sorted(t.query_pairs(tol)):
        if keep[i]:
            keep[j] = False
    return v[keep]


# ----------------------------------------------------------------------------------------------------------- the cut
def tool_bases(body, F, link, faces, clearance):
    """(part name, hull planes (n, d), grown decimated mesh bounds) per hip part of a link, grown as hips.cut_cradle grows them."""
    out = []
    names = [n for n, p in body.parts.items() if p["owning_link"] == link and not F.is_fastener(n, p)
             and p.get("role") not in ("cut_material", "adhesive_allocation")]
    for n in names:
        m = body.mesh(n)
        if len(m.faces) > faces:
            m = m.simplify_quadric_decimation(face_count=faces)
        c = m.centroid; e = np.ptp(m.vertices, axis=0); k = 1.0 + 2.0 * clearance / max(e.min(), 4.0)
        m = m.copy(); m.vertices = c + (m.vertices - c) * k
        pl = hull_planes(m)
        out.append((n, pl, m.bounds))
    return out


def tools_for(body, F, hips, cradle_bounds, stats, max_tools=None):
    """Generator of (vertices, triangles) of the clipped convex hull of every swept copy that reaches the cradle's box."""
    lo, hi = cradle_bounds[0] - BOX_PAD, cradle_bounds[1] + BOX_PAD
    box_n = np.vstack([np.eye(3), -np.eye(3)]); box_d = np.concatenate([hi, -lo])
    k = 0
    for s in "RL":
        for lk, grid in hips.sweeps(s):
            t0 = time.time()
            bases = tool_bases(body, F, lk, hips.CRADLE_TOOL_FACES, hips.CLEARANCE)
            stats["bases_s"] = stats.get("bases_s", 0.0) + time.time() - t0
            for yaw, pitch in grid:
                T = body.link_T(lk, {f"{s}_hip_yaw": yaw, f"{s}_hip_pitch": pitch})
                for n, (pn, pd), bnd in bases:
                    w = np.array([[bnd[i][0], bnd[j][1], bnd[k_][2]] for i in (0, 1) for j in (0, 1) for k_ in (0, 1)]) @ T[:3, :3].T + T[:3, 3]
                    if np.any(w.min(0) > hi) or np.any(w.max(0) < lo):
                        continue
                    wn = pn @ T[:3, :3].T; wd = pd + wn @ T[:3, 3]
                    t1 = time.time()
                    poly = clip_hull(np.vstack([wn, box_n]), np.concatenate([wd, box_d]))
                    stats["clip_s"] = stats.get("clip_s", 0.0) + time.time() - t1
                    if poly == "failed":
                        stats["tools_qhull_failed"] = stats.get("tools_qhull_failed", 0) + 1
                        continue
                    if poly is None:
                        stats["tools_missing_box"] = stats.get("tools_missing_box", 0) + 1
                        continue
                    k += 1
                    yield poly
                    if max_tools and k >= max_tools:
                        return


def effective(cradle_mesh, polys, stats):
    """Indices of the polyhedra that remove at least PRUNE_MM3 of what is left when applied in order (manifold3d on the triangle
    polyhedra, seconds for all). The others lie inside the union of the earlier ones and change the B-rep cut by less than that."""
    import manifold3d as mf
    t0 = time.time()
    res = mf.Manifold(mf.Mesh(vert_properties=np.asarray(cradle_mesh.vertices, np.float32), tri_verts=np.asarray(cradle_mesh.faces, np.uint32)))
    vol = res.volume(); keep = []
    for i, (v, tri) in enumerate(polys):
        t = mf.Manifold(mf.Mesh(vert_properties=np.asarray(v, np.float32), tri_verts=np.asarray(tri, np.uint32)))
        if t.status() != mf.Error.NoError:
            keep.append(i); continue          # cannot judge it: keep it
        nxt = res - t; nv = nxt.volume()
        if vol - nv >= PRUNE_MM3:
            keep.append(i); res = nxt; vol = nv
    stats["prune_s"] = round(time.time() - t0, 2); stats["tools_effective"] = len(keep)
    return keep


def cut_cradle(shape, polys, stats):
    """The cradle B-rep minus the polyhedra, one boolean per tool (the swept copies overlap each other: one boolean with a batch of
    them did not finish in minutes, one at a time takes about 0.1 s each; cad_ops.cut_many(sequential=True))."""
    import cad_ops as C
    from OCP.ShapeFix import ShapeFix_FixSmallFace, ShapeFix_Shape
    stats["invalid_tools"] = 0
    tools = []
    t0 = time.time()
    for v, tri in polys:
        t = brep(v, tri)
        if t is None:
            stats["tools_not_sewn"] = stats.get("tools_not_sewn", 0) + 1
            continue
        stats["invalid_tools"] += 0 if C.valid(t) else 1
        tools.append(t)
    stats["brep_tools_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    stats["steps_invalid"] = 0; stats["steps_repaired"] = 0; stats["steps_reverted"] = 0
    for t in tools:
        nxt = C.cut(shape, t)
        if not C.valid(nxt):
            stats["steps_invalid"] += 1
            fx = ShapeFix_Shape(nxt); fx.Perform()
            if C.valid(fx.Shape()) and C.volume(fx.Shape()) > 0.99 * C.volume(nxt):
                nxt = fx.Shape(); stats["steps_repaired"] += 1
            else:
                # sliver faces from a near-tangent tool: keep the last valid cradle, skip this tool (counted)
                stats["steps_reverted"] += 1
                continue
        shape = nxt
    shape = C.unify(shape)
    fx = ShapeFix_FixSmallFace(); fx.Init(shape); fx.SetPrecision(SMALL_FACE_MM); fx.Perform()   # drops the ~1e-6 mm2 sliver faces of near-coincident tools
    shape = fx.Shape()
    stats["cut_s"] = round(time.time() - t0, 2); stats["tools_cut"] = len(tools)
    return shape


# ----------------------------------------------------------------------------- the pelvis core's seam walls (T-zqs8fr)
# The pelvis core (robot/body/hip-shell/hip_section/pelvis_form.py) is in front / back halves that go on along +y / -y. Round
# each hip yaw axis the hip piece and the core keep their own seam walls (surfaces of revolution about the axis, from the piece's
# inner wall Rev(p_i) to the core's outer one Rev(c_o)); as a half slides on, its seam wall sweeps everything in front of (or
# behind) it at that x and z. So the cradle keeps out of: the band Rev(p_i - CORE_GAP) .. Rev(c_o + CORE_GAP) extruded along y,
# i.e. the prism of Rev(c_o + CORE_GAP)'s outline (x = X_YAW +- rho(z)) along y less the solid Rev(p_i - CORE_GAP) inside the
# piece (whose own parts the hip sweep above already cut). The cradle's sleeves that end up outside the cradle are dropped
# (the old centre shells' posts: the front-shell tabs and the back shell's low screw).
def _pf():
    sys.path.insert(0, str(ROOT / "robot/body/hip-shell/hip_section"))
    import pelvis_form as PF
    return PF


def _face_xz(pts):
    """Planar face in the y = 0 plane through the (x, z) polygon pts."""
    from build123d import Face, Polyline, Wire
    w = Wire(Polyline(*[(float(x), 0.0, float(z)) for x, z in pts], close=True).edges())
    return Face(w)


def core_tools():
    """B-rep tools (both hips): [prism of the outer outline along y less the inner solid of revolution]."""
    from build123d import Axis, Pos, extrude, revolve
    PF = _pf()
    q = PF.pv()
    off = PF.seam_offsets(q)
    g = float(CFG["CORE_GAP"])
    outer, inner = PF.seam_profile(q, off["c_o"] + g), PF.seam_profile(q, off["p_i"] - g)
    tools = []
    for sx in (1.0, -1.0):
        xa, ya = sx * q["X_YAW"], q["Y_YAW"]
        o = outer[outer[:, 0] > 0]
        sil = np.r_[np.c_[xa + o[:, 0], o[:, 1]], np.c_[xa - o[::-1, 0], o[::-1, 1]]]
        prism = Pos(0, -200.0, 0) * extrude(_face_xz(sil), 400.0)           # the y = 0 face (normal +y) pushed over y -200 .. 200
        rev = revolve(_face_xz(np.c_[inner[:, 0], inner[:, 1]]), Axis.Z, 360.0)
        tools.append(prism.cut(Pos(xa, ya, 0) * rev))
    return tools


def lid_pads():
    """Pads on the cradle's lid over cell 09 (- its arc 0.85 mm off the barrel): per side a ring sector CORE_CELL_PAD["deg"]
    wide at CORE_CELL_PAD["at_deg"] from the top, from CORE_CELL_PAD["gap"] off the barrel out into the lid, along the lid's y
    extent; cell 09 rests against them (contact) and on cell 08, which the core's keel ribs carry."""
    from build123d import Axis, Box, Cylinder, Pos, Rot
    mr = BOM_CONFIG.section("motor-refit")
    p = CFG["CORE_CELL_PAD"]
    z9, r, y0, y1 = mr["CELL_Z"][1], mr["CELL_R"], p["y"][0], p["y"][1]
    ring = Pos(0, (y0 + y1) / 2, z9) * Rot(90, 0, 0) * (Cylinder(r + p["gap"] + p["depth"], y1 - y0) - Cylinder(r + p["gap"], y1 - y0 + 1.0))
    out = []
    for sg in (1.0, -1.0):
        a = np.radians(p["at_deg"])
        w = Pos(sg * (r + 2.0) * np.sin(a), (y0 + y1) / 2, z9 + (r + 2.0) * np.cos(a)) * Rot(0, -sg * p["at_deg"], 0) * Box(
            2 * (r + 2.0) * np.sin(np.radians(p["deg"] / 2)), y1 - y0, 4.0)
        out.append(ring & w)
    return out


def build(max_tools=None):
    import cad_ops as C
    import hips
    import motor_refit as MR
    BL = _bodylib()
    man = json.loads(HIPS.read_text())
    body = BL.Body(man)
    src_part = next(p for p in man["parts"] if p["name"] == NAME)
    st = {}
    t0 = time.time()
    shape = MR.load_step(src_part["native_step_unmodified"])
    st["load_s"] = round(time.time() - t0, 2)
    v_in = C.volume(shape)
    cb = _step_bounds(shape)
    t1 = time.time()
    polys = list(tools_for(body, BL, hips, cb, st, max_tools))
    st["tools_generated"] = len(polys); st["tools_s"] = round(time.time() - t1, 2)
    mr = json.loads((ROOT / "artifacts/robot/body/motor-refit/assembly-parts.json").read_text())
    cmesh = BL.load_mesh(next(p for p in mr["parts"] if p["name"] == NAME)["mesh"])      # the mesh hips.cut_cradle starts from
    keep = effective(cmesh, polys, st)
    t1 = time.time()
    shape = cut_cradle(shape, [polys[i] for i in keep], st)
    st["cut_total_s"] = round(time.time() - t1, 2)
    t1 = time.time()
    v_hips = C.volume(shape)
    tools = core_tools()
    for t in tools:
        shape = C.cut(shape, t.wrapped)
    v_core = C.volume(shape)
    pads = lid_pads()
    shape = C.fuse(shape, *[pd.wrapped for pd in pads])
    st["core_cut"] = dict(removed_mm3=round(v_hips - v_core, 1), pads_added_mm3=round(C.volume(shape) - v_core, 2), s=round(time.time() - t1, 1))
    sols = sorted(((C.volume(x), x) for x in C.solids(shape)), key=lambda t: -t[0])
    keep = sols[0][1]
    dropped = [round(v, 2) for v, _ in sols[1:]]
    OUT.mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    t2 = time.time()
    rec = MR.save(NAME, keep, "printed")
    back = MR.load_step(rec["native_step"])
    if C.n_solids(back) > 1:       # the writer adds a zero-volume solid shell next to the cradle: write the cradle solid again from the file
        rec = MR.save(NAME, C.largest_solid(back), "printed")
        st["step_rewritten"] = True
    st["save_s"] = round(time.time() - t2, 2)
    v = C.volume(keep)
    rec.update(volume_mm3=round(v, 1), **BOM_CONFIG.mass_record(NAME, v),     # material: the part's process.material
               pelvis_cradle=dict(input_step=src_part["native_step_unmodified"], input_volume_mm3=round(v_in, 1),
                                  dropped_pieces_mm3=dropped, stats=st,
                                  note="hip parts' convex hulls clipped to the cradle box, over the hips.sweeps pose grid (T-dgz6qv)"))
    recs = {NAME: rec}
    recs[SLEEVES] = core_sleeves(man, tools, st)
    (OUT / "records.json").write_text(json.dumps(dict(records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", f"volume {v_in:.0f} -> {v:.0f} mm3, dropped pieces {dropped}, valid {rec['native_validity']}", flush=True)
    print(json.dumps(st), flush=True)


def core_sleeves(man, tools, st):
    """The cradle's sleeve set less the sleeves inside the core tools (the old front shell's post tabs) and those of
    RETIRED_SLEEVES (the old back shell's low screw), saved as this builder's STEP. -> its record."""
    import cad_ops as C
    import motor_refit as MR
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    src = next(p for p in man["parts"] if p["name"] == SLEEVES)
    sols = C.solids(MR.load_step(src["native_step"]))
    retired = np.array(RETIRED_SLEEVES, float).reshape(-1, 3)
    kept, dropped = [], []
    for so in sols:
        g = GProp_GProps(); BRepGProp.VolumeProperties_s(so, g); c = g.CentreOfMass(); c = np.array([c.X(), c.Y(), c.Z()])
        if any(C.volume(C.common(so, t.wrapped)) > 0.05 for t in tools) or (len(retired) and np.linalg.norm(retired - c, axis=1).min() < 1.0):
            dropped.append(np.round(c, 1).tolist())
            continue
        kept.append(so)
    from build123d import Compound, Solid
    comp = Compound(children=[Solid(k) for k in kept])
    rec = MR.save(SLEEVES, comp.wrapped, "purchased")
    rec["native_solid_count"] = len(kept)
    rec.update(BOM_CONFIG.mass_record(SLEEVES, rec["volume_mm3"], "pelvis-cradle", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
    rec["pelvis_cradle"] = dict(input_step=src["native_step"], dropped_centres_mm=dropped,
                                note="sleeves of the old centre shells' mounts dropped (core tools, RETIRED_SLEEVES); the rest unchanged")
    st["sleeves"] = dict(kept=len(kept), dropped=dropped)
    print(f"{SLEEVES}: {len(kept)} kept, dropped at {dropped}", flush=True)
    return rec


def _step_bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(shape, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([[x0, y0, z0], [x1, y1, z1]])


# -------------------------------------------------------------------------------------------------------- manifest
def swap_parts(parts):
    """The manifest part list with the cradle replaced by the B-rep one (native_step, mesh, volume). Without the build output the
    manifest stays as it is (mesh-only cradle) and says so."""
    f = OUT / "records.json"
    if not f.exists():
        print(f"WARNING pelvis cradle: {f.relative_to(ROOT)} missing, the mesh-only cradle stays; run "
              "`.venv/bin/python -B robot/body/torso/pelvis_cradle.py build` (T-dgz6qv) first")
        return parts
    recs = json.loads(f.read_text())["records"]
    rec = recs[NAME]
    res = []
    for p in parts:
        if p["name"] == SLEEVES and SLEEVES in recs:
            q = dict(p); q.update({k: v for k, v in recs[SLEEVES].items() if k != "pelvis_cradle"})
            q.pop("native_step_unmodified", None); q.pop("placement_offset_mm", None)
            q["mesh_note"] = "the cradle's sleeves less the old centre shells' mount sleeves (robot/body/torso/pelvis_cradle.py, T-zqs8fr)"
            res.append(q)
            continue
        if p["name"] == NAME:
            q = dict(p); q.update({k: v for k, v in rec.items() if k != "pelvis_cradle"})
            q.pop("native_step_unmodified", None); q.pop("placement_offset_mm", None)
            q["mesh_note"] = ("selected cradle (B-rep) minus the hip parts' convex hulls swept over the narrower hips' pose grid "
                              "(robot/body/torso/pelvis_cradle.py, T-dgz6qv; the floor under the lower cell is gone) and the pelvis core's "
                              "seam walls swept along the halves' paths, with pads on cell 09 (T-zqs8fr)")
            res.append(q)
        else:
            res.append(p)
    return res


def apply(variant: Path = VARIANT, out: Path | None = None):
    man = json.loads(variant.read_text())
    man["parts"] = swap_parts(man["parts"])
    (out or variant).write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", out or variant)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "apply"])
    ap.add_argument("--max-tools", type=int, default=None)
    ap.add_argument("--variant", default=str(VARIANT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.max_tools) if a.phase == "build" else apply(Path(a.variant), Path(a.out) if a.out else None)
