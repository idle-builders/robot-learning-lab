"""edges: every sharp edge and corner of each scoped printed part's native STEP, so unfinished parts and design artefacts
are seen (owner 2026-11-19: a finished part has no sharp edges and corners).

Per B-rep edge between two faces: the dihedral deviation (angle between the face normals at the edge midpoint; 0 =
tangent). An edge is smooth below SOFT_DEG, a soft kink up to SHARP_DEG, sharp above, unless it bounds a chamfer (a
planar strip at most CHAMFER_MAX_MM wide, by area / longest edge) or a fillet face (a non-planar face tangent to a
neighbour). Convex (outer) or concave (inner) is taken from the part's mesh at the edge.
Every sharp edge is then given the job that keeps it sharp (owner 2026-11-30, Idle M-444xnf: sharp edges a builder keeps on
purpose count as intended; only edges without a job are to be rounded), judged on the edge and on its two faces SIDE_MM off the
edge at standing against every neighbour, hardware included (_job: declared regions / boxes / near parts of the definition's
`edges` block, nut pockets, the first layers along process.up, sleeve press lands, bore floors and head seats, covered by a mate,
mating faces, concave corners near a mate). The rule parameters are settings: `_defaults.edges` in part_settings.json, which a
definition's `edges` block overrides (schema.json), so the check knows no part. Intended edges are context, counted by reason
with lengths; free edges (no job) and free corners are the findings, each free edge listed with its location and nearest part.
With an out folder, every sharp edge with its job and every corner is written to edges-<part>.json. A corner is a vertex
where three or more free sharp edges meet. Also: the smallest fillet radius and chamfer width the part has. With an out
folder, one picture per part marks the free sharp edges red and the kept ones green. Measurements and counts only."""
from __future__ import annotations

import math
import time

import numpy as np

from checks import bodylib as BL
from checks import process as P
from checks.core import tick
from checks.registry import Findings, register

SOFT_DEG, SHARP_DEG = 5.0, 20.0
CHAMFER_MAX_MM = 2.0
MATE_MM = 0.3
SIDE_MM = 0.5                 # how far onto each face of a sharp edge its cover is looked for


def _targets(ctx):
    return [n for n in ctx.scope if P.is_printed(ctx, n) and ctx.parts[n].get("native_step")]


def _normal(face, pnt):
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec
    s = BRep_Tool.Surface_s(face)
    pr = GeomAPI_ProjectPointOnSurf(pnt, s)
    if pr.NbPoints() == 0:
        return None
    u, v = pr.LowerDistanceParameters()
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(u, v, p, n)
    a = np.array([n.X(), n.Y(), n.Z()])
    L = np.linalg.norm(a)
    return a / L if L > 1e-12 else None


def _side_point(face, curve, pm, nrm):
    """A point on `face` SIDE_MM (or less, for a narrow face) off the edge `curve` at its midpoint pm, across the edge, projected onto
    the face's surface; None when no such point lies inside the face."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt, gp_Vec
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    p, v = gp_Pnt(), gp_Vec()
    curve.D1(0.5 * (t0 + t1), p, v)
    tv = np.array([v.X(), v.Y(), v.Z()])
    if np.linalg.norm(tv) < 1e-12:
        return None
    across = np.cross(tv / np.linalg.norm(tv), nrm)
    o = np.array([pm.X(), pm.Y(), pm.Z()])
    s = BRep_Tool.Surface_s(face)
    for d in (SIDE_MM, 0.5 * SIDE_MM, 0.2 * SIDE_MM):
        for sg in (1.0, -1.0):
            q = o + sg * d * across
            pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, q)), s)
            if pr.NbPoints() == 0:
                continue
            g = pr.NearestPoint()
            if BRepClass_FaceClassifier(face, g, 1e-4).State() == TopAbs_IN:
                return np.array([g.X(), g.Y(), g.Z()])
    return None


def _hole(face, a):
    """(radius mm, angular span deg) of a cylindrical face that is a hole (its outward normal points at its axis), else None."""
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec
    u0, u1 = a.FirstUParameter(), a.LastUParameter()
    q, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(0.5 * (u0 + u1), 0.5 * (a.FirstVParameter() + a.LastVParameter()), q, n)
    ax = a.Cylinder().Axis()
    o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
    d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
    r = np.array([q.X(), q.Y(), q.Z()]) - o
    r -= d * float(r @ d)
    if float(np.array([n.X(), n.Y(), n.Z()]) @ r) >= 0.0:
        return None
    return (float(a.Cylinder().Radius()), math.degrees(u1 - u0))


def audit(step, offset):
    """Edge list of a STEP in the manifest frame: [{p (mid), a, b (ends), length, dev_deg, kind}] plus fillet / chamfer sizes."""
    from build123d import Location, import_step
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Torus
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
    sh = import_step(str(step)).moved(Location(tuple(float(v) for v in (offset or (0, 0, 0)))))
    fmap = TopTools_IndexedMapOfShape(); TopExp.MapShapes_s(sh.wrapped, TopAbs_FACE, fmap)
    finfo = {}
    for i in range(1, fmap.Extent() + 1):
        f = TopoDS.Face_s(fmap.FindKey(i)); s = BRepAdaptor_Surface(f, True); g = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g)
        longest = 0.0
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            ge = GProp_GProps(); BRepGProp.LinearProperties_s(ex.Current(), ge); longest = max(longest, ge.Mass()); ex.Next()
        t = s.GetType()
        rad = s.Cylinder().Radius() if t == GeomAbs_Cylinder else (s.Torus().MinorRadius() if t == GeomAbs_Torus else None)
        finfo[i] = dict(planar=t == GeomAbs_Plane, area=g.Mass(), width=g.Mass() / max(longest, 1e-9), radius=rad,
                        hole=_hole(f, s) if t == GeomAbs_Cylinder else None)
    ef = TopTools_IndexedDataMapOfShapeListOfShape(); TopExp.MapShapesAndAncestors_s(sh.wrapped, TopAbs_EDGE, TopAbs_FACE, ef)
    edges = []
    for i in range(1, ef.Extent() + 1):
        e = TopoDS.Edge_s(ef.FindKey(i))
        if BRep_Tool.Degenerated_s(e) or ef.FindFromIndex(i).Extent() != 2:
            continue
        lst = ef.FindFromIndex(i)
        f1, f2 = TopoDS.Face_s(lst.First()), TopoDS.Face_s(lst.Last())
        if f1.IsSame(f2):                                    # seam edge of a closed surface
            continue
        c = BRepAdaptor_Curve(e)
        ge = GProp_GProps(); BRepGProp.LinearProperties_s(e, ge)
        L = ge.Mass()
        if L < 1e-4:
            continue
        pm = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        n1, n2 = _normal(f1, pm), _normal(f2, pm)
        if n1 is None or n2 is None:
            continue
        dev = math.degrees(math.acos(np.clip(float(n1 @ n2), -1, 1)))
        i1, i2 = fmap.FindIndex(f1), fmap.FindIndex(f2)
        pa, pb = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        poly = np.array([[q.X(), q.Y(), q.Z()] for q in (c.Value(t) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 13))])
        e_ = dict(p=np.array([pm.X(), pm.Y(), pm.Z()]), a=np.array([pa.X(), pa.Y(), pa.Z()]), b=np.array([pb.X(), pb.Y(), pb.Z()]),
                  poly=poly, length=L, dev=dev, f=(i1, i2), holes=[finfo[j]["hole"] for j in (i1, i2) if finfo[j]["hole"]])
        if dev >= SHARP_DEG:            # a point on each of its two faces just off the edge: is that face covered there?
            e_["sides"] = [_side_point(f, c, pm, nn) for f, nn in ((f1, n1), (f2, n2))]
        edges.append(e_)
    # chamfer faces: planar strips <= CHAMFER_MAX_MM wide whose two neighbour edges both deviate (a bevel between two faces). A
    # bevel ramped off a corner splits it unevenly (72 + 18 deg): its gentle edge is a soft kink, not a sharp one, so an edge counts
    # as deviating from SOFT_DEG on (it was SHARP_DEG: the 72 deg edge of such a strip read sharp, CHAMFER_MAX_MM never applied)
    devs_by_face = {}
    for e in edges:
        for fi in e["f"]:
            devs_by_face.setdefault(fi, []).append(e["dev"])
    chamfer = {fi for fi, inf in finfo.items() if inf["planar"] and inf["width"] <= CHAMFER_MAX_MM
               and sum(1 for d in devs_by_face.get(fi, []) if SOFT_DEG <= d < 80.0) >= 2
               and any(SHARP_DEG < d < 80.0 for d in devs_by_face.get(fi, []))}
    fillet = {fi for fi, inf in finfo.items() if not inf["planar"] and inf["radius"] is not None and inf["radius"] <= 10.0
              and any(d < SOFT_DEG for d in devs_by_face.get(fi, []))}
    for e in edges:
        if e["dev"] < SOFT_DEG:
            e["kind"] = "smooth"
        elif any(fi in chamfer for fi in e["f"]):
            e["kind"] = "chamfer"
        elif e["dev"] < SHARP_DEG:
            e["kind"] = "soft kink"
        else:
            e["kind"] = "sharp"
    sizes = dict(min_fillet_radius_mm=round(min(finfo[f]["radius"] for f in fillet), 3) if fillet else None,
                 fillet_faces=len(fillet), chamfer_faces=len(chamfer),
                 min_chamfer_width_mm=round(min(finfo[f]["width"] for f in chamfer), 3) if chamfer else None)
    return edges, sizes


def convexity(m, pts):
    """Per point: True convex / False concave, from the nearest mesh edge's face_adjacency_convex."""
    from scipy.spatial import cKDTree
    mid = m.vertices[m.face_adjacency_edges].mean(1)
    ang = m.face_adjacency_angles
    keep = ang > np.radians(SOFT_DEG)                         # only creased mesh edges carry the crease's sign
    tree = cKDTree(mid[keep])
    _, j = tree.query(pts)
    return m.face_adjacency_convex[keep][j]


def _jobs(ctx, n, es):
    """What the job rules need for part n: the rule parameters (settings `edges`, defaults in part_settings.json _defaults), the
    print frame (first layers), the ends of the sleeves pressed into it (press lands) and its declared sharp edges."""
    from checks import press_lib as PL
    from checks.modules.press import _sleeve_axes, sleeve_sets
    eff = P.effective(ctx, n)
    Tp = P.print_mesh(ctx, n, eff, with_transform=True)[1] if eff["up"] is not None else None
    first = es.get("first_layers_mm") or eff["layer_height_mm"] or 0.2
    ends = []
    for sn in sleeve_sets(ctx.body, n):
        for ax in _sleeve_axes(ctx.body, sn)[0]:
            if ax is not None:
                ends += [(np.asarray(ax[0], float), np.asarray(ax[2], float)), (np.asarray(ax[1], float), np.asarray(ax[2], float))]
    return dict(
        mate_mm=float(es.get("mate_mm", MATE_MM)), concave_mate_mm=float(es.get("concave_mate_mm", MATE_MM)),
        Tp=Tp, first_layers_mm=float(first), ends=ends,
        land_r=PL.TOOLS["anvil_face_dia_mm"] / 2.0 + float(es.get("press_land_margin_mm", 0.0)), land_plane_mm=float(es.get("press_land_plane_mm", MATE_MM)),
        bore_max_r=float(es.get("bore_max_radius_mm", 0.0)), bore_min_span=float(es.get("bore_min_span_deg", 360.0)),
        pockets=[(np.asarray(ctx.parts[h]["bounds_mm"], float)[0] - float(es.get("pocket_mm", 0.0)),
                  np.asarray(ctx.parts[h]["bounds_mm"], float)[1] + float(es.get("pocket_mm", 0.0)), f"{k}_pocket")
                 for h in ctx.parts for k in [ctx.rel.hardware_kind(h)] if k in (es.get("pocket_hardware_kinds") or []) and ctx.parts[h].get("bounds_mm")
                 and ctx.parts[h].get("owning_link") == ctx.parts[n].get("owning_link")],
        near_parts=set(es.get("sharp_ok_near_parts", [])),
        regions=[(np.asarray(r["centre_mm"], float), float(r["radius_mm"]), r.get("why") or "declared_region") for r in es.get("sharp_ok_regions", [])],
        boxes=[(np.asarray(b["lo_mm"], float), np.asarray(b["hi_mm"], float), b.get("why") or "declared_box") for b in es.get("sharp_ok_boxes", [])])


def _job(e, J):
    """The job that keeps sharp edge e sharp, or None (free). In order: declared (a region / box / near part of the definition's
    `edges` block), <kind>_pocket (wholly inside the box of a hardware part of a pocket_hardware_kinds kind on the part's link,
    grown by pocket_mm: a captive nut's flats and seat), first_layers (wholly within first_layers_mm of the bed along process.up:
    the bed outline and the ceilings beside it keep their support; elephant_foot judges the outline), sleeve_press_land (wholly
    within press_land_plane_mm of a pressed sleeve's end plane and within the anvil face radius + press_land_margin_mm of its axis:
    the press tool or spacer bears there), bore_floor_or_head_seat (concave, on a hole of radius <= bore_max_radius_mm spanning
    >= bore_min_span_deg), covered_by_mate (both faces within mate_mm of a neighbour, hardware included), mating_face (the edge
    or one face within mate_mm), concave_near_mate (concave, within concave_mate_mm of a neighbour: its round would grow into the
    neighbour's corner)."""
    poly = e["poly"]
    if e.get("mate") is not None and e["mate"] in J["near_parts"]:
        return "declared_near_part"
    for c, r, why in J["regions"]:
        if np.linalg.norm(e["p"] - c) <= r:
            return why
    for lo, hi, why in J["boxes"]:
        if np.all(poly >= lo) and np.all(poly <= hi):
            return why
    for lo, hi, why in J["pockets"]:
        if np.all(poly >= lo) and np.all(poly <= hi):
            return why
    if J["Tp"] is not None and float((poly @ J["Tp"][:3, :3].T + J["Tp"][:3, 3])[:, 2].max()) < J["first_layers_mm"] + 1e-3:
        return "first_layers"
    for o, dv in J["ends"]:
        a = (poly - o) @ dv
        if np.all(np.abs(a) < J["land_plane_mm"]) and float(np.linalg.norm((poly - o) - np.outer(a, dv), axis=1).max()) < J["land_r"]:
            return "sleeve_press_land"
    if not e["convex"] and any(r <= J["bore_max_r"] and span >= J["bore_min_span"] for r, span in e["holes"]):
        return "bore_floor_or_head_seat"
    if all(e["faces_covered"]):
        return "covered_by_mate"
    if e["mate"] is not None or any(e["faces_covered"]):
        return "mating_face"
    if not e["convex"] and e["dist_mate"] < J["concave_mate_mm"]:
        return "concave_near_mate"
    return None


def picture(m, edges, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    shade = 0.5 + 0.45 * np.clip(m.face_normals @ light, 0, 1)
    for ax, (i, j, k), name in zip(axs, [(0, 2, 1), (1, 2, 0), (0, 1, 2)], ["front (x-z)", "side (y-z)", "top (x-y)"]):
        o = np.argsort(m.triangles_center[:, k] * (-1 if k != 2 else 1))
        ax.add_collection(PolyCollection(m.triangles[o][:, :, [i, j]], facecolors=np.c_[shade[o], shade[o], shade[o] * 1.02].clip(0, 1), edgecolors="none"))
        for kind, col, lw in (("intended", "green", 0.8), ("free", "red", 1.4)):
            seg = [e["poly"][:, [i, j]] for e in edges if e.get("sharp_where") == kind]
            if seg:
                ax.add_collection(LineCollection(seg, colors=col, linewidths=lw))
        ax.autoscale(); ax.set_aspect("equal"); ax.set_title(name, fontsize=8); ax.tick_params(labelsize=6)
    fig.suptitle(title + "  (red: free, green: kept sharp for a job)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


@register("edges", lambda ctx: bool(_targets(ctx)), context=("parts", "soft_kinks", "sharp_edges_intended*"),
          warnings=("sharp_edges_free", "sharp_corners_free"))
def run(ctx):
    """Per printed part: every sharp edge (dihedral, length, location, convex / concave) and the job that keeps it sharp (intended,
    by reason: context) or none (free: finding), sharp corners, smallest fillet and chamfer; a picture per part."""
    from collections import Counter
    from checks.modules.overhang import _neighbour_distance
    per, cases, evidence = {}, [], []
    ev = dict(parts=0, sharp_edges_free=0, sharp_corners_free=0, soft_kinks=0, sharp_edges_intended=0)
    fbp = Findings(ev)
    for n in _targets(ctx):
        fbp.part(n)
        t0 = time.time()
        p = ctx.parts[n]
        edges, sizes = audit(BL.src(p["native_step"]), p.get("native_step_offset_mm"))
        m = ctx.solid(n)[0]
        sharp = [e for e in edges if e["kind"] == "sharp"]
        if sharp:
            pts = np.array([e["p"] for e in sharp])
            cvx = convexity(m, pts)
            # the nearest neighbour surface of any direction (the last pair; the facing / pressed pairs need the edge's normal), hardware
            # included: a screw head, nut or sleeve covers what it sits on. The edge's own point, and a point on each of its two faces
            side = np.array([s if s is not None else np.full(3, np.nan) for e in sharp for s in e["sides"]])
            q = np.vstack([pts, np.where(np.isnan(side), np.repeat(pts, 2, axis=0), side)])     # a missing side point: masked below
            *_, d_all, who_all = _neighbour_distance(ctx, n, q, np.zeros_like(q), fasteners=True)
            d, who = d_all[:len(pts)], who_all[:len(pts)]
            ds = np.where(np.isnan(side[:, 0]), np.inf, d_all[len(pts):]).reshape(-1, 2)
            jobs = _jobs(ctx, n, ctx.settings(n).get("edges") or {})
            for e, c, dd, w, (s1, s2) in zip(sharp, cvx, d, who, ds):
                e["convex"] = bool(c)
                e["mate"] = w if dd < jobs["mate_mm"] else None
                e["faces_covered"] = [bool(s1 < jobs["mate_mm"]), bool(s2 < jobs["mate_mm"])]
                e["dist_mate"], e["nearest"] = float(dd), w
                e["job"] = _job(e, jobs)
                e["sharp_where"] = "free" if e["job"] is None else "intended"
        free = [e for e in sharp if e["job"] is None]
        kept = [e for e in sharp if e["job"] is not None]
        # corners: vertices (rounded to 1 um) where >= 3 free sharp edges end
        ends = Counter(tuple(np.round(x, 3)) for e in free for x in (e["a"], e["b"]))
        corners = [np.array(k) for k, c in ends.items() if c >= 3]
        rows = sorted(free, key=lambda e: -e["dev"] * e["length"])
        by_reason = {}
        for e in kept:
            b = by_reason.setdefault(e["job"], dict(edges=0, length_mm=0.0, convex=0, concave=0))
            b["edges"] += 1; b["length_mm"] += e["length"]; b["convex" if e["convex"] else "concave"] += 1
        for b in by_reason.values():
            b["length_mm"] = round(b["length_mm"], 1)
        r = dict(edges=len(edges), smooth=sum(e["kind"] == "smooth" for e in edges), chamfer_edges=sum(e["kind"] == "chamfer" for e in edges),
                 soft_kinks=sum(e["kind"] == "soft kink" for e in edges), sharp_free=len(free), sharp_intended=len(kept),
                 sharp_intended_length_mm=round(sum(e["length"] for e in kept), 1), sharp_intended_by_reason=dict(sorted(by_reason.items())),
                 sharp_free_convex=sum(e["convex"] for e in free), sharp_free_concave=sum(not e["convex"] for e in free),
                 sharp_free_length_mm=round(sum(e["length"] for e in free), 1),
                 sharpest_free_deg=round(max((e["dev"] for e in free), default=0.0), 1), sharp_corners_free=len(corners), **sizes,
                 free=[dict(dihedral_dev_deg=round(e["dev"], 1), length_mm=round(e["length"], 2), convex=e["convex"], location_mm=np.round(e["p"], 2).tolist(),
                            nearest_part=e["nearest"], nearest_mm=round(e["dist_mate"], 2)) for e in rows],
                 mating_parts=dict(Counter(e["mate"] for e in sharp if e["mate"])))
        if ctx.out_dir is not None:     # every sharp edge and corner with its location, for looking up what the picture marks
            import json as _json
            lst = ctx.out_dir / f"edges-{n}.json"
            lst.write_text(_json.dumps(dict(part=n, frame="manifest (mm)",
                edges=[dict(where=e["sharp_where"], job=e["job"], dihedral_dev_deg=round(e["dev"], 1), length_mm=round(e["length"], 2), convex=e["convex"],
                            mating_part=e["mate"], faces_covered=e["faces_covered"], location_mm=np.round(e["p"], 2).tolist()) for e in sorted(sharp, key=lambda e: -e["dev"] * e["length"])],
                corners=[np.round(c, 2).tolist() for c in corners]), indent=0))
            evidence.append(str(lst))
            f = ctx.out_dir / f"edges-{n}.png"
            picture(m, sharp, f, f"{n}: {r['sharp_free']} free sharp edges ({r['sharp_free_length_mm']} mm), {r['sharp_intended']} kept sharp for a job")
            evidence.append(str(f))
        r["seconds"] = round(time.time() - t0, 1); tick("edges", t0)
        per[n] = r
        ev["parts"] += 1; ev["sharp_edges_free"] += r["sharp_free"]; ev["sharp_edges_intended"] += r["sharp_intended"]
        for why, b in by_reason.items():
            k = "sharp_edges_intended_" + "".join(ch if ch.isalnum() else "_" for ch in why)
            ev[k] = ev.get(k, 0) + b["edges"]
        ev["sharp_corners_free"] += r["sharp_corners_free"]; ev["soft_kinks"] += r["soft_kinks"]
        if free:
            w = rows[0]
            cases.append(dict(part=n, mating_part=None, pose=None, location_mm=np.round(w["p"], 2).tolist(), value=r["sharp_free_length_mm"], unit="mm free sharp edge length",
                              what=f"{r['sharp_free']} free sharp edges ({r['sharp_free_convex']} convex, {r['sharp_free_concave']} concave), {r['sharp_corners_free']} corners; "
                                   f"longest-worst {round(w['length'], 2)} mm at {round(w['dev'], 1)} deg; smallest fillet {r['min_fillet_radius_mm']} mm"))
    cases.sort(key=lambda c: -c["value"])
    return dict(per_part=per, worst_cases=cases, bad_events=ev, findings_by_part=fbp.done(), evidence=evidence,
                notes=f"B-rep edges; dihedral deviation between face normals at the edge midpoint: smooth < {SOFT_DEG:g}, soft kink < {SHARP_DEG:g}, sharp above; "
                      f"chamfer = planar strip <= {CHAMFER_MAX_MM:g} mm wide between two edges deviating >= {SOFT_DEG:g} deg, one of them > {SHARP_DEG:g} and < 80 deg; "
                      f"each sharp edge judged on the edge and its two faces ({SIDE_MM} mm off the edge) against every neighbour at standing, hardware included. "
                      "A sharp edge with a job is intended (context, by reason): " + " ".join(_job.__doc__.split("In order: ", 1)[1].split()) +
                      " Rule parameters: the part's settings `edges` (defaults in part_settings.json _defaults). Free = no job (finding); "
                      "convexity from the mesh crease at the edge; corner = >= 3 free sharp edges at one vertex")
