"""fastener_motion: every screw (head, shank, protruding tip) against the non-fastener parts on OTHER links over the pose set (and, on request, the
range of the joints given with --joints): overlap (mm3, exact manifold boolean, split head / shank / tip) and minimum distance (mm) per screw with
the worst pose; plus screws whose head sits inside a part of their own link at standing (stale models). clearance, fit and collision_sweep skip
fasteners, which hid the STS3250 case-ear PA2 heads against the hip part on roll-flip Stage 4. Poses that set a joint beyond its declared
range (body definitions `joints:`, core.declare_ranges) are measured and reported apart (beyond_declared_range: per pose its joints, per
screw and part the measurements), not in `others` / worst_cases. Poses at a controller limit (range_sweep.controller_limit: D-15
corners and leg combinations outside the pose library, owner M-386yga) likewise go to controller_limit, as in clearance and collision_sweep."""
from __future__ import annotations

import time

import numpy as np

from checks import bodylib as BL
from checks import screwlib as SL
from checks.core import FINE_STEP_MAX_MB, beyond_declared, kit, range_report, tick
from checks.registry import RANGE_KEYS, Findings, range_findings_by_part, register, owner as part_owner

TIP_MM = 3.0            # the tip zone: last 3 mm of the screw
HEAD_IN_PLATE_MM3 = 1.0  # head volume inside a same-link part at standing above this = a screw model placed inside its own plate
OVERLAP_MM3 = 1e-3


HEAD_SAMPLES = 6000      # points sampled in a screw zone when its mesh does not sew into an OCC solid


def volume_samples(tm, n=HEAD_SAMPLES):
    """(points, cell volume mm3): a grid of about n points inside closed mesh tm. Made before a fork: trimesh's inside test
    does not survive macOS fork (the forked confirmation died on 2 IMU_M2x6 heads, T-6gptaj)."""
    vol = float(abs(tm.volume))
    if vol <= 0:
        return np.zeros((0, 3)), 0.0
    lo, hi = tm.bounds
    s = (vol / n) ** (1 / 3)
    pts = np.stack(np.meshgrid(*[np.arange(lo[i] + s / 2, hi[i], s) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    return pts[tm.contains(pts)], s ** 3


def sampled_inside_mm3(samples, solids):
    """Volume (mm3) of a mesh inside OCC solids from its volume_samples, each point classified (BRepClass3d) against the solids whose
    boxes hold it. The fallback of overlaps_on_step (a positive control, a head pushed 0.5 mm into B0196, read 2.84 mm3 by samples
    against 2.58 exact, T-s26f99)."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt
    from checks import brep as L
    pts, cell = samples
    boxes = [L.aabb(x) for x in solids]
    inside = 0
    for p in pts:
        for x, b in zip(solids, boxes):
            if np.all(p >= b[0]) and np.all(p <= b[1]):
                if BRepClass3d_SolidClassifier(x.wrapped, gp_Pnt(*map(float, p)), 1e-6).State() == TopAbs_IN:
                    inside += 1
                    break
    return inside * cell


def overlaps_on_step(ctx, n, probes, threshold, *, sample_head=False):
    """Exact common with nearby supplier solids, using the screw mesh's original faces in the part's manifest frame."""
    from checks import brep as L
    from checks.modules.fit import _shape
    from checks.modules.gaps import EXACT_BIG_STEP_S

    if ctx.parts[n].get("placement_offset_mm"):
        return "STEP placement not reproduced"
    if sample_head:
        head_mesh = kit.tm(probes["head"])
        try:
            head_samples = volume_samples(head_mesh)    # trimesh's inside test must run before the fork
            sample_error = None if len(head_samples[0]) else "no interior head samples"
        except Exception as exc:  # noqa: BLE001
            sample_error = f"head sampling failed: {exc}"

    def one():
        from build123d import Compound
        sh = _shape(ctx, n, {})
        if sh is None:
            return "STEP unreadable"
        probes_iter = iter(probes.items())
        key, probe = next(probes_iter)
        bounds = _bbox(probe)
        solids = [s for s in sh.solids() if L.aabb_gap(L.aabb(s), bounds) <= 0.05]
        if not solids:
            return {key: 0.0}
        nearby = Compound(children=solids)

        mesh = head_mesh if sample_head else kit.tm(probe)
        try:
            solid = L.polyhedral_solid(mesh)
        except RuntimeError:
            if not sample_head:
                raise
            if sample_error:
                return sample_error
            return {key: sampled_inside_mm3(head_samples, solids), "sampled": True}
        v = L.common_volume_mm3(solid, nearby, strict=True)
        values = {key: v}
        if v > threshold:
            for zone, piece in probes_iter:
                values[zone] = 0.0 if piece.is_empty() else L.common_volume_mm3(
                    L.polyhedral_solid(kit.tm(piece)), nearby, strict=True)
        return values

    try:
        return L.bounded(one, EXACT_BIG_STEP_S)
    except (L.CallTimeout, RuntimeError) as e:
        return f"exact common not found ({str(e)[:60]})"


def head_inside_step_mm3(ctx, head, n):
    return overlaps_on_step(ctx, n, {"head": head}, HEAD_IN_PLATE_MM3, sample_head=True)


def _zones(mf, g):
    """Head / shank / tip manifolds of a screw (frame of its mesh) split along its axis; None for a screw without geometry."""
    if g is None:
        return None
    d, h = np.asarray(g["_d"]), np.asarray(g["_head"])
    s0 = float(h @ d)
    head = mf.trim_by_plane((-d).tolist(), -(s0 + g["head_height_mm"]))
    tip = mf.trim_by_plane(d.tolist(), s0 + g["length_mm"] - TIP_MM)
    shank = mf.trim_by_plane(d.tolist(), s0 + g["head_height_mm"]).trim_by_plane((-d).tolist(), -(s0 + g["length_mm"] - TIP_MM))
    return dict(head=head, shank=shank, tip=tip)


def _bbox(mf):
    return np.array(mf.bounding_box()).reshape(2, 3)


def _poses(ctx):
    """[(name, q)]: the pose set, plus the range poses of the joints named with --joints (opt in)."""
    P = [(n, q) for n, _, q in ctx.poses]
    joints = getattr(ctx, "joints", None)
    if joints:
        st, step = ctx.body.standing, getattr(ctx, "step_deg", None) or 10.0
        for jn in joints:
            ps, _ = BL.pose_set(ctx.body, jn, step)
            P += [(f"range {jn}: " + ", ".join(f"{k} {v:+.0f}" for k, v in p.items()), {**st, **p}) for p in ps]
    return P


def _screw_names(ctx, touching):
    links = {ctx.link(n) for n in ctx.scope}
    names = {k for k, p in ctx.parts.items() if SL.mount_check().kind(p) == "screw" and p["owning_link"] in links}
    return sorted(names | set(touching))


@register("fastener_motion", lambda ctx: bool(ctx.scope), context=("screws", "other_limb_pairs_left_out", "beyond_declared_range_*", "controller_limit_*"),
          warnings=RANGE_KEYS + ("screws_unmeasured",))
def run(ctx):
    from checks.modules.gaps import large_overlap_step
    """Per screw of the scoped links or touching a scoped part: overlap (mm3, head / shank / tip) and minimum distance (mm) against non-fastener parts on other links over the poses, worst pose; screws whose head sits inside a part of their own link."""
    t0 = time.time()
    body, parts, MC = ctx.body, ctx.parts, SL.mount_check()
    touching = SL.screws_of_scope(ctx)
    names = _screw_names(ctx, touching)
    poses = _poses(ctx)
    search = ctx.search_mm
    rel = ctx.rel
    hw = lambda n: rel.is_fastener(n) and not rel.is_sleeve_set(n)    # noqa: E731  sleeve sets are part of the printed part they are pressed into
    # other links: the parts that collide as rigid bodies (role class no_collision left out) and no fasteners (a sleeve set is a few
    # tubes in a hole of the part it sits in; its boolean against a screw costs minutes); body shells only on request
    cand = [n for n in parts if not rel.is_fastener(n) and not rel.in_class(n, "no_collision") and (ctx.include_shells or not rel.is_shell(n))]
    corners = {n: np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) for n in cand for b in [parts[n]["bounds_mm"]]}
    Tc, large_steps = {}, {}

    def has_large_step(n):
        if n not in large_steps:
            large_steps[n] = large_overlap_step(parts[n])
        return large_steps[n]

    def link_T(lk, qi):
        return Tc.setdefault((lk, qi), body.link_T(lk, poses[qi][1]))

    def wbox(c, lk, qi):
        T = link_T(lk, qi)
        w = c @ T[:3, :3].T + T[:3, 3]
        return w.min(0), w.max(0)

    beyond_q = [beyond_declared(body, q) for _, q in poses]      # per pose: joints outside their declared range ([] = a design pose)
    from checks.modules.range_sweep import controller_limit
    limit_q = [[] if b else controller_limit(body, q) for b, (_, q) in zip(beyond_q, poses)]   # D-15 corners and leg combinations outside the library (M-386yga)
    per_screw, unmeasured = {}, []
    limb = body.limb_of()                  # limbs from the joint tree (checks/relations.py), as clearance and the sweeps
    other_limb = set()                     # (screw, part) on two different limbs: WBC self-collision limits, left out and listed
    for sn in names:
        p = parts[sn]
        try:
            m = body.mesh(sn)
            mf = kit.mf(m)
            if mf.is_empty():
                raise ValueError("empty manifold")
            g = MC.screw_geometry(m)
        except Exception as exc:  # noqa: BLE001
            unmeasured.append(f"{sn}: {type(exc).__name__}: {exc}")
            continue
        zones = _zones(mf, g)
        lk = p["owning_link"]
        b = m.bounds
        sc = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        rows_d, rows_b, rows_l, cache = {}, {}, {}, {}
        for qi, (pn, q) in enumerate(poses):
            rows = rows_b if beyond_q[qi] else rows_l if limit_q[qi] else rows_d
            slo, shi = wbox(sc, lk, qi)
            Ts = link_T(lk, qi)
            for n in cand:
                ln = parts[n]["owning_link"]
                if ln == lk:
                    continue
                if limb.get(lk) and limb.get(ln) and limb[lk] != limb[ln]:
                    other_limb.add((sn, n))
                    continue
                lo, hi = wbox(corners[n], ln, qi)
                if np.linalg.norm(np.maximum(0.0, np.maximum(slo - hi, lo - shi))) > search:
                    continue
                Trel = np.linalg.inv(link_T(ln, qi)) @ Ts      # screw into the part's frame
                key = (n, tuple(np.round(Trel, 3).ravel()))
                if key not in cache:
                    ctx.solid(n)
                    sm = mf.transform(Trel[:3, :4])
                    v = float((sm ^ ctx.mf[n]).volume())
                    z, cen, confirmation = None, None, {}
                    if v > OVERLAP_MM3:
                        zt = _zones_t(zones, Trel)
                        screening = v
                        if has_large_step(n):
                            ex = overlaps_on_step(ctx, n, {"screw": sm, **zt}, OVERLAP_MM3)
                            if isinstance(ex, dict):
                                v = ex.pop("screw")
                                z = ex
                                confirmation = dict(overlap_screening_mm3=round(screening, 5), overlap_exact_mm3=v)
                            else:
                                confirmation = dict(overlap_exact_note=ex)
                        if v > OVERLAP_MM3:
                            if z is None:
                                z = {k: float((piece ^ ctx.mf[n]).volume()) for k, piece in zt.items()}
                            cen = np.round(kit.tm(sm ^ ctx.mf[n]).center_mass @ link_T(ln, qi)[:3, :3].T + link_T(ln, qi)[:3, 3], 2).tolist()
                    d = 0.0 if v > OVERLAP_MM3 else float(sm.min_gap(ctx.mf[n], search))
                    cache[key] = (v, min(d, search), z, cen, confirmation)
                v, d, z, cen, confirmation = cache[key]
                r = rows.setdefault(n, dict(part=n, link=ln, max_overlap_mm3=0.0, pose_of_max=None, zones_at_max=None, location_mm=None,
                                            min_distance_mm=search, pose_of_min=None, poses_overlapping=0, poses_measured=0))
                r["poses_measured"] += 1
                if v > OVERLAP_MM3:
                    r["poses_overlapping"] += 1
                if v > OVERLAP_MM3 and v > r["max_overlap_mm3"]:
                    r.update(max_overlap_mm3=v, pose_of_max=pn, _qi=qi, _Trel=Trel, zones_at_max={k: round(x, 3) for k, x in z.items()},
                             location_mm=cen, _confirmation=confirmation)
                elif "overlap_exact_mm3" in confirmation and v <= OVERLAP_MM3:
                    r["poses_cleared_on_step"] = r.get("poses_cleared_on_step", 0) + 1
                if d < r["min_distance_mm"]:
                    r.update(min_distance_mm=round(d, 3), pose_of_min=pn)
        for r in list(rows_d.values()) + list(rows_b.values()) + list(rows_l.values()):       # worst pose again with the part's full manifest mesh (the screening solid is decimated / coarser)
            Trel = r.pop("_Trel", None); r.pop("_qi", None)
            r.update(r.pop("_confirmation", {}))
            if Trel is not None and "overlap_exact_mm3" not in r:
                try:
                    r["exact_overlap_at_max_mm3"] = round(float((mf.transform(Trel[:3, :4]) ^ kit.mf(body.mesh(r["part"]))).volume()), 3)
                except Exception:  # noqa: BLE001
                    r["exact_overlap_at_max_mm3"] = None
        # head against parts of its own link at standing (neutral frame: same link, no pose)
        own = []
        for n in parts:
            pn_ = parts[n]
            if n == sn or hw(n) or pn_["owning_link"] != lk or rel.in_class(n, "audit_skip"):
                continue
            nb = np.array(pn_["bounds_mm"], float)
            if np.any(m.bounds[0] > nb[1]) or np.any(m.bounds[1] < nb[0]):
                continue
            ctx.solid(n)
            v = float((zones["head"] ^ ctx.mf[n]).volume())
            if v > 1e-3:
                o = dict(part=n, head_overlap_mm3=v, role=pn_.get("role"))
                # confirmed on the part's own STEP solids whenever it has one: a neighbour outside the scope is screened by its
                # coarse mesh, which closes a board's screw holes (IMU_M2x6 heads 1.97 mm3 in body_IMU_4517 from Neck / head, 0 in
                # the torso's own run, T-6gptaj); big STEPs as before (T-s26f99)
                if v > HEAD_IN_PLATE_MM3 and (pn_.get("native_step") or pn_.get("native_step_unmodified")):
                    ex = head_inside_step_mm3(ctx, zones["head"], n)
                    if isinstance(ex, dict):
                        o.update(head_overlap_screening_mm3=round(v, 5), head_overlap_mm3=ex["head"],
                                 confirmed_on_step="sampled on STEP solids" if ex.get("sampled") else "exact solid common")
                    else:
                        o["confirm_note"] = ex
                own.append(o)
        hv = float(zones["head"].volume())
        own.sort(key=lambda r: -r["head_overlap_mm3"])
        per_screw[sn] = dict(link=lk, touches=touching[sn]["touched"] if sn in touching else [], head_height_mm=g["head_height_mm"],
                             head_dia_mm=round(2 * g["r_head_mm"], 2), length_mm=g["length_mm"], head_volume_mm3=round(hv, 2),
                             others=sorted(rows_d.values(), key=lambda r: (-r["max_overlap_mm3"], r["min_distance_mm"]))[:6],
                             beyond_declared_range=[dict(r, joints_at_max=beyond_q[[n for n, _ in poses].index(r["pose_of_max"])] if r["pose_of_max"] else None)
                                                    for r in sorted(rows_b.values(), key=lambda r: (-r["max_overlap_mm3"], r["min_distance_mm"]))[:6]
                                                    if r["max_overlap_mm3"] > OVERLAP_MM3 or r["min_distance_mm"] < search],
                             controller_limit=[dict(r, joints_at_max=limit_q[[n for n, _ in poses].index(r["pose_of_max"])] if r["pose_of_max"] else None)
                                               for r in sorted(rows_l.values(), key=lambda r: (-r["max_overlap_mm3"], r["min_distance_mm"]))[:6]
                                               if r["max_overlap_mm3"] > OVERLAP_MM3],
                             head_inside_own_link_parts=own,
                             stale_head_in_plate=bool(own and own[0]["head_overlap_mm3"] > HEAD_IN_PLATE_MM3))
    tick("fastener_motion", t0)
    cases, per_part = [], {}
    for sn, r in per_screw.items():
        for owner in (r["touches"] or [f"link {r['link']}"]):
            per_part.setdefault(owner, {})[sn] = r
        for o in r["others"]:
            hit = o["max_overlap_mm3"] > OVERLAP_MM3
            what = "closest approach"
            if hit:
                measurement = (f"exact STEP common {o['overlap_exact_mm3']:.5g} mm3" if "overlap_exact_mm3" in o
                               else f"full-mesh {o.get('exact_overlap_at_max_mm3')} mm3")
                what = f"zones {o['zones_at_max']}, {measurement}, {o['poses_overlapping']}/{o['poses_measured']} poses"
            cases.append(dict(part=sn, mating_part=o["part"], pose=o["pose_of_max"] if hit else o["pose_of_min"],
                              location_mm=o["location_mm"] if hit else None, value=o["max_overlap_mm3"] if hit else o["min_distance_mm"],
                              unit="mm3 overlap" if hit else "mm min distance", what=what))
        if r["stale_head_in_plate"]:
            o = r["head_inside_own_link_parts"][0]
            cases.append(dict(part=sn, mating_part=o["part"], pose="standing", location_mm=None, value=o["head_overlap_mm3"],
                              unit="mm3 head inside own plate", what=f"head volume {r['head_volume_mm3']} mm3, same link"))
    order = {"mm3 overlap": 0, "mm3 head inside own plate": 1}         # collisions first, stale screw models after
    cases.sort(key=lambda c: (order.get(c["unit"], 2), -c["value"] if c["unit"].startswith("mm3") else c["value"]))
    n_ov = sum(1 for r in per_screw.values() if any(o["max_overlap_mm3"] > OVERLAP_MM3 for o in r["others"]))
    apart = {f"{sn} x {o['part']}": o for sn, r in per_screw.items() for o in r["beyond_declared_range"]}
    apart = dict(sorted(apart.items(), key=lambda t: (-t[1]["max_overlap_mm3"], t[1]["min_distance_mm"])))
    bposes = [dict(pose=n, joints=b) for (n, _), b in zip(poses, beyond_q) if b]
    lim = {f"{sn} x {o['part']}": o for sn, r in per_screw.items() for o in r["controller_limit"]}
    lim = dict(sorted(lim.items(), key=lambda t: -t[1]["max_overlap_mm3"]))
    ranges, rcount, rfind = range_report(body, {j for _, q in poses for j in q})

    def screw_owner(sn):                      # the scoped part the screw touches, else a scoped part on its link, else the screw
        lk = parts[sn]["owning_link"]
        return part_owner(ctx.scope, *(touching[sn]["touched"] if sn in touching else []), *[n for n in ctx.scope if ctx.link(n) == lk], sn)
    fbp = Findings()
    for sn, r in per_screw.items():
        fbp.add(screw_owner(sn), "screws_overlapping_other_link", any(o["max_overlap_mm3"] > OVERLAP_MM3 for o in r["others"]))
        fbp.add(screw_owner(sn), "screws_head_inside_own_plate", bool(r["stale_head_in_plate"]))
    for u in unmeasured:
        fbp.add(screw_owner(u.split(": ", 1)[0]), "screws_unmeasured")
    range_findings_by_part(fbp, rfind)
    return dict(per_part=per_part, worst_cases=cases[:30], findings_by_part=fbp.done(), beyond_declared_range=dict(poses=bposes, contacts=apart),
                controller_limit=dict(poses=[dict(pose=n, joints=j) for (n, _), j in zip(poses, limit_q) if j], contacts=lim),
                joint_ranges=ranges, range_findings=rfind,
                bad_events=dict(screws=len(per_screw), screws_overlapping_other_link=n_ov,
                                beyond_declared_range_poses=len(bposes),
                                beyond_declared_range_screw_pairs_overlapping=sum(1 for o in apart.values() if o["max_overlap_mm3"] > OVERLAP_MM3),
                                controller_limit_poses=sum(1 for j in limit_q if j), controller_limit_screw_pairs_overlapping=len(lim),
                                **rcount,
                                screws_head_inside_own_plate=sum(r["stale_head_in_plate"] for r in per_screw.values()),
                                screws_unmeasured=len(unmeasured), other_limb_pairs_left_out=len(other_limb)),
                evidence=[], unmeasured=unmeasured, other_limb_pairs=sorted(f"{a} x {b}" for a, b in other_limb),
                notes=f"{len(poses)} poses ({ctx.poses_name}{' + declared joint ranges' if getattr(ctx, 'joints', None) else ''}), {len(bposes)} beyond a declared range "
                      "(measured, in beyond_declared_range, not in others / worst_cases); screw = scoped-link screws + screws touching "
                      f"a scoped part; others = non-fastener parts on other links within {search:g} mm, pairs on two different limbs left out (other_limb_pairs: WBC self-collision limits, as clearance and the sweeps); overlap = manifold boolean of the screw mesh with the "
                      f"screening solid, split head / shank / tip (last {TIP_MM:g} mm); distance capped at {search:g} mm; head inside own plate = head volume "
                      f"overlap with a same-link part at standing above {HEAD_IN_PLATE_MM3:g} mm3; against a bought STEP over {FINE_STEP_MAX_MB:g} MB (coarse screening mesh) "
                      "screening overlaps are confirmed with an exact common of the screw or head mesh faces and the nearby STEP solids; "
                      "the screening value is kept for comparison")


def _zones_t(zones, Trel):
    return {k: v.transform(Trel[:3, :4]) for k, v in zones.items()}
