"""driver_access: can a driver reach the head of every screw that touches a scoped part at the assembly step that drives it?

Owner 2026-11-29: "screws only need to be accessible at that assembly step". Each screw is measured with only the parts the
declared assembly order (the body definitions' `assembly` sections, assembly.Walker.screw_steps) has placed before its step;
later parts and shells are listed (closed_in_by, covered_later_by), a screw no step names is listed and not measured, and
the finished body reading (every solid, as before) is kept per screw as context (finished_body), never counted as a bad event.

For each screw (the screws whose shank or head seat lies in a scoped part or its steel sleeves, as in the connectivity graph)
the tool path is a cylinder of the driver's blade diameter along the screw axis from the head top outward, long enough to
clear the body (data/tools.json: drive per head type and thread, the tool's swept diameter per drive size from a cited standard or
catalogue, `use` = which tool variant (hex: precision driver or ISO 2936 L-key), settable per run with LAB_CHECKS_DATA; the head
type from the screw's head standard: screw_plan, else its body definition's spec; a screw whose thread neither declares is
listed as not measured). Measured against the
non-hardware parts and steel sleeves present at that step, in the assembly walk's frame (manifest frame, every joint at 0; coarse screening solids, screwlib.screen): obstruction volume (mm3) over the
whole path and over the first 40 mm the blade and hand need, the share of the path volume it fills, and the first
obstructing part with its distance along the path from the head top. A body shell already on at the step is in the way like
any part; in the finished-body context shells are reported apart (shell_obstruction_mm3). A screw whose head
cannot be reached shows as a large obstruction at a short distance, not as a verdict. Other screws' heads are not in the path
solids. Parts on another limb than the screw's are left out (posed away or not attached while it is driven). Where the
straight blade is obstructed, a ball-end L-key is swept over its cone (tools.hex_key.ball_end, 0-25 deg
x 8 azimuths): least obstructed direction and the smallest tilt with a free path (tilt_sweep). Generalises the arm / roll-flip insertion rays of the earlier per-study scripts and the disc rays of mount_check."""
from __future__ import annotations

import time

import numpy as np

from checks import bodylib as BL
from checks import screwlib as SL
from checks.core import tick
from checks.registry import Findings, owner, register

def tool_variant(tdata, kind, size, variant=None):
    """(swept diameter mm, variant name, source) of the tool a run measures with: the drive's `use` variant (data/tools.json
    tools.<drive>.variants: hex_key precision_driver / l_key, each per drive size with its source), else the drive's
    blade_dia_mm. None when the chosen variant has no row for the size (reported as not measured, never guessed)."""
    t = tdata["tools"][kind]
    if "variants" not in t:
        d = t.get("blade_dia_mm", {}).get(size)
        return None if d is None else (float(d), "blade", t.get("blade_source"))
    v = variant or t.get("use")
    tab = t["variants"].get(v)
    d = None if tab is None else tab["dia_mm_by_size"].get(f"{float(size):.1f}")
    return None if d is None else (float(d), v, tab["source"])


def _tilted(out, tilt_deg, az_deg):
    """Unit vector tilt_deg off `out`, turned az_deg about it."""
    u = np.cross(out, [1.0, 0.0, 0.0] if abs(out[0]) < 0.9 else [0.0, 1.0, 0.0]); u /= np.linalg.norm(u); w = np.cross(out, u)
    a, b = np.radians(tilt_deg), np.radians(az_deg)
    return np.cos(a) * out + np.sin(a) * (np.cos(b) * u + np.sin(b) * w)


def tilt_sweep(ctx, head, out, size, cand_of, tdata):
    """Ball-end L-key (data/tools.json tools.hex_key.ball_end, l_key diameter) over the cone up to max_tilt_deg about the screw
    axis: obstruction within path.min_length_mm per direction, the least obstructed direction and the smallest tilt with a free
    path. cand_of(margin) -> {name: world manifold} of parts within margin of the straight axis."""
    be = tdata["tools"]["hex_key"].get("ball_end")
    tv = tool_variant(tdata, "hex_key", size, "l_key")
    if not be or tv is None:
        return dict(error=f"no ball_end / l_key row for hex {size} in data/tools.json")
    dia, _, src = tv
    pc = tdata["path"]
    L = pc["min_length_mm"]
    solids = cand_of(dia / 2.0 + L * np.sin(np.radians(be["max_tilt_deg"])))
    rows, free = [], None
    for tilt in be["tilt_steps_deg"]:
        azs = [0.0] if tilt == 0 else list(np.arange(0.0, 360.0, 360.0 / be["azimuth_steps"]))
        for az in azs:
            r = SL.driver_path(head, _tilted(out, tilt, az), dia / 2.0, L, solids, pc["start_offset_mm"])
            rows.append(dict(tilt_deg=float(tilt), azimuth_deg=round(float(az), 1), obstruction_mm3=r["obstruction_mm3"], first_part=r["first_part"]))
            if free is None and r["obstruction_mm3"] <= 0.0:
                free = float(tilt)
    best = min(rows, key=lambda r: (r["obstruction_mm3"], r["tilt_deg"]))
    return dict(tool="ball-end L-key", dia_mm=dia, length_mm=L, source=f"{src}; {be['source']}", directions=len(rows),
                straight_mm3=rows[0]["obstruction_mm3"], best=best, smallest_free_tilt_deg=free,
                best_per_tilt={str(t): min((r for r in rows if r["tilt_deg"] == t), key=lambda r: r["obstruction_mm3"])["obstruction_mm3"] for t in be["tilt_steps_deg"]})


def measure_screw(ctx, name, info, T, nodes, WB, box, tdata, tilt=True, shells_apart=True):
    """Driver path of one screw against the solids `nodes` (standing frame). shells_apart: body shells among them are reported
    apart (shell_obstruction_mm3) instead of in the headline; off at an assembly step, where a shell already on is in the way
    like any other part."""
    MC = SL.mount_check()
    p = ctx.body.parts[name]
    g = info["geometry"]
    Ts = info["world"]
    R_, t_ = Ts[:3, :3], Ts[:3, 3]
    head = R_ @ np.asarray(g["_head"]) + t_
    out = -(R_ @ np.asarray(g["_d"]))
    spec = MC.screw_spec(p)          # screw_plan, else the body definition's spec; {} when neither declares it
    thread = spec.get("thread")
    ht = SL.head_type(g, thread, tdata, spec.get("head_standard"))
    tl = SL.tool_for(ht, thread, tdata) if thread else None
    row = dict(thread=thread, head_standard=spec.get("head_standard"), spec_source=spec.get("spec_source"), head_type=ht,
               head_world_mm=np.round(head, 2).tolist(), out_axis=np.round(out, 3).tolist(), touches=info["touched"])
    if tl is None:
        row["error"] = (f"no tool in data/tools.json for {ht} {thread}: {spec.get('head_standard') or 'the ' + ht + ' head standard'} has no {thread} "
                        "(data/hardware.json screw_standards; no rows by analogy): declare a standard head that has it" if thread else
                        "thread declared nowhere (no screw_plan, no definition spec): the driver size is unknown")
        return row
    size, _, kind, src = tl
    tv = tool_variant(tdata, kind, size)
    if tv is None:
        row["error"] = f"no {tdata['tools'][kind].get('use', 'blade')} diameter for {kind} {size} in data/tools.json"
        return row
    blade, variant, bsrc = tv
    src = f"{tdata['tools'][kind]['size_source']}; tool: {variant}, {bsrc}"
    pc = tdata["path"]
    length = min(pc["max_length_mm"], max(pc["min_length_mm"], SL.exit_distance(box, head, out) + 1.0))
    radius = blade / 2.0
    # candidates: parts whose standing bounds the path comes within the radius of (axis samples every 5 mm)
    limb = ctx.body.limb_of()
    own = limb.get(p["owning_link"])

    def near_axis(margin, upto):
        """{part: link transform} of parts whose standing bounds come within margin of the axis up to `upto` mm; other-limb parts apart."""
        ss = head[None] + np.arange(0.0, upto + 5.0, 5.0)[:, None] * out[None]
        c, other = {}, []
        for n in nodes:
            lo, hi = WB[n]
            if np.any((ss > lo - margin - 0.5).all(1) & (ss < hi + margin + 0.5).all(1)):
                lk = ctx.body.parts[n]["owning_link"]
                if own and limb.get(lk) and limb[lk] != own:
                    other.append(n)               # on another limb: posed away or not attached while this screw is driven
                    continue
                c[n] = T[lk]
        return c, other

    def placed(cs):
        so, sh_ = {}, {}
        for n, Tn in cs.items():
            mf = SL.screen(ctx, n)[2]       # the coarse screening solid: an unscoped run must not tessellate every supplier STEP at 0.03 mm
            (sh_ if shells_apart and ctx.rel.is_shell(n) else so)[n] = mf.transform(Tn[:3, :4])     # shells apart: they go on last (assembly: covered_later_by)
        return so, sh_
    cand, other_limb = near_axis(radius, length)
    solids, shells = placed(cand)
    res = SL.driver_path(head, out, radius, length, solids, pc["start_offset_mm"])
    near = SL.driver_path(head, out, radius, min(length, pc["min_length_mm"]), solids, pc["start_offset_mm"])   # the blade and the hand behind it
    sh = SL.driver_path(head, out, radius, length, shells, pc["start_offset_mm"])
    row.update(obstruction_within_min_length_mm3=near["obstruction_mm3"], first_distance_within_min_length_mm=near["first_distance_mm"],
               drive=kind, drive_size=size, blade_dia_mm=blade, path_length_mm=round(length, 1), tool_source=src,
               candidates=len(cand), other_limb_parts_left_out=sorted(other_limb), **res,
               shell_obstruction_mm3=sh["obstruction_mm3"], shell_first_distance_mm=sh["first_distance_mm"],
               covered_later_by=[b["part"] for b in sh["by_part"]], shell_by_part=sh["by_part"])
    if tilt and kind == "hex_key" and res["obstruction_mm3"] > 0:
        # the short ball-end key, straight (tilt 0) or tilted in the cone: only where the straight long blade is obstructed (cost).
        # A part further out than the key reaches (the far chassis wall, 79 mm from the shoulder pitch screws' heads) stops the
        # long blade, not the key; the sweep was left out there and the screw read as blocked
        row["tilt_sweep"] = tilt_sweep(ctx, head, out, size, lambda m: placed(near_axis(m, pc["min_length_mm"])[0])[0], tdata)
    return row


def clamped_parts(ctx, name, info, candidates):
    """The candidate parts that the screw really holds: the part, or a sleeve set
    pressed into it, is in mount_check's stack along the shank (mount_check.shank_stations: a bore, pocket or solid within the
    screw's reach), or holds the defined tapped hole the screw ends in (its terminal, interfaces.match_screw). Neutral manifest
    frame, as mount_check. A part the 3 mm ring grazes (a servo shaft beside a horn screw) is not one."""
    import json
    if not candidates:
        return []
    MC = SL.mount_check()
    c = ctx.__dict__.setdefault("_clamp_cache", {})
    if "iface" not in c:
        man = json.loads(open(ctx.manifest).read())
        c["iface"] = MC.I.instances(ctx.body, man)["holes"]
        c["fam"] = json.loads(MC.I.DEFS.read_text())["screw_families"]
    g = info["geometry"]
    head, d, L, hh = np.asarray(g["_head"]), np.asarray(g["_d"]), g["length_mm"], g["head_height_mm"]
    rs = c["fam"].get(MC.screw_spec(ctx.body.parts[name]).get("thread"), {}).get("major_dia_mm", 2 * g["r_shank_mm"]) / 2.0
    term = MC.I.match_screw(c["iface"], head, d, (hh, L)) if c["iface"] else None

    def in_stack(m):
        mesh = ctx.body.mesh(m)
        return any(MC.shank_stations(mesh, MC.rays_for(mesh), head, d, hh, L, rs))
    return [n for n in candidates if (term and term["part"] == n) or in_stack(n) or any(in_stack(s) for s in ctx.rel.sleeve_sets_of(n))]


def _finished(r, named):
    """The compact finished-body reading of a screw (every solid at standing, body shells apart): context only."""
    if "error" in r:
        return dict(error=r["error"])
    return dict(obstruction_mm3=r["obstruction_mm3"], obstruction_within_min_length_mm3=r["obstruction_within_min_length_mm3"],
                first_part=r["first_part"], first_distance_mm=r["first_distance_mm"], blocked_share_pct=r["blocked_share_pct"],
                shell_obstruction_mm3=r["shell_obstruction_mm3"], by_part=r["by_part"], shell_by_part=r["shell_by_part"],
                obstructing_parts_in_no_step=sorted(b["part"] for b in r["by_part"] + r["shell_by_part"] if b["part"] not in named))


@register("driver_access", lambda ctx: bool(ctx.body.parts),
          context=("screws", "screws_measured_at_their_step", "screws_with_obstruction_within_tool_length", "screws_with_obstruction_anywhere_on_path",
                   "screws_with_obstruction_within_10mm"),
          warnings=("screws_touching_parts_not_present_at_their_step", "screws_in_no_assembly_step", "screws_not_measured"))
def run(ctx):
    """Driver path of every scoped screw at the assembly step that drives it (the definitions' assembly order): obstruction volume (mm3) by the parts present at that step, first obstructing part and its distance; screws no step names listed apart."""
    from checks.modules import assembly as A
    from checks.modules import connectivity as CN
    t0 = time.time()
    tdata = SL.tools()
    names = [p["name"] for p in CN.json_manifest(ctx)["parts"]]
    order = A.load_order(names, A.use_claims(names))
    W = A.Walker(ctx, order)
    T = W.T
    found = SL.screws_of_scope(ctx, T)
    drives = W.screw_steps()
    base_only = set(W.base_screws()) - set(drives)
    named = {n for a in order["assemblies"].values() for n in A.named_in(W.parts, a)}
    rows, no_step = {}, {}
    for k, info in sorted(found.items()):
        if k not in drives:
            no_step[k] = dict(touches=info["touched"], why="named only in an assembly base" if k in base_only else
                              ("named in no assembly step" if k in W.screw_names else "not declared a screw (spec kind screw) by any definition"))
            continue
        st = drives[k][0]
        try:
            r, _ = W.screw_at_step(k, st["assembled"], st["later"], info=info)
            fin = measure_screw(ctx, k, info, T, W.nodes, W.WB, W.box, tdata, tilt=False)     # the finished body: context, not counted
            # a part not yet placed counts only when the screw clamps it or ends in it (mount_check's stack and terminal), not
            # when the selection ring merely grazes it
            missing = r["touches_not_yet_assembled"]
            held = clamped_parts(ctx, k, info, missing)
            r.update(touches_not_yet_assembled=held, grazes_not_yet_assembled=[n for n in missing if n not in held])
        except Exception as e:  # noqa: BLE001
            rows[k] = dict(error=repr(e), touches=info["touched"]); continue
        r.update(touches=info["touched"], assembly=st["assembly"], step=st["step"], step_id=st["id"], definition=st["file"], step_seeded=st["seeded"],
                 driven_via=st["via"], present_at_step=len(st["assembled"]), also_named_at=[f"{d['assembly']}:{d['id']}" for d in drives[k][1:]],
                 finished_body=_finished(fin, named))
        rows[k] = r
    per, cases = {n: dict(screws={}, screws_in_no_step={}) for n in ctx.scope}, []
    ml = tdata["path"]["min_length_mm"]
    for k, r in rows.items():
        for n in r["touches"]:
            per[n]["screws"][k] = r
        if r.get("obstruction_mm3", 0) > 0:
            cases.append(dict(part=r["touches"][0], mating_part=r["first_part"], pose=f"manifest frame, at {r['assembly']} step {r['step']} ({r['step_id']})", location_mm=r["head_world_mm"],
                              value=r["obstruction_within_min_length_mm3"], unit=f"mm3 in the first {ml:g} mm of the driver path", total_mm3=r["obstruction_mm3"],
                              what=f"screw {k} ({r['head_type']}, {r['drive']} {r['drive_size']}, blade {r['blade_dia_mm']} mm) at {r['assembly']} step {r['step']} ({r['step_id']}; "
                                   f"{r['present_at_step']} parts present): first obstruction {r['first_part']} {r['first_distance_mm']} mm from the head, "
                                   f"{r['obstruction_mm3']} mm3 ({r['blocked_share_pct']} % of the path) over {r['path_length_mm']} mm to clear the body"
                                   + (f"; ball-end key best {r['tilt_sweep']['best']['obstruction_mm3']} mm3 at {r['tilt_sweep']['best']['tilt_deg']:g} deg" if 'best' in (r.get('tilt_sweep') or {}) else "")))
    for k, r in no_step.items():
        for n in r["touches"]:
            per[n]["screws_in_no_step"][k] = r
    cases.sort(key=lambda c: (-c["value"], -c["total_mm3"]))
    for n, d in per.items():
        v = [r for r in d["screws"].values() if "error" not in r]
        d.update(screws_measured=len(v), max_obstruction_mm3=max([r["obstruction_mm3"] for r in v], default=0.0),
                 max_obstruction_within_min_length_mm3=max([r["obstruction_within_min_length_mm3"] for r in v], default=0.0),
                 min_first_distance_mm=min([r["first_distance_mm"] for r in v if r["first_distance_mm"] is not None], default=None),
                 finished_body_max_obstruction_within_min_length_mm3=max([r["finished_body"].get("obstruction_within_min_length_mm3", 0.0) for r in v], default=0.0))
    ok = [r for r in rows.values() if "error" not in r]
    errs = [k for k, r in rows.items() if "error" in r]
    fb = [r["finished_body"] for r in ok]
    fbp = Findings()                           # each screw's finding to the scoped part it touches (else the screw)
    by = lambda k, r: owner(ctx.scope, *(r.get("touches") or []), k)  # noqa: E731
    fbp.count("screws_in_no_assembly_step", [by(k, r) for k, r in no_step.items()])
    fbp.count("screws_not_measured", [by(k, rows[k]) for k in errs])
    fbp.count("screws_obstructed_within_tool_length_at_best_ball_end_tilt",
              [by(k, r) for k, r in rows.items() if "error" not in r and r.get("obstruction_within_min_length_mm3", 0) > 0
               and (r.get("tilt_sweep") or {}).get("best", {}).get("obstruction_mm3", 1.0) > 0])
    fbp.count("screws_touching_parts_not_present_at_their_step", [by(k, r) for k, r in rows.items() if "error" not in r and r.get("touches_not_yet_assembled")])
    tick("driver_access", t0)
    return dict(per_part=per, worst_cases=cases[:20], findings_by_part=fbp.done(),
                bad_events=dict(screws=len(found), screws_measured_at_their_step=len(ok), screws_in_no_assembly_step=len(no_step),
                                screws_with_obstruction_within_tool_length=sum(1 for c in cases if c['value'] > 0), screws_with_obstruction_anywhere_on_path=len(cases),
                                screws_with_obstruction_within_10mm=sum(1 for r in ok if r.get("first_distance_mm") is not None and r["first_distance_mm"] < 10.0),
                                screws_not_measured=len(errs),
                                screws_obstructed_within_tool_length_at_best_ball_end_tilt=sum(1 for r in ok if r.get("obstruction_within_min_length_mm3", 0) > 0
                                                                                              and (r.get("tilt_sweep") or {}).get("best", {}).get("obstruction_mm3", 1.0) > 0),
                                screws_touching_parts_not_present_at_their_step=sum(1 for r in ok if r.get("touches_not_yet_assembled"))),
                finished_body_context=dict(what="every solid at standing, body shells apart: the old reading, context only, not a bad event",
                                           screws_with_obstruction_within_tool_length=sum(1 for f in fb if f.get("obstruction_within_min_length_mm3", 0) > 0),
                                           screws_whose_path_a_body_shell_covers=sum(1 for f in fb if f.get("shell_obstruction_mm3", 0) > 0),
                                           screws_closed_in_by_later_part=sum(1 for r in ok if r.get("closed_in_by")),
                                           screws_covered_later_by_shell=sum(1 for r in ok if r.get("covered_later_by")),
                                           screws_obstructed_by_parts_in_no_step=sum(1 for f in fb if f.get("obstructing_parts_in_no_step"))),
                screws_in_no_assembly_step=no_step, evidence=[], screws_not_measured=errs,
                notes=f"each screw measured at the assembly step that drives it (the body definitions' `assembly` sections, the order the assembly check walks: a screw step naming it, "
                      f"else a part step carrying it in `with`, its parts then present; the first such step when several name it, the rest in also_named_at): "
                      f"cylinder of the tool blade diameter from {tdata['path']['start_offset_mm']} mm above the head top outward, "
                      f"{ml:g} mm to the exit of the body's bounding box (max {tdata['path']['max_length_mm']:g}, a long precision driver blade, assumption), manifest frame (the bench), "
                      "against the solids present at that step only (body shells already on count like any part; later parts in closed_in_by / closed_in_beyond_reach, later shells in covered_later_by); "
                      "touches_not_yet_assembled: parts the screw clamps or ends in (mount_check's stack and terminal, clamped_parts) that are not placed yet; parts the 3 mm selection ring only grazes in grazes_not_yet_assembled, not counted; a screw no step names is listed in screws_in_no_assembly_step and not measured; finished_body per screw (every solid, shells apart) is context, counted only in finished_body_context; "
                      "parts on another limb than the screw's left out (other_limb_parts_left_out); "
                      "obstruction = sum of exact booleans against each part's coarse screening solid (a voxel-filled open shell can be off in volume, see solid_volume_off_over_5pct); "
                      "other screw heads not in the path; tool data and its sources in data/tools.json (hex_key `use`: precision_driver or l_key; per run with LAB_CHECKS_DATA); "
                      "tilt_sweep: a ball-end L-key over the 0-25 deg cone where the straight blade is obstructed (best direction, smallest free tilt)")
