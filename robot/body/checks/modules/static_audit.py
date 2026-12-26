"""static_audit: standing overlap (mm3) of every scoped part against every other non-hardware part whose bounds meet it (exact mesh booleans).
Moved from motor-refit/static_audit.py; limited to the scope (all pairs of the whole body = no scope selector)."""
from __future__ import annotations

import time

import numpy as np

from checks.core import tick
from checks.registry import Findings, register


@register("static_audit", lambda ctx: bool(ctx.scope))
def run(ctx):
    """Standing: overlap volume (mm3) of each scoped part against every other non-fastener part (bounds within 0.2 mm), exact mesh booleans.
    Left out: fasteners and the role class audit_skip (glue, harness, cut material: data/roles.json), as ctx.rel says."""
    from checks.modules.range_sweep import one_servo
    t0 = time.time()
    body = ctx.body
    others = [n for n in body.parts if not ctx.rel.is_fastener(n) and not ctx.rel.in_class(n, "audit_skip")]
    poses = {link: body.link_T(link, body.standing)[:3, :4] for link in {ctx.link(n) for n in others}}
    bb, posed = {}, {}
    for n in others:
        b = body.parts[n]["bounds_mm"]
        corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        T = poses[ctx.link(n)]
        corners = corners @ T[:, :3].T + T[:, 3]
        bb[n] = (corners.min(axis=0), corners.max(axis=0))
    rows, per_part = {}, {}
    for a in ctx.scope:
        if a not in bb:
            continue
        for b in others:
            if b == a or (b in ctx.scope and b < a):
                continue
            A, B = bb[a], bb[b]
            if np.any(A[0] > B[1] + 0.2) or np.any(B[0] > A[1] + 0.2):
                continue
            for n in (a, b):
                if n not in posed:
                    ctx.solid(n)
                    posed[n] = ctx.mf[n].transform(poses[ctx.link(n)])
            v = (posed[a] ^ posed[b]).volume()
            if v > 0.05:
                r = dict(overlap_mm3=float(v), link_a=ctx.link(a), link_b=ctx.link(b))
                j = one_servo(body, a, b)
                if j:
                    r["inside_one_servo"] = j
                cp = ctx.rel.co_printed(a, b)
                if cp:
                    r["co_printed"] = cp
                rows[(a, b)] = r
                per_part.setdefault(a, {})[b] = r
                if b in ctx.scope:
                    per_part.setdefault(b, {})[a] = r
    tick("static audit", t0)
    from checks.modules.gaps import confirm_overlap, confirmed_overlap
    t0, shapes = time.time(), {}
    for (a, b), r in rows.items():            # the screening overlap confirmed as gaps does: exact common of the STEPs, else the full
        if not r.get("inside_one_servo") and not r.get("co_printed"):    # closed solids (T-s26f99: carrier x B0196 21.6 mm3 coarse, 0 exact)
            r.update(confirm_overlap(ctx, a, b, shapes))
    tick("static audit (confirm)", t0)
    counts = lambda r: not r.get("inside_one_servo") and not r.get("co_printed") and confirmed_overlap(r) > 0.05   # noqa: E731
    cases = [dict(part=a, mating_part=b, pose="standing", location_mm=None, value=round(confirmed_overlap(r), 3), unit="mm3 overlap",
                  what="standing overlap" + (" (exact)" if "overlap_exact_mm3" in r else " (full closed solids)" if "overlap_full_mesh_mm3" in r else " (screening mesh)"))
             for (a, b), r in sorted(rows.items(), key=lambda kv: -confirmed_overlap(kv[1])) if counts(r)]
    for c in cases[:5]:
        c["location_mm"] = ctx.locate(c["part"], c["mating_part"], "standing") if "standing" in [p[0] for p in ctx.poses] else None
    fbp = Findings()
    fbp.count("overlapping_pairs_standing", [a for (a, b), r in rows.items() if counts(r)])
    return dict(per_part=per_part, worst_cases=cases[:20], findings_by_part=fbp.done(), bad_events=dict(overlapping_pairs_standing=sum(1 for r in rows.values() if counts(r))),
                context=dict(pairs_inside_one_servo=sum(1 for r in rows.values() if r.get("inside_one_servo")),
                             pairs_co_printed=sum(1 for r in rows.values() if r.get("co_printed")),
                             screening_overlaps_read_clear_when_confirmed=sum(1 for r in rows.values() if not r.get("inside_one_servo") and not r.get("co_printed") and not counts(r))), evidence=[],
                notes="closed screening solids (native STEP for scoped parts), manifold3d boolean volume, pairs reported above 0.05 mm3; same-link and cross-link alike; "
                      "each screening overlap confirmed as the gaps check does (gaps.confirm_overlap: exact OCC common of the STEPs, a bought STEP over the fine limit per "
                      "solid whose box meets the other part, else the finest closed solids) and counted only above 0.05 mm3 confirmed; pairs inside one bought servo (range_sweep.one_servo) "
                      "and pairs a definition declares co_printed (one print job, fused) counted apart")
