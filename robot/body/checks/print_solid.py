"""The solid the print checks (walls, bed, small_features, overhang, slicer) measure a part on.

The run's screening solid (ctx.solid, core.screen_solid), except for a mesh-only part whose closed mesh the screening
decimated (to 40k faces, within 1.5 % of its volume): the print checks read that part's full closed mesh
(core.full_closed_mesh). A decimation moves the surface detail they measure: the shin back cover read walls 0.037 vs
0.35 mm, 3 vs 10-12 bed islands and 125 vs ~400 Z steps on identical geometry. Neighbour screening keeps the decimated
solid. Same frame and same print transform as process.print_mesh.
Co-printed parts (a definition's joined_to {part: HOST, how: co_printed...}: one print job, fused): bed and overhang skip the guest
(co_print_host), which sits on its host in the host's job, so its own bed contact and supports mean nothing; the feature checks
(walls, small_features) still read it alone. Uniting guest and host was tried (T-qcem3q item 9, 2026-12-02): their coincident
faces gave 11 voids of 0.0 mm3, 0.0-0.001 mm 'features' and a 0.004 mm wall gap on the chest accent, artefacts of the union."""
from __future__ import annotations

import numpy as np

from checks import core
from checks import process as P


def co_print_host(ctx, n):
    """The part n is printed with as its guest (n's definition: joined_to {part, how: co_printed...}), else None."""
    for j in ((ctx.rel.claims.get(n) or {}).get("joined_to") or []) if getattr(ctx, "rel", None) else []:
        if str(j.get("how", "")).startswith("co_printed") and j.get("part") in ctx.body.parts:
            return j["part"]
    return None


def _own(ctx, n):
    m, how = ctx.solid(n)
    if how.startswith("closed CAD mesh (decimated"):
        full = core.full_closed_mesh(ctx.body, n)
        if full is not None and len(full.faces) > len(m.faces):
            how = (f"closed CAD mesh, full ({len(full.faces)} faces; the neighbour screening solid is decimated to {len(m.faces)})"
                   + how.split(" of its volume)", 1)[1])
            m = full
    return m, how


def solid(ctx, n):
    """(trimesh, how) the print checks measure part n on, built once per run."""
    cache = ctx.__dict__.setdefault("_print_solids", {})
    if n not in cache:
        cache[n] = _own(ctx, n)
    return cache[n]


def print_mesh(ctx, n, eff=None, with_transform=False):
    """process.print_mesh on the print checks' solid: up -> +Z, plate_yaw applied, lowest point at z = 0."""
    eff = eff or P.effective(ctx, n)
    if eff["up"] is None:
        return (None, None) if with_transform else None
    m = solid(ctx, n)[0].copy()
    T = np.eye(4); T[:3, :3] = P.rotation(eff["up"], eff["plate_yaw_deg"])
    m.apply_transform(T)
    dz = -float(m.bounds[0][2])
    m.apply_translation([0.0, 0.0, dz])
    T[2, 3] = dz
    return (m, T) if with_transform else m
