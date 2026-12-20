"""Cut and round the neck pocket in the spine chassis from supplied tool solids."""

import numpy as np

from design_kit import connector as K


CUT_EDGE_R = (0.4, 0.75)   # convex / concave round of the sharp edges the pocket cut leaves in the chassis (the chassis' own EDGE_R)
CUT_EDGE_R_SMALLER = (0.25, 0.4)   # tried on the edges the full radius refuses


def _on_cutters(m, cutters, tol=2e-3):
    """True when the point m lies on the surface of one of the cutters (an edge the cut made); cutters: [(solid, lo, hi)] with
    their bounding boxes."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_ON
    from OCP.gp import gp_Pnt
    p = None
    for c, lo, hi in cutters:
        if np.any(m < lo - 0.01) or np.any(m > hi + 0.01):
            continue
        if p is None:
            p = gp_Pnt(*map(float, m))
        if BRepClass3d_SolidClassifier(c.wrapped, p, tol).State() == TopAbs_ON:
            return True
    return False


def _try_fillet(sol, items):
    try:
        out = K.fillet_edges(sol, items)
    except Exception:  # noqa: BLE001  (OCC raises Standard_Failure for some edge sets)
        return None
    return out if out is not None and len(out.solids()) == 1 else None


def round_cut_edges(sol, cutters, radii=CUT_EDGE_R, log=print):
    """The sharp edges the pocket cut made (midpoint on a cutter's face) rounded radii (convex, concave): all in one OCC call, else
    in halves recursively (a refused group splits until single edges), then the refused single edges once more at
    CUT_EDGE_R_SMALLER. Edges OCC refuses at both stay sharp and are returned."""
    cb = []
    for c in cutters:
        bb = c.bounding_box()
        cb.append((c, np.array([bb.min.X, bb.min.Y, bb.min.Z]), np.array([bb.max.X, bb.max.Y, bb.max.Z])))
    lo = np.min([q[1] for q in cb], axis=0) - 0.1
    hi = np.max([q[2] for q in cb], axis=0) + 0.1
    inside = lambda m: bool(np.all(m > lo) and np.all(m < hi))

    def cands(s):
        return [(e, cv) for e, cv in K.sharp_edges(s, where=inside) if _on_cutters(K.edge_mid(e), cb)]

    def mids(es):
        return {tuple(np.round(K.edge_mid(e), 2)) for e, _ in es}

    def rad(cv, rr):
        return rr[0] if cv else rr[1]

    refused = []

    def run(s, group, rr):
        out = _try_fillet(s, [(e, rad(cv, rr)) for e, cv in group])
        if out is not None:
            return out, []
        if len(group) == 1:
            return s, list(group)
        h = len(group) // 2
        s, bad1 = run(s, group[:h], rr)
        # the solid changed: find the second half's edges again by their midpoints
        want = mids(group[h:])
        rest = [(e, cv) for e, cv in cands(s) if tuple(np.round(K.edge_mid(e), 2)) in want]
        s, bad2 = run(s, rest, rr) if rest else (s, [])
        return s, bad1 + bad2

    es = cands(sol)
    n0 = len(es)
    sol, bad = run(sol, sorted(es, key=lambda t: tuple(K.edge_mid(t[0]))), radii)
    if bad:
        want = mids(bad)
        again = [(e, cv) for e, cv in cands(sol) if tuple(np.round(K.edge_mid(e), 2)) in want]
        sol, bad = run(sol, again, CUT_EDGE_R_SMALLER) if again else (sol, bad)
    left = cands(sol)
    log(f"chassis pocket: rounded the cut's sharp edges {n0} -> {len(left)} left sharp, valid {sol.is_valid}")
    for e, cv in left:
        refused.append((np.round(K.edge_mid(e), 2).tolist(), "convex" if cv else "concave"))
    return sol, refused


def cut_chassis(src_step, cutters, round_cut=True):
    from build123d import import_step
    ch = max(import_step(str(src_step)).solids(), key=lambda s: s.volume)
    out = K.largest(K.cut_all(ch, cutters))           # in one boolean (one at a time: 14 s instead of 0.4)
    print(f"chassis pocket: {ch.volume - out.volume:.1f} mm3 removed ({ch.volume:.0f} -> {out.volume:.0f} mm3)", flush=True)
    # The cut's own edges rounded (T-ehaxks round 5; round 4 left them sharp after the chassis FEM went 4.14 -> 4.01 with them rounded,
    # which the lead accepted: still about 4x margin)
    if round_cut:
        out, refused = round_cut_edges(out, cutters)
        for m, kind in refused:
            print(f"  left sharp: {kind} edge at {m}", flush=True)
    return ch, out
