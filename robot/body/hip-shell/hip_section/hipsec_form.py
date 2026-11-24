"""Hip section, round 3 (Idle T-5hh75w): the core and the two hip shells as analytic B-rep from a few named parameters.

Round 2 sampled an implicit field on rays and fitted the torso to today's mesh, which copied its lumps and added facets. Here
every surface is a closed-form curve family evaluated exactly, interpolated by one B-spline surface per piece (no mesh, no
field), and joined by OpenCascade booleans and rolling-ball fillets. Frame: +X right, -Y front, +Z up, mm (manifest).

  torso   plan section a superellipse |x / A|^n + |(y - Yc) / B|^n = 1. A, B, Yc, n are natural cubic splines in z through
          five stations (TORSO_STATIONS). The side surface rolls under into a flat underside at Z_U (quarter circle R_U) and
          over into a flat top at Z_TOP (quarter circle R_TOP): the inset of the section follows the circle, so the roll is
          tangent to the planes.
  crotch  between the legs, one loft of rounded-rectangle plan sections (corners R_KC): front Y_KF, back Y_KB, half width
          A_KF at the front; behind the hips (from Y_S back) the section widens into a seat whose half width grows with height
          from A_KF at Z_SW0 to A_KB at Z_SW1 (smootherstep in y and z), so the crotch is narrow where the thighs pass and
          fills the space behind the hips higher up. Flat bottom Z_KB rolled R_KB; fused to the torso with a concave round R_F.
  sockets the core is cut by the cylinder rho <= R_E + G about each hip yaw axis below the underside: the hip shell turns
          inside it at a constant gap G at every yaw. Where the socket wall would run through the battery cells it has a
          window (|y - 2| <= WIN_Y, WIN_Z0..WIN_Z1, corners WIN_R) that the hip shell's end wall covers at standing.
  holes   the underside has a circular hole rho <= R_H about each yaw axis where the yaw-to-pitch connector passes.
  hip     per leg, on the yaw link: a tube about the hip pitch axis (y 2, z 219, along x). Section superellipse
          |dy / A|^N_T + |dz / B|^N_T = 1, B = B_TU above the axis, B_TL below; A = A_T0 hugging the pitch motor, growing in
          the upper outboard part (x X_F0..X_F1, dz DZ0..DZ1, smootherstep in both) to A_T1 round the yaw-to-pitch
          connector's ears and the yellow connector's plate. Outboard end rolled to the plane X_TO (the section shrinks uniformly over R_TO); inboard end is the cylinder rho <= R_E about the yaw
          axis (end wall W_E thick, edge round R_EE). Its top lies at Z_U - G under the core's underside. The yellow
          connector's sweep opens one arc slot about the pitch axis (hip_section_cad.py, from the library sweep).
  wall    every piece is the outer solid minus the same construction with its sizes reduced by WALL (end wall W_E).
"""
from __future__ import annotations

import numpy as np

YAW = np.array([59.0, 2.0])         # right hip yaw axis (x, y), vertical
PITCH_YZ = np.array([2.0, 219.0])   # right hip pitch axis (y, z), along x

# torso (outer skin): plan superellipse |x / A|^n + |(y - Yc) / B|^n = 1 with smooth closed-form functions of z, each about
# the chest height Z_M (dz = z - Z_M): A = A_M - A2 dz^2 - A3 dz^3, B = B_M - B2 dz^2 - B3 dz^3 (convex profiles with monotone
# curvature), Yc = Y_M + Y1 dz + Y2 dz^2, n = N_HI + (N_LO - N_HI) smootherstep((Z_N1 - z) / (Z_N1 - Z_N0)).
TORSO = dict(Z_M=312.0, A_M=84.6, A2=1.919e-4, A3=-1.617e-6, B_M=53.4, B2=2.45e-3, B3=-1.67e-6, Y_M=4.88, Y1=0.0304, Y2=2.1e-4,
             N_LO=2.5, N_HI=2.15, Z_N0=253.0, Z_N1=305.0)
TORSO_DOC = {"Z_M": "chest height (widest section)", "A_M": "half width at the chest", "A2": "half width, quadratic coefficient",
             "A3": "half width, cubic coefficient", "B_M": "half depth at the chest", "B2": "half depth, quadratic coefficient",
             "B3": "half depth, cubic coefficient", "Y_M": "plan centre y at the chest", "Y1": "plan centre, linear coefficient",
             "Y2": "plan centre, quadratic coefficient", "N_LO": "superellipse exponent at the underside",
             "N_HI": "superellipse exponent from Z_N1 up", "Z_N0": "exponent blend start", "Z_N1": "exponent blend end"}

P = dict(
    Z_U=253.1, R_U=10.0, Z_TOP=391.4, R_TOP=10.0,
    Y_KF=-35.0, A_KF=14.0, A_KB=37.0, Y_S=14.0, R_KC=8.0, D_B=0.8, Z_KB=203.4, Z_SW0=206.0, Z_SW1=234.0, R_KB=8.0, R_F=10.0,
    G=0.6, R_E=47.0, W_E=1.0, R_H=18.8,
    WIN_Y=14.0, WIN_Z0=212.0, WIN_Z1=251.0, WIN_R=6.0,
    A_T0=17.0, A_T1=25.5, X_F0=36.0, X_F1=58.0, DZ0=-2.0, DZ1=14.0, B_TU=33.5, B_TL=14.0, N_T=4.5, X_TO=80.0, R_TO=8.0, R_EE=3.0,
    WALL=2.0, Y0=5.7,
)

DOC = {
    "Z_U": ("torso underside plane (outer)", "mm (z)"), "R_U": ("torso lower edge roll", "mm"),
    "Z_TOP": ("torso top plane", "mm (z)"), "R_TOP": ("torso top edge roll", "mm"),
    "Y_KF": ("crotch front", "mm (y)"), "D_B": ("crotch back inset from the torso back at the underside", "mm"), "A_KF": ("crotch half width, front", "mm"),
    "A_KB": ("crotch half width, back (seat)", "mm"), "Y_S": ("seat front (behind the hips)", "mm (y)"), "R_KC": ("crotch plan corner round", "mm"),
    "Z_KB": ("crotch bottom plane", "mm (z)"), "Z_SW0": ("seat widening start (height)", "mm (z)"),
    "Z_SW1": ("seat widening end (height)", "mm (z)"),
    "R_KB": ("crotch bottom edge round", "mm"), "R_F": ("crotch-to-underside round (concave)", "mm"),
    "G": ("seam gap (hip shell to core)", "mm"), "R_E": ("hip shell inboard end wall radius about the yaw axis", "mm"),
    "W_E": ("hip shell end wall thickness", "mm"), "R_H": ("underside hole radius about the yaw axis", "mm"),
    "WIN_Y": ("socket window half width about y 2", "mm"), "WIN_Z0": ("socket window bottom", "mm (z)"),
    "WIN_Z1": ("socket window top", "mm (z)"), "WIN_R": ("socket window corner round", "mm"),
    "A_T0": ("hip tube half width (y) at the motor", "mm"), "A_T1": ("hip tube half width at the outboard end", "mm"),
    "X_F0": ("hip tube widening start", "mm (x)"), "X_F1": ("hip tube widening end", "mm (x)"),
    "DZ0": ("hip tube widening, lowest height above the pitch axis", "mm"),
    "DZ1": ("hip tube widening, full above this height", "mm"),
    "B_TU": ("hip tube half height above the pitch axis", "mm"), "B_TL": ("hip tube half height below the pitch axis", "mm"),
    "N_T": ("hip tube superellipse exponent", "-"), "X_TO": ("hip tube outboard end plane", "mm (x)"),
    "R_TO": ("hip tube outboard end roll", "mm"), "R_EE": ("hip tube end wall edge round", "mm"),
    "WALL": ("shell wall", "mm"), "Y0": ("core front / back split plane", "mm (y)"),
}


# ------------------------------------------------------------------------------------------------ closed-form curves
def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def superellipse(A, B, n, t):
    """Points of |x / A|^n + |y / B|^n = 1 at parameter t (the angle of the matching circle): (x, y)."""
    c, s = np.cos(t), np.sin(t)
    return A * np.sign(c) * np.abs(c) ** (2.0 / n), B * np.sign(s) * np.abs(s) ** (2.0 / n)


def roll_inset(h, R):
    """Inset of a quarter-circle roll of radius R at height h above the plane (0 <= h <= R); 0 beyond."""
    h = np.clip(h, 0.0, R)
    return R - np.sqrt(np.maximum(R * R - (R - h) ** 2, 0.0))


def torso_params(z, t=TORSO):
    """A, B, Yc, n of the torso section at height z."""
    d = np.asarray(z, float) - t["Z_M"]
    A = t["A_M"] - t["A2"] * d ** 2 - t["A3"] * d ** 3
    B = t["B_M"] - t["B2"] * d ** 2 - t["B3"] * d ** 3
    Yc = t["Y_M"] + t["Y1"] * d + t["Y2"] * d ** 2
    n = t["N_HI"] + (t["N_LO"] - t["N_HI"]) * smootherstep((t["Z_N1"] - np.asarray(z, float)) / (t["Z_N1"] - t["Z_N0"]))
    return A, B, Yc, n


C_RAY = np.array([0.0, 30.0])      # plan centre of the rays that pair the crotch and torso outlines (both star-shaped about it)


def torso_ray(phi, z, off=0.0):
    """Distance from C_RAY along the plan direction phi to the torso section at height z (inset by off)."""
    A, B, Yc, n = torso_params(z)
    A, B = A - off, B - off
    c, s = np.cos(phi), np.sin(phi)
    lo, hi = np.zeros_like(phi), np.full_like(phi, 200.0)
    for _ in range(50):
        r = (lo + hi) / 2
        g = np.abs(r * c / A) ** n + np.abs((C_RAY[1] + r * s - Yc) / B) ** n
        lo, hi = np.where(g < 1, r, lo), np.where(g < 1, hi, r)
    return (lo + hi) / 2


def crotch_region(p, z, off=0.0):
    """Plan region of the crotch at height z (shapely polygon, inset by off): a rounded rectangle of half width A_KF from
    the front Y_KF to the back, joined by the seat behind the hips (from Y_S back), whose half width grows with height from
    A_KF (Z_SW0) to A_KB (Z_SW1); the back is the torso's back at the underside minus D_B; corners rounded R_KC (convex and
    concave)."""
    from shapely.geometry import Polygon, box
    seat = p["A_KF"] + (p["A_KB"] - p["A_KF"]) * smootherstep((z - p["Z_SW0"]) / (p["Z_SW1"] - p["Z_SW0"]))
    reg = box(-p["A_KF"], p["Y_KF"], p["A_KF"], 90.0).union(box(-seat, p["Y_S"], seat, 90.0))
    ph = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rt = torso_ray(ph, p["Z_U"]) - p["D_B"]
    tor = Polygon(np.c_[C_RAY[0] + rt * np.cos(ph), C_RAY[1] + rt * np.sin(ph)])
    reg = reg.intersection(tor)
    r = p["R_KC"]
    reg = reg.buffer(r, quad_segs=32).buffer(-r, quad_segs=32)           # round the concave corners
    return reg.buffer(-r, quad_segs=32).buffer(r - off, quad_segs=32)     # round the convex corners, inset


def _ray_hit(poly, phi):
    """Distance from C_RAY along phi to the polygon's boundary (farthest crossing)."""
    from shapely.geometry import LineString
    out = np.empty(len(phi))
    for i, f in enumerate(phi):
        far = C_RAY + 300.0 * np.array([np.cos(f), np.sin(f)])
        g = LineString([tuple(C_RAY), tuple(far)]).intersection(poly.exterior)
        pts = [g] if g.geom_type == "Point" else list(getattr(g, "geoms", []))
        out[i] = max(np.hypot(q.x - C_RAY[0], q.y - C_RAY[1]) for q in pts)
    return out


def core_profiles(p=P, off=0.0, n_u=168):
    """Per plan ray from C_RAY (rays evenly spaced along the torso outline, the first to the front centre): the core's
    profile (horizontal distance s from C_RAY, height z), densely sampled: crotch bottom roll (R_KB) -> crotch wall ->
    underside band -> torso wall -> top roll (R_TOP). Underside band between the crotch wall (sK) and the torso wall (sT),
    D = sT - sK: a concave quarter circle R_F up to the underside plane Z_U, the flat underside, a convex quarter circle R_U
    up to the torso wall; where D < R_F + R_U the arcs become an S of the same radii (D = (R_F + R_U)(1 - cos a)) and the
    flat vanishes. Returns phi (n_u,) and a list of (m_i, 2) arrays."""
    pf = np.linspace(0, 2 * np.pi, 3601) - np.pi / 2
    rr = torso_ray(pf, p["Z_U"] + 20.0)
    P_ = np.c_[rr * np.cos(pf), rr * np.sin(pf)]
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
    phi = np.interp(np.linspace(0, cum[-1], n_u, endpoint=False), cum, pf)
    zb, rb, zu, zt, rtp = p["Z_KB"] + off, p["R_KB"] - off, p["Z_U"] + off, p["Z_TOP"] - off, p["R_TOP"] - off
    rf, ru = p["R_F"] + off, p["R_U"] - off
    # crotch outline hits on a z grid (interpolated per ray)
    zg = np.r_[np.linspace(zb, zb + rb, 9), np.linspace(zb + rb, zu, 30)[1:]]
    ins = np.r_[[rb - np.sqrt(max(rb * rb - (rb - (z - zb)) ** 2, 0.0)) for z in zg[:9]], np.zeros(29)]
    SK = np.array([_ray_hit(crotch_region(p, z, off + d), phi) for z, d in zip(zg, ins)])     # (nz, n_u)
    sK_top = SK[-1]
    sT_bot = torso_ray(phi, zu + ru, off)
    D = sT_bot - sK_top
    alpha = np.where(D >= rf + ru, np.pi / 2, np.arccos(np.clip(1 - D / (rf + ru), -1, 1)))
    flat = np.maximum(D - (rf + ru), 0.0)
    zK_top = zu - rf * np.sin(alpha)
    zT0 = zK_top + (rf + ru) * np.sin(alpha)
    zw = np.linspace(0, 1, 120)
    out = []
    for i in range(n_u):
        # three groups per ray (resampled separately, so a row never mixes them): crotch, underside band, torso
        zz = np.r_[zg[:9], np.linspace(zg[8], zK_top[i], 60)[1:]]
        crotch = np.c_[np.interp(zz, zg, SK[:, i]), zz]
        b = np.linspace(0, alpha[i], 40)
        band = [np.c_[sK_top[i] + rf * (1 - np.cos(b)), zK_top[i] + rf * np.sin(b)]]
        if flat[i] > 0:
            x0 = sK_top[i] + rf
            band.append(np.c_[np.linspace(x0, x0 + flat[i], 60)[1:], np.full(59, zu)])
        b = np.linspace(alpha[i], 0, 40)[1:]
        band.append(np.c_[sT_bot[i] - ru * (1 - np.cos(b)), zT0[i] - ru * np.sin(b)])
        zz = zT0[i] + zw * (zt - rtp - zT0[i])
        a = np.linspace(0, np.pi / 2, 30)[1:]
        zt_ = zt - rtp + rtp * np.sin(a)
        torso = np.r_[np.c_[torso_ray(np.full(len(zz), phi[i]), zz, off), zz],
                      np.c_[[torso_ray(phi[i:i + 1], z_, off + rtp - rtp * np.cos(a_))[0] for z_, a_ in zip(zt_, a)], zt_]]
        out.append((crotch, np.vstack(band), torso))
    return phi, out


def _resample(pr, n):
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    q = np.linspace(0, L[-1], n)
    return np.c_[np.interp(q, L, pr[:, 0]), np.interp(q, L, pr[:, 1])]


def core_grid(p=P, off=0.0, n_u=168, n_rows=(26, 34, 56)):
    """Rows (n_v, n_u, 3) of the core's outer surface (inset by off): each ray's crotch, underside band and torso parts
    resampled evenly along their lengths with fixed row counts (first row on the crotch bottom plane, last on the top)."""
    phi, prof = core_profiles(p, off, n_u)
    nk, nb, nt = n_rows
    G = np.empty((nk + nb - 1 + nt - 1, n_u, 3))
    for i, (ck, bd_, tr) in enumerate(prof):
        pr = np.r_[_resample(ck, nk), _resample(bd_, nb)[1:], _resample(tr, nt)[1:]]
        G[:, i, 0], G[:, i, 1], G[:, i, 2] = C_RAY[0] + pr[:, 0] * np.cos(phi[i]), C_RAY[1] + pr[:, 0] * np.sin(phi[i]), pr[:, 1]
    G[0, :, 2], G[-1, :, 2] = p["Z_KB"] + off, p["Z_TOP"] - off
    return G


def core_solid(p=P, off=0.0):
    return grid_solid(core_grid(p, off), axis=2)


def tube_a(x, dz, p=P):
    """Half width (y) of the hip tube at x and height dz above the pitch axis: A_T0 (hugging the pitch motor) everywhere
    below DZ0 and inboard of X_F0, growing to A_T1 above DZ1 and outboard of X_F1 (smootherstep in both): the upper outboard
    part widens round the yaw-to-pitch connector's ears and the yellow connector's plate, the lower part keeps hugging."""
    sx = smootherstep((np.asarray(x, float) - p["X_F0"]) / (p["X_F1"] - p["X_F0"]))
    sz = smootherstep((np.asarray(dz, float) - p["DZ0"]) / (p["DZ1"] - p["DZ0"]))
    return p["A_T0"] + (p["A_T1"] - p["A_T0"]) * sx * sz


def tube_r(x, th_deg, p=P, off=0.0):
    """Radius of the hip tube's surface (offset inward by `off`) about the pitch axis at (x, theta); theta in degrees from
    the top, + toward the front; 0 beyond the outboard end. Includes the outboard end roll."""
    x = np.asarray(x, float)
    th = np.radians(np.asarray(th_deg, float))
    x, th = np.broadcast_arrays(x, th)
    d = roll_inset((p["X_TO"] - off) - x, p["R_TO"] - off)
    beyond = x > p["X_TO"] - off
    k = 1.0 - d / (3.0 * p["R_TO"])                    # the end roll shrinks the section uniformly (no corner collapses)
    B = (np.where(np.cos(th) > 0, p["B_TU"], p["B_TL"]) - off) * k
    n = p["N_T"]
    lo, hi = np.zeros(x.shape), np.full(x.shape, 60.0)
    for _ in range(40):
        r = (lo + hi) / 2
        a = (tube_a(x, r * np.cos(th) / k, p) - off) * k
        g = (r * np.abs(np.sin(th)) / a) ** n + (r * np.abs(np.cos(th)) / B) ** n
        lo, hi = np.where(g < 1, r, lo), np.where(g < 1, hi, r)
    return np.where(beyond, 0.0, (lo + hi) / 2)


def tube_grid(p=P, off=0.0, n_u=96, n_v=48, x0=2.0):
    """Grid (n_v, n_u, 3) of the hip tube's side surface from x0 to its outboard roll's end (last row on the plane X_TO)."""
    xo, ro = p["X_TO"] - off, p["R_TO"] - off
    Lm, Lr = (xo - ro) - x0, np.pi / 2 * ro
    s = np.linspace(0.0, Lm + Lr, n_v)
    xs, ds = np.empty(n_v), np.empty(n_v)
    for i, si in enumerate(s):
        if si <= Lm:
            xs[i], ds[i] = x0 + si, 0.0
        else:
            a = (si - Lm) / ro
            xs[i], ds[i] = xo - ro + ro * np.sin(a), ro - ro * np.cos(a)
    xs[-1] = xo
    t = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    G = np.empty((n_v, n_u, 3))
    for i in range(n_v):
        # (dy, dz): parameter t from the top (+z) toward the front (-y); B switches at the axis (both halves meet with
        # vertical tangent and zero curvature for N_T > 2: G2); the half width depends on x and dz (tube_a)
        c, s_ = np.cos(t), np.sin(t)
        k = 1.0 - ds[i] / (3.0 * p["R_TO"])           # the end roll shrinks the section uniformly (no corner collapses)
        B = (np.where(c > 0, p["B_TU"], p["B_TL"]) - off) * k
        dz = B * np.sign(c) * np.abs(c) ** (2.0 / p["N_T"])
        A = (tube_a(xs[i], dz / k, p) - off) * k
        dy = -A * np.sign(s_) * np.abs(s_) ** (2.0 / p["N_T"])
        G[i, :, 0], G[i, :, 1], G[i, :, 2] = xs[i], PITCH_YZ[0] + dy, PITCH_YZ[1] + dz
    return G


# ------------------------------------------------------------------------------------------------ B-rep
def _bd():
    import build123d as bd
    return bd


def grid_solid(G, axis=2):
    """Closed solid from a grid of planar rows (each row a closed section in a plane of constant coordinate `axis`): each
    row a periodic interpolating B-spline curve, lofted (smooth, not ruled) into one B-spline side face with the first and
    last sections as exact planar caps."""
    bd = _bd()
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.TColgp import TColgp_HArray1OfPnt
    from OCP.TColStd import TColStd_HArray1OfReal
    from OCP.gp import gp_Pnt
    ts = BRepOffsetAPI_ThruSections(True, False, 1e-6)
    for row in G:
        arr = TColgp_HArray1OfPnt(1, len(row))
        for i, q in enumerate(row):
            arr.SetValue(i + 1, gp_Pnt(*map(float, q)))
        par = TColStd_HArray1OfReal(1, len(row) + 1)          # periodic: one more parameter than points (the closure)
        for i in range(len(row) + 1):
            par.SetValue(i + 1, i / len(row))
        it = GeomAPI_Interpolate(arr, par, True, 1e-6)
        it.Perform()
        ts.AddWire(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(it.Curve()).Edge()).Wire())
    ts.CheckCompatibility(False)
    ts.Build()
    if not ts.IsDone():
        raise RuntimeError("loft failed")
    s = bd.Solid(ts.Shape())
    if s.volume < 0:
        s = bd.Solid(s.wrapped.Reversed())
    return s


def _bool(kind, a, tools, fuzzy=1e-4):
    bd = _bd()
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape
    alg = {"cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common, "fuse": BRepAlgoAPI_Fuse}[kind]()
    la, lb = TopTools_ListOfShape(), TopTools_ListOfShape()
    la.Append(a.wrapped)
    for t in tools:
        lb.Append(t.wrapped)
    alg.SetArguments(la)
    alg.SetTools(lb)
    alg.SetFuzzyValue(fuzzy)
    alg.SetNonDestructive(True)
    alg.Build()
    if not alg.IsDone():
        raise RuntimeError(f"boolean {kind} failed")
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(alg.Shape(), True, True, True)
    u.Build()
    sols = bd.Compound(u.Shape()).solids()
    return sols[0] if len(sols) == 1 else bd.Compound(children=list(sols))


def largest(shape):
    return max(shape.solids(), key=lambda s: s.volume)


def fillet(shape, edges, r):
    bd = _bd()
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    mk = BRepFilletAPI_MakeFillet(shape.wrapped)
    for e in edges:
        mk.Add(float(r), e.wrapped)
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError(f"fillet r {r} on {len(edges)} edges failed")
    out = bd.Solid(mk.Shape()) if bd.Compound(mk.Shape()).solids().__len__() == 1 else largest(bd.Compound(mk.Shape()))
    return out


def edges_between(shape, fa, fb):
    """Edges shared by a face satisfying fa and a face satisfying fb."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    bd = _bd()
    mp = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, mp)
    out = []
    for i in range(1, mp.Extent() + 1):
        e = bd.Edge(mp.FindKey(i))
        fs = [bd.Face(f) for f in mp.FindFromIndex(i)]
        if len(fs) == 2 and ((fa(fs[0]) and fb(fs[1])) or (fa(fs[1]) and fb(fs[0]))):
            out.append(e)
    return out




def display_mesh(shape, lin=0.05, ang=0.1):
    """Triangles of a shape with the surface's own normals (per B-rep face; vertices on face boundaries are not shared,
    so smooth joins between faces stay smooth and sharp edges stay sharp): vertices (n, 3), faces (m, 3), normals (n, 3)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Pnt, gp_Vec
    BRepMesh_IncrementalMesh(shape.wrapped, lin, False, ang, True)
    V, Fc, N = [], [], []
    k = 0
    for f in shape.faces():
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f.wrapped, loc)
        if tri is None:
            continue
        T = loc.Transformation()
        prop = BRepGProp_Face(f.wrapped)
        rev = f.wrapped.Orientation() == TopAbs_REVERSED
        n = tri.NbNodes()
        for i in range(1, n + 1):
            pnt = tri.Node(i).Transformed(T)
            uv = tri.UVNode(i)
            pp, nv = gp_Pnt(), gp_Vec()
            prop.Normal(uv.X(), uv.Y(), pp, nv)
            if nv.Magnitude() > 1e-12:
                nv.Normalize()
            nv = nv.Transformed(T)
            V.append((pnt.X(), pnt.Y(), pnt.Z()))
            N.append((nv.X(), nv.Y(), nv.Z()))
        for j in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(j).Get()
            Fc.append((k + a - 1, k + c - 1, k + b - 1) if rev else (k + a - 1, k + b - 1, k + c - 1))
        k += n
    V, Fc, N = np.array(V), np.array(Fc, np.int64), np.array(N)
    return V, Fc, N


def yaw_cyl(r, z0, z1, side=+1):
    """Solid cylinder rho <= r about the right (side +1) or left (-1) hip yaw axis, z0..z1."""
    bd = _bd()
    return bd.Solid.make_cylinder(r, z1 - z0, bd.Plane((side * YAW[0], YAW[1], z0), z_dir=(0, 0, 1)))


def window_tool(p, side=+1):
    """Window through the socket wall facing the cells: rounded rectangle |y - 2| <= WIN_Y, WIN_Z0..WIN_Z1 (corners
    WIN_R) in a plane x = const, extruded through the socket wall (x 6..14 on the right)."""
    bd = _bd()
    hy, z0, z1, r = p["WIN_Y"], p["WIN_Z0"], p["WIN_Z1"], p["WIN_R"]
    x = side * 14.5
    pl = bd.Plane((x, YAW[1], (z0 + z1) / 2), x_dir=(0, 1, 0), z_dir=(-side, 0, 0))
    sk = bd.RectangleRounded(2 * hy, z1 - z0, r)
    f = bd.Face(pl.from_local_coords(sk.wire()) if hasattr(pl, "from_local_coords") else sk.moved(bd.Location(pl)).wire())
    return bd.Solid.extrude(f, bd.Vector(-side * 9.0, 0, 0))


def core_body(p=P, log=print):
    """The core shell (one solid, before the front / back split and today's openings): outer minus inner, each the core
    surface cut by the hip sockets; then the socket windows and the underside holes."""
    import time
    t0 = time.time()
    so, si = grid_solid(core_grid(p, 0.0)), grid_solid(core_grid(p, p["WALL"]))
    log(f"core surfaces {so.is_valid} {si.is_valid} {time.time() - t0:.0f}s")
    rs, w, zs = p["R_E"] + p["G"], p["WALL"], p["Z_U"] - 0.3
    so = largest(_bool("cut", so, [yaw_cyl(rs, 150.0, zs, +1), yaw_cyl(rs, 150.0, zs, -1)]))
    si = largest(_bool("cut", si, [yaw_cyl(rs + w, 150.0, zs + w, +1), yaw_cyl(rs + w, 150.0, zs + w, -1)]))
    shell = largest(_bool("cut", so, [si]))
    log(f"core shell {shell.is_valid} {round(shell.volume)} {time.time() - t0:.0f}s")
    tools = [window_tool(p, +1), window_tool(p, -1),
             yaw_cyl(p["R_H"], p["Z_U"] - 1.0, p["Z_U"] + w + 1.5, +1), yaw_cyl(p["R_H"], p["Z_U"] - 1.0, p["Z_U"] + w + 1.5, -1)]
    shell = largest(_bool("cut", shell, tools))
    log(f"core windows / holes {shell.is_valid} {round(shell.volume)} {time.time() - t0:.0f}s")
    return shell


def tube_solid(p=P, off=0.0):
    """Hip tube (right) outer or inner solid: the lofted superellipse tube cut by the end-wall cylinder about the yaw axis."""
    t = grid_solid(tube_grid(p, off), axis=0)
    re = p["R_E"] - (p["W_E"] if off else 0.0)
    return largest(_bool("common", t, [yaw_cyl(re, 150.0, 300.0, +1)]))


def hip_body(p=P, slots=(), log=print):
    """Right hip shell (on R_yaw_link): outer tube (end wall edge rounded R_EE) minus inner; top hole about the yaw axis
    where the yaw-to-pitch connector passes up; slot tools cut."""
    import time
    t0 = time.time()
    to = tube_solid(p, 0.0)
    ee = edges_between(to, lambda f: f.geom_type.name == "CYLINDER", lambda f: f.geom_type.name != "CYLINDER")
    rounded = 0.0
    for r in (p["R_EE"], 2.0, 1.2):
        try:
            to = fillet(to, ee, r)
            rounded = r
            break
        except RuntimeError:
            continue
    ti = tube_solid(p, p["WALL"])
    sh = largest(_bool("cut", to, [ti]))
    log(f"hip tube {sh.is_valid} {round(sh.volume)} end round {rounded} {time.time() - t0:.0f}s")
    sh = largest(_bool("cut", sh, [yaw_cyl(p["R_H"], PITCH_YZ[1] + p["B_TU"] - p["WALL"] - 2.0, 300.0, +1)]))
    for s in slots:
        sh = largest(_bool("cut", sh, [s]))
    log(f"hip shell {sh.is_valid} {round(sh.volume)} slots {len(slots)} {time.time() - t0:.0f}s")
    return sh, rounded
