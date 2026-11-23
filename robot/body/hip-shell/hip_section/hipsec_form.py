"""One continuous outer form for the core and the two hip shells (Idle T-5hh75w, round 2), and its B-rep.

The form is defined by a few simple primitives, each a superellipse / circle / plane with its parameters, joined by circular
round unions / round intersections of fixed radii (hg_sdf fOpUnionRound / fOpIntersectionRound: the blend is a circular arc
of that radius where two surfaces meet). Everything is in the manifest frame (+X right, -Y front, +Z up, mm).

  torso   plan section a superellipse |x / A|^n + |(y - Y0) / B|^n = 1, B = BF in front of Y0 and BB behind, A, BF, BB, nF,
          nB smooth (PCHIP) in z through a control table (fitted to today's centre shells above the waist); top plane Z_TOP
          rounded R_TOP; bottom plane Z_BT rounded R_BT
  keel    plan superellipse about (0, Y_K) half width A_K, front / back B_KF(z) / B_KB, exponent N_K; bottom plane Z_KB
          rounded R_KB; B_KF grows from B_KF0 below Z_K0 to B_KF1 above Z_K1 (cosine ramp) to wrap the cradle's front prongs
  tube    per leg, about the hip pitch axis (y 2, z 219, along x): section superellipse |dy / A_T|^N_T + |dz / B|^N_T = 1,
          B = B_TU above the axis and B_TL below; inboard end plane X_TI (round R_TI), outboard end plane X_TO (round R_TO)
  column  per leg, about the hip yaw axis (x 59, y 2): rho <= R_C, bottom plane Z_CB rounded R_CB, top plane Z_CT (inside
          the torso)
  form    = torso U keel (round K_KEEL) U tubes (round K_TUBE) U columns (round K_COL)

The form's outer surface is sampled along rays from one centre and fitted with one periodic B-spline surface (degree 3,
interpolating), closed by two planar caps that lie on the form's flat top (inside the neck opening) and flat keel bottom.
The inner surface is the same at distance -WALL. The shell (outer minus inner) is split by revolution regions about each
yaw axis: the moving shell is the shell inside OMEGA = {rho <= R_K, z <= Z_S} (yaw-link frame), the fixed core outside.
"""
from __future__ import annotations

import numpy as np

YAW = np.array([59.0, 2.0])
PITCH_YZ = np.array([2.0, 219.0])

# torso plan control table, one row per height: z, A, BF, BB (y origin Y0); a natural cubic spline (C2: no curvature jumps)
# through each column. Above z 284 the rows follow today's centre shells (fitted extents); below, the waist tapers into the hip
# shells and the keel, keeping the front carrier (y -33.7 from z 270.5) and the chassis (y 38.2 from z 265.6) inside.
TORSO_TABLE = [
    # z      A     BF    BB
    (236.0, 83.5, 19.0, 14.0),
    (250.0, 83.5, 26.5, 22.5),
    (264.0, 83.5, 40.0, 37.0),
    (272.0, 83.5, 47.0, 44.5),
    (284.0, 84.2, 51.5, 49.1),
    (300.0, 85.0, 54.5, 52.2),
    (325.0, 85.0, 54.5, 53.9),
    (350.0, 85.0, 48.1, 50.3),
    (375.0, 85.0, 42.5, 45.4),
    (395.0, 85.0, 39.0, 41.5),
]
N_F, N_B = 2.3, 2.2                 # torso superellipse exponents, front / back (fitted at z 320)

P = dict(
    Y0=5.7,                       # torso y origin (today's front / back split plane)
    Z_TOP=391.4, R_TOP=10.0,      # torso top plane and its edge round
    Z_BT=238.0, R_BT=8.0,        # torso bottom plane and its edge round (the waist tucks into the hip shells below it)
    # keel (fixed, between the legs: wraps cells 08 / 09 and the cradle)
    Y_K=6.0, A_K=14.5, B_KB=39.0, N_K=8.0, B_KF0=39.0, B_KF1=45.5, Z_K0=249.0, Z_K1=259.0,
    Z_KB=203.5, R_KB=8.0,
    # tube (moving): hugs the ST3025 case (y -8..12, z 209..249) about the pitch axis
    A_T=14.3, B_TU=35.5, B_TL=14.5, N_T=5.0, X_TI=6.0, R_TI=4.0, X_TO=80.0, R_TO=10.0,
    # column (moving below the seam, fixed above): about the yaw axis, around the yaw-to-pitch connector (rho <= 21.1)
    R_C=24.5, Z_CB=238.0, R_CB=8.0, Z_CT=300.0,
    # blends
    K_KEEL=10.0, K_TUBE=12.0, K_COL=10.0,
    WALL=2.0,
    # split: moving shell = shell inside {rho <= R_K, z <= Z_S} about the yaw axis; seam gap G
    R_K=47.4, Z_S=257.0, G=0.6,
)

DOC = {
    "Y0": ("torso y origin (front / back split plane)", "mm (y)"),
    "Z_TOP": ("torso top plane", "mm (z)"), "R_TOP": ("torso top edge round", "mm"),
    "Z_BT": ("torso bottom plane", "mm (z)"), "R_BT": ("torso bottom edge round", "mm"),
    "Y_K": ("keel plan centre", "mm (y)"), "A_K": ("keel half width", "mm"), "B_KB": ("keel back half depth", "mm"),
    "N_K": ("keel superellipse exponent", "-"), "B_KF0": ("keel front half depth, low", "mm"),
    "B_KF1": ("keel front half depth, high (cradle prongs)", "mm"), "Z_K0": ("keel front ramp start", "mm (z)"),
    "Z_K1": ("keel front ramp end", "mm (z)"), "Z_KB": ("keel bottom plane", "mm (z)"), "R_KB": ("keel bottom edge round", "mm"),
    "A_T": ("tube half width (y) about the pitch axis", "mm"), "B_TU": ("tube half height above the pitch axis", "mm"),
    "B_TL": ("tube half height below the pitch axis", "mm"), "N_T": ("tube superellipse exponent", "-"),
    "X_TI": ("tube inboard end plane", "mm (x)"), "R_TI": ("tube inboard end round", "mm"),
    "X_TO": ("tube outboard end plane", "mm (x)"), "R_TO": ("tube outboard end round", "mm"),
    "R_C": ("column radius about the yaw axis", "mm"), "Z_CB": ("column bottom plane", "mm (z)"),
    "R_CB": ("column bottom edge round", "mm"), "Z_CT": ("column top plane (inside the torso)", "mm (z)"),
    "K_KEEL": ("round union torso / keel", "mm"), "K_TUBE": ("round union with the tubes", "mm"),
    "K_COL": ("round union with the columns", "mm"), "WALL": ("shell wall", "mm"),
    "R_K": ("moving region radius about the yaw axis (seam cylinder)", "mm"), "Z_S": ("moving region top (seam plane)", "mm (z)"),
    "G": ("seam gap", "mm"),
}


# --------------------------------------------------------------------------------------------- distance primitives
def u_round(a, b, r):
    """Round union of two signed distances (circular blend of radius r)."""
    u = np.maximum(r - a, 0.0)
    v = np.maximum(r - b, 0.0)
    return np.maximum(r, np.minimum(a, b)) - np.sqrt(u * u + v * v)


def i_round(a, b, r):
    """Round intersection of two signed distances (circular round of radius r)."""
    u = np.maximum(r + a, 0.0)
    v = np.maximum(r + b, 0.0)
    return np.minimum(-r, np.maximum(a, b)) + np.sqrt(u * u + v * v)


def _norm(g, X, fn, h=0.02):
    """First-order signed distance g / |grad g| of an implicit (g = 0 on the surface), gradient by central differences."""
    gr = np.zeros_like(X)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        gr[:, k] = (fn(X + e) - fn(X - e)) / (2 * h)
    return g / np.maximum(np.linalg.norm(gr, axis=1), 1e-9)


def _table(p):
    """The torso table through natural cubic splines in z, tabulated every 0.1 mm (np.interp on it is exact to < 1e-4 mm)."""
    from scipy.interpolate import CubicSpline
    T = np.array(TORSO_TABLE)
    zg = np.arange(230.0, 400.0, 0.1)
    tab = {k: CubicSpline(T[:, 0], T[:, i + 1], bc_type="natural")(zg) for i, k in enumerate(("A", "BF", "BB"))}
    tab["nF"] = np.full_like(zg, N_F)
    tab["nB"] = np.full_like(zg, N_B)
    return zg, tab


_TAB = None


def torso_side_g(X, p):
    global _TAB
    if _TAB is None:
        _TAB = _table(p)
    zg, tab = _TAB
    z = X[:, 2]
    A, BF, BB, nF, nB = (np.interp(z, zg, tab[k]) for k in ("A", "BF", "BB", "nF", "nB"))
    yy = X[:, 1] - p["Y0"]
    B = np.where(yy < 0, BF, BB)
    n = np.where(yy < 0, nF, nB)
    return (np.abs(X[:, 0] / A) ** n + np.abs(yy / B) ** n) ** (1.0 / n) - 1.0


def keel_g(X, p):
    z = X[:, 2]
    s = np.clip((z - p["Z_K0"]) / (p["Z_K1"] - p["Z_K0"]), 0, 1)
    BF = p["B_KF0"] + (p["B_KF1"] - p["B_KF0"]) * (1 - np.cos(np.pi * s)) / 2
    yy = X[:, 1] - p["Y_K"]
    B = np.where(yy < 0, BF, p["B_KB"])
    n = p["N_K"]
    return (np.abs(X[:, 0] / p["A_K"]) ** n + np.abs(yy / B) ** n) ** (1.0 / n) - 1.0


def tube_g(X, p):
    dy = X[:, 1] - PITCH_YZ[0]
    dz = X[:, 2] - PITCH_YZ[1]
    B = np.where(dz > 0, p["B_TU"], p["B_TL"])
    n = p["N_T"]
    return (np.abs(dy / p["A_T"]) ** n + np.abs(dz / B) ** n) ** (1.0 / n) - 1.0


def form_parts(X, p=P):
    """Signed distances (approximate, mm) of the primitives at points X (N, 3); legs by |x|."""
    Xa = X.copy()
    Xa[:, 0] = np.abs(Xa[:, 0])
    d_side = _norm(torso_side_g(X, p), X, lambda Q: torso_side_g(Q, p))
    torso = i_round(i_round(d_side, X[:, 2] - p["Z_TOP"], p["R_TOP"]), p["Z_BT"] - X[:, 2], p["R_BT"])
    keel = i_round(i_round(_norm(keel_g(X, p), X, lambda Q: keel_g(Q, p)), p["Z_KB"] - X[:, 2], p["R_KB"]), X[:, 2] - 300.0, 6.0)
    t_sec = _norm(tube_g(Xa, p), Xa, lambda Q: tube_g(Q, p))
    tube = i_round(i_round(t_sec, p["X_TI"] - Xa[:, 0], p["R_TI"]), Xa[:, 0] - p["X_TO"], p["R_TO"])
    rho = np.hypot(Xa[:, 0] - YAW[0], Xa[:, 1] - YAW[1])
    col = i_round(i_round(rho - p["R_C"], p["Z_CB"] - X[:, 2], p["R_CB"]), X[:, 2] - p["Z_CT"], 6.0)
    return dict(torso=torso, keel=keel, tube=tube, col=col)


def form(X, p=P):
    d = form_parts(X, p)
    f = u_round(d["torso"], d["keel"], p["K_KEEL"])
    f = u_round(f, d["tube"], p["K_TUBE"])
    return u_round(f, d["col"], p["K_COL"])


# --------------------------------------------------------------------------------------------- ray sampling
C0 = np.array([0.0, 6.0, 288.0])   # ray centre: the form is star-shaped about it
TH0 = np.radians(60.0)            # azimuth of the B-spline surface seam (back right, between the hip and the centre line)


def ray_grid(level, p=P, n_th=288, n_ph=168, t_max=190.0, dt=1.2):
    """Outer-most crossing of form = level along rays from C0: (n_ph, n_th, 3). Rows run from the top cap boundary (polar
    angle ph_top) to the bottom cap boundary (ph_bot); the first and last row lie on the flat top / keel bottom planes."""
    th = TH0 + np.linspace(0, 2 * np.pi, n_th, endpoint=False)   # the surface seam runs at azimuth TH0 (no cut crosses it)
    # polar angles: the cap rows sit at fixed plan radii on the flat planes (exactly planar), the rest uniform in angle
    z_top = p["Z_TOP"] - (0.0 if level == 0 else -level)
    z_bot = p["Z_KB"] + (0.0 if level == 0 else -level)
    r_top, r_bot = 26.0, 3.0
    ph0 = np.arctan2(r_top, z_top - C0[2])
    ph1 = np.pi - np.arctan2(r_bot, C0[2] - z_bot)
    ph = np.linspace(ph0, ph1, n_ph)
    T, PH = np.meshgrid(th, ph)
    D = np.stack([np.sin(PH) * np.cos(T), np.sin(PH) * np.sin(T), np.cos(PH)], -1).reshape(-1, 3)
    ts = np.arange(4.0, t_max, dt)
    last = np.full(len(D), -1)
    for i, t in enumerate(ts):
        inside = form(C0 + D * t, p) < level
        last[inside] = i
    if (last < 0).any() or (last == len(ts) - 1).any():
        raise RuntimeError("ray sampling: a ray found no crossing")
    lo = ts[last].copy()
    hi = lo + dt
    for _ in range(30):
        mid = (lo + hi) / 2
        ins = form(C0 + D * mid[:, None], p) < level
        lo = np.where(ins, mid, lo)
        hi = np.where(ins, hi, mid)
    Pts = C0 + D * ((lo + hi) / 2)[:, None]
    G = Pts.reshape(n_ph, n_th, 3)
    G[0, :, 2] = z_top          # cap rows exactly planar (they are on the flat planes within the bisection tolerance)
    G[-1, :, 2] = z_bot
    return G


# --------------------------------------------------------------------------------------------- B-rep
def grid_solid(G):
    """Closed solid from a ray grid: one periodic interpolating B-spline face + two planar caps on the first / last rows."""
    import build123d as bd
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS
    from OCP.ShapeFix import ShapeFix_Solid
    nph, nth, _ = G.shape
    A = TColgp_Array2OfPnt(1, nth, 1, nph)       # u = azimuth (periodic), v = polar
    for j in range(nph):
        for i in range(nth):
            A.SetValue(i + 1, j + 1, gp_Pnt(*map(float, G[j, i])))
    f = GeomAPI_PointsToBSplineSurface()
    f.Interpolate(A, True)
    if not f.IsDone():
        raise RuntimeError("B-spline surface interpolation failed")
    S = f.Surface()
    face = BRepBuilderAPI_MakeFace(S, 1e-6).Face()
    side = bd.Face(face)
    caps = []
    for e in side.edges():
        if e.length < 1e-3:
            continue
        zs = [e.position_at(t).Z for t in np.linspace(0, 1, 33)]
        if np.ptp(zs) < 0.05 and e.is_closed:
            from OCP.gp import gp_Pln, gp_Dir
            mf = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, float(np.mean(zs))), gp_Dir(0, 0, 1)), bd.Wire([e]).wrapped, True)
            if not mf.IsDone():
                raise RuntimeError("planar cap failed")
            caps.append(bd.Face(mf.Face()))
    if len(caps) != 2:
        raise RuntimeError(f"expected two planar cap edges, found {len(caps)}")
    sew = BRepBuilderAPI_Sewing(1e-4)
    for fc in (side, *caps):
        sew.Add(fc.wrapped)
    sew.Perform()
    sh = TopoDS.Shell_s(sew.SewedShape())
    so = BRepBuilderAPI_MakeSolid(sh).Solid()
    fx = ShapeFix_Solid(so)
    fx.Perform()
    s = bd.Solid(fx.Solid())
    if s.volume < 0:
        s = bd.Solid(s.wrapped.Reversed())
    return s


def omega(p, side=+1, grow=0.0, z0=100.0):
    """Moving region about one yaw axis: rho <= R_K + grow, z <= Z_S + grow (a cylinder, seam on its side and top)."""
    import build123d as bd
    a = np.radians(233.0)
    r = p["R_K"] + grow
    h = p["Z_S"] + grow - z0
    return bd.Solid.make_cylinder(r, h, bd.Plane((side * YAW[0], YAW[1], z0), x_dir=(np.cos(a), np.sin(a), 0), z_dir=(0, 0, 1)))
