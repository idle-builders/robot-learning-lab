"""Cover mounts on the green shoulder U and the helpers the arm shell shares (Idle T-tph7xb, parent T-ce88t9; owner M-s9tnc9).

The upper-arm covers are arm_shell.py's and the torso shells the pelvis form's; the skins, fits and views this file made for
the earlier shoulder shells are in Git history before 2026-12-25. What is used:

  cover mount        two pads on the green U at the cover's screw wells: a boss with a pressed 304 set tube (4.5 x 3.1 x 2, the
                     M3 tube of the U) and a captive ISO 4032 M3 nut in a slot (front open to +z, rear to +x); ISO 7380-1 M3
                     button head from outside through the cover's well (M3x8 both); mount_design, add_wells
  cover rim (RIM)    a closed curve in the roll axis' own coordinates (psi about the axis, y along it): a superellipse over the
                     sector the blue U sweeps between roll -15 and 95 and over its width between the arms' outer faces
  requirements       point sets of the parts a cover must clear (green U, turning blue U)
  COVER / CAP        the earlier cover's skin parameters, the base of the ring helpers
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(HERE))
from checks import bodylib as F  # noqa: E402
import shoulder_clevis as SC  # noqa: E402

OUT = SC.OUT / "shells"
PARTS = OUT / "parts"
REPORT = OUT / "report.json"
CANDIDATE = OUT / "assembly-parts-shoulder-u-shells.json"   # own candidate; the selected body (SC.CANDIDATE) is only read
TORSO_SHELLS = ("center_front_shell", "center_back_shell")

# ---------------------------------------------------------------------------------------------- the parameters
# R arm, roll-link neutral frame (= body frame at standing), mm; the left cover is the exact mirror (x -> -x).
WALL = 0.9                 # cover wall along the surface normal (today's cover: 0.84-0.98, median 0.89)
GAP = 1.75                 # cover inner wall to the green U, its sleeves and screws
YAW_AXIS = np.array([-0.164399, 0.0, 0.986394])   # the declared R_shoulder_yaw axis (build_arm_connectors.bom.yaml)

# Outer skin: per height z a ring |dx / a|^n + |dy / b|^n = 1 about (cx, cy), a = a_out (dx > 0, outboard) or a_in, b = b_back
# (dy > 0) or b_front, n = n_back (dy > 0) or n_front; with n > 2 the four quarters meet with matching tangent and zero
# curvature. Each value is one natural cubic spline in z through the control values (2 heights = a straight line), constant
# beyond the end heights. fit-cover fits them (cx, cy: least squares through today's section centres).
COVER = {
    "cx": ((282.0, 310.0, 338.0, 352.0, 360.0), (133.360, 127.096, 120.833, 113.416, 106.000,)),
    "cy": ((282.0, 310.0, 338.0, 352.0, 360.0), (0.882, 2.550, 4.218, 4.997, 5.775,)),
    "a_in": ((282.0, 310.0, 338.0, 352.0, 360.0), (29.889, 27.264, 26.796, 28.232, 22.300,)),
    "a_out": ((282.0, 310.0, 338.0, 352.0, 360.0), (25.717, 29.102, 25.715, 24.008, 22.300,)),
    "b_front": ((282.0, 310.0, 338.0, 352.0, 360.0), (26.933, 31.527, 34.422, 34.664, 34.906,)),
    "b_back": ((282.0, 310.0, 338.0, 352.0, 360.0), (26.517, 31.700, 33.886, 34.396, 34.906,)),
    "n_front": ((282.0, 324.0, 360.0), (2.003, 2.005, 8.000,)),
    "n_back": ((282.0, 324.0, 360.0), (2.099, 2.000, 8.000,)),
}
CAP = dict(z0=360.0, z_top=382.3, p=2.0, p_y=4.0, hold=360.0)   # dome above z0: the z0 ring's x half-widths scaled by
# g(p), its y half-widths by g(p_y), g(q) = (1 - ((z - z0) / (z_top - z0))^q)^(1/q): p ~ 2 rounds the top about a line
# along y (the roll axis' direction), a larger p_y keeps the front / back walls up to near the crest
RING = ("a_in", "a_out", "b_front", "b_back", "n_front", "n_back")

# Upper end of the cover (owner 2026-11-22: "The shell should be scoping closely inward towards the rotation point to leave
# as minimal open space as possible", "smarted slopes on the existing shell"). The upper stations of COVER / CAP converge on
# the roll servo and the roll axis (upper_stations(): the dome centred on the roll axis, just over the blue U's turning parts
# with RUN_CLEAR + WALL; TOP below); the front and back walls rise beside the blue U's arms and reach inboard to EAR_X_IN. The surface ends at its rim, a closed curve in the roll axis' own coordinates (psi = angle about the roll axis
# from +z toward +x, deg; y along the axis, mm): the skin is kept where
#   F(psi, y) = |(psi - psi_c) / psi_h|^m + |(y - y_c) / y_h|^m >= 1
# (a superellipse in (psi, y), corners rounded by m), measured radially from the roll axis between r0 and r1. Its sector
# psi_c +- psi_h is where the blue U (stage 1 plate and arms) passes over the roll servo between roll -15 and 95; its width
# y_c +- y_h spans the blue U between its arms' outer faces. fit-cover places it: the least skin removed, every skin point
# within RUN_CLEAR + 0.3 of the swept blue U beyond NEAR_AXIS inside the rim with RIM_MARGIN (in mm along the skin), every
# skin point of the green U's enclosure outside it with RIM_MARGIN.
RIM = dict(psi_c=-69.4, psi_h=95.51, y_c=9.99, y_h=16.88, m=16.0, r0=4.0, r1=38.0)
RIM_MARGIN = 0.6           # rim edge beyond the swept blue set and beyond the green U's enclosure, mm along the skin
NEAR_AXIS = 14.0           # mm from the roll axis: inside it the blue U (horn / idler, their screws) only turns in place
RUN_CLEAR = 1.5            # explore D: 1.5 (was 1.75) running clearance of a moving part to a shell over the joint ranges (owner: about 1.5-2 mm)


def _side(n, s):
    return n.replace("R_", s, 1) if n.startswith("R_") else n.replace("upper__R_", "upper__" + s, 1)


def green_group(body, s):
    names = [SC.S2, SC.S2 + "_steel_sleeves"] + [n for n in body.parts if n.startswith("R_shoulder_u_roll_case_")]
    return [_side(n, s) for n in names]


def _mf(m):
    import manifold3d as mf
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))


def _pts(body, names, n=20000, seed=0):
    """Vertices + seeded surface samples of parts (body frame at standing)."""
    out = []
    for nm in names:
        m = body.mesh(nm)
        out.append(np.vstack([m.vertices, trimesh.sample.sample_surface(m, n, seed=seed)[0]]))
    return np.vstack(out)


# ---------------------------------------------------------------------------------------------- parametric cover skin
_BASIS_CACHE = {}


def _basis(zk, z):
    """B with B @ values = the natural cubic spline through (zk, values) at z (2 heights: straight line, 1: constant).
    Cached by knots and heights (the fits evaluate the same heights many times)."""
    z = np.asarray(z, float)
    key = (tuple(float(v) for v in zk), z.shape, hash(z.tobytes()))
    if key not in _BASIS_CACHE:
        if len(_BASIS_CACHE) > 64:
            _BASIS_CACHE.clear()
        _BASIS_CACHE[key] = _basis_eval(zk, z)
    return _BASIS_CACHE[key]


def _basis_eval(zk, z):
    from scipy.interpolate import CubicSpline
    zk = np.asarray(zk, float); z = np.clip(np.asarray(z, float), zk[0], zk[-1]); k = len(zk)
    if k == 1:
        return np.ones((len(z), 1))
    if k == 2:
        t = (z - zk[0]) / (zk[1] - zk[0])
        return np.c_[1 - t, t]
    out = []
    for i in range(k):
        cs = CubicSpline(zk, np.eye(k)[i], bc_type="natural")
        out.append(cs(z))
    return np.stack(out, -1)


def _basis_up(zk, z):
    """As _basis, but continued above the top knot along the spline's end tangent (its curvature is zero there: C2)."""
    z = np.asarray(z, float)
    key = ("up", tuple(float(v) for v in zk), z.shape, hash(z.tobytes()))
    if key not in _BASIS_CACHE:
        if len(_BASIS_CACHE) > 64:
            _BASIS_CACHE.clear()
        _BASIS_CACHE[key] = _basis_up_eval(zk, z)
    return _BASIS_CACHE[key]


def _basis_up_eval(zk, z):
    from scipy.interpolate import CubicSpline
    zk = np.asarray(zk, float)
    B = _basis(zk, z)
    over = z > zk[-1]
    if over.any() and len(zk) > 2:
        d = np.array([CubicSpline(zk, np.eye(len(zk))[i], bc_type="natural")(zk[-1], 1) for i in range(len(zk))])
        B = B.copy(); B[over] = _basis(zk, np.full(int(over.sum()), zk[-1])) + (z[over] - zk[-1])[:, None] * d[None, :]
    elif over.any() and len(zk) == 2:
        t = (z[over] - zk[0]) / (zk[1] - zk[0]); B = B.copy(); B[over] = np.c_[1 - t, t]
    return B


def _dome(h, p):
    return np.clip(1.0 - np.clip(h, 0.0, 1.0) ** p, 0.0, 1.0) ** (1.0 / p)


def ring(z, cov=None, cap=None):
    """Centre (cx, cy), ring parameters (columns RING) and dome scales g (n, 2): (x half-widths, y half-widths) at heights z."""
    cov = cov or COVER; cap = cap or CAP
    z = np.atleast_1d(np.asarray(z, float))
    zh = np.minimum(z, cap.get("hold", np.inf))        # explore D: rings held constant above `hold` (the hood about the roll axis)
    ev = {k: _basis_up(cov[k][0], zh) @ np.asarray(cov[k][1], float) for k in cov}   # the rings continue into the dome
    h = (z - cap["z0"]) / (cap["z_top"] - cap["z0"])
    g = np.stack([_dome(h, cap["p"]), _dome(h, cap.get("p_y", cap["p"]))], -1)
    return ev["cx"], ev["cy"], np.stack([ev[k] for k in RING], -1), g


def radius(th, prm, g):
    """Outer radius about the ring centre at angle th (from +x toward +y); prm (..., 6) broadcast against th; g the dome
    scales (..., 2) of the x and the y half-widths (or a scalar)."""
    a_in, a_out, bf, bb, nf, nb = (prm[..., i] for i in range(6))
    g = np.asarray(g, float)
    gx, gy = (g[..., 0], g[..., 1]) if g.ndim and g.shape[-1] == 2 else (g, g)
    c, s = np.cos(th), np.sin(th)
    a = np.where(c > 0, a_out, a_in) * gx; b = np.where(s > 0, bb, bf) * gy; e = np.where(s > 0, nb, nf)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (np.abs(c / a) ** e + np.abs(s / b) ** e) ** (-1.0 / e)
    return np.nan_to_num(r, nan=0.0, posinf=0.0)


def _solid(V, pole, bottom):
    """Closed mesh of a ring grid with a pole on top and a fan to `bottom` below."""
    nz, nth = V.shape[:2]
    i, j = np.meshgrid(np.arange(nz - 1), np.arange(nth), indexing="ij")
    a, b = i * nth + j, i * nth + (j + 1) % nth
    F = np.r_[np.c_[a.ravel(), b.ravel(), (b + nth).ravel()], np.c_[a.ravel(), (b + nth).ravel(), (a + nth).ravel()]]
    P, Bc = nz * nth, nz * nth + 1
    j = np.arange(nth); top = (nz - 1) * nth
    F = np.r_[F, np.c_[top + j, top + (j + 1) % nth, np.full(nth, P)], np.c_[(j + 1) % nth, j, np.full(nth, Bc)]]
    m = trimesh.Trimesh(np.vstack([V.reshape(-1, 3), pole, bottom]), F, process=True)
    if m.volume < 0:
        m.invert()
    return m


# ---------------------------------------------------------------------------------------------- wells, rim of the cover
WELL_R = (3.25, 4.75)      # today's cover wells: recess radius (button head 5.7 dia), tube outer radius
WELL_HOLE_R = 1.7          # M3 clearance through the pad


def _cyl_y(x, z, y0, y1, r, n=72):
    return _mf(trimesh.creation.cylinder(radius=r, segment=[[x, y0, z], [x, y1, z]], sections=n))


def _cone_y(x, z, y0, y1, r0, r1, n=72):
    """Frustum along y: radius r0 at y0 to r1 at y1."""
    a = np.radians(np.arange(n) * 360.0 / n)
    ring = lambda y, r: np.c_[x + r * np.cos(a), np.full(n, y), z + r * np.sin(a)]  # noqa: E731
    return _mf(trimesh.convex.convex_hull(np.r_[ring(y0, r0), ring(y1, r1)]))


def add_wells(shell, outer, design, tube_r=WELL_R[1], on_boss=False, chamfer_r=None, recess_r=None):
    """Screw wells at the mount axes (R): a tube r 4.75 from the pad face out to the skin, recess r 3.25 from the seat
    outward, M3 clearance through the pad (pad thickness = |seat - pad face|, as today's cover).
    tube_r: tube radius; on_boss: the pad face on the green U boss face (boss_face_y) instead of the cover's pad face;
    chamfer_r: the flat pad face's radius, the tube widening from it to tube_r at 45 deg away from the pad (a chamfer
    under the tube when the pad face looks down in the print); recess_r: {mount: recess radius} for wells whose recess
    differs from WELL_R[0] (e.g. one that lets the press tool's tip reach the sleeve)."""
    o = _mf(outer)
    for k, d in design.items():
        (x, z), h = d["axis_xz"], d["head_side"]
        pad, seat = (d["boss_face_y"] if on_boss else d["pad_face_y"]), d["seat_y"]
        if chamfer_r is None:
            shell = shell + (_cyl_y(x, z, pad, pad + h * 40.0, tube_r) ^ o)
        else:
            c = tube_r - chamfer_r
            shell = shell + ((_cone_y(x, z, pad, pad + h * c, chamfer_r, tube_r) + _cyl_y(x, z, pad + h * c, pad + h * 40.0, tube_r)) ^ o)
        shell = shell - _cyl_y(x, z, seat, seat + h * 40.0, (recess_r or {}).get(k, WELL_R[0])) - _cyl_y(x, z, pad - h * 2.0, seat + h * 40.0, WELL_HOLE_R)
    return shell


def roll_polar(P, axis_xz):
    """psi (deg, about the roll axis from +z toward +x) and rho (mm from the roll axis) of points P (x, y, z)."""
    q = np.asarray(P, float)[:, [0, 2]] - np.asarray(axis_xz, float)
    return np.degrees(np.arctan2(q[:, 0], q[:, 1])), np.hypot(q[:, 0], q[:, 1])


def rim_F(psi, y, rim=None):
    """The rim function: < 1 inside the opening (psi wrapped about psi_c)."""
    r = rim or RIM
    u = np.degrees(np.angle(np.exp(1j * np.radians(np.asarray(psi, float) - r["psi_c"])))) / r["psi_h"]
    v = (np.asarray(y, float) - r["y_c"]) / r["y_h"]
    return np.abs(u) ** r["m"] + np.abs(v) ** r["m"]


def rim_cutter(axis_xz, rim=None, nt=720, ns=40, nr=12):
    """The opening as a solid in the roll axis' coordinates: (psi, y) inside the rim curve, r0 < rho < r1. Rings of the
    superellipse (s = 0..1 of its size) at r0, its side from r0 to r1, rings back at r1; closed with _solid."""
    r = rim or RIM
    t = np.linspace(-np.pi, np.pi, nt, endpoint=False)
    cu = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2.0 / r["m"]); sv = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2.0 / r["m"])
    c = np.asarray(axis_xz, float)

    def ring_at(s, rho):
        psi = np.radians(r["psi_c"] + s * r["psi_h"] * cu); y = r["y_c"] + s * r["y_h"] * sv
        return np.c_[c[0] + rho * np.sin(psi), y, c[1] + rho * np.cos(psi)]
    ss = np.linspace(0.0, 1.0, ns + 1)[1:]
    rr = np.linspace(r["r0"], r["r1"], nr + 1)
    V = np.stack([ring_at(s, r["r0"]) for s in ss] + [ring_at(1.0, q) for q in rr[1:-1]] + [ring_at(s, r["r1"]) for s in ss[::-1]])
    ctr = lambda rho: np.array([c[0] + rho * np.sin(np.radians(r["psi_c"])), r["y_c"], c[1] + rho * np.cos(np.radians(r["psi_c"]))])  # noqa: E731
    return _solid(V, ctr(r["r1"]), ctr(r["r0"]))


# ---------------------------------------------------------------------------------------------- fitting (fit-cover)
def _roll_axis_xz(body, s="R_"):
    o = body.joints[f"{s}shoulder_roll"]["origin_world_mm"]
    return np.array([o[0], o[2]], float)


def requirement(body, design):
    """Points the cover must hold with GAP + WALL: the green U (its bosses end at the wells' pads, left out), its sleeves,
    the roll-case screws."""
    Q = _pts(body, green_group(body, "R_"), n=30000)
    keep = np.ones(len(Q), bool)
    for d in design.values():
        (x, z), h = d["axis_xz"], d["head_side"]
        yb = d["boss_back_y"]
        keep &= ~((np.hypot(Q[:, 0] - x, Q[:, 2] - z) < 6.5) & ((Q[:, 1] - yb) * h > -0.5))
    return Q[keep]


def turning_group(body, s="R_"):
    """Every part on the pitch link (the blue U, its sleeves, the roll horn and idler with their screws, the pitch horn):
    relative to the cover they turn about the roll axis."""
    return [_side(n, s) for n, p in body.parts.items() if p["owning_link"] == "R_shoulder_pitch_link"]


def blue_roll_sweep(body, step=1.0, n=25000, names=None):
    """The turning group at every shoulder roll angle (step deg) in the roll-link neutral frame, as one point cloud."""
    ax = _roll_axis_xz(body)
    B = _thin(_pts(body, names or turning_group(body, "R_"), n=n), 0.35)
    B = B[roll_polar(B, ax)[1] < 60.0]                         # the part near the shoulder (not the pitch servo's far idler)
    lo, hi = body.joints["R_shoulder_roll"]["range_deg"]
    out = [trimesh.transform_points(B, np.linalg.inv(body.link_T("R_shoulder_roll_link", {"R_shoulder_roll": float(q)})))
           for q in np.arange(lo, hi + 1e-6, step)]
    return np.vstack(out)


def _thin(P, cell=0.8):
    """One point per cell (the first), for the fits."""
    k = np.floor(P / cell).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return P[np.sort(i)]


def fit_rim(body, skin_mesh, design, sweep, m_set=(4.0, 6.0, 8.0)):
    """Place the rim: rm = skin points within RUN_CLEAR + 0.3 of the swept turning group beyond NEAR_AXIS (they must be
    inside, RIM_MARGIN along the skin), keep = skin points within GAP + WALL + 0.5 of the green U set (outside, RIM_MARGIN);
    the least skin inside. Nelder-Mead on (psi_c, psi_h, y_c, y_h) per exponent m, from the box around rm."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    ax = _roll_axis_xz(body)
    S = np.vstack([skin_mesh.vertices, trimesh.sample.sample_surface(skin_mesh, 300000, seed=2)[0]])
    psi, rho = roll_polar(S, ax)
    stem = sweep[roll_polar(sweep, ax)[1] > SC.ARC_R + SC.ARC_T + 0.3]   # explore D: the hood holds the arc's envelope (fitted
    dB = cKDTree(stem).query(S, distance_upper_bound=RUN_CLEAR + 2.0)[0]    # with margin); the rim opens for what lies beyond it
    dG = cKDTree(requirement(body, design)).query(S, distance_upper_bound=GAP + WALL + 2.0)[0]    # the green U set
    band = (rho > RIM["r0"]) & (rho < RIM["r1"])
    rm = band & (dB < RUN_CLEAR + 0.3) & (rho >= NEAR_AXIS)
    keep = band & (dG < GAP + WALL + 0.5)
    cand = band & ~keep
    sub = np.random.default_rng(5).choice(np.flatnonzero(band), min(60000, int(band.sum())), replace=False)
    dps = np.degrees(RIM_MARGIN / np.maximum(rho, 5.0))

    def uv(r, idx):
        u = np.abs(np.degrees(np.angle(np.exp(1j * np.radians(psi[idx] - r["psi_c"]))))) / r["psi_h"]
        return u, np.abs(S[idx, 1] - r["y_c"]) / r["y_h"], dps[idx] / r["psi_h"], RIM_MARGIN / r["y_h"]

    def margins(r):
        u, v, du, dv = uv(r, np.flatnonzero(rm))
        mr = 1.0 - ((u + du) ** r["m"] + (v + dv) ** r["m"])                       # >= 0: inside with margin
        u, v, du, dv = uv(r, np.flatnonzero(keep))
        mk = (np.maximum(u - du, 0) ** r["m"] + np.maximum(v - dv, 0) ** r["m"]) - 1.0   # >= 0: outside with margin
        return mr, mk
    P_rm = np.c_[psi[rm], S[rm, 1]]
    best = None
    for m in m_set:
        v0 = [float(np.mean(P_rm[:, 0].min() + P_rm[:, 0].max()) / 1.0) / 2.0, float(np.ptp(P_rm[:, 0])) / 2.0 + 8.0,
              float(P_rm[:, 1].min() + P_rm[:, 1].max()) / 2.0, float(np.ptp(P_rm[:, 1])) / 2.0 + 2.0]

        bnd = [(-140.0, 20.0), (40.0, 150.0), (-10.0, 20.0), (12.0, 40.0)]

        def obj(v):
            v = [min(max(x, lo), hi) for x, (lo, hi) in zip(v, bnd)]
            r = dict(RIM, psi_c=v[0], psi_h=v[1], y_c=v[2], y_h=v[3], m=m)
            mr, mk = margins(r)
            area = float(np.mean(rim_F(psi[sub], S[sub, 1], r) < 1.0))
            return area * 100.0 + 1e3 * float(np.mean(np.minimum(mr - 0.01, 0) ** 2)) * 100 + 1e3 * float(np.mean(np.minimum(mk - 0.01, 0) ** 2)) * 100
        v0 = [min(max(x, lo), hi) for x, (lo, hi) in zip(v0, bnd)]
        res = minimize(obj, np.array(v0), method="Powell", bounds=bnd, options=dict(maxiter=6000, xtol=0.01, ftol=1e-7))
        r = dict(RIM, psi_c=round(float(res.x[0]), 2), psi_h=round(float(res.x[1]), 2), y_c=round(float(res.x[2]), 2),
                 y_h=round(float(res.x[3]), 2), m=m)
        mr, mk = margins(r)
        area = float(np.mean(rim_F(psi[sub], S[sub, 1], r) < 1.0))
        bad = int((mr < 0).sum() + (mk < 0).sum())
        print(f"  rim m={m}: {r}  skin share inside {area:.4f}, rm out {int((mr < 0).sum())}, keep in {int((mk < 0).sum())}", flush=True)
        if best is None or (bad, area) < (best[0], best[1]):
            best = (bad, area, r, dict(rm_points=int(rm.sum()), keep_points=int(keep.sum()), rm_outside=int((mr < 0).sum()),
                                       keep_inside=int((mk < 0).sum()), skin_share_open=round(area, 4)))
    return best[2], best[3]


# ---------------------------------------------------------------------------------------------- cover mount
# The cover keeps its two screw wells (inward tubes r 3.25..4.75 ending in a flat pad with an M3 clearance hole); the green U
# meets each pad (shoulder_clevis.build_stage2 builds the U with these mounts, rounded by construction: the front pad on the
# -y arm, the rear boss at the +y arm's corner). R frame (body mm); L = mirror x, as the build.
#   axis: (x, z) of the well (along y); head: side of the screw head (-1 face / -y, +1 back / +y)
#   sleeve: pressed 304 sleeve length from the pad face (the clamp: head - cover pad - sleeve - nut)
#   back: boss end away from the pad (rear: the boss's back face; the yaw-screw driver channel passes behind it)
#   slot: nut insertion direction in (x, z), default +z; rear tilted 15 deg toward +x: straight up the slot passes 0.25 mm
#   from the +y arm's M2 sleeve bore, straight along +x it cuts the yaw-screw counterbore
#   the screw tip past a pocket gets its own closed bore (front)
#   inset: the pad, seat and boss back moved this far toward the green U from the source cover's well (owner 2026-12-04: slimmer upper
#   cover from the side; the green U's side arms 2 mm thinner): front 1.5 keeps 1.35 mm of wall between the nut pocket and
#   the -y arm's inner face over the roll case; rear none (2.0 put its nut pocket through to the +y arm's inner face, and the
#   back of the cover is held by the yaw case and the hood, not by the green U)
NUT = dict(s=5.5, m=2.4, clear=0.15, depth_clear=0.2)    # ISO 4032 M3; pocket: flats along the slot walls
#   cover_sleeve: the cover pad's own pressed sleeve, boss face to the head seat (arm_shell builds the cover; the seat here follows
#   it, so the green U's tip bore is cut for the screw where it sits)
#   hardware set (T-nbjes7): every sleeve a set tube 4.5 x 3.1 x 2 / 3: front green U 2.5 -> 2 (the nut 0.5 nearer the pad, its
#   pocket with it: 1.85 mm of wall to the -y arm's inner face), cover 2 as before; rear green U 1.5 -> 2 (the nut 0.5 deeper) and
#   cover 1.5 -> 3 (the head 1.5 further out in its well), stack 7.45: the M3x6 -> M3x8 ends 0.6 past the nut and 0.1 short of the
#   pocket's far face (0.5 deeper than before), as the M3x6 did; a 2 mm cover tube put that tip 1.6 past the nut and its bore 0.08 mm
#   from the yaw clamp's driver channel
MOUNTS = {
    "front": dict(axis=(116.5, 336.5), head=-1, sleeve=2.0, cover_sleeve=2.0, screw=8, back=-16.9, inset=1.5),
    "rear": dict(axis=(130.5, 329.8), head=+1, sleeve=2.0, cover_sleeve=3.0, screw=8, back=25.3, pocket_extra=0.7,
                 slot=(0.258819, 0.965926)),
}
BOSS_R = 4.5                  # boss radius = the well's flat pad (r 4.75) less 0.25
PAD_GAP = 0.05                # boss face to pad face
HEAD = "ISO 7380-1"           # button head as the old cover screws, seated in the well


def pad_faces(cover, x, z, head):
    """Pad inner face (toward the green U) and screw seat (outer face of the pad, in the well) along the well axis,
    from rays parallel to the axis at r 2.6 (seat ring) and r 4.2 (pad ring)."""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    rx = RayMeshIntersector(cover)
    out = {}
    for key, r in (("seat", 2.6), ("pad", 4.2)):
        ys = []
        for a in np.radians(np.arange(0, 360, 30)):
            o = np.array([[x + r * np.cos(a), float(cover.bounds[:, 1].mean()), z + r * np.sin(a)]])   # from inside the cover
            loc, _, _ = rx.intersects_location(o, np.array([[0.0, float(head), 0.0]]), multiple_hits=True)
            h = np.sort(loc[:, 1] * head)
            ys.append(h[:2] * head)
        ys = np.array(ys)
        out[key] = ys
    pad = float(np.median(out["pad"][:, 0]))          # first wall met going outward = the pad's inner face
    seat = float(np.median(out["seat"][:, 1]))        # second hit at the seat ring = the seat (pad outer face)
    return pad, seat, dict(pad_spread=float(np.ptp(out["pad"][:, 0])), seat_spread=float(np.ptp(out["seat"][:, 1])))


def mount_design(cover):
    """Per mount: the pad / seat from the cover, the boss, sleeve, nut and screw positions (R frame)."""
    out = {}
    for k, m in MOUNTS.items():
        (x, z), h = m["axis"], m["head"]
        pad, seat, spread = pad_faces(cover, x, z, h)
        pad, seat = pad - h * m.get("inset", 0.0), seat - h * m.get("inset", 0.0)
        face = pad - h * PAD_GAP
        seat_src, seat = seat, (face + h * m["cover_sleeve"] if "cover_sleeve" in m else seat)
        s_end = face - h * m["sleeve"]                       # sleeve end = nut seat
        n_far = s_end - h * (NUT["m"] + m.get("pocket_extra", NUT["depth_clear"]))  # pocket far face
        nut_far = s_end - h * NUT["m"]
        tip = seat - h * m["screw"]
        out[k] = dict(axis_xz=[x, z], head_side=h, pad_face_y=round(pad, 3), seat_y=round(seat, 3), seat_y_source=round(seat_src, 3),
                      cover_pad_mm=round(abs(seat - pad), 3),
                      boss_face_y=round(face, 3), boss_back_y=round(m["back"] - h * m.get("inset", 0.0), 3), boss_r=BOSS_R, sleeve_y=[round(face, 3), round(s_end, 3)],
                      sleeve_len=m["sleeve"], nut_y=[round(s_end, 3), round(nut_far, 3)], pocket_y=[round(s_end, 3), round(n_far, 3)],
                      screw=f"{HEAD} M3x{m['screw']}", screw_tip_y=round(tip, 3),
                      thread_past_nut_mm=round((nut_far - tip) * h, 3), nut_engaged_mm=round(min(NUT["m"], (s_end - tip) * h - 0.5), 3),
                      stack_head_to_nut_mm=round(abs(seat - nut_far), 3), pad_ray_spread_mm=spread)
    return out


def screw_plan(k, d):
    import screw_plan as SP
    sp = SP.screw_spec("M3", "M", HEAD)
    (x, z), h = d["axis_xz"], d["head_side"]
    return dict(thread="M3", head_dia_mm=sp["dk"], head_height_mm=sp["k"], length_mm=float(MOUNTS[k]["screw"]),
                point_mm=sp["point_mm"], axis_out=np.array([0.0, float(h), 0.0]),
                opening=np.array([x, d["nut_y"][0], z]), stack_mm=abs(d["seat_y"] - d["nut_y"][0]))


# ---------------------------------------------------------------------------------------------- owner images


OWNER_CAM = (np.array([-0.4637, 0.4637, -0.7547]), (0.0, 0.0, 1.0))   # view direction of the owner's screenshot: from the
                                                                        # front (-y) and outside (+x), 49 deg above


def _cast(ms, d, up, lo, hi, px):
    """First hit per pixel of an orthographic view of the box lo..hi: (part index or -1, hit points, face normals, grid)."""
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    u = np.cross(d, up); u /= np.linalg.norm(u); v = np.cross(u, d)
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pu, pv = C @ u, C @ v
    W, H = int((pu.max() - pu.min()) / px), int((pv.max() - pv.min()) / px)
    GU, GV = np.meshgrid(pu.min() + (np.arange(W) + 0.5) * px, pv.max() - (np.arange(H) + 0.5) * px)
    c = 0.5 * (lo + hi); R = 0.5 * float(np.abs(d) @ (hi - lo)) + 60.0
    org = GU.reshape(-1, 1) * u + GV.reshape(-1, 1) * v + (float(c @ d) - R) * d
    cat = trimesh.util.concatenate(ms); fid = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(ms)])
    rx = trimesh.ray.ray_pyembree.RayMeshIntersector(cat)
    tri, ray, loc = rx.intersects_id(org, np.tile(d, (len(org), 1)), multiple_hits=False, return_locations=True)
    pid = -np.ones(H * W, int); pid[ray] = fid[tri]
    P = np.full((H * W, 3), np.nan); P[ray] = loc
    N = np.zeros((H * W, 3)); N[ray] = cat.face_normals[tri]
    # inside the window only (projected box of the window seen along d: points beyond it are not the shoulder)
    inwin = np.all((P >= lo - 1e-6) & (P <= hi + 1e-6), axis=1)
    pid[~inwin] = -1
    return pid.reshape(H, W), P.reshape(H, W, 3), N.reshape(H, W, 3), (pu.min(), pu.max(), pv.min(), pv.max()), (u, v, d)
