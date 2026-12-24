"""Blue thigh shell for the roll-flip hip (owner D-12 / D-13 step 2; Idle T-czv2d8 / T-fs5v6d).

One shell per leg on R_roll_link, in two halves (front / back, split at y 8 like today's covers), bolted to the four
Stage 4 posts. It encloses the hanging roll case and the new Stage 4 and covers the roll and knee joints; only the yellow
pitch-to-roll arms enter it from above.

Built from today's thigh hard covers (two halves split at y 8, 2.1 mm wall; material and density from the part's print setting, M3 into captive nuts in the
Stage 4 posts), re-fitted:
  - outer skin (owner 2026-11-17/19): superellipse rings, round from the knee to mid-thigh and closer to the parts around
    the roll case and Stage 4 at the top; each of the seven ring parameters is one natural cubic spline in z through 1-5
    control values (SURF, 25 values in all), fitted once as the surface closest to the 2026-11-18 skin that holds what the
    shell covers (Stage 4, the turned roll case, knee motor, the yellow arm hubs) + GAP + WALL and never widens toward the
    knee below mid-thigh (fit-surface re-fits it when a covered part moves); constant wall; below the widest ring the
    lower section (owner 2026-11-23) carries the sides straight down, flaring slightly, and brings the front in, to the shin
    covers' top outline, so thigh and shin read as one continuous shell;
  - edges (owner 2026-11-17/18/20): the top edge is a low, calm periodic height around the shell (3 Fourier harmonics,
    peaks capped above its mean, dips capped below it, slope along the edge limited; edge_cut), below the moving
    neighbours: the green connector / hip-pitch motor rim region about the roll axis and the yellow pitch-to-roll part
    swept over ROLL_RANGE (fabric covers what is above it); the knee edge (owner 2026-11-23) is one smooth line in the side
    view, level just above the shin front cover in front of the knee axis and rising behind it along the shin back cover's
    radial top edge turned to full flexion: COVER_GAP from the shin covers and CLEAR from every other lower-leg part, both
    swept over KNEE_RANGE about the knee axis;
  - holes with 90-deg countersinks (flat-head M3, flush with the outer skin, or sunk below it in a counterbore where no
    standard length gives a full nut with a tip margin; post_fit) at the Stage 4 posts, bosses from the post tips to the
    wall, a steel sleeve in each.
shin-cover cuts the lower leg's back hard cover along a plane through the knee axis (COVER_CUT_DEG, under its old top
M3 holes; clear of the thigh hardware over KNEE_RANGE) and re-mounts it: four M2x8 per leg through bosses on its side
wings into brass M2 x 3 heat-set inserts in holes drilled in the shin frame's STEP (hardware set; PA2x8 into pilots before).
Nothing in the build or the check uses the core torso shell (cut at z 271 and redesigned next, D-12).
Mesh solid (manifold3d), mm, R_roll_link neutral frame; the left shell mirrors x.

  python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/leg/thigh_shell.py build
  python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/leg/thigh_shell.py shin-cover
  python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/leg/thigh_shell.py check
  python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/leg/thigh_shell.py fit-surface

Working on a copy (another agent owns the shared body): THIGH_SHELL_MANIFEST=<copy.json> reads and writes that manifest,
THIGH_SHELL_OUT=<folder> writes the part files, thigh_shell_edges.npz and (in its parent) report.json there. Both default to
today's paths (assembly-parts-roll-flip.json, artifacts/robot/body/leg/roll-flip/parts). shin-cover's screw proxies still
go to the shared parts/moved folder.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "bom"))
import bom_config as BOM_CONFIG  # noqa: E402  (joint ranges and this builder's config: robot/body/leg/thigh_shell.bom.yaml)
import roll_flip_checks as R  # noqa: E402  (kit, closed(), library poses, manifest paths)
import build_upper_hip_connectors as B  # noqa: E402

kit = R.kit
OUT = R.OUT / "parts"
if os.environ.get("THIGH_SHELL_MANIFEST"):
    R.VARIANT = Path(os.environ["THIGH_SHELL_MANIFEST"]).resolve()
if os.environ.get("THIGH_SHELL_OUT"):
    OUT = Path(os.environ["THIGH_SHELL_OUT"]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    R.OUT, R.REPORT = OUT.parent, OUT.parent / "report.json"     # R.merge writes the report there
    R.MOVED = OUT / "moved"                                       # screw / nut / sleeve npz (R.save_npz) stay there too
CFG = BOM_CONFIG.section("thigh-shell")   # configured values: robot/body/leg/thigh_shell.bom.yaml config:
STEEL = BOM_CONFIG.density_g_mm3(CFG["HARDWARE_MATERIAL"])   # g/mm3 of the screws, washers and sleeves this builder writes
STEEL_BASIS = f"mesh volume x {STEEL * 1e3:g} g/cm3 ({CFG['HARDWARE_MATERIAL']}, robot/body/leg/thigh_shell.bom.yaml config HARDWARE_MATERIAL)"
GAP, WALL = CFG["GAP"], CFG["WALL"]
Z0, TOP_Z = 116.0, 206.5            # tube from just above the knee case's bottom (z 113) to the top; edges cut by edge_cut()
WINDOW = 5.0                         # each station hulls the sections within +- WINDOW mm (no waviness)
ROLL_RANGE = tuple(BOM_CONFIG.value("thigh-shell", "ROLL_SWEEP_DEG"))   # design sweep of the Stage 5 slot, not the joint range
CLEAR = CFG["CLEAR"]
NTH = 144
CENTRE = np.array([55.0, 5.0])       # polar frame of the stations, radial grid and edges (the skin's own centre is SURF cx, cy)
COVERED = CFG["COVERED"]
# (the knee output horn is on R_shin and ends at z 132.4, below Z0: it is not covered; hulling it made a lip at the knee end)
TODAY = ["R_thigh_front_hard_cover", "R_thigh_back_hard_cover"]   # the hard covers the shells replace (and their L twins)
NAMES = ["R_thigh_shell_front", "R_thigh_shell_back"]


def shell_material(name):
    """(material, density g/mm3) of shell part `name`: its print setting from its body definition, else
    checks/data/part_settings.json (B.rf_part_material, no manifest read), density from checks/data/materials.json."""
    mat = B.rf_part_material(name)
    return mat, B.rf_density(mat)


def sec_hull(body, names, z, extra=()):
    from shapely.geometry import MultiPoint
    pts = []
    for n in names:
        s = body.mesh(n).section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if s is not None:
            pts += [d[:, :2] for d in s.discrete]
    pts += list(extra)
    return MultiPoint(np.vstack(pts)).convex_hull if pts else None


def radial(poly, th):
    """Distance from CENTRE to a convex contour along each angle."""
    from shapely.geometry import LineString
    r = np.empty(len(th))
    for i, t in enumerate(th):
        far = CENTRE + 200.0 * np.array([np.cos(t), np.sin(t)])
        x = poly.exterior.intersection(LineString([CENTRE, far]))
        pts = np.array([[g.x, g.y] for g in getattr(x, "geoms", [x])]) if not x.is_empty else CENTRE[None]
        r[i] = np.linalg.norm(pts - CENTRE, axis=1).max()
    return r


def arm_hub_points(z):
    """Section at z of the yellow arm hubs (turning in place about the roll axis inside the shell)."""
    dz = z - B.RF_AZ
    if abs(dz) >= B.RF_ROLL_HUB_R:
        return []
    hw = np.sqrt(B.RF_ROLL_HUB_R ** 2 - dz ** 2)
    ys = (B.RF_ARM_F[0] - B.RF_ARM_THICKEN, B.RF_ARM_F[2], B.RF_ARM_R[0], B.RF_ARM_R[2] + B.RF_ARM_THICKEN)
    return [np.array([[B.RF_AX - hw, y], [B.RF_AX + hw, y]]) for y in ys]


# Outer surface (owner 2026-11-19: "simple smooth parametric courses, the less parameters the better"; keep the form of
# 2026-11-18, remove its small ridges and valleys, the outward flare at the knee end and the ridge across the back).
# Every ring is a two-depth superellipse |dx/a|^e + |dy/b|^e = 1 about (cx, cy): front half (y < cy) depth b_front and
# exponent n, back half depth b_back and exponent n_back; with e > 2 both halves meet at the sides with zero curvature (no
# crease). Each of the seven ring parameters is ONE natural cubic spline in z through a few control values at fixed heights
# (SURF: 2 values = a straight line, 1 = a constant), C2 along z, so the skin has continuous curvature. The control values
# were fitted (fit-surface) as the surface closest to the 2026-11-18 skin that holds every covered part + GAP + WALL at every
# 1-mm station between the edges, stays inside the top free space below the top edge (green rim region, yellow sweep; the
# top edge keeps its height), never widens toward the knee below SURF_Z_MID (extents x min / max, y min / max), keeps the
# front round from mid-thigh down (n <= 2.6) and the exponents within 2.05..3.6 (front) / 4.2 (back). 25 values in all
# (2026-11-18: about 165 per-station values plus 17 shaping constants).
SURF_Z = CFG["SURF_Z"]
SURF = CFG["SURF"]
RING = ["cx", "cy", "a", "b_front", "b_back", "n", "n_back"]   # the ring parameters, in the column order of the spline rings
SURF_Z_MID = CFG["SURF_Z_MID"]
SURF_N = CFG["SURF_LIMITS"]          # fit-surface: exponent and centre limits of the skin
DZ_ST = 1.0                        # ring spacing (and requirement stations) along z


def station_hull(body, z):
    """Convex hull of the covered parts' sections within +-WINDOW of z, plus the yellow arm hubs' outer faces over the whole
    roll-joint height (front and back walls run straight past the arms)."""
    from shapely.ops import unary_union
    zc = min(z, 199.5)
    samples = [zz for zz in np.linspace(zc - WINDOW, zc + WINDOW, 5) if Z0 - 4.0 <= zz <= 199.5]
    extra = [p for zz in samples for p in arm_hub_points(zz)]
    y_f = B.RF_ARM_F[0] - B.RF_ARM_THICKEN; y_r = B.RF_ARM_R[2] + B.RF_ARM_THICKEN
    if z >= 160.0:
        extra.append(np.array([[B.RF_AX - 6.0, y_f], [B.RF_AX + 6.0, y_f], [B.RF_AX - 6.0, y_r], [B.RF_AX + 6.0, y_r]]))
    return unary_union([g for zz in samples for g in [sec_hull(body, COVERED, zz, extra=extra)] if g is not None]).convex_hull


def _spline_basis(zk, z, nu=0):
    """Matrix B with B @ values = the spline through (zk, values) at z (derivative nu): natural cubic for 3+ heights,
    straight line for 2, constant for 1; clipped to SURF_Z."""
    from scipy.interpolate import CubicSpline
    z = np.clip(np.asarray(z, float), *SURF_Z); k = len(zk)
    if k == 1:
        return np.full((len(z), 1), 1.0 if nu == 0 else 0.0)
    if k == 2:
        t = (z - zk[0]) / (zk[1] - zk[0])
        return np.c_[1 - t, t] if nu == 0 else (np.tile([-1.0, 1.0], (len(z), 1)) / (zk[1] - zk[0]) if nu == 1 else np.zeros((len(z), 2)))
    return np.stack([CubicSpline(zk, np.eye(k)[i], bc_type="natural")(z, nu) for i in range(k)], -1)


# Lower section (owner 2026-11-23, front view of the left thigh: "the sides go in too much, this cannot lead to a continuous
# design with the shin shell. The idea is that the leg looks like one continuous calm shell with the minimal joint exposed in
# the middle"). The spline skin tapered the sides in below the widest ring (z ~172: x 20.5..84.8) to x 24.2..77.9 at the knee
# while the shin covers' top is x 17.5..86.6 wide. Below the spline's widest ring each side extent (x min, x max) now runs,
# with zero slope there (no waist), one smoothstep out to the shin covers' outer outline at their top (z 114: LOW_X);
# the front depth b_front and front exponent n run as one quintic, C2 at LOW_FRONT_Z, to the same outline's superellipse
# (LOW_FRONT; least squares on the front cover's outer section at z 112: cx 52.04, a 34.33, b_front 23.19, n 2.73, rms level
# 0.013). Both reach their targets with zero slope and curvature at LOW_Z_BOT and stay constant below. The back half (b_back,
# n_back) keeps the spline: the back's lower edge stays near z 150, where the shin back cover meets it at full flexion. The
# approved upper skin (SURF, 25 values) is unchanged above z 171 (sides) / 166 (front); 5 values more for the lower section.
LOW_Z_BOT = CFG["LOW_Z_BOT"]
SIDE_S = CFG.get("SIDE_S")
S4_RELIEF = CFG.get("S4_RELIEF")       # {clear, z: [lo, hi]}: the inner wall relieved round the Stage 4 bracket (posts kept)
KNEE_SEAM = CFG.get("KNEE_SEAM")       # true: the knee seam is the arm's elbow (leg_shell.KNEE_SEAM): thigh / shin sectors about the knee axis
KNEE_EDGE_ENVELOPE = CFG.get("KNEE_EDGE_ENVELOPE")   # true: the knee edge is the lowest smooth edge the swept lower leg allows                 # {inboard: [x_bottom, x_top, z0, z1], outboard: [...]} or None
LOW_X = [17.8, 86.2]                 # outer x extents at the bottom (shin covers' outer outline at z 114: 17.78 .. 86.16)
LOW_FRONT_Z = CFG["LOW_FRONT_Z"]
LOW_FRONT = dict(b_front=23.19, n=2.73)
LOW_Z_EXT = [160.0, 185.0]           # the spline's widest ring (x min / x max extremes) is searched in this band


def _smoothstep(s):
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s)


def _quintic_to(p0, d1, d2, q, s):
    """p(s) on s in [0, 1]: value p0, first and second derivative d1, d2 at 0; value q, zero slope and curvature at 1."""
    c = np.linalg.solve(np.array([[1.0, 1, 1], [3, 4, 5], [6, 12, 20]]),
                        np.array([q - p0 - d1 - d2 / 2, -d1 - d2, -d2]))
    return p0 + d1 * s + d2 / 2 * s ** 2 + c[0] * s ** 3 + c[1] * s ** 4 + c[2] * s ** 5


def _spline_rings(z, surf=None, nu=0):
    surf = surf or SURF
    return np.stack([_spline_basis(surf[k][0], z, nu) @ np.asarray(surf[k][1], float) for k in RING], -1)


def lower_section(z, P, surf=None):
    """Ring parameters P (rows at heights z, from the spline) with the lower section applied (see LOW_*)."""
    z = np.asarray(z, float); P = P.copy()
    ze = np.arange(LOW_Z_EXT[0], LOW_Z_EXT[1] + 1e-6, 0.05); E = _spline_rings(ze, surf)
    for side, (val, ext) in enumerate(((E[:, 0] - E[:, 2], np.argmin), (E[:, 0] + E[:, 2], np.argmax))):
        i = int(ext(val)); zs, x0 = ze[i], val[i]
        s = np.clip((zs - z) / (zs - LOW_Z_BOT), 0.0, 1.0)
        x = np.where(z < zs, x0 + (LOW_X[side] - x0) * _smoothstep(s), P[:, 0] + (P[:, 2] if side else -P[:, 2]))
        if side == 0:
            xl = x
        else:
            P[:, 0], P[:, 2] = (xl + x) / 2.0, (x - xl) / 2.0
    zf = np.array([LOW_FRONT_Z]); h = LOW_Z_BOT - LOW_FRONT_Z
    s = np.clip((z - LOW_FRONT_Z) / h, 0.0, 1.0)
    for k in ("b_front", "n"):
        i = RING.index(k)
        p0, p1, p2 = (_spline_rings(zf, surf, nu)[0, i] for nu in (0, 1, 2))
        P[:, i] = np.where(z < LOW_FRONT_Z, _quintic_to(p0, p1 * h, p2 * h * h, LOW_FRONT[k], s), P[:, i])
    return P


def side_s(z):
    """Outer x extents (inboard, outboard) at heights z from SIDE_S (owner 2026-12-04: each side straight up from the bottom,
    one clean S, straight up again): x_bottom up to z0, a C2 smootherstep to x_top at z1, x_top above."""
    z = np.asarray(z, float); out = []
    for k in ("inboard", "outboard"):
        xb, xt, z0, z1 = SIDE_S[k]
        s = np.clip((z - z0) / (z1 - z0), 0.0, 1.0)
        out.append(xb + (xt - xb) * s ** 3 * (10 - 15 * s + 6 * s * s))
    return out


LEG_MASTER = CFG.get("LEG_MASTER")   # true: the skin is the leg master (leg_shell.py), the hip-to-ankle surface (owner 2026-12-04)
_LEG = {}


def leg_rings(z):
    """Ring parameters (cx, cy, a = a_out, b_front, b_back, n, n_back, a_in) of the leg master (leg_shell.py: horizontal
    superellipse sections, a_out / a_in about the spine) at heights z."""
    if not _LEG:
        import leg_shell as LS
        S = LS.sweep(); tk, _ = S.knots(); t = np.linspace(tk[0], tk[-1], 4000)
        C, _, _, _, v = S.frames(t); o = np.argsort(C[:, 2])
        _LEG.update(z=C[o, 2], P=np.c_[C[o, 0], C[o, 1], v[o, 0], v[o, 2], v[o, 3], v[o, 4], v[o, 4], v[o, 1]])
    z = np.asarray(z, float)
    return np.stack([np.interp(z, _LEG["z"], _LEG["P"][:, i]) for i in range(8)], -1)


def surface(z, surf=None, nu=0, lower=True):
    """Ring parameters (cx, cy, a, b_front, b_back, n, n_back) of the outer skin at heights z (rows); lower=False (or a
    derivative, nu > 0) gives the spline alone. With SIDE_S the side extents (cx, a) are the clean S of side_s. With
    LEG_MASTER the leg master's rings (leg_rings)."""
    if LEG_MASTER and nu == 0 and surf is None:
        return leg_rings(z)
    P = _spline_rings(z, surf, nu)
    P = lower_section(z, P, surf) if lower and nu == 0 else P
    if SIDE_S and nu == 0:
        x0, x1 = side_s(z)
        P = P.copy(); P[:, 0], P[:, 2] = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    return P


def ring_params():
    zs = np.arange(Z0 - 2.0, TOP_Z + 4.1, DZ_ST)
    return zs, surface(zs)


def _cols(X):
    """Ring columns cx, cy, a, b_front, b_back, n, n_back and a_in (the inboard half width: the leg master's a_in, else a)."""
    X = list(X)
    return X + [X[2]] if len(X) == 7 else X


def level(prm, Q):
    """Superellipse level of points Q (x, y) under ring parameters prm (one row per point): <= 1 inside."""
    cx, cy, a, bf, bk, n, nk, ai = _cols(prm.T)
    dx, dy = Q[:, 0] - cx, Q[:, 1] - cy
    back = dy > 0; b = np.where(back, bk, bf); e = np.where(back, nk, n)
    return (np.abs(dx / np.where(dx < 0, ai, a)) ** e + np.abs(dy / b) ** e) ** (1 / e)


def requirement(body, edges=None):
    """Points (x, y, z) the outer skin must hold: per 1-mm station the hull of the covered parts (+-WINDOW) grown by
    GAP + WALL; only between the edges (knee edge - 3 mm .. top edge + 2 mm) when their heights per angle are given."""
    zf = np.arange(Z0 - 2.0, TOP_Z + 4.1, DZ_ST)
    Q = np.vstack([np.c_[p[:, :2], np.full(len(p), z)] for z in zf
                   for p in [np.array(station_hull(body, z).buffer(GAP + WALL, join_style=1, resolution=24).exterior.coords)]])
    if edges is not None:
        t = np.arctan2(Q[:, 1] - CENTRE[1], Q[:, 0] - CENTRE[0])
        Q = Q[(Q[:, 2] >= np.interp(t, edges["th"], edges["zb"], period=2 * np.pi) - 3.0)
              & (Q[:, 2] <= np.interp(t, edges["th"], edges["zt"], period=2 * np.pi) + 2.0)]
    return Q


def containment(Q, surf=None):
    """Per requirement point: level and radial margin (mm, from CENTRE along the point's angle; >= 0 holds GAP + WALL)."""
    P = surface(Q[:, 2], surf)
    cx, cy, a, bf, bk, n, nk, ai = _cols(P.T)
    d = Q[:, :2] - CENTRE; rq = np.hypot(d[:, 0], d[:, 1]); u = d / rq[:, None]
    lo, hi = np.zeros(len(Q)), np.full(len(Q), 200.0)
    for _ in range(50):
        t = (lo + hi) / 2; px, py = CENTRE[0] + t * u[:, 0], CENTRE[1] + t * u[:, 1]
        back = py > cy; b = np.where(back, bk, bf); e = np.where(back, nk, n)
        f = np.abs((px - cx) / np.where(px < cx, ai, a)) ** e + np.abs((py - cy) / b) ** e
        lo, hi = np.where(f < 1, t, lo), np.where(f < 1, hi, t)
    return level(P, Q), (lo + hi) / 2 - rq


def se_radial(prm, th):
    """Distance from CENTRE to the superellipse prm = (cx, cy, a, b_front, b_back, n, n_back) along each angle (bisection)."""
    cx, cy, a, bf, bk, n, nk, ai = _cols(prm)
    d = np.c_[np.cos(th), np.sin(th)]
    lo, hi = np.zeros(len(th)), np.full(len(th), 200.0)
    for _ in range(50):
        t = (lo + hi) / 2; p = CENTRE + t[:, None] * d
        back = p[:, 1] > cy; b = np.where(back, bk, bf); e = np.where(back, nk, n)
        f = np.abs((p[:, 0] - cx) / np.where(p[:, 0] < cx, ai, a)) ** e + np.abs((p[:, 1] - cy) / b) ** e
        lo, hi = np.where(f < 1, t, lo), np.where(f < 1, hi, t)
    return (lo + hi) / 2


def _radial_grid(P, th):
    """se_radial for many rings at once: P (m, 7), angles th -> (m, len(th))."""
    cx, cy, a, bf, bk, n, nk, ai = _cols([P[:, i:i + 1] for i in range(P.shape[1])])
    lo, hi = np.zeros((len(P), len(th))), np.full((len(P), len(th)), 200.0)
    for _ in range(26):
        t = (lo + hi) / 2
        px, py = CENTRE[0] + t * np.cos(th), CENTRE[1] + t * np.sin(th)
        back = py > cy; b = np.where(back, bk, bf); e = np.where(back, nk, n)
        f = np.abs((px - cx) / np.where(px < cx, ai, a)) ** e + np.abs((py - cy) / b) ** e
        lo, hi = np.where(f < 1, t, lo), np.where(f < 1, hi, t)
    return (lo + hi) / 2


def top_free_limit(body, th, zz, r_skin, z_top):
    """Per (z, angle) the smallest radius about CENTRE of the top free space (green rim region + yellow sweep, as edge_cut)
    at or outside the skin's inner wall (r_skin - WALL - 1), below the top edge z_top(angle); inf where none. The skin has
    to stay inside it so that the top edge keeps its height."""
    import trimesh
    clip = kit.mf(trimesh.creation.box(bounds=[[-100, -150, B.RF_AZ - B.RF_ROLL_HUB_R], [250, 150, 400]]))
    free = (green_rim(body)[0] ^ clip) + yellow_rest(body)
    m = kit.tm(free ^ kit.mf(trimesh.creation.box(bounds=[[-10, -50, zz[0] - 1], [120, 60, zz[-1] + 1]])))
    P = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 600000, seed=3)[0]])
    d = P[:, :2] - CENTRE; r = np.hypot(d[:, 0], d[:, 1])
    i = np.round((np.arctan2(d[:, 1], d[:, 0]) - th[0]) / (th[1] - th[0])).astype(int) % len(th)
    j = np.round((P[:, 2] - zz[0]) / (zz[1] - zz[0])).astype(int)
    ok = (j >= 0) & (j < len(zz)); i, j, r = i[ok], j[ok], r[ok]
    keep = r >= r_skin[j, i] - WALL - 1.0
    lim = np.full(r_skin.shape, np.inf)
    np.minimum.at(lim, (j[keep], i[keep]), r[keep])
    lim[zz[:, None] > z_top[None] + 0.5] = np.inf
    return lim


FIT_MAX_CHANGE = 30.0               # fit-surface refuses a result that moves any control value further (mm / exponent units)


def fit_surface():
    """Re-fit the SURF control values (same heights): the tightest surface (least mean radius between the edges) that holds
    the requirement, stays inside the top free space below the top edge
    (so the top edge keeps its height), and obeys the constraints named above SURF. Prints the new SURF values."""
    from scipy.optimize import minimize
    body = kit.base(R.VARIANT)
    E = dict(np.load(OUT / "thigh_shell_edges.npz"))
    if TOP_RIM_Z:              # the skin holds what it covers up to the level rim
        E["zt"] = rim_z(E["th"])
    Q = requirement(body, E)
    zz = np.arange(SURF_Z[0], SURF_Z[1] + 0.1, 1.0); th = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    zb = np.interp(th, E["th"], E["zb"], period=2 * np.pi); zt = np.interp(th, E["th"], E["zt"], period=2 * np.pi)
    vis = (zz[:, None] >= zb[None] - 3) & (zz[:, None] <= zt[None] + 1)
    R0 = _radial_grid(surface(zz), th)
    lim = np.maximum(top_free_limit(body, th, zz, R0, zt) - 0.3, R0)
    band = np.isfinite(lim); rows, cols = np.nonzero(band.any(1))[0], np.nonzero(band.any(0))[0]
    print(f"{len(Q)} requirement points, {band.sum()} free-space cells", flush=True)
    sizes = np.cumsum([0] + [len(SURF[k][1]) for k in RING])
    def unpack(v):
        return {k: (SURF[k][0], v[sizes[i]:sizes[i + 1]]) for i, k in enumerate(RING)}
    BQ = {k: _spline_basis(SURF[k][0], Q[:, 2]) for k in RING}
    def lev(v, m):
        s = unpack(v); P = np.stack([BQ[k][m] @ s[k][1] for k in RING], -1)
        return level(lower_section(Q[m, 2], P, s), Q[m])
    zm = np.arange(SURF_Z[0], SURF_Z_MID + 0.1, 2.0)
    def mono(v):
        cx, cy, a, bf, bk = surface(zm, unpack(v), nu=1)[:, :5].T
        return 100.0 * np.concatenate([cx + a, a - cx, bf - cy, cy + bk])
    def bounds(v):            # on the spline: the lower section's own targets (LOW_*) are not fitted here
        P = surface(zz, unpack(v), lower=False)
        return np.concatenate([P[:, 5:7].ravel() - SURF_N["min"], SURF_N["front_max"] - P[:, 5], SURF_N["back_max"] - P[:, 6],
                               SURF_N["round_max"] - P[zz <= SURF_Z_MID, 5], P[:, 1] - SURF_N["cy"][0], SURF_N["cy"][1] - P[:, 1],
                               (P[zz >= SURF_N.get("top_z", 1e9), 5:7] - SURF_N.get("top_n_min", 0.0)).ravel()])   # boxy (straight walls) up top
    def free(v):
        return (lim[np.ix_(rows, cols)] - _radial_grid(surface(zz[rows], unpack(v)), th[cols]))[band[np.ix_(rows, cols)]]
    def obj(v):              # the tightest skin (owner 2026-12-04: "no need for the large offsets"; was: closest to today's skin)
        return float(np.mean(_radial_grid(surface(zz, unpack(v)), th)[vis]))
    v = np.concatenate([np.asarray(SURF[k][1], float) for k in RING])
    v0 = v.copy()
    L0 = lev(v, slice(None)).max()
    if L0 > 1.0:     # a covered part reaches outside today's skin: SLSQP starts infeasible (2026-11-20: it then ran away)
        Lq = lev(v, slice(None)); jq = int(np.argmax(Lq))
        print(f"start: max level {L0:.4f} > 1 at {np.round(Q[jq], 1)} ({int((Lq > 1).sum())} requirement points outside)", flush=True)
    if L0 > 1.0:     # start from a feasible skin: grow the half-widths until it holds every requirement point
        grow = np.zeros_like(v)
        for k in ("a", "b_front", "b_back"):
            grow[sizes[RING.index(k)]:sizes[RING.index(k) + 1]] = 1.0
        for _ in range(40):
            v = v + 0.5 * grow
            if lev(v, slice(None)).max() <= 1.0:
                break
        print(f"feasible start: half-widths grown {float(np.max(np.abs(v - v0))):.1f} mm, max level {lev(v, slice(None)).max():.4f}", flush=True)
    act = lev(v, slice(None)) > 0.85
    for _ in range(4):
        m = np.nonzero(act)[0]
        r = minimize(obj, v, method="SLSQP", options=dict(maxiter=300, ftol=1e-7),
                     constraints=[dict(type="ineq", fun=lambda v, m=m: 1.0 - lev(v, m)), dict(type="ineq", fun=mono),
                                  dict(type="ineq", fun=bounds)])   # no top free-space constraint since 2026-12-04: the
                                  # build sets the top edge from the new skin (it no longer has to keep its height)
        v = r.x; L = lev(v, slice(None))
        print(f"{r.message}: mean sq radial change {r.fun:.3f} mm2, max level {L.max():.4f}", flush=True)
        if L.max() <= 1.0 + 1e-4:
            break
        act |= L > 0.97
    # fail loudly instead of printing a run-away surface (2026-11-20: from an infeasible start SLSQP ended at control values in
    # the thousands with "Positive directional derivative for linesearch")
    change = float(np.max(np.abs(v - v0)))
    if not (r.success and np.all(np.isfinite(v)) and L.max() <= 1.0 + 1e-4 and change <= FIT_MAX_CHANGE):
        raise SystemExit(f"fit-surface did not converge ({r.message}; max level {L.max():.4f}, largest control value change "
                         f"{change:.2f} > {FIT_MAX_CHANGE} allowed or solver failed): SURF left as committed")
    print(f"largest control value change {change:.3f} (mm, or exponent units)")
    s = unpack(v)
    print("SURF = {"); [print(f'    "{k}": ({tuple(s[k][0])}, ({", ".join(f"{x:.3f}" for x in s[k][1])},)),') for k in RING]; print("}")


def stations(body=None, dz=1.0):
    """Dense rings: angles th, heights zz, outer radial ro and inner radial ri (outer offset inward by WALL) from CENTRE."""
    from scipy.interpolate import PchipInterpolator
    from shapely.geometry import Polygon
    th = np.linspace(0, 2 * np.pi, NTH, endpoint=False)
    zs, prm = ring_params()
    zz = np.arange(zs[0], zs[-1] + 1e-6, dz)
    Pz = PchipInterpolator(zs, prm, axis=0)(zz)
    ro = np.array([se_radial(p, th) for p in Pz])
    dent_info = None
    if body is not None:
        ro, dent_info = cell_dent(body, th, zz, ro)
        print("cell dent", dent_info, flush=True)
    ri = []
    for r in ro:
        poly = Polygon(np.c_[CENTRE[0] + r * np.cos(th), CENTRE[1] + r * np.sin(th)]).buffer(-WALL, join_style=1, resolution=24)
        ri.append(radial(poly, th))
    return th, zz, ro, np.array(ri), dict(z=zs, params=prm, cell_dent=dent_info)


def skin(th, zz, Ro, Ri):
    """Closed tube between an outer and inner radial skin (dense rings)."""
    import trimesh
    n = len(th); c, s = np.cos(th), np.sin(th)

    def ring(R, z):
        return np.c_[CENTRE[0] + R * c, CENTRE[1] + R * s, np.full(n, z)]
    V = np.vstack([ring(Ro[k], zz[k]) for k in range(len(zz))] + [ring(Ri[k], zz[k]) for k in range(len(zz))])
    m = len(zz); off = m * n
    F = []
    for k in range(m - 1):
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            F += [[a, b, b + n], [a, b + n, a + n]]                                   # outer, outward
            F += [[off + a, off + b + n, off + b], [off + a, off + a + n, off + b + n]]  # inner, inward
    for k, sgn in ((0, -1), (m - 1, 1)):                                              # end annuli
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            if sgn < 0:                                                               # bottom: normal -z
                F += [[a, off + b, b], [a, off + a, off + b]]
            else:                                                                     # top: normal +z
                F += [[a, b, off + b], [a, off + b, off + a]]
    t = trimesh.Trimesh(V, np.array(F), process=True)
    if t.volume < 0:
        t.invert()
    return t


def prism_y(poly_xz, y0=-80.0, y1=80.0):
    import trimesh
    from shapely.geometry import Polygon
    m = trimesh.creation.extrude_polygon(Polygon(poly_xz), y1 - y0)       # along +z in (x, y) -> map to (x, z) / y
    v = m.vertices.copy(); m.vertices = np.c_[v[:, 0], v[:, 2] + y0, v[:, 1]]
    m.invert()                                                           # the axis swap mirrors the solid
    return m


def prism_x(poly_yz, x0=-20.0, x1=130.0):
    import trimesh
    from shapely.geometry import Polygon
    m = trimesh.creation.extrude_polygon(Polygon(poly_yz), x1 - x0)
    v = m.vertices.copy(); m.vertices = np.c_[v[:, 2] + x0, v[:, 0], v[:, 1]]
    return m


def dilated(m, vox=0.5, faces=None, clear=None, z=None):
    """Closed mesh m grown by `clear` (default CLEAR; voxel dilation + marching cubes), optionally decimated, as a manifold;
    z = (lo, hi): only that height band (the grid is cut there; the result is closed at the band's ends)."""
    CLEAR_ = CLEAR if clear is None else clear
    import trimesh
    from scipy.ndimage import binary_dilation
    from skimage.measure import marching_cubes
    b0, b1 = m.bounds[0].copy(), m.bounds[1].copy()
    if z is not None:
        b0[2], b1[2] = max(b0[2], z[0] - CLEAR_), min(b1[2], z[1] + CLEAR_)
    lo = b0 - CLEAR_ - 2 * vox; shape = np.ceil((b1 + CLEAR_ + 2 * vox - lo) / vox).astype(int)
    g = np.stack(np.meshgrid(*[lo[i] + vox * np.arange(shape[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    inside = m.contains(g).reshape(shape)
    k = int(np.ceil(CLEAR_ / vox))
    ball = np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1), axis=-1) <= k
    d = binary_dilation(inside, structure=ball)
    v, f, _, _ = marching_cubes(np.pad(d, 1).astype(np.float32), 0.5)
    dm = trimesh.Trimesh((v - 1) * vox + lo, f, process=True)
    if dm.volume < 0:
        dm.invert()
    if faces and len(dm.faces) > faces:
        dd = dm.simplify_quadric_decimation(face_count=faces)
        if kit.mf(dd).status().name == "NoError":
            dm = dd
    return kit.mf(dm)


CELL_PARTS = CFG["CELL_PARTS"]
CELL_MIN = CFG["CELL_MIN"]
                                  # the front shell's inboard top came to 0.816 mm in the climb step [-85, -30, -30, 95])
CELL_DENT_AIM, CELL_DENT_GAIN = CELL_MIN + 0.25, 1.5   # the dent aims at this distance; radial dent = gain x shortfall (the skin's normal is
                                            # tilted ~40 deg off radial up there, a radial move only partly opens the gap)


def cell_points(body):
    """Surface points of the pelvis battery cells in the thigh frame (R_roll_link) at standing and every A-11 library pose
    (sections/leg_motion.library_poses): a KD-tree and the pose count."""
    import trimesh
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(R.ROOT / "robot/body/hip-shell/sections"))
    from leg_motion import J, library_poses
    poses = [dict(body.standing)] + [{**body.standing, **dict(zip(J, map(float, p)))} for _, p, _ in library_poses()]
    pts = []
    for n in [n for n in body.parts if n.startswith(CELL_PARTS)]:
        m = body.mesh(n)
        P = np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, 6000, seed=1)[0]])
        for q in poses:
            T = np.linalg.inv(body.link_T("R_roll_link", q)) @ body.link_T(body.parts[n]["owning_link"], q)
            pts.append(P @ T[:3, :3].T + T[:3, 3])
    return cKDTree(np.vstack(pts)), len(poses)


def cell_dent(body, th, zz, ro):
    """Smooth inward dent of the outer radius grid ro (rows zz, columns th) where the swept pelvis cells come closer than
    CELL_DENT_AIM: shortfall per skin point, spread by a grey dilation and a Gaussian (a calm blend, owner: the smooth
    form stays, a relief that shows is a smooth intentional one). The inner skin follows (wall unchanged)."""
    from scipy.ndimage import gaussian_filter, grey_dilation
    tree, n_poses = cell_points(body)
    X = np.stack([CENTRE[0] + ro * np.cos(th)[None, :], CENTRE[1] + ro * np.sin(th)[None, :],
                  np.broadcast_to(zz[:, None], ro.shape)], -1)
    d, _ = tree.query(X.reshape(-1, 3), distance_upper_bound=10.0)
    d = d.reshape(ro.shape)
    short = np.clip(CELL_DENT_AIM - d, 0.0, None)
    dent = gaussian_filter(grey_dilation(short, size=(7, 7), mode="nearest"), sigma=(3.0, 3.0), mode="nearest")
    if short.max() > 0:
        dent *= CELL_DENT_GAIN * short.max() / dent.max()
    k = np.unravel_index(int(np.argmax(dent)), dent.shape)
    info = dict(poses=n_poses, min_distance_before_mm=round(float(d.min()), 3), aim_mm=CELL_DENT_AIM,
                dent_max_mm=round(float(dent.max()), 3), dent_area_over_0p05_mm_rows_cols=[int((dent > 0.05).any(1).sum()), int((dent > 0.05).any(0).sum())],
                at_mm=[round(float(CENTRE[0] + ro[k] * np.cos(th[k[1]])), 2), round(float(CENTRE[1] + ro[k] * np.sin(th[k[1]])), 2), round(float(zz[k[0]]), 1)])
    return ro - dent, info


def arm_bands():
    """y bands of the Stage 5 arms (front, rear) grown by CLEAR: the shell's slots (owner 2026-12-04)."""
    return [(B.RF_ARM_F[0] - B.RF_ARM_THICKEN - CLEAR, B.RF_ARM_F[2] + CLEAR), (B.RF_ARM_R[0] - CLEAR, B.RF_ARM_R[2] + B.RF_ARM_THICKEN + CLEAR)]


def arm_slots(body, tube, sweep=None):
    """The squared slots the Stage 5 arms swing in (owner 2026-12-04: "an actual squared slot for the yellow connector to slide
    in and out of"): per arm band (arm_bands) and per side of the roll axis where the arm's sweep reaches the shell wall, a box
    across the band with straight sides and a flat floor at the lowest point of the sweep inside the wall, open upward.
    -> ([manifold], [dict report])."""
    import trimesh
    sw = yellow_sweep(body) if sweep is None else sweep
    out, rep = [], []
    for y0, y1 in arm_bands():
        band = kit.mf(trimesh.creation.box(bounds=[[-100, y0, 0], [250, y1, 400]]))
        for side, (xa, xb) in (("inboard", (-100.0, B.RF_AX)), ("outboard", (B.RF_AX, 250.0))):
            half = kit.mf(trimesh.creation.box(bounds=[[xa, y0, 0], [xb, y1, 400]]))
            hit = kit.tm(sw ^ tube ^ half)
            if len(hit.faces) == 0:
                continue
            z0 = float(hit.vertices[:, 2].min()) - CLEAR      # the arm's lowest point in the wall, less the edge clearance
            out.append(kit.mf(trimesh.creation.box(bounds=[[xa, y0, z0], [xb, y1, 400]])))
            rep.append(dict(side=side, y_band=[round(y0, 2), round(y1, 2)], floor_z=round(z0, 2)))
    return out, rep


def yellow_rest(body):
    """The yellow sweep outside the arm bands (the hub plate and neck): it still bounds the top edge."""
    import trimesh
    sw = yellow_sweep(body)
    for y0, y1 in arm_bands():
        sw = sw - kit.mf(trimesh.creation.box(bounds=[[-100, y0, 0], [250, y1, 400]]))
    return sw


def yellow_sweep(body):
    """Yellow pitch-to-roll part dilated by CLEAR, turned about the roll axis over ROLL_RANGE, in the thigh frame."""
    import manifold3d as M
    base = dilated(R.closed(body, "R_hip_pitch_to_roll_roll_flip"))
    copies = []
    for q in np.arange(ROLL_RANGE[0], ROLL_RANGE[1] + 0.1, 2.5):
        T = np.linalg.inv(B_roll(q))          # thigh frame: pitch-link parts turn by -q about the roll axis
        copies.append(base.transform(T[:3, :4]))
    return M.Manifold.batch_boolean(copies, M.OpType.Add)


# Joint-axis reliefs (owner D-12: shell edges are tight arcs about the joint axes). The neighbours that reach the shell in the
# realistic poses are cut out of the shell, grown by CLEAR:
#   - knee pit: the polar envelope r(phi) about the knee axis of the shin parts (their top, z > 86) swept over KNEE_RANGE,
#     max-filtered over +-3 deg, convex hull (arc + one straight chord), as one prism across the width (a clean arc, ~R 37.5 about the knee axis, not the shin
#     cover's outline);
#   - top rim: a clean arc about the roll axis (owner 2026-11-17: the swept cut-out looked ragged). The green yaw-to-pitch
#     connector and hip-pitch motor turn about the hip pitch axis and, relative to the thigh, about the roll axis; turning about the roll axis
#     keeps both their distance rho from the roll axis and their y, so the pitch sweep gives the smallest rho per angle and y. Above the roll
#     axis everything farther than that (minus CLEAR) is cut: a surface of revolution about the roll axis whose radius R(y)
#     changes with y at most 1 mm per mm (front wall: the arc round the roll horn; back wall: a wider arc).
KNEE_RANGE = tuple(BOM_CONFIG.joint_range("R_knee"))   # knee flexion the shell leaves room for: the declared joint range, no margin (owner 2026-11-23: shells close to about 1 mm at 95; was 110, owner 2026-11-18)
PITCH_RANGE, ROLL_SWEEP = CFG["PITCH_RANGE"], CFG["ROLL_SWEEP"]
KNEE_PARTS = CFG["KNEE_PARTS"]
TOP_PARTS = CFG["TOP_PARTS"]
RIM_R_MAX = 80.0                     # rim radius about the roll axis where the green connector never comes (beyond the shell)
RIM_DPSI = 0.6                       # the rim radius grows at most this many mm per degree about the roll axis (smooth ramps)


def _rel(body, link, dq):
    q = {**body.standing, **dict(zip(R.J, (0.0,) * 4)), **dq}
    return np.linalg.inv(body.link_T("R_roll_link", q)) @ body.link_T(link, q)


def knee_pit(body):
    """Prism (along x) of the shin's swept polar envelope about the knee axis, + CLEAR."""
    T1 = _rel(body, "R_shin", dict(R_knee=30.0))
    a = np.linalg.lstsq(np.eye(3) - T1[:3, :3], T1[:3, 3], rcond=None)[0]          # a point on the knee axis (x)
    P = []
    for n in KNEE_PARTS:
        m = R.closed(body, n); V = m.vertices[m.vertices[:, 2] > 86.0]
        for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 0.1, 2.5):
            T = _rel(body, "R_shin", dict(R_knee=k)); P.append((V @ T[:3, :3].T + T[:3, 3])[:, 1:] - a[1:])
    P = np.vstack(P)
    phi = np.degrees(np.arctan2(P[:, 1], P[:, 0])); r = np.hypot(P[:, 0], P[:, 1])
    bins = np.arange(-180, 180); env = np.zeros(len(bins))
    np.maximum.at(env, np.clip((phi + 180).astype(int), 0, 359), r)
    up = bins >= -90                                   # from straight down (-90) over the back to straight up: never grows
    env[up] = np.maximum.accumulate(env[up][::-1])[::-1]   # going up -> a clean arc ending in one radial edge (no saw teeth)
    env = np.max([np.roll(env, s) for s in range(-3, 4)], axis=0)
    env = np.where(env > 0, env + CLEAR, 0.0)
    th = np.radians(bins + 0.5)
    from shapely.geometry import MultiPoint
    poly = MultiPoint([(a[1] + e * np.cos(t), a[2] + e * np.sin(t)) for e, t in zip(env, th)]).convex_hull   # clean arc + chord
    return kit.mf(prism_x(list(poly.exterior.coords)[:-1])), dict(axis_y_z=[round(float(a[1]), 2), round(float(a[2]), 2)],
                                      radius_mm=round(float(env.max()), 1),
                                      up_to_deg_above_back=int(bins[(env >= env.max() - 1.0)].max()))


def hip_pitch_roll_pairs():
    """The (pitch, roll) pairs of the hip design poses (hip_design_poses: the HIP_POSE_SET library poses), deg."""
    return sorted({(round(float(q.get("R_hip_pitch", 0.0)), 1), round(float(q.get("R_hip_roll", 0.0)), 1)) for _, q in hip_design_poses()})


def green_rim(body):
    """Top-rim cut {rho >= Rr(psi, y)} about the roll axis (psi from straight up, + outboard). Rr is the green connector's
    smallest distance from the roll axis at that angle and y over its pitch x roll sweep, less CLEAR, then lowered to a
    smooth surface (|dRr/dpsi| <= RIM_DPSI mm/deg, |dRr/dy| <= 1): arcs about the roll axis joined by smooth ramps, not a
    union of swept copies."""
    import trimesh
    from scipy.ndimage import minimum_filter, gaussian_filter
    ps = np.arange(-180.0, 180.0, 1.0); ys = np.arange(-70.0, 70.01, 1.0)
    pairs = hip_pitch_roll_pairs()                 # the design poses' (pitch, roll) pairs (owner M-386yga: library poses, not
    spread = np.full((len(ps), len(ys)), 1e3)      # every pitch with every roll)
    for p in sorted({a for a, _ in pairs}):
        rmin = np.full((len(ps), len(ys)), np.inf)
        for n in TOP_PARTS:
            m = R.closed(body, n)
            V = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 20000, seed=1)[0]])
            T = _rel(body, body.parts[n]["owning_link"], dict(R_hip_pitch=p))
            Q = V @ T[:3, :3].T + T[:3, 3]
            dx, dz = Q[:, 0] - B.RF_AX, Q[:, 2] - B.RF_AZ
            i = np.round(np.degrees(np.arctan2(dx, dz)) + 180.0).astype(int) % len(ps)
            j = np.clip(np.round(Q[:, 1] - ys[0]).astype(int), 0, len(ys) - 1)
            np.minimum.at(rmin, (i, j), np.hypot(dx, dz))
        big = np.where(np.isfinite(rmin), rmin, 1e3)
        # roll q turns psi by -q (roll keeps rho and y): each of this pitch's rolls, CLEAR spreading +-5 deg, +-CLEAR in y
        for k in sorted({int(round(-q)) + d for a, q in pairs if a == p for d in range(-5, 6)}):
            spread = np.minimum(spread, np.roll(big, k, axis=0))
    w = int(np.ceil(CLEAR))
    Rr = np.minimum(minimum_filter(spread, size=(1, 2 * w + 1), mode="nearest") - CLEAR, RIM_R_MAX)
    for _ in range(4):                                             # slope limits (lower envelope): smooth ramps, no steps
        for i in range(1, len(ps)):
            Rr[i] = np.minimum(Rr[i], Rr[i - 1] + RIM_DPSI)
        for i in range(len(ps) - 2, -1, -1):
            Rr[i] = np.minimum(Rr[i], Rr[i + 1] + RIM_DPSI)
        for j in range(1, len(ys)):
            Rr[:, j] = np.minimum(Rr[:, j], Rr[:, j - 1] + 1.0)
        for j in range(len(ys) - 2, -1, -1):
            Rr[:, j] = np.minimum(Rr[:, j], Rr[:, j + 1] + 1.0)
    Rs = gaussian_filter(Rr, (3.0, 1.5), mode=("wrap", "nearest"))
    Rs = Rs - minimum_filter(np.maximum(Rs - Rr, 0.0) * -1.0, size=(9, 5), mode=("wrap", "nearest")) * -1.0   # stay <= Rr
    keep = (ps >= -150) & (ps <= 150)
    psi = np.radians(ps[keep]); RR = np.minimum(Rs[keep], RIM_R_MAX)
    R_OUT = RIM_R_MAX + 60.0
    rings = []
    for j, y in enumerate(ys):
        r = RR[:, j]; Mn = len(psi)
        inner = np.c_[B.RF_AX + r * np.sin(psi), np.full(Mn, y), B.RF_AZ + r * np.cos(psi)]
        outer = np.c_[B.RF_AX + R_OUT * np.sin(psi), np.full(Mn, y), B.RF_AZ + R_OUT * np.cos(psi)][::-1]
        rings.append(np.vstack([inner, outer]))
    Mn = len(psi); n = 2 * Mn; Vt = np.vstack(rings); F = []
    for k in range(len(rings) - 1):
        for jj in range(n):
            a_, b_ = k * n + jj, k * n + (jj + 1) % n
            F += [[a_, b_, b_ + n], [a_, b_ + n, a_ + n]]
    for k, flip in ((0, True), (len(rings) - 1, False)):
        for jj in range(Mn - 1):
            i0, i1, o0, o1 = k * n + jj, k * n + jj + 1, k * n + n - 1 - jj, k * n + n - 2 - jj
            tri = [[i0, i1, o0], [i1, o1, o0]]
            F += [t[::-1] for t in tri] if flip else tri
    t = trimesh.Trimesh(Vt, np.array(F), process=True)
    if t.volume < 0:
        t.invert()
    def at(pd, y):
        return round(float(Rs[int(pd + 180), int(y - ys[0])]), 1)
    info = {f"y {y:.0f}": {f"psi {pd}": at(pd, y) for pd in (-90, -60, -30, 0, 30, 60, 90)} for y in (-25, 0, 8, 20, 40)}
    return kit.mf(t), info


# Edges (owner 2026-11-17: "one continuous ridge that avoids collision and wraps the actuators closely; hills and valleys
# are fine when they are continuous, intentional and smooth, not random"). Both edges are heights z(theta) around the
# shell's axis (vertical through CENTRE). The space the shell must leave free is computed first: on top, the green
# connector / hip-pitch motor rim region about the roll axis (green_rim) and the yellow pitch-to-roll part swept over the
# roll range; at the knee, every part on the lower leg (R_shin) grown by CLEAR and swept over KNEE_RANGE about the knee
# axis. Their overlap with the tube gives, per angle, the lowest height the top edge may reach and the highest the bottom
# edge must clear.
# Top edge (owner 2026-11-20: "some of the peaks on the top of the thigh shell are too aggressively high ... there will
# still be fabric underneath, we don't need to aggressively cover ... smooth is aesthetic"): no longer as high as the
# neighbours allow (5 harmonics reached 206.5 back-inboard and 200 front-inboard, with the yellow arms' two 30-deg slots
# cut 17-23 mm deep between them, slopes up to 1.1 mm/mm). Now 3 harmonics (a calm crown: one valley over each yellow
# arm slot, front-outboard and back-outboard, low hills front-inboard, back-inboard and outboard) as high on average as a
# linear program allows with every peak at most TOP_PEAK_CAP above the edge's mean, every dip at most TOP_DIP_CAP below
# it and |dz/ds| <= TOP_SLOPE_MAX along the edge (s = arc length round the outer skin at TOP_RING_Z); still on the safe
# side of the free space at every angle (same CLEAR as before). The covered parts' tops (roll case 200.1, yellow arm hubs
# 202.4) stand up to 16 mm above it (as before at the slots; now all round); fabric covers them. Values chosen from the
# look (drawing-sheets/roll-flip/thigh-shell-top-before / -after.png, thigh_shell_views.py top).
EDGE_K = 3                           # Fourier harmonics of the top edge when TOP_EDGE_KNOTS is [] (was 5)
TOP_PEAK_CAP = CFG["TOP_PEAK_CAP"]
TOP_DIP_CAP = CFG["TOP_DIP_CAP"]
TOP_SLOPE_MAX = CFG["TOP_SLOPE_MAX"]
TOP_RING_Z = 190.0                   # the arc length round the outer skin is taken at this height (the roll axis, mid-band)
TOP_EDGE_KNOTS = CFG["TOP_EDGE_KNOTS"]   # [] = the Fourier edge (EDGE_K harmonics); else a periodic spline through these angles
TOP_EDGE_CURV = CFG["TOP_EDGE_CURV"]
TOP_RIM_Z = CFG.get("TOP_RIM_Z")         # a level top rim at this height (owner 2026-12-04); None = the edge from the sweeps
if CFG.get("LEG_MASTER"):                # the leg master's rim (leg_shell.RIM_Z, about its RIM_C)
    import leg_shell as _LS
    TOP_RIM_Z = [list(k) for k in _LS.RIM_Z]
# Knee edge (owner 2026-11-23: "the shells can go as close together so that at the maximum knee they basically touch";
# "same on the front, huge gap"; the leg one continuous calm shell, the minimal joint exposed). Was one tilted plane at
# z 136.5 (front) .. 150.5 (back), ending above the knee hub, 17-26 mm from the shin covers. Now the edge is one smooth
# line in the side view, a height z_e(y) the same at every x (the knee turns about x): a natural cubic spline through
# KNEE_EDGE_KNOTS, non-decreasing toward the back, as low as a linear program allows with every shell point that comes
# within COVER_GAP of the shin covers swept over KNEE_RANGE, or into the other lower-leg parts grown by CLEAR and swept
# the same way, above it. In front of the knee axis it runs level just above the front cover's flat top (z 118); behind
# it it rises along the shin back cover's radial top edge (COVER_CUT_DEG) turned to full flexion, so at 95 deg the back
# seam is one even gap along its length; at standing the joint shows only as the V between the two radial edges at the
# back of the knee.
EDGE_NTH = 360
COVER_GAP = CFG["COVER_GAP"]
COVER_STEP_DEG = 0.5              # knee step of the cover sweep (point clouds; chord 0.5 mm at 60 mm from the axis)
KNEE_EDGE_KNOTS = CFG["KNEE_EDGE_KNOTS"]
                                  # (the shell's bottom spans y -18.8 .. 35; constant beyond the end knots)
KNEE_EDGE_CURV = CFG["KNEE_EDGE_CURV"]
                                  # (0.25 hugged the requirement closer, median excess 0.71 vs 1.11 mm, with an S-wave about the hub)
KNEE_EDGE_Z = [116.0, 166.0]         # height band of the shell wall the knee-edge requirement is taken over
KNEE_EDGE_DZ = 0.1                # ring spacing in z there (the requirement is the highest wall point closer than COVER_GAP)


def shin_sweep(body):
    """Everything on the lower leg near the knee, grown by CLEAR, swept over KNEE_RANGE (thigh frame)."""
    import manifold3d as M
    # the shin hard covers are left out: they slope in toward the knee hinge to clear this shell (owner 2026-11-18, shin step)
    names = [n for n, p in body.parts.items() if n.startswith("R_") and p["owning_link"] == "R_shin"
             and np.array(p["bounds_mm"])[1][2] > 90.0 and "hard_cover" not in n]
    base = []
    for n in names:
        try:
            base.append(dilated(R.closed(body, n)))
        except Exception:  # noqa: BLE001  (screws and nuts without a closed mesh: their bounds as boxes)
            import trimesh
            b = np.array(body.parts[n]["bounds_mm"])
            base.append(kit.mf(trimesh.creation.box(bounds=[b[0] - CLEAR, b[1] + CLEAR])))
    base = M.Manifold.batch_boolean(base, M.OpType.Add)
    copies = []
    for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 0.1, 2.5):
        T = _rel(body, "R_shin", dict(R_knee=float(k)))
        copies.append(base.transform(T[:3, :4]))
    return M.Manifold.batch_boolean(copies, M.OpType.Add), names


def _theta_extreme(inter, top):
    """Per angle about CENTRE: lowest (top=True) or highest z of the solid `inter` (NaN where it is empty)."""
    import trimesh
    m = kit.tm(inter)
    if len(m.faces) == 0:
        return np.full(EDGE_NTH, np.nan)
    P = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 200000, seed=2)[0]])
    t = np.arctan2(P[:, 1] - CENTRE[1], P[:, 0] - CENTRE[0])
    i = np.floor((t + np.pi) / (2 * np.pi) * EDGE_NTH).astype(int) % EDGE_NTH
    out = np.full(EDGE_NTH, np.inf if top else -np.inf)
    (np.minimum if top else np.maximum).at(out, i, P[:, 2])
    out[~np.isfinite(out)] = np.nan
    w = 2                                                    # +-1 deg: bin edges never let a corner slip between angles
    stack = np.array([np.roll(out, s) for s in range(-w, w + 1)])
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN angle = no part there = no limit (stays NaN)
        return np.nanmin(stack, 0) if top else np.nanmax(stack, 0)


def fourier_edge(req, top, k=EDGE_K, dsdth=None, peak=None, dip=None, slope=None):
    """Smooth periodic edge z(theta) = c0 + sum_k (a_k cos k th + b_k sin k th) on the safe side of req at every angle,
    keeping as much shell as possible (linear program). Optional shape limits (top edge): z - c0 <= peak, c0 - z <= dip
    (c0 is the edge's mean height) and |dz/ds| <= slope with ds = dsdth(theta) dtheta (arc length along the edge)."""
    from scipy.optimize import linprog
    th = (np.arange(EDGE_NTH) + 0.5) / EDGE_NTH * 2 * np.pi - np.pi
    A = np.c_[np.ones(EDGE_NTH), *[f(j * th) for j in range(1, k + 1) for f in (np.cos, np.sin)]]
    dA = np.c_[np.zeros(EDGE_NTH), *[g for j in range(1, k + 1) for g in (-j * np.sin(j * th), j * np.cos(j * th))]]
    e0 = np.zeros(A.shape[1]); e0[0] = 1.0
    c = -A.sum(0) if top else A.sum(0)                      # top: as high as allowed; bottom: as low as allowed
    rows, rhs = [A if top else -A], [req if top else -req]
    if peak is not None:
        rows.append(A - e0); rhs.append(np.full(EDGE_NTH, float(peak)))
    if dip is not None:
        rows.append(e0 - A); rhs.append(np.full(EDGE_NTH, float(dip)))
    if slope is not None:
        rows += [dA / dsdth[:, None], -dA / dsdth[:, None]]; rhs += [np.full(EDGE_NTH, float(slope))] * 2
    res = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), bounds=[(None, None)] * A.shape[1], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return th, A @ res.x, res.x


def spline_edge(req, knots_deg, dsdth, curv, slope, peak=None, dip=None):
    """Smooth periodic top edge z(theta): one periodic cubic spline through a few values at knots_deg, as high on average
    as a linear program allows on the safe side of req at every angle, with |dz/ds| <= slope and |d2z/ds2| <= curv along
    the edge (s = arc length round the skin, dsdth per angle) and optional peak / dip caps about the mean. Unlike a few
    Fourier harmonics it can be high in one sector (outside front and back) and low in another (inboard) without
    ringing round the whole edge."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import linprog
    th = (np.arange(EDGE_NTH) + 0.5) / EDGE_NTH * 2 * np.pi - np.pi
    kn = np.radians(np.asarray(knots_deg, float))
    A = np.zeros((EDGE_NTH, len(kn)))
    for j in range(len(kn)):
        v = np.zeros(len(kn) + 1); v[j] = 1.0
        if j == 0:
            v[-1] = 1.0
        A[:, j] = CubicSpline(np.r_[kn, kn[0] + 2 * np.pi], v, bc_type="periodic")(np.mod(th - kn[0], 2 * np.pi) + kn[0])
    h = th[1] - th[0]
    D1 = (np.roll(A, -1, 0) - np.roll(A, 1, 0)) / (2 * h) / dsdth[:, None]
    D2 = (np.roll(A, -1, 0) - 2 * A + np.roll(A, 1, 0)) / (h * dsdth[:, None]) ** 2
    rows, rhs = [A, D1, -D1, D2, -D2], [req, *[np.full(EDGE_NTH, float(slope))] * 2, *[np.full(EDGE_NTH, float(curv))] * 2]
    mean = A.mean(0)
    if peak is not None:
        rows.append(A - mean); rhs.append(np.full(EDGE_NTH, float(peak)))
    if dip is not None:
        rows.append(mean - A); rhs.append(np.full(EDGE_NTH, float(dip)))
    res = linprog(-A.sum(0), A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), bounds=[(None, None)] * len(kn), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return th, A @ res.x, res.x


def edge_shape(th, z, ring_z=TOP_RING_Z):
    """Shape measures of an edge z(theta) on the outer skin: heights, peaks above / dips below the mean and median,
    slope dz/ds and curvature d2z/ds2 along the edge (s = arc length round the skin at ring_z, mm), local hills / valleys."""
    r = se_radial(surface(np.array([ring_z]))[0], th)
    h = th[1] - th[0]
    dsdth = np.hypot(r, (np.roll(r, -1) - np.roll(r, 1)) / (2 * h))
    dz = (np.roll(z, -1) - np.roll(z, 1)) / (2 * h) / dsdth
    d2 = (np.roll(z, -1) - 2 * z + np.roll(z, 1)) / (h * dsdth) ** 2
    deg = np.degrees(th)
    ext = [dict(kind="hill" if z[i] > z[i - 1] else "valley", deg=round(float(deg[i]), 1), z=round(float(z[i]), 1))
           for i in range(len(z)) if (z[i] - z[i - 1]) * (z[(i + 1) % len(z)] - z[i]) < 0]
    return dict(z_min=round(float(z.min()), 1), z_max=round(float(z.max()), 1), z_mean=round(float(z.mean()), 1),
                z_median=round(float(np.median(z)), 1), peak_above_mean_mm=round(float(z.max() - z.mean()), 1),
                peak_above_median_mm=round(float(z.max() - np.median(z)), 1), dip_below_mean_mm=round(float(z.mean() - z.min()), 1),
                slope_abs_mm_per_mm=dict(max=round(float(abs(dz).max()), 3), p95=round(float(np.percentile(abs(dz), 95)), 3),
                                         mean=round(float(abs(dz).mean()), 3)),
                curvature_abs_per_mm=dict(max=round(float(abs(d2).max()), 4), p95=round(float(np.percentile(abs(d2), 95)), 4)),
                perimeter_mm=round(float(dsdth.sum() * h), 1), hills_valleys=ext), dsdth


def plane_cutter(cpq, far=400.0):
    """Half-space below the plane z = c + p x + q y (a sheared box)."""
    import trimesh
    c, p, q = cpq
    box = kit.mf(trimesh.creation.box(bounds=[[-300, -300, -far], [400, 300, 0.0]]))
    return box.transform(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [p, q, 1, c]], float))


def edge_cutter(th, z_edge, top, far=400.0):
    """Closed solid on the far side of the edge height z_edge(theta): an annulus about CENTRE (r 1..160)."""
    import trimesh
    n = len(th); r0, r1 = 1.0, 160.0
    zf = far if top else -far
    c, s_ = np.cos(th), np.sin(th)
    rings = [np.c_[CENTRE[0] + r * c, CENTRE[1] + r * s_, z] for r, z in
             ((r0, z_edge), (r1, z_edge), (r1, np.full(n, zf)), (r0, np.full(n, zf)))]
    V = np.vstack(rings); F = []
    for q in range(4):
        a0, b0 = q * n, ((q + 1) % 4) * n
        for j in range(n):
            j1 = (j + 1) % n
            F += [[a0 + j, a0 + j1, b0 + j1], [a0 + j, b0 + j1, b0 + j]]
    t = trimesh.Trimesh(V, np.array(F), process=True)
    t.fix_normals()
    if t.volume < 0:
        t.invert()
    return kit.mf(t)


def _skin_r(th, z):
    """Outer skin radius from CENTRE at each (angle, height) pair (bisection on the ring parameters at that height)."""
    P = surface(np.asarray(z, float))
    cx, cy, a, bf, bk, n, nk, ai = _cols(P.T)
    d = np.c_[np.cos(th), np.sin(th)]
    lo, hi = np.zeros(len(th)), np.full(len(th), 200.0)
    for _ in range(50):
        t = (lo + hi) / 2; px, py = CENTRE[0] + t * d[:, 0], CENTRE[1] + t * d[:, 1]
        back = py > cy; b = np.where(back, bk, bf); e = np.where(back, nk, n)
        f = np.abs((px - cx) / np.where(px < cx, ai, a)) ** e + np.abs((py - cy) / b) ** e
        lo, hi = np.where(f < 1, t, lo), np.where(f < 1, hi, t)
    return (lo + hi) / 2


def skin_point_normal(th, z):
    """Outer skin points X(theta, z) and their outward unit normals (finite differences of the parametric skin)."""
    def X(t, zz):
        r = _skin_r(t, zz)
        return np.c_[CENTRE[0] + r * np.cos(t), CENTRE[1] + r * np.sin(t), zz]
    ht, hz = 1e-3, 0.05
    P = X(th, z)
    Xt = (X(th + ht, z) - X(th - ht, z)) / (2 * ht)
    Xz = (X(th, z + hz) - X(th, z - hz)) / (2 * hz)
    nrm = np.cross(Xt, Xz)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    out = np.c_[np.cos(th), np.sin(th)]
    nrm[np.einsum("ij,ij->i", nrm[:, :2], out) < 0] *= -1.0
    return P, nrm


SPLIT_LAND_MM = 1.2                  # level land on the back half's knee-edge corner at the split (blunts a knife edge)
EDGE_OUT, EDGE_IN = 1.5, WALL + 1.0   # the edge faces run along the skin normal this far outside / inside the outer skin


def normal_edge_cutter(th, z_edge, top, far=400.0):
    """Closed solid on the far side of the edge z_edge(theta) on the outer skin whose face across the wall runs along the
    skin's normal, so the edge meets both skins at 90 deg (a cut at a fixed height met the inward-sloping top skin and the
    flaring knee skin at 40-60 deg: knife edges under one line width). The face is lowered (top) / raised (bottom) where
    the normal would tilt it past z_edge across the wall, so no material is kept beyond the edge height the sweeps allow."""
    import trimesh
    _, nrm = skin_point_normal(th, z_edge)
    sgn = 1.0 if top else -1.0
    z_anchor = z_edge - sgn * WALL * np.maximum(0.0, -sgn * nrm[:, 2])
    P, nrm = skin_point_normal(th, z_anchor)
    q_in, q_out = P - EDGE_IN * nrm, P + EDGE_OUT * nrm
    n = len(th); r0, r1 = 1.0, 160.0; zf = sgn * far
    c, s_ = np.cos(th), np.sin(th)
    def rad(r, z):
        return np.c_[CENTRE[0] + r * c, CENTRE[1] + r * s_, z]
    rings = [rad(r0, q_in[:, 2]), q_in, q_out, rad(r1, q_out[:, 2]), rad(r1, np.full(n, zf)), rad(r0, np.full(n, zf))]
    V = np.vstack(rings); F = []; k = len(rings)
    for q in range(k):
        a0, b0 = q * n, ((q + 1) % k) * n
        for j in range(n):
            j1 = (j + 1) % n
            F += [[a0 + j, a0 + j1, b0 + j1], [a0 + j, b0 + j1, b0 + j]]
    t = trimesh.Trimesh(V, np.array(F), process=True)
    t.fix_normals()
    if t.volume < 0:
        t.invert()
    return kit.mf(t), P[:, 2]


def knee_axis(body):
    """(y, z) of the knee axis (along x) in the shin / thigh neutral frame."""
    j = body.joints["R_knee"]
    assert abs(abs(j["axis_world_neutral"][0]) - 1.0) < 1e-6, "knee axis not along x"
    return float(j["origin_world_mm"][1]), float(j["origin_world_mm"][2])


def back_cover_source(body):
    """The shin back cover as it was before shin-cover trimmed it (its trim source), shin frame."""
    import trimesh
    p = body.parts[SHIN_COVER]
    src = p.get("trim_source_mesh") or p["mesh"]
    if src.endswith(".npz"):
        d = np.load(R.ROOT / src)
        return trimesh.Trimesh(d["vertices"], d["faces"], process=True)
    return trimesh.load(R.ROOT / src)


def cover_radial_plane(body):
    """(c, q) of the shin back cover's top-back edge plane z = c + q y through the knee axis at COVER_CUT_DEG."""
    ya, za = knee_axis(body)
    q = float(np.tan(np.radians(COVER_CUT_DEG)))
    return za - q * ya, q


def swept_cover_tree(body, covers, box):
    """KD-tree over surface points of the shin covers (shin frame meshes) turned over KNEE_RANGE in COVER_STEP_DEG steps
    into the thigh frame, keeping the points inside box ((lo, hi), thigh frame)."""
    import trimesh
    from scipy.spatial import cKDTree
    pts = []
    for m in covers:
        P = np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, 120000, seed=4)[0]])
        for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 1e-6, COVER_STEP_DEG):
            T = _rel(body, "R_shin", dict(R_knee=float(k)))
            Q = P @ T[:3, :3].T + T[:3, 3]
            pts.append(Q[np.all((Q >= box[0]) & (Q <= box[1]), axis=1)])
    return cKDTree(np.vstack(pts))


def knee_edge(body, tube, stations_, covers):
    """Knee edge height z_e(y) (natural cubic spline through KNEE_EDGE_KNOTS) and what set it. Every point of the shell wall
    (outer skin, mid wall, inner skin of the dense rings) within COVER_GAP of the swept shin covers, and every point of the
    tube inside the other lower-leg parts grown by CLEAR and swept over KNEE_RANGE (shin_sweep), must lie below the edge:
    z_e(y) >= its z. z_e is non-decreasing in y, bends no tighter than KNEE_EDGE_CURV; least shell given up (linear program)."""
    import trimesh
    from scipy.optimize import linprog
    th, zz, ro, ri = stations_
    zf = np.arange(KNEE_EDGE_Z[0], KNEE_EDGE_Z[1] + 1e-6, KNEE_EDGE_DZ)          # rings resampled finer in z
    rof = np.stack([np.interp(zf, zz, ro[:, j]) for j in range(len(th))], -1)
    rif = np.stack([np.interp(zf, zz, ri[:, j]) for j in range(len(th))], -1)
    c_, s_ = np.cos(th)[None, :], np.sin(th)[None, :]
    W = np.vstack([np.stack([CENTRE[0] + r * c_, CENTRE[1] + r * s_, np.broadcast_to(zf[:, None], r.shape)], -1).reshape(-1, 3)
                   for r in (rof, 0.5 * (rof + rif), rif)])
    box = (W.min(0) - COVER_GAP - 1.0, W.max(0) + COVER_GAP + 1.0)
    tree = swept_cover_tree(body, covers, box)
    d, _ = tree.query(W, distance_upper_bound=COVER_GAP + 0.5)
    near_cover = W[d < COVER_GAP]
    knee, names = shin_sweep(body)
    hw = kit.tm(tube ^ knee)
    in_hw = np.vstack([hw.vertices, trimesh.sample.sample_surface(hw, 200000, seed=2)[0]]) if len(hw.faces) else np.zeros((0, 3))
    P = np.vstack([near_cover, in_hw])
    # per 0.2 mm of y the highest point; on the bin's low edge (z_e is non-decreasing, so that is on the safe side)
    yb = np.floor(P[:, 1] / 0.2).astype(int)
    order = np.lexsort((P[:, 2], yb)); last = np.r_[yb[order][1:] != yb[order][:-1], True]
    yc, zc = yb[order][last] * 0.2, P[order][last][:, 2] + KNEE_EDGE_DZ    # the next ring up is the first one clear
    knots = np.asarray(KNEE_EDGE_KNOTS, float)
    def basis(y, nu=0):
        from scipy.interpolate import CubicSpline
        yy = np.clip(y, knots[0], knots[-1])
        return np.stack([CubicSpline(knots, np.eye(len(knots))[i], bc_type="natural")(yy, nu) for i in range(len(knots))], -1)
    yg = np.arange(knots[0], knots[-1] + 1e-6, 0.25)
    A_c, A_d, A_k = basis(yc), basis(yg, 1), basis(yg, 2)
    res = linprog(basis(yg).sum(0), A_ub=np.vstack([-A_c, -A_d, A_k, -A_k]),
                  b_ub=np.r_[-zc, np.zeros(len(yg)), np.full(2 * len(yg), KNEE_EDGE_CURV)],
                  bounds=[(None, None)] * len(knots), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    v = res.x
    def z_e(y):
        return basis(np.asarray(y, float)) @ v
    zg = z_e(yg); slope = basis(yg, 1) @ v
    excess = z_e(yc) - zc
    src = np.r_[np.zeros(len(near_cover), bool), np.ones(len(in_hw), bool)][order][last]
    info = dict(knots_y=list(map(float, knots)), knot_z=[round(float(x), 2) for x in v], cover_gap_mm=COVER_GAP,
                knee_range_deg=list(KNEE_RANGE), cover_step_deg=COVER_STEP_DEG, lower_leg_parts=len(names),
                z_at_y={f"{y:+.0f}": round(float(z_e(y)), 1) for y in (-20, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40)},
                slope_mm_per_mm=dict(max=round(float(slope.max()), 3)),
                curvature_abs_per_mm_max=round(float(np.abs(basis(yg, 2) @ v).max()), 4), curvature_limit_per_mm=KNEE_EDGE_CURV,
                requirement=dict(y_bins=len(yc), from_covers=int((~src).sum()), from_other_lower_leg_parts=int(src.sum()),
                                 excess_mm=dict(median=round(float(np.median(excess)), 2), p90=round(float(np.percentile(excess, 90)), 2)),
                                 y_range=[round(float(yc.min()), 1), round(float(yc.max()), 1)]))
    return z_e, info


def edge_on_skin(th, z_e, lo=105.0, hi=175.0):
    """Height per angle where the outer skin meets the knee edge z = z_e(y) (bisection on z - z_e(y_skin(theta, z)))."""
    a, b = np.full(len(th), lo), np.full(len(th), hi)
    for _ in range(40):
        m = (a + b) / 2
        P, _ = skin_point_normal(th, m)
        f = m - z_e(P[:, 1])
        a, b = np.where(f < 0, m, a), np.where(f < 0, b, m)
    return (a + b) / 2


# Hip shell clearance (owner 2026-11-25, pelvis-shell study: "the enclosure just needs to move closely around the bottom and
# the thigh shell needs some smart adjustments"; "reduce the height of the thigh shell here a bit to make space for the
# core"). The core + hip shell (robot/body/hip-shell/hip_section/pelvis_form.py, its values in pelvis_form.bom.yaml) closes
# the moving hip piece under the pitch motor with a drum about the hip pitch axis and cuts the core to a keel between the
# legs. The top edge stays below every wall point of the shell that comes within HIP_CLEAR of the hip piece's walls (yaw
# frame) or of the core (torso frame) over the design poses: the HIP_POSE_SET library poses plus both declared ends of each
# HIP_RANGE_JOINTS joint. Wall points under HIP_Z_MIN are reported, never used (the edge only moves at the top).
HIP_CLEAR, HIP_POSE_SET, HIP_RANGE_JOINTS = CFG["HIP_CLEAR"], CFG["HIP_POSE_SET"], CFG["HIP_RANGE_JOINTS"]
HIP_Z_MIN = 165.0                    # wall points below this height do not move the top edge (reported as below_z_min_not_used)
HIP_EDGE_MARGIN = 0.3                # mm the edge stays under the lowest such point (wall points are sampled about 0.6 mm apart)
HIP_SAMPLE_MM2 = 0.4                 # mm2 of tube surface per sampled wall point


def hip_design_poses():
    """[(label, {joint: deg})]: the library pose set and the declared range ends (ranges from the body definitions)."""
    sys.path.insert(0, str(R.ROOT / "robot/body"))
    from checks import core as CC
    cb = CC.load_body(R.VARIANT)
    poses = [(lab, dict(qq)) for lab, _, qq in CC.pose_set(cb, HIP_POSE_SET)]
    for j in HIP_RANGE_JOINTS:
        for e in cb.joints[j]["range_deg"]:
            poses.append((f"{j} {e:g}", {**cb.standing, j: float(e)}))
    return poses


def hip_clear_req(body, tube):
    """Per angle about CENTRE (EDGE_NTH bins), the highest the top edge may stay: below the lowest wall point (above
    HIP_Z_MIN) that comes within HIP_CLEAR of the hip piece or the core over the design poses, less HIP_EDGE_MARGIN
    (NaN = no limit). -> (req, report)."""
    import trimesh
    sys.path.insert(0, str(R.ROOT / "robot/body/hip-shell/hip_section"))
    import pelvis_form as PF
    q = PF.pv()
    m = kit.tm(tube)
    X = trimesh.sample.sample_surface_even(m, int(m.area / HIP_SAMPLE_MM2), seed=3)[0]
    X = X[X[:, 2] > HIP_Z_MIN - 20.0]
    skin = PF.skin_mesh(q, nu=300, nv=260)
    from scipy.spatial import cKDTree
    tree = cKDTree(skin.vertices)
    hit_p, hit_c = np.zeros(len(X), bool), np.zeros(len(X), bool)
    worst = {}
    poses = hip_design_poses()
    for lab, qq in poses:
        Tr = body.link_T("R_roll_link", qq)
        W = X @ Tr[:3, :3].T + Tr[:3, 3]
        iTy = np.linalg.inv(body.link_T("R_yaw_link", qq))
        Wy = W @ iTy[:3, :3].T + iTy[:3, 3]
        a, c = PF.piece_conflict(q, Wy, HIP_CLEAR, skin, tree), PF.core_conflict(q, W, HIP_CLEAR, skin, tree)
        for k, v in (("piece", a), ("core", c)):
            if v.any():
                z = float(X[v, 2].min())
                if k not in worst or z < worst[k][0]:
                    worst[k] = (z, lab)
        hit_p |= a
        hit_c |= c
    hit = hit_p | hit_c
    t = np.arctan2(X[:, 1] - CENTRE[1], X[:, 0] - CENTRE[0])
    i = np.floor((t + np.pi) / (2 * np.pi) * EDGE_NTH).astype(int) % EDGE_NTH
    req = np.full(EDGE_NTH, np.inf)
    use = hit & (X[:, 2] >= HIP_Z_MIN)
    np.minimum.at(req, i[use], X[use, 2] - HIP_EDGE_MARGIN)
    req = np.min(np.array([np.roll(req, s) for s in range(-2, 3)]), 0)   # +-2 deg: bin edges never let a corner slip
    req[~np.isfinite(req)] = np.nan
    deg = (np.arange(EDGE_NTH) + 0.5) / EDGE_NTH * 360 - 180
    rep = dict(clear_mm=HIP_CLEAR, poses=len(poses), pose_set=HIP_POSE_SET, range_end_joints=list(HIP_RANGE_JOINTS),
               wall_points=len(X), points_near_piece=int(hit_p.sum()), points_near_core=int(hit_c.sum()),
               below_z_min_not_used=int((hit & (X[:, 2] < HIP_Z_MIN)).sum()),
               lowest_by_kind={k: dict(z=round(v[0], 1), pose=v[1]) for k, v in worst.items()},
               required_z={f"{d:+d}": (None if np.isnan(np.interp(d, deg, req)) else round(float(np.interp(d, deg, req)), 1))
                           for d in (-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150)},
               source="robot/body/hip-shell/hip_section/pelvis_form.py (pelvis_form.bom.yaml)")
    return req, rep


def rim_z(th):
    """Top rim height per angle (rad): TOP_RIM_Z a number (level) or [[deg, z], ...] knots of one periodic cubic spline."""
    from scipy.interpolate import CubicSpline
    if not isinstance(TOP_RIM_Z, (list, tuple)):
        return np.full(len(th), float(TOP_RIM_Z))
    k = np.array(sorted(TOP_RIM_Z), float)
    d, z = np.r_[k[:, 0], k[0, 0] + 360.0], np.r_[k[:, 1], k[0, 1]]
    return CubicSpline(d, z, bc_type="periodic")(np.mod(np.degrees(th) - d[0], 360.0) + d[0])


def knee_envelope_req(body, tube, covers):
    """Per angle the lowest the knee edge may reach: the highest point of the tube that the shin covers (grown COVER_GAP) or the
    other lower-leg parts (grown CLEAR, shin_sweep) come into over KNEE_RANGE, + 0.3 mm; Z0 + 2 where nothing comes."""
    import manifold3d as M
    cps = []
    for cv in covers:
        base = dilated(cv, clear=COVER_GAP)
        for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 0.1, 2.5):
            Tm = _rel(body, "R_shin", dict(R_knee=float(k))); cps.append(base.transform(Tm[:3, :4]))
    sw = shin_sweep(body)
    sw = sw[0] if isinstance(sw, tuple) else sw
    a = _theta_extreme(tube ^ M.Manifold.batch_boolean(cps, M.OpType.Add), top=False)
    b = _theta_extreme(tube ^ sw, top=False)
    req = np.fmax(a, b)
    return np.where(np.isnan(req), Z0 + 2.0, req + 0.3)


def edge_cut(body, tube, stations_, covers):
    """Top and bottom cutters for the tube, and a report of what set them. stations_ = (angles, heights, outer and inner
    radius grids) of the skin; covers = the shin covers the knee edge keeps COVER_GAP from (shin frame meshes)."""
    # the green rim region is a surface of revolution about the roll axis built for the top; below TOP_FREE_Z0 (the yellow
    # arm hubs' bottom) it says nothing about the shell, so it is clipped there (the full check tests the real green parts)
    import trimesh
    clip = kit.mf(trimesh.creation.box(bounds=[[-100, -150, B.RF_AZ - B.RF_ROLL_HUB_R], [250, 150, 400]]))
    top_free = (green_rim(body)[0] ^ clip) + yellow_rest(body)         # the arms swing in their slots (arm_slots)
    req_t = _theta_extreme(tube ^ top_free, top=True)
    req_t = np.where(np.isnan(req_t), TOP_Z, np.minimum(req_t, TOP_Z))
    req_h, hip_rep = hip_clear_req(body, tube)
    req_t = np.where(np.isnan(req_h), req_t, np.minimum(req_t, req_h))
    th0 = (np.arange(EDGE_NTH) + 0.5) / EDGE_NTH * 2 * np.pi - np.pi
    _, dsdth = edge_shape(th0, np.zeros(EDGE_NTH))
    if TOP_RIM_Z:              # owner 2026-12-04: a level rim, the arms in squared slots; no edge from the sweeps
        th = (np.arange(EDGE_NTH) + 0.5) / EDGE_NTH * 2 * np.pi - np.pi
        zt, kv = rim_z(th), [float(v) for v in np.ravel(TOP_RIM_Z)]
    elif TOP_EDGE_KNOTS:
        th, zt, kv = spline_edge(req_t, TOP_EDGE_KNOTS, dsdth, TOP_EDGE_CURV, TOP_SLOPE_MAX, peak=TOP_PEAK_CAP, dip=TOP_DIP_CAP)
    else:
        th, zt, kv = fourier_edge(req_t, top=True, dsdth=dsdth, peak=TOP_PEAK_CAP, dip=TOP_DIP_CAP, slope=TOP_SLOPE_MAX)
    if KNEE_SEAM:              # owner 2026-12-05: the knee as the arm's elbow (leg_shell.KNEE_SEAM): sectors about the knee axis
        import leg_shell as LS
        z_e, zb = None, np.full(len(th), float(LS.KNEE[2]))
        kinfo = dict(seam="sectors about the knee axis as the arm's elbow (leg_shell.py KNEE_SEAM)", **LS.KNEE_SEAM)
    else:
        z_e, kinfo = knee_edge(body, tube, stations_, covers)
        zb = edge_on_skin(th, z_e)
    if KNEE_EDGE_ENVELOPE and not KNEE_SEAM:     # owner 2026-12-04: close at the knee on both sides: the bottom edge as low as the swept lower leg allows
        req_b = knee_envelope_req(body, tube, covers)
        _, nzb, _ = spline_edge(-req_b, TOP_EDGE_KNOTS, dsdth, TOP_EDGE_CURV, TOP_SLOPE_MAX)
        zb = -nzb
        kinfo = dict(kinfo, envelope="lowest smooth edge above the shin covers (COVER_GAP) and the other lower-leg parts (CLEAR) swept over KNEE_RANGE")
    deg = np.degrees(th)
    def at(z):
        return {f"{d:+d}": round(float(np.interp(d, deg, z)), 1) for d in (-180, -135, -90, -45, 0, 45, 90, 135)}
    info = dict(harmonics=None if TOP_EDGE_KNOTS else EDGE_K,
                top_edge_spline=dict(knots_deg=list(TOP_EDGE_KNOTS), values_z=[round(float(v), 2) for v in kv],
                                     curvature_per_mm=TOP_EDGE_CURV) if TOP_EDGE_KNOTS else None,
                top_edge_limits=dict(peak_above_mean_mm=TOP_PEAK_CAP, dip_below_mean_mm=TOP_DIP_CAP,
                slope_mm_per_mm=TOP_SLOPE_MAX, arc_at_z=TOP_RING_Z), top_edge_shape=edge_shape(th, zt)[0],
                knee_edge=kinfo, top_edge_z=at(zt), top_required_z=at(req_t), bottom_edge_z=at(zb),
                top_edge_range_z=[round(float(zt.min()), 1), round(float(zt.max()), 1)],
                bottom_edge_range_z=[round(float(zb.min()), 1), round(float(zb.max()), 1)],
                top_shell_given_up_mm=round(float(np.mean(req_t - zt)), 2),
                hip_shell_clearance=hip_rep,
                angles="deg about the shell axis: 0 outboard (+x), -90 front (-y), +90 back (+y), 180 inboard")
    # the edges stay the lines on the outer skin; the faces across the wall follow the skin normal
    cut_t, zt_out = normal_edge_cutter(th, zt, True)
    if KNEE_SEAM:
        import leg_shell as LS
        cut_b = kit.mf(trimesh.creation.box(bounds=[[-100, -150, 0], [250, 150, 175]])) - LS.thigh_region()
        zb_out = zb
    else:
        cut_b, zb_out = normal_edge_cutter(th, zb, False)
    info["edge_faces"] = dict(along="outer skin normal", out_mm=EDGE_OUT, in_mm=EDGE_IN,
                              top_outer_edge_lowered_mm=round(float(np.max(zt - zt_out)), 3),
                              knee_outer_edge_raised_mm=round(float(np.max(zb_out - zb)), 3))
    return cut_t + cut_b, info, dict(th=th, zt=zt, zb=zb, req_t=req_t), z_e


def relief_sweep(body):
    rim, rinfo = green_rim(body)
    print("top rim (arc about the roll axis)", rinfo, flush=True)
    pit, info = knee_pit(body)
    print("knee pit", info, flush=True)
    return rim + pit


def B_roll(q):
    a = np.radians(q)
    Rm = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = np.array([B.RF_AX, 0.0, B.RF_AZ]); T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = p - Rm @ p
    return T


PRINT_CLEAN_MM = 0.001     # mm: facets whose removal moves the surface less than this are merged away (far under any print resolution)


def crossing_faces(msh):
    """Number of facets that cross another facet of the closed mesh (pymeshlab)."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(msh.vertices, float), np.asarray(msh.faces, np.int32)))
    ms.compute_selection_by_self_intersections_per_face()
    return int(ms.current_mesh().selected_face_number())


def print_clean(msh):
    """The mesh without the sliver facets the booleans leave, which cross their neighbours once the STL rounds them to float32:
    simplified by PRINT_CLEAN_MM, and by up to 10x that (still far under any print resolution) while a float32 copy has
    crossing facets."""
    import manifold3d as M
    import trimesh
    m = M.Manifold(M.Mesh64(np.asarray(msh.vertices, np.float64), np.asarray(msh.faces, np.uint64)))
    assert m.status() == M.Error.NoError, m.status()
    for tol in (PRINT_CLEAN_MM, 3 * PRINT_CLEAN_MM, 10 * PRINT_CLEAN_MM):
        k = m.simplify(tol).to_mesh64()
        t = trimesh.Trimesh(np.asarray(k.vert_properties)[:, :3], np.asarray(k.tri_verts, np.int64), process=False)
        if crossing_faces(trimesh.Trimesh(np.asarray(t.vertices, np.float32).astype(float), t.faces, process=False)) == 0:
            break
    return t


def boss_fillet(th, zz, Ri, x, z, sg, n=96, steps=10, R=None):
    """Solid of the concave round BOSS_FILLET_R between a post boss (along y, radius BOSS_R) and the inner skin: a ring whose foot follows
    the inner skin at each angle and is sunk BOSS_FILLET_SINK into the wall, its top running out on the boss. Trim it to the outer hull."""
    import trimesh
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)

    def y_in(r):
        out = np.empty(n)
        for j, (px, pz) in enumerate(zip(x + r * np.cos(a), z + r * np.sin(a))):
            k = int(np.clip(np.searchsorted(zz, pz) - 1, 0, len(zz) - 2)); w = (pz - zz[k]) / (zz[k + 1] - zz[k])
            out[j] = (1 - w) * _outer_y(th, zz[k:k + 1], Ri[k:k + 1], px, pz, sg) + w * _outer_y(th, zz[k + 1:k + 2], Ri[k + 1:k + 2], px, pz, sg)
        return out
    R, rin = (BOSS_FILLET_R if R is None else R), BOSS_R - 0.5
    f = np.linspace(0.0, np.pi / 2, steps + 1)
    prof = [(BOSS_R + R * (1 - np.sin(t)), y_in(BOSS_R + R * (1 - np.sin(t))) - sg * R * (1 - np.cos(t))) for t in f]
    foot, top = prof[0][1], prof[-1][1]
    prof = [(BOSS_R + R, foot + sg * BOSS_FILLET_SINK)] + prof + [(rin, top), (rin, y_in(rin) + sg * BOSS_FILLET_SINK)]
    V = np.vstack([np.c_[x + r * np.cos(a), y, z + r * np.sin(a)] for r, y in prof])
    m, F = len(prof), []
    for i in range(m):
        for j in range(n):
            b, k = (i + 1) % m, (j + 1) % n
            F += [[i * n + j, b * n + j, b * n + k], [i * n + j, b * n + k, i * n + k]]
    t = trimesh.Trimesh(V, np.array(F), process=False)
    if t.volume < 0:
        t.invert()
    assert t.is_watertight, "boss fillet ring not closed"
    return t, top


def build():
    import manifold3d as M
    import trimesh
    t0 = time.time()
    body = kit.base(R.VARIANT)
    th, zs, ro, ri, rings = stations(body)
    tube = kit.mf(skin(th, zs, ro, ri))
    # edges: smooth Fourier heights around the shell, on the safe side of the green / yellow (top) and lower-leg (knee) sweeps
    c, q = cover_radial_plane(body)              # the shin back cover as shin-cover cuts it (its plane does not depend on this shell)
    back = kit.tm(kit.mf(back_cover_source(body)) ^ plane_cutter((c, 0.0, q)))
    covers = [body.mesh("R_shin_front_hard_cover"), back]
    cut, edge_info, edge_curves, z_e = edge_cut(body, tube, (th, zs, ro, ri), covers)
    print("edges", json.dumps(edge_info), flush=True)
    shell = tube - cut
    slots, slot_rep = arm_slots(body, tube)
    for sl in slots:
        shell = shell - sl
    edge_info["arm_slots"] = slot_rep
    np.savez(OUT / "thigh_shell_edges.npz", **edge_curves)
    # how well the skin holds what it covers (GAP + WALL included), between the new edges
    L, margin = containment(requirement(body, edge_curves))
    edge_info["skin_containment"] = dict(points=len(L), max_level=round(float(L.max()), 4),
                                         radial_margin_mm=dict(min=round(float(margin.min()), 2), p10=round(float(np.percentile(margin, 10)), 2),
                                                               median=round(float(np.median(margin)), 2)),
                                         points_short_over_0_2mm=int((margin < -0.2).sum()))
    print("skin containment", edge_info["skin_containment"], flush=True)
    print(f"tube + smooth edges ({time.time() - t0:.0f}s)", flush=True)
    # bosses / holes at the Stage 4 posts: boss r BOSS_R from the post tip out, a steel sleeve bore through it and a 90-deg
    # countersink for an ISO 10642 M3 head, flush with the outer surface or sunk below it (post_fit, post_screws)
    posts = shell_posts(th, zs, ro)
    s4 = body.mesh("R_thigh_roll_flip")
    bosses, holes, fillets = [], [], []
    for q in posts:
        x, z, tip, sg, y_out = q["x"], q["z"], q["tip_y"], q["sg"], q["skin_y"]
        q["fit"] = post_fit(q, s4)
        y0, y1 = sorted((tip + sg * BOSS_SEAT_RECESS, y_out + sg * 2.0))   # boss end clear of the post tip: the sleeve seats
        if q["half"] == "front":     # the front half takes the fall load (fem): its boss roots are rounded
            for fr in (BOSS_FILLET_R, 2.5, 2.0, 1.5, 1.0):     # the largest round that stays 0.3 mm short of the boss end
                ring, top = boss_fillet(th, zs, ri, x, z, sg, R=fr)
                if (sg * (top - (tip + sg * BOSS_SEAT_RECESS))).min() > 0.3:
                    break
            else:                    # the boss is too short for any round (the front wall at the post tips, owner 2026-12-04)
                ring, fr = None, 0.0
            edge_info.setdefault("boss_fillet_r_mm", {})[f"{x:g}"] = fr
            if ring is not None:
                fillets.append(ring)
        bosses.append(trimesh.creation.cylinder(BOSS_R, y1 - y0, sections=48, transform=_ty(x, (y0 + y1) / 2, z)))
        # a boss that runs within BOSS_WEB_GAP of the side wall left a V-crevice under one line width (0.02-0.4 mm, it
        # fuses in print): a web from the boss to the wall, BOSS_WEB_H high, fills it
        for dx in (1.0, -1.0):
            hits = kit.tm(shell).ray.intersects_location([[x, 0.5 * (y0 + y1), z]], [[dx, 0.0, 0.0]])[0]
            if len(hits) and np.min(np.abs(hits[:, 0] - x)) - BOSS_R < BOSS_WEB_GAP:
                xa, xb = sorted((x, x + dx * 12.0))
                bosses.append(trimesh.creation.box(bounds=[[xa, y0, z - BOSS_WEB_H / 2], [xb, y1, z + BOSS_WEB_H / 2]]))
        holes.append(trimesh.creation.cylinder(SLEEVE_R, 40.0, sections=48, transform=_ty(x, tip + sg * 15.0, z)))
        holes += head_seat_cutters(x, y_out, z, sg, q["fit"]["y_seat"], q.get("skin_normal"))
    ribs = []
    for y_tip, z0_, z1_, xs_ in FALL_RIBS:      # ribs inside the skin, their tips just off the Stage 4 plates: a fall's push goes through them
        y_ft, y_sk, dz_ = FALL_RIB_FOOT["y"][0], FALL_RIB_FOOT["y"][1], FALL_RIB_FOOT["dz"]
        rib = lambda x_, prof: trimesh.convex.convex_hull([[x_ + sx * FALL_RIB_T / 2, y, z] for sx in (-1, 1) for y, z in prof])
        ys_ = sorted((y_tip, y_tip + math.copysign(2.0, y_tip)))
        far = math.copysign(60.0, y_tip); ft = math.copysign(y_ft, y_tip); sk = math.copysign(y_sk, y_tip)
        for x_ in xs_:
            ribs.append(trimesh.creation.box(bounds=[[x_ - FALL_RIB_T / 2 - 0.5, ys_[0], z0_ - 0.5], [x_ + FALL_RIB_T / 2 + 0.5, ys_[1], z1_ + 0.5]]))
            bosses.append(rib(x_, [(y_tip, z0_), (y_tip, z1_), (far, z0_), (far, z1_)]))
            if y_tip < 0:              # the front ribs' sloped foot along the skin
                bosses.append(rib(x_, [(ft, z0_), (ft, z1_), (sk, z0_ - dz_[0]), (sk, z1_ + dz_[1]), (far, z0_ - dz_[0]), (far, z1_ + dz_[1])]))
    hull_out = kit.mf(_outer_hull(th, zs, ro))
    boss = M.Manifold.batch_boolean([kit.mf(b) for b in bosses], M.OpType.Add) ^ hull_out
    round_ = ((M.Manifold.batch_boolean([kit.mf(b) for b in fillets], M.OpType.Add) ^ hull_out) - cut) if fillets else None
    shell = ((shell + boss + round_) if round_ is not None else (shell + boss)) - M.Manifold.batch_boolean([kit.mf(h) for h in holes], M.OpType.Add)
    if S4_RELIEF:              # the inner wall clear of the Stage 4 bracket's inboard corners (the outer skin is the leg master as approved)
        box = kit.mf(trimesh.creation.box(bounds=[[-50, -100, S4_RELIEF["z"][0]], [150, 100, S4_RELIEF["z"][1]]]))
        keep = M.Manifold.batch_boolean([kit.mf(trimesh.creation.cylinder(BOSS_R + 1.0, 80.0, sections=48, transform=_ty(q["x"], 0.0, q["z"])))
                                         for q in posts] + [kit.mf(r) for r in ribs], M.OpType.Add)   # nor off the ribs' tips
        relief = (dilated(s4, vox=0.2, clear=S4_RELIEF["clear"], z=S4_RELIEF["z"]) ^ box) - keep
        v0 = shell.volume(); shell = shell - relief
        edge_info["s4_relief"] = dict(S4_RELIEF, removed_mm3=round(v0 - shell.volume(), 2))
    edge_info["cell_dent"] = rings.get("cell_dent")
    # halves, today's split (front y < 7.7, back y > 8.3) and today's knee cuts
    front = shell ^ kit.mf(trimesh.creation.box(bounds=[[-50, -100, Z0], [150, SPLIT_Y[0], 300]]))
    back = shell ^ kit.mf(trimesh.creation.box(bounds=[[-50, SPLIT_Y[1], Z0], [150, 100, 300]]))
    # the knee edge rises steeply where the side walls meet the split (slope ~1.3 at y 8.3): the back half's corner there
    # was a 37 deg knife (0.01 mm wall over 6 mm2); a level land SPLIT_LAND_MM above the edge's height at the split blunts it
    if z_e is not None:        # (the sector seam has no such corner: the knee edge is a plane through the axis)
        yl = np.linspace(SPLIT_Y[1], 20.0, 1171); z0 = float(z_e(np.array([SPLIT_Y[1]]))[0])
        y1 = float(yl[np.argmax(z_e(yl) >= z0 + SPLIT_LAND_MM)])
        back = back - kit.mf(trimesh.creation.box(bounds=[[-50, SPLIT_Y[1] - 1.0, Z0 - 10.0], [150, y1, z0 + SPLIT_LAND_MM]]))
        edge_info["knee_edge"]["back_split_land"] = dict(z=round(z0 + SPLIT_LAND_MM, 2), y=[SPLIT_Y[1], round(y1, 2)])
    out = {}
    for name, part in zip(NAMES, (front, back)):
        mm = kit.tm(part)
        parts = mm.split(only_watertight=False)
        mm = max(parts, key=lambda p: abs(p.volume))
        dropped = round(float(sum(abs(p.volume) for p in parts) - abs(mm.volume)), 2)   # slivers of the boss / hole cuts
        mm = print_clean(mm)
        for side, msh in (("R", mm), ("L", kit.mirror_x(mm))):
            nm = side + name[1:]
            mat, rho = shell_material(nm)
            f = OUT / f"{nm}.stl"; msh.export(f)
            saved = trimesh.load(f); n_cross = crossing_faces(saved)
            if n_cross:                # float32 rounding of the STL made slivers cross: clean the saved copy and save again
                msh = print_clean(saved); msh.export(f); saved = trimesh.load(f); n_cross = crossing_faces(saved)
            assert saved.is_watertight and n_cross == 0, f"{nm}: print file watertight {saved.is_watertight}, {n_cross} crossing facets"
            out[nm] = dict(mesh=str(f.relative_to(R.ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                           bounds_mm=[np.round(msh.bounds[0], 2).tolist(), np.round(msh.bounds[1], 2).tolist()],
                           volume_mm3=round(float(msh.volume), 1), mass_g=round(float(msh.volume) * rho, 2),
                           material=mat, density_g_cm3=round(rho * 1e3, 3),
                           dropped_fragments_mm3=dropped, watertight=bool(msh.is_watertight))
        print(name, out["R" + name[1:]], flush=True)
    # manifest: replace today's four thigh covers by the two shells per leg
    hw_rows, hw_report = post_screws(posts, body)
    man = json.loads(R.VARIANT.read_text())
    keep = [p for p in man["parts"] if p["name"][2:] not in ("thigh_front_hard_cover", "thigh_back_hard_cover", "thigh_shell_front", "thigh_shell_back")
            and not _shell_hardware(p["name"])]
    keep += hw_rows
    for nm, r in out.items():
        keep.append(dict(name=nm, owning_link=f"{nm[0]}_roll_link", role="body_shell", mesh=r["mesh"], mesh_sha256=r["mesh_sha256"],
                         mesh_units="mm", bounds_mm=r["bounds_mm"], mass_kg=round(r["mass_g"] / 1000, 5), color=list(CFG["SHELL_COLOR"]),
                         material=f"{r['material']} hard-shell cover (process.material of the part's print setting)",
                         mass_basis=f"closed mesh volume x {r['density_g_cm3']:g} g/cm3 ({r['material']}, checks/data/materials.json)",
                         roll_flip="blue thigh shell (thigh_shell.py)"))
    man["parts"] = keep
    man["roll_flip"]["thigh_shell"] = dict(replaces=list(TODAY) + ["L" + n[1:] for n in TODAY], source=str(Path(__file__).relative_to(R.ROOT)),
                                           gap_mm=GAP, wall_mm=WALL, roll_range_deg=list(ROLL_RANGE), slot_clearance_mm=CLEAR)
    R.VARIANT.write_text(json.dumps(man, indent=1) + "\n")
    R.merge("thigh_shell_build", dict(parts=out, seconds=round(time.time() - t0, 1), post_screws=hw_report,
                                     edges=edge_info,
                                     surface=dict(spline_z=SURF_Z, control_values={k: dict(z=list(SURF[k][0]), value=list(SURF[k][1])) for k in RING},
                                                  shape_parameters=sum(len(SURF[k][1]) for k in RING)),
                                     settings=dict(gap_mm=GAP, wall_mm=WALL, bottom_z_mm=Z0, station_window_mm=WINDOW,
                                                   top_z_mm=TOP_Z, roll_range_deg=ROLL_RANGE, slot_clearance_mm=CLEAR)))


# ------------------------------------------------------------------------------------------------ shell screws
# The shell halves are bolted to the four Stage 4 posts (RF_POSTS / RF_POSTS_R): an ISO 7380-1 M3 button head screw in a round
# pocket under the skin, its head on the end of a plain shop steel sleeve (4.5 / 3.1, owner M-stwfam and decision 2026-12-04:
# no machined sleeves) pressed into the boss from the post tip, so the clamp is head -> sleeve -> post tip wall -> nut and the
# printed boss is not crushed; into the ISO 4032 M3 nut in the post's captive-nut pocket. The head top stays HEAD_BELOW_SKIN
# under the skin over its whole disc; the sleeve is the longest shop length that leaves the head there (post_fit), and the
# screw the shortest standard length whose thread runs through the whole nut with its tip POST_TIP_MIN short of the post
# bore's bottom. stack = head seat (the sleeve's outer end) to the nut's near face, reference = nut height.
# Hardware set (T-nbjes7): the sleeves are set tubes (the longest set length under the head's place), the screws set lengths;
# the back posts hold a brass M3 x 4 heat-set insert flush with the tip instead of a tip wall and nut
# (build_upper_hip_connectors.bom.yaml RF_POST_INSERT_REAR): head -> sleeve -> insert, the M3x6 3.5 mm into the insert.
SLEEVE_R, SLEEVE_BORE_R = CFG["SLEEVE_R"], CFG["SLEEVE_BORE_R"]
BOSS_R = CFG["BOSS_R"]
FALL_RIBS, FALL_RIB_T, FALL_RIB_FOOT = CFG["FALL_RIBS"], CFG["FALL_RIB_T"], CFG["FALL_RIB_FOOT"]
BOSS_FILLET_R, BOSS_FILLET_SINK = CFG["BOSS_FILLET_R"], 0.8   # mm: round at the front boss roots; depth its foot is sunk into the wall
SPLIT_Y = CFG["SPLIT_Y"]             # front half y < SPLIT_Y[0], back half y > SPLIT_Y[1]
BOSS_WEB_GAP, BOSS_WEB_H = 1.5, 8.0  # mm: boss-to-wall gap that gets a web, web height
BOSS_SEAT_RECESS = CFG["BOSS_SEAT_RECESS"]
                                  # steel seats on the post: the boss end is a ceiling printed on support (up -y / +y), too rough
                                  # to locate the shell (overhang check: 113 mm2 of supported face on the posts)
POST_TIP_MIN, POST_RECESS_MAX, POST_CBORE_CLEAR = CFG["POST_TIP_MIN"], CFG["POST_RECESS_MAX"], CFG["POST_CBORE_CLEAR"]
HEAD_BELOW_SKIN = CFG["HEAD_BELOW_SKIN"]
                                  # not stand proud; the skin slopes over the dia 6.72 head disc by up to 2.5 mm, so a head flush
                                  # at the axis stood 1.51 / 0.78 mm proud at front_2 / back_2)
CB_SEAT_CHAMFER = CFG["CB_SEAT_CHAMFER"]
                                  # seat meets the sloping skin with an even lip instead of a 0.3 mm knife edge on its shallow side
HEAD_DISC_R = [0.0, 1.2, 2.3, 3.1]  # radii (mm) the skin is sampled at over the head pocket (dk/2 2.85 + POST_CBORE_CLEAR)
CS_HEAD, NUT_STD, THREAD = CFG["CS_HEAD"], CFG["NUT_STD"], CFG["THREAD"]


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): set tubes, screw lengths, the M2 / M3 inserts
SET_LENGTHS = HS.load()["screws"]["lengths_mm"]


def set_tube(thread, span, od=None):
    """The set tube for a span (HS.tube) as the dict the shop sleeves gave (screw, od, id, length, pieces, recess, span); od is
    the set's (an M2 3.0 / 4.0 bore becomes 3.5)."""
    t = HS.tube(thread, span)
    return dict(screw=thread, od=t["od"], id=t["id"], length=t["length"], pieces=t["pieces"], recess=t["recess"], span=t["span"])

def _hw():
    sys.path.insert(0, str(R.ROOT / "robot/body/fastening"))
    import screw_plan as SP
    st = SP.standards()
    return SP, st, st["head_types"][CS_HEAD][THREAD], st["nut_standards"][NUT_STD][THREAD]


def shell_posts(th, zs, ro):
    """The four post sites (right leg): post axis (x, z), tip y (shell boss / nut face), side sg (-1 front, +1 back), skin y
    at the axis, the shell half and the legacy screw name stem."""
    out = []
    for half, sg, posts in (("front", -1.0, B.RF_POSTS), ("back", 1.0, B.RF_POSTS_R)):
        for i, ((x, z), tip, _nut) in enumerate(posts):
            stem = f"Thigh_carrier_shell_thigh_front_{i + 1}" if half == "front" else f"Thigh_rear_carrier_shell_thigh_back_{i + 1}"
            insert = half == "back" and B.RF_POST_INSERT_REAR
            out.append(dict(half=half, i=i + 1, stem=stem, x=x, z=z, tip_y=tip, sg=sg, skin_y=_outer_y(th, zs, ro, x, z, sg),
                            nut_face_y=None if insert else B.rf_post_nut_face(tip, _nut), insert=insert,
                            skin_y_over_head=[_outer_y(th, zs, ro, x + r * np.cos(a), z + r * np.sin(a), sg)
                                              for r in HEAD_DISC_R for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)],
                            skin_normal=_skin_normal_at(th, zs, ro, x, z, sg)))
    return out


def _skin_normal_at(th, zz, Ro, x, z, sg, h=2.0):
    """Outward unit normal of the outer skin at (x, z) on the front / back side (central differences of _outer_y)."""
    dydx = (_outer_y(th, zz, Ro, x + h, z, sg) - _outer_y(th, zz, Ro, x - h, z, sg)) / (2 * h)
    dydz = (_outer_y(th, zz, Ro, x, z + h, sg) - _outer_y(th, zz, Ro, x, z - h, sg)) / (2 * h)
    n = np.array([-dydx, 1.0, -dydz]) * sg          # surface y = f(x, z): normal (-fx, 1, -fz), outward along sg
    return (n / np.linalg.norm(n)).tolist()


def head_seat_cutters(x, y_out, z, sg, y_seat, normal=None):
    """The head pocket: a counterbore of the head's radius + POST_CBORE_CLEAR from the head seat y_seat (the sleeve's outer end)
    out through the skin point (x, y_out, z), its mouth chamfered CB_SEAT_CHAMFER at 45 deg on a cone about the local skin
    normal (the skin slopes across the counterbore: an axial chamfer would be 0 on one side and eat through the wall on the other)."""
    import trimesh
    r = _hw()[2]["dk"] / 2.0 + POST_CBORE_CLEAR
    out = [trimesh.creation.cylinder(r, 12.0, sections=64, transform=_ty(x, y_seat + sg * 6.0, z))]
    n = np.asarray(normal if normal is not None else [0.0, sg, 0.0], float); n /= np.linalg.norm(n)
    rs = r / abs(float(n[1])) + CB_SEAT_CHAMFER           # cone radius in the skin plane: the counterbore's ellipse + the chamfer
    big = rs + 6.0
    cone = trimesh.creation.cone(radius=big, height=big, sections=96)
    cone.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], -n))
    cone.apply_translation(np.array([x, y_out, z]) - n * rs + n * big)
    out.append(cone)
    return out


def post_fit(q, s4):
    """Head pocket, sleeve and screw for one post (see the comment above SLEEVE_R). u = coordinate outward (sg * y)."""
    SP, st, head, nut = _hw()
    pt, m, k = st["point_mm"], nut["m"], head["k"]
    tip, sg, nf = q["tip_y"], q["sg"], q["nut_face_y"]
    bottom = _bore_bottom(s4, q["x"], q["z"], tip, sg)
    u_skin = float(min(sg * np.asarray(q["skin_y_over_head"])))           # the skin's lowest point over the head pocket
    span = (u_skin - HEAD_BELOW_SKIN - k) - sg * tip                     # tip -> the highest head seat that keeps the head under
    ss = set_tube(THREAD, span)
    y_seat = tip + sg * ss["length"] * ss["pieces"]
    if q.get("insert"):     # the brass insert flush with the tip: the longest set length whose point stays POST_TIP_MIN off the
        #                     insert hole's bottom (the hole, not the insert, ends the bore)
        ins_len = HS.load()["inserts"]["sizes"][THREAD]["length_mm"]
        stack, free = abs(y_seat - tip), abs(bottom - tip)
        fits = [L for L in SET_LENGTHS[THREAD] if stack + free - L >= POST_TIP_MIN - 1e-6]
        L = max(fits)
        return dict(length_mm=float(L), y_seat=round(y_seat, 3), y_head_top=round(y_seat + sg * k, 3), sleeve=ss,
                    head_below_skin_min_mm=round(u_skin - sg * (y_seat + sg * k), 3), stack_mm=round(stack, 3),
                    free_mm=round(free, 3), bore_bottom_y=round(bottom, 3), nut_face_y=None, insert_len_mm=ins_len,
                    tip_wall_mm=0.0, fits=bool(L - pt - stack >= ins_len - 1e-6))
    stack, free = abs(y_seat - nf), abs(bottom - nf)
    fits = [L for L in SET_LENGTHS[THREAD] if L - pt >= stack + m - 1e-6 and stack + free - L >= POST_TIP_MIN - 1e-6]
    if not fits:
        # A shorter set tube can move the head in far enough to use the next set screw length.
        for length in sorted(HS.load()["tubes"]["lengths_mm"], reverse=True):
            if length >= ss["length"] * ss["pieces"] or u_skin - (sg * tip + length + k) > POST_RECESS_MAX:
                continue
            candidate_stack = abs(tip - nf) + length
            fits = [L for L in SET_LENGTHS[THREAD] if L - pt >= candidate_stack + m - 1e-6
                    and candidate_stack + free - L >= POST_TIP_MIN - 1e-6]
            if fits:
                ss = set_tube(THREAD, length)
                ss.update(span=round(span, 3), recess=round(span - length, 3))
                y_seat, stack = tip + sg * length, candidate_stack
                break
    L = min(fits) if fits else SP.choose_length(stack, free - pt, nut["reference_engagement_mm"], SET_LENGTHS[THREAD], pt)["length_mm"]
    return dict(length_mm=float(L), y_seat=round(y_seat, 3), y_head_top=round(y_seat + sg * k, 3), sleeve=ss,
                head_below_skin_min_mm=round(u_skin - sg * (y_seat + sg * k), 3), stack_mm=round(stack, 3),
                free_mm=round(free, 3), bore_bottom_y=round(bottom, 3), nut_face_y=round(nf, 3),
                tip_wall_mm=round(abs(nf - tip), 3), fits=bool(fits))


def _shell_hardware(name):
    n = name[2:]
    return (n.startswith("Thigh_carrier_shell_thigh_front_") or n.startswith("Thigh_rear_carrier_shell_thigh_back_")
            or n in ("thigh_shell_front_steel_sleeves", "thigh_shell_back_steel_sleeves"))


def _bore_bottom(s4, x, z, tip, sg):
    """y of the first Stage 4 material on the post axis beyond the tip (inward): the bottom of the post's screw bore."""
    loc, _, _ = s4.ray.intersects_location([[x, tip + sg * 0.3, z]], [[0.0, -sg, 0.0]])
    ys = loc[:, 1][(loc[:, 1] - tip) * -sg > 0.3]
    return float(ys[np.argmin(np.abs(ys - tip))])


def post_screws(posts, body):
    """Screw, nut and sleeve proxies of both legs for the four posts per leg, and their measurements."""
    import manifold3d as M
    import trimesh
    SP, st, head, nut = _hw()
    pt = st["point_mm"]
    s4 = body.mesh("R_thigh_roll_flip")
    rows, rep, sleeves = [], [], {"front": [], "back": []}
    for q in posts:
        x, z, tip, sg, y_out = q["x"], q["z"], q["tip_y"], q["sg"], q["skin_y"]
        fit = q.get("fit") or post_fit(q, s4)
        nf, free, L, y_seat = fit["nut_face_y"], fit["free_mm"], fit["length_mm"], fit["y_seat"]
        y_head = fit["y_head_top"]
        ins = q.get("insert")
        if ins:              # into the brass insert flush with the post tip: its face is the opening, its length the reference
            nf = tip
        dist = abs(y_seat - nf)                                      # head seat (sleeve end) -> nut near face / insert face
        ref = fit["insert_len_mm"] if ins else nut["reference_engagement_mm"]
        pick = SP.choose_length(dist, free if ins else free - pt, ref, [L], pt)
        eng = pick["engagement_mm"]
        plan = dict(thread=THREAD, head_dia_mm=head["dk"], head_height_mm=head["k"], length_mm=L, point_mm=pt, countersunk=False,
                    axis_out=np.array([0.0, sg, 0.0]), opening=np.array([x, nf, z]), stack_mm=dist)
        sm = SP.screw_mesh(plan)
        nc = nf - sg * nut["m"] / 2                                  # nut against the tip wall (pull-off direction)
        nm = trimesh.creation.cylinder(nut["s"] / np.sqrt(3.0), nut["m"], sections=6, transform=_ty(x, nc, z))
        nm = kit.tm(kit.mf(nm) - kit.mf(trimesh.creation.cylinder(1.25, nut["m"] + 2.0, sections=32, transform=_ty(x, nc, z))))
        sl_len = abs(y_seat - tip)                                   # shop sleeve: post tip -> head seat
        tube = trimesh.creation.cylinder(SLEEVE_R, sl_len, sections=48, transform=_ty(x, tip + sg * sl_len / 2, z))
        bore = trimesh.creation.cylinder(SLEEVE_BORE_R, sl_len + 2.0, sections=48, transform=_ty(x, tip + sg * sl_len / 2, z))
        sl = kit.mf(tube) - kit.mf(bore)
        sleeves[q["half"]].append(sl)
        over = np.array(q["skin_y_over_head"]) - y_head
        if ins:
            r = dict(site=q["stem"], post_xz_mm=[x, z], half=q["half"], head_standard=CS_HEAD, length_mm=L,
                     head_below_skin_min_mm=fit["head_below_skin_min_mm"], sleeve=fit["sleeve"], fills_insert=fit["fits"],
                     insert=f"brass M3 x {fit['insert_len_mm']:g} heat-set insert flush with the post tip (y {tip})",
                     head_seat_to_insert_mm=round(dist, 3), insert_face_to_hole_bottom_mm=round(free, 3),
                     thread_in_insert_mm=round(min(max(eng, 0.0), fit["insert_len_mm"]), 3), insert_len_mm=fit["insert_len_mm"],
                     tip_to_hole_bottom_mm=round(dist + free - L, 3), shortfall_mm=pick["shortfall_mm"], overrun_mm=pick["overrun_mm"],
                     skin_vs_head_top_over_head_disc_mm=[round(float((-sg * over).min()), 2), round(float((-sg * over).max()), 2)],
                     sleeve_len_mm=round(sl_len, 3))
        else:
            r = dict(site=q["stem"], post_xz_mm=[x, z], half=q["half"], head_standard=CS_HEAD, length_mm=L,
                     head_below_skin_min_mm=fit["head_below_skin_min_mm"], sleeve=fit["sleeve"], fits_full_nut_and_tip_margin=fit["fits"],
                     post_tip_wall_mm=fit["tip_wall_mm"], nut_face_y_mm=nf,
                     head_seat_to_nut_mm=round(dist, 3), nut_to_bore_bottom_mm=round(free, 3),
                     thread_in_nut_mm=round(min(max(eng, 0.0), nut["m"]), 3), nut_height_mm=nut["m"],
                     thread_past_nut_mm=round(eng - nut["m"], 3), tip_to_bore_bottom_mm=round(dist + free - L, 3),
                     shortfall_mm=pick["shortfall_mm"], overrun_mm=pick["overrun_mm"],
                     skin_vs_head_top_over_head_disc_mm=[round(float((-sg * over).min()), 2), round(float((-sg * over).max()), 2)],
                     sleeve_len_mm=round(sl_len, 3))
        rep.append(r)
        lbl = f"M3x{L:g}"
        for side in ("R", "L"):
            mir = (lambda m: kit.mirror_x(m)) if side == "L" else (lambda m: m)
            sn = f"{side}_{q['stem']}_{lbl}_button"
            ms = mir(sm)
            rows.append(dict(name=sn, physical_part_id=sn, bom_group=f"{side}_thigh_shell_{lbl}_button", owning_link=f"{side}_roll_link",
                             role="fastener_proxy", **R.save_npz(sn, ms), volume_mm3=round(float(ms.volume), 3),
                             mass_kg=round(float(ms.volume) * STEEL / 1000.0, 7),
                             material=f"{CS_HEAD} {lbl} (hex socket button head, in a pocket under the shell skin, on the set tube's end) into the "
                                      + ("brass M3 heat-set insert" if ins else f"{NUT_STD} M3 nut") + " in the "
                                      f"Stage 4 post; head dk {head['dk']} (theoretical) x k {head['k']}, shank dia 3, {pt} mm point (envelope)",
                             color=list(CFG["SCREW_COLOR"]), display_group="mechanism", display_groups=["mechanism"],
                             overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                             inspection_reference=False, mass_basis=STEEL_BASIS,
                             roll_flip="generated from the shell's head pocket and the post's " + ("insert" if ins else "nut") + " by thigh_shell.py post_screws",
                             screw_plan=dict(hole_id=f"{q['stem']}: " + ("insert" if ins else "nut") + " in the Stage 4 post", thread_label="M3",
                                             head_standard=CS_HEAD, length_mm=L, stack_mm=round(dist, 3), engagement_mm=round(eng, 3),
                                             reference_engagement_mm=ref, hole_depth_mm=round(free, 3),
                                             tip_margin_mm=round(dist + free - L, 3), shortfall_mm=pick["shortfall_mm"],
                                             overrun_mm=pick["overrun_mm"], stack_change_to_fit_mm=pick["stack_change_to_fit_mm"])))
            if ins:
                continue
            nn = f"{side}_{q['stem']}_nut"
            mn = mir(nm)
            rows.append(dict(name=nn, physical_part_id=nn, bom_group=f"{side}_thigh_shell_nut_M3", owning_link=f"{side}_roll_link",
                             role="fastener_proxy", **R.save_npz(nn, mn), volume_mm3=round(float(mn.volume), 3),
                             mass_kg=round(float(mn.volume) * STEEL / 1000.0, 7),
                             material=f"{NUT_STD} M3 hex nut (s {nut['s']}, m {nut['m']}) in the Stage 4 post's captive-nut pocket, against its tip wall",
                             color=list(CFG["NUT_COLOR"]), display_group="mechanism", display_groups=["mechanism"],
                             overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                             inspection_reference=False, mass_basis=STEEL_BASIS,
                             roll_flip="generated at the post by thigh_shell.py post_screws"))
    for half in ("front", "back"):
        sm = kit.tm(M.Manifold.batch_boolean(sleeves[half], M.OpType.Add))
        for side in ("R", "L"):
            nm_ = f"{side}_thigh_shell_{half}_steel_sleeves"
            ms = kit.mirror_x(sm) if side == "L" else sm
            rows.append(dict(name=nm_, owning_link=f"{side}_roll_link", role="compression_limit_sleeves", **R.save_npz(nm_, ms),
                             volume_mm3=round(float(ms.volume), 3), mass_kg=round(float(ms.volume) * STEEL / 1000.0, 6),
                             color=list(CFG["SLEEVE_COLOR"]), mass_basis="304 SS sleeves, " + STEEL_BASIS,
                             material=f"304 stainless shop sleeves dia {2 * SLEEVE_R:g} / {2 * SLEEVE_BORE_R:g} (shop lengths, M-stwfam), pressed into the "
                                      "shell boss from the post tip; the button head bears on the outer end",
                             roll_flip="generated at the posts by thigh_shell.py post_screws"))
    return rows, rep


def _outer_y(th, zz, Ro, x, z, sg):
    """y of the outer skin at (x, z) on the front (sg -1) or back (sg +1) side."""
    k = int(np.argmin(abs(zz - z))); X = CENTRE[0] + Ro[k] * np.cos(th); Y = CENTRE[1] + Ro[k] * np.sin(th)
    side = (Y - CENTRE[1]) * sg > 0
    o = np.argsort(X[side])
    return float(np.interp(x, X[side][o], Y[side][o]))


def _ty(x, y, z):
    T = np.eye(4); T[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; T[:3, 3] = [x, y, z]   # cylinder axis z -> y
    return T


def _outer_hull(th, zz, Ro):
    """Closed outer solid of the shell (bosses are trimmed to it)."""
    pts = [np.c_[CENTRE[0] + Ro[k] * np.cos(th), CENTRE[1] + Ro[k] * np.sin(th), np.full(len(th), zz[k])] for k in range(len(zz))]
    return _loft_solid(pts)


def _loft_solid(rings):
    import trimesh
    V = np.vstack(rings); n = len(rings[0]); m = len(rings); F = []
    for k in range(m - 1):
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            F += [[a, b, b + n], [a, b + n, a + n]]
    c0 = len(V); c1 = c0 + 1
    V = np.vstack([V, rings[0].mean(0), rings[-1].mean(0)])
    for j in range(n):
        F += [[c0, (j + 1) % n, j], [c1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n]]
    t = trimesh.Trimesh(V, np.array(F), process=True)
    if t.volume < 0:
        t.invert()
    return t


# ------------------------------------------------------------------------------------------------ shin back cover
# Owner 2026-11-18 (knee to 110 deg with the back of the thigh covered): the lower leg's back hard cover gives way instead;
# its top-back edge became one plane along the knee axis, z = c + q y (shin frame), set by everything fixed to the thigh
# that reaches behind the knee (this shell included) swept over 0..110 (c 147.0, q -2.9: z 61.8 at the cover's back).
# Owner 2026-11-23 (knee range 0..95, shells nearly touching at 95, the leg one continuous shell): the plane now runs
# through the knee axis at COVER_CUT_DEG, just under the cover's two old M3 holes (counterbores down to z 98.8 at its back
# face; at -49 deg 0.2-0.6 mm slivers of them stayed): z 94.8 at the back face, the side ears' tips (117.8) shaved 1.0. Its top-back edge is radial, so the thigh shell's
# knee edge, fitted to it turned to 95 deg, closes on it as one even seam. The thigh hardware (knee motor, Stage 4
# bracket, its knee screws; THIGH_SIDE) swept over KNEE_RANGE stays clear of the source cover by more than CLEAR (none of
# it reaches the cover over 0..95); were it closer, the plane would be lowered to keep CLEAR along its normal. The shell is
# no longer part of the cut: it is fitted to the cover (knee_edge), not the cover to it.
COVER_CUT_DEG = CFG["COVER_CUT_DEG"]
SHIN_COVER = 'R_shin_back_hard_cover'  # construction (names): the cover this script trims
THIGH_SIDE = ('R_knee_ST3025_case', 'R_thigh_roll_flip', 'R_knee_ST3025_PA2x8_0', 'R_knee_ST3025_PA2x8_1', 'R_knee_ST3025_PA2x8_lat0', 'R_knee_ST3025_PA2x8_lat1')  # construction (names): thigh hardware the cut plane must clear

# Owner 2026-11-18 ("move the mounting points elsewhere"): the cut takes the cover's two M3 screws (z 102, into nuts in the
# frame's back plate). New mounts: the cover's side wings sit ~6 mm outboard of the shin frame's side walls, which are
# solid 7 mm (medial) / 9 mm (lateral) at y 9.8..14.3, z 73..91, right behind the ankle motor. Per side two M2 button-head
# screws along x (PA2x8 self-tapping before the hardware set), head recessed in a counterbore on the cover's outer skin,
# through a boss that bridges the gap, into a brass M2 x 3 heat-set insert in the frame wall. Clear of the ankle-motor screw hole
# at (y 10.9, z 84.7, lateral) and (y 10, z 89), and of the ankle coupler (x 24.8 .. 79.8, below z 71.5). (y, z) right leg, shin frame.
MOUNT_YZ = CFG["MOUNT_YZ"]
BOSS_D, HOLE_D, CB_D, CB_DEPTH = CFG["BOSS_D"], CFG["HOLE_D"], CFG["CB_D"], CFG["CB_DEPTH"]
INSERT_HOLE_D, TIP_BORE_D, BOSS_GAP = CFG["INSERT_HOLE_D"], CFG["TIP_BORE_D"], CFG["BOSS_GAP"]
INSERT_BED_CHAMFER = CFG["INSERT_BED_CHAMFER"]
                                                       # on the frame wall (was 0.2 short: an open clamp gap under the head)
# hardware set (T-nbjes7, owner: thread-forming PA2 screws become M2 screws into the M2 x 3 heat-set insert): a brass insert
# flush with the frame's side wall face (hole INSERT_HOLE_D, the insert's length + INSERT_HOLE_EXTRA deep), the screw's tip in
# a TIP_BORE_D bore beyond it, POST_TIP_MIN short of its bottom; the screw the shortest set M2 length whose thread fills the insert
INSERT_LEN = HS.load()["inserts"]["sizes"]["M2"]["length_mm"]      # 3.0
INSERT_HOLE_EXTRA = 0.3       # construction: the insert hole past the insert (melt)
M2_MINOR_D = 1.567            # ISO 724 M2 minor diameter: the insert's modelled bore (robot/body/neck-head/head_carrier_posts.json)
BOSS_BACK = CFG["BOSS_BACK"]
BOSS_END_Y = 18.0  # construction: above this y the boss end is bevelled back to the wing (the frame wall face ends at y 17.5)
BOSS_END_BEVEL_DEG = 67.5  # construction: that bevel's turn (its face runs 90 - this from the end face's +y direction)
# Flat land for the sleeve press (owner 2026-11-23): the press check's spacer block bears on the exit plane over a dia 10
# annulus (press_lib ANVIL_D) about each sleeve exit, but the dia 6.5 boss end gave it 68.9 % (recess 20.8 % beyond the boss
# outline, open 10.3 % past the wings' front edge). The boss end grows to LAND_D about each exit, as part of the boss hull
# (no step, no crevice to the wing), its end in the plane of the sleeve exit on the frame wall; it runs down to the print bed
# (the wings' front edges, up +y), where its edge on the frame wall is chamfered LAND_BED_CHAMFER (elephant foot); it stays
# LAND_RUN_CLEAR outside the ankle coupler's top arc (radius about the ankle pitch axis) where the coupler's x span comes
# within LAND_RUN_CLEAR of the land's (medial: the coupler stands 0.32 mm proud of the frame wall face; lateral it is 0.65 mm
# short of it: untrimmed, the lateral land ran 0.73 mm from the coupler, against 1.68 mm before the land).
LAND_D = CFG["LAND_D"]
LAND_BED_CHAMFER = CFG["LAND_BED_CHAMFER"]
LAND_RUN_CLEAR = CFG["LAND_RUN_CLEAR"]
COUPLER, ANKLE_PITCH = 'R_ankle_coupler_combined', 'R_ankle_pitch'  # construction (names): the land clears this part about this joint
CB_CHAMFER_SINK = 0.9  # construction: the counterbore's entry chamfer starts this far under the deepest rim point (+y side)
CB_CHAMFER_LEN = 4.0  # construction: length along the axis of the oblique chamfer cone (outward, past the skin)
SLV_D, SLV_BORE_D = CFG["SLV_D"], CFG["SLV_BORE_D"]
FRAME = 'R_shin_combined'  # construction (names): the shin frame the cover mounts to


def _cyl_x(x0, x1, y, z, d):
    import manifold3d as M
    a, b = min(x0, x1), max(x0, x1)
    return M.Manifold.cylinder(b - a, d / 2, d / 2, 64).rotate([0.0, 90.0, 0.0]).translate([a, y, z])


def _hits_x(m, y, z, x0):
    """x of every surface crossing of the line (y, z) || x, sorted from the x0 side inward."""
    loc, _, _ = m.ray.intersects_location([[x0, y, z]], [[1.0 if x0 < 50 else -1.0, 0, 0]])
    return sorted(loc[:, 0], key=lambda v: abs(v - x0))


SINK = 0.4  # construction: the boss starts this far under the cover's outer skin (wall 1.25 along x at least)


def _skin_heightfield(cov, y, z, x0, d, rad, end, n=17):
    """Closed solid outboard of the cover's outer skin (shifted SINK inward) over a square of half-side rad about (y, z):
    subtracting it from a boss cylinder lets the boss start just under the slanted skin. Returns it and the outermost x."""
    import trimesh
    g = np.linspace(-rad, rad, n)
    def ox(a, b):
        h = _hits_x(cov, y + a, z + b, x0)
        return h[0] + d * SINK if h else np.nan
    X = np.array([[ox(a, b) for b in g] for a in g])
    if np.isnan(X).any():                 # beyond the wing's front edge (y 8.3): carry the nearest skin value out
        from scipy.ndimage import distance_transform_edt
        ii = distance_transform_edt(np.isnan(X), return_distances=False, return_indices=True)
        X = X[tuple(ii)]
    far = X.min() - 6.0 if d > 0 else X.max() + 6.0
    V, F = [], []
    idx = lambda i, j, k: k * n * n + i * n + j  # noqa: E731
    for k, xx in enumerate((X, np.full_like(X, far))):
        for i, a in enumerate(g):
            for j, b in enumerate(g):
                V.append([xx[i, j], y + a, z + b])
    for k in (0, 1):
        for i in range(n - 1):
            for j in range(n - 1):
                a_, b_, c_, e_ = idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k)
                F += [[a_, b_, c_], [a_, c_, e_]] if k == 0 else [[a_, c_, b_], [a_, e_, c_]]
    rim = [(i, 0) for i in range(n - 1)] + [(n - 1, j) for j in range(n - 1)] + [(i, n - 1) for i in range(n - 1, 0, -1)] + \
          [(0, j) for j in range(n - 1, 0, -1)]
    for t in range(len(rim)):
        (i0, j0), (i1, j1) = rim[t], rim[(t + 1) % len(rim)]
        F += [[idx(i0, j0, 0), idx(i1, j1, 1), idx(i1, j1, 0)], [idx(i0, j0, 0), idx(i0, j0, 1), idx(i1, j1, 1)]]
    tm = trimesh.Trimesh(np.array(V), np.array(F), process=True)
    trimesh.repair.fix_normals(tm)
    assert tm.is_watertight and tm.volume > 0, "skin heightfield not closed"
    xs = X.min() if d > 0 else X.max()
    return kit.mf(tm), xs


def cover_mounts(cov, c, q, body):
    """Bosses, sleeve bores and counterbores on the cut cover (right leg); returns the cover, the mount sites and the
    sleeve solids. Per side the two bosses are one stadium (two discs 6.5 apart in z touched tangentially: a non-manifold
    seam and a 0.004 mm slit); its end face seats on the frame's flat side wall (no clamp gap)."""
    import manifold3d as M
    import trimesh
    fr = body.mesh(FRAME)
    sites, sleeves = [], []
    m = kit.mf(cov)
    y_bed = float(cov.bounds[0][1]) + BED_LAND           # print_trims' bed land (up +y): the land runs to just under it
    cp, aj = body.mesh(COUPLER), body.joints[ANKLE_PITCH]
    a_o = np.asarray(aj["origin_world_mm"], float)
    assert abs(abs(aj["axis_world_neutral"][0]) - 1.0) < 1e-6, "ankle pitch axis not along x"
    V = cp.vertices
    rad = np.hypot(V[:, 1] - a_o[1], V[:, 2] - a_o[2])
    ang = np.degrees(np.arctan2(V[:, 1] - a_o[1], V[:, 2] - a_o[2]))   # from +z toward +y
    lo, hi = aj["range_deg"]
    for side, x0 in (("medial", 0.0), ("lateral", 120.0)):
        d = 1.0 if x0 < 50 else -1.0                          # screw direction, from the cover skin into the frame
        ss = []
        for y, z in MOUNT_YZ:
            assert z < c + q * (y + BOSS_D), "mount above the cut"
            face = _hits_x(fr, y, z + 2.5, x0)                 # beside the pilot hole (the frame may already be drilled)
            ff, fin = face[0], face[1]
            end = ff - d * BOSS_GAP
            # the side wing is slanted (~20 deg about z): the boss starts SINK under the outer skin, following it
            hf, xs = _skin_heightfield(cov, y, z, x0, d, BOSS_D / 2 + BOSS_BACK + 0.5, end)
            ss.append(dict(y=y, z=z, ff=ff, fin=fin, end=end, hf=hf, xs=xs))
        xs0 = min(s_["xs"] for s_ in ss) if d > 0 else max(s_["xs"] for s_ in ss)
        end = ss[0]["end"]
        # convex hull of the two boss cylinders (a box between them met their sides tangentially: non-manifold edges), run
        # BOSS_BACK toward +y into the wing where it curves round to the back (its flat side met the wing's inner skin at 45
        # deg: a V-crevice that read as a 0.02-0.4 mm gap)
        old = [_cyl_x(xs0 - d * 3.0, end, s_["y"] + dy, s_["z"], BOSS_D) for s_ in ss for dy in (0.0, BOSS_BACK)]
        boss = M.Manifold.batch_hull(old + [_cyl_x(xs0 - d * 3.0, end, s_["y"], s_["z"], LAND_D) for s_ in ss])
        xa, xb = sorted((xs0 - d * 3.0, end))
        boss = boss ^ kit.mf(trimesh.creation.box(bounds=[[xa - 1.0, y_bed - 0.5 * BED_LAND, 0.0], [xb + 1.0, 60.0, 200.0]]))
        # land edge on the frame wall at the bed: 45 deg chamfer
        zl = [min(s_["z"] for s_ in ss) - LAND_D, max(s_["z"] for s_ in ss) + LAND_D]
        c_ = LAND_BED_CHAMFER + 0.5 * BED_LAND
        boss = boss - kit.mf(trimesh.convex.convex_hull(np.array(
            [[end + d * 1.0, y_bed - 1.0, zz] for zz in zl] + [[end - d * (c_ + 1.0), y_bed - 1.0, zz] for zz in zl]
            + [[end + d * 1.0, y_bed + c_ + 1.0, zz] for zz in zl])))
        # the ankle coupler's top arc (its vertices that turn into the land's angular sector over the ankle range), where its x
        # span reaches into the land: the land stays LAND_RUN_CLEAR outside it (the dia 6.5 boss as before)
        cx0, cx1 = float(cp.bounds[0][0]), float(cp.bounds[1][0])
        coupler_keep = None
        if cx0 < xb + LAND_RUN_CLEAR and cx1 > xa - LAND_RUN_CLEAR:
            sa = [float(np.degrees(np.arctan2(s_["y"] - a_o[1], s_["z"] - a_o[2]))) for s_ in ss]
            sel = (ang > min(sa) - 30.0 - hi) & (ang < max(sa) + 30.0 - lo) & (V[:, 0] > xa - 1.0) & (V[:, 0] < xb + 1.0)
            coupler_keep = float(rad[sel].max()) + LAND_RUN_CLEAR
            keep = M.Manifold.cylinder(xb - xa + 2.0, coupler_keep, coupler_keep, 192).rotate([0.0, 90.0, 0.0]).translate([xa - 1.0, a_o[1], a_o[2]])
            boss = (boss - keep) + M.Manifold.batch_hull(old)
        for s_ in ss:
            boss = boss - s_["hf"]
        # the end face met the wing's inner skin (curving back at ~45 deg) in a 45 deg V that read as a 0.02 mm gap and a
        # 0.01-0.04 mm wall: above BOSS_END_Y the end is bevelled back toward the skin. A 45 deg bevel met the skin square
        # (an 85 deg V, read as a 0.26-0.61 mm gap on the checks' decimated mesh); the bevel 22.5 deg off the end face meets
        # it at about 110 deg
        zb = [min(s_["z"] for s_ in ss) - BOSS_D, max(s_["z"] for s_ in ss) + BOSS_D]
        bev = M.Manifold.cube([30.0, 30.0, zb[1] - zb[0]]).translate([-15.0, 0.0, zb[0]]).rotate([0.0, 0.0, -BOSS_END_BEVEL_DEG * d])
        boss = boss - bev.translate([end, BOSS_END_Y, 0.0])
        # seated on the frame's side wall as it is (its face is not one plane at x `end`: a 0.13 mm3 overlap)
        boss = boss - kit.mf(fr)
        m = m + boss
        for s_ in ss:
            y, z, ff, fin, end, xs = s_["y"], s_["z"], s_["ff"], s_["fin"], s_["end"], s_["xs"]
            wall = [d * (h[1] - h[0]) for h in (_hits_x(cov, y + r * np.cos(a), z + r * np.sin(a), x0)       # rays past the
                                                for r in (0.0, BOSS_D / 2) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False))
                    if len(h) >= 2]                                                                       # wing's front edge miss it
            o_head = [_hits_x(cov, y + r * np.cos(a), z + r * np.sin(a), x0)[0]
                      for r in (0.0, CB_D / 2) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
            xo = _hits_x(cov, y, z, x0)[0]
            # head seat: wholly under the skin; the set tube that fits from the boss end (its clamped end, on the frame wall), the
            # head that much deeper in its counterbore; the screw the shortest set M2 length whose thread fills the insert
            SP_, st_ = _hw()[:2]
            hk, pt_ = st_["head_types"][CS_HEAD]["M2"]["k"], st_["point_mm"]
            head_top = max(o_head, key=lambda v: d * v) + d * 0.2
            seat = head_top + d * hk                           # head bearing face = the sleeve's outer end
            sv = set_tube("M2", abs(end - seat))
            seat = end + (seat - end) * sv["length"] * sv["pieces"] / abs(end - seat); head_top = seat - d * hk
            stack = abs(end - seat)
            L_ = float(min(l for l in SET_LENGTHS["M2"] if l - pt_ - stack >= INSERT_LEN - 1e-6))
            tip_depth = L_ - stack                             # the point's end past the frame face
            bore_depth = tip_depth + POST_TIP_MIN
            m = m - _cyl_x(xs - d * 4.0, end + d * 1.0, y, z, HOLE_D)
            m = m - _cyl_x(seat - d * 0.01, end + d * 1.0, y, z, sv["od"])
            m = m - _cyl_x(xs - d * 4.0, seat, y, z, CB_D)
            # entry chamfer from under the deepest rim point (+y, where the wing curves back at up to 45-55 deg): the
            # counterbore's rim on the slanted skin was a 45-60 deg knife edge. An oblique cone (hull of the counterbore
            # circle and a circle CB_CHAMFER_LEN further out, offset toward +y by half that length): 45 deg on the +y side,
            # about 22 deg at +-z and none toward -y, where the rim is 3.7 mm from the wing's front edge (a full cone broke
            # into it in 0.1-0.4 mm slivers). It replaces a 45 deg cone cut off at the plane y = y_site (a step there, and
            # at +-z a cone that reached into the boss's top / bottom corner at the wing's inner skin: 0.5 mm walls)
            xc = max(o_head[len(o_head) // 2:], key=lambda v: d * v) + d * CB_CHAMFER_SINK
            e = CB_CHAMFER_LEN / 2
            m = m - M.Manifold.batch_hull([_cyl_x(xc, xc + d * 0.01, y, z, CB_D),
                                           _cyl_x(xc - d * CB_CHAMFER_LEN, xc - d * (CB_CHAMFER_LEN - 0.01), y + e, z, CB_D + 2 * e)])
            sleeves.append(_cyl_x(seat, end, y, z, sv["od"]) - _cyl_x(seat - d, end + d, y, z, sv["id"]))
            tip = head_top + d * (hk + L_)
            ring_wall = []                                     # solid frame wall around the insert (no other hole there)
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                h = np.array(_hits_x(fr, y + (INSERT_HOLE_D / 2 + 1.0) * np.cos(a), z + (INSERT_HOLE_D / 2 + 1.0) * np.sin(a), x0))
                k = [(d * (h[i] - ff), d * (h[i + 1] - ff)) for i in range(0, len(h) - 1, 2)]
                ring_wall.append(sum(max(0.0, min(b2, bore_depth + 0.5) - max(a2, -0.1)) for a2, b2 in k))
            sites.append(dict(y=y, z=z, side=side, dir=d, cover_outer_x=round(float(xo), 2), land_dia_mm=LAND_D,
                              land_bed_y=round(y_bed, 3), land_coupler_keep_radius_mm=None if coupler_keep is None else round(coupler_keep, 3),
                              skin_slant_across_boss_mm=round(float(np.ptp([_hits_x(cov, y + BOSS_D / 2 * np.cos(a), z + BOSS_D / 2 * np.sin(a), x0)[0]
                                                                        for a in np.linspace(0, 2 * np.pi, 16)])), 2),
                              wall_thickness_along_x_min_mm=round(float(min(wall)), 2),
                              boss_to_x=round(float(end), 2), boss_sunk_under_skin_mm=SINK,
                              counterbore_depth_at_centre_mm=round(float(d * (head_top - xo)) + hk, 2),
                              head_top_x=round(float(head_top), 2), frame_face_x=round(float(ff), 2),
                              sleeve_x=[round(float(seat), 2), round(float(end), 2)], sleeve_len_mm=round(float(abs(end - seat)), 2), sleeve_shop=sv,
                              frame_wall_inner_x=round(float(fin), 2), screw_tip_x=round(float(tip), 2),
                              screw=dict(thread="M2", head_standard=CS_HEAD, length_mm=L_, stack_mm=round(stack, 3), point_mm=pt_,
                                         head_dia_mm=st_["head_types"][CS_HEAD]["M2"]["dk"], head_height_mm=hk),
                              insert=dict(length_mm=INSERT_LEN, hole_d_mm=INSERT_HOLE_D, hole_depth_mm=round(INSERT_LEN + INSERT_HOLE_EXTRA, 2),
                                          tip_bore_d_mm=TIP_BORE_D, tip_bore_depth_mm=round(bore_depth, 2)),
                              thread_engagement_mm=round(float(L_ - pt_ - stack), 2),
                              thread_in_insert_mm=round(float(min(L_ - pt_ - stack, INSERT_LEN)), 2),
                              bore_bottom_to_wall_inner_mm=round(float(d * (fin - ff) - bore_depth), 2),
                              solid_around_insert_min_mm=round(float(min(ring_wall)), 2),
                              screw_tip_to_bore_bottom_mm=round(float(bore_depth - d * (tip - ff)), 2)))
    out = kit.tm(m)
    return trimesh_clean(out), sites, sleeves


def trimesh_clean(m):
    """The largest body only: the source cover carried a 2.7 mm3 piece 4.4 mm off the shell (a loose fragment)."""
    return max(m.split(only_watertight=False), key=lambda p_: abs(p_.volume))


def frame_pilots(man, sites, fronts=()):
    """Pilot holes drilled into the shin frame's STEP (both legs; left = mirror x) and its front lips under the front cover's
    screws (frame_front_lips); manifest rows by name."""
    import trimesh
    from build123d import Location, Solid, Plane, export_step, export_stl, import_step, Compound
    rows, rep = {}, {}
    entry = {p["name"]: p for p in man["parts"]}
    for s, sx in (("R", 1.0), ("L", -1.0)):
        n = s + FRAME[1:]
        p = entry[n]
        src = p.get("pilot_source_step") or p["native_step"]
        off = p.get("pilot_source_offset_mm") or p.get("native_step_offset_mm") or [0.0, 0.0, 0.0]
        sh = import_step(str(R.F.src(src))).moved(Location(tuple(float(v) for v in off)))
        v0 = sh.volume
        # the frame prints up +x on the right, -x on the left: its medial outer face (the outermost insert face, x 24.65 on the right) on the
        # bed (the B-rep's bounding box is no reference: on the left frame it reads 0.4 mm past the face, from B-spline poles)
        faces = [sx * st["frame_face_x"] for st in sites]
        bed_x = min(faces) if sx > 0 else max(faces)
        for st in sites:             # the insert's hole from the wall face, the screw tip's bore beyond it
            d = st["dir"] * sx
            x0 = sx * st["frame_face_x"] - d * 0.5
            ins = st["insert"]
            sh = sh - Solid.make_cylinder(ins["hole_d_mm"] / 2, ins["hole_depth_mm"] + 0.5, Plane(origin=(x0, st["y"], st["z"]), z_dir=(d, 0, 0)))
            sh = sh - Solid.make_cylinder(ins["tip_bore_d_mm"] / 2, ins["tip_bore_depth_mm"] + 0.5, Plane(origin=(x0, st["y"], st["z"]), z_dir=(d, 0, 0)))
            if abs(sx * st["frame_face_x"] - bed_x) < 0.05:     # a mouth in the bed face: chamfered against the first layer's squish
                c, r = INSERT_BED_CHAMFER, ins["hole_d_mm"] / 2
                sh = sh - Solid.make_cone(r + c + 0.5, r, c + 0.5, Plane(origin=(x0, st["y"], st["z"]), z_dir=(d, 0, 0)))
                st.setdefault("bed_chamfer_mm", {})["R" if sx > 0 else "L"] = c
        lips = []
        if fronts:
            sh, lips = frame_front_lips(sh, sx, fronts)
        sh = Compound(children=list(sh.solids())) if hasattr(sh, "solids") else sh
        f = OUT / f"{n}.step"; export_step(sh, str(f))
        fs = OUT / f"{n}.stl"; export_stl(sh, str(fs), tolerance=0.02, angular_tolerance=0.2)
        tm = trimesh.load(fs)
        bb = sh.bounding_box()
        rows[n] = dict(native_step=str(f.relative_to(R.ROOT)), native_step_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                       native_step_offset_mm=[0.0, 0.0, 0.0], pilot_source_step=src, pilot_source_offset_mm=off,
                       mesh=str(fs.relative_to(R.ROOT)), mesh_sha256=hashlib.sha256(fs.read_bytes()).hexdigest(), mesh_units="mm",
                       bounds_mm=[[round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)], [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]],
                       mass_kg=round(sh.volume * shell_material(n)[1] / 1000.0, 6),
                       mass_basis=f"native STEP volume x {shell_material(n)[1] * 1e3:g} g/cm3 ({shell_material(n)[0]}, the part's print setting)",
                       roll_flip=f"{len(sites)} M2 x {INSERT_LEN:g} heat-set insert holes dia {INSERT_HOLE_D} x {INSERT_LEN + INSERT_HOLE_EXTRA:g} "
                                 f"(tip bores dia {TIP_BORE_D}) for the shin back cover's M2 side screws"
                                 + (f"; front lips {FRONT_LIP} mm with a pressed shop sleeve under the front cover's {len(lips)} M3x8, "
                                    "nut pockets behind them" if lips else ""))
        rep[n] = dict(volume_before_mm3=round(v0, 1), volume_after_mm3=round(sh.volume, 1), mesh_watertight=bool(tm.is_watertight),
                      solids=len(sh.solids()), valid=bool(sh.is_valid), front_lips=lips)
    return rows, rep


def frame_set_step(nm, sx, fronts, sites):
    """Native STEP of the shin frame's front sleeve set (sx 1 right, -1 left): the lip sleeves and the side-wall heat-set inserts as
    exact tubes on the axes their meshes use (K_tube), so the frame / own-sleeve overlap is read on the B-rep: its mesh boolean
    crossed the frame STL's chords of the same cylinders (0.069 mm3 for 2 sleeves + 4 inserts, 0.0135 / 0.0105 each, all of it
    tessellation). Manifest row fields."""
    from build123d import Compound, Plane, Solid, export_step

    def tube(o, d, length, od, bore):
        p = Plane(origin=o, z_dir=d)
        return Solid.make_cylinder(od / 2.0, length, p) - Solid.make_cylinder(bore / 2.0, length, p)
    sol = [tube((sx * st["x"], FRONT_FACE_Y, st["z"]), (0.0, 1.0, 0.0), st["sleeve_end_y"] - FRONT_FACE_Y, st["sleeve"]["od"], st["sleeve"]["id"])
           for st in fronts]
    sol += [tube((sx * st["frame_face_x"], st["y"], st["z"]), (sx * st["dir"], 0.0, 0.0), INSERT_LEN, INSERT_HOLE_D, M2_MINOR_D)
            for st in sites]
    sh = Compound(children=[s for t in sol for s in t.solids()])
    f = OUT / f"{nm}.step"; export_step(sh, str(f))
    return dict(native_step=str(f.relative_to(R.ROOT)), native_step_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                native_step_offset_mm=[0.0, 0.0, 0.0])


def cover_sleeve_rows(solids):
    """One steel-sleeve row per leg (the four sleeves under the side-screw heads of the shin back cover)."""
    import manifold3d as M
    sm = kit.tm(M.Manifold.batch_boolean(solids, M.OpType.Add))
    rows = []
    for side in ("R", "L"):
        nm = f"{side}_shin_back_hard_cover_steel_sleeves"
        ms = kit.mirror_x(sm) if side == "L" else sm
        rows.append(dict(name=nm, owning_link=f"{side}_shin", role="compression_limit_sleeves", **R.save_npz(nm, ms),
                         volume_mm3=round(float(ms.volume), 3), mass_kg=round(float(ms.volume) * STEEL / 1000.0, 6),
                         color=[215, 222, 230, 255], mass_basis="304 SS sleeves, " + STEEL_BASIS,
                         material=f"304 stainless tube dia {SLV_D:g} / {SLV_BORE_D:g}, pressed into the cover's side bosses from the "
                                  "counterbore floor to the boss end; the M2 head bears on it, its far end on the shin frame's wall",
                         roll_flip="generated at the shin back cover's side mounts by thigh_shell.py shin-cover"))
    return rows


VOX_H, VOX_R, VOX_FACES = 0.15, 0.4, 250000   # voxel pitch, opening / closing radius (mm), faces kept after decimation
VOX_SMOOTH = 12                   # Taubin iterations on the marching-cubes surface (stair steps of the grid)


def voxel_clean(m, h=VOX_H, r=VOX_R, faces=VOX_FACES):
    """Morphological opening then closing of a closed mesh with a ball of radius r on an h-pitch grid (inside from
    even-odd rasterised z sections, the ball as a capped squared distance), back to a mesh by marching cubes, decimated: features thinner than
    2 r go (the source shin cover's feathered lower lip, the 0.2 mm teeth at its panel seams, the trim's knife edge: 287 mm2
    of wall under one line), slits narrower than 2 r close. Shape change elsewhere is within about h / 2."""
    import trimesh
    from design_kit.raster import polygon_evenodd     # matplotlib's contains_points by rows (7 of the draft's 30 s)
    from skimage.measure import marching_cubes
    pad = 4 * r + 2 * h
    lo = m.bounds[0] - pad
    n = np.ceil((m.bounds[1] + pad - lo) / h).astype(int) + 1
    xs, ys = lo[0] + h * np.arange(n[0]), lo[1] + h * np.arange(n[1])
    G = np.zeros(n, bool)
    for k in range(n[2]):
        sec = m.section(plane_origin=[0.0, 0.0, lo[2] + h * k], plane_normal=[0.0, 0.0, 1.0])
        if sec is None:
            continue
        inside = np.zeros((n[0], n[1]), bool)
        for e in sec.entities:
            poly = sec.vertices[e.points][:, :2]
            if len(poly) < 3:
                continue
            a, b = poly.min(0), poly.max(0)       # the grid points in the polygon's box, as matplotlib's contains_points tests them
            i0, i1 = np.searchsorted(xs, a[0], "left"), np.searchsorted(xs, b[0], "right")
            k0, k1 = np.searchsorted(ys, a[1], "left"), np.searchsorted(ys, b[1], "right")
            if i1 > i0 and k1 > k0:
                inside[i0:i1, k0:k1] ^= polygon_evenodd(poly, xs[i0:i1], ys[k0:k1])
        G[:, :, k] = inside
    # the ball is r / h = 2.7 voxels: a distance threshold that small is a min-plus pass of +-2 per axis, the same voxels as
    # the distance transform's (design_kit.raster.ball_erode_small; six transforms were 33 of the shin cover's 60 s draft)
    from design_kit.raster import ball_erode_small
    c = r / h
    G = ~ball_erode_small(~ball_erode_small(G, c), c)                # opening: EDT(G) > r, then EDT(~G) <= r
    G = ball_erode_small(~ball_erode_small(~G, c), c)                # closing: EDT(~G) <= r, then EDT(G) > r
    # marching cubes reads the signed distance EDT(G) - EDT(~G) only at the corners of cubes holding both kinds of voxel, and
    # each such corner has one of the other kind within the cube: squared distance 1, 2 or 3 voxels, as scipy forms it
    # (sum of the squared steps times h, then sqrt, then float32); every other voxel needs only its sign: the same mesh
    from design_kit.raster import sqdist_small
    hh = float(h) * float(h)
    val = np.array([0.0, np.sqrt(hh), np.sqrt(hh + hh), np.sqrt((hh + hh) + hh), 2.0 * h], np.float64).astype(np.float32)
    d_in, d_out = sqdist_small(G, 1.75), sqdist_small(~G, 1.75)       # exact to 3, 4 beyond (1.75^2 = 3.06: no rounding at 3)
    f = np.where(G, val[d_in], -val[d_out])
    del G, d_in, d_out
    v, fa, _, _ = marching_cubes(f, 0.0, spacing=(h, h, h))
    del f
    out = trimesh.Trimesh(v + lo, fa, process=True)
    if out.volume < 0:
        out.invert()
    # the binary grid leaves h-high stair steps on every sloped face: rays cast from a riser read 0.01-0.06 mm walls / gaps,
    # the treads 0.002 mm Z steps and one-layer slivers (walls / small_features checks, 2026-11-22). Taubin smoothing
    # (lambda / mu, volume-neutral to first order) takes them out; shape change about h / 4
    trimesh.smoothing.filter_taubin(out, lamb=0.5, nu=0.53, iterations=VOX_SMOOTH)
    if len(out.faces) > faces:
        dec = out.simplify_quadric_decimation(face_count=faces)
        if dec.is_watertight:
            out = dec
    return max(out.split(only_watertight=False), key=lambda p_: abs(p_.volume))


DEBURR_W = 0.55  # construction: knife edges are cut back to this width (line width 0.42 + margin)
COVER_Z_LOW = CFG["COVER_Z_LOW"]
                                  # necked to 0.2-0.5 mm up to z 52.2)


def deburr(m, width=DEBURR_W, max_wedge=75.0, cap=3.0):
    """Cut the tip off every convex edge sharper than max_wedge (deg) of a closed mesh: a flat across the wedge where the
    two faces are `width` apart (perpendicular to the wedge's bisector, so it meets both at 90 + half the wedge angle).
    The source shin cover's feathered lower lip and the planar trim across its slanted wall left knife edges (walls under
    one line width). One pass; returns the mesh and the number of edges cut."""
    import manifold3d as M
    import trimesh
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    wedge = np.pi - m.face_adjacency_angles
    fa, ar = m.face_adjacency, m.area_faces
    sel = np.flatnonzero(m.face_adjacency_convex & (np.degrees(wedge) < max_wedge) & (ar[fa[:, 0]] > 1e-4) & (ar[fa[:, 1]] > 1e-4))
    hulls = []
    for i in sel:
        a, b = m.vertices[m.face_adjacency_edges[i]]
        e = b - a; le = np.linalg.norm(e)
        if le < 1e-6:
            continue
        e /= le
        al = wedge[i]
        ds = []
        for f in fa[i]:
            dv = m.triangles_center[f] - a; dv -= e * (dv @ e); ds.append(dv / np.linalg.norm(dv))
        bis = ds[0] + ds[1]; bis /= np.linalg.norm(bis)
        L = min(cap, width / (2 * np.tan(al / 2)) / np.cos(al / 2))
        ext = 0.25 * L + 0.05
        pts = []
        for E in (a - ext * e, b + ext * e):
            pts += [E - 0.2 * bis, E + L * ds[0] + 0.15 * m.face_normals[fa[i][0]], E + L * ds[1] + 0.15 * m.face_normals[fa[i][1]]]
        hulls.append(kit.mf(trimesh.convex.convex_hull(np.array(pts))))
    if not hulls:
        return m, 0
    return kit.tm(kit.mf(m) - M.Manifold.batch_boolean(hulls, M.OpType.Add)), len(hulls)


BED_LAND = 0.08  # construction: the wings' front edges (print bed, up +y) are cut flat this far above their lowest point
                                  # (their tips wave +-0.05; deeper, the land meets the nose's outer flank in a 0.1-0.5 mm wall)
WING_CAP_X = ((21.0, 27.0), (77.5, 83.5))  # construction: x windows about the two wings' free inner edges (right leg)
WING_CAP_DROP = 0.05  # construction: the corner bump is capped this far under the highest top of the rest of the edge
WING_CORNER = 2.5  # construction: mm above the lower edge where the corner bump ends


def print_trims(m):
    """Planar trims in the print frame (up +y, the part's process.up) of a closed mesh; returns it and a report.
    Bed land: the voxel-cleaned front edges of the wings wave by +-0.05 mm, so the first layer met them in patches
    (2-9 islands down to 0.11 mm2, depending on the tessellation): one flat land BED_LAND above the lowest point instead.
    Wing caps: below the knee notch the wings stand free of the back (z 52.5 .. ~59) and their inner edges are tops in the
    print frame, wavy by 0.3-0.5 mm, highest in a bump at the lower corner (its top layers were slivers 0.3-0.8 mm wide):
    the bump is capped flat at the rest of the edge's highest top. Capping the whole edge at its lowest top instead cut
    into the edge's rounded nose (walls 0.18-0.5 mm at the cap's sides)."""
    import manifold3d as M
    import trimesh
    y0 = float(m.bounds[0][1]) + BED_LAND
    lo, hi = m.bounds[0] - 5.0, m.bounds[1] + 5.0
    cut = [kit.mf(trimesh.creation.box(bounds=[[lo[0], lo[1], lo[2]], [hi[0], y0, hi[2]]]))]
    rep = dict(bed_land_y=round(y0, 3), wing_caps=[])
    V = m.vertices
    for x0, x1 in WING_CAP_X:
        zs = np.arange(COVER_Z_LOW + 0.05, COVER_Z_LOW + 12.0, 0.05)
        sel = (V[:, 0] > x0) & (V[:, 0] < x1)
        Vx = V[sel]
        tops = np.array([Vx[np.abs(Vx[:, 2] - z) < 0.1, 1].max(initial=-np.inf) for z in zs])
        tops[~np.isfinite(tops)] = np.nan
        base = np.nanmin(tops[:20])
        k = np.flatnonzero(tops > base + 1.5)                           # the edge rises into the back
        if not len(k):
            continue
        join = zs[k[0]]
        free = tops[zs < join - 0.4]
        rest = tops[(zs >= COVER_Z_LOW + WING_CORNER) & (zs < join - 0.4)]
        if not np.isfinite(rest).any():
            continue
        cap = float(np.nanmax(rest)) - WING_CAP_DROP                    # the corner bump comes down to the rest of the edge
        top = float(np.nanmax(free)) + 0.3                               # the band the cap clears (the back is above 24)
        z1 = float(zs[:k[0]][tops[:k[0]] <= top].max(initial=join - 0.4))   # beyond it every top in the band is the rising edge
        cut.append(kit.mf(trimesh.creation.box(bounds=[[x0, cap, lo[2]], [x1, top, z1]])))
        rep["wing_caps"].append(dict(x=[x0, x1], cap_y=round(cap, 3), band_top_y=round(top, 3), to_z=round(z1, 2),
                                     free_top_y=[round(float(np.nanmin(free)), 3), round(float(np.nanmax(free)), 3)]))
    out = kit.tm(kit.mf(m) - M.Manifold.batch_boolean(cut, M.OpType.Add))
    return trimesh_clean(out), rep


def mount_screws(sites):
    """The side mounts' M2 button-head screws (hardware set; the legacy PA2x8 names kept: part settings and the assembly order
    name them), into the frame's M2 x 3 heat-set inserts, axis along x, right leg and its mirror."""
    SP, st_ = _hw()[:2]
    rows = []
    for s, sx in (("R", 1.0), ("L", -1.0)):
        for i, st in enumerate(sites):
            d = st["dir"] * sx
            sc = st["screw"]
            plan = dict(thread="M2", head_dia_mm=sc["head_dia_mm"], head_height_mm=sc["head_height_mm"], length_mm=sc["length_mm"],
                        point_mm=sc["point_mm"], countersunk=False, axis_out=np.array([-d, 0.0, 0.0]),
                        opening=np.array([sx * st["frame_face_x"], st["y"], st["z"]]), stack_mm=sc["stack_mm"])
            m = SP.screw_mesh(plan)
            pick = SP.choose_length(sc["stack_mm"], st["insert"]["tip_bore_depth_mm"], INSERT_LEN, [sc["length_mm"]], sc["point_mm"])
            lbl = f"M2x{sc['length_mm']:g}"
            nm = f"{s}_shin_back_cover_PA2x8_{i}"
            rows.append(dict(name=nm, physical_part_id=nm, bom_group=f"{s}_shin_back_cover_{lbl}_button", owning_link=f"{s}_shin",
                             role="fastener_proxy", **R.save_npz(nm, m), volume_mm3=round(float(m.volume), 3),
                             mass_kg=round(float(m.volume) * STEEL / 1000.0, 7),
                             material=f"{CS_HEAD} {lbl} (hex socket button head, in a counterbore under the cover's skin, on the set tube) "
                                      f"through the shin back cover's side boss into a brass M2 x {INSERT_LEN:g} heat-set insert in the shin "
                                      f"frame's side wall; head dk {sc['head_dia_mm']} x k {sc['head_height_mm']}, shank dia 2, "
                                      f"{sc['point_mm']} mm point (envelope)",
                             screw_plan=dict(hole_id=f"{s}_shin_combined: M2 x {INSERT_LEN:g} insert ({st['side']} wall, y {st['y']}, z {st['z']})",
                                             thread_label="M2", head_standard=CS_HEAD, length_mm=sc["length_mm"], stack_mm=sc["stack_mm"],
                                             engagement_mm=pick["engagement_mm"], reference_engagement_mm=INSERT_LEN,
                                             hole_depth_mm=st["insert"]["tip_bore_depth_mm"], tip_margin_mm=pick["tip_margin_mm"],
                                             shortfall_mm=pick["shortfall_mm"], overrun_mm=pick["overrun_mm"]),
                             color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                             overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                             inspection_reference=False, mass_basis=STEEL_BASIS,
                             roll_flip=f"shin back cover side mount, {st['side']} wall (y {st['y']}, z {st['z']})"))
    return rows


FRONT_SCREWS = "R_Shin_carrier_shell_shin_front_{k}_M3x8"   # construction (names): the shin front cover's two M3x8 (into frame nuts)
FRONT_BOSS_R = 4.6          # as the assembly's front cover bosses (assemble_complete_fdm_body.py)
FRONT_FACE_Y = -14.0        # the bosses' inner end: on the frame's front plate at the nuts (as the assembly's)
# The frame side of the two front screws (2026-12-09): the frame's front posts (leg/common.py add_shin_shell_mounts) held each nut
# behind a 1.18 mm lip with a dia 3.4 hole, so the cover sleeve's end (dia 4.5 / 3.1) stood on that plastic lip, and the nut sat
# 1.05 mm forward into it. Now the lip is FRONT_LIP thick (the nut pocket cut again behind it, FRONT_NUT_POCKET_H deep) with a
# pressed shop sleeve through it: head -> cover sleeve -> frame sleeve -> nut, steel throughout, and the nut on the sleeve end.
FRONT_NUTS = "R_Shin_carrier_shell_shin_front_{k}_nut"   # construction (names): the frame's captive nuts under the front screws
FRONT_LIP = 2.0             # mm: the lip under each front screw = one shop sleeve dia 4.5 / 3.1 x 2 (shop_sleeves.json); the nut pocket moves back
FRONT_POST_R = 4.8          # construction: the frame's front post radius (common.add_shin_shell_mounts; 4.80 on the frame STEP)
FRONT_POCKET_H = 2.6        # construction: the old nut pocket's depth (common.make_captive_nut_pocket's default; ISO 4032 m 2.4 + 0.2)
FRONT_SLEEVE_PROUD = 0.05   # construction: the sleeve's end stands this far out of the lip into the pocket: the nut bears on steel only
FILL_OVERLAP = 0.45         # construction: the lip fill reaches this far into the old lip, past the 0.4 round on its back top edge (0.2 left 0.08-0.2 mm edges)
LIP_TOP_ROUND = 0.4         # construction: round on the lip's back top edge at the slot (the old lip's torus, 0.4)
FRONT_NUT_POCKET_H = 2.55   # construction: the new nut pocket's depth: nut 2.4 + the sleeve's 0.05 + 0.1 play, its back in the plane of the frame's
                            # front plate face (y -9.5) where the slot leaves the post (2.6 cut a 0.05 mm step into that face)


def front_sites(body):
    """The front screws' axes (right leg, x z) and the shop sleeve that fills the frame lip under each (from the frame face
    FRONT_FACE_Y back to the nut's near face)."""
    ss = set_tube("M3", FRONT_LIP)
    out = []
    for k in (1, 2):
        b = np.array(body.parts[FRONT_SCREWS.format(k=k)]["bounds_mm"])
        out.append(dict(k=k, x=float(b[:, 0].mean()), z=float(b[:, 2].mean()), sleeve=ss,
                        sleeve_end_y=FRONT_FACE_Y + ss["pieces"] * ss["length"]))
    return out


def frame_front_lips(sh, sx, fronts):
    """Thicken the frame's lip in front of each front-screw nut to the sleeve end less FRONT_SLEEVE_PROUD (the old pocket's
    front filled inside the post), bore it for the pressed sleeve (dia = sleeve OD in CAD) and cut the nut pocket again
    behind it (common.make_captive_nut_pocket, same profile, FRONT_NUT_POCKET_H deep). -> (shape, report rows)."""
    import trimesh
    from build123d import Plane, Solid
    import common as LC
    from design_kit.mesh import tessellate      # build123d's tessellate read into numpy (design kit section 6, item 33)
    v, f = tessellate(sh, 0.02, 0.2)
    tm = trimesh.Trimesh(v, f, process=False)
    rep = []
    for st in fronts:
        x, z = sx * st["x"], st["z"]
        loc, _, _ = tm.ray.intersects_location([[x + 2.0, FRONT_FACE_Y - 20.0, z]], [[0.0, 1.0, 0.0]])
        ys = np.sort(loc[:, 1])
        assert abs(ys[0] - FRONT_FACE_Y) < 0.05, f"frame face at the front screw x {x}: {ys[:3]}"
        old_back = float(ys[1])                                    # the old lip's back face = the old pocket's front
        lip_back = st["sleeve_end_y"] - FRONT_SLEEVE_PROUD
        # the old pocket, run FILL_OVERLAP forward into the lip (its back top edge is rounded; flush, the fill left a 0.01 mm crack)
        old = LC.make_captive_nut_pocket((x, old_back + FRONT_POCKET_H + 0.10, z), (0.0, 1.0, 0.0), h=FRONT_POCKET_H + FILL_OVERLAP)
        post = Solid.make_cylinder(FRONT_POST_R, lip_back + 0.5 - (old_back - 2 * FILL_OVERLAP),
                                   Plane(origin=(x, old_back - 2 * FILL_OVERLAP, z), z_dir=(0, 1, 0)))
        sh = sh + (old & post)
        od = st["sleeve"]["od"]
        sh = sh - Solid.make_cylinder(od / 2.0, lip_back + 0.1 - (FRONT_FACE_Y - 0.5),
                                      Plane(origin=(x, FRONT_FACE_Y - 0.5, z), z_dir=(0, 1, 0)))
        sh = sh - LC.make_captive_nut_pocket((x, lip_back + FRONT_NUT_POCKET_H + 0.10, z), (0.0, 1.0, 0.0), h=FRONT_NUT_POCKET_H)
        # the lip's back top edge where the slot leaves the post: rounded as the old lip's was (the nut slides past it)
        top = [e for e in sh.edges() if abs(e.center().Y - lip_back) < 0.01 and abs(e.center().X - x) < FRONT_POST_R
               and e.center().Z > z + 2.0 and e.length > 5.0]
        assert len(top) == 1, f"lip top edge at x {x}: {len(top)} found"
        sh = sh.fillet(LIP_TOP_ROUND, top)
        rep.append(dict(x=round(x, 2), z=round(z, 2), lip_mm=[round(old_back - FRONT_FACE_Y, 2), round(lip_back - FRONT_FACE_Y, 2)],
                        pocket_y=[round(lip_back, 2), round(lip_back + FRONT_NUT_POCKET_H, 2)], sleeve=st["sleeve"],
                        sleeve_y=[FRONT_FACE_Y, round(st["sleeve_end_y"], 2)]))
    return sh, rep


# The pressed sleeves are 64-gon tubes (design_kit.shell.sleeve_tube); a 48-gon bore of the sleeve's OD cut their corners into the
# cover's mesh (0.069 mm3 per front sleeve, 0.034 at the cap: the checks' part / own-sleeve overlap). The bore is the 64-gon that
# circumscribes the OD circle, so any 64-gon of that OD lies inside it whatever its phase (0.003 mm larger at the corners).
BORE_SECTIONS = 64


def press_bore_r(od):
    """Corner radius of the BORE_SECTIONS-gon bore whose flats touch the sleeve's OD circle."""
    return od / 2.0 / np.cos(np.pi / BORE_SECTIONS)


def shin_front_cover(body):
    """The shin front cover from the leg master (leg_shell.shin_halves, owner 2026-12-05): the two M3x8 into the frame
    nuts stay where they are, each through a boss (FRONT_BOSS_R, from the frame face out to the skin) with a pressed shop
    sleeve (M-stwfam) from the frame face to the head seat; the head sits on the sleeve in a counterbore. The screw moves
    by the difference between its old seat and the sleeve's end. -> (cover trimesh, sleeve manifolds, {screw: dy}, report)."""
    import trimesh
    import leg_shell as LS
    front, _ = LS.shin_halves(SPLIT_Y, COVER_Z_LOW)
    outer, _ = LS.sweep().master()
    o = kit.mf(outer)
    cov = kit.mf(front)
    sleeves, moves, rep = [], {}, []
    hd = dict(d=5.7, h=1.65)     # ISO 7380-1 M3 head
    for k in (1, 2):
        n = FRONT_SCREWS.format(k=k)
        b = np.array(body.parts[n]["bounds_mm"])
        x, z = float(b[:, 0].mean()), float(b[:, 2].mean())
        seat_old = float(b[0, 1]) + hd["h"]                      # head underside (head toward -y)
        ss = set_tube("M3", FRONT_FACE_Y - seat_old)
        seat = FRONT_FACE_Y - ss["length"]
        ax, d = np.array([x, 0.0, z]), np.array([0.0, -1.0, 0.0])
        boss = kit.mf(trimesh.creation.cylinder(FRONT_BOSS_R, 60.0, sections=64, transform=_ty(x, FRONT_FACE_Y - 30.0, z))) ^ o
        cov = cov + boss
        cov = cov - kit.mf(trimesh.creation.cylinder(press_bore_r(ss["od"]), abs(seat - FRONT_FACE_Y) + 0.02, sections=BORE_SECTIONS, transform=_ty(x, (seat + FRONT_FACE_Y) / 2.0, z)))
        cov = cov - kit.mf(trimesh.creation.cylinder(hd["d"] / 2.0 + POST_CBORE_CLEAR, 60.0, sections=48, transform=_ty(x, seat - 30.0, z)))
        sleeves.append(K_tube(ax, d, -FRONT_FACE_Y, -seat, ss["od"], ss["id"]))
        moves[n] = seat - seat_old
        rep.append(dict(screw=n, x=round(x, 2), z=round(z, 2), sleeve=ss, seat_y=round(seat, 2), screw_moved_y_mm=round(seat - seat_old, 2)))
    mm = kit.tm(cov)
    mm = max(mm.split(only_watertight=False), key=lambda p_: abs(p_.volume))
    return print_clean(mm), sleeves, moves, rep


CAP_TOWARD = (0.0, 1.0, 0.0)    # the cap's screw: the knee servo's idler hole furthest this way, y 11, z 123 (the back half), outboard
CAP_FACE_X = 79.95              # the shin frame's outboard sleeve end there (R_shin_combined_steel_sleeves): the new sleeve stands on it


def cap_mount(cov, body):
    """The round cap's screw (owner 2026-12-06: "there is even a screw point right there"): the knee servo's back idler
    hole (CAP_TOWARD) becomes an ISO 7380-1 M3 through a boss (FRONT_BOSS_R) from the shin frame's sleeve end out to the skin, with a
    pressed shop sleeve (M-stwfam) from that sleeve end to the head seat; the head sits in a counterbore under the skin.
    The idler hole's opening is the horn hole of the same (x, y) mapped through the servo frame (standard-parts.json:
    horn +z at 22.85, idler -z at -26.05). The hole is chosen by place, not by label: the four idler holes are a 4-fold pattern
    and the registration's turn decides which label lies at the back (the two-way output fit of T-4r6499 turned the right
    labels 180 deg, the left 90 deg). -> (cover trimesh, sleeve manifold, screw rows R and L, report)."""
    import trimesh
    import leg_shell as LS
    sys.path.insert(0, str(R.ROOT / "robot/actuators/interfaces"))
    import interfaces as I
    import screw_plan as SP
    std = json.loads((R.ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"]["ST3025"]
    man = json.loads(R.VARIANT.read_text())
    iface = I.instances(body, man)
    hb = {h["hole_id"]: h for h in iface["holes"]}

    def idler_openings(side):                                   # {idler label: (body opening, body axis of the servo's +z)}
        out = {}
        for idl in std["mount_holes"]:
            if idl["member"] == "idler" and not idl.get("centre"):
                horn = next(h for h in std["mount_holes"] if h["member"] == "horn" and h["opening_mm"][:2] == idl["opening_mm"][:2])
                h = hb[f"{side}_knee_ST3025_output:" + horn["hole_id"]]
                a_h = np.asarray(h["axis_out"], float)
                out[idl["hole_id"]] = (np.asarray(h["opening"], float) + a_h * (idl["opening_mm"][2] - horn["opening_mm"][2]), a_h)
        return out
    rows_r = idler_openings("R")
    order = sorted(rows_r, key=lambda k: -float(np.dot(rows_r[k][0], CAP_TOWARD)))
    assert float(np.dot(rows_r[order[0]][0] - rows_r[order[1]][0], CAP_TOWARD)) > 3.0, f"cap hole ambiguous: {order}"
    cap = order[0]
    idl = {h["hole_id"]: h for h in std["mount_holes"]}[cap]
    opening, a_h = rows_r[cap]                                  # a_h: body direction of the servo's +z
    rows_l = idler_openings("L")                                # the left cap's hole: the one at the mirrored place
    cap_l = min(rows_l, key=lambda k: float(np.linalg.norm(rows_l[k][0] - opening * [-1.0, 1.0, 1.0])))
    assert np.linalg.norm(rows_l[cap_l][0] - opening * [-1.0, 1.0, 1.0]) < 0.3, f"no L idler hole at the mirrored cap hole {cap}"
    d = -a_h                                                    # the idler hole's axis_out (servo -z)
    assert abs(d[0] - 1.0) < 1e-6, "cap screw axis not along +x"
    y, z = float(opening[1]), float(opening[2])
    spec = SP.screw_spec("M3", "M", CS_HEAD)
    hd, hh, pt = spec["dk"], spec["k"], spec["point_mm"]
    outer, _ = LS.sweep().master()
    ot = kit.tm(kit.mf(outer)) if not isinstance(outer, trimesh.Trimesh) else outer
    rr = hd / 2.0 + POST_CBORE_CLEAR
    ring = [(y, z)] + [(y + r_ * np.cos(t), z + r_ * np.sin(t)) for r_ in (rr / 2, rr) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    org = np.array([[CAP_FACE_X, yy, zz] for yy, zz in ring])
    loc, idx, _ = ot.ray.intersects_location(org, np.tile([1.0, 0, 0], (len(org), 1)))
    skin_x = min(float(loc[idx == i][:, 0].min()) for i in range(len(org)))
    seat_want = skin_x - hh - HEAD_BELOW_SKIN
    ss = set_tube("M3", seat_want - CAP_FACE_X)       # the set tube under the head's place (hardware set: 2, was the shop 2.5)
    seat = CAP_FACE_X + ss["pieces"] * ss["length"]
    pick = SP.choose_length(seat - opening[0], idl["modelled_depth_mm"], idl["reference_engagement_mm"], SET_LENGTHS["M3"], pt)
    L = pick["length_mm"]
    o = kit.mf(ot)
    m = kit.mf(cov)
    fv = body.mesh(FRAME).vertices                              # the frame's plate face round the site: the boss stands 0.05 off it
    plate_x = float(fv[(np.hypot(fv[:, 1] - y, fv[:, 2] - z) < FRONT_BOSS_R + 0.5) & (fv[:, 0] > CAP_FACE_X - 3.0), 0].max())
    plate_x = max(plate_x, CAP_FACE_X)      # the frame's face may lie under the sleeve's end (T-nk2bmr: 0.2 mm): stand off the end
    boss = kit.mf(trimesh.creation.cylinder(FRONT_BOSS_R, 60.0, sections=64, transform=_tx(plate_x + 0.05 + 30.0, y, z))) ^ o
    boss = boss ^ kit.mf(trimesh.creation.box(bounds=[[0.0, SPLIT_Y[1], 0.0], [200.0, 100.0, 300.0]]))   # the back half only
    m = m + boss
    m = m - kit.mf(trimesh.creation.cylinder(press_bore_r(ss["od"]), seat - CAP_FACE_X + 0.1, sections=BORE_SECTIONS, transform=_tx((seat + CAP_FACE_X) / 2.0 - 0.05, y, z)))
    m = m - kit.mf(trimesh.creation.cylinder(rr, 60.0, sections=48, transform=_tx(seat + 30.0, y, z)))
    # a 45 deg chamfer at the counterbore's mouth from 0.5 mm under the skin: the sloped skin left a feather edge at the rim
    cone = trimesh.creation.revolve(np.array([(0.0, 0.0), (rr, 0.0), (rr + 4.0, 4.0), (0.0, 4.0)]), sections=48)
    Tc = _tx(skin_x - 0.5, y, z); cone.apply_transform(Tc)
    if cone.volume < 0:
        cone.invert()
    m = m - kit.mf(cone)
    # The owner approved closing the 3.0 mm slot to the split face on 2026-12-15 (T-2hd9j3). Printed on the split rim (up +y,
    # bed land y 8.34), the closed bore leaves a 0.41 mm floor, just over two 0.2 mm layers.
    # beside the counterbore the split edge would keep a sliver under two lines: the edge steps back 0.9 mm along the head
    m = m - kit.mf(trimesh.creation.box(bounds=[[seat - 0.01, SPLIT_Y[1] - 1.0, z - rr - 1.5], [skin_x + 5.0, SPLIT_Y[1] + 0.9, z + rr + 1.5]]))
    sleeve = K_tube(np.array([0.0, y, z]), np.array([1.0, 0.0, 0.0]), CAP_FACE_X, seat, ss["od"], ss["id"])
    plan = dict(thread="M3", head_dia_mm=hd, head_height_mm=hh, length_mm=L, point_mm=pt, countersunk=False,
                axis_out=d, opening=opening, stack_mm=seat - opening[0])
    sm = SP.screw_mesh(plan)
    lbl = f"M3x{L:g}"
    rows = []
    for side, hole in (("R", cap), ("L", cap_l)):
        sn = f"{side}_shin_back_cover_cap_{lbl}_button"
        ms = kit.mirror_x(sm) if side == "L" else sm
        rows.append(dict(name=sn, physical_part_id=sn, bom_group=f"{side}_shin_back_cover_cap_{lbl}_button", owning_link=f"{side}_shin",
                         role="fastener_proxy", **R.save_npz(sn, ms), volume_mm3=round(float(ms.volume), 3),
                         mass_kg=round(float(ms.volume) * STEEL / 1000.0, 7),
                         material=f"{CS_HEAD} {lbl} (hex socket button head, in a counterbore under the cap's skin, on the shop sleeve) "
                                  f"through the shin frame into the knee servo's back idler hole {hole} (M3, {idl['modelled_depth_mm']} mm); "
                                  f"head dk {hd} x k {hh}, shank dia 3, {pt} mm point (envelope)",
                         color=list(CFG["SCREW_COLOR"]), display_group="mechanism", display_groups=["mechanism"],
                         overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                         inspection_reference=False, mass_basis=STEEL_BASIS,
                         roll_flip="the shin back cover's round cap screw, generated by thigh_shell.py cap_mount",
                         screw_plan=dict(hole_id=f"{side}_knee_ST3025_output:{hole}", thread_label="M3", head_standard=CS_HEAD,
                                         length_mm=L, stack_mm=round(seat - opening[0], 3), engagement_mm=pick["engagement_mm"],
                                         reference_engagement_mm=idl["reference_engagement_mm"], hole_depth_mm=idl["modelled_depth_mm"],
                                         tip_margin_mm=pick["tip_margin_mm"], shortfall_mm=pick["shortfall_mm"],
                                         overrun_mm=pick["overrun_mm"], stack_change_to_fit_mm=pick["stack_change_to_fit_mm"])))
    rep = dict(hole=cap, hole_left=cap_l, opening_mm=np.round(opening, 2).tolist(), boss_from_x_mm=round(plate_x + 0.05, 2), skin_x_over_head_mm=round(skin_x, 2), sleeve=ss,
               seat_x_mm=round(seat, 2), head_top_below_skin_mm=round(skin_x - seat - hh, 2), screw=lbl,
               engagement_mm=pick["engagement_mm"], tip_margin_mm=pick["tip_margin_mm"])
    out = kit.tm(m)
    out = max(out.split(only_watertight=False), key=lambda p_: abs(p_.volume))
    return out, sleeve, rows, rep


def _tx(x, y, z):
    """A cylinder's transform with its axis along x, centred at (x, y, z)."""
    T = np.eye(4); T[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]; T[:3, 3] = [x, y, z]
    return T


def K_tube(a, d, t0, t1, od, bore):
    """Sleeve solid on the axis a + t d, t0..t1 (design_kit.shell.sleeve_tube)."""
    sys.path.insert(0, str(R.ROOT / "robot/body"))
    from design_kit import shell as DK
    return DK.sleeve_tube(a, d, t0, t1, od, bore)


def shin_cover(*, geometry_only=False):
    import manifold3d as M
    import trimesh
    t0 = time.time()
    man = json.loads(R.VARIANT.read_text())
    entry = {p["name"]: p for p in man["parts"]}
    body = kit.base(R.VARIANT)
    if KNEE_SEAM:              # the back half of the leg master's shin part (leg_shell.shin_halves, owner 2026-12-05)
        import leg_shell as LS
        cov_tm = LS.shin_halves(SPLIT_Y, COVER_Z_LOW)[1]
    else:
        src = entry[SHIN_COVER].get("trim_source_mesh") or entry[SHIN_COVER]["mesh"]
        d = np.load(R.ROOT / src) if src.endswith(".npz") else None
        cov_tm = trimesh.Trimesh(d["vertices"], d["faces"], process=True) if d is not None else trimesh.load(R.ROOT / src)
    cov = kit.mf(cov_tm)
    side = M.Manifold.batch_boolean([kit.mf(R.closed(body, n)) for n in THIGH_SIDE if n in body.parts], M.OpType.Add)
    poses = [np.linalg.inv(_rel(body, "R_shin", dict(R_knee=float(k)))) for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 0.1, 2.5)]
    sweep = M.Manifold.batch_boolean([side.transform(T[:3, :4]) for T in poses], M.OpType.Add)
    hit = cov ^ sweep
    before = hit.volume()
    # cover points in the hardware sweep or within CLEAR of it (surface samples of the swept hardware)
    from scipy.spatial import cKDTree
    hw = kit.tm(side)
    S = np.vstack([hw.vertices, trimesh.sample.sample_surface_even(hw, 100000, seed=5)[0]])
    fine = [np.linalg.inv(_rel(body, "R_shin", dict(R_knee=float(k)))) for k in np.arange(KNEE_RANGE[0], KNEE_RANGE[1] + 0.1, 1.0)]
    tree = cKDTree(np.vstack([S @ T[:3, :3].T + T[:3, 3] for T in fine]))
    Cp = np.vstack([cov_tm.vertices, trimesh.sample.sample_surface_even(cov_tm, 150000, seed=6)[0]])
    dmin = tree.query(Cp, distance_upper_bound=10.0)[0]
    P = np.vstack([kit.tm(hit).vertices.reshape(-1, 3), Cp[dmin < CLEAR]])
    print(f"thigh hardware swept into the shin frame ({time.time() - t0:.0f}s): {before:.0f} mm3 of the cover in the way, "
          f"closest {dmin.min():.2f} mm", flush=True)
    c, q = cover_radial_plane(body)
    c_radial = c
    if len(P):
        c = min(c, float(np.min(P[:, 2] - q * P[:, 1] - CLEAR * np.sqrt(1 + q * q))))
    kept = cov ^ plane_cutter((c, 0.0, q))
    if KNEE_SEAM:              # the round cap: the back half of the knee disc (r < R_d) stays on the side walls, joined to the
        import leg_shell as LS    # cover along its radial edge (owner 2026-12-06, "close this gap ... connect to the rest of the shell")
        kept = kept + (cov ^ LS._cyl_x(LS.KNEE_SEAM["R_d"]))
    # lower edge: the source cover's lower lip is scalloped (teeth and bulbs z 46.5-50.5, necks of 0.2-0.5 mm that read as walls
    # under one line after cleaning); one straight edge at COVER_Z_LOW instead
    kept = kept ^ kit.mf(trimesh.creation.box(bounds=[[-50.0, -50.0, COVER_Z_LOW], [200.0, 100.0, 300.0]]))
    if KNEE_SEAM:              # the leg master's curved bottom edge (leg_shell.BOTTOM_Z: clear of the ankle over its range)
        import leg_shell as LS
        if LS.BOTTOM_Z:
            kept = kept - LS.floor_cutter()
    mm = kit.tm(kept)
    parts = mm.split(only_watertight=False)
    mm = max(parts, key=lambda p_: abs(p_.volume))       # the source's loose 2.7 mm3 fragment (4.4 mm off the shell) goes
    vol_trim = float(mm.volume)
    mm = voxel_clean(mm)                                 # knife edges, seam teeth and slits of the source cover and the trim
    old = [n for n in body.parts if n.startswith("R_Shin_carrier_shell_shin_back") and n.endswith("M3x8")]
    old_mounts = {n: round(float(np.mean(np.array(body.parts[n]["bounds_mm"])[:, 2]) - (c + q * np.mean(np.array(body.parts[n]["bounds_mm"])[:, 1]))), 1)
                  for n in old}
    vol_clean = float(mm.volume)
    mm, sites, sleeve_solids = cover_mounts(mm, c, q, body)
    cap_rows, cap_rep = [], None
    if KNEE_SEAM:
        mm, cap_sleeve, cap_rows, cap_rep = cap_mount(mm, body)
        sleeve_solids = list(sleeve_solids) + [cap_sleeve]
    vol_mounted = float(mm.volume)
    mm, n_deburr = deburr(mm, DEBURR_W, max_wedge=60.0)
    mm = trimesh_clean(mm)
    vol_deburred = float(mm.volume)
    mm, trims = print_trims(mm)
    if geometry_only:
        covers = {SHIN_COVER: mm}
        if KNEE_SEAM:
            covers["R_shin_front_hard_cover"] = shin_front_cover(body)[0]
        return covers
    fronts = front_sites(body) if KNEE_SEAM else []    # the front cover's screws: the frame lip, sleeve and nut under each
    frame_rows, frame_rep = frame_pilots(man, sites, fronts)
    screw_rows = mount_screws(sites) + cover_sleeve_rows(sleeve_solids) + cap_rows
    covers_out = [(SHIN_COVER, mm)]
    front_rep = None
    if KNEE_SEAM:              # the front cover from the same master, its screws on shop sleeves
        fm, f_sleeves, moves, front_rep = shin_front_cover(body)
        covers_out.append(("R_shin_front_hard_cover", fm))
        fs = kit.tm(M.Manifold.batch_boolean(f_sleeves, M.OpType.Add))
        for sd in ("R", "L"):
            nm = f"{sd}_shin_front_hard_cover_steel_sleeves"
            ms = kit.mirror_x(fs) if sd == "L" else fs
            screw_rows.append(dict(name=nm, owning_link=f"{sd}_shin", role="compression_limit_sleeves", **R.save_npz(nm, ms),
                                   volume_mm3=round(float(ms.volume), 3), mass_kg=round(float(ms.volume) * STEEL / 1000.0, 6),
                                   color=[215, 222, 230, 255], mass_basis="304 SS sleeves, " + STEEL_BASIS,
                                   material="304 stainless shop sleeve dia 4.5 / 3.1 x 3 (M-stwfam), pressed into each front-cover boss "
                                            "from the frame face to the head seat; the M3 head bears on it, its far end on the frame",
                                   roll_flip="generated at the shin front cover's bosses by thigh_shell.py shin-cover"))
        for n0, dy in moves.items():   # the screws sit on the sleeves (R; L mirrored)
            for sd in ("R", "L"):
                n = sd + n0[1:]
                p = entry[n]; t = body.mesh(n).copy(); t.apply_translation([0.0, dy, 0.0])
                p.update(R.save_npz(n, t))
                p.pop("placement_offset_mm", None)  # the exported mesh is already in the manifest frame
                if p.get("native_step"):
                    step_offset = np.asarray(p.get("native_step_offset_mm") or [0.0, 0.0, 0.0], float)
                    p["native_step_offset_mm"] = (step_offset + [0.0, dy, 0.0]).tolist()
                p["roll_flip"] = f"moved {dy:+.2f} mm along y onto the front cover's shop sleeve (thigh_shell.py shin-cover)"
        lip_sleeves = [K_tube(np.array([st["x"], 0.0, st["z"]]), np.array([0.0, -1.0, 0.0]), -st["sleeve_end_y"], -FRONT_FACE_Y,
                              st["sleeve"]["od"], st["sleeve"]["id"]) for st in fronts]
        # the brass M2 x 3 heat-set inserts of the back cover's side screws (hardware set): flush with the frame's side wall faces,
        # modelled as tubes of their hole with the M2 minor diameter as bore (as the head unit's)
        inserts = [K_tube(np.array([0.0, st["y"], st["z"]]), np.array([st["dir"], 0.0, 0.0]), st["dir"] * st["frame_face_x"],
                          st["dir"] * st["frame_face_x"] + INSERT_LEN, INSERT_HOLE_D, M2_MINOR_D) for st in sites]
        ls = kit.tm(M.Manifold.batch_boolean(lip_sleeves, M.OpType.Add))
        li = kit.tm(M.Manifold.batch_boolean(inserts, M.OpType.Add))
        brass = BOM_CONFIG.material_row("Brass CuZn39Pb3 (CW614N)")["density_g_cm3"] * 1e-3
        for sd in ("R", "L"):
            nm = f"{sd}_shin_combined_front_steel_sleeves"
            ms = kit.mirror_x(ls) if sd == "L" else ls
            mi = kit.mirror_x(li) if sd == "L" else li
            s0 = fronts[0]["sleeve"]
            both = trimesh.util.concatenate([ms, mi])
            screw_rows.append(dict(name=nm, owning_link=f"{sd}_shin", role="compression_limit_sleeves", **R.save_npz(nm, both),
                                   **frame_set_step(nm, 1.0 if sd == "R" else -1.0, fronts, sites),
                                   volume_mm3=round(float(both.volume), 3),
                                   mass_kg=round((float(ms.volume) * STEEL + float(mi.volume) * brass) / 1000.0, 6),
                                   color=[215, 222, 230, 255], mass_basis="mesh volume per solid: sleeves x 304 SS, inserts x brass (" + STEEL_BASIS + ")",
                                   material=f"304 stainless set tube dia {s0['od']:g} / {s0['id']:g} x {s0['length']:g} (hardware set), pressed "
                                            "into the shin frame's front lip under each front-cover screw, from the frame face to the nut: "
                                            "the cover sleeve's end bears on it, the nut on its far end; and the four brass M2 x "
                                            f"{INSERT_LEN:g} heat-set inserts in the frame's side walls under the back cover's side screws",
                                   roll_flip="generated at the shin frame's front lips by thigh_shell.py shin-cover (frame_front_lips)"))
        for st in fronts:              # the nuts on the frame sleeves' ends (R; L mirrored)
            for sd in ("R", "L"):
                n = sd + FRONT_NUTS.format(k=st["k"])[1:]
                p = entry[n]; t = body.mesh(n).copy()
                dy = st["sleeve_end_y"] - float(t.bounds[0][1])
                t.apply_translation([0.0, dy, 0.0])
                p.update(R.save_npz(n, t))
                p.pop("placement_offset_mm", None)
                if p.get("native_step"):
                    step_offset = np.asarray(p.get("native_step_offset_mm") or [0.0, 0.0, 0.0], float)
                    p["native_step_offset_mm"] = (step_offset + [0.0, dy, 0.0]).tolist()
                p["roll_flip"] = f"moved {dy:+.2f} mm along y onto the frame lip's shop sleeve (thigh_shell.py shin-cover)"
                st.setdefault("nut_moved_y_mm", {})[sd] = round(dy, 3)
        front_rep = dict(screws=front_rep, frame_lips=fronts)
    out = {}
    for cname, cmesh in covers_out:
      for sd, msh in (("R", cmesh), ("L", kit.mirror_x(cmesh))):
        nm = sd + cname[1:]
        f = OUT / f"{nm}.stl"; msh.export(f)
        out[nm] = dict(mesh=str(f.relative_to(R.ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                       bounds_mm=[np.round(msh.bounds[0], 2).tolist(), np.round(msh.bounds[1], 2).tolist()],
                       volume_mm3=round(float(msh.volume), 1))
    for p in man["parts"]:
        if p["name"] in out:
            p.setdefault("trim_source_mesh", p["mesh"]); p.setdefault("trim_source_sha256", p["mesh_sha256"])
            mat, rho = shell_material(p["name"])
            p.update(mesh=out[p["name"]]["mesh"], mesh_sha256=out[p["name"]]["mesh_sha256"], mesh_units="mm",
                     bounds_mm=out[p["name"]]["bounds_mm"], volume_mm3=out[p["name"]]["volume_mm3"],
                     mass_kg=round(out[p["name"]]["volume_mm3"] * rho / 1000, 6),
                     material=f"{mat} hard-shell cover (process.material of the part's print setting)",
                     mass_basis=f"mesh volume x {rho * 1e3:g} g/cm3 ({mat}, checks/data/materials.json)",
                     roll_flip="top-back cut along the knee axis to clear the thigh over the knee range (thigh_shell.py shin-cover)")
            p.pop("native_step", None); p.pop("native_step_sha256", None)
            if "front" in p["name"]:
                p["roll_flip"] = ("the front half of the leg master's shin part (leg_shell.py, the knee seam as the arm's elbow); two M3x8 "
                                  "into the frame nuts through bosses with pressed shop sleeves (thigh_shell.py shin-cover)")
            else:
                p["roll_flip"] += ("; mounted by 4 M2 button-head screws through side bosses into brass M2 x 3 heat-set inserts in the "
                                   "shin frame's side walls (cover_mounts)")
        if p["name"] in frame_rows:
            p.update(frame_rows[p["name"]])
    gone = [p["name"] for p in man["parts"] if p["name"][2:].startswith("Shin_carrier_shell_shin_back")]
    new_names = {r["name"] for r in screw_rows}
    man["parts"] = [p for p in man["parts"] if p["name"] not in gone and p["name"] not in new_names
                    and not p["name"][2:].startswith("shin_back_cover_PA2")
                    and not p["name"][2:].startswith("shin_back_cover_cap_")
                    and p["name"][2:] != "shin_back_hard_cover_steel_sleeves"] + screw_rows
    R.VARIANT.write_text(json.dumps(man, indent=1) + "\n")
    rep = dict(plane_shin_frame=dict(c=round(c, 2), q=round(q, 2), radial_c=round(c_radial, 2), cut_deg=COVER_CUT_DEG,
                                     note="cover kept below z = c + q y (shin frame, mm); radial_c: through the knee axis"),
               knee_range_deg=list(KNEE_RANGE), in_the_way_before_mm3=round(before, 1),
               thigh_hardware_closest_mm=round(float(dmin.min()), 2),
               volume_before_mm3=round(cov.volume(), 1), volume_after_mm3=round(float(mm.volume), 1),
               voxel_clean=dict(pitch_mm=VOX_H, radius_mm=VOX_R, faces=VOX_FACES, volume_change_mm3=round(vol_clean - vol_trim, 2)),
               deburr=dict(edges_trimmed=n_deburr, width_mm=DEBURR_W, volume_removed_mm3=round(vol_mounted - vol_deburred, 2)),
               print_trims=dict(trims, volume_removed_mm3=round(vol_deburred - float(mm.volume), 2)),
               lower_edge_z=COVER_Z_LOW,
               top_edge_z_at_y={f"{y}": round(c + q * y, 1) for y in (8.3, 15, 20, 25, 29.4)},
               old_mount_screw_centre_above_cut_mm=old_mounts, removed_parts=gone,
               mounts=dict(sites=sites, frame=frame_rep, screws=[r["name"] for r in screw_rows]),
               fragments=len(parts), parts=out, front_cover=front_rep, cap=cap_rep, seconds=round(time.time() - t0, 1))
    R.merge("shin_back_cover_trim", rep)
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------ checks
def torso_shell(n, p):
    """Core (torso) shell parts: center_front_shell, center_back_shell and their fittings, chest indicator, cowl."""
    return n.startswith("center_") or (p.get("owning_link") == "torso" and p.get("role") == "body_shell")


def check():
    import itertools
    t0 = time.time()
    body = kit.base(R.VARIANT)
    shells = [n for n in body.parts if n[2:] in ("thigh_shell_front", "thigh_shell_back")]
    others = {n: p for n, p in kit._hip_parts(body).items()
              if p["owning_link"] not in ("R_roll_link",) and n not in shells and not n.startswith("L_thigh_shell")}
    others.update({n: body.parts[n] for n in body.parts if n.startswith("L_thigh_shell")})
    # the static core (torso) shell is cut at z 271 for now and redesigned next (owner D-12, 2026-11-17): left out of the check
    excluded = sorted(n for n, p in others.items() if torso_shell(n, p))
    others = {n: p for n, p in others.items() if n not in excluded}
    # exact pre-filter: the poses move only the right leg, so every other part is static; the shell stays inside the ball
    # about C (yaw / pitch / roll axes) that holds it at standing, so a static part wholly outside that ball can never touch
    # it (keeps the check light: closing far torso / arm / head shells cost > 6 GB)
    C = np.array([59.0, 2.0, 219.0])
    def bound(v):   # |q(p) - C| <= |p - A| + |A - C|, A = p's foot on the roll axis (y through x 56, z 190): roll turns about A
        A = np.c_[np.full(len(v), B.RF_AX), v[:, 1], np.full(len(v), B.RF_AZ)]
        return float((np.linalg.norm(v - A, axis=1) + np.linalg.norm(A - C, axis=1)).max())
    reach = max(bound(body.mesh(n).vertices) for n in shells if n.startswith("R_"))
    moving = {"R_yaw_link", "R_pitch_link", "R_shin", "R_ankle_pitch", "R_foot", "R_ankle_roll"}
    def far(p):
        b = np.array(p["bounds_mm"]); return float(np.linalg.norm(np.clip(C, b[0], b[1]) - C)) > reach + 8.0   # margin: left-leg standing roll -2.68 deg vs neutral bounds
    others = {n: p for n, p in others.items() if p["owning_link"] in moving or not far(p)}
    print(f"{len(others)} parts within reach {reach:.1f} mm of C or on the moving right leg", flush=True)
    quick = "--quick" in sys.argv          # owner waiting (2026-11-17): decimated meshes, the 151 realistic poses only

    def dec(m, faces):
        if not quick or len(m.faces) <= faces:
            return m
        d = m.simplify_quadric_decimation(face_count=faces)
        return d if kit.mf(d).status().name == "NoError" else m
    mfs = {n: kit.mf(dec(body.mesh(n), 8000)) for n in shells}
    om = {}
    for n in others:
        try:
            om[n] = kit.mf(dec(R.closed(body, n), 3000))
        except Exception:  # noqa: BLE001
            pass
    link = {n: body.parts[n]["owning_link"] for n in list(mfs) + list(om)}
    R_sh = [n for n in shells if n.startswith("R_")]

    def overlaps(q):
        T = {l: body.link_T(l, q)[:3, :4] for l in set(link.values())}
        res = {}
        for a in R_sh:
            pa = mfs[a].transform(T[link[a]]); ba = np.array(pa.bounding_box()).reshape(2, 3)
            for b, g in om.items():
                pb = g.transform(T[link[b]]); bb = np.array(pb.bounding_box()).reshape(2, 3)
                if np.any(ba[1] < bb[0]) or np.any(bb[1] < ba[0]):
                    continue
                v = (pa ^ pb).volume()
                if v > 0.5:
                    res[(a, b)] = v
        return res
    q0 = {**body.standing, **dict(zip(R.J, (0.0,) * 4))}
    base = overlaps(q0)
    fam = {}
    import resource
    for i, (f, p, _) in enumerate(list(R.library_poses()) + ([] if quick else [("all combinations", g, True) for g in R.GRID])):
        if i % 10 == 0:
            print(f"pose {i}: {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
        o = overlaps({**body.standing, **dict(zip(R.J, map(float, p)))})
        for k, v in o.items():
            d = v - base.get(k, 0.0)
            if d > 2.0:
                r = fam.setdefault(f, {}).setdefault(f"{k[0]} x {k[1]}", dict(max_new_mm3=0.0, poses_over_20mm3=0, worst_pose=None))
                r["poses_over_20mm3"] += d > 20.0
                if d > r["max_new_mm3"]:
                    r["max_new_mm3"], r["worst_pose"] = round(d, 1), [round(float(x), 1) for x in p]
    # wall offset from the covered parts: distance from inner-surface samples of the shell to the covered parts
    import trimesh
    cov = trimesh.util.concatenate([body.mesh(n) for n in COVERED if n in body.parts])
    # distances by KD-tree over dense surface samples of the covered parts (trimesh closest_point took > 6 GB);
    # error <= the sample spacing, reported as offset_resolution_mm
    from scipy.spatial import cKDTree
    S = np.vstack([cov.vertices, trimesh.sample.sample_surface(cov, 600000)[0]])
    tree = cKDTree(S)
    spacing = float(np.sqrt(cov.area / 600000))
    offs = {"offset_resolution_mm": round(spacing, 2)}
    for n in R_sh:
        m = body.mesh(n)
        P, fi = trimesh.sample.sample_surface(m, 20000)
        inward = -m.face_normals[fi]
        facing = np.einsum("ij,ij->i", inward, (np.c_[np.full(len(P), CENTRE[0]), np.full(len(P), CENTRE[1]), P[:, 2]] - P)) > 0
        P = P[facing & (P[:, 2] > 150.0)]                      # inner wall above the knee end
        d = tree.query(P)[0]
        offs[n] = dict(min_mm=round(float(d.min()), 2), p10_mm=round(float(np.percentile(d, 10)), 2),
                       median_mm=round(float(np.median(d)), 2), share_within_3mm_pct=round(100 * float((d <= 3.0).mean()), 1))
    rep = dict(excluded_torso_shell_parts=excluded, standing_overlap_mm3={f"{a} x {b}": round(v, 1) for (a, b), v in base.items()},
               new_overlap_by_family=fam, inner_wall_offset_from_covered_parts=offs,
               poses=dict(library_incl_paths=len(R.library_poses()), range_combinations=0 if quick else len(R.GRID)),
               quick=quick,
               seconds=round(time.time() - t0, 1),
               method="closed meshes (manifold3d exact mesh booleans); shells vs every hip-region part not on R_roll_link "
                      "(left leg, shin covers, battery cradle and cells, arms; the core torso shell is excluded, D-12); new overlap vs standing")
    R.merge("thigh_shell_check_quick" if quick else "thigh_shell_check", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "new_overlap_by_family"}, indent=1))
    for f, rows in fam.items():
        for k, r in rows.items():
            print(f"  {f:30s} {k:70s} {r['max_new_mm3']:8.1f} mm3 ({r['poses_over_20mm3']}) {r['worst_pose']}")


if __name__ == "__main__":
    {"build": build, "check": check, "shin-cover": shin_cover, "fit-surface": fit_surface}[sys.argv[1]]()
