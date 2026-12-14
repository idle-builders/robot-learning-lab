"""Leg shell: the whole right leg's covers as ONE parametric surface from the hip down to the foot, the arm shell's recipe
(owner 2026-12-04, T-zqs8fr: "the arm is such a beautiful shell cover from shoulder to hand, we want exactly like that.
we fixed the top around the hip. now let's design it down to the foot").

Step 1 (this file today): the master surface only, its fit and its look. Cutting it into covers at the knee seam (as the
arm's elbow: sectors and a disc about the knee axis), the front / back split and the mounts come after the owner's look.

The master is design_kit.shell.Sweep (docs/design/design-kit.md section 2): planar superellipse sections, horizontal (tilt
0), centres on a vertical spine, every column one natural cubic spline over the chord length (C2). U = +x (a_out outboard,
a_in inboard), V = -y (b_front front, b_back back). The built surface adds a C2 medial offset to the a_in spline.

  rim, S top     the approved hip top (owner 2026-12-04, round 3: "the top is fine like this now"): x 40 .. 72, y -22 .. 35.2,
                 exponent 8 (straight walls); fixed
  thigh .. ankle fitted (least section area + smoothness + rounder exponents, every requirement point inside with its need)
  bottom         open just above the ankle (as the arm above the hand)

  .venv/bin/python -B robot/body/leg/leg_shell.py fit       # fit the base stations before the medial offset
  .venv/bin/python -B robot/body/leg/leg_shell.py form OUT.png   # render the master surface on the leg
Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body"))
from checks import bodylib as F  # noqa: E402
from design_kit import shell as K  # noqa: E402

MANIFEST = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # the body it is fitted on (read)
WALL = 2.1            # as the thigh shell (5 lines of 0.42)
GAP = 1.5             # optional static allowance used for the original station fit
RUN_CLEAR = 1.5       # moving pairs
KNEE = np.array([52.0, 4.0, 123.0])     # knee axis point (manifest R_knee origin; axis along x)
ANKLE_Z = 61.0
TOP_Z = 200.0
#                name       centre x, y, z           tilt  a_out  a_in   b_fr   b_bk   n
STATIONS = (("rim",       (55.0, 6.0, 200.0),        0.0, 17.00, 15.00, 28.60, 30.50, 4.00),
            ("hip",       (55.0, 6.0, 193.0),        0.0, 17.00, 15.00, 28.70, 31.00, 4.00),
            ("S top",     (54.5, 6.0, 184.0),        0.0, 22.00, 15.00, 28.80, 31.50, 4.00),
            ("thigh",     (54.0, 6.0, 160.0),        0.0, 29.08, 28.98, 34.76, 27.90, 3.60),
            ("knee top",  (53.0, 5.0, 138.0),        0.0, 31.34, 34.86, 31.58, 28.00, 3.08),
            ("knee",      (52.5, 4.5, 123.0),        0.0, 32.21, 36.05, 29.81, 29.91, 2.94),
            ("calf",      (52.5, 4.5, 95.0),         0.0, 33.38, 35.16, 26.31, 24.86, 3.12),
            ("ankle top", (51.0, 4.0, 50.0),         0.0, 36.00, 32.03, 22.00, 22.00, 3.07))
# fitted 2026-12-04, form 2 (as the arm: round sections, exponent 2.6-3.4, depth >= 22 per side, smooth 1600; rim and S top fixed)
# form 4 (owner approved 2026-12-05): the top widened where no neighbour reaches it in the library poses (owner 2026-12-04: "the parts that can be changed
# without leading to collision feel free to change if it makes it more look like a leg"): at the back (b_back 30.5 .. 31.5)
# and outboard below z 193; above it the outboard wall stays at the approved x 72 (the Stage 5 cross bar between the arms
# comes in to x 72.4 from z 193.5 at roll -45), inboard at the approved 15 mm.
# thigh refitted alone 2026-12-05 (the others fixed): with form 4's top the Stage 4 bracket came 1.7 mm inside the need at z 170-180
# thigh back 35.46 -> 27.90 (n 2.60 -> 3.60: the flatter back leaves the rear posts at x 46 / 66 room for the 1 mm shop sleeve) and knee top back 32.69 -> 28.00 (owner 2026-12-05/06, knee fully bent: the thigh
# and the shin cover "should really meet at one exact point"): below the fixed top the back runs in a straight line to the shin
# back cover's corner at 95 deg (y 33.5, z 150.6), within 0.7 mm. The squarer section keeps the inboard-back corner over the
# thigh roll-flip, which stays the tightest point (S4_RELIEF thins the wall there, as before).
FIXED = ("rim", "hip", "S top")
RIM_C = (55.0, 6.0)   # rim angles about this point: 0 = outboard (+x), -90 = front (-y), +90 = back, 180 = inboard
# top rim height per angle (deg, z): the lowest neighbour point inside the skin over the library poses, less 1.5 mm, as one
# periodic cubic spline; the front dips where the hip piece and core front swing in at deep flexion (a hip crease)
RIM_Z = ((-180, 196.0), (-150, 196.0), (-135, 196.5), (-120, 193.0), (-105, 188.5), (-90, 188.5), (-75, 190.0),
         (-60, 190.5), (-45, 196.5), (-30, 200.0), (0, 200.0), (60, 200.0), (120, 200.0), (150, 199.0), (165, 197.5))
# Knee seam, as the arm's elbow (arm_shell.py ELB), mirrored: the shin turns back. phi about the knee axis (x) from straight
# down toward the front (-y). The thigh part keeps the sector phi_tf .. phi_tb + 360 (front, over the top, to the back)
# outside R_s; the shin part keeps phi_sb .. phi_sf and the disc inside R_d (on its side walls). At the front the seam is
# tight (phi_tf - phi_sf); at the back the thigh is cut parallel to the shin's edge at full flexion (BACK_GAP, below).
KNEE_SEAM = dict(phi_sf=83.5, phi_tf=90.0, phi_sb=-39.0, R_d=20.0, R_s=21.5)
# phi_sb -39: the shin back cover's radial top-back plane (thigh_shell.bom.yaml COVER_CUT_DEG -51 from horizontal)
FIT = dict(smooth=400.0, n_pref=2.6, n_weight=0.5, w_min=8.0, w_max=45.0, n_min=2.05, n_max=8.0)


# Medial slim at the knee (owner 2026-12-13: "make the knee slimmer on the medial side"): the inboard half-width a_in is
# MEDIAL_SLIM depth less over z_full, fading to nothing at z_fade with quintic smoothsteps (C2, as the spline). It is a
# term on the a_in column, not a station change: the natural spline is global, and new knot values rippled 0.3-1.0 mm
# outward over the calf (z 55-90) and 0.4 mm over the thigh (z 165-170). Outside z_fade the surface is the stations' own;
# a_out (the lateral wall) is never touched. The lower fade is zero at z 95 and takes 0.54 mm off a_in at z 100, within
# the shin frame's tight medial band (z 90-100). The 32 mm upper fade keeps the medial outline rising (a 14 mm fade, to
# z 150, gave a 1.2 mm outward wobble at z 145). At the roll-flip lug's z 151-157, the cut in a_in tapers from 0.79 to
# 0.10 mm. The thigh shell's S4_RELIEF band (thigh_shell.bom.yaml) clears the lug.
MEDIAL_SLIM = dict(depth=3.5, z_fade=(95.0, 162.0), z_full=(112.0, 130.0))


def medial_slim(z):
    """mm taken off a_in at heights z (MEDIAL_SLIM)."""
    z = np.asarray(z, float)
    (f0, f1), (u0, u1) = MEDIAL_SLIM["z_fade"], MEDIAL_SLIM["z_full"]
    q = lambda s: (lambda c: c ** 3 * (10.0 - 15.0 * c + 6.0 * c * c))(np.clip(s, 0.0, 1.0))  # noqa: E731
    return MEDIAL_SLIM["depth"] * np.minimum(q((z - f0) / (u0 - f0)), q((f1 - z) / (f1 - u1)))


class LegSweep(K.Sweep):
    """The leg master: design_kit.shell.Sweep with the medial slim on the a_in column."""

    def with_stations(self, stations):
        return LegSweep(stations, tilt_axis=self.tilt_axis, up=self.up, u_ref=self.u_ref, cap=self.cap, wall=self.wall)

    def frames(self, t):
        C, U, V, N, prm = super().frames(t)
        prm = prm.copy()
        prm[:, 1] -= medial_slim(C[:, 2])
        return C, U, V, N, prm


def sweep(st=None, *, slim=True):
    sweep_type = LegSweep if slim else K.Sweep
    return sweep_type(st or STATIONS, tilt_axis=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0), u_ref=(1.0, 0.0, 0.0), cap=None, wall=WALL)


def rim_z(deg):
    from scipy.interpolate import CubicSpline
    k = np.array(sorted(RIM_Z), float)
    d, z = np.r_[k[:, 0], k[0, 0] + 360.0], np.r_[k[:, 1], k[0, 1]]
    return CubicSpline(d, z, bc_type="periodic")(np.mod(np.asarray(deg, float) - d[0], 360.0) + d[0])


def rim_cutter():
    """Everything above the rim: a cylinder about RIM_C whose floor is warped to rim_z(angle)."""
    import manifold3d as M
    c = M.Manifold.cylinder(1.0, 120.0, 120.0, 180).refine(12)

    def w(v):
        v = np.array(v, float); a = np.degrees(np.arctan2(v[:, 1], v[:, 0])); z0 = rim_z(a)
        return np.c_[v[:, 0] + RIM_C[0], v[:, 1] + RIM_C[1], z0 + v[:, 2] * (330.0 - z0)]
    return c.warp_batch(w)


BOTTOM_C = (52.5, 4.5)  # bottom edge angles about this point (as RIM_C: 0 outboard, -90 front, +90 back, 180 inboard)
# [(deg, z)]: the shin covers' bottom edge as one periodic cubic spline; None = level at the z_low given. Owner 2026-12-05
# ("collision around the foot": the shin back cover x the ankle coupler at ankle pitch 25; the pose library never moves the
# ankle). Measured over ankle pitch -25..25 x roll -20..20, the parts that come within 1.5 mm of the covers (the coupler's
# side cheeks, 0.4 mm inside the side walls at every pose, left out): back corners up to z 59.3 (+35 deg) / 58.6 (+145),
# between them 53.6-57.9; front (the foot roll case) up to 51.3 at -125. The back edge one level arc at 60.5, the front 53.3.
BOTTOM_Z = ((-180, 52.5), (-165, 52.5), (-145, 52.8), (-125, 53.3), (-105, 52.8), (-85, 52.5), (-60, 52.5), (-35, 52.5),
            (-15, 52.5), (-5, 52.5), (5, 53.2), (14, 57.8), (22, 61.3), (30, 61.7), (45, 61.7), (60, 61.7), (90, 61.7),
            (120, 61.7), (135, 61.7), (150, 61.7), (158, 61.3), (166, 57.8), (175, 53.2))


def bottom_z(deg):
    from scipy.interpolate import CubicSpline
    k = np.array(sorted(BOTTOM_Z), float)
    d, z = np.r_[k[:, 0], k[0, 0] + 360.0], np.r_[k[:, 1], k[0, 1]]
    return CubicSpline(d, z, bc_type="periodic")(np.mod(np.asarray(deg, float) - d[0], 360.0) + d[0])


def floor_cutter():
    """Everything below the bottom edge: a cylinder about BOTTOM_C whose top is warped to bottom_z(angle)."""
    import manifold3d as M
    c = M.Manifold.cylinder(1.0, 120.0, 120.0, 180).refine(12)

    def w(v):
        v = np.array(v, float); z1 = bottom_z(np.degrees(np.arctan2(v[:, 1], v[:, 0])))
        return np.c_[v[:, 0] + BOTTOM_C[0], v[:, 1] + BOTTOM_C[1], -10.0 + v[:, 2] * (z1 + 10.0)]
    return c.warp_batch(w)


def skin(st=None, z_low=None, wall=False):
    """The outer skin as a manifold (wall=True: the shell wall, outer less inner), cut at the rim (and optionally below z_low)."""
    outer, inner = sweep(st).master()
    m = K.to_manifold(outer)
    m = (m - K.to_manifold(inner) if wall else m) - rim_cutter()
    return m.trim_by_plane([0.0, 0.0, 1.0], z_low) if z_low is not None else m


def _wedge_x(phi0, phi1, x0=-20.0, x1=140.0):
    return K.to_manifold(K.seam_sector(KNEE, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0), phi0, phi1, x0, x1))


def _cyl_x(r, x0=-20.0, x1=140.0):
    return K.to_manifold(K.seam_cylinder([x0, KNEE[1], KNEE[2]], [x1, KNEE[1], KNEE[2]], r))


# The thigh's back edge is a straight cut parallel to the shin back cover's straight edge at full flexion, BACK_GAP off it
# (owner 2026-12-06: "the blue shell should also have an straight line cut out like the calf shell, and those straight lines
# should be parallel once full curled at the knee"; the thigh and shin shells "should really meet at one exact point"). The
# shin cover's edge is its seam plane phi_sb, which at knee 95 lies at phi_sb - 95 in the thigh frame; a plane through the
# knee axis turning away from a parallel plane only opens the gap, so 95 deg is the closest approach.
BACK_GAP = 1.0


def _back_cut():
    """Half-space on the thigh side of the plane parallel to the shin cover's edge at knee 95, BACK_GAP off it (manifold)."""
    a = np.radians(KNEE_SEAM["phi_sb"] - 95.0)            # phi from straight down toward the front
    d = np.array([-np.sin(a), -np.cos(a)])                  # (y, z) direction of the edge from the knee axis
    n = np.array([d[1], -d[0]])                            # normal toward the shin cover
    if n @ np.array([0.0, 1.0]) > 0:
        n = -n
    big = 400.0
    box = trimesh.creation.box(extents=[big, big, big])
    box.apply_translation([0.0, 0.0, big / 2.0])           # the half-space z' > 0
    R = np.eye(4); R[1:3, 1:3] = np.c_[d, -n]              # y' -> edge direction, z' -> away from the cover
    R[1:3, 3] = KNEE[1:] - n * BACK_GAP
    box.apply_transform(R); box.apply_translation([KNEE[0], 0.0, 0.0])
    return K.to_manifold(box)


def thigh_region():
    """What the thigh part keeps of the leg (manifold): its sector about the knee axis outside R_s, cut at the back by the
    plane parallel to the shin cover's edge at full flexion."""
    S = KNEE_SEAM
    return (_wedge_x(S["phi_tf"], 270.0) - _cyl_x(S["R_s"])) ^ _back_cut()


def shin_region():
    """What the shin part keeps (manifold, standing): its sector about the knee axis and the disc inside R_d."""
    S = KNEE_SEAM
    return _wedge_x(S["phi_sb"], S["phi_sf"]) + _cyl_x(S["R_d"])


def knee_split(st=None, z_low=ANKLE_Z - 11.0):
    """The shell wall cut at the knee seam -> (thigh part, shin part) as manifolds (no mounts yet)."""
    w = skin(st, z_low=z_low, wall=True)
    return w ^ thigh_region(), w ^ shin_region()


def shin_halves(split_y, z_low, st=None):
    """The shin part of the wall split front (y < split_y[0]) / back (y > split_y[1]) above z_low -> trimesh (front, back),
    leg frame at standing (= the shin frame at knee 0)."""
    w = skin(st, z_low=z_low, wall=True) ^ shin_region()
    if BOTTOM_Z:
        w = w - floor_cutter()
    big = 300.0
    fr = w ^ K.to_manifold(trimesh.creation.box(bounds=[[-big, -big, z_low], [big, split_y[0], big]]))
    bk = w ^ K.to_manifold(trimesh.creation.box(bounds=[[-big, split_y[1], z_low], [big, big, big]]))
    return K.to_trimesh(fr), K.to_trimesh(bk)


def knee_views(out, qs=(0.0, 45.0, 95.0)):
    """The two parts on the leg at knee flexion qs, from the outboard side and from behind (thigh part blue, shin part orange)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from checks import core as CC
    b = CC.load_body(MANIFEST); body = F.Body(json.loads(MANIFEST.read_text()))
    th, sh = (K.to_trimesh(m) for m in knee_split())
    skip = ("thigh_shell", "shin_front_hard_cover", "shin_back_hard_cover", "screw", "nut", "PA2", "M3x", "M2x", "washer", "sleeve", "_shims")
    names = [k for k, p in body.parts.items() if p.get("mesh") and not k.startswith("L_") and not any(x in k for x in skip)
             and p.get("owning_link") in ("R_roll_link", "R_shin", "R_ankle_pitch", "R_foot", "R_ankle_roll")]
    L = np.array([0.35, -0.75, 0.55]); L /= np.linalg.norm(L)
    views = (("outboard side (+x)", (1, 0, 0)), ("back 3/4", (0.5, 0.85, 0.15)))
    f, a = plt.subplots(len(views), len(qs), figsize=(8 * len(qs), 8 * len(views)), dpi=80)
    for j, q in enumerate(qs):
        qq = {**b.standing, "R_knee": q}
        T0 = np.linalg.inv(b.link_T("R_roll_link", qq)); Tsh = T0 @ b.link_T("R_shin", qq)
        ms = []
        for n in names:
            t = body.mesh(n).copy(); t.apply_transform(T0 @ b.link_T(body.parts[n]["owning_link"], qq))
            ms.append((t, np.array((body.parts[n].get("color") or [170, 170, 170])[:3]) / 255.0))
        s2 = sh.copy(); s2.apply_transform(Tsh @ np.linalg.inv(b.link_T("R_shin", {**b.standing, "R_knee": 0.0})) @ b.link_T("R_roll_link", {**b.standing, "R_knee": 0.0}))
        ms += [(th, np.array([0.18, 0.42, 0.8])), (s2, np.array([0.93, 0.6, 0.25]))]
        for i, (nm, v) in enumerate(views):
            ax = a[i, j]
            v = np.array(v, float); v /= np.linalg.norm(v); r = np.cross([0, 0, 1.0], v); r /= np.linalg.norm(r); u = np.cross(v, r)
            P, C, D = [], [], []
            for t, c in ms:
                tri = t.vertices[t.faces]; nn = t.face_normals; fm = nn @ v > 0
                P.append(np.stack([tri[fm] @ r, tri[fm] @ u], -1)); C.append(np.clip(c[None] * (0.35 + 0.65 * np.clip(nn[fm] @ L, 0, 1))[:, None], 0, 1))
                D.append((tri[fm] @ v).mean(1))
            P, C, D = np.concatenate(P), np.concatenate(C), np.concatenate(D); o = np.argsort(D)
            ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors="none", antialiased=False))
            c0 = KNEE + [0, 0, 5.0]; ax.set_xlim(c0 @ r - 95, c0 @ r + 95); ax.set_ylim(c0 @ u - 95, c0 @ u + 95)
            ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"knee {q:g} deg: {nm}", fontsize=15)
    f.suptitle("Knee seam as the arm's elbow: thigh part (blue) outside R_s in its sector, shin part (orange) in its sector + disc", fontsize=16)
    f.tight_layout(); f.savefig(out); print(out)


def _pts(body, names, n=3000):
    out = []
    for k in names:
        try:
            m = body.mesh(k)
        except Exception:  # noqa: BLE001
            continue
        out.append(np.vstack([m.vertices, trimesh.sample.sample_surface(m, n, seed=1)[0]]))
    return np.vstack(out) if out else np.zeros((0, 3))


def _link_parts(body, link):
    return [k for k, p in body.parts.items() if p.get("owning_link") == link and p.get("mesh") and p.get("role") != "body_shell"
            and not any(x in k for x in ("hard_cover", "thigh_shell", "shin_back_cover", "Thigh_carrier_shell", "Thigh_rear_carrier_shell"))]


def requirements(body):
    """Point sets the master must hold, each with its radial need (mm): the thigh's parts below the fixed top and the
    shin's parts (each GAP + WALL, static at standing); the swept knee comes with the seam (step 2)."""
    th = _pts(body, _link_parts(body, "R_roll_link"))
    th = th[(th[:, 2] < 186.0) & (th[:, 2] > 100.0)]
    sh = _pts(body, _link_parts(body, "R_shin"))
    sh = sh[sh[:, 2] > 44.0]
    return {"thigh: roll-link parts (static)": (th, GAP + WALL), "shin: shin parts (static)": (sh, GAP + WALL)}


def fit(verbose=True):
    body = F.Body(json.loads(MANIFEST.read_text()))
    S = sweep(slim=False)  # The spline fitter optimizes the base station columns.

    def bounds(i, c):
        return (FIT["n_min"], FIT["n_max"]) if c == 4 else (FIT["w_min"], FIT["w_max"])
    V, r, m = S.fit(requirements(body), bounds, fixed=FIXED, smooth=FIT["smooth"], n_pref=FIT["n_pref"], n_weight=FIT["n_weight"])
    if verbose:
        print(f"base station fit: {r.message}; worst margin {m.min():.3f} mm over {len(m)} points before the medial offset")
        print(S.stations_text(V))
    return V


def form(out):
    """Renders of the master surface (outer skin, cut at the top rim) on the posed leg: front, side, back, 3/4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    body = F.Body(json.loads(MANIFEST.read_text()))
    sk = K.to_trimesh(skin())
    skip = ("thigh_shell", "shin_front_hard_cover", "shin_back_hard_cover", "screw", "nut", "PA2", "M3x", "M2x", "washer", "sleeve", "_shims")
    ms = []
    for k, p in body.parts.items():
        if not p.get("mesh") or any(s in k for s in skip) or k.startswith("L_"):
            continue
        b = np.array(p.get("bounds_mm") or [[0, 0, 0], [0, 0, 0]])
        if b[1][2] < 0 or b[0][2] > 300 or b[1][0] < 0 or b[0][0] > 130:
            continue
        try:
            ms.append((body.mesh(k), np.array((p.get("color") or [170, 170, 170])[:3]) / 255.0))
        except Exception:  # noqa: BLE001
            pass
    ms.append((sk, np.array([0.18, 0.42, 0.8])))
    L = np.array([0.35, -0.75, 0.55]); L /= np.linalg.norm(L)
    views = (("front (-y)", (0, -1, 0)), ("outboard side (+x)", (1, 0, 0)), ("back (+y)", (0, 1, 0)), ("front-outboard 3/4", (0.7, -0.7, 0.2)))
    f, a = plt.subplots(1, 4, figsize=(26, 11), dpi=90)
    for ax, (nm, v) in zip(a, views):
        v = np.array(v, float); v /= np.linalg.norm(v); r = np.cross([0, 0, 1.0], v); r /= np.linalg.norm(r); u = np.cross(v, r)
        P, C, D = [], [], []
        for t, c in ms:
            tri = t.vertices[t.faces]; nn = t.face_normals; fm = nn @ v > 0
            P.append(np.stack([tri[fm] @ r, tri[fm] @ u], -1)); C.append(np.clip(c[None] * (0.35 + 0.65 * np.clip(nn[fm] @ L, 0, 1))[:, None], 0, 1))
            D.append((tri[fm] @ v).mean(1))
        P, C, D = np.concatenate(P), np.concatenate(C), np.concatenate(D); o = np.argsort(D)
        ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors="none", antialiased=False))
        c0 = np.array([55.0, 5.0, 130.0]); ax.set_xlim(c0 @ r - 110, c0 @ r + 110); ax.set_ylim(c0 @ u - 110, c0 @ u + 110)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(nm, fontsize=14)
    f.suptitle("Leg master surface (blue, one parametric skin, hip top as approved) on the leg at standing", fontsize=16)
    f.tight_layout(); f.savefig(out); print(out)


YELLOW = "R_hip_pitch_to_roll_roll_flip"


def overlaps(st=None):
    """Overlap (mm3, exact) of the shell wall above z 150 with the parts of other links in every library pose; worst pose per
    part. The Stage 5 arms are left out in their y bands (the wall gets squared slots there, thigh_shell.arm_slots)."""
    import manifold3d as M
    from checks import core as CC
    sys.path.insert(0, str(HERE))
    import build_upper_hip_connectors as B
    clear = 1.5
    bands = [(B.RF_ARM_F[0] - B.RF_ARM_THICKEN - clear, B.RF_ARM_F[2] + clear), (B.RF_ARM_R[0] - clear, B.RF_ARM_R[2] + B.RF_ARM_THICKEN + clear)]
    cut = None
    for y0, y1 in bands:
        bx = K.to_manifold(trimesh.creation.box(bounds=[[-100, y0, 0], [250, y1, 400]]))
        cut = bx if cut is None else cut + bx
    b = CC.load_body(MANIFEST); body = F.Body(json.loads(MANIFEST.read_text()))
    o = skin(st, z_low=150.0, wall=True)
    ylink = body.parts[YELLOW]["owning_link"]
    nb = [k for k, p in body.parts.items() if p.get("mesh") and p.get("owning_link") not in ("R_roll_link", "R_shin", "R_foot", None)
          and not k.startswith("L_") and (p.get("bounds_mm") or [[0, 0, 0]])[0][2] > 120 and "thigh_shell" not in k] + ["L_thigh_shell_front", "L_thigh_shell_back"]
    worst = {}
    for lab, _, q in CC.pose_set(b, "library"):
        qq = {**b.standing, **q}; Ts = b.link_T("R_roll_link", qq)
        for n in nb:
            try:
                t = body.mesh(n).copy()
            except Exception:  # noqa: BLE001
                continue
            t.apply_transform(np.linalg.inv(Ts) @ b.link_T(body.parts[n]["owning_link"], qq))
            if t.bounds[1][2] < 150 or t.bounds[0][2] > 202:
                continue
            t.merge_vertices()
            tm = M.Manifold(M.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
            v = ((o ^ tm) - cut).volume() if body.parts[n]["owning_link"] == ylink else (o ^ tm).volume()
            if v > worst.get(n, (0.0, ""))[0]:
                worst[n] = (v, lab)
    for n, (v, lab) in sorted(worst.items(), key=lambda x: -x[1][0]):
        print(f"{n}: {v:.1f} mm3 at {lab}")
    print("free" if not worst else f"{len(worst)} parts overlap somewhere")


if __name__ == "__main__":
    {"fit": lambda: fit(), "form": lambda: form(sys.argv[2]), "overlaps": lambda: overlaps(), "knee": lambda: knee_views(sys.argv[2])}[sys.argv[1]]()
