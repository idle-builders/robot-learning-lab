"""Leg shell: the whole right leg's covers as ONE parametric surface from the hip down to the foot, the arm shell's recipe
(owner 2026-12-04, T-zqs8fr: "the arm is such a beautiful shell cover from shoulder to hand, we want exactly like that.
we fixed the top around the hip. now let's design it down to the foot").

This file holds the master surface, its rim / floor cutters, and the knee-seam regions (thigh_region, shin_region,
shin_halves) that thigh_shell.py builds into covers. The earlier fit and look commands are in Git history before 2026-12-25.

The master is design_kit.shell.Sweep (docs/design/design-kit.md section 2): planar superellipse sections, horizontal (tilt
0), centres on a vertical spine, every column one natural cubic spline over the chord length (C2). U = +x (a_out outboard,
a_in inboard), V = -y (b_front front, b_back back). The built surface adds a C2 medial offset to the a_in spline.

  rim, S top     the approved hip top (owner 2026-12-04, round 3: "the top is fine like this now"): x 40 .. 72, y -22 .. 35.2,
                 exponent 8 (straight walls); fixed
  thigh .. ankle fitted (least section area + smoothness + rounder exponents, every requirement point inside with its need)
  bottom         open just above the ankle (as the arm above the hand)

Built into the covers by thigh_shell.py: .venv/bin/python -B robot/body/components/parts.py build leg.thigh-shell (and leg.shin-cover).
Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body"))
from checks import bodylib as F  # noqa: E402
from design_kit import shell as K  # noqa: E402

WALL = 2.1            # as the thigh shell (5 lines of 0.42)
KNEE = np.array([52.0, 4.0, 123.0])     # knee axis point (manifest R_knee origin; axis along x)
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
