"""RS05 design kit (T-sy4b26): connector patterns between two actuators alone, at their RS05-body spacing
(docs/design/design-kit-rs05.md section 3). Each pattern is one printed part made of the RS05 grips (hub, back disc,
collar, skirt) and the servo kit's grips (U arms on horn and idler, cheeks on the case faces), joined by smooth blends
(sdf.py), with a pressed sleeve in every clamped printed hole and a screw in every terminal it uses.

    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/kit/patterns.py [--only A1,C2] [--h 0.4]

writes .cache/work/rs05-kit/patterns/ (meshes, one render row per pattern, one sheet per pair) and the light measurements
to robot/body/rs05/kit/patterns.json: mass (PAHT-CF / PETG-CF), width added beyond the actuators along their
axes, how far it leaves the actuators' hull, clearance to each actuator (static, or swept over the joint range for one
that moves against the part), and for every screw its free straight driver length along its axis. patterns_fem.py loads
the same parts. Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import kit_views as KV  # noqa: E402
import rig  # noqa: E402
import sdf as S  # noqa: E402

OUT = ROOT / ".cache/work/rs05-kit/patterns"
REPORT = HERE / "patterns.json"
DENSITY = {"PAHT-CF": 1.06, "PETG-CF": 1.25}          # g/cm3, robot/body/checks/data/materials.json

# fasteners: sleeve (outer r, bore r), head (r, height) of a button head (ISO 7380; M2 as DIN 912)
SLEEVE = {"M2": (1.5, 1.05), "M3": (2.25, 1.55), "M4": (3.0, 2.05)}   # M4: 4.1 x 6 x 4.5, shop_sleeves.json
HEAD = {"M2": (1.9, 2.0), "M3": (2.85, 1.65), "M4": (3.8, 2.2)}
NOTE_M4 = "M4 sleeves 304 A2 4.1 x 6 x 4.5 mm (shop_sleeves.json: eBay.de 358802415154, confirmed 2026-12-09)"
PLATE = 4.0         # grip plates on a face (mm), the kit's 4 mm
HUB_T = 4.5         # driven hub on the RS05 flange
SKIRT_T = 2.4       # skirt wall (thigh shell 2.1, a little more as it carries the grip)
GAP = 0.4           # static gap, a skirt round a drum on its own link
RUN = 1.5           # a part running against a moving neighbour (owner 1.5-2)


# ---------------------------------------------------------------------------------------------- grips
class Part:
    """A connector under construction: the body (smooth blends), reliefs cut from it (room for a moving neighbour), late
    pieces added after the reliefs (a hub on the drum it turns against), then sharp bores and spot faces, and screws."""

    def __init__(self):
        self.body, self.late = None, None
        self.reliefs, self.cuts, self.pads = [], [], []
        self.screws = []          # p (terminal opening), out (toward the head), t (opening to head), seat_offset (opening to sleeve)

    def add(self, f, k=6.0, late=False):
        if late:
            self.late = f if self.late is None else S.union(self.late, f)
        else:
            self.body = f if self.body is None else S.blend(self.body, f, k=k)

    def sdf(self):
        f = S.cut(self.body, *self.reliefs) if self.reliefs else self.body
        if self.late is not None:
            f = S.blend(f, self.late, k=2.0)
            f = S.cut(f, *self.reliefs) if self.reliefs else f
        if self.pads:        # seat pads reach a terminal's land inside the reliefs; sized from the STEP, never cut back
            f = S.blend(f, *self.pads, k=1.0)
        return S.cut(f, *self.cuts) if self.cuts else f

    def screw(self, h, t, act, seat_offset=0.0):
        """Cut a sleeve bore and head spot face for a screw t mm above the terminal opening."""
        th = h["thread"]
        p, o = np.asarray(h["p"], float), np.asarray(h["out"], float)
        self.cuts.append(S.disc(p, o, SLEEVE[th][0], -1.0, t + 0.5, e=0.0))
        self.cuts.append(S.disc(p, o, HEAD[th][0] + 0.5, t, t + 40.0, e=0.0))
        self.screws.append(dict(id=h["id"], act=act, thread=th, p=p, out=o, t=t, seat_offset=seat_offset))


class Obstacle:
    """A named distance field standing in for an actuator in the driver-path measure."""

    def __init__(self, name, f):
        self.name, self.kind, self.f = name, "obstacle", f

    def envelope(self, P, member="case"):
        return self.f(P)


def sector_of(D, centre_dir, half_deg):
    """(a0, a1) of the drum's angle frame for a sector of half width half_deg about a world direction."""
    u, v = D.R[:, 0], D.R[:, 1]
    c = float(np.degrees(np.arctan2(np.asarray(centre_dir) @ v, np.asarray(centre_dir) @ u)))
    return c - half_deg, c + half_deg


def in_sector(ang, a0, a1, margin=0.0):
    d = (ang - a0) % 360.0
    return margin <= d <= (a1 - a0) - margin


def swept_relief(mesh, c, axis, a0, a1, slab, pitch=0.25, pad=RUN, step=2.5):
    """What a part (mesh) on the neighbouring link fills when it turns about the axis (a unit vector along x here)
    through c by a0..a1 deg, within the slab x0..x1, grown by pad: a distance field from the union of its rotated
    cross-sections on a (y, z) grid (conservative across the slab)."""
    from scipy.ndimage import binary_closing, distance_transform_edt
    from trimesh.sample import sample_surface
    V, _ = sample_surface(mesh, 200000, seed=0)
    V = V[(V[:, 0] >= slab[0] - pad) & (V[:, 0] <= slab[1] + pad)]
    c, a = np.asarray(c, float), np.asarray(axis, float) / np.linalg.norm(axis)
    pts = []
    for t in np.radians(np.arange(a0, a1 + 1e-6, step)):
        d = V - c
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        pts.append(d @ R.T + c)
    Q = np.vstack(pts)[:, 1:]
    lo, hi = Q.min(0) - 3 * pad - 2, Q.max(0) + 3 * pad + 2
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    occ = np.zeros(n, bool)
    ij = np.clip(((Q - lo) / pitch).round().astype(int), 0, n - 1)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = binary_closing(occ, iterations=3)
    din = distance_transform_edt(occ) * pitch
    dout = distance_transform_edt(~occ) * pitch
    sd = dout - din - pad

    def f(P):
        q = np.clip(((P[:, 1:] - lo) / pitch).round().astype(int), 0, n - 1)
        inside_box = np.all((P[:, 1:] >= lo) & (P[:, 1:] <= hi), axis=1)
        d2 = np.where(inside_box, sd[q[:, 0], q[:, 1]], 50.0)
        dx = np.maximum(slab[0] - P[:, 0], P[:, 0] - slab[1])
        return np.maximum(d2, dx)
    return f


def hub(P, D, r=17.0, t=HUB_T):
    """Driven hub on the RS05 output: seat r 15 on the flange, r beyond that raised RUN off the ring face."""
    f0 = D.G["face"]
    P.add(S.union(S.disc(D.ax(0), D.a, 15.0, f0, f0 + t, e=0.0), S.disc(D.ax(0), D.a, r, f0 + RUN, f0 + t, e=1.2)), late=True)
    for x in D.dowels:
        P.cuts.append(S.disc(x, D.a, D.G["dowel_r"] + 0.1, -1.0, 3.5, e=0.0))
    for h in D.holes:
        if h["member"] == "output":
            P.screw(h, t, D.name)


def hub_relief(D, r_out=60.0):
    """What a driven part keeps clear of on its own drum: the case + RUN behind the flange face (the case turns)."""
    f0 = D.G["face"]
    return S.union(S.disc(D.ax(0), D.a, D.G["r"] + RUN, D.G["back"] - RUN, f0, e=0.0),
                   S.ring(D.ax(0), D.a, D.G["flange_r"] + 0.1, D.G["r"] + RUN, f0 - 1.0, f0 + RUN, e=0.0))


def back_disc(P, D, r=26.0, t=PLATE, open_r=0.0):
    b = D.G["back"]
    f = S.disc(D.ax(0), D.a, r, b - t, b, e=1.2)
    if open_r:
        f = S.cut(f, S.disc(D.ax(0), D.a, open_r, b - t - 1, b + 1, e=0.0), k=1.5)
    P.add(f, k=4.0)
    for h in D.holes:
        if h["member"] == "back":
            P.screw(h, t, D.name)


def collar(P, D, a0, a1, r=26.0, t=PLATE):
    """Ring annulus (horseshoe a0..a1) on the RS05 front ring; screws at the ring holes inside it."""
    f0 = D.G["face"]
    ring = S.ring(D.ax(0), D.a, D.G["ring_r0"], r, f0, f0 + t, e=1.2)
    P.add(S.inter(ring, S.wedge(D.ax(0), D.a, D.R[:, 0], a0, a1), k=3.0), k=4.0)
    for h in D.holes:
        if h["member"] == "ring" and in_sector(h["ang"], a0, a1, margin=14.0):
            P.screw(h, t, D.name)


def skirt(P, D, a0, a1, z0, z1, ri=None, t=SKIRT_T, k=6.0):
    """A wall of revolution about the drum's axis over a0..a1, from local z0 to z1."""
    ri = D.G["r"] + GAP if ri is None else ri
    ring = S.ring(D.ax(0), D.a, ri, ri + t, z0, z1, e=1.0)
    P.add(S.inter(ring, S.wedge(D.ax(0), D.a, D.R[:, 0], a0, a1), k=3.0) if a1 - a0 < 360 else ring, k=k)


def servo_arm(P, Sv, member, r=12.0, t=PLATE):
    """A U arm on an STS3250 horn or idler: disc r about the output axis, t thick outside the face; 4 x M3."""
    face = Sv.face(member)
    out = Sv.a if member == "horn" else -Sv.a
    c = Sv.ax(face)
    P.add(S.disc(c, out, r, 0.0, t, e=1.2), k=4.0)
    if member == "horn":
        rocker_hole(P, c, out, t)
    for h in Sv.holes:
        if h["member"] == member and not h.get("centre"):
            P.screw(h, t, Sv.name)
    return c, out


def rocker_hole(P, c, out, t):
    """A hole over the horn's central rocker screw (M3 head r 2.85 on the horn face): the screw that holds the horn on
    the spline stays reachable and its head stays out of the part (the body check found it inside D4 and G1)."""
    P.cuts.append(S.disc(c, out, HEAD["M3"][0] + 0.5, -1.0, t + 41.0, e=0.0))


M2_SHOP_LENGTHS = np.arange(1.0, 10.01, 0.5)   # 304 sleeves 3.0 x 2.1, robot/body/checks/data/shop_sleeves.json (M2, confirmed)
PAD_R = 3.0                                      # seat pad round an M2 sleeve: 1.5 sleeve + 1.5 wall; the land is flat to r 3.5


def servo_cheek(P, Sv, face, ids, t=3.0, margin=4.5, z_low=128.0):
    """Cheek on an STS3250 case face (+y horn side / -y idler side): one flat plate, a rounded rectangle round the M2
    terminals used (margin round each), carried down to z_low where it meets the part below. The plate clears the
    highest point of the case STEP in its footprint (the idler face has lugs 1.9 mm above the screw lands); under each
    screw a pad of radius PAD_R reaches down to the screw's land (read from the STEP), so the steel sleeve runs from the
    land to the head in one shop length and the screw's preload goes through steel into the case."""
    hs = [h for h in Sv.holes if h["id"].split(".")[1] == f"case{face}" and int(h["id"].split(".")[-1]) in ids]
    P_ = np.array([h["p"] for h in hs])
    o = hs[0]["out"]
    lo, hi = P_.min(0) - margin, P_.max(0) + margin
    lo[2] = z_low
    ax = int(np.argmax(np.abs(o)))
    V = Sv.meshes()["case"].vertices
    inside = np.all([(V[:, i] >= lo[i]) & (V[:, i] <= hi[i]) for i in range(3) if i != ax], axis=0)
    seat = max(0.0, float(((V[inside] - P_[0]) @ o).max())) if inside.any() else 0.0
    lands = []
    for h in hs:
        d = V - h["p"]
        tt = d @ o
        rr = np.linalg.norm(d - tt[:, None] * o, axis=1)
        lands.append(max(0.0, float(tt[(rr <= PAD_R + 0.3) & (tt > -3.0)].max())))
    land = max(lands)
    L = float(M2_SHOP_LENGTHS[np.searchsorted(M2_SHOP_LENGTHS, seat - land + t - 1e-6)])   # the stack, a shop length
    t = land + L - seat                                                                    # the plate grows to it
    c = 0.5 * (lo + hi) + (seat + 0.5 * t) * o
    half = 0.5 * (hi - lo)
    half[ax] = 0.5 * t
    P.add(S.rbox(c, np.eye(3), half, e=1.2), k=3.0)
    for h in hs:
        if seat - land > 0.05:
            P.pads.append(S.disc(h["p"], o, PAD_R, land, seat + 0.5, e=0.0))
        P.screw(h, land + L, Sv.name, seat_offset=land)


def servo_ear(P, Sv, member, ear_x, ear_z, ear_r=4.0, r=12.0, t=PLATE):
    """A U arm on an STS3250 horn or idler whose outline runs on to an ear (x, z) on its lateral side: the convex hull
    of the arm disc and the ear circle, one flat plate (the arm plane is normal to the servo's axis, y here)."""
    face = Sv.face(member)
    out = Sv.a if member == "horn" else -Sv.a
    c = Sv.ax(face)
    ex, ez = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    w = np.cross(ex, ez)                                   # -y: the plate's thickness runs along w
    s = 1.0 if float(out @ w) > 0 else -1.0
    circ = [(0.0, 0.0, r), (ear_x - c[0], ear_z - c[2], ear_r)]      # in the plate's own (x, z) about c
    t0, t1 = (0.0, t) if s > 0 else (-t, 0.0)
    P.add(S.plate(c, ex, ez, circ, t0, t1, e=1.2), k=3.0)
    if member == "horn":
        rocker_hole(P, c, out, t)
    if member == "idler":
        # The centre boss on the case stands proud of the idler's mounting face.
        P.cuts.append(S.disc(Sv.idler_boss["p"], out, rig.STS["idler_boss_r"] + GAP, -2.0, GAP, e=0.0))
    for h in Sv.holes:
        if h["member"] == member and not h.get("centre"):
            P.screw(h, t, Sv.name)
    return c, out


# ---------------------------------------------------------------------------------------------- the pairs
def pair_A(option):
    """A: knee RS05 output to ankle RS05 case (shin), parallel axes 62 mm apart."""
    K = rig.knee()
    N = rig.ankle("medial" if option in ("A1", "A2") else "lateral")
    P = Part()
    xl = 75.0                                  # the leg's lateral face plane (knee output, ankle lateral face)
    up = np.array([0, 0, 1.0])
    kc, nc = K.ax(0) * [0, 1, 1] + [xl + 2.25, 0, 0], N.ax(0) * [0, 1, 1] + [xl + 2.25, 0, 0]
    side = S.slab([xl, 0, 0], [1, 0, 0], 0.0, PLATE + 0.5)
    if option in ("A1", "A2"):
        # side plate in the lateral plane: the tangent hull of the knee hub circle (r 19) and the ankle disc (r 26)
        P.add(S.inter(S.rcone(kc, nc, 19.0, 26.0), side, k=2.0), k=1.0)
        back_disc(P, N, r=26.0)
        a0, a1 = sector_of(N, up, 125.0)                   # the cup's skirt over all but the bottom 110 deg
        skirt(P, N, a0, a1, N.G["back"] - PLATE + 1.0, N.G["face"] - 2.0, k=3.0)
        if option == "A2":
            # channel: below the knee axis the plate is the full stadium (knee r 27.5, ankle r 26.5) and its outline turns
            # 13 mm medially as a 2.5 mm rim, up to the horizontal through the knee axis; the stadium's top corners there
            # are rounded with a 12 mm blend (about 6 mm radius), so no corners stand out beside the hub (owner 2026-12-08)
            outline = S.inter(S.rcone(kc, nc, 27.5, 26.5), S.half(K.ax(0), [0, 0, 1]), k=12.0)
            P.add(S.inter(outline, side, k=2.0), k=3.0)
            rim = S.inter(S.shell_of(outline, 2.5), S.slab([xl - 13.0, 0, 0], [1, 0, 0], 0.0, 13.0 + PLATE + 0.5), k=2.0)
            P.add(rim, k=3.0)
    else:   # A3 crossing web: knee hub lateral, a web through the gap between the drums, a cup on the medial back face
        P.add(S.inter(S.rcone(kc, np.array([xl + 2.25, 4.0, 92.0]), 19.0, 14.0), side, k=2.0), k=1.0)
        web = S.inter(S.rbox([53.0, 4.0, 92.0], np.eye(3), [26.5, 9.0, 12.0], e=4.0),
                      S.slab([0, 0, 0], [1, 0, 0], 27.0, xl + PLATE + 0.5), k=2.0)
        P.add(web, k=3.0)
        back_disc(P, N, r=26.0)
        a0, a1 = sector_of(N, up, 125.0)
        skirt(P, N, a0, a1, N.G["back"] - PLATE + 1.0, N.G["face"] - 4.0, k=3.0)
    # The A2 rim crosses a housing detail that reaches r 23.58 in the STEP.
    relief_r = 23.7 if option == "A2" else N.G["r"] + GAP
    P.reliefs.append(S.disc(N.ax(0), N.a, relief_r, N.G["back"], N.G["face"] + 0.5, e=0.0))
    P.reliefs.append(hub_relief(K))
    if option == "A2":
        # in the body the thigh's B1 sits over the knee: its idler-side cheek and pad (x 62-71) cross the rim's back part
        # from knee 30 deg (82 mm3 at 57 deg, the body check), so the rim gives way to B1 swept over the knee range
        Pb, _, _, (lo_b, hi_b), _ = pair_B("B1")
        P.reliefs.append(swept_relief(S.mesh_of(Pb.sdf(), lo_b, hi_b, 0.5), K.ax(0), K.a, -95.0, 0.0, (xl - 14.0, xl)))
    hub(P, K, r=17.0)
    fem = dict(support=("knee", "output"), load=("ankle", None), origin=N.ax(0.5 * (N.G["face"] + N.G["back"])), axis=K.a)
    return P, [K, N], dict(moving=[(K, "case", "spin")], static=[N]), (np.array([20, -30, 28]), np.array([86, 38, 148])), fem


def pair_B(option):
    """B: hip-roll STS3250 case to knee RS05 case (thigh), perpendicular, the roll case 4 mm above the drum."""
    K, R = rig.knee(), rig.hip_roll()
    P = Part()
    up = np.array([0, 0, 1.0])
    back_disc(P, K, r=26.0)
    a0, a1 = sector_of(K, up, 90.0 if option == "B2" else 100.0)
    # the skirt ends at local z 16 (x 60.5): beyond it the shin's A2 rim (x 62-79.5) swings over the drum's top at knee
    # 95 deg (the body check: 150 mm3 with the skirt to x 73.5); B2 keeps its collar side
    skirt(P, K, a0, a1, K.G["back"] - PLATE + 1.0, K.G["face"] if option == "B2" else 16.0, k=3.0)
    if option == "B2":     # horseshoe collar on the lateral ring, open toward the shin's sweep (bottom and back)
        c0, c1 = sector_of(K, up, 80.0)
        collar(P, K, c0, c1, r=26.0)
    # one flat cheek on each roll case face (front: horn side, back: idler side) round its lower M2 pair, down into the skirt
    t_ch = 6.0 if option == "B3" else 3.0           # B3: the cheeks carry knee torque and landing into 4 M2 bores
    servo_cheek(P, R, "+y", (3, 4), t=t_ch)
    servo_cheek(P, R, "-y", (3, 4), t=t_ch)
    P.reliefs.append(S.disc(K.ax(0), K.a, K.G["r"] + GAP, K.G["back"],
                            K.G["face"] + (0.0 if option == "B2" else 0.6), e=0.0))
    P.reliefs.append(S.rbox([56.0, 7.2, 172.5], np.eye(3), [12.4 + GAP, 15.8 + GAP, 22.6 + GAP], e=0.0))
    fem = dict(support=("hip_roll", None), load=("knee", None), origin=K.ax(0.5 * (K.G["face"] + K.G["back"])), axis=K.a)
    return P, [K, R], dict(moving=[], static=[K, R]), (np.array([18, -30, 92]), np.array([84, 40, 170])), fem


def pair_C(option):
    """C: hip-pitch RS05 output to hip-roll STS3250 horn and idler (Y), perpendicular axes 41 mm apart."""
    H, R = rig.hip_pitch(), rig.hip_roll()
    P = Part()
    hub(P, H, r=17.0)
    # everything between the hub and the arms stays in the hub's own lateral slab (x 67.5-71.5): beside the pitch drum's
    # face, never round it, and above the roll case's sweep (its top corners reach z 196.1 at x 67.5, + RUN) where it
    # crosses the case's y range; each arm runs on to an ear at (x 69.5, z 202) in that slab
    xs = (66.0 + RUN, 71.5)
    ear = (69.5, 202.0, 4.0)
    servo_ear(P, R, "horn", ear[0], ear[1], ear[2])
    servo_ear(P, R, "idler", ear[0], ear[1], ear[2])
    yf, yb = -13.6, 27.0                                    # the arms' mid planes
    hc = (2.0, 226.0, 17.0)                                 # hub circle (y, z, r) in the slab
    u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])     # slab plane coordinates (y, z); thickness along -x
    if option == "C1":
        # lateral Y plate: the tangent hull of the hub circle and the two ears
        P.add(S.inter(S.hull2d([0, 0, 0], u, v, [(yf, ear[1], ear[2]), (yb, ear[1], ear[2]), hc]),
                      S.slab([0, 0, 0], [1, 0, 0], *xs), k=2.0), k=3.0)
    else:
        # wishbone: two straight tapered bars from the hub to the ears, kept in the slab
        for yy in (yf, yb):
            top = np.array([ear[0], 2.0 + 0.35 * (yy - 2.0), 213.0])
            P.add(S.inter(S.rcone(top, [ear[0], yy, ear[1]], 4.5, ear[2]), S.slab([0, 0, 0], [1, 0, 0], *xs), k=1.5), k=3.0)
    P.reliefs.append(hub_relief(H))
    P.reliefs.append(S.disc([56.0, 0.0, 185.0], [0, 1, 0], 16.0 + RUN, -8.6 - 0.5, 23.0 + 0.5, e=0.0))   # the roll case's
    # swept core (its top corners at r 16) between its faces
    fem = dict(support=("hip_pitch", "output"), load=("hip_roll", None),
               origin=R.ax(0.5 * (R.face("horn") + R.face("idler"))), axis=H.a,
               roll=(R.a, 4900.0))
    return P, [H, R], dict(moving=[(H, "case", "spin"), (R, "case", ("roll", R.ax(0), np.array([0, 1.0, 0]), -45, 25))],
                           static=[]), (np.array([30, -30, 160]), np.array([84, 40, 248])), fem


def pair_D(option):
    """D: shoulder-yaw STS3250 horn (axis along the upper arm) to elbow RS05 case (axis across it)."""
    Y, E = rig.shoulder_yaw(), rig.elbow()
    P = Part()
    c_h, o_h = servo_arm(P, Y, "horn", r=14.0 if option == "D4" else 12.0, t=PLATE)   # the round horn collar
    up = np.array([0, 0, 1.0])
    back_disc(P, E, r=26.0)                                       # lateral back face
    a0, a1 = sector_of(E, up, 95.0 if option == "D2" else 105.0)
    skirt(P, E, a0, a1, E.G["back"] - PLATE + 1.0, E.G["face"] - (0.0 if option == "D2" else 1.5), k=3.0)
    if option == "D2":
        c0, c1 = sector_of(E, up + np.array([0, 0.6, 0]), 80.0)   # medial horseshoe, open toward the forearm (front-bottom)
        collar(P, E, c0, c1, r=26.0)
    base = c_h + 4.0 * o_h
    if option in ("D1", "D2"):
        for s in (-1, 1):    # fork: straight tapered legs from the collar's front and back rims to the skirt top
            P.add(S.rcone(base + [0.0, 9.0 * s, -2.5], [139.0, -3.0 + 15.0 * s, 251.0], 4.5, 6.5), k=4.0)
    elif option == "D3":     # one straight column behind the horn screws, down to the skirt's lateral-back shoulder
        P.add(S.rcone(base + [4.0, 8.5, -3.5], [146.0, 9.0, 250.0], 5.5, 8.0), k=4.0)
    else:                    # D4 twin blades: two flat plates in the side plane (x-z), in front of and behind the horn
        # screws, each the tangent hull of a circle under the collar and one over the drum: a clevis whose arms are deep
        # along the side-fall direction
        for y0 in (-24.0, 0.0):
            P.add(S.plate([0.0, y0, 0.0], [1, 0, 0], [0, 0, 1], [(130.5, 293.0, 7.0), (139.0, 247.0, 16.0)], -4.0, 0.0,
                          e=1.2), k=3.0)
    P.reliefs.append(S.half(c_h, o_h))
    P.reliefs.append(S.disc(E.ax(0), E.a, E.G["r"] + GAP, E.G["back"],
                            E.G["face"] + (0.0 if option == "D2" else 0.6), e=0.0))
    fem = dict(support=("shoulder_yaw", None), load=("elbow", None), origin=E.ax(0.5 * (E.G["face"] + E.G["back"])), axis=E.a)
    return P, [Y, E], dict(moving=[(Y, "case", ("yaw", Y.ax(0), Y.wd((0, 1, 0)), -70, 70))], static=[E]), \
        (np.array([104, -34, 200]), np.array([172, 30, 312])), fem


def pair_E(option):
    """E: ankle RS05 output (medial, the A2 layout) to the foot-roll C047 horn and idler (the C047 turned 180 deg, its
    output medial: rig.foot_roll): C1's Y plate, mirrored into the hub's medial slab, the arms running on to ears in that
    slab above the C047's sweep."""
    N, F = rig.ankle("medial"), rig.foot_roll()
    P = Part()
    hub(P, N, r=17.0)
    xs = (31.0 - RUN - PLATE, 31.0 - RUN)                  # the slab beside the ankle's output face, medially
    # E1 has 4 mm arms with r 4 ears; E2 has 5 mm arms with r 7 ears.
    ear_x = 0.5 * (xs[0] + xs[1])
    ear_z, ear_r, t_arm = (38.0, 4.0, PLATE) if option == "E1" else (37.0, 7.0, 5.0)
    arms = Part()
    servo_ear(arms, F, "horn", ear_x, ear_z, ear_r, r=10.0, t=t_arm)
    servo_ear(arms, F, "idler", ear_x, ear_z, ear_r, r=10.0, t=t_arm)
    P.add(S.inter(arms.body, S.half([xs[0], 0, 0], [-1, 0, 0]), k=2.0), k=3.0)    # nothing medial of the plate's face
    P.cuts += arms.cuts
    P.screws += arms.screws
    ys = sorted(float(F.ax(F.face(member))[1]) for member in ("horn", "idler"))
    yf, yb = ys[0] - 0.5 * t_arm, ys[1] + 0.5 * t_arm               # the arms' mid planes
    u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    P.add(S.inter(S.hull2d([0, 0, 0], u, v, [(yf, ear_z, ear_r), (yb, ear_z, ear_r), (4.0, 61.0, 17.0)]),
                  S.slab([0, 0, 0], [1, 0, 0], *xs), k=2.0), k=3.0)
    P.reliefs.append(hub_relief(N))
    fem = dict(support=("ankle", "output"), load=("foot_roll", None),
               origin=F.ax(0.5 * (F.face("horn") + F.face("idler"))), axis=N.a,
               roll=(F.a, 1900.0))
    return P, [N, F], dict(moving=[(N, "case", "spin"), (F, "case", ("roll", F.ax(0), np.array([0, 1.0, 0]), -20, 20))],
                           static=[]), (np.array([16, -32, -2]), np.array([82, 32, 82])), fem


def pair_F(option):
    """F: shoulder-pitch RS05 case to the torso (round 2, T-qn5xgc). The drum's back face (x 31.5) faces the chassis
    tower beside the neck (x 13.4) across 18 mm of free space above the battery tray; the cells are 0.5 mm under the drum
    and the shell top 3 mm over it. For F1–F4 the part takes the drum's back face (4 M3, screwed on the bench)
    and sits on the chassis tray on M3 heat-set inserts in new bosses at (x 18, y 3.4 /
    14.6, top z 347.5), screwed from above before the shells go on; its medial edge bears on the tower face.

      F1  back bridge: back disc (cut flat 1 mm over the cells) + a foot plate on the tray + one central web
      F2  cradle: F1 + a skirt over the drum's back-top quarter + a horseshoe collar on the front ring (two-sided)
      F3  back cup: F1 + the same skirt over the medial half of the drum only (no collar)
      F4  F1 on four inserts (a second pair at x 24, beside the disc)
      F5  F4's disc, web and foot printed as part of the chassis (owner 2026-12-09: "F4 shouldn't exist that should
          directly mount to the core piece"): no inserts, the foot bonded to the tray; the drum's back
          screws are then driven in place, before the neck-root cradle and the neck go in, between the two shoulders
    """
    ins = (((18.0, 3.4), (18.0, 14.6)) if option != "F5" else ()) + \
        (((24.0, 3.4), (24.0, 14.6)) if option == "F4" else ())
    D, T = rig.shoulder_pitch(), rig.Torso(inserts=ins)
    P = Part()
    P.torso = T
    b, f0 = D.G["back"], D.G["face"]
    xb = 31.5                                                  # back face plane
    floor = S.half([0, 0, 341.5], [0, 0, -1])                  # nothing under z 341.5 (cell tops 340.5)
    front = S.half([0, -13.2, 0], [0, -1, 0])                 # a flat chord 0.5 mm behind the front carrier (y -13.7)
    disc = S.inter(S.inter(S.disc(D.ax(0), D.a, 25.5, b - PLATE, b, e=1.2), floor, k=2.0), front, k=2.0)
    P.add(disc, k=4.0)
    for h in D.holes:
        if h["member"] == "back":
            P.screw(h, PLATE, D.name)
    # the foot: a flat plate on the tray, outline the hull of the two insert circles and two circles on the disc, between
    # the drivers of the two low back screws (y -4.6, 22.6)
    zt = T.PAD_Z
    u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    foot = [(18.0, 3.4, 4.5), (xb - 2.0, 3.4, 4.5), (xb - 2.0, 14.6, 4.5), (18.0, 14.6, 4.5)]
    P.add(S.plate([0, 0, 0], u, v, [(13.6 + 4.5, 3.4, 4.5)] + foot[1:3] + [(13.6 + 4.5, 14.6, 4.5)], zt, zt + PLATE,
                  e=1.2), k=3.0)
    # one central web (y 7-11) from the foot's medial end up the disc: a tangent-hull plate in the x-z plane
    P.add(S.plate([0, 9.0, 0], [1, 0, 0], [0, 0, 1], [(16.0, zt + 2.0, 2.0), (xb - 2.0, zt + 2.0, 2.0),
                                                       (xb - 2.0, 372.0, 2.0)], -2.0, 2.0, e=1.0), k=4.0)
    for h in T.holes:
        P.screw(h, PLATE, "torso")
    # the foot's underside is the seat on the tray: cut flat and sharp (the blends would bulge under it), medial of the
    # disc; the chassis's old mount pad is trimmed to x 27.3 for the disc (Torso)
    P.cuts.append(S.rbox([0.0, 5.0, zt - 20.0], np.eye(3), [27.3, 40.0, 20.0], e=0.0))
    if option in ("F2", "F3"):
        a0, a1 = sector_of(D, np.array([0, np.cos(np.radians(30)), np.sin(np.radians(30))]), 50.0)
        z1 = f0 - (0.0 if option == "F2" else 22.0)
        skirt(P, D, a0, a1, b - PLATE + 1.0, z1, k=3.0)
        if option == "F2":
            collar(P, D, a0, a1, r=26.0)
    P.reliefs.append(S.disc(D.ax(0), D.a, D.G["r"] + GAP, b, f0 + (0.0 if option == "F2" else 0.6), e=0.0))
    P.reliefs.append(S.disc(D.ax(0), D.a, D.G["flange_r"] + RUN, f0 - 1.0, f0 + 20.0, e=0.0))   # the output turns
    P.reliefs.append(S.half([0, 0, 389.0], [0, 0, -1]))      # under the chest shell's inside (z 389.6 over the drum)
    fem = dict(support=("torso", None), load=("shoulder_pitch", None), origin=D.ax(0.5 * (f0 + b)), axis=D.a)
    extra = {"torso": [rig.Torso(shells=False)]}
    motion = dict(moving=[], static=[T], driver_extra=extra)
    if option == "F5":
        # The tray is the co-print interface. The tower starts at y 15.6, beyond the medial face of the foot.
        fem["seat"] = [dict(axis=2, plane=zt, lo=(13.4, -3.0, zt), hi=(27.3, 21.0, zt))]
        flip = np.array([-1.0, 1.0, 1.0])
        grip = P.sdf()
        mirror = Obstacle("L_shoulder", lambda Q: np.minimum(grip(Q * flip), D.envelope(Q * flip)))
        assembly = rig.Torso(shells=False, before_neck=True)
        # A 5 mm bore through each tower wall at the low rear screw axis. Include the thicker left wall.
        opening = P.screws[0]["p"]
        tower_bores = S.union(
            S.disc(opening, [1, 0, 0], 2.5, 7.0 - opening[0], 14.0 - opening[0], e=0.0),
            S.disc(opening * flip, [1, 0, 0], 2.5, opening[0] - 20.0, opening[0] - 7.0, e=0.0),
        )
        drilled = Obstacle("torso_with_tower_bores", lambda Q: assembly.envelope(Q, tower_bores=tower_bores))
        extra["shoulder_pitch"] = [drilled, mirror]
        # The grips are mirrored, but the torso and its steel hardware are not.
        motion["driver_variants"] = {
            "undrilled_driver_mm": {"shoulder_pitch": [assembly, mirror]},
            "left_driver_mm": {"shoulder_pitch": [Obstacle(drilled.name, lambda Q: drilled.envelope(Q * flip)), mirror]},
            "left_undrilled_driver_mm": {
                "shoulder_pitch": [Obstacle(assembly.name, lambda Q: assembly.envelope(Q * flip)), mirror]
            },
        }
    return P, [D], motion, (np.array([10, -24, 336]), np.array([84, 40, 394])), fem


def pair_G(option):
    """G: shoulder-pitch RS05 output to the shoulder-roll STS3250 horn and idler (round 2, T-qn5xgc): the roll axis (y)
    sits 30.5 mm lateral of the drum face and 8 mm above the pitch axis. C's Y, turned: a plate in the hub's
    lateral slab (x 77-81, RUN off the ring face) whose outline runs from the hub to an ear beside each roll face, and an
    arm on the horn and on the idler that runs on to that ear.

      G1  Y plate: the tangent hull of the hub circle and the two ears (C1's form)
      G2  wishbone: two straight tapered bars from the hub to the ears (C2's form)
    """
    D, R = rig.shoulder_pitch(), rig.shoulder_roll()
    P = Part()
    hub(P, D, r=17.0)
    xs = (D.G["face"] + 45.0 + RUN, D.G["face"] + 45.0 + RUN + PLATE)    # x 77-81 (the drum's local face 30.5 is x 75.5)
    ear_x, ear_z, ear_r = 0.5 * (xs[0] + xs[1]), 368.0, 4.0
    servo_ear(P, R, "horn", ear_x, ear_z, ear_r)
    servo_ear(P, R, "idler", ear_x, ear_z, ear_r)
    ys = sorted(float(R.ax(R.face(m))[1]) for m in ("horn", "idler"))
    yf, yb = ys[0] - 0.5 * PLATE, ys[1] + 0.5 * PLATE
    u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    slab = S.slab([0, 0, 0], [1, 0, 0], *xs)
    if option == "G1":
        P.add(S.inter(S.hull2d([0, 0, 0], u, v, [(yf, ear_z, ear_r), (yb, ear_z, ear_r), (9.0, 364.0, 17.0)]), slab, k=2.0),
              k=3.0)
    else:
        for yy in (yf, yb):
            top = np.array([ear_x, 9.0 + 0.45 * (yy - 9.0), 366.0])
            P.add(S.inter(S.rcone(top, [ear_x, yy, ear_z], 6.0, ear_r), slab, k=1.5), k=3.0)
    P.reliefs.append(hub_relief(D))
    fem = dict(support=("shoulder_pitch", "output"), load=("shoulder_roll", None),
               origin=R.ax(0.5 * (R.face("horn") + R.face("idler"))), axis=D.a, roll=(R.a, 4900.0))
    return P, [D, R], dict(moving=[(D, "case", "spin"), (R, "case", ("roll", np.array([106.0, 5.05, 372.0]),
                                                                    np.array([0, -1.0, 0]), -12.5, 95))], static=[],
                           driver_skip={"shoulder_pitch": ("shoulder_roll",)}), \
        (np.array([60, -30, 336]), np.array([124, 40, 394])), fem


def pair_H(option):
    """H: hip-yaw STS3250 horn (axis vertical, horn down, face z 275) to the hip-pitch RS05 case (axis x through y 2,
    z 226, back face x 22 medial): pair D's terminals and orientation at hip spacing (D4 is the starting pattern,
    design-kit-rs05.md section 4). The part turns with hip yaw under the pelvis battery cradle, so it stays under the
    cradle's floor seen from the yaw link (rig.yaw_floor) less RUN; lateral of the drum's face it leaves the room to the
    C plate (x 67.5).

      H1  D4 twin blades: a round hub on the horn flaring below the chassis, two flat x-z blades in front of and behind
          the horn screws down onto a skirt over the drum's top and the medial back disc
      H2  H1 + a medial web joining the blades beside the horn screws (a channel open laterally)
    """
    Y, H = rig.hip_yaw(), rig.hip_pitch()
    P = Part()
    # a hub r 12 on the horn, 11 mm deep (z 264-275): the chassis's yaw-servo mount starts 12.3 mm from the yaw axis at
    # z 266, so above z 264.5 the link stays inside r 12; below it the hub flares (r 12 -> 18 by z 255, inside the
    # pelvis floor's opening) into the blades
    c_h, o_h = servo_arm(P, Y, "horn", r=12.0, t=11.0)
    P.add(S.rcone([59.0, 2.0, 264.5], [59.0, 2.0, 255.0], 12.0, 18.0), k=3.0)
    up = np.array([0, 0, 1.0])
    back_disc(P, H, r=26.0)                                           # medial back face, x 18-22
    a0, a1 = sector_of(H, up, 105.0)
    skirt(P, H, a0, a1, H.G["back"] - PLATE + 1.0, H.G["face"] - 1.5, k=3.0)
    # blades 4 mm thick, their inner faces 0.65 mm outside the horn screws' head spot faces (y 2 -+ 10.35)
    for y0 in (-9.0, 17.0):        # the plate runs from y0 toward -y (u x v = -y): y -13..-9 and 13..17
        P.add(S.plate([0.0, y0, 0.0], [1, 0, 0], [0, 0, 1], [(59.0, 269.0, 7.0), (42.0, 236.0, 20.0)], 0.0, 4.0, e=1.2),
              k=3.0)
    if option == "H2":     # a medial web across the blades (x 41-45), beside the horn screw at x 52
        P.add(S.rbox([43.0, 2.0, 258.0], np.eye(3), [2.0, 15.0, 13.0], e=1.2), k=3.0)
    rs, zf = rig.yaw_floor()
    P.reliefs.append(S.half(c_h, o_h))                                # nothing above the horn face
    P.reliefs.append(S.disc(H.ax(0), H.a, H.G["r"] + GAP, H.G["back"], H.G["face"] + 0.6, e=0.0))
    P.reliefs.append(lambda Q: np.interp(np.hypot(Q[:, 0] - 59.0, Q[:, 1] - 2.0), rs, zf) - RUN - Q[:, 2])
    P.reliefs.append(S.half([66.0, 0, 0], [-1, 0, 0]))               # nothing lateral of the drum face (the C plate turns there)
    fem = dict(support=("hip_yaw", None), load=("hip_pitch", None), origin=H.ax(0.5 * (H.G["face"] + H.G["back"])), axis=H.a)
    return P, [Y, H], dict(moving=[(Y, "case", ("yaw", Y.ax(0), np.array([0, 0, 1.0]), -40, 40))], static=[H]), \
        (np.array([10, -30, 196]), np.array([80, 34, 282])), fem


def pair_I(option):
    """I: elbow RS05 output (medial, face x 117) to the forearm's wrist-side column (the selected body's
    R_forearm_elbow_to_wrist_combined below z 204, raised 12 mm with the shoulder: x 123-145, y -11 to 10 at its top). The
    driven link takes the hub and leaves in the sector the case's link leaves free (below the drum); the part ends on a
    stub of the column's top section (z 196-206), the seam where the body joins it to the kept column.

      I1  channel: a plate in the hub's medial slab from the hub to under the drum, its outline below the elbow axis turned
          laterally as a 2.5 mm rim (A2's form) that runs under the drum into the column
      I2  L: the same plate and a flat 4 mm floor under the drum into the column (the earlier builder's form, a reference)
    """
    E = rig.elbow()
    P = Part()
    hub(P, E, r=17.0)
    xf = float(E.ax(E.G["face"])[0])                                 # 117
    xs = (xf - RUN - PLATE, xf - RUN)                                 # 111.5-115.5
    side = S.slab([xs[0], 0, 0], [1, 0, 0], 0.0, PLATE)
    # the outline in the (y, z) plane, a prism along x: the hub circle and a circle as wide as the column's top
    outline = S.hull2d([0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [(-3.0, 231.8, 17.0), (-0.8, 199.0, 10.5)])
    P.add(S.inter(outline, side, k=2.0), k=3.0)
    P.add(S.rbox([134.0, -0.8, 201.0], np.eye(3), [11.0, 10.5, 5.0], e=1.5), k=4.0)    # the column's top section
    if option == "I1":
        rim = S.inter(S.shell_of(outline, 2.5), S.slab([xs[0], 0, 0], [1, 0, 0], 0.0, 22.0), k=2.0)
        P.add(S.inter(rim, S.half(E.ax(0), [0, 0, 1]), k=6.0), k=3.0)   # below the elbow axis only (the case turns above)
    else:
        P.add(S.rbox([0.5 * (xs[0] + 134.0), -1.0, 205.0], np.eye(3), [0.5 * (134.0 - xs[0]), 10.0, 2.0], e=1.2), k=3.0)
    P.reliefs.append(hub_relief(E))
    P.reliefs.append(S.half([0, 0, 196.0], [0, 0, 1]))               # below the seam to the kept column
    fem = dict(support=("elbow", "output"), load=("forearm", None), origin=np.array([134.0, -0.8, 196.0]), axis=E.a,
               load_seat=[dict(axis=2, plane=196.0, lo=(110.0, -30.0, 196.0), hi=(150.0, 30.0, 196.0))])
    return P, [E], dict(moving=[(E, "case", "spin")], static=[]), (np.array([104, -30, 190]), np.array([150, 24, 256])), fem


def pair_J(option):
    """J: shoulder-yaw STS3250 horn to the turned elbow RS05 (rig.elbow_turned: axis vertical, back face up under the
    horn, output down into the gearbox, pair L). The motor hangs from its back face; nothing of the upper arm reaches down
    its sides (owner 2026-12-13: "a top attachment only"), and nothing reaches past the drum (2026-12-14: "Larger than
    necessary").

      J1  top plate: a 5 mm plate on the yaw horn and the drum's back face, inside the drum's r 23 (horn screws in
          counterbores on its underside, the drum's back screws from above, the one under the horn with its head sunk)
    """
    if option in ("J2", "J3"):
        return _j_split(option)
    Y, D = rig.shoulder_yaw(), rig.elbow_turned()
    B, ez = rig.BEVEL, rig.elbow_z()
    P = Part()
    tseat = B["plate"] - HEAD["M3"][1] - 0.3                          # the horn screws' heads sit in the plate's underside
    c_h, o_h = servo_arm(P, Y, "horn", r=14.0, t=tseat)
    P.add(S.disc(c_h, o_h, 14.0, 0.0, B["plate"] + 1.0, e=1.2), k=4.0)
    # the drum's back face, z 293.4-298.4; a back screw under the horn (r 10, the STS3250 STEP) sinks its head into the
    # plate as the horn screws do (body check 2026-12-17: case-z.2 at 11.6 from the yaw axis put 6.3 mm3 of its head into
    # the horn)
    P.add(S.disc(D.ax(0), D.a, D.G["r"], D.G["back"] - B["plate"], D.G["back"], e=1.2), k=4.0)
    ya = np.asarray(Y.ax(1), float) - np.asarray(Y.ax(0), float)
    ya /= np.linalg.norm(ya)
    for h in D.holes:
        if h["member"] == "back":
            d = np.asarray(h["p"], float) - np.asarray(Y.ax(0), float)
            under = np.linalg.norm(d - (d @ ya) * ya) < 10.0 + HEAD["M3"][0] + 0.5
            P.screw(h, tseat if under else B["plate"], D.name)
    P.reliefs.append(S.half(c_h, o_h))                                # nothing above the horn face
    P.reliefs.append(S.disc(D.ax(0), D.a, D.G["r"] + GAP, D.G["back"], D.G["face"] + 0.6, e=0.0))
    drum = S.disc(D.ax(0), D.a, D.G["r"], D.G["back"] - 20.0, D.G["face"], e=0.0)
    P.reliefs.append(lambda Q, f=drum: -f(Q))                         # nothing past the drum's own outline
    fem = dict(support=("shoulder_yaw", None), load=("elbow", None), origin=np.array([rig.TURNED_X, -3.0, ez]), axis=D.a)
    return P, [Y, D], dict(moving=[(Y, "case", ("yaw", Y.ax(0), Y.wd((0, 1, 0)), -70, 70))], static=[D]), \
        (np.array([100, -34, 280]), np.array([170, 30, 312])), fem


# J split (T-t7vj2v): a one-plate J1 between the horn and the drum cannot be screwed together in any order (its horn screws
# go in from below, where the drum is; two of the drum's back screws go in from above, where the yaw servo is; the horn's
# centre screw lies over the drum). Drive the horn's centre screw before fitting J3 with its four screws from below.
# Fit J2 separately to the drum (two back screws from above, no servo yet); then J2 with the drum comes in from the lateral side and slides
# medially onto J3 (J2's slot opens medially): J3's flanges run under J2's ledges with the drum's back face under them, and
# the back screw at -45 deg (beside the servo, reached from above) goes through J2 and J3's tab into the drum and locks the
# slide. Fit that screw's sleeve from above after the slide, since it crosses the tab's path.
# The drum is clocked (rig.ELBOW_CLOCK) so three back holes clear J3; the fourth (under J3) is left empty.
# printed (owner 2026-12-19: "Find a printable J"): kit FEM side fall, J3 / J2, from 0.75 / 3.78 (2.2 mm flanges, a 10 mm tab,
# horn-screw pockets through the stem) to 2.10 / 2.50 with a horseshoe flange round J3's lateral end and the horn screws
# seated at its bottom, 2.80 / 3.00 with the elbow 2 mm lower and 3.28 / 3.23 with it 3 mm lower (thicker flanges): taken,
# about J1's 3.47
J_SPLIT = dict(stem_r=11.35, flange=3.5, flange_t=4.0, gap=0.2, top_over_horn=1.0, top_cap=10.0, tab_half=5.0, tab_x=152.5, tab_t=5.4,
               horseshoe=True, deep_seats=True, centre_pocket=2.5)


SET_M3_SLEEVES = (2.0, 3.0, 4.0, 6.0, 8.0)        # the body hardware set (hw-set, owner-approved): M3 4.5 / 3.1 sleeves
SET_M3_SCREWS = (6.0, 8.0, 10.0, 12.0, 16.0)      # and ISO 7380-1 M3 lengths


def _set_seat(t_max, e_lo, e_hi):
    """The deepest seat a set sleeve gives (sleeve = seat, the screw's head on it) under t_max, with a set screw length whose
    nominal insertion lies in e_lo..e_hi (the most insertion): (seat, insertion). The insertion includes any lead-in."""
    for t in sorted(SET_M3_SLEEVES, reverse=True):
        if t <= t_max:
            es = [L - t for L in SET_M3_SCREWS if e_lo <= L - t <= e_hi]
            if es:
                return t, max(es)
    raise ValueError(f"no set sleeve and screw under a {t_max:.2f} mm seat")


def _j_split(option):
    Y, D = rig.shoulder_yaw(), rig.elbow_turned()
    B, ez, J = rig.BEVEL, rig.elbow_z(), J_SPLIT
    c_h = np.asarray(Y.ax(Y.face("horn")), float)
    o_h = np.asarray(Y.a, float) / np.linalg.norm(Y.a)              # out of the horn face, down toward the drum
    zb = float(D.ax(D.G["back"])[2])                                 # the drum's back face
    zf = zb + J["flange_t"]
    xc, yc, rs, fl, g = c_h[0], c_h[1], J["stem_r"], J["flange"], J["gap"]
    Z = np.array([0, 0, 1.0])
    backs = [h for h in D.holes if h["member"] == "back"]
    ang = {h["id"]: float(np.degrees(np.arctan2(h["p"][1] + 3.0, h["p"][0] - rig.TURNED_X))) for h in backs}
    lock = next(h for h in backs if abs(ang[h["id"]] + 45.0) < 5.0)           # beside the servo, reached from above
    under = next(h for h in backs if abs(ang[h["id"]] + 135.0) < 5.0)         # under J3: left empty
    hy = float(lock["p"][1])

    def box(x0, x1, y0, y1, z0, z1, e=0.0):
        return S.rbox([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], np.eye(3), [0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)], e=e)
    inside_drum = S.disc(D.ax(0), D.a, D.G["r"], D.G["back"] - 20.0, D.G["face"], e=0.0)
    P = Part()
    if option == "J3":
        stem = S.disc([xc, yc, zb], Z, rs, 0.0, 20.0, e=0.6)
        flanges = S.union(box(xc - rs, xc + rs, yc - rs - fl, yc - rs + 0.5, zb, zf), box(xc - rs, xc + rs, yc + rs - 0.5, yc + rs + fl, zb, zf))
        ty0, ty1 = (yc - rs - fl, yc + rs + fl) if J.get("horseshoe") else (hy - J["tab_half"], hy + J["tab_half"])
        tab = box(xc, J["tab_x"], ty0, ty1, zb, zb + J["tab_t"], e=0.5)   # thicker than the flanges
        P.add(S.union(stem, flanges, tab), k=1.0)                     # (a blended root bulged into J2: 30 mm3, the body check)
        P.reliefs.append(S.half(c_h, o_h))                           # nothing above the horn face (the horn sits on it)
        P.reliefs.append(S.half([0, 0, zb], Z))                       # nothing below the drum's back face
        P.reliefs.append(lambda Q, f=inside_drum: -f(Q))              # nothing past the drum's outline
        # the horn screws' heads seat near J3's bottom (longer screws, short pockets): seated 3 mm under the horn face, their
        # 6.7 mm pockets ran through the stem where it meets the flanges (the kit FEM's peak)
        for h in Y.holes:
            if h["member"] == "horn" and not h.get("centre"):
                t_bottom = (float(h["p"][2]) - zb) / -o_h[2]          # horn face to J3's bottom along the screw
                if J.get("deep_seats"):                               # 3.5-4.5 mm insertion from the horn face, through 2.5 mm of thread
                    t, e = _set_seat(t_bottom - HEAD["M3"][1] - 0.3, 3.5, 4.5)
                    P.screw(h, t, Y.name)
                    P.screws[-1]["engage"] = e
                else:
                    P.screw(h, 3.05, Y.name)
        if J.get("deep_seats"):     # the horn's centre screw is in before J3 goes on: a pocket for its head, no way through
            P.cuts.append(S.disc(c_h, o_h, HEAD["M3"][0] + 0.5, -1.0, J["centre_pocket"], e=0.0))
        else:
            rocker_hole(P, c_h, o_h, 3.05)                            # the horn's centre screw, driven from below
        P.cuts.append(S.disc(lock["p"], Z, SLEEVE["M3"][0], -1.0, J["tab_t"] + 1.0, e=0.0))   # the lock screw's way through
        regions = [dict(axis=2, plane=zf, lo=(xc - rs, yc - rs - fl, zf), hi=(xc + rs, yc - rs, zf)),
                   dict(axis=2, plane=zf, lo=(xc - rs, yc + rs, zf), hi=(xc + rs, yc + rs + fl, zf)),
                   dict(axis=2, plane=zb + J["tab_t"], lo=(xc + rs, ty0, zb + J["tab_t"]),
                        hi=(J["tab_x"], ty1, zb + J["tab_t"]))]
        fem = dict(support=("shoulder_yaw", None), load=("elbow", None), origin=np.array([rig.TURNED_X, -3.0, ez]), axis=D.a,
                   load_seat=regions)
        return P, [Y, D], dict(moving=[(Y, "case", ("yaw", Y.ax(0), Y.wd((0, 1, 0)), -70, 70))], static=[D]), \
            (np.array([105, -34, 288]), np.array([160, 20, 310])), fem
    # J2: the drum plate
    P.add(S.disc(D.ax(0), D.a, D.G["r"], D.G["back"] - 10.0, D.G["back"], e=1.2), k=4.0)
    P.reliefs.append(S.half(c_h - (J["top_over_horn"]) * o_h, o_h))   # up to 1 mm over the horn face plane (the case: 1.68)
    P.reliefs.append(S.half([0, 0, zb + J["top_cap"]], -Z))
    P.reliefs.append(lambda Q, f=inside_drum: -f(Q))
    # J3's way in, from the medial side: its stem at every height, its flanges and tab up to the ledges
    P.cuts.append(S.union(S.disc([xc, yc, zb], Z, rs + g, -1.0, 20.0, e=0.0), box(90.0, xc, yc - rs - g, yc + rs + g, zb - 1.0, zb + 20.0)))
    P.cuts.append(box(90.0, xc + rs + g, yc - rs - fl - g, yc + rs + fl + g, zb - 1.0, zf + g))
    ty0, ty1 = (yc - rs - fl, yc + rs + fl) if J.get("horseshoe") else (hy - J["tab_half"], hy + J["tab_half"])
    P.cuts.append(box(90.0, J["tab_x"] + g, ty0 - g, ty1 + g, zb - 1.0, zb + J["tab_t"] + g))
    for h in backs:
        if h is under:
            continue
        top = min(c_h[2] - (o_h[0] * (h["p"][0] - c_h[0]) + o_h[1] * (h["p"][1] - c_h[1])) / o_h[2] + J["top_over_horn"], zb + J["top_cap"])
        # the RS05's back holes are 9.6 deep with a 1.9 mm lead-in: 6.4-9.1 mm in gives the 4.5 mm of thread (1.5 d in
        # aluminium) the hole data asks for (Codex review 2026-12-19: 4 mm in left 1.6-2.1 of thread on the lock)
        t, e = _set_seat(top - zb - HEAD["M3"][1] - 0.3, 6.4, 9.1)    # heads sunk: the yaw case passes 0.68 mm over J2's top
        P.screw(h, t, D.name)
        P.screws[-1]["engage"] = e
    regions = [dict(axis=2, plane=zf + g, lo=(xc - rs, yc - rs - fl, zf + g), hi=(xc + rs, yc - rs, zf + g)),
               dict(axis=2, plane=zf + g, lo=(xc - rs, yc + rs, zf + g), hi=(xc + rs, yc + rs + fl, zf + g)),
               dict(axis=2, plane=zb + J["tab_t"] + g, lo=(xc + rs, ty0, zb + J["tab_t"] + g),
                    hi=(J["tab_x"], ty1, zb + J["tab_t"] + g))]
    fem = dict(support=("none", None), load=("elbow", None), origin=np.array([rig.TURNED_X, -3.0, ez]), axis=D.a, seat=regions)
    return P, [D], dict(moving=[], static=[D]), (np.array([105, -34, 288]), np.array([164, 26, 306])), fem


ELBOW_RANGE = (0.0, 95.0)    # R_elbow: about -x, so the forearm turns about +x by -95..0 (the hand comes forward)


def _pinion():
    """The pinion with its screw heads' turning ring (rig.pinion_envelope)."""
    return rig.pinion_envelope()


def pair_K(option):
    """K: the elbow's rotor (rig.GEARBOX) to the forearm's wrist-side column (I's seam, 7 mm lower with the turned
    elbow). Owner 2026-12-14: the connection moves inside, a rotating piece in the middle of a round housing: the forearm's
    own hub turns in the housing's middle under the pinion, bolted to the gear's front face, and runs straight down
    through the housing's slot into the column.

      K3  rotor: a hub r 14 round the elbow axis (x 122-143.2) cleared of the pinion and its screw heads over the elbow's
          range, a boss in the gear's bore, a bore for the 688's pin (pressed in last, from outside through the housing's
          medial end), 3 x M3 inserts (r 6.5) for the screws through the spigot and the gear, tapering to the column's top
          section
    """
    B, G, ez = rig.BEVEL, rig.GEARBOX, rig.elbow_z()
    zs = 196.0 - rig.ELBOW_DROP                                       # the seam to the kept column
    X = np.array([1.0, 0, 0])
    ax = np.array([0.0, -3.0, ez])
    x0, x1 = G["rotor"]
    outline = S.hull2d([0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [(-3.0, ez, 14.0), (-0.8, zs + 3.0, 10.5)])
    P = Part()
    P.add(S.inter(outline, S.slab([x0, 0, 0], X, 0.0, x1 - x0), k=2.0), k=3.0)
    zf = ez - G["cav_r"] - G["wall"] - 8.0                            # below the housing (+RUN, swept): widen to the column
    P.add(S.rbox([134.0, -0.8, 0.5 * (zs + zf)], np.eye(3), [11.0, 10.5, 0.5 * (zf - zs)], e=1.5), k=4.0)
    P.reliefs.append(swept_relief(_pinion(), ax + [rig.TURNED_X, 0, 0], X, *ELBOW_RANGE, (x0 - 1.0, x1 + 1.0)))
    seam = rig.K3_SEAM_Z
    P.reliefs.append(S.half([0, 0, seam], [0, 0, 1]))                # keep the hand-servo room below the join
    P.add(S.disc(ax + [x1, 0, 0], X, 0.5 * B["bore"] - 0.05, -1.0, G["pilot"] - x1, e=0.3), k=0.5)   # the boss in the gear's bore
    P.cuts.append(S.disc(ax + [x0, 0, 0], X, B["shaft_r"] - 0.05, -1.0, G["shaft"][1] - x0, e=0.0))  # the 688's pin, pressed
    t = G["x_lat"] - (HEAD["M3"][1] + 0.35) - (x1 - G["insert"])      # insert bottom -> the head's seat in the spigot
    for i, ang in enumerate(G["screw_ang"]):                          # deg from +y (back) toward +z (up), elbow straight
        a = np.radians(ang)
        h = dict(id=f"bevel.rotor.screw{i}", thread="M3", p=ax + [x1 - G["insert"], G["screw_r"] * np.cos(a), G["screw_r"] * np.sin(a)], out=X)
        P.screw(h, t, "bevel_gear", seat_offset=t)                    # an insert in K3, no sleeve: spigot and gear are metal
    fem = dict(support=("bevel_gear", None), load=("forearm", None), origin=np.array([134.0, -0.8, seam]), axis=X,
               load_seat=[dict(axis=2, plane=seam, lo=(100.0, -30.0, seam), hi=(170.0, 30.0, seam))])
    return P, [], dict(moving=[], static=[]), (np.array([115, -26, 186]), np.array([152, 20, 246])), fem


_K3_MESH = {}


def rotor_mesh(h=0.5):
    """K3's mesh (the housing's slot is cut from its sweep)."""
    if h not in _K3_MESH:
        P, _, _, (lo, hi), _ = pair_K("K3")
        _K3_MESH[h] = S.mesh_of(P.sdf(), lo, hi, h)
    return _K3_MESH[h]


def pair_L(option):
    """L: the round gearbox under the turned elbow RS05 (owner 2026-12-14: "a round housing that moves a rotating piece
    in the middle"; rig.GEARBOX). On the upper arm's link: the motor's front ring carries it, the elbow's bearings sit in
    its ends, the forearm's rotor (K3) turns in its middle.

      L4  housing: a knuckle round the elbow axis (r 19.7, 2.5 mm wall) under a round hood (r 24, 1 mm past the drum) on the
          RS05 front ring (4 x M3, heads in the hood's underside); the 688 in the medial end, the 6704 in the lateral end; the
          bottom front between the ends open where the forearm swings through; an 8.5 mm hole through the medial end for
          pressing the pin into K3 after K3, the gear and the spigot are in
    """
    B, G, ez = rig.BEVEL, rig.GEARBOX, rig.elbow_z()
    D = rig.elbow_turned()
    X = np.array([1.0, 0, 0])
    ax = np.array([0.0, -3.0, ez])
    cav, house = G["cav_r"], G["cav_r"] + G["wall"]
    z_face = float(D.ax(D.G["face"])[2])                              # 249.36
    xm, xl, tx = G["x_med"], G["x_lat"], rig.TURNED_X
    zh = ez + G["hood_dz"]
    P = Part()
    P.add(S.disc(ax + [xm, 0, 0], X, house, 0.0, xl - xm, e=2.5))                                   # the knuckle
    P.add(S.disc([tx, -3.0, zh], [0, 0, 1.0], G["hood_r"], 0.0, z_face - zh + 3.0, e=3.0), k=6.0)  # the hood
    # the cavity: round the pinion (its heel and, in steps, its tip cone, + RUN), the rotor and the gear, the bearings
    hp = 20.75 - HEAD["M3"][0] - 0.5                                  # the ring screws' head pockets reach in to r 17.4:
    P.cuts.append(S.disc([tx, -3.0, z_face], [0, 0, -1.0], max(cav, hp + 0.5), -1.0, z_face - ez - 14.0, e=0.0))  # no sliver
    for zlo, zhi, r in ((7.2, 9.5, 12.6), (9.5, 11.5, 14.4), (11.5, 14.0, 16.6)):
        P.cuts.append(S.disc([tx, -3.0, ez], [0, 0, 1.0], r, zlo, zhi + 0.01, e=0.0))
    P.cuts.append(S.disc(ax + [G["x_ring"], 0, 0], X, cav, 0.0, G["lat_seat"][0] - G["x_ring"], e=0.0))
    P.cuts.append(S.disc(ax + [G["seat"][0], 0, 0], X, 0.5 * B["bearing"][1], 0.0, G["x_ring"] - G["seat"][0] + 0.5, e=0.0))
    P.cuts.append(S.disc(ax + [G["seat"][0] - 1.0, 0, 0], X, B["shaft_r"] + 1.0, 0.0, 1.5, e=0.0))     # the shaft's end
    P.cuts.append(S.disc(ax + [xm, 0, 0], X, B["shaft_r"] + 0.25, -1.0, G["seat"][0] - xm, e=0.0))    # the pin goes in here, last
    P.cuts.append(S.disc(ax + [G["lat_seat"][0], 0, 0], X, 0.5 * G["bearing_lat"][1], -0.6, G["lat_seat"][1] - G["lat_seat"][0], e=0.0))
    P.cuts.append(S.disc(ax + [G["lat_seat"][1], 0, 0], X, G["spigot_r"] + RUN, -0.5, xl - G["lat_seat"][1] + 1.0, e=0.0))
    # the gear's way in (before K3): down through the hood 14 mm medial of its seat, then out along the axis to it; its
    # drop grazes the knuckle's back wall 8-11 mm above the axis by up to 1.2 mm (measured 2026-12-17), so that path is cut
    xg0, xg1 = rig.TURNED_X + B["toe"] - G["gear_drop"] - 0.3, rig.TURNED_X + B["E"] - G["gear_drop"] + 0.3
    for dz in np.arange(3.0, 15.01, 1.0):
        P.cuts.append(S.disc(ax + [xg0, 0, dz], X, 0.5 * B["da"] + 0.3, 0.0, xg1 - xg0, e=0.0))
    # the slot: what the rotor sweeps over the elbow's range, between the housing's ends
    K = rotor_mesh()
    P.cuts.append(swept_relief(K, ax, X, -ELBOW_RANGE[1], -ELBOW_RANGE[0], G["slot"]))
    P.reliefs.append(S.half([0, 0, z_face], [0, 0, -1.0]))            # nothing above the ring face, past either end
    P.reliefs.append(S.half([xl, 0, 0], -X))
    P.reliefs.append(S.half([xm, 0, 0], X))
    for h in D.holes:                                                 # 4 of the ring's 8 M3: the ones toward front and back
        if h["member"] == "ring" and abs(np.cos(np.radians(h["ang"]))) < 0.5:
            p, o = np.asarray(h["p"], float), np.asarray(h["out"], float)
            P.screw(dict(id=h["id"], thread="M3", p=p, out=o), G["plate_t"], D.name)
            ro = np.array([p[0] - tx, p[1] + 3.0, 0.0]); ro /= np.linalg.norm(ro)                # outward from the drum axis
            P.cuts[-1] = S.union(S.disc(p, o, HEAD["M3"][0] + 0.5, G["plate_t"], z_face - zh + 0.5, e=0.0),
                                 S.disc(p + 3.0 * ro, o, HEAD["M3"][0] + 0.5, G["plate_t"], z_face - zh + 0.5, e=0.0),
                                 S.disc(p, o, 2.3, G["plate_t"], G["plate_t"] + 40.0, e=0.0))   # the head's pocket (open
            # past the hood's rim, which it reaches: no skin left over it), then the driver's
    fem = dict(support=("elbow", None), load=("none", None), origin=ax + [tx, 0, 0], axis=X,
               load_cyl=[dict(p=ax + [G["seat"][0], 0, 0], axis=X, r=0.5 * B["bearing"][1], t0=0.5, t1=G["seat"][1] - G["seat"][0] - 0.5),
                         dict(p=ax + [G["lat_seat"][0], 0, 0], axis=X, r=0.5 * G["bearing_lat"][1], t0=0.3,
                              t1=G["lat_seat"][1] - G["lat_seat"][0] - 0.3)])
    return P, [D], dict(moving=[], static=[D]), (np.array([108, -30, 204]), np.array([162, 24, 251])), fem


PAIRS = {"A": (pair_A, ("A1", "A2", "A3"), "knee RS05 output -> ankle RS05 case (shin)"),
         "B": (pair_B, ("B1", "B2", "B3"), "hip-roll STS3250 case -> knee RS05 case (thigh)"),
         "C": (pair_C, ("C1", "C2"), "hip-pitch RS05 output -> hip-roll STS3250 horn + idler"),
         "D": (pair_D, ("D1", "D2", "D3", "D4"), "shoulder-yaw STS3250 horn -> elbow RS05 case (upper arm)"),
         "E": (pair_E, ("E1", "E2"), "ankle RS05 output -> foot-roll C047 horn + idler"),
         "F": (pair_F, ("F1", "F2", "F3", "F4", "F5"), "shoulder-pitch RS05 case -> torso (chassis tray)"),
         "G": (pair_G, ("G1", "G2"), "shoulder-pitch RS05 output -> shoulder-roll STS3250 horn + idler"),
         "H": (pair_H, ("H1", "H2"), "hip-yaw STS3250 horn -> hip-pitch RS05 case (D at hip spacing)"),
         "I": (pair_I, ("I1", "I2"), "elbow RS05 output -> forearm column"),
         "J": (pair_J, ("J1", "J2", "J3"), "shoulder-yaw STS3250 horn -> turned elbow RS05 back face (T-x4drek; J2 + J3 T-t7vj2v)"),
         "K": (pair_K, ("K3",), "elbow rotor (bolted to the bevel gear) -> forearm column, in the housing's middle (T-x4drek)"),
         "L": (pair_L, ("L4",), "turned elbow RS05 front ring -> round gearbox housing with the elbow's bearings (T-x4drek)")}
NAMES = {"A1": "stadium plate + ankle cup (ankle output medial)", "A2": "stadium channel: A1 + a rim, rounded shoulders",
         "A3": "crossing web to a medial ankle cup (ankle output lateral)", "B1": "cradle cup: medial back disc + top skirt + roll-case cheeks",
         "B2": "cradle socket: B1 + lateral horseshoe collar", "B3": "B1 with 6 mm roll-case cheeks", "C1": "lateral Y plate: tangent hull of hub and two ears",
         "C2": "lateral wishbone: two straight bars from the hub to the ears", "D1": "fork cup: two legs to a top skirt + lateral back disc",
         "D2": "fork socket: D1 + medial horseshoe collar", "D3": "single column behind the horn screws + cup",
         "D4": "twin blades: two flat side-plane plates, collar to skirt",
         "E1": "medial Y plate (C1's form): tangent hull of hub and two ears",
         "E2": "E1 with deeper arms (ears r 7, arms 5 mm)",
         "F1": "back bridge: back disc + foot on the chassis tray + central web",
         "F2": "cradle: F1 + back-top skirt + front-ring collar (two-sided)",
         "F3": "back cup: F1 + back-top skirt over the medial half",
         "F4": "F1 on four chassis inserts (second pair at x 24)",
         "F5": "F4's grip printed as part of the chassis (no separate part, no inserts)",
         "G1": "Y plate in the hub's slab: tangent hull of hub and two ears (C1's form)",
         "G2": "wishbone: two straight bars from the hub to the ears (C2's form)",
         "H1": "D4 twin blades at the hip: horn hub flaring under the chassis, two x-z blades onto a top skirt + medial back disc",
         "H2": "H1 + a medial web across the blades (a channel)",
         "I1": "channel: hub plate in the medial slab, its lower outline turned laterally as a rim into the column",
         "I2": "L: hub plate + a flat floor under the drum into the column (reference)",
         "J1": "top plate: on the yaw horn and the turned drum's back face, inside the drum's outline (cannot be screwed together)",
         "J2": "drum plate: on the turned drum's back face (3 screws), a slot open medially that takes J3's flanges",
         "J3": "horn adapter: four screws from below onto the yaw horn after its centre screw, with a horseshoe flange that J2 slides over",
         "K3": "rotor: the forearm's hub turning in the housing's middle under the pinion, bolted to the gear, straight down into the column",
         "L4": "round housing: a knuckle round the elbow axis under a round hood on the drum, bearings in both ends, slot for the rotor"}


# ---------------------------------------------------------------------------------------------- measurements
def _rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def clearance(mesh, acts, motion):
    """Smallest distance (mm) from the part's surface to each actuator envelope; negative = overlap. A drum that spins
    against the part is measured outside its flange zone (the hub seats there); a servo that turns is swept over its
    range (5 deg steps) with its own horn / idler excluded."""
    V = mesh.sample(30000)
    out = {}
    for D in motion["static"]:
        out[D.name] = dict(kind="static", min_mm=round(float(D.envelope(V).min()), 2))
    for D, member, how in motion["moving"]:
        if how == "spin":
            L = D.local(V)
            keep = ~((np.hypot(L[:, 0], L[:, 1]) <= D.G["flange_r"] + 0.3) & (L[:, 2] >= D.G["face"] - 0.5))
            out[D.name] = dict(kind="turns about its own axis (case)", min_mm=round(float(D.envelope(V[keep]).min()), 2))
        else:
            name, p0, ax, a0, a1 = how
            best = 1e9
            for q in np.r_[np.arange(a0, a1, 5.0), a1]:
                Rm = _rot(ax, -q)
                Vq = (V - p0) @ Rm.T + p0
                best = min(best, float(D.envelope(Vq).min()))
            out[D.name] = dict(kind=f"swept over its {name} range {a0}..{a1} deg", min_mm=round(best, 2))
    return out


def driver_paths(f_part, acts, screws, reach=80.0, r=2.0, extra=None, skip=None):
    """Free straight driver length (mm, up to reach) along each screw's axis from its head: a bundle of rays r off the
    axis against the part and the actuator envelopes (and, for the screws of an actuator named in extra, those
    obstacles too: the torso for the screws driven in place; skip names actuators mounted after an actuator's screws are
    driven, as {act: (names)}: those screws are measured on the bench)."""
    rows = []
    extra = extra or {}
    skip = skip or {}
    for s in screws:
        obst = [D for D in acts if D.name not in skip.get(s["act"], ())] + list(extra.get(s["act"], []))
        o = s["out"] / np.linalg.norm(s["out"])
        u = np.cross(o, [1, 0, 0]) if abs(o[0]) < 0.9 else np.cross(o, [0, 1, 0]); u /= np.linalg.norm(u)
        v = np.cross(o, u)
        ring = [np.zeros(3)] + [r * (np.cos(t) * u + np.sin(t) * v) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        start = s["p"] + (s["t"] + HEAD[s["thread"]][1] + 0.3) * o
        ts = np.arange(0.0, reach + 0.01, 0.5)
        Pts = np.array([start + t * o + q for t in ts for q in ring])
        d = f_part(Pts)
        for D in obst:
            d = np.minimum(d, D.envelope(Pts))
        blocked = (d < 0).reshape(len(ts), len(ring)).any(1)
        free = float(ts[np.argmax(blocked)]) if blocked.any() else reach
        rows.append(dict(id=s["id"], thread=s["thread"], part_mm=round(float(s["t"] - s["seat_offset"]), 1),
                         free_driver_mm=round(free, 1)))
    return rows


PRESS_TIP_R = 2.5     # heated flat press tip, 4.5-5 mm (owner 2026-12-08, Hip T-zqs8fr)
ANVIL_R = (3.0, 8.0)  # flat anvil radii tried on the counter side
OVERHANG_DEG = 70.0   # Bambu PAHT-CF max overhang from vertical (materials.json print.max_overhang_deg)


def press_paths(f_part, screws, reach=40.0):
    """Each sleeve is pressed into the part before assembly, from its head face, with the part's seat face on a flat
    anvil. Per sleeve: the press tip's free straight path (mm, up to reach) along the axis from the head face against the
    part alone, and the largest anvil radius (mm, ANVIL_R) round the sleeve that meets no part material on the counter
    side within 15 mm of the seat plane."""
    rows = []
    for s in screws:
        o = s["out"] / np.linalg.norm(s["out"])
        u = np.cross(o, [1, 0, 0]) if abs(o[0]) < 0.9 else np.cross(o, [0, 1, 0]); u /= np.linalg.norm(u)
        v = np.cross(o, u)
        ring = lambda r, n=12: [r * (np.cos(t) * u + np.sin(t) * v) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
        start = s["p"] + (s["t"] + 0.3) * o
        ts = np.arange(0.0, reach + 0.01, 0.5)
        pts = np.array([start + t * o + q for t in ts for q in [np.zeros(3)] + ring(PRESS_TIP_R)])
        blocked = (f_part(pts) < 0).reshape(len(ts), -1).any(1)
        free = float(ts[np.argmax(blocked)]) if blocked.any() else reach
        seat = s["p"] + s["seat_offset"] * o
        anvil = 0.0
        for r in np.arange(ANVIL_R[0], ANVIL_R[1] + 0.01, 0.5):
            disc = [np.zeros(3)] + [q for rr in np.arange(0.5, r + 0.01, 0.5) for q in ring(rr, 24)]
            P_ = np.array([seat - t * o + q for t in np.arange(0.3, 15.0, 0.5) for q in disc])
            if (f_part(P_) < 0).any():
                break
            anvil = float(r)
        rows.append(dict(id=s["id"], press_path_mm=round(free, 1), anvil_r_mm=anvil))
    return rows


def print_direction(mesh):
    """The build direction (one of +-x, +-y, +-z) that leaves the least area needing support: down-facing facets
    steeper than OVERHANG_DEG from vertical, not on the bed (within 0.3 mm of the lowest point). mm2 per direction."""
    n, a, c = mesh.face_normals, mesh.area_faces, mesh.triangles_center
    lim = -np.sin(np.radians(OVERHANG_DEG))
    out = {}
    for name, d in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0)), ("+z", (0, 0, 1)), ("-z", (0, 0, -1))):
        d = np.asarray(d, float)
        h = c @ d
        need = (n @ d < lim) & (h > h.min() + 0.3)
        out[name] = round(float(a[need].sum()), 0)
    best = min(out, key=out.get)
    return dict(best_up=best, support_mm2=out[best], by_up_mm2=out)


def standing_step_intrusion(f_part, acts):
    """Largest sampled intrusion into the print at each actuator member's STEP mesh vertices, in mm."""
    return {a.name: {g: round(max(0.0, -float(f_part(m.vertices).min())), 2)
                     for g, m in a.meshes().items()} for a in acts}


def widths(mesh, acts):
    """How far the part reaches beyond the actuators along x (the joint axes of the leg and elbow drums): medial and
    lateral, mm (0 when inside); the part's own x span when it grips no actuator (K)."""
    if not acts:
        return dict(x_mm=[round(float(mesh.bounds[0][0]), 1), round(float(mesh.bounds[1][0]), 1)])
    lo = min(float(m.bounds[0][0]) for D in acts for m in D.meshes().values())
    hi = max(float(m.bounds[1][0]) for D in acts for m in D.meshes().values())
    return dict(medial_mm=round(max(0.0, lo - float(mesh.bounds[0][0])), 1),
                lateral_mm=round(max(0.0, float(mesh.bounds[1][0]) - hi), 1))


def outside_hull(mesh, acts):
    """How far the part sticks out of the convex hull of the two actuators (mm, p95 and max over its surface): a bone in
    the gap between them costs no shell space, a bulge outside them does. The space-efficiency measure."""
    import trimesh
    if not acts:
        return {}
    H = trimesh.convex.convex_hull(np.vstack([m.vertices for D in acts for m in D.meshes().values()]))
    n, d0 = H.face_normals, np.einsum("ij,ij->i", H.face_normals, H.triangles[:, 0])
    V = mesh.sample(30000)
    d = np.maximum((V @ n.T - d0).max(1), 0.0)
    return dict(p95_mm=round(float(np.percentile(d, 95)), 1), max_mm=round(float(d.max()), 1),
                area_out_pct=round(100.0 * float((d > 0.5).mean()), 1))


def torso_clearance(f_part, mesh, torso):
    """Per torso member: the smallest distance (mm) from the part's surface to it, and how deep its surface lies inside
    the part (mm, 0 when it does not; a seat on the chassis reads about 0)."""
    from scipy.spatial import cKDTree
    V = mesh.sample(30000)
    out = {}
    for n, m in torso.meshes().items():
        pts = m.sample(max(4000, int(m.area / 0.25)))
        d = float(cKDTree(pts).query(V)[0].min())
        out[n] = dict(min_mm=round(d, 2), intrusion_mm=round(max(0.0, -float(f_part(pts).min())), 2))
    return out


def screw_meshes(screws):
    import trimesh
    ms, sl = [], []
    for s in screws:
        o = s["out"]
        hr, hh = HEAD[s["thread"]]
        ro, ri = SLEEVE[s["thread"]]
        top = s["p"] + s["t"] * o
        head = trimesh.creation.cylinder(radius=hr, height=hh, sections=24,
                                         segment=[top, top + hh * o])
        ms.append(head)
        length = s["t"] - s["seat_offset"]
        if length > 0.5:
            seat = s["p"] + s["seat_offset"] * o
            sleeve = trimesh.creation.annulus(r_min=ri, r_max=ro, height=length, sections=24,
                                              segment=[seat, top])
            sl.append(sleeve)
    return ms, sl


def build(option, h=0.4):
    fn = PAIRS[option[0]][0]
    P, acts, motion, (lo, hi), fem = fn(option)
    f = P.sdf()
    mesh = S.mesh_of(f, lo, hi, h)
    bodies = [b for b in mesh.split(only_watertight=False) if abs(b.volume) > 1.0]
    vol = float(mesh.volume) / 1000.0
    rep = dict(option=option, pair=PAIRS[option[0]][2], name=NAMES[option],
               mass_g={k: round(vol * d, 1) for k, d in DENSITY.items()}, volume_cm3=round(vol, 2),
               bodies=len(bodies), widths=widths(mesh, acts), outside_hull=outside_hull(mesh, acts), clearance=clearance(mesh, acts, motion),
               screws=driver_paths(f, acts, P.screws, extra=motion.get("driver_extra"), skip=motion.get("driver_skip")),
               standing_step_intrusion_mm=standing_step_intrusion(f, acts),
               press=press_paths(f, P.screws), print=print_direction(mesh))
    for T in motion["static"]:
        if getattr(T, "kind", "") == "torso":
            rep["torso"] = torso_clearance(f, mesh, T)
    for field, obstacles in motion.get("driver_variants", {}).items():
        paths = driver_paths(f, acts, P.screws, extra=obstacles)
        for row, path in zip(rep["screws"], paths):
            row[field] = path["free_driver_mm"]
    if motion.get("driver_skip"):
        inplace = driver_paths(f, acts, P.screws, extra=motion.get("driver_extra"))
        for row, ip in zip(rep["screws"], inplace):
            if ip["free_driver_mm"] != row["free_driver_mm"]:
                row["in_place_driver_mm"] = ip["free_driver_mm"]
    if any(s["thread"] == "M4" for s in P.screws):
        rep["note"] = NOTE_M4
    P.fem = fem
    return rep, mesh, P, acts


def render(option, rep, mesh, P, acts, out):
    items = []
    for D in acts:
        col = KV.COL["rs05"] if D.kind == "RS05" else KV.COL["servo"]
        for g, m in D.meshes().items():
            items.append((m, col if g == "case" else KV.COL["servo"], 1.0))
    T = getattr(P, "torso", None)
    if T is not None:          # the torso round the drum, ghosted (the shells left out: they hide the part)
        for n, m in T.meshes().items():
            if not n.startswith("pelvis_core"):
                items.append((m, KV.COL["ghost"] if "Cell" not in n else (0.45, 0.70, 0.45), 0.45))
    items.append((mesh, KV.COL["print"], 1.0))
    heads, sleeves = screw_meshes(P.screws)
    items += [(m, KV.COL["screw"], 1.0) for m in heads] + [(m, KV.COL["sleeve"], 1.0) for m in sleeves]
    w = rep["widths"]
    sc = rep["screws"]
    worst = min(s["free_driver_mm"] for s in sc) if sc else None
    st = rep["outside_hull"]
    span = (f"along the axes beyond the actuators: medial {w['medial_mm']} / lateral {w['lateral_mm']} mm  |  outside the "
            f"actuators' hull: max {st['max_mm']} mm" if "medial_mm" in w else f"x {w['x_mm'][0]} .. {w['x_mm'][1]} mm")
    lab = (f"{option}  {rep['name']}  |  {rep['mass_g']['PAHT-CF']} g PAHT-CF  |  {span}  |  "
           f"{len(sc)} screws, shortest free driver path {worst} mm")
    views = (("owner (front-lateral, above)", 135, -35), ("front", 90, 0), ("lateral", 180, 0),
             ("medial-back", 315, -20), ("top", 90, -89))
    return KV.render(items, out, views=views, size=360, labels=lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--h", type=float, default=0.4)
    a = ap.parse_args()
    only = [s.strip() for s in a.only.split(",") if s.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    report.setdefault("_doc", __doc__.strip().splitlines()[0])
    for key, (fn, opts, label) in PAIRS.items():
        rows = []
        for o in opts:
            if only and o not in only and key not in only:
                continue
            rep, mesh, P, acts = build(o, a.h)
            mesh.export(OUT / f"{o}.stl")
            rows.append(render(o, rep, mesh, P, acts, OUT / f"{o}.png"))
            report[o] = rep
            print(json.dumps({k: rep[k] for k in ("option", "mass_g", "bodies", "widths", "outside_hull", "clearance")}))
            print("   screws:", [(s["id"].split(".", 1)[1], s["free_driver_mm"]) for s in rep["screws"]])
        if rows:
            KV.stack([OUT / f"{o}.png" for o in opts if (OUT / f"{o}.png").exists()], OUT / f"sheet-{key}.png")
    REPORT.write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
