"""Head unit (Idle T-v7bxz9): the head carrier seated on the neck head U, and the head skin split front / back.

Owner decisions: the head skin splits front / back on the neck-axes plane y 5, the face one piece, 4 M2x8 into carrier lugs and 3 M2x6
joining the halves, PAHT-CF (M-z2kpw7, option A); connectors fully printed with pressed 304 sleeves in clamped printed holes (M-pxbsxq,
M-d7rbjy), every sleeve pressable (M-evmrv6) and a shop size (M-stwfam); design load of the neck at the ST3215's 40 % torque limit
(M-kzxmg6).

Kit patterns (docs/design/design-kit.md; world frame of the body manifest: +x right, -y face side, +z up, mm; neutral pose):

  combined__head_sensor_compute_carrier  the head carrier plate (build_neck_head_connectors.build_stage4, its legacy builder): two seat
        pads on the neck head U's lugs (neck_core_parts.head_u: 2 x ISO 7380-1 M3 from behind through the lugs' pressed 304 sleeves
        4.5 x 3.1 x 3 into brass M3 x 4 heat-set inserts pressed into the pads from their seat face, CLAMP 0.02 in front of the U); the plate's
        bottom edge straight at z 420.2 (the tongue down to the retired XM335 cradle is gone, so nothing hangs into the push link's and
        lifter's sweep); 4 side lugs with brass M2 x 3 inserts for the skin's front half.
  heatsink_nonpreloaded_guard            a U over the compute heatsink (two legs 0.5 off its sides, a bar 0.6 over its top) hung from a tab
        clamped on the upper fan-bridge screw (pressed 304 sleeve), a native B-rep on the legacy STEP's envelope (build_guard).
  head_skin_front / head_skin_back       the one-piece skin (original_profile_head_skin_v23, motor-refit) with its lower edge shaped
        for the throat (throat_cut), split on y SEAM_Y with SEAM_GAP (kit 2.4: a static split is a plane with a 0.3 mm gap).
        Front half: the face; a boss at each carrier lug (pressed 304 sleeve 3.0 x 2.1, an ISO 7380-1 M2x8 from outside in a well
        flush with the skin into the lug's insert); 3 bosses JOIN_OFF in front of the seam (sleeve, M2x6 from outside). Back half:
        3 tabs reaching forward under the front bosses, each with a brass M2 x 3 insert pressed into its face. Features are height
        fields over the skin measured by rays along each screw axis, so they follow the skin as it is.

  .venv/bin/python -B robot/body/neck-head/head_unit.py build        # generator: parts + records.json (ART)
  compose: head_unit.py:apply (into roll-flip, after neck-core)      # carrier, skin halves, sleeves, inserts and screws into the manifest

Measurements only; nothing here accepts or rejects."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "robot/body", ROOT / "robot/body/bom", ROOT / "robot/body/fastening", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import bom_config as BOM_CONFIG  # noqa: E402

ART = ROOT / "artifacts/robot/body/neck-head/head"
PARTS = ART / "parts"
DEFINITION = "head-unit"
CARRIER = "combined__head_sensor_compute_carrier"
SKIN_SRC_NAME = "original_profile_head_skin_v23"
SKIN_SRC = ROOT / "artifacts/robot/body/motor-refit/parts/original_profile_head_skin_v23.npz"   # motor-refit's skin (its range notch)
FRONT, BACK = "head_skin_front", "head_skin_back"

# ---------------------------------------------------------------------------------------------- skin split and screws
SEAM_Y = 5.0            # the neck-axes plane (owner M-z2kpw7)
SEAM_GAP = 0.3          # kit: static split
SEAT = 0.02             # screw-clamped faces (boss on lug, tab under boss): fit class seated [0, 0.02]; 0.1 read as clamp-stack gaps
WALL_MERGE = 0.6        # a boss or tab starts this far inside the skin wall, so it joins it
SLEEVE_OD, SLEEVE_ID = 3.0, 2.1     # shop M2 sleeve (robot/body/checks/data/shop_sleeves.json)
BOSS_R = 3.5            # boss round a skin screw: the well (head dk 3.8 + 0.6) keeps 1.3 of wall
WELL_CLEAR = 0.3        # radial clearance of the head in its well
HEAD_SINK = 0.1         # the head's top this far under the skin's outer surface on the axis
JOIN_OFF = 5.0          # joining screw axis in front of the seam: the boss (BOSS_R) keeps 1.5 to the seam
JOIN_BOSS_H = 2.5       # the front half's joining boss stands this far inside the wall's inner surface
TAB_R = 3.5             # back half tab half width round the insert (insert hole 3.2: 1.9 of wall)
TAB_T = 4.5             # tab thickness along the screw: insert 3.0 + tip bore 1.5
TAB_BACK = 6.0          # the tab runs this far behind the seam into the back wall
TIP_BORE = 2.4          # M2 clearance for the screw tip past an insert
JOINS = (("top", (0.0, 0.0, 1.0), 0.0), ("left", (-1.0, 0.0, 0.0), 444.0), ("right", (1.0, 0.0, 0.0), 444.0))
#        name, outward direction the site is found along (from the head centre HEAD_C), and its height (z) on the sides
HEAD_C = np.array([0.0, 0.0, 450.0])
GRID = 0.2              # height-field grid (mm)


# ---------------------------------------------------------------------------------------------- small helpers
def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _rel(f: Path) -> str:
    f = Path(f).resolve()
    return str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)      # --out outside the repository: absolute


def mf(m):
    import manifold3d as M
    out = M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    if out.status() != M.Error.NoError:
        raise ValueError(f"not a manifold: {out.status()}")
    return out


def tm(x):
    import trimesh
    r = x.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=True)


def halfspace(axis, lo=None, hi=None, big=400.0):
    """A box covering the head region, cut to lo <= coordinate `axis` <= hi."""
    import manifold3d as M
    a, b = np.array([-big, -big, 0.0]), np.array([big, big, 900.0])
    if lo is not None:
        a[axis] = lo
    if hi is not None:
        b[axis] = hi
    return M.Manifold.cube(tuple((b - a).tolist())).translate(tuple(a.tolist()))


class Frame:
    """Local frame of one skin screw: origin P on the skin's outer surface on the axis, a = the axis pointing into the head,
    e1 = +y made orthogonal to a (toward the back half), e2 = a x e1. Local (s, t, w) = P + s e1 + t e2 + w a."""
    def __init__(self, P, a):
        self.P = np.asarray(P, float)
        self.a = np.asarray(a, float) / np.linalg.norm(a)
        y = np.array([0.0, 1.0, 0.0]) if abs(self.a[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e1 = y - (y @ self.a) * self.a
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.a, self.e1)

    def world(self, s, t, w):
        s, t, w = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float), np.asarray(w, float))
        return self.P + s[..., None] * self.e1 + t[..., None] * self.e2 + w[..., None] * self.a

    def T(self):
        M4 = np.eye(4)
        M4[:3, 0], M4[:3, 1], M4[:3, 2], M4[:3, 3] = self.e1, self.e2, self.a, self.P
        return M4


def ray_hits(mesh, origins, d):
    """Sorted hit distances (list per ray) of rays from origins along d."""
    import trimesh
    rx = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    loc, iray, _ = rx.intersects_location(origins, np.tile(d, (len(origins), 1)), multiple_hits=True)
    out = [[] for _ in range(len(origins))]
    dist = np.einsum("ij,j->i", loc - origins[iray], d)
    for i, t in zip(iray, dist):
        out[i].append(float(t))
    return [sorted(x) for x in out]


def wall_depths(mesh, fr: Frame, s, t, far=30.0):
    """(w_out, w_in) of the skin wall along the frame's axis at the grid (s, t): the first two hits from outside."""
    pts = fr.world(s, t, -far).reshape(-1, 3)
    hits = ray_hits(mesh, pts, fr.a)
    w_out = np.array([h[0] - far if len(h) > 0 else np.nan for h in hits]).reshape(np.shape(s))
    w_in = np.array([h[1] - far if len(h) > 1 else np.nan for h in hits]).reshape(np.shape(s))
    return w_out, w_in


def heightfield(fr: Frame, s, t, w_top, w_bot):
    """Closed mesh between two height fields over a rectangular (s, t) grid (w_top < w_bot along the axis): a manifold."""
    import trimesh
    ns, nt = s.shape
    top = fr.world(s, t, w_top).reshape(-1, 3)
    bot = fr.world(s, t, w_bot).reshape(-1, 3)
    V = np.vstack([top, bot])
    idx = np.arange(ns * nt).reshape(ns, nt)
    F = []
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F += [np.c_[a, c, b], np.c_[a, d, c]]                      # top
    o = ns * nt
    F += [np.c_[a + o, b + o, c + o], np.c_[a + o, c + o, d + o]]
    ring = list(idx[:, 0]) + list(idx[-1, 1:]) + list(idx[::-1, -1][1:]) + list(idx[0, ::-1][1:-1])
    ring = np.array(ring)
    r2 = np.roll(ring, -1)
    F += [np.c_[ring, r2, r2 + o], np.c_[ring, r2 + o, ring + o]]
    m = trimesh.Trimesh(V, np.vstack(F), process=True)
    if m.volume < 0:
        m.invert()
    return mf(m)


def prism(fr: Frame, outline_st, w0, w1):
    """The 2D outline (s, t) extruded along the axis from w0 to w1, in world coordinates."""
    import manifold3d as M
    cs = M.CrossSection([np.asarray(outline_st, float).tolist()])
    return cs.extrude(w1 - w0).translate((0.0, 0.0, w0)).transform(fr.T()[:3, :4])


def circle_st(r, c=(0.0, 0.0), n=64):
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(ph), c[1] + r * np.sin(ph)]


def cyl(fr: Frame, r, w0, w1, c=(0.0, 0.0)):
    return prism(fr, circle_st(r, c), w0, w1)


def stadium_st(r, s1, n=32):
    """A disc of radius r at s 0 drawn out to a square end at s1 (> 0) along +s (counter-clockwise)."""
    ph = np.linspace(np.pi / 2, 3 * np.pi / 2, n)
    return np.vstack([[s1, -r], [s1, r], np.c_[r * np.cos(ph), r * np.sin(ph)]])


# ---------------------------------------------------------------------------------------------- the skin
def skin_source():
    import trimesh
    z = np.load(SKIN_SRC)
    return trimesh.Trimesh(np.asarray(z["vertices"], float), np.asarray(z["faces"]), process=True)


# The neck opening in the skin's underside (kit: an opening is one simple closed curve in the joint's own coordinates): a superellipse in
# the yaw joint's plane (x, y) extruded along the yaw axis through the skin's bottom wall. Sized on the swept volume of every non-head
# part over neck yaw -60..60 x pitch -30..35 (5 x 1.25 deg) in the head frame: the old hole's rim came within 1.75 mm of the collar cap's
# screws (pitch -30), the yaw mount's screws and sleeves and the shoulder pitch screws (yaw +-60, pitch 30..35); this opening keeps the rim
# 2.7 mm off (voxel estimate, 0.5 mm grid). The chin itself still meets the torso's front shell from pitch +12 (yaw 60) / +18 (yaw 0) on;
# clearing it on the skin alone takes the lower muzzle (renders with the head-unit report), so that is left to the owner.
THROAT = dict(half_x=28.0, half_y=30.0, centre_y=6.0, n=2.4, z=(370.0, 425.0))


def throat_cut(skin):
    """The skin with the neck opening (THROAT) cut through its underside. Returns the manifold and a note."""
    import manifold3d as M
    t = THROAT
    ph = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
    c, sn = np.cos(ph), np.sin(ph)
    pts = np.c_[t["half_x"] * np.sign(c) * np.abs(c) ** (2 / t["n"]), t["centre_y"] + t["half_y"] * np.sign(sn) * np.abs(sn) ** (2 / t["n"])]
    hole = M.CrossSection([pts.tolist()]).extrude(t["z"][1] - t["z"][0]).translate((0.0, 0.0, t["z"][0]))
    sk = mf(skin)
    out = sk - hole
    return out, (f"neck opening: superellipse half {t['half_x']:g} x {t['half_y']:g} at y {t['centre_y']:g} (n {t['n']:g}) along z: "
                 f"{sk.volume() - out.volume():.0f} mm3 off the underside")


def sleeve_len(span):
    """Longest shop M2 3.0 x 2.1 sleeve not longer than span (0.5 mm steps)."""
    import shop_sleeves as SS
    Ls = [L for L in SS.lengths("M2", SLEEVE_OD) if L <= span + 1e-6]
    if not Ls:
        raise ValueError(f"no shop M2 sleeve fits {span:.2f} mm")
    return max(Ls)


def skin_screw_site(skin, P_far, d):
    """Outer surface point and the inward axis (the averaged face normal round the hit) of a ray from P_far along d."""
    import trimesh
    rx = trimesh.ray.ray_pyembree.RayMeshIntersector(skin)
    loc, _, tri = rx.intersects_location([P_far], [d], multiple_hits=False)
    P = loc[0]
    near = np.linalg.norm(skin.triangles_center - P, axis=1) < 3.0
    n = (skin.face_normals[near] * skin.area_faces[near, None]).sum(0)
    return P, -n / np.linalg.norm(n)


def screw_plan_skin(name, group, thread, opening, axis_out, stack, depth, ref, link="head"):
    """Plan of one skin screw (screw_plan.screw_mesh format): the head on the clamped face `stack` out of the opening."""
    import screw_plan as SPL
    st = SPL.standards()
    h = st["head_types"]["ISO 7380-1"][thread]
    pt = float(st["point_mm"])
    pick = SPL.choose_length(stack, depth, ref, [float(L) for L in h["lengths"]], pt)
    L = pick["length_mm"]
    return dict(name=f"{name.replace('#', f'{thread}x{L:g}')}", group=group, thread=thread, thread_label=thread, head_standard="ISO 7380-1",
                head_dia_mm=h["dk"], head_height_mm=h["k"], countersunk=False, terminal_material="brass", opening=np.asarray(opening, float),
                axis_out=np.asarray(axis_out, float), stack_mm=round(float(stack), 3), hole_depth_mm=depth, reference_engagement_mm=ref,
                point_mm=pt, hole_id=f"{name.replace('_#', '')}_insert:thread", owning_link=link, head_gap_mm=0.0, **pick)


def build_skin():
    """(front manifold, back manifold, front sleeves, back inserts, screws, notes)."""
    import common as C
    import head_holes as HH
    skin = skin_source()
    whole, throat_note = throat_cut(skin)
    front = whole ^ halfspace(1, hi=SEAM_Y - SEAM_GAP / 2)
    back = whole ^ halfspace(1, lo=SEAM_Y + SEAM_GAP / 2)
    ins = HH.sleeve("camera")                # catalogue brass M2 x 3 insert, hole 3.2 (the carrier's camera / mic inserts)
    ins_r, ins_len = float(ins["ro"]), float(ins["length"])
    import screw_plan as SPL
    k = SPL.standards()["head_types"]["ISO 7380-1"]["M2"]["k"]
    dk = SPL.standards()["head_types"]["ISO 7380-1"]["M2"]["dk"]
    well_r = dk / 2 + WELL_CLEAR
    sleeves, inserts, screws, notes = [], [], [], []
    g = np.arange(-BOSS_R - 0.4, BOSS_R + 0.4 + 1e-6, GRID)
    S, T = np.meshgrid(g, g, indexing="ij")
    # front half: the 4 carrier lug bosses (axis along x through the lug's insert)
    adds_f, cuts_f = [], []
    for i, (sgn, zl, xe) in enumerate(C.SKIN_LUGS):
        P, _ = skin_screw_site(skin, np.array([sgn * 90.0, C.SKIN_LUG_Y, zl]), np.array([-sgn, 0.0, 0.0]))
        fr = Frame(P, (-sgn, 0.0, 0.0))
        w_face = (sgn * (xe + SEAT) - P[0]) * (-sgn)                      # the boss's inner face, SEAT outside the lug's end face
        w_out, w_in = wall_depths(skin, fr, S, T)
        w_top = np.where(np.isfinite(w_in), w_in - WALL_MERGE, w_face - 0.5)
        adds_f.append(heightfield(fr, S, T, np.minimum(w_top, w_face - 0.5), np.full_like(S, w_face)) ^ cyl(fr, BOSS_R, -20, 40))
        L = sleeve_len(w_face - (k + HEAD_SINK))
        w_floor = w_face - L
        cuts_f += [cyl(fr, well_r, -20.0, w_floor), cyl(fr, SLEEVE_OD / 2, w_floor - 0.01, w_face + 1.0)]
        sleeves.append((fr.world(0, 0, w_floor), fr.world(0, 0, w_face), SLEEVE_OD, SLEEVE_ID))
        depth = ins_len + 1.5                    # the lug's insert and its tip bore (build_stage4 SKIN_TIP_DEPTH)
        screws.append(screw_plan_skin(f"head_skin_lug_#_{i}", "head_skin_lug", "M2", fr.world(0, 0, w_face + SEAT), -fr.a,
                                      L + SEAT, depth, 2.0))
        notes.append(f"lug {i}: x {sgn * xe:+.1f} z {zl:g}: wall {np.nanmin(w_in - w_out):.2f}..{np.nanmax(w_in - w_out):.2f}, "
                     f"sleeve {L:g}, head {w_floor - k:.2f} under the outer surface")
    # the 3 joining screws: front boss JOIN_OFF in front of the seam, back tab under it
    adds_b, cuts_b = [], []
    gs = np.arange(-TAB_R - 0.4, JOIN_OFF + TAB_BACK + 0.4 + 1e-6, GRID)
    gt = np.arange(-TAB_R - 0.4, TAB_R + 0.4 + 1e-6, GRID)
    S2, T2 = np.meshgrid(gs, gt, indexing="ij")
    for j, (nm, d, zj) in enumerate(JOINS):
        d = np.asarray(d, float)
        start = HEAD_C + np.array([0.0, SEAM_Y - JOIN_OFF - HEAD_C[1], (zj - HEAD_C[2]) if zj else 0.0]) + 90.0 * d
        P, a = skin_screw_site(skin, start, -d)
        fr = Frame(P, a)
        w_out, w_in = wall_depths(skin, fr, S, T)
        w_in0 = float(wall_depths(skin, fr, np.zeros((1, 1)), np.zeros((1, 1)))[1][0, 0])
        w_face = w_in0 + JOIN_BOSS_H
        w_top = np.where(np.isfinite(w_in), w_in - WALL_MERGE, w_face - 0.5)
        adds_f.append(heightfield(fr, S, T, np.minimum(w_top, w_face - 0.5), np.full_like(S, w_face)) ^ cyl(fr, BOSS_R, -20, 40))
        L = sleeve_len(w_face - (k + HEAD_SINK))
        w_floor = w_face - L
        cuts_f += [cyl(fr, well_r, -20.0, w_floor), cyl(fr, SLEEVE_OD / 2, w_floor - 0.01, w_face + 1.0)]
        sleeves.append((fr.world(0, 0, w_floor), fr.world(0, 0, w_face), SLEEVE_OD, SLEEVE_ID))
        # the back half's tab: flat face SEAT under the boss in front of the seam, rising into the back wall behind it
        w_t0 = w_face + SEAT
        wo2, wi2 = wall_depths(skin, fr, S2, T2)
        yw = fr.world(S2, T2, np.where(np.isfinite(wi2), wi2, w_t0))[..., 1]
        behind = yw > SEAM_Y + SEAM_GAP / 2 + 0.05
        top = np.where(behind & np.isfinite(wi2), wi2 - WALL_MERGE, w_t0)
        tab = heightfield(fr, S2, T2, np.minimum(top, w_t0), np.full_like(S2, w_t0 + TAB_T)) ^ prism(fr, stadium_st(TAB_R, JOIN_OFF + TAB_BACK), -20, 40)
        adds_b.append(tab)
        cuts_b += [cyl(fr, ins_r, w_t0 - 1.0, w_t0 + ins_len), cyl(fr, TIP_BORE / 2, w_t0 + ins_len - 0.2, w_t0 + TAB_T + 1.0)]
        inserts.append((fr.world(0, 0, w_t0), fr.world(0, 0, w_t0 + ins_len), 2 * ins_r, float(HH.thread("M2")["minor_dia"])))
        screws.append(screw_plan_skin(f"head_skin_join_#_{j}", "head_skin_join", "M2", fr.world(0, 0, w_t0), -fr.a, L + SEAT,
                                      ins_len + TAB_T - ins_len, 2.0))
        notes.append(f"join {nm}: P {np.round(P, 1).tolist()}, wall {w_in0:.2f}, sleeve {L:g}")
    for x in adds_f:
        front = front + x
    for x in cuts_f:
        front = front - x
    for x in adds_b:
        back = back + x
    for x in cuts_b:
        back = back - x
    return front, back, sleeves, inserts, screws, notes + [throat_note]


# ---------------------------------------------------------------------------------------------- the carrier seat screws
def seat_plans():
    """The 2 seat screws: ISO 7380-1 M3 heads on the neck head U lugs' rear faces (the sleeves' ends), through the sleeves and the
    CLAMP gap into the carrier pad's brass M3 x 4 insert and its tip bore."""
    import common as C
    import build_neck_head_connectors as B
    import neck_core_parts as NCP
    import head_holes as HH
    sup = C.stage_interface_specs()["stage4_head_sensor_compute_carrier"]["support"]
    ins = HH.root_insert()
    so, si, sl = NCP.SEAT_SLEEVE
    out = []
    for i, c in enumerate(sup["centres"]):
        hole = dict(hole_id=f"carrier_seat_insert_{i}", thread="M3", opening=np.asarray(c, float), axis_out=np.array([0.0, 1.0, 0.0]),
                    depth_mm=float(ins["length"]) + float(B.SEAT_FLOOR), reference_engagement_mm=float(ins["engagement_x_d"]) * 3.0,
                    terminal_material="brass")
        out.append(NCP.screw_plan("head_seat", hole, NCP.CLAMP + sl, owning_link="head", terminal="brass", group="head_seat", index=i))
    return out


# ---------------------------------------------------------------------------------------------- the heatsink guard
GUARD = "heatsink_nonpreloaded_guard"
GUARD_SRC = "artifacts/cove50-sensor-integration/original-shell-layout-20261026/parts/heatsink_nonpreloaded_guard.step"
GUARD_T = 1.3           # leg thickness (x): 2 lines of 0.62 + 0.06; the legacy legs were 1.0 (the extra 0.3 goes outward, the 0.5 gap
                        # to the heatsink's sides stays)
GUARD_LEG_L = (-10.04 - GUARD_T, -10.04, 429.29)   # left leg: x0, x1, bottom z (y -4.9 .. back)
GUARD_LEG_R = (15.46, 15.46 + GUARD_T, 435.8)      # right leg: x0, x1, bottom z (y 1.9 .. back)
GUARD_Y = (-4.9, 1.9, 6.1, 8.6)           # left leg front, right leg front, bar / tab front (standoff_1's end), back (fan bridge plate)
GUARD_BAR_Z = (455.6, 456.9)              # bar over the heatsink (its top 455.09: 0.51 gap), 1.3 thick; its top stays under the mic
                                          # screw's driver path (mic_side_M2x6_0 along -x at z 458.28, blade 2.5: from z 457.03)
GUARD_HOLE = (17.665, 474.864)            # the fan-bridge screw (compute_M2p5_CS30_1) axis (x, z), along y
GUARD_SLEEVE = (4.0, 3.1)                 # shop M3 sleeve on the M2.5 screw (no M2.5 shop size), from the tab's front face to its back
GUARD_TAB_R = 3.5                         # tab round the sleeve: 2.0 + 1.5 wall (1.3 read 1.1 past the edge rounds)
GUARD_LEG_R_END = 0.6                     # plan corners of the legs and the bar (the bed outline's corners; a leg is 1.3 wide)


def build_guard():
    """The heatsink guard as a native B-rep (kit: a U over the heatsink hung from a tab on the upper fan-bridge screw), on the legacy STEP's
    envelope (GUARD_SRC, no script): two legs beside the heatsink (0.5 mm off its sides), a bar 0.6 over its top and the tab clamped
    between standoff_1 and the fan bridge plate. All back faces lie in the plate's plane (y 8.6), the print's bed (up -y): one island.
    Every edge off the bed plane rounded, the legs' ends round in plan; the tab's clamped hole carries a pressed
    304 sleeve (owner M-pxbsxq / M-evmrv6 / M-stwfam). Returns (solid, sleeve rows [(a, b, od, id)])."""
    import neck_core_parts as NCP
    from design_kit import connector as K
    yl, yr, yf, yb = GUARD_Y
    z0, z1 = GUARD_BAR_Z
    (lx0, lx1, lz), (rx0, rx1, rz) = GUARD_LEG_L, GUARD_LEG_R
    hx, hz = GUARD_HOLE
    r = GUARD_TAB_R
    # the bar runs from the right leg's front (y 1.9) to the plate and on under the whole tab, so the tab stands on it in an L-step and the
    # right leg is flush with it in front; the left leg runs on in front to y -4.9. The legs are their own extrusions with plan-rounded
    # bottom ends (bed outline corners); the bar's profile only carries their tops. The concave corners under the bar r 0.6 keep the
    # heatsink's top edges 0.5 off (a 1.5 root fillet came within 0.04). Edges in the bed plane stay sharp (first layer).
    lt = z0 - 1.5
    bar = NCP.union2d(NCP.rect(lx0, lx1, lt, z1), NCP.rect(lx0, hx + r, z0, z1), NCP.rect(rx0, rx1, lt, z1))
    # the bar's top-right corner stays square under the tab (the tab's side runs on flush from it; in front of the tab the 3D rounds take it)
    bar = K.fillet_2d(bar, GUARD_LEG_R_END, r_inner=0.6, skip_xy=[(lx0, lt), (lx1, lt), (rx0, lt), (rx1, lt), (hx + r, z1)])
    zt = z1 - 0.1
    tab = K.fillet_2d(NCP.union2d(NCP.rect(hx - r, hx + r, zt, hz), NCP.circle(hx, hz, r)), 1.0, skip_xy=[(hx - r, zt), (hx + r, zt)])
    back = NCP.fuse(NCP.ext_y(bar, yr, yb), NCP.ext_y(tab, yf, yb))
    legl = NCP.ext_y(K.fillet_2d(NCP.rect(lx0, lx1, lz, z1), GUARD_LEG_R_END), yl, yb)
    legr = NCP.ext_y(K.fillet_2d(NCP.rect(rx0, rx1, rz, z1), GUARD_LEG_R_END), yr, yb)
    body = NCP.fuse(back, legl, legr)
    body, _ = NCP.round_all(body, 0.5, 0.75, where=lambda p: p[1] < yb - 0.6, what=GUARD)
    od, idd = GUARD_SLEEVE
    rows = [((hx, yf, hz), (hx, yb, hz), od, idd)]
    sol = NCP.cut(body, NCP.bore((hx, yf, hz), (hx, yb, hz), od / 2, (0.0, -1.0, 0.0)),
                  NCP.bed_chamfer((hx, yb, hz), (0.0, -1.0, 0.0), od / 2))       # the bore's entry in the bed face (elephant foot)
    sol = NCP.finish(sol, GUARD, rows, (0.0, -1.0, 0.0), -yb)
    return sol, rows


# ---------------------------------------------------------------------------------------------- generator output
COLORS = {"carrier": [64, 156, 212, 255], "front": [231, 222, 201, 255], "back": [214, 204, 182, 255], "steel": [170, 172, 176, 255],
          "brass": [196, 160, 72, 255], "screw": [195, 204, 214, 255]}
BASE = dict(display_group="mechanism", display_groups=["mechanism"], overlay_id="actuators_and_hardware",
            parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False)


def _npz(name, m):
    PARTS.mkdir(parents=True, exist_ok=True)
    f = PARTS / f"{name}.npz"
    np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
    return f


def _facts(f, m):
    return dict(mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm", bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()])


def _tubes(rows):
    """Closed tube meshes (od, id) from a to b, one mesh."""
    import trimesh
    ms = []
    for a, b, od, idd in rows:
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        m = trimesh.creation.annulus(r_min=idd / 2, r_max=od / 2, height=L, sections=48)
        T = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / L)
        T[:3, 3] = (a + b) / 2
        m.apply_transform(T)
        ms.append(m)
    return trimesh.util.concatenate(ms)


def _screw_record(pl, steel):
    import screw_plan as SPL
    m = SPL.screw_mesh(pl)
    f = _npz(pl["name"], m)
    lbl = f"{pl['thread_label']}x{pl['length_mm']:g}"
    hole = pl["hole_id"].rsplit(":", 1)[0]
    return dict(name=pl["name"], physical_part_id=pl["name"], bom_group=f"{pl['group']}_{lbl}", owning_link=pl["owning_link"],
                role="fastener_proxy", **_facts(f, m), volume_mm3=round(float(m.volume), 3),
                mass_kg=round(float(m.volume) * steel / 1000.0, 7), color=COLORS["screw"],
                material=f"{pl['head_standard']} {lbl} into {hole} ({pl['terminal_material']}); head dia {pl['head_dia_mm']} x "
                         f"{pl['head_height_mm']}, shank dia {pl['thread'].lstrip('M')}, {pl['point_mm']} mm point (envelope)",
                mass_basis=f"mesh volume x {steel * 1e3:g} g/cm3 (Steel 304 sleeve)",
                screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items()
                            if k in ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                                     "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm",
                                     "stack_change_to_fit_mm")}, **BASE)


def build(out=ART):
    """Write the carrier (STEP + closed mesh), its insert set, the skin halves (closed meshes), their sleeve / insert sets, the seat and
    skin screws, and records.json (the manifest entries) to `out`."""
    global PARTS
    import trimesh
    from build123d import Compound, export_step
    import common as C
    import build_neck_head_connectors as B
    PARTS = out / "parts"
    PARTS.mkdir(parents=True, exist_ok=True)
    for f in PARTS.glob("*"):
        f.unlink()
    steel = BOM_CONFIG.density_g_mm3("Steel 304 sleeve")
    brass = BOM_CONFIG.density_g_mm3("Brass CuZn39Pb3 (CW614N)")
    recs = []
    # the carrier and its brass inserts
    stage = "stage4_head_sensor_compute_carrier"
    sol = B.build_stage4(C.COMBINED_WINNERS[stage])
    step = PARTS / f"{CARRIER}.step"
    export_step(sol, str(step))
    npz = PARTS / f"{CARRIER}.npz"
    for tol in (0.05, 0.03, 0.1, 0.2):          # the rounded plate's tessellation can come out open at one tolerance and closed at another
        try:
            C.save_solid_npz(sol, npz, tol=tol)
            break
        except AssertionError as exc:
            print(f"{CARRIER}: closed mesh at {tol} mm failed ({exc}); next tolerance", flush=True)
    else:
        raise RuntimeError(f"{CARRIER}: no closed tessellation at 0.05 / 0.03 / 0.1 / 0.2 mm")
    z = np.load(npz); m = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
    recs.append(dict(name=CARRIER, native_step=_rel(step), native_step_sha256=_sha(step), **_facts(npz, m), native_solid_count=1,
                     native_validity=[bool(sol.is_valid)], volume_mm3=round(float(sol.volume), 2),
                     **BOM_CONFIG.mass_record(CARRIER, float(sol.volume), "build-neck-head-connectors"),
                     head_unit="build_neck_head_connectors.build_stage4 via robot/body/neck-head/head_unit.py build (T-v7bxz9)"))
    slv = C.build_stage_sleeves(stage)
    sstep = PARTS / f"{CARRIER}_steel_sleeves.step"
    export_step(Compound(children=[s["solid"] for s in slv]), str(sstep))
    sm = trimesh.util.concatenate([trimesh.Trimesh(*C.solid_to_watertight_arrays(s["solid"], tol=0.04), process=False) for s in slv])
    snpz = _npz(f"{CARRIER}_steel_sleeves", sm)
    counts = {}
    for s in slv:
        counts[s["interface"]] = counts.get(s["interface"], 0) + 1
    recs.append(dict(name=f"{CARRIER}_steel_sleeves", native_step=_rel(sstep), native_step_sha256=_sha(sstep), **_facts(snpz, sm),
                     native_solid_count=len(slv), native_validity=[True] * len(slv), mass_kg=round(sum(s["mass_g"] for s in slv) / 1000.0, 6),
                     mass_basis=f"per insert: native volume x {brass * 1e3:g} g/cm3 (Brass CuZn39Pb3 (CW614N))",
                     material=f"{len(slv)} brass knurled heat-set inserts ({', '.join(f'{k} {v}' for k, v in counts.items())}), modelled at their "
                              "holes with the thread's minor diameter as bore",
                     head_unit="common.build_stage_sleeves via head_unit.py build (T-v7bxz9)"))
    # the heatsink guard (native B-rep in place of the legacy STEP) and its pressed sleeve
    gsol, grows = build_guard()
    gstep = PARTS / f"{GUARD}.step"
    export_step(gsol, str(gstep))
    gnpz = PARTS / f"{GUARD}.npz"
    C.save_solid_npz(gsol, gnpz, tol=0.03)
    z = np.load(gnpz); gm = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
    recs.append(dict(name=GUARD, native_step=_rel(gstep), native_step_sha256=_sha(gstep), **_facts(gnpz, gm), native_solid_count=1,
                     native_validity=[bool(gsol.is_valid)], volume_mm3=round(float(gsol.volume), 2),
                     **BOM_CONFIG.mass_record(GUARD, float(gsol.volume), DEFINITION),
                     head_unit=f"head_unit.build_guard (T-v7bxz9): native B-rep on the envelope of {GUARD_SRC}"))
    gsm = _tubes(grows)
    f = _npz(f"{GUARD}_steel_sleeves", gsm)
    recs.append(dict(name=f"{GUARD}_steel_sleeves", owning_link="head", role="compression_limit_sleeves", color=COLORS["steel"], **_facts(f, gsm),
                     mass_kg=round(abs(float(gsm.volume)) * steel / 1000.0, 6), mass_basis=f"mesh volume x {steel * 1e3:g} g/cm3",
                     material="1 304 sleeve 4.0 x 3.1 x 2.5 (shop)",
                     sleeves=[dict(od=od, id=idd, length=round(float(np.linalg.norm(np.subtract(b, a))), 3)) for a, b, od, idd in grows], **BASE))
    plans = seat_plans()
    # the skin halves
    front, back, sleeves, inserts, skin_plans, notes = build_skin()
    for name, part, col in ((FRONT, front, "front"), (BACK, back, "back")):
        m = tm(part)
        f = _npz(name, m)
        recs.append(dict(name=name, owning_link="head", role="body_shell", color=COLORS[col], **_facts(f, m), volume_mm3=round(float(part.volume()), 2),
                         **BOM_CONFIG.mass_record(name, float(part.volume()), DEFINITION, basis="Closed mesh volume"),
                         display_group="ape_body_shell", display_groups=["ape_body_shell"], parent_assembly="complete_fdm_ape_body_assembly",
                         inspection_reference=True, display_opacity=1.0,
                         head_unit=f"{SKIN_SRC_NAME} split on y {SEAM_Y:g} by robot/body/neck-head/head_unit.py (owner M-z2kpw7, T-v7bxz9)"))
    for name, rows, rho, what in ((f"{FRONT}_steel_sleeves", sleeves, steel, "304 sleeves 3.0 x 2.1 (shop)"),
                                  (f"{BACK}_steel_sleeves", inserts, brass, "brass M2 x 3 heat-set inserts")):
        m = _tubes(rows)
        f = _npz(name, m)
        recs.append(dict(name=name, owning_link="head", role="compression_limit_sleeves", color=COLORS["steel" if rho == steel else "brass"],
                         **_facts(f, m), mass_kg=round(abs(float(m.volume)) * rho / 1000.0, 6),
                         mass_basis=f"mesh volume x {rho * 1e3:g} g/cm3", material=f"{len(rows)} {what}",
                         sleeves=[dict(od=od, id=idd, length=round(float(np.linalg.norm(np.subtract(b, a))), 3)) for a, b, od, idd in rows],
                         **BASE))
    for pl in plans + skin_plans:
        recs.append(_screw_record(pl, steel))
        print(f"  {pl['name']}: stack {pl['stack_mm']:.2f}, engagement {pl['engagement_mm']} of {pl['reference_engagement_mm']}, "
              f"tip margin {pl['tip_margin_mm']}", flush=True)
    for r in recs:
        r.setdefault("physical_part_id", r["name"])
        r.setdefault("bom_group", r["name"])
        r.setdefault("owning_link", "head")
        r.setdefault("role", "printed_structural_connector")
        r.setdefault("color", COLORS["carrier"])
        for k, v in BASE.items():
            r.setdefault(k, v)
    doc = dict(source="robot/body/neck-head/head_unit.py build", parts=recs, notes=notes, replaces=[SKIN_SRC_NAME])
    (out / "records.json").write_text(json.dumps(doc, indent=1, default=lambda o: np.asarray(o).tolist()))
    for n in notes:
        print(n)
    print(f"head unit: {len(recs)} records written to {_rel(out)}")


# ---------------------------------------------------------------------------------------------- compose
STALE = ("head_seat_", "head_skin_", "head_root_M3")


def apply(man: dict) -> list[str]:
    """Compose step (into roll-flip, after neck-core): the carrier and its insert set take the files head_unit.py build wrote, the
    one-piece skin leaves, the skin halves, their sleeve / insert sets and the seat and skin screws come in."""
    f = ART / "records.json"
    if not f.exists():
        print(f"WARNING head unit: {_rel(f)} missing; run head_unit.py build. The carrier and the one-piece skin stay as they are.")
        return ["head unit: not built"]
    doc = json.loads(f.read_text())
    recs = {r["name"]: r for r in doc["parts"]}
    log = []
    gone = [p["name"] for p in man["parts"] if p["name"] in doc["replaces"] or p["name"].startswith(STALE)]
    man["parts"] = [p for p in man["parts"] if p["name"] not in gone]
    for p in man["parts"]:
        if p["name"] in recs:                     # the carrier and its insert set: same entries, new files and facts
            r = recs.pop(p["name"])
            for k in ("native_step", "native_step_sha256", "mesh", "mesh_sha256", "bounds_mm", "native_solid_count", "native_validity",
                      "volume_mm3", "mass_kg", "mass_basis", "material", "head_unit"):
                if k in r:
                    p[k] = r[k]
            for k in ("neck_parts", "placement_offset_mm", "native_step_offset_mm"):
                p.pop(k, None)
            log.append(f"{p['name']}: head_unit.py build files")
    man["parts"] += list(recs.values())
    log.append(f"head unit: dropped {', '.join(gone) or 'nothing'}; added {', '.join(sorted(recs))}")
    return log


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(Path(a.out) if a.out else ART)


if __name__ == "__main__":
    main()
