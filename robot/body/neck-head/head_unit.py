"""Head unit (Idle T-v7bxz9): the head carrier seated on the neck head U, and the head skin split front / back.

Owner decisions: the head skin splits front / back on the neck-axes plane y 5, the face one piece, 4 M2x8 into carrier lugs and 3 M2x6
joining the halves, PAHT-CF (M-z2kpw7, option A); connectors fully printed with pressed 304 sleeves in clamped printed holes (M-pxbsxq,
M-d7rbjy), every sleeve pressable (M-evmrv6) and a tube of the body's hardware set (T-nbjes7; was a shop size, M-stwfam); design load of the neck at the ST3215's 40 % torque limit
(M-kzxmg6).

Kit patterns (docs/design/design-kit.md; world frame of the body manifest: +x right, -y face side, +z up, mm; neutral pose):

  combined__head_sensor_compute_carrier  the head carrier, a flat plate (an I from the neck head U to the sensors) built natively and
        rounded by construction (build_carrier; owner M-rjegqg): two seat pads on the neck head U's lugs (neck_core_parts.head_u: 2 x
        ISO 7380-1 M3 from behind through the lugs' pressed 304 sleeves 4.5 x 3.1 x 3 into brass M3 x 4 heat-set inserts pressed into the
        pads from their seat face, CLAMP 0.02 in front of the U); the plate's bottom edge straight at z 420.2 (nothing hangs into the push
        link's and lifter's sweep); ribs behind; camera and compute columns; 4 side lugs with brass M2 x 3 inserts for the skin's front
        half; the mic wing.
  heatsink_nonpreloaded_guard            a U over the compute heatsink (two legs 0.5 off its sides, a bar 0.6 over its top) hung from a tab
        clamped on the upper fan-bridge screw (pressed 304 set tube, 3 mm, on the upper bridge post's set tubes), a native B-rep on the legacy STEP's envelope (build_guard).
  head_skin_front / head_skin_back       the one-piece skin (original_profile_head_skin_v23, motor-refit) with its lower edge shaped
        for the throat (throat_cut), split on y SEAM_Y with SEAM_GAP (kit 2.4: a static split is a plane with a 0.3 mm gap).
        Front half: the face, its muzzle walls grown from inside to two lines and its chin's fold mended (face_walls,
        chin_repair), the eye collars cut back to the inner face (eye_collar_cuts); a boss at each carrier lug (pressed 304 set tube 3.5 x 2.1, an ISO 7380-1 M2x8 from outside in a well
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
for _p in (ROOT / "robot/body", ROOT / "robot/body/bom", ROOT / "robot/body/fastening", ROOT / "robot/body/standard-hardware", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import bom_config as BOM_CONFIG  # noqa: E402
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): set tubes and their lengths, the ISO 7092 M2.5 washer

ART = ROOT / "artifacts/robot/body/neck-head/head"
PARTS = ART / "parts"
DEFINITION = "head-unit"
CARRIER = "combined__head_sensor_compute_carrier"
SKIN_SRC_NAME = "original_profile_head_skin_v23"
SKIN_SRC = HERE / "head_skin_profile.py"   # the skin from its parameters (was motor-refit's generated npz, T-j5fwzv)
FRONT, BACK = "head_skin_front", "head_skin_back"

# ---------------------------------------------------------------------------------------------- skin split and screws
SEAM_Y = 5.0            # the neck-axes plane (owner M-z2kpw7)
SEAM_GAP = 0.3          # kit: static split
SEAT = 0.02             # screw-clamped faces (boss on lug, tab under boss): fit class seated [0, 0.02]; 0.1 read as clamp-stack gaps
WALL_MERGE = 0.6        # a boss or tab starts this far inside the skin wall, so it joins it
SLEEVE_OD, SLEEVE_ID = (HS.load()["tubes"]["sizes"]["M2"][k] for k in ("outer_dia_mm", "inner_dia_mm"))   # the set's M2 tube 3.5 x 2.1
                                                                                                         # (was the shop 3.0 x 2.1)
LUG_BOSS_R = 5.2        # boss round a skin screw (lug and joining): its well floor, the press's counter face (a 10 mm disc), has skin or boss
                        # all round (3.5 left 15-60 % of it open); the joining bosses are cut at the seam
WELL_CLEAR = 0.3        # radial clearance of the head in its well
HEAD_SINK = 0.1         # the head's top this far under the skin's outer surface on the axis
JOIN_OFF = 5.0          # joining screw axis in front of the seam
JOIN_CLIP = 0.6         # a joining boss stops this far short of the seam face (the front half's bed: off the bed outline, which mates the
                        # back half)
JOIN_BOSS_H = 2.5       # the front half's joining boss stands this far inside the wall's inner surface
TAB_R = 3.5             # back half tab half width round the insert (insert hole 3.2: 1.9 of wall)
TAB_T = 4.5             # tab thickness along the screw: insert 3.0 + tip bore 1.5
TAB_BACK = 6.0          # the tab runs this far behind the seam into the back wall
BACK_BED_FLAT = 0.3     # the back half's occiput (its bed) cut flat this deep: a 236 mm2 round contact with the centre of mass 4.1 inside it
                        # (the skin's own 101 mm2 facet had 12 corners under 100 deg and the centre of mass 1.9 outside); wall 1.65 -> 1.35
TIP_BORE = 2.4          # M2 clearance for the screw tip past an insert
LUG_SCREW_L, JOIN_SCREW_L = 8.0, 6.0    # owner M-z2kpw7: M2x8 into the carrier lugs, M2x6 joining the halves; each sleeve is the longest set
                                        # length that lets the screw's thread fill the whole M2 x 3 insert (the checks' reference)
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
    # as manifold3d gives it, a closed mesh; trimesh's processing merged near-coincident vertices of slivers and left the skins' files
    # unclosed, with stray faces (3 at the lugs, more wherever a cut grazes a faceted surface)
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False)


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
    """The one-piece skin, made from its parameters by head_skin_profile.py (no generated file read; T-j5fwzv)."""
    import trimesh
    import head_skin_profile
    m = head_skin_profile.head_skin()
    return trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=True)


# The neck opening in the skin's underside (kit: an opening is one simple closed curve in the joint's own coordinates): a superellipse in
# the yaw joint's plane (x, y) extruded along the yaw axis through the skin's bottom wall. Sized on the swept volume of every non-head
# part over neck yaw -60..60 x pitch -30..35 (5 x 1.25 deg) in the head frame: the old hole's rim came within 1.75 mm of the collar cap's
# screws (pitch -30), the yaw mount's screws and sleeves and the shoulder pitch screws (yaw +-60, pitch 30..35); this opening keeps the rim
# 2.7 mm off (voxel estimate, 0.5 mm grid). The chin itself still meets the torso's front shell from pitch +12 (yaw 60) / +18 (yaw 0) on;
# clearing it on the skin alone takes the lower muzzle (renders with the head-unit report), so that is left to the owner.
THROAT = dict(half_x=28.0, half_y=30.0, centre_y=6.0, n=2.4, z=(370.0, 425.0))


def throat_hole():
    """The neck opening's cutter (THROAT), a manifold."""
    import manifold3d as M
    t = THROAT
    ph = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
    c, sn = np.cos(ph), np.sin(ph)
    pts = np.c_[t["half_x"] * np.sign(c) * np.abs(c) ** (2 / t["n"]), t["centre_y"] + t["half_y"] * np.sign(sn) * np.abs(sn) ** (2 / t["n"])]
    return M.CrossSection([pts.tolist()]).extrude(t["z"][1] - t["z"][0]).translate((0.0, 0.0, t["z"][0]))


def throat_cut(skin):
    """The skin with the neck opening (THROAT) cut through its underside. Returns the manifold and a note."""
    t = THROAT
    hole = throat_hole()
    sk = mf(skin)
    out = sk - hole
    return out, (f"neck opening: superellipse half {t['half_x']:g} x {t['half_y']:g} at y {t['centre_y']:g} (n {t['n']:g}) along z: "
                 f"{sk.volume() - out.volume():.0f} mm3 off the underside")


THROAT_CORNER = (0.75, 0.9, 2.0)    # the front half's bed corners where the throat meets the seam face (70 deg) cut by a chamfer: legs up the
                                    # throat's wall and along the skin's outer surface (mm), tapered out over this length in front of the seam


def throat_corner_cuts(skin):
    """Cutters (manifolds) that chamfer the two corners of the front half's bed outline (its seam face) where the neck opening meets the
    skin's outer surface: the 70 deg corner becomes two of about 115 and 135 deg; each cutter tapers to a point THROAT_CORNER[2] in front
    of the seam face, so it leaves no flat face of its own."""
    import manifold3d as M
    t = THROAT
    y0 = SEAM_Y - SEAM_GAP / 2
    a, b, taper = THROAT_CORNER

    def corner(y, sgn):
        """The corner (|x|, z) where the opening's wall meets the skin's outer underside at y, and the underside's slope across x."""
        xt = t["half_x"] * (1.0 - abs((y - t["centre_y"]) / t["half_y"]) ** t["n"]) ** (1.0 / t["n"])
        zs = []
        for dx in (0.02, 1.0):
            h = ray_hits(skin, np.array([[sgn * (xt + dx), y, 300.0]]), np.array([0.0, 0.0, 1.0]))[0]
            zs.append(300.0 + h[0])
        return np.array([xt, zs[0]]), (zs[1] - zs[0]) / 0.98

    out = []
    for sgn in (-1.0, 1.0):
        C, slope = corner(y0 - 0.05, sgn)
        q1, q2 = C + (0.0, a), C + (b, slope * b)
        d = (q2 - q1) / np.linalg.norm(q2 - q1)
        tri = [q1 - 0.5 * d, q2 + 0.5 * d, C + (-0.6, -0.6)]
        # the point it tapers to lies 0.1 off the corner as it is there, in the opening and under the skin (the underside drops 0.17 mm
        # per mm forward and the opening's wall moves in): a point on the seam face's corner left a 0.07 mm sliver under the cutter for
        # the last 1.5 mm of its taper
        Ct = corner(y0 - taper, sgn)[0] - 0.1
        pts = [(sgn * u, y0 + 0.6, w) for u, w in tri] + [(sgn * Ct[0], y0 - taper, Ct[1])]
        out.append(M.Manifold.hull_points([tuple(map(float, p)) for p in pts]))
    return out


# ---------------------------------------------------------------------------------------------- the face's walls from inside
# The face skin (motor-refit's mesh) runs thinner than two lines (1.24 mm at the 0.62 line) in a band round the muzzle and down its sides
# (0.52 at x -27, z 420) and behind the mouth line; at the chin's middle (|x| < 1.2) the mesh folds where its two mirrored halves meet (a
# 0.3 mm lip leaning back under the floor outside, a 0.15 mm slit into the crease inside). The outer surface stays as it is, except the
# fold, where the lip's rear face is set upright as its neighbours' (the pocket behind it filled, up to 0.25 mm, under the chin) and a
# wedge fills the inner crease; every other wall of the muzzle region grows from inside to FACE_WALL: a band
# FACE_WALL_FROM .. FACE_WALL under the outer surface, a level set on a FACE_GRID grid, only within FACE_REACH of a spot thinner than
# FACE_WALL + 0.15, so it ends inside walls that are thick enough.
FACE_BOX = ((-34.0, -47.0, 398.0), (34.0, -16.0, 450.0))     # the muzzle region (world mm), clear of the eye windows (EYE_KEEP)
FACE_C = (0.0, -20.0, 425.0)        # inside the muzzle: a face of the skin whose normal points away from it is on the outer surface
EYE_KEEP = 11.0                     # faces within this of an eye window's axis (x +-20.9, z 456) are left out
FACE_WALL, FACE_WALL_FROM = 1.32, 0.3
FACE_REACH, FACE_GRID = 2.0, 0.15
CHIN_KEEP = ((-6.0, -43.0, 399.0), (6.0, -34.0, 408.0))   # the face walls band leaves this box (round the chin's fold) alone
# The fold mended by two hulls (y, z), full over |x| <= x0 and tapering to a point inside the material at |x| x1:
CHIN_LIP = (((-38.62, 401.70), (-38.52, 401.70), (-38.52, 402.30), (-38.80, 402.30), (-38.80, 401.95)), (0.9, 1.4),
            (-38.62, 401.85))           # the lip's pocket: its rear face upright at y -38.52 as at |x| 1.2, not leaning back over air
CHIN_WEDGE = (((-39.45, 404.05), (-38.6, 403.0), (-37.2, 403.7)), (1.6, 3.4),
              (-38.45, 403.05))         # the inner crease: from the front wall's inner face to the floor, over the slit


def chin_repair(whole):
    """The skin with its chin's fold mended: the lip's pocket filled (CHIN_LIP) and a wedge in the inner crease (CHIN_WEDGE)."""
    import manifold3d as M
    out = whole
    for prof, (x0, x1), tip in (CHIN_LIP, CHIN_WEDGE):
        pts = [(sg * x0, y, z) for sg in (-1, 1) for y, z in prof] + [(sg * x1, *tip) for sg in (-1, 1)]
        out = out + M.Manifold.hull_points([tuple(map(float, p)) for p in pts])
    return out, f"chin: fold mended (lip pocket and inner crease filled, {out.volume() - whole.volume():+.2f} mm3)"


def face_walls(whole, hole):
    """The material that brings the muzzle region's walls to FACE_WALL from inside (a manifold; the neck opening `hole` cut from it)."""
    import trimesh
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage import measure
    saved = list(sys.path)
    from checks.modules import walls as W          # the walls check's own sampling and ray reading (its import moves sys.path)
    sys.path[:] = saved
    sk = tm(whole)
    lo_b, hi_b = np.array(FACE_BOX[0]), np.array(FACE_BOX[1])
    tc, n = sk.triangles_center, sk.face_normals
    inb = np.all((tc > lo_b) & (tc < hi_b), axis=1)
    for sx in (-1.0, 1.0):
        inb &= np.hypot(tc[:, 0] - sx * 20.9, tc[:, 2] - 456.0) > EYE_KEEP
    inb &= ~np.all((tc > np.array(CHIN_KEEP[0])) & (tc < np.array(CHIN_KEEP[1])), axis=1)
    # spots thinner than FACE_WALL + 0.15, read as the walls check reads them (inward ray to a face looking back within 30 deg)
    sub = sk.submesh([np.flatnonzero(inb)], append=True)
    P, f, _ = W.samples(sub, spacing=0.25)
    N = sub.face_normals[f]
    d, hit = W._cast(sk, P - W.EPS * N, -N)
    wall, _ = W._split(sk, hit, -N, d)
    thin = P[wall < FACE_WALL + 0.15]
    if not len(thin):
        return None, "face walls: none under the target"
    # the outer surface: the faces looking away from the muzzle's inside
    outer = inb & (np.einsum("ij,ij->i", n, tc - np.array(FACE_C)) > 0)
    so = sk.submesh([np.flatnonzero(outer)], append=True)
    Q, fq, _ = W.samples(so, spacing=0.1)
    NQ = so.face_normals[fq]
    h = FACE_GRID
    lo = thin.min(0) - (FACE_REACH + 1.0)
    shape = np.ceil((thin.max(0) + FACE_REACH + 1.0 - lo) / h).astype(int) + 1
    occ = np.zeros(shape, bool)
    occ[tuple(np.round((thin - lo) / h).astype(int).T)] = True
    reach = ndimage.distance_transform_edt(~occ, sampling=h)
    R = reach < FACE_REACH
    ijk = np.argwhere(R)
    X = lo + ijk * h
    dist, k = cKDTree(Q).query(X, distance_upper_bound=FACE_WALL + 0.5, workers=-1)
    ok = np.isfinite(dist)
    kk = np.minimum(k, len(Q) - 1)
    depth = np.where(ok, dist * np.sign(np.einsum("ij,ij->i", Q[kk] - X, NQ[kk])), -9.0)    # > 0 under the outer surface
    val = np.maximum.reduce([FACE_WALL_FROM - depth, depth - FACE_WALL, reach[R] - FACE_REACH])
    vol = np.ones(shape + 2, np.float32)
    vol[tuple((ijk + 1).T)] = np.minimum(val, 1.0)
    v, fc, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(h, h, h))
    m = trimesh.Trimesh(v + lo - h, fc, process=False)
    if m.volume < 0:
        m.invert()
    add = mf(m).simplify(0.02) - hole
    return add, (f"face walls: {len(thin)} spots under {FACE_WALL + 0.15:.2f} in the muzzle region (thinnest {np.min(wall):.2f}); "
                 f"grown from inside to {FACE_WALL:g} ({add.volume():.0f} mm3 band)")


# ---------------------------------------------------------------------------------------------- the eye collars
# Behind each eye window the source skin carries a collar (bore r 7.8, outside r 9.8) from the skin's inner face (y -27.6 .. -28.3) to
# y -25.5. It locates nothing (the camera boards sit 0.2 (B0196) / 1.4 (B0410) behind its end, on the carrier's columns) and, printed
# up -y, its end starts in the air whatever its shape. It is cut back to the inner face: the face round each window, read by rays
# along +y in the ring EYE_FIT (r), is fitted as y = f(r, theta) about the axis (harmonics to EYE_HARM in theta, each quadratic in r: the
# face there runs nearly level along r and tilts with theta), and a cutter takes everything above the surface f - D(r), where D, along
# the window's axis below the fitted face, is
#   EYE_ROUND + EYE_SINK at the bore's rim, a quarter round of radius EYE_ROUND from the bore's wall into the face (the bore's
#     inner edge rounded, tangent to the bore at its rim, to the face at r 7.8 + EYE_ROUND),
#   EYE_SINK out to EYE_CUT_R (just past the collar's outside),
#   rising on an arc of radius EYE_RISE beyond it, so the cut leaves the real inner face at a glancing angle (no step, no ridge).
# The bore through the wall, the window and the outer face of the skin stay as they are.
EYES = ((-20.9, 456.0), (20.9, 456.0))     # (x, z) of the eye windows' axes (along y)
EYE_BORE_R = 7.8
EYE_FIT, EYE_HARM = (10.1, 12.6), 6       # the inner face is read in this ring round each axis (the collar ends at r 9.8)
EYE_ROUND, EYE_SINK, EYE_CUT_R, EYE_RISE = 0.5, 0.05, 10.0, 6.0
EYE_TOP = -24.0                            # the cutter's top (air: the collar ended at y -25.5)


def _eye_basis(r, t):
    """Fit basis about an eye's axis: 1, r, r^2 times cos / sin (k theta), k <= EYE_HARM."""
    return np.stack([r ** p * g(k * t) for k in range(EYE_HARM + 1) for g in ((np.cos,) if k == 0 else (np.cos, np.sin))
                     for p in range(3)], -1)


def eye_collar_cuts(skin):
    """Cutters (manifolds) that cut the eye collars back to the skin's inner face, and a note."""
    import trimesh
    out, notes = [], []
    th = np.linspace(0.0, 2 * np.pi, 360, endpoint=False)
    for cx, cz in EYES:
        # the inner face round the collar: the second hit of a ray along +y (outer face, inner face)
        rr, tt = np.meshgrid(np.linspace(*EYE_FIT, 12), np.linspace(0.0, 2 * np.pi, 180, endpoint=False), indexing="ij")
        rr, tt = rr.ravel(), tt.ravel()
        hits = ray_hits(skin, np.c_[cx + rr * np.cos(tt), np.full_like(rr, -60.0), cz + rr * np.sin(tt)], np.array([0.0, 1.0, 0.0]))
        y = np.array([h[1] - 60.0 if len(h) > 1 else np.nan for h in hits])
        ok = np.isfinite(y)
        c = np.linalg.lstsq(_eye_basis(rr, tt)[ok], y[ok], rcond=None)[0]
        res = y[ok] - _eye_basis(rr, tt)[ok] @ c
        # D(r) below the fitted face on a radial profile (r from inside the bore's air to where the cut is 0.3 over the face)
        a = np.linspace(0.0, np.pi / 2, 25)
        r_round = EYE_BORE_R + EYE_ROUND * (1 - np.cos(a))
        d_round = EYE_SINK + EYE_ROUND * (1 - np.sin(a))
        rise_end = math.sqrt(EYE_RISE ** 2 - (EYE_RISE - (EYE_SINK + 0.3)) ** 2)
        b = np.linspace(0.0, rise_end, 25)[1:]
        r_rise = EYE_CUT_R + b
        d_rise = EYE_SINK - (EYE_RISE - np.sqrt(EYE_RISE ** 2 - b * b))
        R = np.r_[EYE_BORE_R - 0.5, r_round, EYE_CUT_R, r_rise]
        D = np.r_[EYE_SINK + EYE_ROUND, d_round, EYE_SINK, d_rise]
        # an annular height field: bottom f - D, top EYE_TOP, closed by its inner and outer cylinders
        n, k = len(R), len(th)
        U, W = R[:, None] * np.cos(th)[None, :], R[:, None] * np.sin(th)[None, :]
        Rg, Tg = np.meshgrid(R, th, indexing="ij")
        bot = np.stack([cx + U, _eye_basis(Rg, Tg) @ c - D[:, None], cz + W], -1).reshape(-1, 3)
        top = np.stack([cx + U, np.full_like(U, EYE_TOP), cz + W], -1).reshape(-1, 3)
        idx = np.arange(n * k).reshape(n, k)
        i0, i1 = idx[:-1, :], idx[1:, :]
        j0, j1 = idx[:-1, np.r_[1:k, 0]], idx[1:, np.r_[1:k, 0]]
        o = n * k
        F = [np.c_[i0.ravel(), j0.ravel(), j1.ravel()], np.c_[i0.ravel(), j1.ravel(), i1.ravel()],
             np.c_[i0.ravel() + o, j1.ravel() + o, j0.ravel() + o], np.c_[i0.ravel() + o, i1.ravel() + o, j1.ravel() + o]]
        for ring in (idx[0], idx[-1]):
            r2 = np.roll(ring, -1)
            F += [np.c_[ring, r2 + o, r2], np.c_[ring, ring + o, r2 + o]]
        m = trimesh.Trimesh(np.vstack([bot, top]), np.vstack(F), process=False)
        trimesh.repair.fix_normals(m)
        out.append(mf(m))
        notes.append(f"x {cx:+.1f}: inner face fit rms {np.sqrt(np.mean(res ** 2)):.3f} / max {np.max(np.abs(res)):.3f} mm "
                     f"({ok.sum()} rays), y {np.min(y[ok]):.2f}..{np.max(y[ok]):.2f}")
    return out, "eye collars cut back to the inner face: " + "; ".join(notes)


def sleeve_len(span):
    """Longest M2 tube of the hardware set (3.5 x 2.1; lengths 2 / 3 / 4 / 6 / 8) not longer than span."""
    Ls = [float(L) for L in HS.load()["tubes"]["lengths_mm"] if L <= span + 1e-6]
    if not Ls:
        raise ValueError(f"no set M2 tube fits {span:.2f} mm")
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
    whole, chin_note = chin_repair(whole)
    walls_add, walls_note = face_walls(whole, throat_hole())
    front = whole ^ halfspace(1, hi=SEAM_Y - SEAM_GAP / 2)
    eye_cuts, eye_note = eye_collar_cuts(skin)
    for cutter in throat_corner_cuts(skin) + eye_cuts:
        front = front - cutter
    back = whole ^ halfspace(1, lo=SEAM_Y + SEAM_GAP / 2)
    back = back ^ halfspace(1, hi=float(skin.bounds[1][1]) - BACK_BED_FLAT)     # the occiput's bed flat
    ins = HH.sleeve("camera")                # catalogue brass M2 x 3 insert, hole 3.2 (the carrier's camera / mic inserts)
    ins_r, ins_len = float(ins["ro"]), float(ins["length"])
    import screw_plan as SPL
    k = SPL.standards()["head_types"]["ISO 7380-1"]["M2"]["k"]
    pt = float(SPL.standards()["point_mm"])
    dk = SPL.standards()["head_types"]["ISO 7380-1"]["M2"]["dk"]
    well_r = dk / 2 + WELL_CLEAR
    sleeves, inserts, screws, notes = [], [], [], []
    gl = np.arange(-LUG_BOSS_R - 0.4, LUG_BOSS_R + 0.4 + 1e-6, GRID)
    SL, TL = np.meshgrid(gl, gl, indexing="ij")
    # front half: the 4 carrier lug bosses (axis along x through the lug's insert)
    adds_f, cuts_f = ([walls_add] if walls_add is not None else []), []
    for i, (sgn, zl, xe) in enumerate(C.SKIN_LUGS):
        P, _ = skin_screw_site(skin, np.array([sgn * 90.0, C.SKIN_LUG_Y, zl]), np.array([-sgn, 0.0, 0.0]))
        fr = Frame(P, (-sgn, 0.0, 0.0))
        w_face = (sgn * (xe + SEAT) - P[0]) * (-sgn)                      # the boss's inner face, SEAT outside the lug's end face
        w_out, w_in = wall_depths(skin, fr, SL, TL)
        w_top = np.where(np.isfinite(w_in), w_in - WALL_MERGE, w_face - 0.5)
        adds_f.append(heightfield(fr, SL, TL, np.minimum(w_top, w_face - 0.5), np.full_like(SL, w_face)) ^ cyl(fr, LUG_BOSS_R, -20, 40))
        L = sleeve_len(min(w_face - (k + HEAD_SINK), LUG_SCREW_L - pt - ins_len - SEAT))   # the M2x8's thread fills the insert
        w_floor = w_face - L
        cuts_f += [cyl(fr, well_r, -20.0, w_floor), cyl(fr, SLEEVE_OD / 2, w_floor - 0.01, w_face + 1.0)]
        sleeves.append((fr.world(0, 0, w_floor), fr.world(0, 0, w_face), SLEEVE_OD, SLEEVE_ID))
        depth = ins_len + 1.5                    # the lug's insert and its tip bore (build_stage4 SKIN_TIP_DEPTH)
        screws.append(screw_plan_skin(f"head_skin_lug_#_{i}", "head_skin_lug", "M2", fr.world(0, 0, w_face + SEAT), -fr.a,
                                      L + SEAT, depth, ins_len))
        notes.append(f"lug {i}: x {sgn * xe:+.1f} z {zl:g}: wall {np.nanmin(w_in - w_out):.2f}..{np.nanmax(w_in - w_out):.2f}, "
                     f"sleeve {L:g}, head {w_floor - k:.2f} under the outer surface")
    # the 3 joining screws: front boss JOIN_OFF in front of the seam, back tab under it
    adds_b, cuts_b = [], []
    gs = np.arange(-TAB_R - 0.4, JOIN_OFF + TAB_BACK + 0.4 + 1e-6, GRID)
    # (half a step off: a grid line on the stadium's sides (t = +-TAB_R) split those faces into zero-area slivers, which read as a
    # 0 mm feature and 26 voids on the back half's tab once its axis was square to y, T-ehaxks round 6)
    gt = np.arange(-TAB_R - 0.3, TAB_R + 0.3 + 1e-6, GRID)
    S2, T2 = np.meshgrid(gs, gt, indexing="ij")
    for j, (nm, d, zj) in enumerate(JOINS):
        d = np.asarray(d, float)
        start = HEAD_C + np.array([0.0, SEAM_Y - JOIN_OFF - HEAD_C[1], (zj - HEAD_C[2]) if zj else 0.0]) + 90.0 * d
        P, a = skin_screw_site(skin, start, -d)
        # the axis square to y, the back half's slide (-y): along the skin's normal (0.2 deg toward y) the tab's face, 0.02 under the
        # boss face, crossed it 4.5 mm into the slide (0.054 mm3 on the way in, T-ehaxks round 6)
        a = np.array([a[0], 0.0, a[2]]) / math.hypot(a[0], a[2])
        fr = Frame(P, a)
        w_out, w_in = wall_depths(skin, fr, SL, TL)
        w_in0 =float(wall_depths(skin, fr, np.zeros((1, 1)), np.zeros((1, 1)))[1][0, 0])
        w_face = w_in0 + JOIN_BOSS_H
        w_top = np.where(np.isfinite(w_in), w_in - WALL_MERGE, w_face - 0.5)
        adds_f.append(heightfield(fr, SL, TL, np.minimum(w_top, w_face - 0.5), np.full_like(SL, w_face)) ^ cyl(fr, LUG_BOSS_R, -20, 40)
                      ^ halfspace(1, hi=SEAM_Y - SEAM_GAP / 2 - JOIN_CLIP))   # as wide as a lug boss (the press's counter face),
                                                                                   # cut short of the seam face (the bed)
        L = sleeve_len(min(w_face - (k + HEAD_SINK), JOIN_SCREW_L - pt - ins_len - SEAT))  # the M2x6's thread fills the insert
        w_floor = w_face - L
        cuts_f += [cyl(fr, well_r, -20.0, w_floor), cyl(fr, SLEEVE_OD / 2, w_floor - 0.01, w_face + 1.0)]
        sleeves.append((fr.world(0, 0, w_floor), fr.world(0, 0, w_face), SLEEVE_OD, SLEEVE_ID))
        # the back half's tab: flat face SEAT under the boss in front of the seam, rising into the back wall behind it
        w_t0 = w_face + SEAT
        # a flat-topped block (face to TAB_T) over the whole stadium, and behind the seam face (cut exactly in its plane, so the two merge
        # flush: a height field switching there left 0.16 mm steps) a block from inside the back wall down to the tab's bottom
        wo2, wi2 = wall_depths(skin, fr, S2, T2)
        stad = prism(fr, stadium_st(TAB_R, JOIN_OFF + TAB_BACK + 2.0), -20, 40) ^ halfspace(1, hi=SEAM_Y + TAB_BACK)   # the end a y plane:
        # the layers' plane (up -y), so the end's first layer is the whole section (a frame-square end on the tilted top axis left 0.41)
        bot = np.full_like(S2, w_t0 + TAB_T)
        root = np.where(np.isfinite(wi2), np.minimum(wi2 - WALL_MERGE, w_t0), w_t0)
        tab = ((heightfield(fr, S2, T2, np.full_like(S2, w_t0), bot) ^ stad)
               + (heightfield(fr, S2, T2, root, bot) ^ stad ^ halfspace(1, lo=SEAM_Y + SEAM_GAP / 2)))
        adds_b.append(tab)
        cuts_b += [cyl(fr, ins_r, w_t0 - 1.0, w_t0 + ins_len), cyl(fr, TIP_BORE / 2, w_t0 + ins_len - 0.2, w_t0 + TAB_T + 1.0)]
        inserts.append((fr.world(0, 0, w_t0), fr.world(0, 0, w_t0 + ins_len), 2 * ins_r, float(HH.thread("M2")["minor_dia"])))
        screws.append(screw_plan_skin(f"head_skin_join_#_{j}", "head_skin_join", "M2", fr.world(0, 0, w_t0), -fr.a, L + SEAT,
                                      TAB_T, ins_len))
        notes.append(f"join {nm}: P {np.round(P, 1).tolist()}, wall {w_in0:.2f}, sleeve {L:g}")
    for x in adds_f:
        front = front + x
    for x in cuts_f:
        front = front - x
    for x in adds_b:
        back = back + x
    for x in cuts_b:
        back = back - x
    return front, back, sleeves, inserts, screws, notes + [throat_note, chin_note, walls_note, eye_note]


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
GUARD_Y = (-4.9, 1.9, 5.8, 8.6)           # left leg front, right leg front, tab front (the upper bridge post's end: held_parts.py BRIDGE_TUBES,
                                          # set tubes 6 + 6 from the board's back face at -6.2), back (fan bridge plate): T-ehaxks round 7, the
                                          # tab 2.0 -> 2.8 thick on the set's 3 mm tube, which runs on 0.2 past the back face into the plate's
                                          # lifted compute boss (its tube starts at 8.8); the ISO 7092 washer between standoff_1 and the tab is gone
GUARD_TUBE_PAST = 0.2                     # the tab's tube past its back face (held_parts.py BOSS_LIFT)
GUARD_BAR_Z = (455.6, 456.9)              # bar over the heatsink (its top 455.09: 0.51 gap), 1.3 thick; its top stays under the mic
                                          # screw's driver path (mic_side_M2x6_0 along -x at z 458.28, blade 2.5: from z 457.03)
GUARD_HOLE = (17.665, 474.864)            # the fan-bridge screw (compute_M2p5_CS30_1) axis (x, z), along y
GUARD_SLEEVE = tuple(HS.tube("M3", GUARD_Y[3] + GUARD_TUBE_PAST - GUARD_Y[2])[k] for k in ("od", "id"))   # the set's M3 tube 4.5 x 3.1 on the M2.5 screw
                                          # (the set has no M2.5 tube; as the fan bridge plate), from the tab's front face to its back
GUARD_TAB_R = 3.5                         # tab's sides under the sleeve: 2.0 + 1.5 wall (1.3 read 1.1 past the edge rounds)
GUARD_TAB_DISC = (5.4, 3.9)               # the tab round the sleeve: a disc r 5.4 cut at x + 3.9 (ROCK4D's components 0.6 off there), so
                                          # the bed face round the sleeve (the press's counter face, a 10 mm disc) is flat over 92 % of it
GUARD_LEG_R_END = 0.6                     # plan corners of the bar (the bed outline's corners)
GUARD_LEG_END_R = 0.45                    # plan corners of a leg's bottom end (1.3 wide: 0.6 left a 0.1 mm edge between them)


def build_guard():
    """The heatsink guard as a native B-rep (kit: a U over the heatsink hung from a tab on the upper fan-bridge screw), on the legacy STEP's
    envelope (GUARD_SRC, no script): two legs beside the heatsink (0.5 mm off its sides), a bar 0.6 over its top and the tab clamped
    between the upper bridge post's tubes and the fan bridge plate. All back faces lie in the plate's plane (y 8.6), the print's bed (up -y): one island.
    Every edge off the bed plane rounded, the legs' ends round in plan; the tab's clamped hole carries a pressed
    304 sleeve (owner M-pxbsxq / M-evmrv6 / M-stwfam). Returns (solid, sleeve rows [(a, b, od, id)])."""
    import neck_core_parts as NCP
    from design_kit import connector as K
    yl, yr, yf, yb = GUARD_Y
    z0, z1 = GUARD_BAR_Z
    (lx0, lx1, lz), (rx0, rx1, rz) = GUARD_LEG_L, GUARD_LEG_R
    hx, hz = GUARD_HOLE
    r = GUARD_TAB_R
    rd, xd = GUARD_TAB_DISC
    # the bar runs from the right leg's front (y 1.9) to the plate and on under the whole tab, so the tab stands on it in an L-step and the
    # right leg is flush with it in front; the left leg runs on in front to y -4.9. The legs are their own extrusions with plan-rounded
    # bottom ends (bed outline corners); the bar's profile only carries their tops. The concave corners under the bar r 0.6 keep the
    # heatsink's top edges 0.5 off (a 1.5 root fillet came within 0.04). Edges in the bed plane stay sharp (first layer).
    lt = z0 - 1.5
    bar = NCP.union2d(NCP.rect(lx0, lx1, lt, z1), NCP.rect(lx0, hx + xd, z0, z1), NCP.rect(rx0, rx1, lt, z1))
    # the bar's top-right corner stays square under the tab (the tab's side runs on flush from it; in front of the tab the 3D rounds take it)
    bar = K.fillet_2d(bar, GUARD_LEG_R_END, r_inner=0.6, skip_xy=[(lx0, lt), (lx1, lt), (rx0, lt), (rx1, lt), (hx + xd, z1)])
    zt = z1 - 0.1
    disc = (NCP.circle(hx, hz, rd) & NCP.rect(hx - rd - 1.0, hx + xd, hz - rd - 1.0, hz + rd + 1.0)).faces()[0]
    tab = K.fillet_2d(NCP.union2d(NCP.rect(hx - r, hx + xd, zt, hz), disc), 1.0, skip_xy=[(hx - r, zt), (hx + xd, zt)])
    back = NCP.fuse(NCP.ext_y(bar, yr, yb), NCP.ext_y(tab, yf, yb))
    legl = NCP.ext_y(K.fillet_2d(NCP.rect(lx0, lx1, lz, z1), GUARD_LEG_END_R), yl, yb)
    legr = NCP.ext_y(K.fillet_2d(NCP.rect(rx0, rx1, rz, z1), GUARD_LEG_END_R), yr, yb)
    body = NCP.fuse(back, legl, legr)
    body, _ = NCP.round_all(body, 0.5, 0.75, where=lambda p: p[1] < yb - 0.6, what=GUARD)
    od, idd = GUARD_SLEEVE
    rows = [((hx, yf, hz), (hx, yb + GUARD_TUBE_PAST, hz), od, idd)]
    sol = NCP.cut(body, NCP.bore((hx, yf, hz), (hx, yb, hz), od / 2, (0.0, -1.0, 0.0)),
                  NCP.bed_chamfer((hx, yb, hz), (0.0, -1.0, 0.0), od / 2))       # the bore's entry in the bed face (elephant foot)
    sol = NCP.finish(sol, GUARD, rows, (0.0, -1.0, 0.0), -yb)
    return sol, rows


# ---------------------------------------------------------------------------------------------- the head carrier
# Kit pattern (docs/design/design-kit.md section 3, "rounding by construction"): a flat plate (an I from the neck head U's two lugs to
# the head's sensors) built from a few simple pieces, each an extrusion of a 2D-rounded outline or a revolved 2D-rounded profile with its
# own free edges rounded before it meets the next piece; each union rounds only its new junction (one OCC call); columns and bores carry
# their root and entry rounds in their profiles. Interfaces as before (common.stage_interface_specs, head_holes.py): seat inserts on the
# neck head U, camera columns + inserts, compute holes and printed columns, skin lugs + inserts, the mic wing with its boss, pin and port.
# Print up +y: the front on the bed (the camera columns' tips and the skin lugs' fronts).
CARRIER_OUTLINE = ((41.0, 420.2), (44.0, 423.0), (44.0, 476.0), (41.0, 480.3),
                   (-41.0, 480.3), (-44.0, 476.0), (-44.0, 423.0), (-41.0, 420.2))
# the plate's outline (x, z): its bottom straight at z 420.2 (the push link and the lifter sweep under it); the sides x +-44 from z 423
# (the plain compute posts at x -40.3 keep 3.7 to the side and 4.6 to the lower corner's slant); the top z 480.3 (the upper compute
# column's base r 4 and its root round keep 0.4 of flat plate under them; ROCK4D, up to z 481.1, is behind the plate)
PLATE_R, PLATE_R_IN = 2.0, 1.5          # plan corners of the plate (convex; concave: the lobe to the mic wing, its round 1.3 short of the wing)
EAR_R_IN = 3.0                          # concave plan corners where the seat ears meet the plate's bottom (the yaw case's peak there at 1.5)
WINDOWS = ((-21.0, 433.0, 15.0, 8.0), (-21.0, 456.0, 18.0, 16.0), (21.0, 458.0, 16.0, 16.0), (27.5, 433.0, 11.0, 9.5))
WINDOW_R = 2.0                          # lightening windows (centre x, z, width, height) and their plan corners
RIBS = ((-3.5, 2.0, 424.3, 476.0),      # spine (x -3.5 .. 2.0; notched at the camera inserts' press windows), up to 4.3 under the top
        (-24.0, 12.0, 423.2, 427.0),    # bottom rib: 1.4 over the seat discs, 1.2 left of the lower compute column's base
        (-31.0, 29.0, 440.3, 444.7),    # cross rib between the windows (in pieces between the press windows)
        (-10.0, 11.5, 455.0, 458.0),    # middle rib, between the large windows
        (-31.0, 2.0, 469.4, 473.6))     # top rib, left of the spine (the upper compute column's base is right of it)
RIB_Y = 1.25                            # rib height behind the plate (to y -10.15: ROCK4D's components start at -9.86)
RIB_R = 1.0                             # plan corners of the rib network
R_EDGE = 0.4                            # convex 3D rounds (kit r_outer ~0.4)
R_ROOT = 0.6                            # concave junction rounds (kit r_inner ~0.75; 0.6 where a 1.25 rib meets the plate)
BURY = 0.5                              # a piece starts this far inside the one it joins
COL_FLARE = 0.6                         # root round of a camera column on the plate face, in its revolved profile
BASE_FLARE = 0.4                        # root round of a compute column's base on the rear face (0.3 off the seat disc's root round)
PAD_EAR = 1.4                           # the plate's ear round a seat insert reaches this far past the seat discs (their junction rounds on
                                        # flat plate)
SEAT_BAR = ((-36.0, 12.5, 421.4, 427.5), (-11.0, 11.0, 421.4, 435.5), (22.5, 36.0, 421.4, 426.6))
# the seat bar in front of the plate's lower band (nothing of the cameras is below z 436): from x -36 (the plain compute post's washer at
# -40.3) to 12.5 (the lower compute column's counterbore at 17.7), 1.2 over the plate's bottom, under the lower windows; up to z 435.5
# between the camera columns (0.66 under the B0410 board; T-ehaxks round 4: with the seat at x +-13.4 a bar to 434 read the FEM 4.77
# against 4.80 at x 13.0, to 435.5 4.94); a second piece right of the counterbore under the lower-right window
SEAT_BAR_FRONT = None                   # the bar's front face: on the bed with the camera columns' tips (3.1 in front of the plate its front
                                        # face was a 49 mm flat ceiling over the bed)
COL_TIP_CHAMFER = 0.25                  # 45 deg chamfer on the bed edges (camera columns' tips, skin lugs' fronts): within the first layer
COL_SLOPE = math.tan(math.radians(15.0))   # a column's radius steps run at 15 deg to its axis (a soft kink, not a sharp edge)
CAM_INSERT_WALL = 1.3                   # camera column radius >= insert hole + this over the insert's length (2 lines + 0.06)
LUG_X0 = 41.0                           # skin lugs start 1.0 outside the camera boards (x +-40), 1.3 behind the lower lugs' tip bores
LUG_TIP = 1.2                           # tip bore past a lug insert (the M2x8's tip stands 0.98 past the insert)
LUG_R = 1.2                             # plan corners of a skin lug
LUG_REAR = 0.5                          # a lug runs this far behind the plate's rear face (its walls cross the plate: no flush faces)
WING_T = 1.4                            # mic wing thickness (x 46.8 .. 48.2, where the head skin closes in over it)
WING_FRONT = None                       # the wing's front: on the bed with the camera columns' tips (a wing front in the air was a floating
                                        # ceiling with a one-layer first slice)
WING_BACK = 7.0                         # the wing's back edge: 1.4 behind the mic boss
WING_LOW = (456.8, 453.0, -8.0)         # the wing's bottom z in front (0.6 over the skin's upper lug boss as the front half slides on),
                                        # behind (under the mic boss), and the y of the step between
WING_TOP = (464.6, 471.6, -7.8, -2.0)   # its top in front (its bed face 1.4 x 7.8: one island over 10 mm2) and behind, and the slant's ends (y)
LOBE_Z = (457.9, 462.3)                 # the plate's lobe out to the wing (in the plate's slab, buried 0.7 into the wing)
PORT_R = 0.4                            # entry round of the port relief on the wing's outer face
PORT_RIM = 0.3                          # the relief cutter's rim past that round (1.0 notched the mic boss's top, 2.4 from the port's axis)


def _cap_edges(sol, axis, vals):
    return [e for e in sol.edges() if any(abs(e.center().to_tuple()[axis] - v) < 1e-4 and e.bounding_box().size.to_tuple()[axis] < 1e-4
                                          for v in vals)]


def _round_caps(sol, axis, vals, r, what, chamfer=False):
    """Every edge of sol lying in one of the planes (coordinate `axis`) = vals rounded r (or chamfered r) in one OCC call."""
    from design_kit import connector as K
    import neck_core_parts as NCP
    es = _cap_edges(sol, axis, vals)
    out = NCP._chamfer_edges(sol, [(e.wrapped, r) for e in es]) if chamfer else K.fillet_edges(sol, [(e.wrapped, r) for e in es])
    if out is None:
        raise RuntimeError(f"{what}: {'chamfering' if chamfer else 'rounding'} {len(es)} cap edges at {'xyz'[axis]} {vals} by {r} failed")
    return out


def _yprism(face, y0, y1, r0=R_EDGE, r1=R_EDGE, what="piece", chamfer0=None):
    """A 2D-rounded outline (x, z) extruded across y0 .. y1, its caps' edges rounded r0 / r1 (None: sharp; chamfer0: a 45 deg chamfer
    on the y0 cap instead)."""
    import common as C
    sol = C.extrude_xy_to_y(face, y0, y1)
    if chamfer0:
        sol = _round_caps(sol, 1, [y0], chamfer0, what, chamfer=True)
    elif r0:
        sol = _round_caps(sol, 1, [y0], r0, what)
    if r1:
        sol = _round_caps(sol, 1, [y1], r1, what)
    return sol


def _junction(sol, parts, tol=1e-3):
    """Sharp edges (kit sharp_edges: faces at more than 20 deg) of sol lying on the boundary of every one of `parts`: a union's seam."""
    from build123d import Vertex
    from design_kit import connector as K
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    # an edge within tol of every part lies in the overlap of their boxes: filtering there first gives the same edges without the
    # normals and the distance tool on the rest of the growing carrier (design kit section 6, item 30: 18 of 33 s of the draft)
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    boxes = []
    for p in parts:                     # OCC's quick box encloses the part (the optimal one took 35 s on the rounded carrier)
        bb = Bnd_Box()
        BRepBndLib.Add_s(p.wrapped, bb)
        boxes.append(bb.Get())
    lo = np.max([b[:3] for b in boxes], axis=0) - 2 * tol
    hi = np.min([b[3:] for b in boxes], axis=0) + 2 * tol
    out = []
    for e, cv in K.sharp_edges(sol, where=lambda m: bool(np.all(m >= lo) and np.all(m <= hi))):
        v = Vertex(*map(float, K.edge_mid(e)))
        if all(BRepExtrema_DistShapeShape(v.wrapped, p.wrapped).Value() < tol for p in parts):
            out.append((e, cv))
    return out


def _fuse_round(a, b, what, r=R_ROOT):
    """a + b with its new junction edges rounded r (concave) / R_EDGE (convex) in one OCC call; raises when OCC cannot build it (the
    construction changes then, the part is never left sharp)."""
    from design_kit import connector as K
    import neck_core_parts as NCP
    u = NCP.fuse(a, b)
    es = _junction(u, [a, b])
    if not es:
        return u
    out = K.fillet_edges(u, [(e, R_EDGE if cv else r) for e, cv in es])
    if out is None or len(out.solids()) != 1:
        raise RuntimeError(f"{what}: junction rounds on {len(es)} edges ({sum(cv for _, cv in es)} convex) failed")
    return out


def _rev_y(c, prof, rounds):
    """Solid of revolution about the line through (x, z) of c along +y: prof = closed polygon of (radius, y), vertex i rounded."""
    from design_kit import connector as K
    return K.revolved((float(c[0]), 0.0, float(c[2])), (0.0, 1.0, 0.0), prof, rounds, ref=(1.0, 0.0, 0.0))


def _camera_column(c, bands, y_tip, y_plate, r_min, y_ins):
    """A camera column revolved about its insert axis, from its tip in the bed (y_tip, chamfered) to the plate's front face (y_plate,
    root round COL_FLARE in the profile). bands = [(y0, y1, r)] from head_holes.column_profile (the radius that keeps the board's
    components clear); each radius step runs at COL_SLOPE; over the insert (from y_ins) the radius is at least r_min.
    Returns (solid, base radius)."""
    pts = []
    r_prev = None
    for y0, y1, r_band in bands:
        raised = float(y1) > y_ins + 1e-6 and float(r_band) < r_min
        r = r_min if raised else float(r_band)
        if r_prev is None:
            pts += [(r - COL_TIP_CHAMFER, y_tip), (r, y_tip + COL_TIP_CHAMFER)]
        elif abs(r - r_prev) > 1e-3:
            if r > r_prev:                  # widening toward the plate: the slope starts where the narrower band ends
                ys = max(float(y0), pts[-1][1] + 0.05)
                if raised and float(y0) > y_ins - (r - r_prev) / COL_SLOPE:
                    ys = max(pts[-1][1] + 0.05, y_ins - (r - r_prev) / COL_SLOPE)    # reach r_min by the insert's front end
                if ys + (r - r_prev) / COL_SLOPE > y_plate - COL_FLARE - 0.1:      # no room before the root round: stay narrower
                    continue
                pts += [(r_prev, ys), (r, ys + (r - r_prev) / COL_SLOPE)]
            else:                           # narrowing toward the plate: the slope ends where the wider band ends
                ye = float(y0)
                pts += [(r_prev, ye - (r_prev - r) / COL_SLOPE), (r, ye)]
        r_prev = r
    prof = ([(0.0, y_tip)] + pts + [(r_prev, y_plate), (r_prev + COL_FLARE + 0.05, y_plate), (r_prev + COL_FLARE + 0.05, y_plate + BURY),
                                    (0.0, y_plate + BURY)])
    return _rev_y(c, prof, {len(prof) - 4: COL_FLARE}), r_prev, prof


def _cutter_y(c, segs, entry=None):
    """A bore along y at (x, z) of c: segs = [(y0, y1, r)] fused; entry = (y_face, r_round, sense): a round on the bore's rim in the
    face at y_face, built in a revolved profile (sense -1: the face looks toward -y, +1 toward +y)."""
    from design_kit import connector as K
    import neck_core_parts as NCP
    parts = [K.cyl((c[0], min(y0, y1), c[2]), (c[0], max(y0, y1), c[2]), r) for y0, y1, r in segs]
    if entry is not None:
        yf, rr, s = entry
        y0, y1, r0 = [g for g in segs if min(g[0], g[1]) - 1e-6 <= yf <= max(g[0], g[1]) + 1e-6][0]
        # inward no deeper than that segment, so a shallow counterbore keeps its floor (the plain compute posts: 0.5 mm)
        d = min(2.0, max((y0 - yf) * -s, (y1 - yf) * -s))
        # (radius, y): the bore wall from inside the part to the face, out along the face only as far as the round needs (wider, the air
        # ring shaved a 0.09 mm sliver off a front feature 4.2 mm from a plain compute post), back through the air side
        ro = r0 + rr + 0.3
        prof = [(0.0, yf - s * d), (r0, yf - s * d), (r0, yf), (ro, yf), (ro, yf + s * 1.0), (0.0, yf + s * 1.0)]
        parts.append(_rev_y(c, prof, {2: rr}))
    return NCP.fuse(*parts) if len(parts) > 1 else parts[0]


def build_carrier():
    """The head carrier as a native B-rep (kit: rounding by construction). Returns (solid, notes)."""
    import time
    import common as C
    import head_holes as HH
    import neck_core_parts as NCP
    from design_kit import connector as K
    import build_neck_head_connectors as B
    t0 = time.time()
    specs = C.stage_interface_specs()["stage4_head_sensor_compute_carrier"]
    yf, yr = (float(v) for v in HH.plate_faces())
    notes = []
    up = np.array([0.0, 1.0, 0.0])
    gl, gm, seat, sk, cam = specs["load"], specs["mic"], specs["support"], specs["skin"], specs["camera"]
    gc = gl["column"]
    # 1. the plate: the outline, an ear where a compute column's base would leave the plate, the lobe out to the mic wing; the windows;
    # both faces' edges rounded
    ears = []
    for post in gl["posts"]:
        if post["kind"] != "column":
            continue
        cx, cz = float(post["centre"][0]), float(post["centre"][2])
        need = float(gc["base_ro"]) + BASE_FLARE + R_EDGE + 0.3
        if cz + need > CARRIER_OUTLINE[3][1] or cz - need < CARRIER_OUTLINE[0][1]:
            ears.append(NCP.circle(cx, cz, need))
    for c in seat["centres"]:
        ears.append(NCP.circle(float(c[0]), float(c[2]), float(NCP.SEAT_LUG_R) + PAD_EAR))
    xf = float(gm["wing_face"])
    xt = xf + WING_T
    lobe = NCP.rect(CARRIER_OUTLINE[1][0] - 1.0, xf + 0.7, LOBE_Z[0], LOBE_Z[1])
    prof = K.fillet_2d(NCP.union2d(NCP.poly(*CARRIER_OUTLINE), *ears), PLATE_R, r_inner=EAR_R_IN)
    prof = K.fillet_2d(NCP.union2d(prof, lobe), PLATE_R, r_inner=PLATE_R_IN,
                       skip_xy=[(xf + 0.7, LOBE_Z[0]), (xf + 0.7, LOBE_Z[1])])      # the lobe's end is buried in the wing: square
    for x, z, w, h in WINDOWS:
        prof = (prof - K.fillet_2d(NCP.rect(x - w / 2, x + w / 2, z - h / 2, z + h / 2), WINDOW_R)).faces()[0]
    sol = _yprism(prof, yf, yr, R_EDGE, R_EDGE, what="carrier plate")
    notes.append(f"plate y {yf:g} .. {yr:g}: {len(ears) - len(seat['centres'])} ear(s) for the compute columns, 2 round the seat inserts, "
                 f"lobe to the mic wing z {LOBE_Z}")
    # 2. the ribs behind the plate: the rectangles' union less the camera inserts' press windows (the heated tip's path), each connected
    # piece one 2D-rounded outline extruded from inside the plate
    pc = float(cam["press_clear_mm"])
    import build123d as bd
    with bd.BuildSketch() as rsk:
        for r in RIBS:
            bd.add(NCP.rect(*r))
        for c in cam["centres"]:
            bd.add(NCP.rect(float(c[0]) - pc, float(c[0]) + pc, float(c[2]) - pc, float(c[2]) + pc), mode=bd.Mode.SUBTRACT)
    pieces = sorted(rsk.sketch.faces(), key=lambda f: -f.area)
    for k, f in enumerate(pieces):
        rib = _yprism(K.fillet_2d(f, RIB_R, r_inner=RIB_R), yr - BURY, yr + RIB_Y, None, R_EDGE, what="carrier rib")
        sol = _fuse_round(sol, rib, f"carrier rib {k}")
    notes.append(f"ribs: {len(pieces)} pieces, {sum(f.area for f in pieces):.0f} mm2")
    # 3. the seat: the plate carries an ear round each seat insert (PAD_EAR); in front of the plate a bar joins the two pads' fronts
    # (the discs round the inserts and a bar between them over the plate's bottom, SEAT_BAR_Z) from the insert's floor; behind it a disc
    # round each insert (the U lug's circle) to the seat face (CLAMP in front of the U). Every junction lies on the plate's flat faces.
    y_seat = float(seat["centres"][0][1])
    ins_len = float(seat["sleeve_len"])
    y_pad0 = y_seat - ins_len - float(B.SEAT_FLOOR)
    r_pad = float(NCP.SEAT_LUG_R)
    cs = [(float(c[0]), float(c[2])) for c in seat["centres"]]
    xa = max(abs(x) for x, _ in cs)
    y_bed = float(HH.column_profile()[0]["segments"][0][1])
    y_bar = y_bed if SEAT_BAR_FRONT is None else SEAT_BAR_FRONT
    front = NCP.union2d(*[NCP.circle(x, z, r_pad) for x, z in cs], NCP.rect(*SEAT_BAR[0]), NCP.rect(*SEAT_BAR[1]))
    for k, f in enumerate([K.fillet_2d(front, 1.5, r_inner=1.5), K.fillet_2d(NCP.rect(*SEAT_BAR[2]), 1.5)]):
        sol = _fuse_round(sol, _yprism(f, y_bar, yf + BURY, None, None, what="seat bar"), f"seat bar {k} (front)")
    for x, z in cs:
        sol = _fuse_round(sol, _yprism(NCP.circle(x, z, r_pad), yr - BURY, y_seat, None, R_EDGE, what="seat pad"), f"seat pad x {x:+g}")
    notes.append(f"seat: bar in front y {y_bar:g} .. {yf:g} ({SEAT_BAR}), discs behind to the seat face y {y_seat:g} (r {r_pad:g}), "
                 f"plate ears r {r_pad + PAD_EAR:g}")
    # 4. the skin lugs: blocks along y from the bed (the camera columns' tips) to LUG_REAR behind the plate, their bed edges chamfered
    y_bed = float(HH.column_profile()[0]["segments"][0][1])
    hy, hz = C.SKIN_LUG_HALF
    for sgn, zl, xe in C.SKIN_LUGS:
        x0, x1 = sorted((sgn * LUG_X0, sgn * xe))
        face = K.fillet_2d(NCP.rect(x0, x1, zl - hz, zl + hz), LUG_R)
        sol = _fuse_round(sol, _yprism(face, y_bed, yr + LUG_REAR, None, R_EDGE, what="skin lug", chamfer0=COL_TIP_CHAMFER),
                          f"skin lug x {sgn * xe:+g} z {zl:g}")
    # 5. the mic wing: its (y, z) outline extruded across x (the board's back face rests on its inner face), the plate's lobe buried in it
    zl0, zl1, yl = WING_LOW
    zt0, zt1, ys0, ys1 = WING_TOP
    yw = y_bed if WING_FRONT is None else WING_FRONT
    wing = NCP.poly((yw, zl0), (yl - 1.0, zl0), (yl + 1.0, zl1), (WING_BACK, zl1), (WING_BACK, zt1), (ys1, zt1), (ys0, zt0), (yw, zt0))
    wing = K.fillet_2d(wing, 1.2, r_inner=1.6, skip_xy=[(yw, zl0), (yw, zt0)])      # square on the bed
    w = C.extrude_xy_to_x(wing, xf, xt)
    es = [e for e in _cap_edges(w, 0, [xf, xt]) if e.center().Y > yw + 1e-3]       # the bed face's edges stay sharp (first layer)
    w = K.fillet_edges(w, [(e.wrapped, R_EDGE) for e in es])
    if w is None:
        raise RuntimeError("mic wing: cap rounds failed")
    sol = _fuse_round(sol, w, "mic wing")
    # the boss on the wing's skin side: a horizontal teardrop (its underside 45 deg toward the bed, -y) from inside the wing past the insert's
    # end and the screw's tip (head_holes.boss_ends), its end face rounded at its rim
    c_mic = np.asarray(gm["centres"][0], float)
    boss_end = float(gm["boss_ends"][0])
    ro = float(gm["boss"]["ro"])
    td = K.teardrop(float(c_mic[1]), float(c_mic[2]), ro, up=(-1.0, 0.0), top=ro * 1.01, tip_r=1.0)
    boss = _round_caps(C.extrude_xy_to_x(td, xt - BURY, boss_end), 0, [boss_end], R_EDGE, "mic boss")
    sol = _fuse_round(sol, boss, "mic boss")
    # the locating pin into the board's second hole (sharp: inside the board's hole, on the board's face)
    pin = gm["pin"]
    py, pz = float(pin["centre"][1]), float(pin["centre"][2])
    sol = NCP.fuse(sol, K.cyl((xf + BURY, py, pz), (xf - float(pin["length"]), py, pz), float(pin["dia"]) / 2.0))
    print(f"carrier: pieces joined in {time.time() - t0:.0f} s", flush=True)
    # 6. the camera columns (revolved, root round in the profile) and 7. the compute columns behind the plate
    sl = HH.sleeve("camera")
    cam_rmin = float(sl["ro"]) + CAM_INSERT_WALL
    for k, p in enumerate(HH.column_profile()):
        c = np.asarray(p["centre"], float)
        col, rb, _ = _camera_column(c, p["bands"], y_bed, yf, cam_rmin, float(cam["sleeve_starts"][k]))
        sol = NCP.fuse(sol, col)
        notes.append(f"camera column {k}: bands {[(round(a, 2), round(b, 2), r) for a, b, r in p['bands']]}, base r {rb:.2f}")
    for post in gl["posts"]:
        if post["kind"] != "column":
            continue
        c = np.asarray(post["centre"], float)
        ro_c, rb = float(gc["ro"]), float(gc["base_ro"])
        y_base = max(yr, float(post["floor"])) + float(gc["base_above_floor_mm"])
        top = float(post["column_top"])
        prof = [(0.0, yr - BURY), (rb + BASE_FLARE + 0.05, yr - BURY), (rb + BASE_FLARE + 0.05, yr), (rb, yr), (rb, y_base),
                (ro_c, y_base + (rb - ro_c)), (ro_c, top), (0.0, top)]
        sol = NCP.fuse(sol, _rev_y(c, prof, {3: BASE_FLARE, 4: 0.5, 5: 0.5}))
    print(f"carrier: columns in {time.time() - t0:.0f} s", flush=True)
    # 8. the holes: compute (plain through holes; the column posts' washer counterbore with an entry round on the front face), seat
    # inserts and their tip bores (the exit on the pad's front rounded), camera inserts from the rear face and their bores through the
    # columns, skin lug inserts (teardrops toward +y) with round tip bores, the mic insert (teardrop) and its bore, the port relief
    cuts = []
    # every compute post: the washer's counterbore from the front face to its floor, then a bore the set M3 tube slides in (its 4.5 OD +
    # tube_slip_mm), through the column to its end or through the plate to its rear face (T-v7bxz9 review: the clamp runs on the tubes)
    rt = HS.tube("M3", 3.0)["od"] / 2.0 + float(HH.POSTS["compute"]["tube_slip_mm"])
    for post, cpt in zip(gl["posts"], gl["centres"]):
        c = np.asarray(cpt, float)
        cb, fl = float(gl["counterbore_r"]), float(post["floor"])
        end = float(post["column_top"]) if post["kind"] == "column" else yr
        cuts.append(_cutter_y(c, [(yf - 1.0, fl, cb), (fl - 0.01, end + 1.0, rt)], entry=(yf, R_EDGE, -1)))
    for c in seat["centres"]:
        c = np.asarray(c, float)
        cuts.append(_cutter_y(c, [(y_seat - ins_len, y_seat + 1.0, float(seat["sleeve_ro"])),
                                  (y_bar - 1.0, y_seat - ins_len + 0.01, B.SEAT_TIP_BORE / 2)]))
    bore_r = float(cam["column"]["bore_dia"]) / 2.0
    for k, cpt in enumerate(cam["centres"]):
        y0, L = float(cam["sleeve_starts"][k]), float(cam["sleeve_lens"][k])
        c = np.asarray(cpt, float)
        cuts.append(K.cyl((c[0], y0, c[2]), (c[0], y0 + L + 1.0, c[2]), float(sl["ro"])))
        cuts.append(K.cyl((c[0], y_bed - 1.0, c[2]), (c[0], y0 + 0.01, c[2]), bore_r))
        cuts.append(NCP.bed_chamfer((c[0], y_bed, c[2]), (0.0, 1.0, 0.0), bore_r, COL_TIP_CHAMFER))   # the bore's exit in the bed
    for c, n in zip(sk["centres"], sk["normals"]):
        c, n = np.asarray(c, float), np.asarray(n, float)
        L = float(sk["sleeve_len"])
        cuts.append(NCP.bore(c, c + (L - 1.0) * n, float(sk["sleeve_ro"]), up, over=1.0))     # from 1.0 outside to the insert's end
        cuts.append(K.cyl(c + (L - 0.01) * n, c + (L + LUG_TIP) * n, B.SKIN_TIP_BORE / 2))
    c_ins = np.array([float(gm["sleeve_starts"][0]), c_mic[1], c_mic[2]])
    L_mic = float(gm["sleeve_lens"][0])
    if gm.get("at_wing_face"):          # the insert flush in the wing face (melted in from there), the screw's tip bore on through the boss
        cuts.append(NCP.bore(c_ins, c_ins + (L_mic - 1.0, 0.0, 0.0), float(gm["sleeve_ro"]), up, over=1.0))
        cuts.append(K.cyl(c_ins + (L_mic - 0.01, 0.0, 0.0), (boss_end + 1.0, c_mic[1], c_mic[2]), float(gm["wing"]["bore_dia"]) / 2.0))
    else:                               # pushed from the boss end up to a floor; the screw's clearance bore through the floor
        cuts.append(NCP.bore(c_ins + (1.0, 0.0, 0.0), (boss_end, c_mic[1], c_mic[2]), float(gm["sleeve_ro"]), up, over=1.0))
        cuts.append(K.cyl((xf - 1.0, c_mic[1], c_mic[2]), (c_ins[0] + 0.01, c_mic[1], c_mic[2]), float(gm["wing"]["bore_dia"]) / 2.0))
    port = gm["port"]
    pr = float(port["dia"]) / 2.0
    cuts.append(K.revolved((xt, float(port["y"]), float(port["z"])), (-1.0, 0.0, 0.0),
                           [(0.0, -1.0), (pr + PORT_R + PORT_RIM, -1.0), (pr + PORT_R + PORT_RIM, 0.0), (pr, 0.0), (pr, WING_T + 1.0),
                            (0.0, WING_T + 1.0)], {3: PORT_R}))
    sol = NCP.cut(sol, *cuts)
    print(f"carrier: holes in {time.time() - t0:.0f} s; volume {sol.volume:.0f} mm3, valid {sol.is_valid}", flush=True)
    return sol, notes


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
        # inscribed in the 64-gon bores the mesh-only parts are cut with (a 48-gon on the circle stood 0.13-0.19 mm3 in their walls)
        m = trimesh.creation.annulus(r_min=idd / 2, r_max=od / 2 * math.cos(math.pi / 64), height=L, sections=64)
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
    PARTS = out / "parts"
    PARTS.mkdir(parents=True, exist_ok=True)
    for f in PARTS.glob("*"):
        f.unlink()
    steel = BOM_CONFIG.density_g_mm3("Steel 304 sleeve")
    brass = BOM_CONFIG.density_g_mm3("Brass CuZn39Pb3 (CW614N)")
    recs = []
    # the carrier and its brass inserts
    stage = "stage4_head_sensor_compute_carrier"
    sol, cnotes = build_carrier()
    step = PARTS / f"{CARRIER}.step"
    export_step(sol, str(step))
    npz = PARTS / f"{CARRIER}.npz"
    C.save_solid_npz(sol, npz, tol=0.03)
    z = np.load(npz); m = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
    recs.append(dict(name=CARRIER, native_step=_rel(step), native_step_sha256=_sha(step), **_facts(npz, m), native_solid_count=1,
                     native_validity=[bool(sol.is_valid)], volume_mm3=round(float(sol.volume), 2),
                     **BOM_CONFIG.mass_record(CARRIER, float(sol.volume), DEFINITION),
                     head_unit="head_unit.build_carrier (T-v7bxz9): native design-kit B-rep, rounded by construction"))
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
                     material=f"1 304 set tube {GUARD_SLEEVE[0]:g} x {GUARD_SLEEVE[1]:g} x {GUARD_Y[3] + GUARD_TUBE_PAST - GUARD_Y[2]:g} (hardware set)",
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
    for name, rows, rho, what in ((f"{FRONT}_steel_sleeves", sleeves, steel, f"304 set tubes {SLEEVE_OD:g} x {SLEEVE_ID:g} (hardware set)"),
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
    doc = dict(source="robot/body/neck-head/head_unit.py build", parts=recs, notes=cnotes + notes, replaces=[SKIN_SRC_NAME])
    (out / "records.json").write_text(json.dumps(doc, indent=1, default=lambda o: np.asarray(o).tolist()))
    for n in notes:
        print(n)
    print(f"head unit: {len(recs)} records written to {_rel(out)}")


# ---------------------------------------------------------------------------------------------- compose
STALE = ("head_seat_", "head_skin_", "head_root_M3", "heatsink_guard_M2p5_washer_")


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
