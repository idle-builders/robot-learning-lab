"""Core + hip shell form (Idle T-5hh75w): ONE closed calm outer surface for torso and pelvis, cut into the fixed core and the
two hip-yaw pieces along seam surfaces of revolution about the hip yaw axes; every shell closes in itself (owner 2026-11-25).

Frame: +X right, -Y front, +Z up, mm (manifest). Every surface is closed-form. Each shell is the zero level set of ONE signed
distance field made from them with rounded booleans, so every rim is rounded (RIM) by construction; it is meshed by marching
cubes with every vertex moved onto the exact level (closed triangle meshes: mesh solids, like the thigh and arm shells).

  skin     plan section at height z: superellipse |x / A|^n + |(y - Yc) / B|^n = 1 (symmetric in x and about Yc).
           A, B, Yc: each one natural cubic spline in z through a few control values (S_Z; A_V, B_V, Y_V), times an end
           factor at the top and one at the bottom: e(t) = (1 - t^p)^(1/p), so the sides roll over smoothly into the top
           (Z_TOP) and under into the seat (Z_BOT). n is a smootherstep blend between the chest and the seat. As a distance:
           the tangent plane of the nearest of dense exact skin points.
  openings neck (circle about z), shoulders (ellipse about x), the cap opening about each yaw axis for the yaw link's column.
  seam     per hip a surface of revolution about the yaw axis: mid-curve rho = S_R (+ a smootherstep flare S_F at the
           bottom), a shoulder round R_SH into a shallow cone cap (CAP_SLOPE, from Z_CAP). Each shell has its own seam wall
           WS on its side of a hairline gap G (offsets of the mid-curve: piece p_i / p_o, core c_i / c_o), so at any yaw
           nothing inside shows through the seam.
  leg      the moving piece less the leg cavity (yaw-link frame), an outline in the pitch joint's own plane: inboard of the
           slot (x < X_S0) a drum R_DO about the pitch axis closes the piece under the pitch motor, its faces rise to a front
           ceiling H_F and a back ceiling H_B that curves down to H_B2 at the back skin (back_ceiling); over the yellow
           pitch-to-roll yoke (from X_S0 out, the one connector slot) the outline is an arch R_A about the pitch axis
           between the same ceilings. Walls WL round the cavity. Sized to the 151 library poses only.
  core     the skin outside both seams, less a leg opening on each side of the central keel (front and back): one quarter
           ellipse in the front / back view from the keel's side up to the hip piece's own cavity edge (K_*, KB_*), so the
           lower edge of core and piece is one curve (beside the seam ends it meets the piece's edge and falls away in one
           smootherstep, seam_drop); the keel keeps the battery cells between the legs, its bridge rounded KR (keel_round).
  rounds   every rim RIM; the leg openings RIM_OPEN; the piece's seam-end edges LIP (lip_round) and the drum's inboard
           corners R_DC under the skin (corner_round): what swings out of the body outline at hip yaw +-40 is rounded.
  wall     WALL inside the skin, WS at the seams, WL round the leg cavity.
  values   every configured value is in pelvis_form.bom.yaml (config:), read through bom_config.

Steps (run from the worktree root under memguard; scratch in .cache/work/pelvis-form, renders in ART/renders):
  build | kit | owner | rims | why | pieces | uncut | inside | clear | cradle | conflict | package | record
  [--set NAME=VALUE --tag=-name for a what-if variant in its own mesh folder]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ART = ROOT / "artifacts/robot/body/hip-shell/hip-section/pelvis-form"
PIECES_OUT = ROOT / "artifacts/robot/body/hip-shell/hip-section/pieces"   # generator `hip-pieces` (pelvis_form.bom.yaml)
SCR = ROOT / ".cache/work/pelvis-form"
sys.path.insert(0, str(ROOT / "robot/body"))

# ------------------------------------------------------------------------------------------------------------ parameters
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
import shop_sleeves as SS  # noqa: E402  shop sleeve sizes (M-stwfam; the pelvis core's, Torso section)
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): the hip pieces' mount tubes and screw lengths
import bom_config as BOM_CONFIG  # noqa: E402
from design_kit import raster as RASTER  # noqa: E402
CFG = BOM_CONFIG.section("pelvis-form")   # configured values: robot/body/hip-shell/hip_section/pelvis_form.bom.yaml config:
# Construction internals, tool settings and publishing data (configured-values rule, owner 2026-11-24: not robot
# configuration; moved from pelvis_form.bom.yaml config:, values unchanged). Read through pv() like the configured values.
CODE = {
    # mm: grid spacing of the moving piece's field (marching cubes; vertices are then moved onto the exact level)
    "GRID_H": 0.3,
    # mm: grid spacing of the core's field
    "GRID_H_CORE": 0.35,
    # triangles: decimation target of each moving piece's mesh
    "PIECE_FACES": 400000,
    # triangles: decimation target of the core's mesh (form study)
    "CORE_FACES": 900000,
    # triangles: decimation target of each core half's mesh (generator pelvis-core); 600000 until 2026-11-29: the decimation
    # thinned the 0.9 mm seam walls at the cut to 0.82 and left a 0.03 mm sliver by the neck opening the undecimated field has not
    "CORE_HALF_FACES": 1200000,
    # mm [x0, x1, y0, y1, z0, z1]: the hip pitch ST3025 case body (its STEP, R yaw-link frame; bottom long edges round PLUG_CASE_R about the pitch axis): the pocket and the cap opening keep CASE_GAP from it (case_sd)
    "CASE_BODY": (16.65, 57.4, -8.0, 12.0, 209.0, 249.0),
    # mm [x0, x1, y0, y1, z0, z1]: the case's rear bearing boss (its STEP): 45.35..45.42 mm from the yaw axis, so it keeps only what the seam wall leaves (0.36 mm; 1 mm needs S_R + 0.57, which puts the core's seam wall 0.19 mm into battery cells 08 / 09)
    "CASE_BOSS": (13.65, 16.65, -0.4, 4.5, 216.5, 221.5),
    # mm: the pitch case's bottom corners about the pitch axis (measured on its mesh)
    "PLUG_CASE_R": 13.31,
    # mm [x0, x1, y0, y1, z0, z1]: the right shoulder pitch case's box (its mesh bounds; the left mirrored), cut by CASE_CHAMFER_MM
    "CORE_CASE_BOX": (44.82, 81.13, -3.37, 21.37, 341.88, 387.12),
    # part globs: conflict drawing, orange: the battery cells between the hips and their cradle
    "CF_CELLS": ('Honeycomb_Cell_08_*', 'Honeycomb_Cell_09_*', 'combined__stage2_lower_pelvis_battery_cradle'),
    # part globs: conflict drawing: the cells the distance to the hip yaw axis is measured from
    "CF_CELL_ONLY": ('Honeycomb_Cell_08_Lower_Pelvis_?', 'Honeycomb_Cell_09_Lower_Pelvis_?'),
    # part globs: conflict drawing, blue: hip pitch motor cases and yaw-to-pitch parts
    "CF_HIP": ('?_hip_pitch_ST3025_case', '?_hip_yaw_to_pitch_combined*'),
    # part globs: conflict drawing, dark grey: thigh shells (the right one also ghosted at the deepest library hip pitch)
    "CF_THIGH": ('?_thigh_shell_front', '?_thigh_shell_back'),
    # study id: design-dashboard study the package / record steps publish
    "PUB_STUDY_ID": 'pelvis-shell-cheek-hip-tube',
    # text: study title
    "PUB_TITLE": 'Pelvis shell: closed core and hip pieces, hip drum with one connector slot',
    # robot sections: dashboard sections of the study
    "PUB_SECTIONS": ('Hip', 'Waist / pelvis', 'Torso / shell'),
    # part globs: parts of the selected body the core replaces (today's centre shells and the screws / nuts that join or mount them), left out of the published body
    "PUB_REPLACED": ('center_front_shell', 'center_back_shell', 'center_back_low_*', 'C_T01_chest__T02_back_*', 'T02_back_mount*'),
    # joints: dashboard sliders
    "PUB_MOTION": ('R_hip_yaw', 'R_hip_pitch', 'R_hip_roll', 'R_knee', 'L_hip_yaw', 'L_hip_pitch', 'L_hip_roll', 'L_knee'),
    # [label, slug, joint deltas deg]: posed static GLB views (joint values added to standing)
    "PUB_POSES": (('Climb step (R hip pitch -85 / roll -30 / yaw 30, knee 95), static export', 'climb-step', {'R_hip_pitch': -85.0, 'R_hip_roll': -30.0, 'R_hip_yaw': 30.0, 'R_knee': 95.0}), ('Deep squat (both hips pitch -85, knees 95), static export', 'deep-squat', {'R_hip_pitch': -85.0, 'L_hip_pitch': -85.0, 'R_knee': 95.0, 'L_knee': 95.0}), ('R hip yaw 30, static export', 'yaw-30', {'R_hip_yaw': 30.0}), ('Legs out (both hips roll -25), static export', 'legs-out', {'R_hip_roll': -25.0, 'L_hip_roll': -25.0})),
}
P = {k: BOM_CONFIG.unfrozen(v) if isinstance(v, tuple) else v for k, v in {**CODE, **dict(CFG)}.items()}   # --set what-ifs edit this copy


def pv(p=None):
    return dict(p or P)


# ------------------------------------------------------------------------------------------------------------ the skin
def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def endf(t, p):
    """(1 - t^p)^(1/p) for t in [0, 1] (1 below 0): a superellipse quarter, tangent-continuous where it starts."""
    t = np.clip(t, 0.0, 1.0)
    return np.maximum(1.0 - t ** p, 0.0) ** (1.0 / p)


def dims(z, q):
    z = np.asarray(z, float)
    from scipy.interpolate import CubicSpline
    A = CubicSpline(q["S_Z"], q["A_V"], bc_type="natural")(z)
    from scipy.interpolate import CubicSpline
    B = CubicSpline(q["S_Z"], q["B_V"], bc_type="natural")(z)
    A = A * endf((z - q["ZT_A"]) / (q["Z_TOP"] - q["ZT_A"]), q["PT_A"]) * endf((q["ZB_A"] - z) / (q["ZB_A"] - q["Z_BOT"]), q["PB_A"])
    B = B * endf((z - q["ZT_B"]) / (q["Z_TOP"] - q["ZT_B"]), q["PT_B"]) * endf((q["ZB_B"] - z) / (q["ZB_B"] - q["Z_BOT"]), q["PB_B"])
    Yc = CubicSpline(q["S_Z"], q["Y_V"], bc_type="natural")(z)
    n = q["N_LO"] + (q["N_UP"] - q["N_LO"]) * smootherstep((z - q["Z_N0"]) / (q["Z_N1"] - q["Z_N0"]))
    return A, B, Yc, n


def v_of_z(q, nv):
    """Section heights spaced evenly along the meridians (arc length of the widest of the two meridians x = A(z), y = B(z)),
    so the flat top and the round seat get as many rows as the sides."""
    z = np.linspace(q["Z_BOT"], q["Z_TOP"], 20001)
    A, B, _, _ = dims(z, q)
    ds = np.hypot(1.0, np.maximum(np.abs(np.gradient(A, z)), np.abs(np.gradient(B, z))))
    ds = np.minimum(ds, 200.0)
    s = np.r_[0, np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(z))]
    return np.interp(np.linspace(0, s[-1], nv), s, z)


def skin_grid(q, nu=160, nv=120):
    """Outer skin points (nv, nu, 3): rows of constant z from the bottom pole to the top pole (end rows are the poles)."""
    z = v_of_z(q, nv)
    A, B, Yc, n = dims(z, q)
    t = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    c, s = np.cos(t)[None], np.sin(t)[None]
    e = 2.0 / n[:, None]
    X = A[:, None] * np.sign(c) * np.abs(c) ** e
    Y = Yc[:, None] + B[:, None] * np.sign(s) * np.abs(s) ** e
    Z = np.broadcast_to(z[:, None], X.shape)
    return np.stack([X, Y, Z], -1)


def grid_normals(G):
    """Outward unit normals of a closed (periodic in u) grid with pole rows."""
    du = np.roll(G, -1, 1) - np.roll(G, 1, 1)
    dv = np.zeros_like(G)
    dv[1:-1] = G[2:] - G[:-2]
    N = np.cross(du, dv)
    N[0] = [0, 0, -1.0]
    N[-1] = [0, 0, 1.0]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    c = G[1:-1].reshape(-1, 3).mean(0)
    if np.mean(np.sum((G[1:-1] - c) * N[1:-1], -1)) < 0:
        N = -N
        N[0], N[-1] = [0, 0, -1.0], [0, 0, 1.0]
    return N


def grid_mesh(G, N=None):
    """Triangle mesh of a pole-capped grid: vertices, faces, normals (trimesh-ready)."""
    nv, nu = G.shape[:2]
    V = G[1:-1].reshape(-1, 3)
    NN = (grid_normals(G) if N is None else N)[1:-1].reshape(-1, 3)
    b, t = len(V), len(V) + 1
    V = np.vstack([V, G[0, 0], G[-1, 0]])
    NN = np.vstack([NN, [0, 0, -1.0], [0, 0, 1.0]])
    F = []
    idx = np.arange((nv - 2) * nu).reshape(nv - 2, nu)
    for i in range(nv - 3):
        a, c = idx[i], idx[i + 1]
        a1, c1 = np.roll(a, -1), np.roll(c, -1)
        F += np.c_[a, a1, c1].tolist() + np.c_[a, c1, c].tolist()
    r0, r1 = idx[0], idx[-1]
    F += np.c_[np.full(nu, b), np.roll(r0, -1), r0].tolist()
    F += np.c_[np.full(nu, t), r1, np.roll(r1, -1)].tolist()
    return V, np.array(F), NN


def skin_mesh(q, off=0.0, nu=220, nv=200):
    import trimesh
    G = skin_grid(q, nu, nv)
    N = grid_normals(G)
    if off:
        G = G - off * N
    V, F, NN = grid_mesh(G, N)
    m = trimesh.Trimesh(V, F, process=False)
    if m.volume < 0:
        m.invert()
    m.metadata["nrm"] = NN
    return m


# ------------------------------------------------------------------------------------------------------------ the body
SKIP_ROLES = {"cut_material", "adhesive_allocation", "authored_harness"}
OLD = ("center_front_shell", "center_back_shell")
OLD_FASTENERS = ("center_", "C_T0", "T02_")   # screws that join / mount the old centre shells (they go with them)


def load_body(path=None):
    """The selected body (robot/design.json), never a hand-made snapshot."""
    from checks import core
    return core.load_body(Path(path) if path else selected_manifest())


def internal_names(body):
    """Parts the skin must enclose at standing: what the old centre shells covered (torso link inside their box) plus the
    hip yaw-link parts (pitch motor cases, yaw-to-pitch connectors, yaw horns)."""
    out = []
    for n, p in body.parts.items():
        if n in OLD or p.get("role") in SKIP_ROLES or not p.get("mesh") or n.startswith(OLD_FASTENERS):
            continue
        b = np.array(p["bounds_mm"], float)
        lk = p["owning_link"]
        if lk == "torso" and p.get("role") != "body_shell" and b[0][2] > 195 and np.all(np.abs(b[:, 0]) < 90):
            out.append(n)
        elif lk in ("R_yaw_link", "L_yaw_link"):
            out.append(n)
    return out


def sample_pts(body, names, per_mm2=0.25, cap=4000):
    import trimesh
    out = {}
    for n in names:
        try:
            m = body.mesh(n)
        except Exception:  # noqa: BLE001
            continue
        k = int(np.clip(m.area * per_mm2, 200, cap))
        out[n] = np.vstack([trimesh.sample.sample_surface(m, k, seed=1)[0], m.vertices[:: max(1, len(m.vertices) // 1500)]])
    return out


def inside_margin(mesh, pts, dense=None):
    """Signed distance of points to a closed mesh, + inside (mm): sign from a ray-parity containment test, size from the
    nearest of the dense surface points (grid vertices about 1.5 mm apart: within about 0.3 mm)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.vertices if dense is None else dense)
    d = tree.query(pts)[0]
    return np.where(mesh.contains(pts), d, -d)


# ------------------------------------------------------------------------------------------------------------ renders
SHELL_FACES = 60000   # display decimation cap of body shells and covers (their edges read ragged at 7000: thigh / shin, 2026-11-25)


def is_shell(name, p):
    return p.get("role") == "body_shell" or "cover" in name


def scene(body, faces=7000, cache=True, name="scene.npz"):
    """Decimated display meshes of every visible part except the old centre shells (cached in the scratch folder); body
    shells and covers keep up to SHELL_FACES."""
    import trimesh
    from checks import bodylib as BL
    SCR.mkdir(parents=True, exist_ok=True)
    f = SCR / name
    if cache and f.exists():
        d = np.load(f, allow_pickle=True)
        return {n: trimesh.Trimesh(d[n + "/v"], d[n + "/f"], process=False) for n in d["names"]}
    out = {}
    drop = _replaced(pv(), list(body.parts))          # the parts the core replaces (old centre shells, their screws / nuts)
    for n, p in body.parts.items():
        if n in OLD or n in drop or n in pv()["PUB_NAMES"] or p.get("role") in SKIP_ROLES or not p.get("mesh") or BL.is_fastener(n, p):
            continue
        try:
            m = body.mesh(n)
        except Exception:  # noqa: BLE001
            continue
        cap = SHELL_FACES if is_shell(n, p) else faces
        if len(m.faces) > cap:
            m = m.simplify_quadric_decimation(face_count=cap)
        out[n] = m
    np.savez_compressed(f, names=np.array(list(out)), **{n + "/v": m.vertices for n, m in out.items()},
                        **{n + "/f": m.faces for n, m in out.items()})
    return out


VIEWS = {"front": (0, -1, 0), "side": (1, 0, 0), "back": (0, 1, 0), "3/4": (0.62, -0.78, 0.12), "3/4 back": (-0.6, 0.78, 0.15),
         "below 3/4": (0.55, -0.7, -0.45)}


def view_frame(w, crop, px):
    """Orthographic camera looking along -w over the projected box `crop`: dict(w, right, up, lo, hi, s, gx, gy)."""
    w = np.asarray(w, float); w = w / np.linalg.norm(w)
    up = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, w); right /= np.linalg.norm(right); up = np.cross(w, right)
    S = np.asarray(crop, float) @ np.c_[right, up]
    lo, hi = S.min(0), S.max(0)
    s = max(hi - lo) / px
    return dict(w=w, right=right, up=up, lo=lo, hi=hi, s=s, gx=np.arange(lo[0], hi[0], s), gy=np.arange(lo[1], hi[1], s))


def to_pixel(fr, p):
    """Image (column, row) of world points p (n, 3) in the image ray_image / layered_image return (row 0 at the top)."""
    p = np.atleast_2d(p)
    return np.c_[(p @ fr["right"] - fr["lo"][0]) / fr["s"], len(fr["gy"]) - 1 - (p @ fr["up"] - fr["lo"][1]) / fr["s"]]


def cast(items, fr, extra=None):
    """Ray-cast items in frame fr -> (ray index, depth toward the viewer, shaded rgb, |n . w|, per-face extra of the hit).
    Smooth normals, key light from above-left of the viewer, soft fill, a little specular."""
    import trimesh
    w, right, up = fr["w"], fr["right"], fr["up"]
    key = 0.65 * w + 0.6 * up - 0.45 * right; key /= np.linalg.norm(key)
    fill = 0.7 * w - 0.2 * up + 0.6 * right; fill /= np.linalg.norm(fill)
    M = trimesh.util.concatenate([it[0] for it in items])
    NV = np.vstack([it[1] for it in items])
    C = np.vstack([np.tile(it[2], (len(it[0].faces), 1)) if np.ndim(it[2]) == 1 else it[2] for it in items])
    X, Y = np.meshgrid(fr["gx"], fr["gy"])
    o = X.ravel()[:, None] * right + Y.ravel()[:, None] * up + w * (np.abs(M.vertices @ w).max() + 50.0)
    tri, ray, loc = M.ray.intersects_id(o, np.tile(-w, (len(o), 1)), multiple_hits=False, return_locations=True)
    bc = trimesh.triangles.points_to_barycentric(M.triangles[tri], loc)
    nrm = np.einsum("ij,ijk->ik", bc, NV[M.faces[tri]]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    fn = M.face_normals[tri] * np.where(M.face_normals[tri] @ w < 0, -1.0, 1.0)[:, None]
    nrm *= np.sign(np.einsum("ij,ij->i", nrm, fn))[:, None]
    bad = nrm @ w < 0.02
    nrm[bad] = fn[bad]
    h = key + w; h /= np.linalg.norm(h)
    sh = 0.22 + 0.62 * np.clip(nrm @ key, 0, 1) + 0.2 * np.clip(nrm @ fill, 0, 1) + 0.08 * np.clip(nrm @ up, 0, 1)
    sp = 0.16 * np.clip(nrm @ h, 0, 1) ** 50
    rgb = np.clip(C[tri] * sh[:, None] + sp[:, None], 0, 1)
    ex = None if extra is None else np.concatenate(extra)[tri]
    return ray, loc @ w, rgb, np.abs(nrm @ w), ex


def ray_image(items, w, crop, px=640):
    """Orthographic ray-cast image looking along -w. items: [(trimesh posed, vertex normals posed, rgb)]."""
    fr = view_frame(w, crop, px)
    n = len(fr["gx"]) * len(fr["gy"])
    img = np.tile(np.array([0.965, 0.965, 0.955]), (n, 1))
    ray, _, rgb, _, _ = cast(items, fr)
    img[ray] = rgb
    return img.reshape(len(fr["gy"]), len(fr["gx"]), 3)[::-1]


def layered_image(solid, ghosts, w, crop, px=640, bg=(1.0, 1.0, 1.0)):
    """Opaque `solid` items, then semi-transparent ghost layers over them (front surface of each, blended far to near).
    ghosts: [(items, per-face alpha arrays (one per item), edge_alpha)]: alpha grows by edge_alpha toward the silhouette.
    -> (image, frame)."""
    fr = view_frame(w, crop, px)
    n = len(fr["gx"]) * len(fr["gy"])
    img = np.tile(np.asarray(bg, float), (n, 1))
    depth = np.full(n, -np.inf)
    ray, d, rgb, _, _ = cast(solid, fr)
    img[ray], depth[ray] = rgb, d
    layers = []
    for items, alphas, edge in ghosts:
        ray, d, rgb, nd, a = cast(items, fr, alphas)
        a = np.clip(a + edge * (1 - nd) ** 3, 0, 1)
        keep = d > depth[ray]
        layers.append((ray[keep], d[keep], rgb[keep], a[keep]))
    if layers:
        R = np.concatenate([l_[0] for l_ in layers]); D = np.concatenate([l_[1] for l_ in layers])
        RGB = np.vstack([l_[2] for l_ in layers]); A = np.concatenate([l_[3] for l_ in layers])
        o = np.lexsort((D, R))                            # per pixel, far to near
        R, RGB, A = R[o], RGB[o], A[o]
        first = np.r_[True, R[1:] != R[:-1]]
        start = np.maximum.accumulate(np.where(first, np.arange(len(R)), 0))
        rank = np.arange(len(R)) - start
        for k in range(rank.max() + 1 if len(R) else 0):
            m = rank == k
            img[R[m]] = (1 - A[m, None]) * img[R[m]] + A[m, None] * RGB[m]
    return img.reshape(len(fr["gy"]), len(fr["gx"]), 3)[::-1], fr


GREY, NEWC = np.array([0.80, 0.80, 0.79]), np.array([0.86, 0.86, 0.85])


ARM = ("shoulder", "upper_arm", "forearm", "finger")


def posed_items(body, sc, new, q, grey=True, arms=True):
    """new: {name: (trimesh, link, rgb)} with metadata['nrm']; sc: scene meshes. -> ray_image items."""
    import trimesh
    items = []
    for n, m in sc.items():
        if not arms and any(a in body.parts[n]["owning_link"] for a in ARM):
            continue
        T = body.link_T(body.parts[n]["owning_link"], q)
        c = GREY * 0.82 if grey else np.array(body.parts[n].get("color") or [180, 180, 180, 255], float)[:3] / 255
        items.append((trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, process=False), m.vertex_normals @ T[:3, :3].T, c))
    for n, (m, link, col) in new.items():
        T = body.link_T(link, q) if link != "torso" else np.eye(4)
        items.append((trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, process=False), m.metadata["nrm"] @ T[:3, :3].T, col))
    return items


def sheet(body, sc, new, jobs, path, title, crop=None, px=620, ncol=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    crop = crop if crop is not None else np.array([[x, y, z] for x in (-175, 175) for y in (-110, 110) for z in (120, 440)], float)
    nr = int(np.ceil(len(jobs) / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(4.4 * ncol, 4.9 * nr), squeeze=False)
    for k, (lab, dq, w) in enumerate(jobs):
        q = {**body.standing, **dq}
        img = ray_image(posed_items(body, sc, new, q, arms=abs(np.asarray(w, float)[0]) < 0.9), w, crop, px)
        ax = axs.flat[k]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lab, fontsize=10)
    for ax in list(axs.flat)[len(jobs):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=90)
    plt.close(fig)
    print(path)


# ------------------------------------------------------------------------------------------------------------ pieces
# Every shell is the zero level set of one signed distance field (mm, + outside), built from the closed-form skin, the
# seam surfaces of revolution and the leg cavity with ROUNDED booleans (rint / runion): every convex edge comes out as a
# round of radius RIM and every concave one inside an opening as a fillet, by construction (no fillet pass on a cut solid).
# The fields are sampled on a grid (GRID_H), meshed (marching cubes), every vertex is moved onto the exact zero level
# (Newton steps on the field) and the mesh is decimated: closed triangle meshes (mesh solids, like the thigh and arm shells).
SEAM_Z_LO, SEAM_Z_TOP = 140.0, 300.0   # tool setting: the seam rasters run from below the skin to above the cap opening


def seam_mid(q, n=90):
    """Seam mid-curve side in the (rho, z) half plane about the hip yaw axis: [(rho, z)] from SEAM_Z_LO up to the shoulder
    (rho = S_R + S_F * smootherstep((S_F1 - z) / (S_F1 - S_F0)))."""
    z = np.linspace(SEAM_Z_LO, q["Z_CAP"] - q["R_SH"], n)
    return np.c_[q["S_R"] + q["S_F"] * smootherstep((q["S_F1"] - z) / (q["S_F1"] - q["S_F0"])), z]


def seam_cap(q):
    """Shoulder arc centre, the arc's end angle (deg from +rho) and the cap cone: the cap rises inward at CAP_SLOPE from the
    shoulder (a shallow cone about the yaw axis, so no horizontal ray runs along the seam gap) -> (c, a1, beta)."""
    c = (q["S_R"] - q["R_SH"], q["Z_CAP"] - q["R_SH"])
    return c, 90.0 + q["CAP_SLOPE"], np.radians(q["CAP_SLOPE"])


# seam offsets of the four wall faces (+ away from the piece): piece inner / outer, core inner / outer
def seam_offsets(q):
    return {"p_i": -(q["G"] / 2 + q["WS"]), "p_o": -q["G"] / 2, "c_i": q["G"] / 2, "c_o": q["G"] / 2 + q["WS_CORE"]}


def yaw_rho(q, X, side=1):
    return np.hypot(X[:, 0] - side * q["X_YAW"], X[:, 1] - q["Y_YAW"])


def rint(a, b, r):
    """Rounded intersection of two signed distance fields (convex edge rounded with radius r)."""
    u0, u1 = np.maximum(r + a, 0.0), np.maximum(r + b, 0.0)
    return np.minimum(-r, np.maximum(a, b)) + np.sqrt(u0 * u0 + u1 * u1)


def runion(a, b, r):
    """Rounded union (concave edge filleted with radius r)."""
    return -rint(-a, -b, r)


def _bilinear(F, s, i0, j0, I, J):
    """Bilinear sample of raster F (spacing s) at fractional indices: rows from coordinate I (origin i0), columns from J."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(F, [(np.asarray(I) - i0) / s, (np.asarray(J) - j0) / s], order=1, mode="nearest")


_SEAM_SD = {}
RASTER_SMOOTH = 0.15   # tool setting: Gaussian (mm) on the raster distance fields; their pixel steps showed as 0.03 mm ripples


def seam_sd(q, rho, z):
    """Signed distance (+ outside) of (rho, z) to the seam mid region about a hip yaw axis: inside the side (S_R + flare),
    the shoulder round R_SH and the cap cone (CAP_SLOPE), closed over the axis; Rev(d) = {seam_sd < d}. The cap opening
    for the yaw link's column (R_HOLE) is cut afterwards (column_sd). Raster of 0.05 mm, bilinear (cached per value set)."""
    from scipy import ndimage as nd
    key = tuple(q[k] for k in ("S_R", "S_F", "S_F0", "S_F1", "Z_CAP", "R_SH", "CAP_SLOPE"))
    if key not in _SEAM_SD:
        s = 0.05
        R, Z = np.meshgrid(np.arange(0, 80, s), np.arange(SEAM_Z_LO - 20, SEAM_Z_TOP + 20, s))
        side = seam_mid(q, 400)
        rs = np.interp(Z, side[:, 1], side[:, 0])
        c, a1, b = seam_cap(q)
        re, ze = c[0] + q["R_SH"] * np.cos(np.radians(a1)), c[1] + q["R_SH"] * np.sin(np.radians(a1))
        m = (Z <= c[1]) & (R <= rs)
        m |= (Z > c[1]) & ((np.hypot(R - c[0], Z - c[1]) <= q["R_SH"]) | ((R <= re) & (Z <= ze + (re - R) * np.tan(b)))
                           | ((R <= c[0]) & (R >= re) & (Z <= c[1] + np.sqrt(np.maximum(q["R_SH"] ** 2 - (R - c[0]) ** 2, 0)))))
        m &= Z >= SEAM_Z_LO
        sd = np.where(m, -nd.distance_transform_edt(m), nd.distance_transform_edt(~m)) * s
        _SEAM_SD[key] = (nd.gaussian_filter(sd, RASTER_SMOOTH / s).astype(np.float32), s)
    sd, s = _SEAM_SD[key]
    return _bilinear(sd, s, SEAM_Z_LO - 20, 0.0, z, rho)


COLUMN_BELOW, COLUMN_ABOVE = 7.0, 12.0   # mm about Z_CAP: the column cut's band (cap walls only)


def column_sd(q, X, side=1):
    """The cap opening about the yaw axis for the yaw link's column: a cylinder R_HOLE through the cap walls only (from
    COLUMN_BELOW below to COLUMN_ABOVE above Z_CAP; inside the torso, hidden), as a signed distance (+ outside). Its floor
    (z 243.5) stays above the piece's front ceiling and the slot's arch (Z_P + R_A + WL = 241.95; at 241.5 it shaved the
    arch's top to 0.3 mm): at 12 mm below (z 238.5) it sliced the ceiling's
    sloped step from the front to the back ceiling outboard of the bracket, leaving 32 deg knife edges 0.24-0.6 mm thick
    (walls check edge readings, 2026-11-28); nothing of the yaw link lies in that band outboard of the bracket."""
    return np.maximum(yaw_rho(q, X, side) - q["R_HOLE"],
                      np.maximum(X[:, 2] - (q["Z_CAP"] + COLUMN_ABOVE), (q["Z_CAP"] - COLUMN_BELOW) - X[:, 2]))


# ---- the skin as a signed distance: the superellipse level rho(x, y, z) = 1, projected by Newton steps (exact to ~1e-3 mm
# near the surface, first order further out, where only the sign matters)
_TAB = {}


def _skin_tab(q):
    key = tuple(np.ravel([q[k] for k in ("Z_TOP", "Z_BOT", "ZT_A", "PT_A", "ZT_B", "PT_B", "ZB_A", "PB_A", "ZB_B", "PB_B", "N_UP",
                                         "N_LO", "Z_N0", "Z_N1")]).tolist()) + tuple(np.ravel(q["A_V"] + q["B_V"] + q["Y_V"] + q["S_Z"]).tolist())
    if key not in _TAB:
        z = np.linspace(q["Z_BOT"], q["Z_TOP"], 80001)
        A, B, Yc, n = dims(z, q)
        _TAB.clear()
        _TAB[key] = (z, np.maximum(A, 1e-6), np.maximum(B, 1e-6), Yc, n)
    return _TAB[key]


def skin_rho(q, X):
    """Superellipse level of points (1 on the outer skin, < 1 inside), continued outside the z range of the skin."""
    tab = _skin_tab(q)
    return _skin_rho_at(tab, X, _skin_dims(tab, X[:, 2]))


def _skin_dims(tab, zs):
    """The skin's (A, B, Yc, n) at heights zs (table lookups: the expensive part of skin_rho)."""
    tz, tA, tB, tY, tn = tab
    z = np.clip(zs, tz[0] + 1e-6, tz[-1] - 1e-6)
    if len(z) > 4096:                            # sorted heights: np.interp's search starts from the last index (same values,
        o = np.argsort(z)                        # 4x faster on surface points; a grid chunk's few hundred heights repeat)
        zo = z[o]
        out = []
        for t in (tA, tB, tY, tn):
            r = np.empty_like(z)
            r[o] = np.interp(zo, tz, t)
            out.append(r)
        return tuple(out)
    return tuple(np.interp(z, tz, t) for t in (tA, tB, tY, tn))


def _skin_rho_at(tab, X, dims):
    tz = tab[0]
    A, B, Yc, n = dims
    S = (np.abs(X[:, 0]) / A) ** n + (np.abs(X[:, 1] - Yc) / B) ** n
    rho = S ** (1.0 / n)
    out = np.maximum(tz[0] - X[:, 2], X[:, 2] - tz[-1])
    return np.where(out > 0, np.maximum(rho, 1.0) + out, rho)


def _skin_level_grad(q, X, d=1e-3):
    """skin_rho - 1 at X and its central-difference gradient (step d), as central differences of skin_rho - 1 compute
    them, value for value: the x and y steps leave z as it is, so they reuse the lookups at X (3 lookups instead of 7)."""
    tab = _skin_tab(q)
    dims = _skin_dims(tab, X[:, 2])
    f0 = _skin_rho_at(tab, X, dims) - 1.0
    g = np.empty_like(X)
    for k in range(3):
        e = np.zeros(3); e[k] = d
        Xp, Xm = X + e, X - e
        dp, dm = (dims, dims) if k < 2 else (_skin_dims(tab, Xp[:, 2]), _skin_dims(tab, Xm[:, 2]))
        g[:, k] = ((_skin_rho_at(tab, Xp, dp) - 1.0) - (_skin_rho_at(tab, Xm, dm) - 1.0)) / (2 * d)
    return f0, g


_SKT = {}


def _skin_tree(q):
    """Dense exact skin points (the closed-form grid, about 0.2 mm apart) with their outward normals, in a KD-tree."""
    from scipy.spatial import cKDTree
    key = id(_skin_tab(q))
    if key not in _SKT:
        G = skin_grid(q, 2400, 1400)
        N = grid_normals(G)
        P, NN = G[1:-1].reshape(-1, 3), N[1:-1].reshape(-1, 3)
        _SKT.clear()
        # sliding-midpoint splits: the points are a regular (u, v) grid on the skin, and on them the default median splits made
        # each query 10-15x slower (same nearest points and distances, measured 2026-12-20)
        _SKT[key] = (cKDTree(P, balanced_tree=False, compact_nodes=False), P, NN)
    return _SKT[key]


SKIN_PLANE_IN = 3.0   # mm: inside the skin, the tangent-plane distance is used this deep (beyond a wall's 2.0 mm): the distance to the
                      # nearest of the dense points rippled +-0.15 mm at 2 mm depth under the flat top (its rings lie ~1.2 mm apart in
                      # plan), which grooved the core's inner top face and left 0.005 mm slivers by the neck opening (2026-11-29)


def sd_skin(q, X, band=6.0):
    """Signed distance (+ outside) to the outer skin: within `band` of it the distance to the tangent plane of the nearest
    of the dense exact skin points (error well under 0.01 mm), further out first order (rho - 1) / |grad rho|; the sign
    from the superellipse level rho - 1."""
    f0, g = _skin_level_grad(q, X)
    d = f0 / (np.linalg.norm(g, axis=1) + 1e-12)
    out = np.maximum(q["Z_BOT"] - X[:, 2], X[:, 2] - q["Z_TOP"])
    d = np.where(out > 0, np.maximum(np.abs(d), out), d)
    sel = (np.abs(d) < band) | (X[:, 2] > q["Z_TOP"] - 25.0) | (X[:, 2] < q["Z_BOT"] + 10.0)   # first order is poor at the poles
    if sel.any():
        tree, P, N = _skin_tree(q)
        dist, i = tree.query(X[sel], k=6, workers=1, distance_upper_bound=band)
        far = ~np.isfinite(dist[:, 0])                                       # farther than band: the first order, at least band
        i = np.minimum(i, len(P) - 1)
        dp = np.einsum("ijk,ijk->ij", X[sel][:, None, :] - P[i], N[i])      # tangent-plane distances of the 6 nearest
        w = np.where(np.isfinite(dist), np.exp(-0.5 * ((np.where(np.isfinite(dist), dist, 0) - np.where(far, 0, dist[:, 0])[:, None]) / 0.12) ** 2), 0.0)
        dp = np.abs((w * dp).sum(1) / np.maximum(w.sum(1), 1e-12))
        s_ = np.where(f0[sel] > 0, 1.0, -1.0)
        near = dist[:, 0] < np.where(s_ < 0, SKIN_PLANE_IN, 1.0)
        d[sel] = np.where(far, s_ * np.maximum(np.abs(d[sel]), band), s_ * np.where(near, dp, dist[:, 0]))
    return d


# ---- the leg cavity of the moving piece, in the pitch joint's (v, h) plane: v = forward (-y) from the pitch axis, h = up
def back_ceiling(q, V):
    """Back ceiling height over v (behind the drum / arch): H_B down to V_B1, then one smootherstep down to H_B2 at V_B2 and
    level behind it (one calm curve, no facet)."""
    return q["H_B2"] + (q["H_B"] - q["H_B2"]) * smootherstep((V - q["V_B2"]) / (q["V_B1"] - q["V_B2"]))


_CAV_SD = {}


def cavity_sd(q, zone):
    """Raster signed distance (+ in the cavity, i.e. outside the piece's material) of the zone's outline in (v, h), 0.1 mm,
    corners rounded C_F: 'drum' (x < X_S0: the drum R_DO about the pitch axis with its faces up to the front ceiling H_F
    and the back ceiling) or 'slot' (from X_S0 out: the arch R_A over the yoke between the same ceilings)."""
    from scipy import ndimage as nd
    key = (zone,) + tuple(q[k] for k in ("R_DO", "H_F", "H_B", "V_B1", "V_B2", "H_B2", "R_A", "C_F"))
    if key not in _CAV_SD:
        s = 0.1
        V, H = np.meshgrid(np.arange(-80, 80, s), np.arange(-60, 60, s))
        r = np.hypot(V, H)
        lim = back_ceiling(q, V)
        if zone == "drum":
            R = q["R_DO"]
            piece = (r <= R) | ((np.abs(V) <= R) & (H >= 0)) | ((V >= R) & (H >= q["H_F"])) | ((V <= -R) & (H >= lim))
        else:
            R = q["R_A"]
            vf, vb = np.sqrt(R ** 2 - q["H_F"] ** 2), -np.sqrt(R ** 2 - q["H_B"] ** 2)
            piece = ((V >= vf) & (H >= q["H_F"])) | ((V <= vb) & (H >= lim)) | ((r >= R) & (V > vb) & (V < vf) & (H > 0))
        c = int(round(q["C_F"] / s))
        piece = RASTER.disk_open(RASTER.disk_close(piece, c), c)   # the same pixels as ndimage's, 25x faster
        sd = np.where(piece, -nd.distance_transform_edt(piece), nd.distance_transform_edt(~piece)) * s
        _CAV_SD[key] = (nd.gaussian_filter(sd, RASTER_SMOOTH / s).astype(np.float32), s)
    return _CAV_SD[key]


def seam_drop(q, rho):
    """Core's leg-opening edge beside a seam end, relative to the hip piece's own cavity edge (mm, + up), as a function of
    the distance rho from the hip yaw axis: 0 at the seam (the core's edge meets the piece's), one smootherstep down to
    -K_DROP at S_R + K_W (below the skin there, so the arch beside the keel takes over in the rounded union). Replaces a
    strip of constant height and width K_W, whose sides read as a box step under the core's ledge (owner 2026-11-26, 17)."""
    rho = np.asarray(rho, float)
    return q["K_DROP"] * smootherstep(1.0 - (rho - q["S_R"]) / q["K_W"]) - q["K_DROP"]


_DROP_SD = {}


def above_drop(q, z0, rho, z):
    """Signed distance (+ above) of (rho, z) to the edge z0 + seam_drop(rho) in the (rho, z) half plane about the yaw
    axis: a raster of 0.05 mm (distance transform, cached per value set), so the steep fall reads as a distance, not a
    height."""
    from scipy import ndimage as nd
    key = tuple(q[k] for k in ("S_R", "K_W", "K_DROP"))
    if key not in _DROP_SD:
        st = 0.05
        R, H = np.meshgrid(np.arange(0.0, 120.0, st), np.arange(-120.0, 60.0, st))
        m = H < seam_drop(q, R)
        sd = np.where(m, -nd.distance_transform_edt(m), nd.distance_transform_edt(~m)) * st
        _DROP_SD[key] = (nd.gaussian_filter(sd, RASTER_SMOOTH / st).astype(np.float32), st)
    sd, st = _DROP_SD[key]
    return _bilinear(sd, st, -120.0, 0.0, np.asarray(z, float) - z0, rho)


def leg_material(q, X):
    """Signed distance (- inside) of the moving piece's material left by the leg cavity (right yaw-link frame): the drum-zone
    outline inboard of X_S0, the slot outline from there out; the drum's end face rounded RIM, the slot's end wall filleted
    RIM where it meets the arch."""
    v, h = -(X[:, 1] - q["Y_P"]), X[:, 2] - q["Z_P"]
    md = _bilinear(*cavity_sd(q, "drum"), -60.0, -80.0, h, v)
    ms = _bilinear(*cavity_sd(q, "slot"), -60.0, -80.0, h, v)
    return rint(md, runion(ms, X[:, 0] - q["X_S0"], q["R_END"]), q["R_END"])


def plug_sd(q, X):
    """Yaw-link parts that pass through the moving piece's walls at the slot's inboard end (right yaw-link frame), grown by
    PLUG_GAP, as cutters (signed distance, - inside): the yaw-to-pitch bracket plate (PLUG_PLATE, a slab across y that
    hangs from the yaw horn through the cap opening into the slot; cut as its exact offset, a rounded slit) and the pitch
    case end (case_sd, CASE_BODY), from the drum's end wall out to the case end."""
    g = q["PLUG_GAP"]
    x0, x1, y0, y1, z0 = q["PLUG_PLATE"]
    dp = np.abs(X[:, :2] - [(x0 + x1) / 2, (y0 + y1) / 2]) - [(x1 - x0) / 2, (y1 - y0) / 2]   # the plate's plan rectangle,
    rect = np.linalg.norm(np.maximum(dp, 0), axis=1) + np.minimum(dp.max(1), 0)          # grown by g: its exact offset (a slot
    plate = np.maximum(rect - g, (z0 - g) - X[:, 2])                                      # with round ends left 0.36 mm at its corners)
    # the case end: its exact offset by g (case_sd), from the drum's end wall out; a box with PLUG_ROUND edges stood inside
    # that offset at the case's bottom long edges and left a 0.8 mm fin of the end wall 0.68 mm under them (2026-11-28)
    case = np.maximum(case_sd(q, X) - g, (q["X_S0"] - q["WL"] - 1.0) - X[:, 0])
    return np.minimum(plate, case)


OUTPUT_BOX = (44.2, 63.0, -7.4, 11.4, 228.4)   # mm: the ST3025 pitch output's box (its mesh, R yaw-link frame at standing): x0, x1, y0, y1, top


def output_passage_sd(q, X):
    """Cutter (- inside) through the ceilings over the pitch output: its plan box grown PLUG_GAP, from PLUG_GAP over its top
    up to the column cut. The piece goes on along +z over the mounted output (assembly step right_leg:p040); the column
    cut's floor did this until 2026-11-28 (z 238.5) and sliced the ceiling step into knife edges, so the passage is its own
    vertical cut (with the floor at 243.5 the arch closed over the output: 41.7 mm3 on the path)."""
    g = q["PLUG_GAP"]
    x0, x1, y0, y1, top = OUTPUT_BOX
    d = np.abs(X[:, :2] - [(x0 + x1) / 2, (y0 + y1) / 2]) - [(x1 - x0) / 2 + g, (y1 - y0) / 2 + g]
    rect = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    # its outboard end slopes out 45 deg above the front ceiling's underside: the piece prints up +x, and the vertical end face
    # (x 64) under the ceilings was a 3.8 mm2 ceiling over nothing (floating, one-layer slivers at the layer x 64.0, 2026-11-29)
    end = (X[:, 0] - (x1 + g)) * np.sqrt(0.5) - np.maximum(X[:, 2] - (q["Z_P"] + q["H_F"]), 0.0) * np.sqrt(0.5)
    ext = np.maximum.reduce([np.abs(X[:, 1] - (y0 + y1) / 2) - ((y1 - y0) / 2 + g), (x1 + g) - X[:, 0], end])
    cut = np.minimum(rect, ext)
    return np.maximum.reduce([cut, (top + g) - X[:, 2], X[:, 2] - (q["Z_CAP"] - COLUMN_BELOW + 1.0)])


def case_sd(q, X, sweep=False):
    """The hip pitch servo case as a signed distance (+ outside), right yaw-link frame: its body CASE_BODY (a box whose bottom
    long edges are the round PLUG_CASE_R about the pitch axis) and its rear bearing boss CASE_BOSS (a box), both from its STEP.
    sweep: the boss also swept up to the cap opening (CAP_OPEN_Z0), the path it takes when the case drops in."""
    def box(b):
        lo, hi = np.array([b[0], b[2], b[4]]), np.array([b[1], b[3], b[5]])
        d = np.abs(X - (lo + hi) / 2) - (hi - lo) / 2
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    cyl = np.hypot(X[:, 1] - q["Y_P"], X[:, 2] - q["Z_P"]) - q["PLUG_CASE_R"]
    boss = list(q["CASE_BOSS"])
    if sweep:
        boss[5] = max(boss[5], q["CAP_OPEN_Z0"] + 1.0)
    return np.minimum(np.maximum(box(q["CASE_BODY"]), np.minimum(cyl, q["Z_P"] - X[:, 2])), box(boss))


def seam_inner_rho(q):
    """Distance of the piece's seam wall inner face from the hip yaw axis (the side): S_R - G / 2 - WS."""
    return q["S_R"] - q["G"] / 2 - q["WS"]


def case_pocket_sd(q, X, outer=None):
    """Case pocket (cutter, - inside): every wall of the piece keeps CASE_GAP from the pitch case (case_sd), thinned on the
    inside only and never below CASE_WALL from the piece's outer solid `outer` (piece_outer); the seam wall (WL thick there,
    the hollow keeps WL from the outer solid) is cut no farther than its nominal inner face seam_inner_rho (a WS wall): the
    case's rear boss keeps what that leaves (0.37 mm), along its whole way down from the cap opening (case_sd sweep)."""
    c = np.maximum(case_sd(q, X, sweep=True) - q["CASE_GAP"], yaw_rho(q, X) - seam_inner_rho(q))
    return c if outer is None else np.maximum(c, outer + q["CASE_WALL"])


def case_jacket_sd(q, X, s=None):
    """Material the piece keeps round the pitch case (- inside): CASE_GAP + CASE_WALL from the case (case_sd), below the
    cap opening (CAP_OPEN_Z0), inboard of the drum's end (X_S0) and inside the piece's seam face (p_o). Joined to the outer
    solid (rounded RIM), it bulges the form out where the form came closer to the case than that: the drum's inboard
    corners (R_DC round: 0.88 mm gap and 0.81 mm walls, 2026-11-28) and the drum's end round at the case's bottom edges
    (R_END: 0.28 mm gap), so the pocket keeps CASE_GAP and its walls CASE_WALL everywhere."""
    s = seam_sd(q, yaw_rho(q, X), X[:, 2]) if s is None else s
    return np.maximum.reduce([case_sd(q, X) - (q["CASE_GAP"] + q["CASE_WALL"]), X[:, 0] - q["X_S0"], X[:, 2] - q["CAP_OPEN_Z0"],
                              s - seam_offsets(q)["p_o"]])


def cap_open_sd(q, X, boss_strip=False):
    """Cap opening for the pitch case (cutter, - inside), right yaw-link frame: the case's plan footprint (CASE_BODY and the
    rear boss CASE_BOSS in x / y) grown by CASE_GAP, plan corners rounded CAP_OPEN_R, through the cap from CAP_OPEN_Z0 up, and
    no farther from the hip yaw axis than CAP_OPEN_RLIM (a lip of the seam shoulder stays round the opening; the boss strip
    runs out to the seam wall's inner face). The case and its output drop in along -z onto the drum; the core's cap covers
    the opening at every yaw (it lies inside the seam surface of revolution)."""
    g, r = q["CASE_GAP"], q["CAP_OPEN_R"]
    def rect(x0, x1, y0, y1):
        c, hw = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2]) - r
        d = np.abs(X[:, :2] - c) - hw
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r
    b, s = q["CASE_BODY"], q["CASE_BOSS"]
    rho, low = yaw_rho(q, X), q["CAP_OPEN_Z0"] - X[:, 2]
    body = np.maximum.reduce([rect(b[0] - g, b[1] + g, b[2] - g, b[3] + g), rho - q["CAP_OPEN_RLIM"], low])
    boss = np.maximum.reduce([rect(s[0] - g, b[0] + 2 * r, s[2] - g, s[3] + g), rho - seam_inner_rho(q), low])
    # the boss strip runs through the seam shoulder from where the shoulder starts (Z_CAP - R_SH) up: cut only to the wall's
    # inner face there, the shoulder's outer face crossed that face at z ~249.5 and left a feather edge (0.006 mm, 2026-11-28);
    # below it the seam wall keeps its WS with a level top
    x_out = q["X_YAW"] - (q["S_R"] + q["S_F"] + 2.0)
    through = np.maximum.reduce([rect(x_out, b[0] + 2 * r, s[2] - g, s[3] + g), (q["Z_CAP"] - q["R_SH"]) - X[:, 2], low])
    # boss_strip: the boss strip alone, cut sharp by the caller: its face is the seam wall's inner face, and a rounded
    # intersection of two coincident faces moved that face 0.12 mm into the wall (0.78 mm left of WS, 2026-11-28)
    return boss if boss_strip else np.minimum(body, through)


# ---- mount of the piece on the yaw-to-pitch bracket (T-zqs8fr): two M3 button heads from below through the front
# and back ceilings (MOUNT_XY), each through a 304 sleeve pressed into a boss of the piece, into an ISO 4032 nut in an arm of
# the bracket (hip_yaw_screws.py builds the arms from the same values). Right yaw-link frame; the left piece mirrors it.
_UP = {}


def print_up(name):
    """Print up direction (unit vector, manifest frame) of part `name` from its definition entry (process.up, e.g. "-z", or a
    vector [x, y, z]: a tilted print, T-7d5w9w). Read once per process: the field functions ask on every evaluation, and
    reading the definitions took 0.08 s each time."""
    if name not in _UP:
        _UP[name] = _print_up(name)
    return _UP[name].copy()


def _print_up(name):
    u = BOM_CONFIG.part_entry(name)["process"]["up"]
    if isinstance(u, (list, tuple)):
        v = np.asarray(u, float)
        return v / np.linalg.norm(v)
    u = str(u).strip()
    v = np.zeros(3)
    v["xyz".index(u[-1])] = -1.0 if u.startswith("-") else 1.0
    return v


def teardrop_sd(X, c, a, r, up):
    """Signed distance (- inside, exact up to the tip's planes) of a teardrop bore of radius r about the line (c, a): the circle
    and, toward the print up `up` projected normal to a, the two 45 deg planes tangent to it meeting at r x sqrt(2) from the
    axis, so the bore's roof in the print is two 45 deg slopes instead of a flat ceiling. A bore along `up` stays round."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    d = X - np.asarray(c, float)
    p = d - np.outer(d @ a, a)
    circ = np.linalg.norm(p, axis=1) - r
    u = np.asarray(up, float) - a * (a @ up)
    if np.linalg.norm(u) < 0.2:                         # within 12 deg of the print up: no roof to print
        return circ
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    pu, pw = p @ u, p @ w
    c45 = np.sqrt(0.5)
    wedge = np.maximum.reduce([(pu + pw) * c45 - r, (pu - pw) * c45 - r, r * c45 - pu])
    return np.minimum(circ, wedge)


def mount_sites(q):
    """The two mount sites: axis (x, y), clamp face z (boss top / arm underside), nominal ceiling underside z, nut seat z
    (the nut's lower face), arm top z and the arm's plan (x0, x1, y0, y1 of its straight part; round end r at the screw)."""
    out = []
    for i, (name, (x, y), zf, zu) in enumerate(zip(("front", "back"), q["MOUNT_XY"], q["MOUNT_FACE_Z"],
                                                     (q["Z_P"] + q["H_F"], q["Z_P"] + q["H_B"]))):
        R, ya = q["MOUNT_ARM_R"], q["MOUNT_ARM_Y"][i]
        zn = zf + q["MOUNT_NUT_WALL"]
        top = zn + MOUNT_NUT_M + q["MOUNT_NUT_CLEAR"] + q["MOUNT_ROOF"]
        y0, y1 = (y - R, max(y + R, ya)) if name == "front" else (min(y - R, ya), y + R)
        out.append(dict(name=name, x=float(x), y=float(y), z_face=float(zf), z_under=float(zu), z_nut=float(zn), z_top=float(top),
                        arm=(float(x - R), float(q["MOUNT_ARM_X1"]), float(y0), float(y1)), r=float(R)))
    return out


BORE_CHORD = 0.02      # mm on the sleeve bore's radius: the meshed bore's chords lie inside the circle (0.134 mm3 of the 4.5 mm
                       # sleeve's 64-gon in it, geometry check 2026-11-28); the press fit is the printer's hole offset, not the CAD
MOUNT_NUT_M = 2.4      # ISO 4032 M3 nut height (robot/actuators/interfaces/standard-parts.json via screw_plan; checked in mount_hardware)


def _arm_plan_sd(X, site, grow=0.0, y_in=None):
    """Plan signed distance of a bracket arm's box (x0 .. x1, y0 .. y1; the bracket's arm is a bar of rounded section inside
    it, hip_yaw_screws.py mount_arms), grown by `grow`; y_in replaces the arm's plate-side y end (the cap cut runs on to the
    case opening there)."""
    x0, x1, y0, y1 = site["arm"]
    if y_in is not None:
        y0, y1 = (y0, y_in) if site["name"] == "front" else (y_in, y1)
    lo, hi = np.array([x0, y0]), np.array([x1, y1])
    d = np.abs(X[:, :2] - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - grow   # the exact offset: corners round `grow`
                                                       # (a box grown square left 0.3 mm wedges of the cap at its corners, 2026-11-29)


def mount_boss_sd(q, X):
    """The piece's bosses (- inside): a teardrop round each sleeve (MOUNT_BOSS_R, its point toward -x at 45 deg, the
    piece prints up +x) from inside the ceiling up to the clamp face; the top edge rounded 0.4 mm."""
    out = np.full(len(X), np.inf)
    R = q["MOUNT_BOSS_R"]
    for s in mount_sites(q):
        dx, dy = X[:, 0] - s["x"], X[:, 1] - s["y"]
        circ = np.hypot(dx, dy) - R
        c45 = np.sqrt(0.5)
        wedge = np.maximum.reduce([(-dx + dy) * c45 - R, (-dx - dy) * c45 - R, dx + R * c45])   # from the tangent points on
        plan = np.minimum(circ, wedge)
        z = np.maximum(X[:, 2] - s["z_face"], (s["z_under"] + 0.5) - X[:, 2])
        out = np.minimum(out, rint(plan, z, 0.4))
    return out


def mount_head_z(q, s, n=48):
    """Head top plane of a site: the highest point of the piece's underside skin over the head disc (dk / 2, and the
    axis), from the field without the mount (bisection along z), so no part of the head stands proud of the skin."""
    import screw_plan as SP
    st = SP.standards()
    hd = st["head_types"][q["MOUNT_HEAD"][0]][q["MOUNT_HEAD"][1]]["dk"] / 2.0
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.r_[[[s["x"], s["y"]]], np.c_[s["x"] + hd * np.cos(a), s["y"] + hd * np.sin(a)],
                np.c_[s["x"] + 0.5 * hd * np.cos(a), s["y"] + 0.5 * hd * np.sin(a)]]
    lo, hi = np.full(len(pts), s["z_under"] - 3.0), np.full(len(pts), s["z_under"] + 1.0)   # lo outside (below), hi in the ceiling
    f = lambda z: _field_base(q, np.c_[pts, z])   # noqa: E731
    assert (f(lo) > 0).all() and (f(hi) < 0).all(), "mount head disc: the ceiling is not where MOUNT_FACE_Z / H_F / H_B say"
    for _ in range(40):
        m = (lo + hi) / 2
        o = f(m) > 0
        lo, hi = np.where(o, m, lo), np.where(o, hi, m)
    zs = (lo + hi) / 2
    return float(zs.max()), float(zs.min())


def mount_seat_z(q, s, zh):
    """Head seat z of a hip-piece site: the lower end of the longest set tube (hardware set, T-nbjes7) from the nut seat that
    keeps the button head (k) inside the skin (its outer face at or above zh, the skin's highest point over the pocket); the
    head sinks the rest deeper into its pocket (4.5 -> 4: 0.5 mm)."""
    import screw_plan as SP
    hs, th, _ = q["MOUNT_HEAD"]
    k = SP.standards()["head_types"][hs][th]["k"]
    ss = HS.tube(th, s["z_nut"] - (zh + k))
    return s["z_nut"] - ss["length"] * ss["pieces"]


def mount_cut_sd(q, X, heads):
    """Cutter (- inside) for each sleeve bore and button-head pocket, from the sleeve end out through the skin."""
    import screw_plan as SP
    hd = SP.standards()["head_types"][q["MOUNT_HEAD"][0]][q["MOUNT_HEAD"][1]]["dk"] / 2.0
    out = np.full(len(X), np.inf)
    for s, zh in zip(mount_sites(q), heads):
        r = np.hypot(X[:, 0] - s["x"], X[:, 1] - s["y"])
        z = X[:, 2]
        rb = teardrop_sd(X, [s["x"], s["y"], 0.0], [0.0, 0.0, 1.0], q["MOUNT_SLEEVE"][0] / 2 + BORE_CHORD, print_up(q["PUB_NAMES"][1]))
        bore = np.maximum(rb, np.abs(z - (zh + s["z_face"]) / 2) - ((s["z_face"] - zh) / 2 + 1.0))   # roof 45 deg toward the print up
        z_seat = mount_seat_z(q, s, zh)
        pocket = np.maximum(r - (hd + q["MOUNT_POCKET_CLEAR"]), z - z_seat)     # the button head's pocket, seat -> out through the skin
        out = np.minimum.reduce([out, bore, pocket])
    return out


def mount_cap_sd(q, X):
    """Cap cut over each bracket arm (- inside): the arm's plan + MOUNT_GAP, from the clamp face + MOUNT_CAP_DZ up, so the
    piece passes the arms going up along +z; plan corners rounded by the grown round end."""
    out = np.full(len(X), np.inf)
    for s in mount_sites(q):
        y_in = q["MOUNT_CAP_Y"][0 if s["name"] == "front" else 1]
        out = np.minimum(out, np.maximum(_arm_plan_sd(X, s, q["MOUNT_GAP"], y_in), (s["z_face"] + q["MOUNT_CAP_DZ"]) - X[:, 2]))
    return out


def corner_round(q, a, z=None):
    """Round (mm) of the piece's edges between its seam face and the leg cavity at skin distance a (sd_skin, - inside):
    RIM_OPEN at the skin (the opening's outline), R_DC from DC_DEPTH under it (the drum's inboard front and back corners,
    which swing out when the piece turns: rounded in plan about the yaw axis), one smootherstep between. Round the drum's
    bottom (z below the pitch axis by more than -DC_H1) the round falls to R_DC_LOW at -DC_H0 (one smootherstep in z): the
    pitch case's bottom inboard edges sit 1.9 mm inside the drum and 4.3 mm inside the seam there, which an R_DC round cuts."""
    r = q["R_DC"]
    if z is not None:
        r = q["R_DC_LOW"] + (q["R_DC"] - q["R_DC_LOW"]) * smootherstep((np.asarray(z, float) - q["Z_P"] - q["DC_H0"]) / (q["DC_H1"] - q["DC_H0"]))
    return q["RIM_OPEN"] + (r - q["RIM_OPEN"]) * smootherstep(-np.asarray(a, float) / q["DC_DEPTH"])


def lip_round(q, rho):
    """Round (mm) of the piece's edge between its skin and its seam face at distance rho from the yaw axis: RIM where the
    seam runs over the side (rho < LIP_R0: the piece's skin there stays within ~2 mm of the body outline at any yaw), LIP
    at the seam's front and back ends (rho > LIP_R1: the band's top and end stand out of the outline when the piece turns,
    owner 2026-11-26, 16: 'round this down'), one smootherstep between."""
    return q["RIM"] + (q["LIP"] - q["RIM"]) * smootherstep((np.asarray(rho, float) - q["LIP_R0"]) / (q["LIP_R1"] - q["LIP_R0"]))


def piece_outer(q, a, s, m, rho, z=None):
    """The piece's outer solid from the skin a, the seam s (mid-surface) and the leg material m: skin and seam rounded
    lip_round (RIM over the side), the leg cavity rounded RIM_OPEN at the skin and corner_round under it."""
    return rint(rint(a, s - seam_offsets(q)["p_o"], lip_round(q, rho)), m, corner_round(q, a, z))


def piece_solid(q, X):
    """The right moving piece's outer solid (its walls and hollow), yaw-link frame: inside the skin, inside its seam surface
    Rev(p_o), outside the leg cavity; edges rounded (piece_outer)."""
    rho = yaw_rho(q, X)
    return piece_outer(q, sd_skin(q, X), seam_sd(q, rho, X[:, 2]), leg_material(q, X), rho, X[:, 2])


def _field_base(q, X, mount=False):
    """The piece's field without (mount=False) or with its mount bosses (piece_field)."""
    off = seam_offsets(q)
    a = sd_skin(q, X)
    s = seam_sd(q, yaw_rho(q, X), X[:, 2])
    m = leg_material(q, X)
    P = runion(piece_outer(q, a, s, m, yaw_rho(q, X), X[:, 2]), case_jacket_sd(q, X, s), q["RIM"])
    P = np.maximum(P, s - off["p_o"])          # the jacket's fillet never crosses the seam face (it stood 0.3 mm into the gap G,
                                               # 0.07 mm from the core's seam wall where keel_wall_sd puts it at Rev(c_i))
    hollow = rint(rint(a + q["WALL"], s - off["p_i"], q["RIM"]), m + q["WL"], q["RIM"])   # inner corners filleted too
    hollow = np.maximum(hollow, P + q["WL"])                    # and never closer than WL to a large outer round
    F = np.maximum(P, -hollow)
    if mount:
        F = runion(F, np.maximum(mount_boss_sd(q, X), P), q["RIM"])   # the mount bosses, filleted RIM into the ceilings
    F = rint(F, -column_sd(q, X), q["BULL"] * q["WS"])            # through-cuts of one wall: a full bull-nose (radius t / 2)
    F = rint(F, -plug_sd(q, X), q["PLUG_SLIT_ROUND"])                  # the bracket plate's slit through the ceilings
    F = rint(F, -output_passage_sd(q, X), q["BULL"] * q["WL"])     # the pitch output passes the ceilings when the piece goes up
    F = np.maximum(F, -case_pocket_sd(q, X, P))                    # the case keeps CASE_GAP (walls thinned on the inside only)
    F = rint(F, -cap_open_sd(q, X), q["BULL_WS"] * q["WS"])       # the case drops in through the cap
    F = np.maximum(F, -cap_open_sd(q, X, boss_strip=True))         # its rear boss along the seam wall's inner face (sharp)
    if mount:
        F = rint(F, -mount_cap_sd(q, X), q["BULL"] * q["WS"])     # and the bracket's arms pass the cap
        F = np.maximum(F, -mount_cut_sd(q, X, mount_heads(q)))     # sleeve bores and head seats
        F = np.maximum(runion(F, fall_fin_sd(q, X), q["RIM"]), P)  # the fins that rest the skin on the bracket's plate; outer skin unchanged
    return F


def fall_fin_sd(q, X):
    """The fins (- inside): vertical webs FALL_FIN_T thick across y at FALL_FIN_Y, from the skin and the ceiling in to
    FALL_FIN_X, just off the yaw-to-pitch bracket's plate, up to FALL_FIN_Z1; edges rounded 0.4 mm."""
    e = 0.4
    x = q["FALL_FIN_X"] + e - X[:, 0]
    z = np.maximum(X[:, 2] - (q["FALL_FIN_Z1"] - e), (q["Z_P"] + q["H_B"]) - X[:, 2])
    out = np.full(len(X), np.inf)
    for y in q["FALL_FIN_Y"]:
        d = np.stack([x, np.abs(X[:, 1] - y) - (q["FALL_FIN_T"] / 2 - e), z], 1)
        out = np.minimum(out, np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - e)
    return out


_HEADS = {}


def mount_heads(q):
    """Head top z of each mount site (mount_head_z), cached per value set."""
    key = json.dumps({k: q[k] for k in sorted(q) if not k.startswith(("PUB_", "CF_"))}, sort_keys=True, default=str)
    if key not in _HEADS:
        _HEADS[key] = [mount_head_z(q, s)[0] for s in mount_sites(q)]
    return _HEADS[key]


def piece_field(q, X):
    """The right moving piece as a closed shell, yaw-link frame (- inside the material): its outer solid less its hollow
    (skin offset WALL, own seam wall WS inside Rev(p_i), walls WL round the leg cavity), with its two mount bosses
    (mount_boss_sd), less the cap opening for the yaw link's column and the plug parts, a pocket CASE_GAP round the pitch
    case (case_pocket_sd), the cap opening the case drops in through (cap_open_sd), the cap cut over the bracket's arms
    (mount_cap_sd) and the sleeve bores and head seats (mount_cut_sd); every rim rounded RIM."""
    return _field_base(q, X, mount=True)


def keel_round(q, z):
    """Round (mm) of the core's convex edges at height z: KR at and below KR_Z0 (the bridge between the legs: its seat
    meets the seam flanks and the leg-opening arches in one rounded U from one leg's side to the other), one smootherstep
    up to RIM at KR_Z1 (above, the seam's own hairline edges keep RIM)."""
    return q["RIM"] + (q["KR"] - q["RIM"]) * smootherstep((q["KR_Z1"] - np.asarray(z, float)) / (q["KR_Z1"] - q["KR_Z0"]))


def core_solid(q, X, a=None):
    """The core's outer solid (torso frame): inside the skin, outside both seam surfaces Rev(c_i); edges rounded RIM (the
    bridge between the legs keel_round). (A level cut CORE_TOP_FLAT 0.2 / 0.6 mm under the top pole as a print bed face was
    tried 2026-11-29 and taken back: the neck opening's rounded rim leaves the cut on a 4-6 deg slope, its crest made 6 bed
    specks instead of 1 and a 49 mm flat ceiling 0.46 mm over the bed on the back half.)"""
    ci = seam_offsets(q)["c_i"]
    a = sd_skin(q, X) if a is None else a      # a: sd_skin(q, X) when the caller has it
    rk = keel_round(q, X[:, 2])
    for sd_ in (1, -1):
        a = rint(a, -(seam_sd(q, yaw_rho(q, X, sd_), X[:, 2]) - ci), rk)
    return rint(a, -leg_opening_sd(q, X), np.maximum(q["RIM_OPEN"], rk))


def opening_sd(q, X):
    """Neck (circle about z through (0, Y_NECK) from z 360 up) and both shoulder openings through the side walls, signed
    distance (- inside), first order for the ellipse. Each shoulder opening runs from SH_Y - SH_A to SH_Y + SH_A in y and
    SH_Z +- SH_B in z, its top and bottom on the core's seam plane CORE_SEAM_Y: two half ellipses about x, the front one
    from the seam forward, the back one from the seam back (tangent where they meet). With the apex off the seam (one
    ellipse about SH_Y 8.9), the back half's rim ran down toward the cut in the print and its last 0.6 mm before the cut face
    printed as a 0.58-0.7 mm island on nothing (small_features, z 321 / 381, 2026-11-29)."""
    neck = np.maximum(np.hypot(X[:, 0], X[:, 1] - q["Y_NECK"]) - q["R_NECK"], 360.0 - X[:, 2])
    y0 = q["CORE_SEAM_Y"]
    A = np.where(X[:, 1] < y0, y0 - (q["SH_Y"] - q["SH_A"]), (q["SH_Y"] + q["SH_A"]) - y0)
    u, w = (X[:, 1] - y0) / A, (X[:, 2] - q["SH_Z"]) / q["SH_B"]
    e = np.hypot(u, w)
    ge = np.hypot(u / A, w / q["SH_B"]) / (e + 1e-9)
    sh = np.maximum((e - 1.0) / (ge + 1e-9), 55.0 - np.abs(X[:, 0]))
    return np.minimum(neck, sh)


_LEG_OPEN = {}


def leg_opening_sd(q, X):
    """The core's leg openings beside the keel (torso frame, - inside): in front of the hip pitch axis plane the region
    below the arch z_f(|x|), behind it the region below z_b(|x|). Each arch is one quarter ellipse in the front / back
    view: vertical at the keel's side (K_X0 / KB_X0, from K_ZB below the skin) and level at the hip piece's own cavity edge
    (the front ceiling Z_P + H_F from K_XS out, the back ceiling at the skin Z_P + H_B2 from KB_XS out), so the core's lower
    edge and the hip piece's form one curve; the keel keeps the battery cells and cradle between the legs."""
    from scipy import ndimage as nd
    key = tuple(q[k] for k in ("K_X0", "K_XS", "K_ZB", "KB_X0", "KB_XS", "Z_P", "H_F", "H_B2"))
    if key not in _LEG_OPEN:
        s = 0.05
        x, z = np.meshgrid(np.arange(0, 100, s), np.arange(150, 270, s))
        out = []
        for x0, xs, zf in ((q["K_X0"], q["K_XS"], q["Z_P"] + q["H_F"]), (q["KB_X0"], q["KB_XS"], q["Z_P"] + q["H_B2"])):
            t_ = np.clip((xs - x) / (xs - x0), 0, 1)
            zc = q["K_ZB"] + (zf - q["K_ZB"]) * np.sqrt(1 - t_ ** 2)
            m = (x > x0) & (z < zc)
            out.append(nd.gaussian_filter(np.where(m, -nd.distance_transform_edt(m), nd.distance_transform_edt(~m)) * s,
                                          RASTER_SMOOTH / s).astype(np.float32))
        _LEG_OPEN[key] = (out, s)
    (kf, kb), s = _LEG_OPEN[key]
    ax, z = np.abs(X[:, 0]), X[:, 2]
    f = np.maximum(_bilinear(kf, s, 150.0, 0.0, z, ax), X[:, 1] - q["Y_P"])
    b = np.maximum(_bilinear(kb, s, 150.0, 0.0, z, ax), q["Y_P"] - X[:, 1])
    # beside the seam (outboard of the keel) the opening runs up to the hip piece's own cavity edge and falls away from it
    # in one smootherstep (seam_drop), so the seam never shows as a step below it, whichever y the seam meets the skin at
    rho = np.hypot(ax - q["X_YAW"], X[:, 1] - q["Y_YAW"])
    front = X[:, 1] < q["Y_P"]
    zf = above_drop(q, np.where(front, q["Z_P"] + q["H_F"], q["Z_P"] + q["H_B2"]), rho, z)
    strip = np.maximum(np.where(front, q["K_X0"], q["KB_X0"]) - ax, zf)
    return runion(np.minimum(f, b), strip, q["RIM_OPEN"])


FLOOR_BAND = 2.0   # mm: outer_floor corrects the outer field where it lies within this x WS inside the outer surface (the floor's reach)
FLOOR_FD = 0.02    # mm: central-difference step of its gradient
FLOOR_Z0, FLOOR_Z1 = 245.0, 248.0   # mm (z): the correction applies in full below FLOOR_Z0, not above FLOOR_Z1 (one smootherstep): the
                                    # thin walls were all at z 199-244 (keel, leg openings, the front arch's round to z 244); over
                                    # the seam caps (z 250-257) it put a 0.12 mm
                                    # plateau on the cap cone by the column cut (one-layer islands at z 256.3) and moved the walls
                                    # 0.2-0.33 mm toward the battery cradle at z 247 (2026-11-29)
FLOOR_CRADLE_X = 12.2   # mm (|x|): see outer_floor (the seam walls' inner face lies at |x| 11.08 where the seam passes closest, y 2)
FLOOR_MARGIN = 0.12   # mm the floor adds where the gradient exceeds 1.025 (ramped from 1.005; 75 % of the band reads 1.0000-1.0001) (rounded zones only; the seam walls keep WS): P / |grad P|
                      # is first order there, the walls read 0.76-0.82 mm with the bare floor (2026-11-29)


def outer_floor(q, X, P):
    """The core's outer field P (core_solid) as a distance: P / |grad P| where P lies within FLOOR_BAND x WS inside the
    outer surface (|grad P| >= 1 taken; the larger of the gradients at the point and at its Newton step onto the surface, since
    the gradient grows toward the round: 1.0 at the floor's depth, 1.17 at the skin under the keel's bridge), FLOOR_MARGIN
    deeper where it exceeds 1.025. The rounded intersections of nearly parallel fields (seam surface and leg opening,
    seam and skin) grow the gradient to 1.4-1.6, so the floor P + WS put the inner face only WS / |grad P| (0.53-0.65 mm)
    inside the outer one: walls under two lines of the 0.4 nozzle round the keel and the leg openings (2026-11-29)."""
    out = np.asarray(P, float).copy()
    band = np.flatnonzero((P > -FLOOR_BAND * q["WS_CORE"]) & (P < 0.0))
    Xb = X[band]
    wz = smootherstep((FLOOR_Z1 - Xb[:, 2]) / (FLOOR_Z1 - FLOOR_Z0))      # only round the keel and leg openings,
    wz = wz * (1.0 - smootherstep((FLOOR_CRADLE_X - np.abs(Xb[:, 0])) / 0.5) * smootherstep(Xb[:, 2] - KEEL_WALL_FILL_Z))
    # and not beside the cells above the fill (|x| < FLOOR_CRADLE_X, z > KEEL_WALL_FILL_Z): the battery cradle keeps
    # CORE_GAP from Rev(c_o) there (x 10.78 by y 2), and the correction moved the walls to 0.02 mm of it (z 238-241, 2026-11-29)
    # The gradient (12 core_solid evaluations) only where the weight is not 0: elsewhere P + 0 (corr - P) is P, bit for bit.
    # Taken over the whole band it was half the core's field time, and wz is 0 on 80 % of the band (2026-12-21).
    k = wz != 0.0
    if k.any():
        band, Xb, wz = band[k], Xb[k], wz[k]
        Pb = P[band]
        grad = lambda Y: np.stack([(core_solid(q, Y + e) - core_solid(q, Y - e)) / (2 * FLOOR_FD) for e in np.eye(3) * FLOOR_FD], 1)   # noqa: E731
        g = grad(Xb)
        gn = np.linalg.norm(g, axis=1)
        Xs = Xb - (Pb / np.maximum(gn, 1e-9) ** 2)[:, None] * g          # one Newton step onto the outer surface
        gn = np.maximum(gn, np.linalg.norm(grad(Xs), axis=1))            # the larger of the gradients here and at the surface
        corr = Pb / np.maximum(gn, 1.0) + FLOOR_MARGIN * np.clip((gn - 1.005) / 0.02, 0.0, 1.0)
        out[band] = Pb + wz * (corr - Pb)
    return out


def core_field(q, X, a=None):
    """The core as a closed shell, torso frame (- inside the material): outer solid less its hollow (skin offset WALL, its
    own seam walls WS outside Rev(c_o) on both hips), less the neck and shoulder openings and the two cap openings, every
    rim rounded RIM. Near each hip yaw axis the core's cap wall is CORE_CAP_WALL thick (cap_wall)."""
    off = seam_offsets(q)
    a = sd_skin(q, X) if a is None else a      # a: sd_skin(q, X) when the caller has it
    sR, sL = (seam_sd(q, yaw_rho(q, X, sd_), X[:, 2]) for sd_ in (1, -1))
    wR, wL = (cap_wall(q, X, sd_) for sd_ in (1, -1))
    k = leg_opening_sd(q, X)
    rk = keel_round(q, X[:, 2])                                  # the bridge between the legs: one rounded U
    ro = np.maximum(q["RIM_OPEN"], rk)
    ri = np.maximum(rk - q["WALL"], q["RIM"])
    P = rint(rint(rint(a, -(sR - off["c_i"]), rk), -(sL - off["c_i"]), rk), -k, ro)
    hollow = rint(rint(rint(a + q["WALL"], -(sR - off["c_o"] - wR), ri), -(sL - off["c_o"] - wL), ri), q["WALL"] - k, ri)
    hollow = np.maximum(hollow, outer_floor(q, X, P) + q["WS_CORE"])   # never closer than WS_CORE to a large outer round
    F = np.maximum(P, -hollow)
    F = rint(F, -opening_sd(q, X), q["BULL"] * q["WALL"])         # through-cuts of one wall: a full bull-nose
    for sd_ in (1, -1):
        F = rint(F, -column_sd(q, X, sd_), q["BULL"] * q["WS"])
    return F


CAP_WALL_RHO, CAP_WALL_BLEND = 34.0, 2.0   # mm: cap_wall is full within CAP_WALL_RHO - BLEND of the yaw axis, 0 beyond CAP_WALL_RHO
                                           # (the battery cradle sits over the cap from 39.8 mm out, CORE_GAP from it)


def cap_wall(q, X, side=1):
    """How much thicker (mm) the core's cap wall is over the hip piece about the hip yaw axis `side`, inside CAP_WALL_RHO of the
    axis (the column opening and the cap's inner part): CORE_CAP_WALL - WS, falling to 0 over CAP_WALL_BLEND (one
    smootherstep), added on the hollow's side (the cap wall's upper face rises; the seam gap G to the hip piece stays). A WS
    cap wall read 0.73-0.84 mm round the column opening and where the seam cut crosses the cap (the bull-nose and the cut's
    round meet the 0.85 wall; walls check, 2 lines of 0.42 = 0.84; 2026-11-29)."""
    t = (CAP_WALL_RHO - yaw_rho(q, X, side)) / CAP_WALL_BLEND
    return (q["CORE_CAP_WALL"] - q["WS_CORE"]) * smootherstep(t)


PIECE_BOX = ((4.0, 92.0), (-52.0, 57.0), (188.0, 262.0))     # tool setting: grid box of the right piece (yaw-link frame)
CORE_BOX = ((-90.0, 90.0), (-52.0, 62.0), (188.0, 395.0))    # tool setting: grid box of the core (torso frame)


def _eval_chunks(F, P, n=400000):
    out = np.empty(len(P), np.float32)
    for i in range(0, len(P), n):
        out[i:i + n] = F(P[i:i + n])
    return out


def _eval_job(args):
    fname, q, P = args
    return _eval_chunks(lambda X: globals()[fname](q, X), P)


POOL_MIN = 64       # points from which eval_field evaluates in forked workers: every real evaluation, never in this process
POOL_WORKERS = 8    # eval_field's workers; each core half takes half the cores (both halves mesh at once)


def eval_field(fname, q, P, workers=None, pool_min=POOL_MIN):
    """Evaluate field `fname` (a module function f(q, X)) on points P in forked worker processes.
    Never evaluate many points here and fork afterwards: a large matrix product in this process starts Accelerate's BLAS
    threads (dispatch_apply), and every child forked after that segfaults in its first cblas_dgemv ("crashed on child side
    of fork", 2026-12-21: the draft grid's coarse pass ran here, the next pool's workers all died). A worker that dies
    raises BrokenProcessPool here (multiprocessing.Pool re-forked them and waited for the lost tasks for ever)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    globals()[fname](q, P[:64])                      # rasters, trees and part samples are built once, before the fork
    if len(P) <= pool_min:
        return _eval_chunks(lambda X: globals()[fname](q, X), P)
    workers = workers or POOL_WORKERS
    k = int(np.ceil(len(P) / workers))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        parts = list(pool.map(_eval_job, [(fname, q, P[i:i + k]) for i in range(0, len(P), k)]))
    return np.concatenate(parts)


BAND_COARSE = 4      # the grid's field is evaluated on every BAND_COARSE-th node first; then in full only in coarse cells that
BAND_LIP = 2.0       # can hold the surface: a corner within BAND_LIP x the half diagonal of the level, or corners of both signs
                     # Empirical margin over 1.6 at rounded intersections, not a global bound (see keel_wall_sd).
PROJ_TOL = 1e-4      # mm: a vertex whose field reads within this of the level is not moved again (far below print resolution)


def grid_field(fname, q, ax, log=print):
    """The field on the grid of axes `ax` (float32, indexing ij), evaluated in full only near its zero level. Marching cubes
    reads only cells whose corners change sign, so every other node needs only the right sign: it takes the value of a
    corner of its coarse cell. A zero is at most half a diagonal from a corner, so this catches every crossing for a
    BAND_LIP-Lipschitz field. The composite fields can jump. Recheck against a full grid after changing the fields or
    spacing, since a thin feature can otherwise hide between like-signed corners. Evaluating all 51 M nodes of a core half
    took 80-90 s of its 210 s; most of the box lies centimetres from the shell (2026-12-21)."""
    import itertools
    n = [len(a) for a in ax]
    ci = [np.unique(np.r_[np.arange(0, m, BAND_COARSE), m - 1]) for m in n]
    C = np.stack(np.meshgrid(*[a[i] for a, i in zip(ax, ci)], indexing="ij"), -1).reshape(-1, 3)
    Fc = eval_field(fname, q, C).reshape([len(i) for i in ci])
    nc = [len(i) - 1 for i in ci]
    corners = [Fc[a:a + nc[0], b:b + nc[1], c:c + nc[2]] for a, b, c in itertools.product((0, 1), repeat=3)]
    lo, hi = np.minimum.reduce(corners), np.maximum.reduce(corners)
    near = np.where(lo > 0, lo, np.where(hi < 0, -hi, 0.0))            # |F| nearest the level over the cell's corners
    sz = [np.diff(a[i]) for a, i in zip(ax, ci)]
    half_diag = 0.5 * np.sqrt(sz[0][:, None, None] ** 2 + sz[1][None, :, None] ** 2 + sz[2][None, None, :] ** 2)
    flag = near <= BAND_LIP * half_diag
    # a fine node lies in one coarse cell, or in two (three, four ...) on their shared faces: below (lo) and above (up)
    cl = [np.clip(np.searchsorted(i, np.arange(m), "right") - 1, 0, k - 1) for i, m, k in zip(ci, n, nc)]
    cu = [np.clip(np.searchsorted(i, np.arange(m), "left") - 1, 0, k - 1) for i, m, k in zip(ci, n, nc)]
    mask = np.zeros(n, bool)
    for a, b, c in itertools.product((cl[0], cu[0]), (cl[1], cu[1]), (cl[2], cu[2])):
        mask |= flag[np.ix_(a, b, c)]
    vol = Fc[np.ix_(cl[0], cl[1], cl[2])].astype(np.float32)          # unflagged nodes: a corner of their cell (its sign)
    I = np.nonzero(mask)
    G = np.stack([ax[k][I[k]] for k in range(3)], 1)
    vol[I] = eval_field(fname, q, G)
    log(f"  {fname}: {len(C)} coarse nodes, {len(G)} of {mask.size} nodes near the level ({len(G) / mask.size:.1%})")
    return vol


def mesh_field(fname, q, box, h, faces=None, log=print, project=3):
    """Closed triangle mesh of the zero level of field `fname` inside `box` (grid h): marching cubes, every vertex moved onto
    the exact level by Newton steps on the field, then quadric decimation to `faces` (None: keep). -> trimesh."""
    import trimesh
    from skimage import measure
    t = time.time()
    ax = [np.arange(lo, hi + h, h) for lo, hi in box]
    vol = grid_field(fname, q, ax, log)
    vol = np.pad(vol, 1, constant_values=1.0)
    log(f"  {fname}: grid {vol.shape} {time.time() - t:.0f}s")
    V, Fc, _, _ = measure.marching_cubes(vol, 0.0, spacing=(h, h, h))
    V = V - h + np.array([a[0] for a in ax])
    f = eval_field(fname, q, V)
    for _ in range(project):
        # Newton steps, central-difference gradient; a vertex already within PROJ_TOL of the level stays (after the first
        # step most are: the second and third steps moved few, and the six gradient points were most of the cost)
        act = np.flatnonzero(np.abs(f) > PROJ_TOL)
        if not len(act):
            break
        Va, fa, n = V[act], f[act], len(act)
        E = np.eye(3) * 0.02
        A = eval_field(fname, q, np.concatenate([Va + e for e in E] + [Va - e for e in E]))   # one pooled evaluation
        g = np.stack([(A[k * n:(k + 1) * n] - A[(3 + k) * n:(4 + k) * n]) / 0.04 for k in range(3)], 1)
        st = (fa / (np.einsum("ij,ij->i", g, g) + 1e-12))[:, None] * g
        nrm = np.linalg.norm(st, axis=1, keepdims=True)
        V[act] = Va - st * np.minimum(1.0, 0.5 * h / (nrm + 1e-12))    # never more than half a cell per step
        f[act] = eval_field(fname, q, V[act])
        log(f"  {fname}: Newton step on {n} of {len(V)} vertices")
    res = np.abs(f)
    log(f"  {fname}: {len(Fc)} triangles, level residual p99 {np.percentile(res, 99):.4f} max {res.max():.4f} mm, {time.time() - t:.0f}s")
    m = trimesh.Trimesh(V, Fc[:, ::-1], process=False)    # no vertex merge: projected near-twins must stay apart
    log(f"  {fname}: marching cubes mesh closed {m.is_watertight}")
    m = decimate_closed(m, faces, fname, log)
    log(f"  {fname}: {time.time() - t:.0f}s")
    return m


def decimate_closed(m, faces, fname="", log=print):
    """Quadric decimation to `faces` (None: keep) that keeps a closed mesh closed (retries gentler), outward oriented."""
    import trimesh
    if faces and len(m.faces) > faces:
        import fast_simplification
        for n_, agg in ((faces, 7), (faces, 3), (int(faces * 1.3), 3), (int(faces * 1.7), 2)):
            v2, f2 = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                                  1 - n_ / len(m.faces), agg=agg)
            m2 = trimesh.Trimesh(v2, f2, process=False)
            if m2.is_watertight or not m.is_watertight:
                m = m2
                break
            log(f"  {fname}: decimation to {n_} (aggressiveness {agg}) left it open, again")
    if m.volume < 0:
        m.invert()
    log(f"  {fname}: {len(m.faces)} faces, watertight {m.is_watertight}, volume {m.volume / 1000:.1f} cm3")
    return m


FIELD = {"core": "core_field", "R_hip": "piece_field"}


def field_normals(q, pieces):
    """Unit outward normals at every vertex from the field gradient (the surface's own normals, for display: the
    decimated triangles' averaged normals show faint bands)."""
    for k, m in pieces.items():
        side = -1.0 if k == "L_hip" else 1.0
        V = np.asarray(m.vertices) * [side, 1, 1]
        fn = FIELD["R_hip" if k.endswith("hip") else k]
        g = np.stack([(eval_field(fn, q, V + e) - eval_field(fn, q, V - e)) / 0.1 for e in np.eye(3) * 0.05], 1)
        g *= [side, 1, 1]                               # (a 0.05 mm step: finer steps pick up the skin samples' 1e-4 mm grain)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        m.metadata["nrm"] = g
    return pieces


def build(q=None, log=print):
    """-> {'core', 'R_hip', 'L_hip'}: closed meshes (manifest mm; the left piece mirrors the right)."""
    q = q or pv()
    out = {"R_hip": mesh_field("piece_field", q, PIECE_BOX, q["GRID_H"], q["PIECE_FACES"], log)}
    L = out["R_hip"].copy()
    L.vertices[:, 0] *= -1
    L.invert()
    out["L_hip"] = L
    out["core"] = mesh_field("core_field", q, CORE_BOX, q["GRID_H_CORE"], q["CORE_FACES"], log)
    return field_normals(q, out)


MESH = {"dir": SCR / "mesh"}


def save(pieces):
    MESH["dir"].mkdir(parents=True, exist_ok=True)
    for k, m in pieces.items():
        np.savez_compressed(MESH["dir"] / f"{k}.npz", vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64),
                            normals=np.asarray(m.metadata.get("nrm", m.vertex_normals), np.float32))


def load_pieces(names=("core", "R_hip", "L_hip")):
    import trimesh
    out = {}
    for k in names:
        d = np.load(MESH["dir"] / f"{k}.npz")
        out[k] = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
        if "normals" in d:
            out[k].metadata["nrm"] = d["normals"].astype(float)
    return out


LINK = {"core": "torso", "R_hip": "R_yaw_link", "L_hip": "L_yaw_link", "skin": "torso"}


def piece_meshes(pieces, *_):
    """Display meshes with smooth vertex normals (metadata['nrm'])."""
    for m in pieces.values():
        if "nrm" not in m.metadata:
            m.metadata["nrm"] = np.asarray(m.vertex_normals)
    return pieces


# ------------------------------------------------------------------------------------------------------------ body parts
def step_hip_pieces(args):
    """Generator `hip-pieces` (pelvis_form.bom.yaml): the two moving hip pieces as closed meshes (the right one from its
    field, the left its x mirror) -> PIECES_OUT/<name>.npz + records.json; compose entry `hip-pieces` adds them to the body."""
    import hashlib
    q = pv()
    t0 = time.time()
    PIECES_OUT.mkdir(parents=True, exist_ok=True)
    R = mesh_field("piece_field", q, PIECE_BOX, q["GRID_H"], q["PIECE_FACES"], lambda m: print(m, flush=True))
    L = R.copy()
    L.vertices[:, 0] *= -1
    L.invert()
    new = _new_parts(q)
    recs = {}
    for k, m in (("R_hip", R), ("L_hip", L)):
        n, link, col = new[k]
        f = PIECES_OUT / f"{n}.npz"
        np.savez_compressed(f, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))
        vol = float(m.volume)
        recs[n] = dict(name=n, owning_link=link, role="body_shell", display_group="ape_body_shell", display_groups=["ape_body_shell"],
                       mesh=_rel(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                       bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(vol, 1), color=col,
                       watertight=bool(m.is_watertight), triangles=int(len(m.faces)),
                       **BOM_CONFIG.mass_record(n, vol, "pelvis-form", basis="closed mesh volume"),
                       pelvis_form=f"moving hip piece {k} (robot/body/hip-shell/hip_section/pelvis_form.py hip-pieces)")
        print(n, {k_: recs[n][k_] for k_ in ("volume_mm3", "mass_kg", "watertight", "triangles", "bounds_mm")}, flush=True)
    hw, rep = mount_rows(q, mount_heads(q))
    for r_ in rep:
        print("mount", r_, flush=True)
    recs.update(hw)
    (PIECES_OUT / "records.json").write_text(json.dumps(dict(records=recs, mount=rep), indent=1) + "\n")
    print("wrote", PIECES_OUT / "records.json", f"{time.time() - t0:.0f}s", flush=True)


def mount_hardware(q, heads):
    """Right-side mount hardware (yaw-link frame) from the mount sites and head heights: per site the button-head screw
    (screw_plan.screw_mesh), the nut on the arm's floor, the sleeve (head seat -> nut seat: pressed into the piece's boss,
    standing MOUNT_NUT_WALL proud of it into the arm's floor bore, so the clamp is head -> sleeve -> nut, all steel, and
    the sleeve locates the piece on the bracket), and
    the numbers the screw_plan entry and the report carry. -> [dict(site, screw, nut, sleeve, plan)]."""
    import manifold3d as M
    import trimesh
    import screw_plan as SP
    st = SP.standards()
    hs, th, ns = q["MOUNT_HEAD"]
    head, nut, pt = st["head_types"][hs][th], st["nut_standards"][ns][th], st["point_mm"]
    assert abs(nut["m"] - MOUNT_NUT_M) < 1e-9, "MOUNT_NUT_M differs from the nut standard"
    ro, ri = q["MOUNT_SLEEVE"][0] / 2, q["MOUNT_SLEEVE"][1] / 2
    out = []
    for s, zh in zip(mount_sites(q), heads):
        ss = HS.tube(th, s["z_nut"] - (zh + head["k"]))                # the longest set tube that keeps the head inside the skin
        z_seat = s["z_nut"] - ss["length"] * ss["pieces"]               # head seat = the sleeve's lower end; head top k below it
        stack = s["z_nut"] - z_seat                                     # head seat -> nut seat (its near face)
        room = s["z_top"] - z_seat                                      # head seat -> top of the arm
        fits = [L for L in HS.load()["screws"]["lengths_mm"][th] if L - pt - stack >= nut["m"] - 1e-9]   # set lengths
        L = min(fits)
        eng = L - pt - stack
        plan = dict(thread=th, head_dia_mm=head["dk"], head_height_mm=head["k"], length_mm=float(L), point_mm=pt, countersunk=False,
                    axis_out=np.array([0.0, 0.0, -1.0]), opening=np.array([s["x"], s["y"], s["z_nut"]]), stack_mm=stack)
        screw = SP.screw_mesh(plan)
        zc = s["z_nut"] + nut["m"] / 2
        T = np.eye(4); T[:3, 3] = [s["x"], s["y"], zc]
        hexm = trimesh.creation.cylinder(nut["s"] / np.sqrt(3.0), nut["m"], sections=6, transform=T)
        nm = M.Manifold.cylinder(nut["m"] + 2.0, 1.25, 1.25, 32).translate([s["x"], s["y"], zc - nut["m"] / 2 - 1.0])
        nutm = M.Manifold(M.Mesh(np.asarray(hexm.vertices, np.float32), np.asarray(hexm.faces, np.uint32))) - nm
        sl_len = stack                                                 # head seat -> nut: through the boss and the arm's floor
        tube = M.Manifold.cylinder(sl_len, ro, ro, 64).translate([s["x"], s["y"], z_seat])
        bore = M.Manifold.cylinder(sl_len + 2.0, ri, ri, 64).translate([s["x"], s["y"], z_seat - 1.0])
        sleeve = tube - bore
        def tm(m):
            mm = m.to_mesh()
            return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)
        out.append(dict(site=s, screw=screw, nut=tm(nutm), sleeve=tm(sleeve), plan=dict(
            thread_label=th, head_standard=hs, nut_standard=ns, length_mm=float(L), stack_mm=round(stack, 3), engagement_mm=round(eng, 3),
            reference_engagement_mm=nut["reference_engagement_mm"], thread_past_nut_mm=round(eng - nut["m"], 3),
            tip_below_arm_top_mm=round(room - L, 3), head_top_z_mm=round(z_seat - head["k"], 3), head_seat_z_mm=round(z_seat, 3),
            head_below_skin_mm=round(z_seat - head["k"] - zh, 3), sleeve_length_mm=round(sl_len, 3), sleeve=ss)))
    return out


def _mirror_x(m):
    m = m.copy()
    m.vertices[:, 0] *= -1
    m.invert()
    return m


def mount_rows(q, heads):
    """Manifest rows (records.json) of the mount hardware of both pieces: screws, nuts (role fastener_proxy, R / L_yaw_link)
    and one sleeve set per piece (compression_limit_sleeves), meshes in PIECES_OUT, with screw_plan entries and masses."""
    import hashlib
    import trimesh
    hw = mount_hardware(q, heads)
    hs, th, ns = q["MOUNT_HEAD"]
    piece = {k: n for k, (n, _l, _c) in _new_parts(q).items()}
    rows, rep = {}, []

    def row(name, mesh, link, **kw):
        f = PIECES_OUT / f"{name}.npz"
        np.savez_compressed(f, vertices=np.asarray(mesh.vertices, np.float64), faces=np.asarray(mesh.faces, np.int64))
        vol = float(mesh.volume)
        rows[name] = dict(name=name, physical_part_id=name, owning_link=link, mesh=_rel(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                          mesh_units="mm", bounds_mm=np.round(mesh.bounds, 3).tolist(), volume_mm3=round(vol, 3),
                          **BOM_CONFIG.mass_record(name, vol, "pelvis-form", digits=7, fallback="HARDWARE_MATERIAL", basis="mesh volume"),
                          display_group="mechanism", display_groups=["mechanism"], overlay_id="actuators_and_hardware",
                          parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False,
                          pelvis_form="hip piece mount (robot/body/hip-shell/hip_section/pelvis_form.py hip-pieces, mount_rows)", **kw)
    for side, key, link in (("R", "R_hip", "R_yaw_link"), ("L", "L_hip", "L_yaw_link")):
        mir = (lambda m: m) if side == "R" else _mirror_x
        sleeves = []
        for h in hw:
            s, p = h["site"], h["plan"]
            lbl = f"M{th[1:]}x{p['length_mm']:g}"
            sn = f"{side}_hip_cheek_mount_{s['name']}_{lbl}_button"
            row(sn, mir(h["screw"]), link, role="fastener_proxy", bom_group=f"{side}_hip_cheek_mount_{lbl}_button", color=[195, 204, 214, 255],
                material=f"{hs} {lbl} (hex socket button head recessed into the hip piece's underside) through the sleeve in the piece's "
                         f"boss into the {ns} {th} nut in the yaw-to-pitch bracket's arm",
                screw_plan=dict(hole_id=f"{piece[key]} {s['name']} mount: nut in the {side}_hip_yaw_to_pitch_combined arm", thread_label=th,
                                head_standard=hs, length_mm=p["length_mm"], stack_mm=p["stack_mm"], engagement_mm=p["engagement_mm"],
                                reference_engagement_mm=p["reference_engagement_mm"], tip_margin_mm=p["tip_below_arm_top_mm"]))
            nn = f"{side}_hip_cheek_mount_{s['name']}_nut"
            row(nn, mir(h["nut"]), link, role="fastener_proxy", bom_group=f"{side}_hip_cheek_mount_nut_{th}", color=[220, 185, 75, 255],
                material=f"{ns} {th} hex nut in the yaw-to-pitch bracket arm's pocket (open toward the hip yaw axis side), on the arm's wall")
            sleeves.append(mir(h["sleeve"]))
            if side == "R":
                rep.append(dict(site=s["name"], axis_xy_mm=[s["x"], s["y"]], clamp_face_z_mm=s["z_face"], **p))
        row(f"{piece[key]}_steel_sleeves", trimesh.util.concatenate(sleeves), link, role="compression_limit_sleeves", color=[215, 222, 230, 255],
            material=f"304 stainless tube dia {q['MOUNT_SLEEVE'][0]:g} / {q['MOUNT_SLEEVE'][1]:g}, pressed into the hip piece's mount bosses, "
                     "a shop size (M-stwfam); the button head bears on its outer end")
    return rows, rep


def add_pieces(man):
    """compose entry `hip-pieces` (pelvis_form.bom.yaml, stage roll-flip): the moving hip pieces of records.json as body
    shells on their yaw links (replacing earlier rows of the same name). -> log lines."""
    f = PIECES_OUT / "records.json"
    if not f.exists():
        msg = (f"WARNING hip pieces: {_rel(f)} missing, the hip pieces are NOT in the manifest; run "
               "`.venv/bin/python -B robot/body/bom/make.py hip-pieces` first")
        print(msg)
        return [msg]
    recs = json.loads(f.read_text())["records"]
    keep = [p for p in man["parts"] if p["name"] not in recs]
    man["parts"] = keep + [{k: v for k, v in r.items() if k not in ("watertight", "triangles")} for r in recs.values()]
    return [f"hip pieces: added {', '.join(recs)} ({_rel(f)})"]


# ------------------------------------------------------------------------------------- the core in two halves (T-zqs8fr)
# Owner 2026-11-29 (M-mndqec): the core splits FRONT / BACK at y = CORE_SEAM_Y (the line of the old centre shells, the seam
# down each side through the shoulder opening). Each half is the core's shell on its side of a plane cut with a hairline gap
# (design kit, static split: a plane with a small gap), so each closes in itself; the cut edges are rounded CORE_SEAM_ROUND.
# Mount (the thigh shell's scheme): per site an ISO 7380-1 M3 button head screw along the site's axis, in a pocket under the
# skin on the end of a shop sleeve (M-stwfam, M-pnwr6k), through a 304 sleeve pressed into the half's boss (head seat -> boss face) and a second one pressed into the
# chassis post's wall (boss face -> nut, MOUNT_NUT_WALL long), into an ISO 4032 nut captive in the post (built by
# robot/body/torso/torso_screws.py from CORE_OUT/mounts.json): the clamp is head -> sleeve -> sleeve -> nut, steel only. Nothing
# stands out of a half (the four axes of a half differ by up to 35 deg, so a locating sleeve in the post's bore would block
# the straight path the half goes on along).
CORE_OUT = ROOT / "artifacts/robot/body/hip-shell/hip-section/core"     # generator `pelvis-core` (pelvis_form.bom.yaml)
CORE_BODY_OUT = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # generator `pelvis-core-body`
CORE_BODY_IN = ROOT / "artifacts/robot/body/arm/arm-shell/assembly-parts-arm-shell.json"   # the arm-shell body it composes onto
CORE_HALVES = ("front", "back")


def seam_profile(q, level, step=0.5):
    """Closed (rho, z) outline of the region {seam_sd < level} about a hip yaw axis (the half plane rho >= 0, closed along the
    axis), points about `step` mm apart: the outline of the solid of revolution Rev(level), for B-rep tools (pelvis_cradle.py)."""
    from skimage import measure
    seam_sd(q, np.array([10.0]), np.array([220.0]))             # builds the raster
    key = tuple(q[k] for k in ("S_R", "S_F", "S_F0", "S_F1", "Z_CAP", "R_SH", "CAP_SLOPE"))
    sd, s = _SEAM_SD[key]
    pad = np.pad(sd, ((1, 1), (0, 1)), constant_values=1e3)     # closes the outline at the raster's bottom and outer edge
    cs = measure.find_contours(pad, level)
    c = max(cs, key=len)
    z = SEAM_Z_LO - 20 + (c[:, 0] - 1) * s
    rho = np.maximum(c[:, 1] * s, 0.0)
    pts = np.c_[rho, z]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    keep = np.searchsorted(d, np.arange(0, d[-1], step))
    pts = pts[np.unique(np.r_[keep, len(pts) - 1])]
    on_axis = pts[:, 0] < 1e-6
    pts[on_axis, 0] = 0.0
    return pts


def _cells(q):
    """(z of each cell axis, radius, y0, y1) of the lower pelvis cells 08 / 09 (motor-refit definition: CELL_Z, CELL_R, CELL_Y,
    CELL_L)."""
    mr = BOM_CONFIG.section("motor-refit")
    return mr["CELL_Z"], mr["CELL_R"], mr["CELL_Y"] - mr["CELL_L"] / 2, mr["CELL_Y"] + mr["CELL_L"] / 2


def cell_clear_sd(q, X):
    """Envelope of cells 08 / 09 grown CORE_CELL_CLEAR (- inside), over their length + 1 mm: cut from the core."""
    zs, r, y0, y1 = _cells(q)
    cyl = np.min([np.hypot(X[:, 0], X[:, 2] - z) for z in zs], axis=0) - (r + q["CORE_CELL_CLEAR"])
    return np.maximum(cyl, np.abs(X[:, 1] - (y0 + y1) / 2) - ((y1 - y0) / 2 + 1.0))


KEEL_WALL_FILL = 1.0   # mm: below KEEL_WALL_FILL_Z keel_wall_sd's wall runs this far past Rev(c_o) toward the cells, so it meets the
                       # field's own (shifted) wall without a slit (0.38 mm slits read as gaps under one line at z 212 / 221, 2026-11-29);
KEEL_WALL_FILL_Z = 225.0   # the cells' clearance cuts it back; higher up it would enter the cradle, which keeps CORE_GAP from Rev(c_o)


KEEL_MERGE_Z1 = 229.0   # mm (z): the merge radius falls from KEEL_MERGE at KEEL_WALL_FILL_Z to 0 here (one smootherstep): higher up,
                        # by the seam caps, its fillets stood 0.15 mm into the seam gap G and 0.2-0.33 mm toward the cradle
KEEL_WALL_RUNOUT = 6.0   # mm (z): under the cells' bottom (z 209.25) keel_wall_sd fades into the field's own wall over this height (one
                         # smootherstep blend of the two fields, core_half_field): it ended there in a 0.7-1.1 mm step on the keel's
                         # outer faces, a crease the owner saw with the hip pieces hidden (2026-12-19)
KEEL_WALL_X_FADE = 1.0   # mm (|x|): and toward its side limit CORE_KEEL_WALL_X over this width: its flat face there met the seam face in a
                         # crease line where the seam passes |x| 13.5 (2026-12-19)
KEEL_MERGE = 0.6       # mm: keel_wall_sd joins the field by a rounded union of this radius: as a plain union its faces ran 0.004-0.15
                       # mm from the field's own (rounded, shifted) wall, slits and closed voids beside the cells (z 211-219, at the
                       # fill's top z 225; 2026-11-29); the fillet closes gaps up to 0.35 mm


def keel_wall_sd(q, X, a=None):
    """The core's own seam walls (Rev(c_i) .. Rev(c_o) about each hip yaw axis) beside the cells, where the keel between the
    legs is narrowest (- inside): there the rounded booleans of the core's field (leg openings RIM_OPEN, keel KR) put the wall
    up to 0.8 mm off S_R, toward the cells (x 10.55 at z 220 for 11.08; the cells end at 10.75). Inside the skin, over the
    cells' length and height band, |x| < CORE_KEEL_WALL_X."""
    off = seam_offsets(q)
    zs, r, y0, y1 = _cells(q)
    w = np.full(len(X), np.inf)
    for sd_ in (1, -1):
        sR = seam_sd(q, yaw_rho(q, X, sd_), X[:, 2])
        fill = np.where(X[:, 2] < KEEL_WALL_FILL_Z, KEEL_WALL_FILL, 0.0)
        w = np.minimum(w, np.maximum(off["c_i"] - sR, sR - (off["c_o"] + fill)))
    box = np.maximum.reduce([np.abs(X[:, 0]) - q["CORE_KEEL_WALL_X"], np.abs(X[:, 1] - (y0 + y1) / 2) - (y1 - y0) / 2,
                             (min(zs) - r - KEEL_WALL_RUNOUT) - X[:, 2], X[:, 2] - (max(zs) + r)])   # down through its run-out
    return np.maximum.reduce([w, box, sd_skin(q, X) if a is None else a])


def _kdop_dirs():
    """The chamfer directions of CASE_CHAMFER_MM, in its order: every signed permutation of (1, 1, 1), (1, 1, 0), (2, 1, 0),
    (2, 1, 1) (8 corners, 12 edges, 24 + 24 between), each once."""
    import itertools
    out = []
    for base in ((1, 1, 1), (1, 1, 0), (2, 1, 0), (2, 1, 1)):
        for v in sorted(set(itertools.permutations(base))):
            for sg in itertools.product((1, -1), repeat=3):
                d = tuple(a * b for a, b in zip(v, sg))
                if d not in out and any(d):
                    out.append(d)
    return out


# mm: the shoulder pitch case's envelope (R case, the L case mirrored, both meshes of the selected body measured 2026-11-29: at every
# direction of _kdop_dirs the depth of its nearest point below the box_mm corner along that direction, floored to 0.01): a box
# cut by 68 chamfer planes, which follows the case's rounded edges and corners within ~0.5 mm (box alone: its top outer corner
# left the chest's skin 0.30 mm of wall over the pocket, the case itself lies 2.12 mm under the skin there)
CASE_CHAMFER_MM = (2.76, 3.65, 2.76, 3.65, 2.74, 4.12, 2.74, 4.12, 0.84, 1.89, 0.84, 1.89, 1.37, 2.51, 2.36, 3.1, 1.57, 1.57, 2.18, 2.18,
                   0.69, 1.36, 0.69, 1.36, 0.69, 1.36, 0.69, 1.36, 1.42, 1.69, 1.78, 2.05, 1.17, 1.17, 1.56, 1.56, 1.16, 3.04, 2.67, 3.27,
                   1.77, 1.77, 2.23, 2.23, 2.18, 2.82, 2.18, 2.82, 2.33, 3.13, 2.33, 3.13, 2.18, 2.82, 2.18, 2.82, 2.22, 3.13, 2.22, 3.13,
                   3.26, 3.92, 3.26, 3.92, 3.02, 4.62, 3.02, 4.62)


def case_pocket_core_sd(q, X, F=None):
    """Pocket (- inside) round the shoulder pitch cases (CORE_CASE_BOX, the right one; the left mirrored) cut by the
    case's chamfer planes (CASE_CHAMFER_MM), grown CORE_CASE_GAP (each plane offset by it). With F (the field the caller cuts
    with max(F, -pocket)): +inf where the box alone already keeps the pocket out of F (the planes only raise the box's
    distance), so the 68 planes are measured only near the cases (they were 12 % of the core's field time)."""
    x0, x1, y0, y1, z0, z1 = q["CORE_CASE_BOX"]
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    c0, h = (lo + hi) / 2, (hi - lo) / 2
    out = np.full(len(X), np.inf)
    for sx in (1.0, -1.0):
        P_ = X * [sx, 1.0, 1.0] - c0
        f = (np.abs(P_) - h).max(1)
        if F is not None:
            m = q["CORE_CASE_GAP"] - f >= F
            if not m.any():
                continue
            o = np.full(len(X), np.inf)
            o[m] = _case_planes(P_[m], f[m], h) - q["CORE_CASE_GAP"]
            out = np.minimum(out, o)
            continue
        out = np.minimum(out, _case_planes(P_, f, h) - q["CORE_CASE_GAP"])
    return out


def _case_planes(P_, f, h):
    """The case box's distance f raised by the chamfer planes (points P_ in the box's centre frame)."""
    for d, dep in zip(_kdop_dirs(), CASE_CHAMFER_MM):
        n = np.array(d, float) / np.linalg.norm(d)
        f = np.maximum(f, (P_ - np.sign(d) * h) @ n + dep)
    return f


def cell_rib_sd(q, X):
    """Saddle ribs of the core's keel under cell 08 (- inside): plates CORE_CELL_RIBS["t"] thick normal to y at the listed y
    (each in the half on its side of the seam), filling the core's inside from its keel up to the cell's axis height, CORE_CELL_RIBS
    ["gap"] off the cell's barrel, open under the cell where its barrel lies within open_deg of level and round the fin strips
    (|x| < the wider of the two, from the keel up to the cell's axis) so they pass the fins along y when the half goes on. The cells' place is the motor-refit definition's (CELL_Z, CELL_R)."""
    c = q["CORE_CELL_RIBS"]
    zs, r, _, _ = _cells(q)
    z0 = zs[0]
    slab = np.min([np.abs(X[:, 1] - y) for y in c["y"]], axis=0) - c["t"] / 2
    cyl = np.hypot(X[:, 0], X[:, 2] - z0) - (r + c["gap"])
    w = max(c["fin_half_width"] + c["fin_gap"], (r + c["gap"]) * np.sin(np.radians(c["open_deg"])))
    fin = np.maximum(np.abs(X[:, 0]) - w, X[:, 2] - z0)
    return np.maximum.reduce([slab, X[:, 2] - z0, -cyl, -fin])


def _skin_on_y(q, x, z, half):
    """The skin point on the line (x, ., z) on the half's side of the seam plane (bisection on sd_skin)."""
    s = -1.0 if half == "front" else 1.0
    lo, hi = q["CORE_SEAM_Y"], q["CORE_SEAM_Y"] + s * 90.0              # lo inside the skin, hi outside
    for _ in range(60):
        m = (lo + hi) / 2
        o = sd_skin(q, np.array([[x, m, z]]))[0] > 0
        lo, hi = (lo, m) if o else (m, hi)
    return np.array([x, (lo + hi) / 2, z])


def _frame(a):
    """Two unit vectors normal to the unit axis a: u (the upward one, + z projected; x when a is vertical) and v = a x u."""
    up = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = up - a * (a @ up)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def core_sites(q):
    """The core's mount sites (both sides; L mirrors R in x): name, half, skin point p0 on the site's line, inward unit axis a,
    head top t_head and clamp face t_face along a from p0 (mm)."""
    out = []
    for name, c in q["CORE_MOUNTS"].items():
        for side, sx in (("R", 1.0), ("L", -1.0)):
            x, z = c["skin_xz"]
            a = np.array(c["axis"], float) * [sx, 1.0, 1.0]
            a /= np.linalg.norm(a)
            p0 = _skin_on_y(q, sx * x, z, c["half"])
            out.append(dict(name=f"{side}_{name}", half=c["half"], side=side, p0=p0, a=a, boss_r=float(c.get("boss_r", q["CORE_BOSS_R"]))))
    for s in out:
        s["t_head"] = core_head_t(q, s)
        s["t_face"] = s["t_head"] + q["CORE_FACE_DEPTH"]
    return out


def _local(X, s):
    """(t along the site's axis from p0, radial distance from the axis) of points X."""
    d = X - s["p0"]
    t = d @ s["a"]
    return t, np.linalg.norm(d - np.outer(t, s["a"]), axis=1)


def core_head_t(q, s, n=48):
    """Head top of a site along its axis: the innermost crossing of the skin over the head disc (dk / 2, half of it and the
    axis), so no part of the head stands proud of the skin; the skin over the rest of the disc is cut back as a well."""
    import screw_plan as SP
    hd = SP.standards()["head_types"][q["MOUNT_HEAD"][0]][q["MOUNT_HEAD"][1]]["dk"] / 2.0
    u, v = _frame(s["a"])
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.r_[[np.zeros(3)], [hd * (np.cos(t) * u + np.sin(t) * v) for t in ang], [0.5 * hd * (np.cos(t) * u + np.sin(t) * v) for t in ang]]
    lo, hi = np.full(len(ring), -10.0), np.full(len(ring), 4.0)       # lo outside the skin, hi inside it
    f = lambda t: sd_skin(q, s["p0"] + ring + np.outer(t, s["a"]))   # noqa: E731
    assert (f(lo) > 0).all() and (f(hi) < 0).all(), f"core mount {s['name']}: the skin is not where the site says"
    for _ in range(40):
        m = (lo + hi) / 2
        o = f(m) > 0
        lo, hi = np.where(o, m, lo), np.where(o, hi, m)
    return float(((lo + hi) / 2).max())


_CSITES = {}


def _csites_key(q):
    return json.dumps({k: q[k] for k in sorted(q) if k.startswith(("CORE_", "MOUNT_", "SH_", "A_V", "B_V", "Y_V", "S_Z", "Z_", "N_", "ZT_", "PT_", "ZB_", "PB_"))},
                      sort_keys=True, default=str)


def _csites(q):
    key = _csites_key(q)
    if key not in _CSITES:
        _CSITES[key] = core_sites(q)
    return _CSITES[key]


CHIN_STEP, CHIN_REACH = 0.25, 12.0   # mm: the chin is the boss swept this step apart over this length (beyond the skin wall)


def core_boss_sd(q, X, half):
    """The half's mount bosses (- inside): a cylinder of the site's boss_r (CORE_BOSS_R unless the site sets it) about each
    site's axis from 1 mm outside the head top to the clamp face, a teardrop pointed toward the print's down, its face edge
    rounded 0.4 mm, and its chin: the boss swept at 45 deg between the print's down and the way back to the wall (the axis
    outward, its level part), so the boss grows out of the wall in the print instead of starting in the air. The halves print
    up -z; a boss whose axis rises inward (front_low, back_low) or runs level (back_up) put its teardrop's ridge (or its face
    end) lowest in the print: one-layer islands on nothing 0.009-0.6 mm wide (small_features, 2026-11-29). The chin's
    underside is a 45 deg overhang ending on the skin wall, which runs on down to the bed; it lies between the boss and the
    wall (never past the clamp face) and inside the outer solid (the caller clips it)."""
    up = print_up(q["CORE_NAMES"][CORE_HALVES.index(half)])
    down = -up
    out = np.full(len(X), np.inf)
    for s in _csites(q):
        if s["half"] != half:
            continue
        near = np.linalg.norm(X - s["p0"], axis=1) < (q["CORE_FACE_DEPTH"] + 2.0 * s["boss_r"] + CHIN_REACH)
        if not near.any():
            continue
        Xn = X[near]

        def boss(Y):
            t, r = _local(Y, s)
            rb = teardrop_sd(Y, s["p0"], s["a"], s["boss_r"], -up)       # pointed toward the print's down: no flat underside
            return rint(rb, np.maximum(t - s["t_face"], (s["t_head"] - 1.0) - t), 0.4)
        b = -s["a"] - down * (-s["a"] @ down)                              # back toward the wall, level in the print
        d = boss(Xn)
        if np.linalg.norm(b) > 1e-6:
            w = (down + b / np.linalg.norm(b)) / np.sqrt(2.0)                # 45 deg: down and back to the wall
            for k in np.arange(CHIN_STEP, CHIN_REACH + 1e-9, CHIN_STEP):
                d = np.minimum(d, boss(Xn - k * w))
        o = out[near]
        out[near] = np.minimum(o, d)
    return out


CORE_MOUTH = 0.3   # mm: 45 deg chamfer of the sleeve bore's mouth at the boss face: the chassis post's own sleeve ends there and its
                   # outer edge read 0.016-0.02 mm from the bore's sharp mouth (fit_class press band missed); 0.23 mm with it


def core_mount_cut_sd(q, X, half):
    """Cutter (- inside) for each teardrop sleeve bore and its CORE_MOUTH chamfer at the boss face."""
    up = print_up(q["CORE_NAMES"][CORE_HALVES.index(half)])
    out = np.full(len(X), np.inf)
    for s in _csites(q):
        if s["half"] != half:
            continue
        t, r = _local(X, s)
        rb = teardrop_sd(X, s["p0"], s["a"], q["MOUNT_SLEEVE"][0] / 2 + BORE_CHORD, up)   # roof 45 deg toward the print up
        bore = np.maximum(rb, np.maximum((s["t_head"] - 1.0) - t, t - (s["t_face"] + 1.0)))
        mouth = np.maximum((r - (q["MOUNT_SLEEVE"][0] / 2 + BORE_CHORD + CORE_MOUTH - (s["t_face"] - t))) * np.sqrt(0.5),
                           t - (s["t_face"] + 1.0))                     # 45 deg entry chamfer at the boss face
        out = np.minimum.reduce([out, bore, mouth])
    return out


def core_seat_t(q):
    """Head seat of a core site along its axis from the skin's head-top point: the boss face less the longest shop sleeve
    (M-stwfam) that leaves the button head (k) inside the skin."""
    import screw_plan as SP
    import shop_sleeves as SS
    hs, th, _ = q["MOUNT_HEAD"]
    k = SP.standards()["head_types"][hs][th]["k"]
    ss = SS.shop_sleeve(th, q["CORE_FACE_DEPTH"] - k)
    return q["CORE_FACE_DEPTH"] - ss["length"] * ss["pieces"]


def core_well_sd(q, X, half):
    """The wells (- inside): the head disc + CORE_WELL_CLEAR from the head top outward (cut where the skin over the disc lies
    outside the head top)."""
    import screw_plan as SP
    hd = SP.standards()["head_types"][q["MOUNT_HEAD"][0]][q["MOUNT_HEAD"][1]]["dk"] / 2.0
    out = np.full(len(X), np.inf)
    for s in _csites(q):
        if s["half"] != half:
            continue
        t, r = _local(X, s)
        t_seat = s["t_head"] + core_seat_t(q)                  # the button head's pocket: from the shop sleeve's end out through the skin
        out = np.minimum(out, np.maximum(r - (hd + q["CORE_WELL_CLEAR"]), np.maximum(t - t_seat, (s["t_head"] - 12.0) - t)))
    return out


def _cowl_local(q, X, sx):
    """(u, v, w) of points X about the right (sx 1) or left (sx -1) cowl nut site: u across (x, mirrored), v along the screw
    from the nut's clamp face (y - face_y), w up (z - centre z)."""
    c = q["CORE_COWL_NUTS"]
    xc, _, zc = c["centre_mm"]
    return sx * X[:, 0] - xc, X[:, 1] - c["face_y_mm"], X[:, 2] - zc


def _cowl_nut(q):
    import screw_plan as SP
    c = q["CORE_COWL_NUTS"]
    return SP.standards()["nut_standards"][c["nut"][0]][c["nut"][1]]


COWL_SLOT = 0.4   # mm: the open slot under each cowl nut is this much wider (each side) than the hex's bottom flat, so the lips
                  # end in a 0.69 mm vertical face, not a 60 deg knife edge; the nut (4.62 across corners) cannot pass the 3.11 slot


def cowl_block_sd(q, X):
    """The back half's two nut blocks for the neck's rear cowl (- inside): round each pocket (cowl_pocket_sd) CORE_COWL_NUTS
    wall, from the face set back `proud` behind the nut's clamp face to the wall behind the nut, from the pocket's bottom flat
    (the nut's lower face, z 380: the neck's pitch cradle comes up to z 378 below it) up into the top wall (clipped to the outer
    solid by the caller); vertical edges rounded 0.5 mm."""
    c = q["CORE_COWL_NUTS"]
    nut = _cowl_nut(q)
    e = nut["s"] / np.sqrt(3.0) + c["clear"] + c["wall"]               # across corners / 2 + clear + wall
    lo = np.array([-e, c["proud"], -(nut["s"] / 2 + c["clear"])])     # the block ends at the pocket's bottom flat (open slot)
    hi = np.array([e, nut["m"] + c["back_room"] + c["wall"], 20.0])
    out = np.full(len(X), np.inf)
    for sx in (1.0, -1.0):
        L = np.c_[_cowl_local(q, X, sx)]
        d = np.abs(L - (lo + hi) / 2) - ((hi - lo) / 2 - 0.5)
        out = np.minimum(out, np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - 0.5)
    return out


def cowl_pocket_sd(q, X):
    """Cutter (- inside) per cowl nut: the hex pocket (ISO 4032 across flats + clear, flats facing +-z as the nuts sit, the
    nut's length + back_room deep behind its clamp face, open toward the cowl), open under its bottom flat by a slot COWL_SLOT
    wider than the flat (the half prints up -z: no ceiling over the nut; the lower hex faces are 30 deg slopes in the print),
    and the screw's clearance bore through the wall behind, open down to the block's bottom (a keyhole: the block ends at the
    nut's lower face, so a teardrop tip left 0.48 mm of wall under the bore)."""
    c = q["CORE_COWL_NUTS"]
    nut = _cowl_nut(q)
    h = nut["s"] / 2 + c["clear"]                                      # flats
    k = h / np.sqrt(3.0)                                               # half the bottom flat
    up = print_up(q["CORE_NAMES"][1])
    out = np.full(len(X), np.inf)
    for sx in (1.0, -1.0):
        u, v, w = _cowl_local(q, X, sx)
        hexa = np.maximum(np.abs(w) - h, np.abs(u) * np.cos(np.pi / 6) + np.abs(w) * 0.5 - h)
        slot = np.maximum.reduce([np.abs(u) - (k + COWL_SLOT), w + h - COWL_SLOT * np.sqrt(3.0), -(w + h + 1.0)])   # open under
        # the bottom flat, through the block's bottom only (unbounded, it cut a 3 mm slot down through the back half's keel)
        along = np.maximum(-2.0 - v, v - (nut["m"] + c["back_room"]))
        pocket = np.maximum(np.minimum(hexa, slot), along)
        xc, _, zc = c["centre_mm"]
        key = np.minimum(np.hypot(u, w) - c["bore"] / 2,                  # bore and slot down from it to under the block
                         np.maximum.reduce([np.abs(u) - c["bore"] / 2, w, -(w + nut["s"] / 2 + c["clear"] + 1.0)]))
        bore = np.maximum.reduce([key, -v, v - (nut["m"] + c["back_room"] + c["wall"] + 1.0)])   # through the back wall only
        out = np.minimum.reduce([out, pocket, bore])
    return out


def core_half_field(q, X, half):
    """One core half as a closed shell (torso frame, - inside the material): the core (core_field) with the half's mount
    bosses (filleted RIM into the wall, clipped to the outer solid), the seam walls beside the cells (keel_wall_sd), the cells'
    clearance (cell_clear_sd), the saddle ribs under cell 08 (cell_rib_sd) and the pockets round the shoulder pitch cases, on its side of the seam plane y = CORE_SEAM_Y less half
    CORE_SEAM_GAP (cut edges rounded CORE_SEAM_ROUND), less the button-head pockets and chamfered sleeve bores;
    the back half also carries the nut blocks of the neck's rear cowl (cowl_block_sd / cowl_pocket_sd)."""
    a = sd_skin(q, X)                          # the skin's distance, once for the three fields below (it is most of their cost)
    F = core_field(q, X, a)
    P = core_solid(q, X, a)
    F = np.maximum(runion(F, np.maximum(core_boss_sd(q, X, half), P), q["RIM"]), P)   # bosses, never outside the outer solid
    rm = KEEL_MERGE * smootherstep((KEEL_MERGE_Z1 - X[:, 2]) / (KEEL_MERGE_Z1 - KEEL_WALL_FILL_Z))
    ci = seam_offsets(q)["c_i"]
    Fk = np.minimum(F, np.maximum(runion(F, keel_wall_sd(q, X, a), rm),   # the seam walls beside the cells where S_R puts them,
                                  np.maximum(ci - seam_sd(q, yaw_rho(q, X, 1), X[:, 2]), ci - seam_sd(q, yaw_rho(q, X, -1), X[:, 2]))))
    # merged (rounded union) below KEEL_MERGE_Z1 and never outside Rev(c_i) toward the hip pieces; under the cells they fade
    # into the field's own wall over KEEL_WALL_RUNOUT, and over KEEL_WALL_X_FADE toward |x| CORE_KEEL_WALL_X (the surface lies
    # between the two there, no step)
    zc = min(_cells(q)[0]) - _cells(q)[1]
    w = smootherstep((X[:, 2] - (zc - KEEL_WALL_RUNOUT)) / KEEL_WALL_RUNOUT)
    w = w * smootherstep((q["CORE_KEEL_WALL_X"] - np.abs(X[:, 0])) / KEEL_WALL_X_FADE)
    F = F + w * (Fk - F)
    F = np.maximum(F, -cell_clear_sd(q, X))                         # the cells keep CORE_CELL_CLEAR
    F = np.minimum(F, np.maximum(cell_rib_sd(q, X), P))             # the saddle ribs under cell 08 (sharp: no fillet into the gaps)
    F = np.maximum(F, -case_pocket_core_sd(q, X, F))                 # the shoulder pitch cases keep CORE_CASE_GAP
    y0 = q["CORE_SEAM_Y"] - q["CORE_SEAM_GAP"] / 2 if half == "front" else q["CORE_SEAM_Y"] + q["CORE_SEAM_GAP"] / 2
    F = rint(F, X[:, 1] - y0 if half == "front" else y0 - X[:, 1], q["CORE_SEAM_ROUND"])
    F = rint(F, -core_well_sd(q, X, half), q["BULL"] * q["WALL"] * 0.5)
    if half == "front":                                             # the chest accent's pocket (CORE_ACCENT), rim rounded
        F = rint(F, accent_ellipsoid_sd(q, X) * -1.0, ACCENT_RIM)   # ACCENT_RIM at the skin (it ends before the accent's face)
    if half == "back":                                              # the neck's rear cowl nuts (CORE_COWL_NUTS)
        F = np.minimum(F, np.maximum(runion(F, np.maximum(cowl_block_sd(q, X), P), q["RIM"]), P))   # added within the outer
        # solid, never clipping what keel_wall_sd put beyond it (clipped, the seam wall beside the cells fell to 0.06-0.2 mm)
        F = np.maximum(F, -cowl_pocket_sd(q, X))
    return np.maximum(F, -core_mount_cut_sd(q, X, half))


_ACC = {}


def _accent_centre(q):
    """(semi-axes, centre) of the accent ellipsoid (manifest mm), cached per value set."""
    c = q["CORE_ACCENT"]
    key = json.dumps([c, _csites_key(q)], sort_keys=True, default=str)
    if key not in _ACC:
        x0, z0 = c["centre_xz"]
        _ACC[key] = (np.asarray(c["axes_mm"], float), np.array([x0, _skin_on_y(q, x0, z0, "front")[1] + c["centre_depth_mm"], z0]))
    return _ACC[key]


def accent_ellipsoid_sd(q, X):
    """The chest accent's ellipsoid (- inside; first-order distance k0 (k0 - 1) / k1, exact on its surface): semi-axes
    CORE_ACCENT axes_mm about x, y, z, centred at x / z centre_xz, centre_depth behind the front skin along y."""
    ax, cen = _accent_centre(q)
    P = (X - cen) / ax
    k0 = np.linalg.norm(P, axis=1)
    k1 = np.linalg.norm(P / ax, axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)


def accent_field(q, X):
    """The chest accent (ape_body_shell__chest_indicator_relief4_r33; owner M-k253wf: a colour accent printed with the core's
    front half in one job on the X2D's second nozzle, bonded at its pocket wall), - inside: the accent ellipsoid from
    relief_mm behind the skin (its face, a lozenge recessed in the chest as on the retired centre front shell, measured
    there: ellipsoid centre 2.0 mm behind the skin, face 0.32-2.45 / median 0.64, back 5.4) to back_mm behind it (back edge
    rounded 0.4 mm, inside the torso). It fills the front half's pocket (the same ellipsoid, core_half_field) from its face
    inward: its side is the pocket wall."""
    c = q["CORE_ACCENT"]
    a = sd_skin(q, X)
    e = accent_ellipsoid_sd(q, X)
    return rint(np.maximum(e, a + c["relief_mm"]), -(a + c["back_mm"]), 0.4)


def core_front_field(q, X):
    return core_half_field(q, X, "front")


def core_back_field(q, X):
    return core_half_field(q, X, "back")


ACCENT_RIM = 0.3   # mm: round of the accent pocket's rim at the skin; under the accent's relief (its face lies relief_mm deep), so
                   # the pocket wall the accent is bonded to stays the plain ellipsoid


def accent_box(q):
    """Grid box of the accent on the core's grid (CORE_BOX origin, GRID_H_CORE), so its mesh and the pocket's share the
    lattice: the ellipsoid's box + 1 mm."""
    ax, c = _accent_centre(q)
    h = q["GRID_H_CORE"]
    out = []
    for k, (lo, hi) in enumerate(CORE_BOX):
        a0, a1 = c[k] - ax[k] - 1.0, c[k] + ax[k] + 1.0
        out.append((lo + h * np.floor((a0 - lo) / h), lo + h * np.ceil((a1 - lo) / h)))
    return tuple(out)


def core_half_box(q, half):
    """Grid box (torso frame) of a half: CORE_BOX on its side of the seam plane. The back half's grid in y is the front's
    mirrored about the seam plane, so each cut face lies as deep in its cells (with the front's lattice the back's cut face
    sat 0.15 mm from a grid plane on the other side, and its 0.9 mm seam walls read 0.82-0.83 mm at the cut; 2026-11-29)."""
    (x0, x1), (y0, y1), (z0, z1) = CORE_BOX
    ys, h = q["CORE_SEAM_Y"], q["GRID_H_CORE"]
    if half == "front":
        return ((x0, x1), (y0, ys + 0.5), (z0, z1))
    o = 2.0 * ys - y0                                                 # the front lattice's origin mirrored
    return ((x0, x1), (o - h * np.ceil((o - (ys - 0.5)) / h), y1), (z0, z1))


def _core_hardware(q):
    """Per site: the button-head screw, nut, sleeve and plan numbers in the manifest frame.
    Along the axis from the skin: clamp face CORE_FACE_DEPTH, nut seat + MOUNT_NUT_WALL. The screw is the shortest stocked
    length whose thread runs through the whole nut."""
    import manifold3d as M
    import trimesh
    import screw_plan as SP
    st = SP.standards()
    hs, th, ns = q["MOUNT_HEAD"]
    head, nut, pt = st["head_types"][hs][th], st["nut_standards"][ns][th], st["point_mm"]
    ro, ri = q["MOUNT_SLEEVE"][0] / 2, q["MOUNT_SLEEVE"][1] / 2
    out = []
    for s in _csites(q):
        a = s["a"]
        u, v = _frame(a)
        R = np.c_[u, v, a]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = s["p0"] + a * s["t_head"]      # local frame: z along a from the head top
        ss = SS.shop_sleeve(th, q["CORE_FACE_DEPTH"] - head["k"])            # the half's shop sleeve: head seat -> boss face
        sl = ss["length"] * ss["pieces"]
        seat = q["CORE_FACE_DEPTH"] - sl                                        # head seat from the skin's head-top point, along a
        stack = sl + q["MOUNT_NUT_WALL"]                                       # head seat -> nut seat
        L = min(L_ for L_ in head["lengths"] if L_ - pt - stack >= nut["m"] - 1e-9)
        plan = dict(thread=th, head_dia_mm=head["dk"], head_height_mm=head["k"], length_mm=float(L), point_mm=pt, countersunk=False,
                    axis_out=-a, opening=s["p0"] + a * (s["t_head"] + seat + stack), stack_mm=stack)
        screw = SP.screw_mesh(plan)

        def tm(m):
            mm = m.to_mesh()
            t_ = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)
            t_.apply_transform(T)
            return t_
        hexm = trimesh.creation.cylinder(nut["s"] / np.sqrt(3.0), nut["m"], sections=6,
                                         transform=trimesh.transformations.translation_matrix([0, 0, seat + stack + nut["m"] / 2]))
        nutm = M.Manifold(M.Mesh(np.asarray(hexm.vertices, np.float32), np.asarray(hexm.faces, np.uint32))) - \
            M.Manifold.cylinder(nut["m"] + 2.0, 1.25, 1.25, 32).translate([0, 0, seat + stack - 1.0])
        tube = M.Manifold.cylinder(sl, ro, ro, 64).translate([0, 0, seat])
        bore = M.Manifold.cylinder(sl + 2.0, ri, ri, 64).translate([0, 0, seat - 1.0])
        out.append(dict(site=s, screw=screw, nut=tm(nutm), sleeve=tm(tube - bore), plan=dict(
            thread_label=th, head_standard=hs, nut_standard=ns, length_mm=float(L), stack_mm=round(stack, 3),
            engagement_mm=round(L - pt - stack, 3), reference_engagement_mm=nut["reference_engagement_mm"],
            thread_past_nut_mm=round(L - pt - stack - nut["m"], 3), sleeve_length_mm=round(sl, 3), sleeve=ss,
            head_seat_from_skin_mm=round(seat, 3), head_below_skin_mm=round(seat - head["k"], 3))))
    return out


def core_mounts_json(q, hw):
    """mounts.json: what the spine chassis's posts are built from (robot/body/torso/torso_screws.py): per site the axis, the
    clamp face point, the nut seat point, the sleeve size (the post's own sleeve runs face -> nut, nut_wall_mm), the nut and
    the screw's tip point (all manifest mm)."""
    import screw_plan as SP
    st = SP.standards()
    hs, th, ns = q["MOUNT_HEAD"]
    nut = st["nut_standards"][ns][th]
    rows = []
    for h in hw:
        s, p = h["site"], h["plan"]
        a = s["a"]
        skin = s["p0"] + a * s["t_head"]
        seat = skin + a * p["head_seat_from_skin_mm"]
        # The chassis builder's legacy head_top_mm is the origin of screw_length_mm.
        rows.append(dict(name=s["name"], half=s["half"], axis=np.round(a, 6).tolist(), head_top_mm=np.round(seat, 4).tolist(),
                         face_mm=np.round(skin + a * q["CORE_FACE_DEPTH"], 4).tolist(),
                         nut_seat_mm=np.round(seat + a * p["stack_mm"], 4).tolist(),
                         tip_mm=np.round(seat + a * p["length_mm"], 4).tolist(),
                         sleeve=dict(od_mm=q["MOUNT_SLEEVE"][0], id_mm=q["MOUNT_SLEEVE"][1]), nut_wall_mm=q["MOUNT_NUT_WALL"], thread=th,
                         nut=dict(standard=ns, s_mm=nut["s"], m_mm=nut["m"]), screw_length_mm=p["length_mm"]))
    return dict(doc="Core mount sites (robot/body/hip-shell/hip_section/pelvis_form.py pelvis-core): the spine chassis posts are built "
                    "from these (robot/body/torso/torso_screws.py)", sites=rows)


def _mesh_half_job(half, q, out):
    """Spawned child of step_pelvis_core: one half's closed, decimated mesh -> out (npz)."""
    import os
    global POOL_WORKERS
    POOL_WORKERS = max(2, (os.cpu_count() or 8) // len(CORE_HALVES))   # both halves at once: together one worker per core
    m = mesh_field(f"core_{half}_field", q, core_half_box(q, half), q["GRID_H_CORE"], q["CORE_HALF_FACES"], lambda s_: print(s_, flush=True))
    np.savez_compressed(out, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))


def step_pelvis_core(args):
    """Generator `pelvis-core` (pelvis_form.bom.yaml): the core's front and back halves as closed meshes from their fields,
    their mount hardware (screws, nuts, sleeve sets) -> CORE_OUT/<name>.npz, records.json and mounts.json (the chassis
    posts' input). The compose entry `pelvis-core` (stage pelvis-core) adds them to the body."""
    import hashlib
    import trimesh
    q = pv()
    t0 = time.time()
    CORE_OUT.mkdir(parents=True, exist_ok=True)
    names = dict(zip(CORE_HALVES, q["CORE_NAMES"]))
    recs = {}
    log = lambda s_: print(s_, flush=True)   # noqa: E731
    # each half in its own spawned process: in one process the second field's forked evaluation pool deadlocked (thread state
    # left by the first half's meshing)
    import multiprocessing as mp
    import tempfile
    import trimesh
    scratch = tempfile.TemporaryDirectory(prefix="pelvis-core-")
    tmp = Path(scratch.name)
    # both halves at once: each spends its first seconds on setup (skin tree, tables) and parts of its meshing in one process
    # (marching cubes, decimation), which the other half's pool fills (2026-12-21: one after the other, 30 + 38 s of 83 s)
    procs = {half: mp.get_context("spawn").Process(target=_mesh_half_job, args=(half, q, str(tmp / f"{half}.npz")))
             for half in CORE_HALVES}
    # Let both halves drain their forked pools, even after a sibling fails. Terminating
    # just the spawned parent can orphan its workers and their open queue pipes.
    try:
        for pr in procs.values():
            pr.start()
    finally:
        for pr in procs.values():
            if pr.pid is not None:
                pr.join()
    for half, pr in procs.items():
        if pr.exitcode != 0:
            raise SystemExit(f"pelvis core: meshing the {half} half failed (exit {pr.exitcode})")
    for half in CORE_HALVES:
        with np.load(tmp / f"{half}.npz") as d:
            m = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
        n = names[half]
        f = CORE_OUT / f"{n}.npz"
        np.savez_compressed(f, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))
        vol = float(m.volume)
        recs[n] = dict(name=n, owning_link="torso", role="body_shell", display_group="ape_body_shell", display_groups=["ape_body_shell"],
                       mesh=_rel(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                       bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(vol, 1), color=list(q["PUB_COLORS"][0]),
                       watertight=bool(m.is_watertight), triangles=int(len(m.faces)),
                       **BOM_CONFIG.mass_record(n, vol, "pelvis-form", basis="closed mesh volume"),
                       pelvis_form=f"pelvis core {half} half (robot/body/hip-shell/hip_section/pelvis_form.py pelvis-core)")
        print(n, {k_: recs[n][k_] for k_ in ("volume_mm3", "mass_kg", "watertight", "triangles", "bounds_mm")}, flush=True)
    scratch.cleanup()
    acc = q["CORE_ACCENT"]
    m = mesh_field("accent_field", q, accent_box(q), q["GRID_H_CORE"], None, log)
    n = acc["name"]
    f = CORE_OUT / f"{n}.npz"
    np.savez_compressed(f, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))
    vol = float(m.volume)
    recs[n] = dict(name=n, physical_part_id=n, owning_link="torso", role="body_shell", display_group="ape_body_shell",
                   display_groups=["ape_body_shell"], mesh=_rel(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                   native_step=None, native_step_sha256=None, bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(vol, 1),
                   color=list(acc["color"]), watertight=bool(m.is_watertight), triangles=int(len(m.faces)),
                   **BOM_CONFIG.mass_record(n, vol, "pelvis-form", basis="closed mesh volume"),
                   pelvis_form=f"chest accent in the front half's pocket, printed with {names['front']} in one job (second nozzle), bonded "
                               "at the pocket wall (robot/body/hip-shell/hip_section/pelvis_form.py pelvis-core, CORE_ACCENT)")
    print(n, {k_: recs[n][k_] for k_ in ("volume_mm3", "mass_kg", "watertight", "triangles", "bounds_mm")}, flush=True)
    hw = _core_hardware(q)
    hs, th, ns = q["MOUNT_HEAD"]

    def row(name, mesh, **kw):
        f = CORE_OUT / f"{name}.npz"
        np.savez_compressed(f, vertices=np.asarray(mesh.vertices, np.float64), faces=np.asarray(mesh.faces, np.int64))
        vol = float(mesh.volume)
        recs[name] = dict(name=name, physical_part_id=name, owning_link="torso", mesh=_rel(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                          mesh_units="mm", bounds_mm=np.round(mesh.bounds, 3).tolist(), volume_mm3=round(vol, 3),
                          **BOM_CONFIG.mass_record(name, vol, "pelvis-form", digits=7, fallback="HARDWARE_MATERIAL", basis="mesh volume"),
                          display_group="mechanism", display_groups=["mechanism"], overlay_id="actuators_and_hardware",
                          parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False,
                          pelvis_form="pelvis core mount (robot/body/hip-shell/hip_section/pelvis_form.py pelvis-core)", **kw)
    rep = []
    for half in CORE_HALVES:
        sleeves = []
        for h in hw:
            s, p = h["site"], h["plan"]
            if s["half"] != half:
                continue
            lbl = f"M{th[1:]}x{p['length_mm']:g}"
            row(f"pelvis_core_mount_{s['name']}_{lbl}_button", h["screw"], role="fastener_proxy", bom_group=f"pelvis_core_mount_{lbl}_button",
                color=[195, 204, 214, 255],
                material=f"{hs} {lbl} (hex socket button head recessed into the {names[half]} skin) through the sleeve in the half's "
                         f"boss into the {ns} {th} nut in the spine chassis's post",
                screw_plan=dict(hole_id=f"{names[half]} {s['name']} mount: nut in the spine chassis post", thread_label=th, head_standard=hs,
                                length_mm=p["length_mm"], stack_mm=p["stack_mm"], engagement_mm=p["engagement_mm"],
                                reference_engagement_mm=p["reference_engagement_mm"]))
            row(f"pelvis_core_mount_{s['name']}_nut", h["nut"], role="fastener_proxy", bom_group=f"pelvis_core_mount_nut_{th}", color=[220, 185, 75, 255],
                material=f"{ns} {th} hex nut captive in the spine chassis post's pocket (open upward), on the post's wall")
            sleeves.append(h["sleeve"])
            head_top = s["p0"] + s["a"] * (s["t_head"] + p["head_below_skin_mm"])
            rep.append(dict(site=s["name"], half=half, axis=np.round(s["a"], 4).tolist(), head_top_mm=np.round(head_top, 3).tolist(), **p))
        row(f"{names[half]}_steel_sleeves", trimesh.util.concatenate(sleeves), role="compression_limit_sleeves", color=[215, 222, 230, 255],
            material=f"304 stainless tube dia {q['MOUNT_SLEEVE'][0]:g} / {q['MOUNT_SLEEVE'][1]:g}, pressed into the {half} half's mount bosses, "
                     "a shop size (M-stwfam); the button head bears on its outer end")
    for r_ in rep:
        print("mount", r_, flush=True)
    (CORE_OUT / "mounts.json").write_text(json.dumps(core_mounts_json(q, hw), indent=1) + "\n")
    (CORE_OUT / "records.json").write_text(json.dumps(dict(records=recs, mount=rep), indent=1) + "\n")
    print("wrote", CORE_OUT / "records.json", f"{time.time() - t0:.0f}s", flush=True)


def add_core(man):
    """compose entry `pelvis-core` (pelvis_form.bom.yaml, stage pelvis-core): the parts the core replaces (PUB_REPLACED: the old
    centre shells and the screws / nuts that joined or mounted them) out, the core halves and their mount hardware of
    records.json in (replacing earlier rows of the same name). -> log lines."""
    q = pv()
    f = CORE_OUT / "records.json"
    if not f.exists():
        msg = (f"WARNING pelvis core: {_rel(f)} missing, the core is NOT in the manifest; run "
               "`.venv/bin/python -B robot/body/bom/make.py pelvis-core` first")
        print(msg)
        return [msg]
    recs = json.loads(f.read_text())["records"]
    drop = _replaced(q, [p["name"] for p in man["parts"]])
    man["parts"] = [p for p in man["parts"] if p["name"] not in recs and p["name"] not in drop] + \
        [{k: v for k, v in r.items() if k not in ("watertight", "triangles")} for r in recs.values()]
    return [f"pelvis core: removed {len(drop)} parts ({', '.join(sorted(drop))}), added {', '.join(recs)} ({_rel(f)})"]


def step_pelvis_core_body(args):
    """Generator `pelvis-core-body` (pelvis_form.bom.yaml): the selected body = the arm-shell body with the edits of the stage
    pelvis-core (the definitions' compose entries `into: pelvis-core`, robot/body/bom/compose.py) -> CORE_BODY_OUT. The core
    goes in after the shoulder and arm shells because shoulder_shells.py / arm_shell.py still read the old centre shells
    (robot/body/arm, T-rvhrzk) and must find them in their inputs; once they read the core this stage can move into roll-flip."""
    import compose
    man = json.loads(CORE_BODY_IN.read_text())
    log = compose.apply("pelvis-core", man)
    man.setdefault("pelvis_core", {}).update(input_manifest=_rel(CORE_BODY_IN), log=log)
    CORE_BODY_OUT.write_text(json.dumps(man, indent=1) + "\n")
    for l_ in log:
        print(l_)
    print("wrote", _rel(CORE_BODY_OUT), len(man["parts"]), "parts")


# ------------------------------------------------------------------------------------------------------------ CLI steps
def step_uncut(args):
    q = pv()
    body = load_body()
    sc = scene(body)
    m = skin_mesh(q)
    new = {"skin": (m, "torso", NEWC)}
    jobs = [(v, {}, w) for v, w in VIEWS.items()]
    sheet(body, sc, new, jobs[:4], ART / "renders" / "uncut.png", "Uncut outer skin, standing (one closed surface, torso + pelvis)")
    crop = np.array([[x, y, z] for x in (-120, 120) for y in (-80, 80) for z in (170, 410)], float)
    sheet(body, sc, new, jobs, ART / "renders" / "uncut-close.png", "Uncut outer skin, close", crop=crop, ncol=3)


def step_inside(args):
    """Internals vs the inner skin at standing: per part the smallest margin (mm, + = inside with room)."""
    q = pv()
    body = load_body()
    inner = skin_mesh(q, off=q["WALL"], nu=360, nv=300)
    pts = sample_pts(body, internal_names(body))
    rows = []
    for n, X in pts.items():
        d = inside_margin(inner, X)
        i = int(np.argmin(d))
        rows.append((float(d[i]), n, np.round(X[i], 1).tolist()))
    rows.sort()
    for r in rows[:25]:
        print(f"{r[0]:7.2f}  {r[1]:50s} {r[2]}")
    print("parts", len(rows), "outside the inner wall", sum(r[0] < 0 for r in rows))


LEG_GROUPS = {"thigh shell": ("thigh_shell",), "connector": ("hip_pitch_to_roll", "hip_pitch_ST3025_output", "roll_upper_horn",
                                                                "roll_passive_idler"),
              "roll / thigh frame": ("roll_servo_case", "thigh_roll_flip", "knee_ST3025_case"), "shin": ("shin_",)}


def leg_parts(body, s="R"):
    out = {}
    for n, p in body.parts.items():
        if not n.startswith(s + "_") or p.get("role") in SKIP_ROLES or not p.get("mesh"):
            continue
        for g, keys in LEG_GROUPS.items():
            if any(k in n for k in keys) and p["owning_link"][2:] in ("pitch_link", "roll_link", "shin"):
                out[n] = g
    return out


def design_poses(body):
    """[(label, family, {joint: deg})]: the checks' library pose set (151 realistic poses; ranges from the body
    definitions, read through core.load_body). Only these size the form (brief 2026-11-25: stress / range-end poses never
    drive it)."""
    from checks import core as CC
    return list(CC.pose_set(body, "library"))


def step_clear(args):
    """Clearances on the selected body from the shells' own distance fields (mm to the shell material, + = free; the
    parts as surface points about 1 mm apart): (a) R hip piece vs the R leg parts over the design poses (yaw-link frame),
    (b) core vs the R leg parts (torso frame), (c) R hip piece turning about the yaw axis (declared yaw range, 5 deg steps)
    vs the fixed internals, (d) core vs the yaw-link parts turning; and how far the piece's skin stands out of the body
    outline when it turns (wing)."""
    q = pv()
    body = load_body(selected_manifest())
    legs = leg_parts(body, "R")
    LP = sample_pts(body, list(legs), per_mm2=1.0, cap=20000)
    poses = design_poses(body)
    names = list(LP)
    Yp, Wt, idx = [], [], []
    for k, (lab, fam, qq) in enumerate(poses):
        Ty = np.linalg.inv(body.link_T("R_yaw_link", qq))
        for j, n in enumerate(names):
            T = body.link_T(body.parts[n]["owning_link"], qq)
            W = LP[n] @ T[:3, :3].T + T[:3, 3]
            Wt.append(W); Yp.append(W @ Ty[:3, :3].T + Ty[:3, 3]); idx.append(np.full(len(W), k * 1000 + j))
    Yp, Wt, idx = np.vstack(Yp), np.vstack(Wt), np.concatenate(idx)
    near_h = yaw_rho(q, Yp) < 70
    near_c = (Wt[:, 2] > 185) & (np.abs(Wt[:, 0]) < 95)
    dh, dc = np.full(len(Yp), 99.0), np.full(len(Wt), 99.0)
    dh[near_h] = eval_field("piece_field", q, Yp[near_h])
    dc[near_c] = eval_field("core_field", q, Wt[near_c])
    res = {"hip": {}, "core": {}}
    for key, d in (("hip", dh), ("core", dc)):
        for j, n in enumerate(names):
            m = (idx % 1000) == j
            i = np.argmin(np.where(m, d, 1e9))
            g = legs[n]
            if g not in res[key] or d[i] < res[key][g][0]:
                res[key][g] = (round(float(d[i]), 3), poses[idx[i] // 1000][0], n)
    out = {"design_poses": len(poses), "method": "the shells' distance fields (piece_field / core_field) at part surface points ~1 mm apart",
           "hip_vs_leg": res["hip"], "core_vs_leg": res["core"]}
    fixed = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "torso"]
    moving = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "R_yaw_link"]
    FP = sample_pts(body, fixed, per_mm2=1.0, cap=20000)
    MP = sample_pts(body, moving, per_mm2=1.0, cap=20000)
    ax = np.array([q["X_YAW"], q["Y_YAW"]])
    ya, yb = body.joints["R_hip_yaw"]["range_deg"]
    rows_h, rows_c = {}, {}

    def rot(X, a):
        c, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
        Y = X.copy()
        Y[:, :2] = (Y[:, :2] - ax) @ np.array([[c, -s_], [s_, c]]).T + ax
        return Y
    for a in np.arange(ya, yb + 0.1, 5.0):
        for n, X in FP.items():                          # fixed part seen from the turned piece: turn it back
            Y = rot(X, -a)
            s = yaw_rho(q, Y) < 70
            if s.any():
                d = float(eval_field("piece_field", q, Y[s]).min())
                if n not in rows_h or d < rows_h[n][0]:
                    rows_h[n] = (round(d, 3), float(a))
        for n, X in MP.items():
            Y = rot(X, a)
            d = float(eval_field("core_field", q, Y).min())
            if n not in rows_c or d < rows_c[n][0]:
                rows_c[n] = (round(d, 3), float(a))
    out["hip_turning_vs_fixed_internals"] = dict(sorted(rows_h.items(), key=lambda kv: kv[1][0])[:12])
    out["core_vs_yaw_link_parts_turning"] = dict(sorted(rows_c.items(), key=lambda kv: kv[1][0])[:8])
    out["piece_skin_proud_of_body_outline_at_yaw"] = wing(q, load_pieces(("R_hip",))["R_hip"], (ya, yb))
    (ART / f"clearance{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def wing(q, piece, yaw_range, step=10.0):
    """How far the moving piece's outer skin stands out of the body outline (the uncut skin, which the core keeps) when it
    turns about the yaw axis: per yaw angle the largest and the 95th percentile of the signed distance of its outer-skin
    points (within 0.05 mm of the skin at standing) to the skin, mm (+ = proud). The skin is not round about the hip yaw axis
    (59 mm out, 22.6 mm from the side skin, 41.5 from the front, 45 from the back at z 250)."""
    import trimesh
    P = trimesh.sample.sample_surface_even(piece, int(piece.area / 0.3), seed=4)[0]
    P = P[np.abs(sd_skin(q, P)) < 0.05]
    ax = np.array([q["X_YAW"], q["Y_YAW"]])
    out = {}
    for a in np.arange(yaw_range[0], yaw_range[1] + 0.1, step):
        c, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
        Q = P.copy()
        Q[:, :2] = (Q[:, :2] - ax) @ np.array([[c, -s_], [s_, c]]).T + ax
        d = sd_skin(q, Q)
        out[f"{a:+.0f}"] = dict(max_mm=round(float(d.max()), 2), p95_mm=round(float(np.percentile(d, 95)), 2),
                                area_share_proud_over_1mm=round(float((d > 1).mean()), 3))
    return out


LEG_LINKS = ("R_pitch_link", "R_roll_link", "R_shin", "R_ankle_pitch", "R_foot")


def leg_points(body, per_mm2=0.6, cache="legpts.npz"):
    """Surface points of the right leg below the yaw link over the library poses, in the yaw-link frame (cached)."""
    f = SCR / cache
    if f.exists():
        d = np.load(f)
        return d["P"].astype(float), d["pose"], d["part"], d["names"], d["labels"]
    from checks import core as CC
    names = [n for n, p in body.parts.items() if p["owning_link"] in LEG_LINKS and p.get("role") not in SKIP_ROLES and p.get("mesh")]
    pts = sample_pts(body, names, per_mm2=per_mm2, cap=15000)
    names = list(pts)
    P, pose, part, labels = [], [], [], []
    for k, (lab, fam, qq) in enumerate(CC.pose_set(body, "library")):
        iTy = np.linalg.inv(body.link_T("R_yaw_link", qq))
        for j, n in enumerate(names):
            M = iTy @ body.link_T(body.parts[n]["owning_link"], qq)
            W = pts[n] @ M[:3, :3].T + M[:3, 3]
            W = W[(W[:, 2] > 150) & (W[:, 2] < 300) & (W[:, 0] > -20) & (np.abs(W[:, 1]) < 90)]
            P.append(W); pose.append(np.full(len(W), k)); part.append(np.full(len(W), j))
        labels.append(lab)
    SCR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, P=np.vstack(P).astype(np.float32), pose=np.concatenate(pose), part=np.concatenate(part),
                        names=np.array(names), labels=np.array(labels))
    return leg_points(body, per_mm2, cache)


def skin_hits(q, P, C=2.0, nu=400, nv=300):
    """Skin grid points whose wall band (outer surface + C down to the inner surface - C) a leg point enters -> grid, mask,
    index of the hitting points."""
    from scipy.spatial import cKDTree
    G = skin_grid(q, nu, nv)
    N = grid_normals(G)
    S, NS = G.reshape(-1, 3), N.reshape(-1, 3)
    P = P[(P[:, 0] > 0) & (P[:, 2] > 180) & (P[:, 2] < 275)]
    P = np.unique(np.round(P / 0.5).astype(np.int32), axis=0) * 0.5
    dist, i = cKDTree(S).query(P, workers=4)
    sd = np.einsum("ij,ij->i", P - S[i], NS[i])
    h = (sd > -q["WALL"] - C) & (sd < C) & (dist < 6)
    m = np.zeros(len(S), bool)
    m[i[h]] = True
    return G, m.reshape(G.shape[:2]), h


def skin_signed(q, X, skin=None, tree=None):
    """Signed distance of points to the outer skin (+ inside), approximate (nearest grid vertex): -> (d, skin, tree)."""
    from scipy.spatial import cKDTree
    skin = skin if skin is not None else skin_mesh(q, nu=300, nv=260)
    tree = tree if tree is not None else cKDTree(skin.vertices)
    d = tree.query(X)[0]
    return np.where(skin.contains(X), d, -d), skin, tree


def piece_conflict(q, Xy, g, skin=None, tree=None):
    """Points of a part closer than g to the right hip piece (yaw-link frame): within g of its outer solid (a point deep in
    the piece's hollow counts too: the thigh can only get there through a wall). skin / tree: unused (old signature)."""
    return piece_solid(q, np.asarray(Xy, float)) < g


def core_conflict(q, Xt, g, skin=None, tree=None):
    """Points (torso frame) closer than g to the core's outer solid (its hollow included)."""
    return core_solid(q, np.asarray(Xt, float)) < g


POSES = [  # (label, joint deltas, view)
    ("standing, front", {}, VIEWS["front"]), ("standing, side", {}, VIEWS["side"]), ("standing, back", {}, VIEWS["back"]),
    ("standing, 3/4", {}, VIEWS["3/4"]),
    ("R hip yaw 30, 3/4", {"R_hip_yaw": 30.0}, VIEWS["3/4"]),
    ("climb step (R pitch -85 / roll -30 / yaw 30, knee 95)", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0,
                                                               "R_knee": 95.0}, VIEWS["3/4"]),
    ("deep squat (both pitch -85, knees 95)", {"R_hip_pitch": -85.0, "L_hip_pitch": -85.0, "R_knee": 95.0, "L_knee": 95.0}, VIEWS["3/4"]),
    ("legs out (roll 25 both), front", {"R_hip_roll": -25.0, "L_hip_roll": -25.0}, VIEWS["front"]),
]


def step_normals(args):
    """Field normals for saved meshes (build does this itself)."""
    save(field_normals(pv(), load_pieces()))


def step_build(args):
    pieces = build(log=lambda m: print(m, flush=True))
    save(pieces)


def step_pieces(args):
    body = load_body()
    sc = scene(body)
    pieces = load_pieces()
    ms = piece_meshes(pieces)
    new = {k: (m, LINK[k], NEWC) for k, m in ms.items()}
    crop = np.array([[x, y, z] for x in (-120, 120) for y in (-80, 80) for z in (150, 410)], float)
    sheet(body, sc, new, POSES, ART / "renders" / f"pieces{args.tag}.png", "Core + hip pieces (one skin cut at the seams), grey",
          crop=crop, ncol=3)


OWNER = (0.464, -0.464, 0.755)     # kit owner camera: front + outside (right), 49 deg above


def kit_views():
    """Design-kit views at standing: (label, view direction, crop 'body' | 'hip')."""
    return [("owner camera (front + outside, 49 deg above)", OWNER, "body"), ("front", VIEWS["front"], "body"),
            ("side (+x)", VIEWS["side"], "body"), ("back", VIEWS["back"], "body"), ("3/4", VIEWS["3/4"], "body"),
            ("3/4 back", VIEWS["3/4 back"], "body"), ("from below, front 3/4", VIEWS["below 3/4"], "hip"),
            ("R hip, front + side, part height", owner_dir((45, 0)), "hip"), ("R hip, back + side, part height", owner_dir((135, 0)), "hip")]


def step_kit(args):
    """Design-kit views of the selected body with the core and hip pieces at standing (parts in their own colours, the
    pieces light) -> ART/renders/kit-views.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from checks import core as CC
    man = selected_manifest()
    body = load_body(man)
    sc = scene(body, name=f"scene-kit-{CC.sha(man)[:12]}-r.npz")
    new = piece_items(pv(), piece_meshes(load_pieces(), 0.05, 0.1))
    crops = {"body": np.array([[x, y, z] for x in (-130, 130) for y in (-85, 85) for z in (120, 420)], float),
             "hip": np.array([[x, y, z] for x in (-20, 105) for y in (-65, 65) for z in (165, 275)], float)}
    fig, axs = plt.subplots(3, 3, figsize=(27, 30))
    for ax, (lab, w, c) in zip(axs.flat, kit_views()):
        ax.imshow(ray_image(posed_items(body, sc, new, body.standing, grey=False, arms=abs(w[0]) < 0.9), w, crops[c], 900))
        ax.axis("off")
        ax.set_title("standing, " + lab, fontsize=17)
    plt.tight_layout()
    p = ART / "renders" / f"kit-views{args.tag}.png"
    plt.savefig(p, dpi=60)
    print(p)


RIM_SECTIONS = [  # (label, piece, plane origin, plane normal, 2D axes (indices into x, y, z), crop [[u0, u1], [v0, v1]])
    ("R hip piece, section x = 70 (slot, band, arch)", "R_hip", (70, 0, 0), (1, 0, 0), (1, 2), [[-52, 50], [195, 258]]),
    ("R hip piece, section x = 45 (drum, front and back ceilings)", "R_hip", (45, 0, 0), (1, 0, 0), (1, 2), [[-52, 50], [195, 258]]),
    ("R hip piece, section y = -20 (front band, drum end)", "R_hip", (0, -20, 0), (0, 1, 0), (0, 2), [[5, 90], [195, 258]]),
    ("core, section x = 22 (front and back leg openings beside the keel)", "core", (22, 0, 0), (1, 0, 0), (1, 2), [[-52, 62], [190, 262]]),
    ("core, section y = -30 (keel, leg opening arches, seams)", "core", (0, -30, 0), (0, 1, 0), (0, 2), [[-90, 90], [190, 262]]),
    ("core, section x = 0 (neck opening, keel)", "core", (0, 0, 0), (1, 0, 0), (1, 2), [[-52, 62], [190, 395]]),
]


def step_rims(args):
    """Rim evidence: per shell the edges between neighbouring triangles sharper than 20 / 30 / 45 deg (a rounded rim of
    radius RIM spans about 14 deg per 0.3 mm triangle; a sharp edge 60-120 deg), and planar sections of the meshes (every
    wall end a round) -> ART/rims.json, ART/renders/rim-sections.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    ms = load_pieces()
    res = {k: sharp_edge_count(m) | dict(watertight=bool(m.is_watertight), triangles=len(m.faces), volume_mm3=round(float(m.volume), 1))
           for k, m in ms.items()}
    res["RIM_mm"] = pv()["RIM"]
    (ART / f"rims{args.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    fig, axs = plt.subplots(2, 3, figsize=(27, 17))
    for ax, (lab, k, o, nrm, (i, j), crop) in zip(axs.flat, RIM_SECTIONS):
        sec = trimesh.intersections.mesh_plane(ms[k], np.array(nrm, float), np.array(o, float))
        for s in sec:
            ax.plot(s[:, i], s[:, j], "-", color="#7a5a2a", lw=1.2)
        ax.set_aspect("equal"); ax.set_xlim(*crop[0]); ax.set_ylim(*crop[1]); ax.grid(alpha=0.25)
        ax.set_title(lab, fontsize=15)
    fig.suptitle(f"Wall sections of the closed shells: every wall end is a round (RIM {pv()['RIM']:g} mm by construction)", fontsize=17)
    plt.tight_layout()
    p = ART / "renders" / f"rim-sections{args.tag}.png"
    plt.savefig(p, dpi=55)
    print(p)


OWNER_VIEWS = [  # owner annotations 2026-11-25 (pelvis-shell-cheek-hip-tube): (label, R leg joints, azimuth deg from the
    # front toward +x, elevation deg); the joint values are the screenshots' captions, the rest standing
    ("1 front, 39 deg above: core slimmer in the middle", {"R_hip_yaw": -19.5, "R_hip_pitch": -85.0, "R_knee": 85.1}, 0, 39),
    ("2 front, 58 deg above: thigh front-inner top vs core", {"R_hip_yaw": 3.6, "R_hip_pitch": -85.0, "R_knee": 85.1}, 0, 58),
    ("3 front + side, 20 deg above: hole at full contraction", {"R_hip_yaw": 3.6, "R_hip_pitch": -85.0, "R_knee": 85.1}, 45, 20),
    ("4 back, 13 deg above: centre shell width", {"R_hip_yaw": 3.6, "R_hip_pitch": 45.0, "R_knee": 85.1}, 180, 13),
    ("5 back + side, part height: hole that can be closed", {"R_hip_yaw": 3.6, "R_hip_pitch": 45.0, "R_knee": 85.1}, 135, 0),
    ("6 from below, front: closed on the bottom", {"R_hip_yaw": 3.6, "R_hip_pitch": 45.0, "R_knee": 85.1}, 0, -62),
    ("7 front + side, part height, standing: no pocket", {}, 45, 0),
    ("8 front, part height: R hip yaw +40", {"R_hip_yaw": 40.0}, 0, 0),
    ("9 front, part height: R hip yaw -40", {"R_hip_yaw": -40.0}, 0, 0),
    # owner annotations 2026-11-26 (16-20), same joint values and cameras; whole pelvis in view
    ("16 front, 55 deg above: round the piece's corner down (yaw 40)", {"R_hip_yaw": 40.0}, 0, 55, "pelvis"),
    ("17 back + side, part height: simplify the core edge / piece corner", {"R_hip_yaw": 40.0}, 135, 0),
    ("18 back, 50 deg above: back of the thigh higher outside", {"R_hip_yaw": 40.0, "L_hip_pitch": 45.0, "L_hip_roll": -45.0}, 180, 50,
     "pelvis"),
    ("19 front, 46 deg above: front outside of the thigh higher", {"R_hip_yaw": 40.0, "L_hip_yaw": 1.7, "L_hip_pitch": -85.0,
                                                                  "L_hip_roll": -23.8, "L_knee": 95.0}, 0, 46, "pelvis"),
    ("20 back + side, 17 deg below: the bottom bridge rounded down", {"R_hip_yaw": 40.0, "L_hip_yaw": 1.7, "L_hip_pitch": -85.0,
                                                                     "L_hip_roll": -23.8, "L_knee": 95.0}, 135, -17, "pelvis"),
]
VIEW_LINKS = ("torso", "yaw_link", "pitch_link", "roll_link", "shin")   # links shown (no arms, head or feet: at hip pitch +45 the foot hides the hip from behind)


def owner_scene(body, man):
    from checks import core as CC
    sc = scene(body, name=f"scene-{CC.sha(man)[:12]}-s{SHELL_FACES}-r.npz")
    for n in list(sc):
        lk = body.parts[n]["owning_link"]
        if n in OLD or not (lk in VIEW_LINKS or (lk[:2] in ("R_", "L_") and lk[2:] in VIEW_LINKS)):
            sc.pop(n)
    return sc


def piece_items(q, ms):
    """{name: (mesh, link, rgb)} of the pieces in ms (core, hip pieces) in the published colours."""
    col = np.array(_new_parts(q)["R_hip"][2][:3], float) / 255
    return {k: (m, LINK.get(k, "R_yaw_link" if k.startswith("R_") else "L_yaw_link"), col) for k, m in ms.items()}


def owner_dir(w_az_el):
    az, el = w_az_el
    a, e = np.radians(az), np.radians(el)
    return (np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))


OWNER_CROP = [[x, y, z] for x in (-25, 115) for y in (-75, 75) for z in (125, 285)]
OWNER_CROPS = {"hip": OWNER_CROP, "pelvis": [[x, y, z] for x in (-115, 115) for y in (-75, 75) for z in (135, 300)]}


def step_owner(args):
    """The owner's annotated camera setups (2026-11-25: 1-9, 2026-11-26: 16-20) on the current pieces and the selected body (parts in their
    own colours, the pieces light), orthographic -> ART/renders/owner-views.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = selected_manifest()
    body = load_body(man)
    sc = owner_scene(body, man)
    keys = [k for k in ("core", "R_hip", "L_hip") if (MESH["dir"] / f"{k}.npz").exists()]
    new = piece_items(pv(), piece_meshes(load_pieces(keys), 0.05, 0.1))
    views = [v for v in OWNER_VIEWS if not args.only or v[0].split()[0] in args.only.split(",")]
    nc = 3 if len(views) <= 9 else 4
    nr = int(np.ceil(len(views) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(10 * nc, 10.5 * nr), squeeze=False)
    for ax, (lab, dq, az, el, *cr) in zip(axs.flat, views):
        q = {**body.standing, **dq}
        crop = np.array(OWNER_CROPS[cr[0] if cr else "hip"], float)
        ax.imshow(ray_image(posed_items(body, sc, new, q, grey=False, arms=False), owner_dir((az, el)), crop, 900))
        ax.axis("off")
        ax.set_title(lab + "\n(" + (", ".join(f"{k} {v:g}" for k, v in dq.items()) or "all joints 0") + ")", fontsize=17)
    for ax in list(axs.flat)[len(views):]:
        ax.axis("off")
    plt.tight_layout()
    p = ART / "renders" / f"owner-views{args.tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=60)
    print(p)


CLOSE_VIEWS = [  # (label, R leg joints, azimuth deg from the front toward +x, elevation deg): close-ups of the right hip
    ("front, part height", {}, 0, 0), ("front, from below 35 deg", {}, 0, -35), ("outboard (+x), part height", {}, 90, 0),
    ("back, part height", {}, 180, 0), ("from below", {}, 0, -89), ("front + outboard, 20 deg above", {}, 45, 20),
    ("yaw +40, front + outboard", {"R_hip_yaw": 40.0}, 45, 10), ("yaw -40, front + outboard", {"R_hip_yaw": -40.0}, 45, 10),
    ("deep flexion (pitch -85, knee 95), front 40 deg above", {"R_hip_pitch": -85.0, "R_knee": 95.0}, 15, 40),
    ("extension (pitch +45), back + outboard 16 deg above", {"R_hip_pitch": 45.0}, 135, 16),
    ("toes-in squat (pitch -85, roll -20, yaw -25, knee 95), front 30 deg above", {"R_hip_pitch": -85.0, "R_hip_roll": -20.0,
                                                                                  "R_hip_yaw": -25.0, "R_knee": 95.0}, 10, 30),
    ("back + inboard, from below 30 deg", {}, 200, -30),
]
CLOSE_CROP = [[x, y, z] for x in (-5, 100) for y in (-62, 62) for z in (175, 275)]


def step_close(args):
    """Close-ups of the right hip piece and the core round it (selected body, parts in their own colours, the pieces light)
    -> ART/renders/hip-closeups.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = selected_manifest()
    body = load_body(man)
    sc = owner_scene(body, man)
    new = piece_items(pv(), piece_meshes(load_pieces()))
    crop = np.array(CLOSE_CROP, float)
    fig, axs = plt.subplots(3, 4, figsize=(40, 31.5))
    for ax, (lab, dq, az, el) in zip(axs.flat, CLOSE_VIEWS):
        q = {**body.standing, **dq}
        ax.imshow(ray_image(posed_items(body, sc, new, q, grey=False, arms=False), owner_dir((az, el)), crop, 900))
        ax.axis("off")
        ax.set_title(lab, fontsize=19)
    plt.tight_layout()
    p = ART / "renders" / f"hip-closeups{args.tag}.png"
    plt.savefig(p, dpi=55)
    print(p)


def skin_hit_faces(q, P, nu=220, nv=200):
    """Uncut skin mesh and its faces / vertices the leg points P (right leg, yaw-link frame) cross, mirrored for the left
    leg -> (mesh, face mask, vertex mask)."""
    G, H, _ = skin_hits(q, P, nu=nu, nv=nv)
    j = (nu // 2 - np.arange(nu)) % nu                 # mirror: grid column u <-> the column at x -> -x (u -> pi - u)
    Hm = H | H[:, j]
    m = skin_mesh(q, nu=nu, nv=nv)
    hv = np.zeros(len(m.vertices), bool)
    hv[: (G.shape[0] - 2) * nu] = Hm[1:-1].ravel()
    return m, hv[m.faces].any(1), hv


def step_why(args):
    """Drawing: the uncut skin, red where the right leg (library, 151 poses) passes through the 2 mm wall (+2 mm), mirrored
    for the left; amber where the skin lies within 48 mm of the hip yaw axis between z 206 and 256 is NOT (cells 08 / 09
    limit how far the yaw-turning piece may reach there)."""
    import trimesh
    q = pv()
    body = load_body()
    sc = scene(body)
    m, fh, _ = skin_hit_faces(q, leg_points(body)[0])
    V = m.vertices
    new = {}
    for key, sel, col in (("free", ~fh, NEWC), ("hit", fh, np.array([0.86, 0.33, 0.28]))):
        sub = trimesh.Trimesh(V, m.faces[sel], process=False)
        sub.metadata["nrm"] = m.metadata["nrm"]
        new[key] = (sub, "torso", col)
    jobs = [("front", {}, VIEWS["front"]), ("side", {}, VIEWS["side"]), ("from below, front 3/4", {}, VIEWS["below 3/4"]),
            ("back", {}, VIEWS["back"])]
    crop = np.array([[x, y, z] for x in (-120, 120) for y in (-85, 85) for z in (120, 410)], float)
    sheet(body, sc, new, jobs, ART / "renders" / "why-leg-crossing.png",
          "Red: where the leg crosses the closed skin over the 151 library poses (both legs) - it must be open there", crop=crop)


def selected_manifest():
    """The declared body manifest (`body.manifest`, robot/body/complete_body.bom.yaml, through bom_config)."""
    return ROOT / BOM_CONFIG.body_manifest()


def parts_matching(body, globs):
    from fnmatch import fnmatch
    return [n for n in body.parts if any(fnmatch(n, g) for g in globs) and body.parts[n].get("mesh")]


def conflict_numbers(q, body, hv, skin):
    """Measured values the conflict drawing labels (mm, manifest frame), from the CAD of the selected body."""
    from scipy.spatial import cKDTree
    import trimesh
    jy, jp = body.joints["R_hip_yaw"]["origin_world_mm"], body.joints["R_hip_pitch"]["origin_world_mm"]
    st = body.standing

    def posed(n, qq=st, k=0):
        m = body.mesh(n)
        X = trimesh.sample.sample_surface_even(m, k, seed=1)[0] if k else m.vertices
        T = body.link_T(body.parts[n]["owning_link"], qq)
        return X @ T[:3, :3].T + T[:3, 3]
    cells = np.vstack([posed(n, k=20000) for n in parts_matching(body, q["CF_CELL_ONLY"])])
    rho = np.hypot(np.abs(cells[:, 0]) - jy[0], cells[:, 1] - jy[1])
    i = int(np.argmin(rho))
    blue = [n for n in parts_matching(body, q["CF_HIP"])]
    bp = {n: posed(n, k=6000) for n in blue}
    ct = cKDTree(np.vstack([posed(n, k=8000) for n in parts_matching(body, q["CF_CELL_ONLY"])]))
    gaps = {n: ct.query(X) for n, X in bp.items()}
    gn = min(gaps, key=lambda n: gaps[n][0].min())
    k = int(np.argmin(gaps[gn][0]))
    thigh = np.vstack([posed(n) for n in parts_matching(body, q["CF_THIGH"]) if n.startswith("R_")])
    H = skin.vertices[hv]
    front = H[(H[:, 1] < jp[1]) & (H[:, 0] > 0)]
    j = int(np.argmax(front[:, 2]))
    Hr = H[H[:, 0] > 0]
    from checks import core as CC
    deep = min(qq.get("R_hip_pitch", 0.0) for _, _, qq in CC.pose_set(body, "library"))
    return {
        "cells_to_yaw_axis_mm": float(rho[i]), "cells_point": cells[i].tolist(), "yaw_axis_xy": [jy[0], jy[1]],
        "pitch_axis_yz": [jp[1], jp[2]], "pitch_axis_x_inboard": jp[0],
        "case_to_cell_mm": float(gaps[gn][0][k]), "case_to_cell_part": gn, "case_to_cell_point": bp[gn][k].tolist(),
        "leg_front_top_z": float(front[j, 2]), "leg_front_top_point": front[j].tolist(),
        "leg_inboard_x_min": float(Hr[:, 0].min()), "leg_inboard_point": Hr[np.argmin(Hr[:, 0])].tolist(),
        "cells_half_width_x": float(np.abs(cells[:, 0]).max()),
        "thigh_top_z": float(thigh[:, 2].max()), "thigh_top_below_pitch_axis_mm": float(jp[2] - thigh[:, 2].max()),
        "thigh_top_point": thigh[np.argmax(thigh[:, 2])].tolist(), "skin_bottom_z": float(skin.vertices[:, 2].min()),
        "ghost_hip_pitch_deg": float(deep), "library_poses": 151,
    }


def step_conflict(args):
    """Owner picture: why the hip shell cannot be one closed pelvis with today's internal layout. Uncut skin ghosted, red
    where the leg crosses it over the library poses (both legs); orange the cells + cradle between the hips, blue the hip
    pitch motors and yaw-to-pitch parts, dark grey the thighs at standing, a faint right thigh at the deepest library hip
    pitch. Three views (front, side, below-front 3/4) with measured labels; numbers also to ART/conflict.json."""
    import trimesh
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from checks import core as CC
    q = pv()
    man = selected_manifest()
    body = load_body(man)
    P = leg_points(body, cache=f"legpts-{CC.sha(man)[:12]}.npz")[0]
    skin, fh, hv = skin_hit_faces(q, P)
    nums = conflict_numbers(q, body, hv, skin)
    poses = CC.pose_set(body, "library")
    nums["library_poses"] = len(poses)
    (ART / "conflict.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps({k: v for k, v in nums.items() if not isinstance(v, list)}, indent=1))
    ORANGE, BLUE, DARK = np.array([0.96, 0.56, 0.16]), np.array([0.20, 0.44, 0.86]), np.array([0.30, 0.30, 0.32])
    RED, SKIN = np.array([0.88, 0.22, 0.18]), np.array([0.80, 0.80, 0.80])
    st = body.standing
    ghost_q = {**st, "R_hip_pitch": nums["ghost_hip_pitch_deg"]}

    def item(n, qq, col):
        m = body.mesh(n)
        T = body.link_T(body.parts[n]["owning_link"], qq)
        return (trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, process=False), m.vertex_normals @ T[:3, :3].T, col)
    solid = ([item(n, st, ORANGE) for n in parts_matching(body, q["CF_CELLS"])]
             + [item(n, st, BLUE) for n in parts_matching(body, q["CF_HIP"])]
             + [item(n, st, DARK) for n in parts_matching(body, q["CF_THIGH"])])
    gthigh = [item(n, ghost_q, DARK) for n in parts_matching(body, q["CF_THIGH"]) if n.startswith("R_")]
    fcol = np.where(fh[:, None], RED, SKIN)
    skin_item = (skin, skin.metadata["nrm"], fcol)
    ghosts = [([skin_item], [np.where(fh, 0.78, 0.10)], 0.40),
              (gthigh, [np.full(len(g[0].faces), 0.30) for g in gthigh], 0.30)]
    box = lambda xs, ys, zs: np.array([[x, y, z] for x in xs for y in ys for z in zs], float)   # noqa: E731
    views = [("front", (0, -1, 0), box((-100, 100), (0, 0), (125, 300))),
             ("side (from the right)", (1, 0, 0), box((0, 0), (-128, 72), (125, 300))),
             ("from below-front", VIEWS["below 3/4"], box((-80, 95), (-55, 55), (150, 285)))]
    fig = plt.figure(figsize=(18, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.10], hspace=0.02, wspace=0.02, left=0.005, right=0.995, top=0.90, bottom=0.01)
    fig.suptitle("Red: skin the legs must pass through.  Orange + blue: what already fills the pelvis behind it.",
                 fontsize=15, color="#222", y=0.985)
    yx, yy = nums["yaw_axis_xy"]
    py, pz = nums["pitch_axis_yz"]
    lab = dict(fontsize=12.5, color="#222", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999", lw=0.8, alpha=0.92))
    arr = dict(arrowstyle="-|>", color="#222", lw=1.2, shrinkA=2, shrinkB=2)
    def note(ax, text, xy, xyt, ha="left", va="center"):
        ax.annotate(text, xy, xyt, textcoords="axes fraction", ha=ha, va=va, arrowprops=arr, annotation_clip=False, **lab)

    for k, (title, w, crop) in enumerate(views):
        img, fr = layered_image(solid, ghosts, w, crop, px=args.px)
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(img, interpolation="lanczos")
        ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
        ax.axis("off")
        ax.set_title(title, fontsize=14, color="#333")
        px_ = lambda p: to_pixel(fr, np.asarray(p, float))[0]   # noqa: E731
        for sx in (1, -1):                              # hip yaw axes
            a, b = px_([sx * yx, yy, 300]), px_([sx * yx, yy, 160])
            ax.plot([a[0], b[0]], [a[1], b[1]], ls=(0, (6, 4)), color=BLUE * 0.7, lw=1.1)
        a, b = px_([-95, py, pz]), px_([95, py, pz])    # hip pitch axis (both legs)
        ax.plot([a[0], b[0]], [a[1], b[1]], ls=(0, (2, 3)), color=BLUE * 0.7, lw=1.1)
        if k == 1:                                      # the pitch axis seen end-on
            c = px_([95, py, pz])
            ax.plot([c[0]], [c[1]], marker="o", ms=12, mfc="white", mec=BLUE * 0.6, mew=2.0, alpha=0.9)
            ax.plot([c[0]], [c[1]], marker="+", ms=12, mec=BLUE * 0.6, mew=2.0)
        if k == 0:
            c = nums["cells_point"]
            z = c[2]
            a, b = px_([abs(c[0]), yy, z]), px_([yx, yy, z])
            ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>", color="#111", lw=1.4, shrinkA=0, shrinkB=0))
            note(ax, f"cells {nums['cells_to_yaw_axis_mm']:.0f} mm from hip yaw axis", ((a[0] + b[0]) / 2, a[1]), (0.97, 0.93), "right")
            t = px_(nums["leg_inboard_point"])
            note(ax, f"leg crosses the skin {nums['leg_inboard_x_min'] - nums['cells_half_width_x']:.0f} mm beside the cells",
                 t, (0.5, 0.06), "center")
        if k == 1:
            t = px_(nums["leg_front_top_point"])
            note(ax, f"leg sweeps up to z {nums['leg_front_top_z']:.0f} in front", t, (0.03, 0.93))
            tp = nums["thigh_top_point"]
            a, b = px_([tp[0], tp[1], tp[2]]), px_([tp[0], tp[1], pz])
            ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>", color="#111", lw=1.4, shrinkA=0, shrinkB=0))
            note(ax, f"thigh top {nums['thigh_top_below_pitch_axis_mm']:.0f} mm\nbelow hip pitch axis",
                 ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (0.97, 0.40), "right")
            g = to_pixel(fr, np.mean(gthigh[0][0].vertices, 0, keepdims=True))[0]
            note(ax, f"thigh at hip pitch {nums['ghost_hip_pitch_deg']:.0f}", g, (0.03, 0.12))
        if k == 2:
            t = px_(nums["case_to_cell_point"])
            note(ax, f"hip motor {nums['case_to_cell_mm']:.1f} mm from cell", t, (0.03, 0.93))
    from matplotlib.patches import Patch
    lax = fig.add_subplot(gs[1, :]); lax.axis("off")
    hs = [Patch(fc=ORANGE, label="battery cells 08 / 09 + cradle"), Patch(fc=BLUE, label="hip pitch motors + yaw-to-pitch"),
          Patch(fc=RED, label=f"leg passes through the closed skin ({nums['library_poses']} poses)"),
          Patch(fc=DARK, label="thighs, standing"), Patch(fc=DARK, alpha=0.3, ec="#888", label=f"right thigh at hip pitch {nums['ghost_hip_pitch_deg']:.0f}"),
          Patch(fc=SKIN, alpha=0.5, ec="#888", label="closed skin (ghosted)")]
    lax.legend(handles=hs, loc="center", ncol=3, frameon=False, fontsize=12.5, handlelength=1.6)
    p = ART / "renders" / f"packaging-conflict{args.tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=args.dpi, facecolor="white")
    print(p)


# ------------------------------------------------------------------------------------------------------------ publish
PUB = ART / "publish"
GLB_FACES, GLB_FACES_POSED = 30000, 6000   # decimation cap of the unchanged body parts (neutral / posed GLBs)
SOURCES = ["robot/body/hip-shell/hip_section/pelvis_form.py", "robot/body/hip-shell/hip_section/pelvis_form.bom.yaml",
           "robot/body/leg/package_complete_leg_hip.bom.yaml",   # the leg joint ranges the sliders and design poses use
           "robot/body/leg/thigh_shell.py", "robot/body/leg/thigh_shell.bom.yaml"]   # the thigh top edge fitted under the hip shell
THIGH_REPORT = ROOT / "artifacts/robot/body/leg/roll-flip/report.json"
THIGH_EDGE_BEFORE = {"-180": 176.0, "-135": 174.2, "-90": 177.8, "-45": 184.1, "+0": 185.1, "+45": 183.4, "+90": 185.5,
                     "+135": 182.7}   # top edge z of the previous round (source 221518057, 3 harmonics; 5e86e9a5b 173.9-185.1)


def _sha256(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p):
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _new_parts(q):
    """{piece key: (part name, owning link, rgba)} from the configured names (order core, R_hip, L_hip)."""
    return {k: (n, lk, list(c)) for k, n, lk, c in zip(("core", "R_hip", "L_hip"), q["PUB_NAMES"], q["PUB_LINKS"], q["PUB_COLORS"])}


def _replaced(q, names):
    from fnmatch import fnmatch
    return {n for n in names if any(fnmatch(n, g) for g in q["PUB_REPLACED"])}


def step_package(args):
    """Published body: the selected manifest with the parts the core replaces left out and the three pieces added (closed
    mesh per piece, mesh solids like the thigh and arm shells; declared joint ranges) -> PUB/body.json; neutral full-body GLB
    (one named node per part, metres; the unchanged parts decimated above GLB_FACES), posed static GLBs (PUB_POSES)."""
    import trimesh
    q = pv()
    t0 = time.time()
    man_path = selected_manifest()
    man = json.loads(man_path.read_text())
    body = load_body(man_path)
    new = _new_parts(q)
    pieces = load_pieces(tuple(new))
    (PUB / "parts").mkdir(parents=True, exist_ok=True)
    for f in (PUB / "parts").glob("*"):
        f.unlink()
    for f in (PUB / "pelvis-shell-parts.step",):
        if f.exists():
            f.unlink()
    drop = _replaced(q, [p["name"] for p in man["parts"]])
    man["parts"] = [p for p in man["parts"] if p["name"] not in drop]
    info = {}
    disp = {}
    for k, (n, link, col) in new.items():
        m = pieces[k]
        mp = PUB / "parts" / f"{n}.npz"
        np.savez_compressed(mp, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))
        disp[n] = m
        info[n] = dict(piece=k, owning_link=link, mesh_watertight=bool(m.is_watertight), triangles=len(m.faces),
                       volume_mm3=round(float(m.volume), 1), sharp_edges=sharp_edge_count(m))
        man["parts"].append(dict(name=n, owning_link=link, role="body_shell", display_group="ape_body_shell",
                                 display_groups=["ape_body_shell"], mesh=_rel(mp), mesh_sha256=_sha256(mp), mesh_units="mm",
                                 bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(float(m.volume), 1), color=col,
                                 pelvis_form=k))
    for j in man["joints"]:                              # sliders get the ranges the body definitions declare
        if j["name"] in body.joints and body.joints[j["name"]].get("range_deg"):
            j["range_deg"] = list(body.joints[j["name"]]["range_deg"])
    man["pelvis_form"] = dict(source_manifest=_rel(man_path), source_manifest_sha256=_sha256(man_path), replaced=sorted(drop),
                              pieces=info, config={k: v for k, v in pv().items()}, built=time.strftime("%Y-%m-%d %H:%M"))
    (PUB / "body.json").write_text(json.dumps(man, indent=1))
    print("body.json", len(man["parts"]), "parts; replaced", sorted(drop), f"{time.time() - t0:.0f}s", flush=True)
    names = {v[0] for v in new.values()}

    def glb_mesh(p, qq, faces):
        n = p["name"]
        if n in names:
            d = disp[n]
            m = trimesh.Trimesh(d.vertices, d.faces, vertex_normals=d.metadata.get("nrm", d.vertex_normals), process=False)
        else:
            m = body.mesh(n).copy()
            if p.get("placement_offset_mm"):
                m.apply_translation(p["placement_offset_mm"])
            if len(m.faces) > faces:
                m = m.simplify_quadric_decimation(face_count=faces)
        if qq is not None:
            T = body.link_T(p["owning_link"], qq)
            nv = m.vertex_normals @ T[:3, :3].T
            m = trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, vertex_normals=nv, process=False)
        m.apply_scale(0.001)
        m.visual.face_colors = np.array(p.get("color") or [180, 180, 180, 255], np.uint8)
        return m
    for label, slug, dq in [(None, None, None)] + [tuple(x) for x in q["PUB_POSES"]]:
        sc = trimesh.Scene()
        qq = None if dq is None else {**body.standing, **dq}
        for p in man["parts"]:
            if not p.get("mesh") or p.get("role") in SKIP_ROLES:
                continue
            try:
                m = glb_mesh(p, qq, GLB_FACES if qq is None else GLB_FACES_POSED)
            except Exception as e:  # noqa: BLE001
                print("  skip", p["name"], e)
                continue
            sc.add_geometry(m, node_name=p["name"], geom_name=p["name"])
        f = PUB / ("assembly.glb" if slug is None else f"posed-{slug}.glb")
        f.write_bytes(trimesh.exchange.gltf.export_glb(sc, include_normals=True))
        print(f, f.stat().st_size // 1024, "kB", f"{time.time() - t0:.0f}s", flush=True)
    (PUB / "package.json").write_text(json.dumps(dict(pieces=info, glb=dict(body_faces_cap=GLB_FACES, posed_faces_cap=GLB_FACES_POSED),
                                                      seconds=round(time.time() - t0, 1)), indent=1))
    print("packaged", PUB, f"{time.time() - t0:.0f}s")


def sharp_edge_count(m, deg=(20.0, 30.0, 45.0)):
    """Mesh edges across which the surface turns by more than each threshold, measured with the exact surface normals of
    the field at the edge's two ends (a rounded rim of radius r turns by about edge length / r: RIM 1.2 at ~0.3 mm about
    14 deg; a sharp edge 60-120 deg). The angle between the two triangles' own normals is listed beside it: decimation
    leaves sliver triangles whose normals scatter on flat ground (triangle_dihedral)."""
    E = m.edges_unique
    N = m.metadata.get("nrm")
    a = np.degrees(m.face_adjacency_angles)
    out = {}
    if N is not None:
        t_ = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", N[E[:, 0]], N[E[:, 1]]), -1, 1)))
        out = {f">{d:g}deg": int((t_ > d).sum()) for d in deg} | {"max_deg": round(float(t_.max()), 1), "edges": int(len(E))}
        L = np.linalg.norm(m.vertices[E[:, 0]] - m.vertices[E[:, 1]], axis=1)
        tu = t_ > 10.0
        r_ = L[tu] / np.radians(t_[tu])                  # local bend radius along the edge: rounded rim ~ its radius, sharp ~ 0
        out |= {"bend_radius_at_turning_edges_mm": dict(p01=round(float(np.percentile(r_, 1)), 3), p10=round(float(np.percentile(r_, 10)), 3),
                                                        min=round(float(r_.min()), 3), n=int(tu.sum())),
                "edges_bend_radius_under_0p25mm": int((r_ < 0.25).sum())}
    return out | {"triangle_dihedral": {f">{d:g}deg": int((a > d).sum()) for d in deg} | {"max_deg": round(float(a.max()), 1)}}


def _m(name, value, unit, condition=None):
    out = {"name": name, "value": value, "unit": unit}
    if condition:
        out["condition"] = condition
    return out


LIMITS = ("Form study: no screws, bosses or print split for the new pieces; mesh solids (closed triangle meshes, like the thigh "
          "and arm shells), no STEP. Sized to the 151 library poses only (range-end and stress poses do not drive the form). "
          "The leg cavity under each moving piece is open below, to the front and to the back (the thigh swings there); the "
          "core's leg openings beside its keel continue it. The cap opening about each yaw axis (the yaw link's column, inside "
          "the torso) is the only other opening of the shells. Seam walls are 0.85 mm (2 lines of the 0.4 nozzle) to fit "
          "between the pitch case and the battery cells; the battery cradle is re-cut under them (step cradle). The "
          "yaw-to-pitch bracket plate and the pitch case end pass the piece's walls at the slot's inboard end through "
          "round-ended cut-outs (static fit, 0.3 mm). At hip yaw +-40 the piece stands out of the body outline (forced: the "
          "skin is not round about the hip yaw axis: 22 mm from it at the side, 27-30 in front, 35 behind, while the seam "
          "must stay at 46.85 for the pitch case, whose own inboard corner comes 2-4 mm out of the skin at yaw +40; only a "
          "bulge of the body could hide it). What swings out is rounded instead: the seam-end edges LIP, the drum's inboard "
          "corners R_DC. The hip piece's skin is a band of 12 mm in front (z 238.7..250.5) over the drum set back 21 mm behind it "
          "(forced: the thigh at the deep flexions lies in front of the drum up to 18.6 mm above the pitch axis, z 237.6, and "
          "the pitch case top at z 249 puts the seam cap at 250.5). The core's keel between the legs reaches down to z 206 "
          "(forced: battery cells 08 / 09 at |x| 10.8, z 209..250, their fin at z 206.4) while the cavity edge beside it "
          "is at z 238.7 / 223.5: the leg openings rise from the keel to it in a quarter ellipse. Clearances are coarse point "
          "samples (about 0.7 mm apart), not exact B-rep.")


CRADLE = "combined__stage2_lower_pelvis_battery_cradle"   # tool setting: the carrier whose later re-cut this step sizes
YOKE_X = (60.5, 71.0)   # measured: the pitch-to-roll yoke's x extent near the pitch axis (r < 20, library), for the report
CRADLE_GAP = 0.3   # tool setting: static gap the re-cut cradle keeps from the core's seam wall


def step_cradle(args):
    """Battery cradle material in the way (0.5 mm grid in the cradle): in the seam wall stack of either hip (the piece's
    and the core's seam walls, Rev(p_i)..Rev(c_o)) grown by the static gap CRADLE_GAP (surfaces of revolution about the
    yaw axes, so this holds at any yaw; the yaw link's column inside the cap opening left out) -> ART/cradle.json."""
    q, h = pv(), 0.5
    body = load_body(selected_manifest())
    m = body.mesh(CRADLE)
    lo, hi = m.bounds
    G = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i], h) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    G = G[m.contains(G)]
    off = seam_offsets(q)
    lim = off["c_o"] + CRADLE_GAP
    hit = np.zeros(len(G), bool)
    for sd in (1, -1):                                 # the seam wall band (not the yaw link's column above the cap)
        rho = yaw_rho(q, G, sd)
        d = seam_sd(q, rho, G[:, 2])
        hit |= (d < lim) & (d > off["p_i"] - CRADLE_GAP) & (rho > q["R_HOLE"] + lim)
    P = G[hit]
    res = {"part": CRADLE, "volume_mm3": round(float(m.volume), 0), "grid_mm": h, "gap_mm": CRADLE_GAP,
           "lost": dict(volume_mm3=round(len(P) * h ** 3, 0))}
    if len(P):
        dep = np.zeros(len(P))
        for sd in (1, -1):
            dep = np.maximum(dep, lim - seam_sd(q, yaw_rho(q, P, sd), P[:, 2]))
        res["lost"].update(abs_x=[round(float(np.abs(P[:, 0]).min()), 1), round(float(np.abs(P[:, 0]).max()), 1)],
                           y=[round(float(P[:, 1].min()), 1), round(float(P[:, 1].max()), 1)],
                           z=[round(float(P[:, 2].min()), 1), round(float(P[:, 2].max()), 1)],
                           max_depth_mm=round(float(dep.max()), 2))
    (ART / "cradle.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def step_record(args):
    """PUB/report.json + PUB/publication.json (publish with infra/dashboard/results_hub.py publish)."""
    q = pv()
    new = _new_parts(q)
    off = seam_offsets(q)
    pk = json.loads((PUB / "package.json").read_text())
    cl = json.loads((ART / "clearance.json").read_text())
    cr = json.loads((ART / "cradle.json").read_text())
    te = json.loads(THIGH_REPORT.read_text())["thigh_shell_build"]["edges"]
    form = dict(slot_x0=q["X_S0"], yoke_x=YOKE_X, slot_width_to_yoke_end_mm=round(YOKE_X[1] - q["X_S0"], 2),
                seam_walls_mm=dict(gap=q["G"], wall=q["WS"], piece=[q["S_R"] + off["p_i"], q["S_R"] + off["p_o"]],
                                   core=[q["S_R"] + off["c_i"], q["S_R"] + off["c_o"]]),
                drum_mm=dict(inner=round(q["R_DO"] - q["WL"], 2), outer=q["R_DO"], pitch_case_corners=13.31, roll_case=15.67,
                             gap_inside=round(q["R_DO"] - q["WL"] - 13.31, 2), gap_outside=round(15.67 - q["R_DO"], 2)))
    report = dict(title=q["PUB_TITLE"], config=q, form=form, package=pk, clearance=cl, cradle=cr, source=SOURCES,
                  thigh_top_edge=dict(before_z=THIGH_EDGE_BEFORE, after_z=te["top_edge_z"], range_z=te["top_edge_range_z"],
                                      shape=te["top_edge_shape"], hip_shell_clearance=te["hip_shell_clearance"]))
    (PUB / "report.json").write_text(json.dumps(report, indent=1))
    ref = {"label": "Native report (configured values, pieces, coarse clearances, cradle re-cut, thigh top edge)", "path": _rel(PUB / "report.json")}
    rows_c = []
    for key, lab in (("hip_vs_leg", "Hip piece to the right leg"), ("core_vs_leg", "Core to the right leg")):
        for g, (d, pose, part) in sorted(cl[key].items(), key=lambda kv: kv[1][0]):
            rows_c.append(_m(f"{lab}: {g}", round(d, 2), "mm", f"min over {cl['design_poses']} library poses at {pose} ({part})"))
    for key, lab in (("hip_turning_vs_fixed_internals", "Hip piece turning over the yaw range to"),
                     ("core_vs_yaw_link_parts_turning", "Core to yaw-link part turning over the yaw range:")):
        for n, (d, a) in list(cl[key].items())[:4]:
            rows_c.append(_m(f"{lab} {n}", round(d, 2), "mm", f"at yaw {a:g}"))
    rows_p = [_m(f"{n}: mesh volume", v["volume_mm3"], "mm3", f"closed {v['mesh_watertight']}, {v['triangles']} triangles, link "
                 f"{v['owning_link']}") for n, v in pk["pieces"].items()]
    rows_p += [_m("Connector slot: inboard side / yoke", [q["X_S0"], YOKE_X[0], YOKE_X[1]], "mm (x)", "the slot runs from x "
                  f"{q['X_S0']:g} out through the skin; the yoke spans x {YOKE_X[0]:g}..{YOKE_X[1]:g} ({YOKE_X[1] - YOKE_X[0]:.1f} mm), the "
                  "yaw-to-pitch bracket arms hang down at x 54..60 and the roll case comes to 15.1 mm from the pitch axis at x 56..59"),
               _m("Drum wall (inner / outer radius about the pitch axis)", [form["drum_mm"]["inner"], q["R_DO"]], "mm",
                  f"pitch case corners 13.31, roll servo case 15.67 (library, inboard of the slot): gaps {form['drum_mm']['gap_inside']} / "
                  f"{form['drum_mm']['gap_outside']}"),
               _m("Seam walls (piece / gap / core)", [q["WS"], q["G"], q["WS"]], "mm",
                  f"radii about the yaw axis {form['seam_walls_mm']['piece']} / {form['seam_walls_mm']['core']}; yaw-link parts reach 45.4, cells 48.3")]
    aft = te["top_edge_z"]
    req = te["top_required_z"]
    rows_f = [_m(f"Thigh top edge at {k} deg (0 outboard, -90 front, +90 back, 180 inboard)", aft[k], "mm (z)",
                 f"was {v:g}; the free space allows {req.get(k)} (hip shell, yellow / green connector sweeps); the calm edge "
                 "with its curvature, slope and peak / dip caps holds it under that") for k, v in THIGH_EDGE_BEFORE.items() if k in aft]
    rows_f += [_m("Thigh top edge range", te["top_edge_range_z"], "mm (z)", ("spline through " + str(len(te["top_edge_spline"]["knots_deg"])) + " values" if te.get("top_edge_spline") else
                                                                  f"{te.get('harmonics')} harmonics") + "; peak / dip caps "
                  f"{te['top_edge_limits']['peak_above_mean_mm']} / {te['top_edge_limits']['dip_below_mean_mm']} mm"),
               _m("Battery cradle material in the seam walls (to re-cut)", cr["lost"]["volume_mm3"], "mm3",
                  f"of {cr['volume_mm3']:g}; |x| {cr['lost'].get('abs_x')}, z {cr['lost'].get('z')}, at most {cr['lost'].get('max_depth_mm')} mm deep")]
    rend = [ART / "renders" / "owner-views.png", ART / "renders" / "kit-views.png", ART / "renders" / "hip-closeups.png",
            ART / "renders" / "rim-sections.png"]
    rm = json.loads((ART / "rims.json").read_text())
    rows_p += [_m(f"{k}: local bend radius along the mesh edges where the surface turns (p01 / p10)",
                  [v["bend_radius_at_turning_edges_mm"]["p01"], v["bend_radius_at_turning_edges_mm"]["p10"]], "mm",
                  f"{v['edges_bend_radius_under_0p25mm']} of {v['edges']} edges bend tighter than 0.25 mm (surface normals of the field "
                  f"at both ends of each edge); every convex edge rounded RIM {q['RIM']:g} mm, the leg openings RIM_OPEN "
                  f"{q['RIM_OPEN']:g} mm, cuts through one wall BULL x the wall, by the rounded booleans of the fields")
               for k, v in rm.items() if isinstance(v, dict) and k != "L_hip"]
    rows_c += [_m(f"Hip piece skin out of the body outline at yaw {a}", [v["max_mm"], v["p95_mm"]], "mm (max, p95)",
                  f"share of its outer skin more than 1 mm out: {v['area_share_proud_over_1mm']}")
               for a, v in cl.get("piece_skin_proud_of_body_outline_at_yaw", {}).items() if a in ("-40", "-20", "+20", "+40")]
    posed = [(lab, PUB / f"posed-{slug}.glb") for lab, slug, _ in q["PUB_POSES"]]
    data = [PUB / "report.json", PUB / "body.json", ART / "clearance.json", ART / "cradle.json", ART / "rims.json"] + \
        [PUB / "parts" / f"{n}.npz" for n, _, _ in new.values()]
    slug = lambda f: _rel(f).replace("/", "-").replace(".", "-").replace("_", "-").lower()  # noqa: E731
    sid, title = q["PUB_STUDY_ID"], q["PUB_TITLE"]
    assets = ([{"id": "neutral", "title": "Complete body with the pelvis shell core and hip pieces (neutral)", "kind": "model",
                "path": _rel(PUB / "assembly.glb")}]
              + [{"id": slug(f), "title": lab, "kind": "model", "path": _rel(f)} for lab, f in posed]
              + [{"id": slug(f), "title": f.stem.replace("-", " "), "kind": "image", "path": _rel(f)} for f in rend if f.exists()]
              + [{"id": slug(f), "title": f.name, "kind": "data", "path": _rel(f)} for f in data])
    one = ("One closed calm skin for torso and pelvis (closed-form), cut along seams of revolution about each hip yaw "
           "axis into a fixed core and two yaw-turning pieces; each shell closes in itself with its own seam wall (0.85 mm, a "
           "0.45 mm hairline between), so at any yaw nothing inside shows. Every rim is rounded by construction (each shell "
           "is one signed distance field with rounded booleans). The core's leg openings rise from its keel in one curve "
           "into the hip piece's cavity edge. Each moving piece closes under its pitch motor with "
           f"a drum about the pitch axis (radius {q['R_DO']:g}); its only opening is the connector slot for the yellow "
           f"pitch-to-roll yoke (an arch about the pitch axis from x {q['X_S0']:g} out). The thigh swings in the "
           "cavity under the piece (front and back ceilings sized to the 151 library poses). The thigh shells' top edge is "
           "fitted under both: one calm spline, higher at the back and the front outside, low inboard under the keel. What "
           "swings out of the body outline at hip yaw +-40 (forced by the pitch case) is rounded: the band's seam ends and the "
           "drum's inboard corners; the core's bridge between the legs is one rounded U.")
    ev = [
        dict(id="pieces", title="Pieces and configured form", kind="measurement",
             observation="Every surface is closed-form; all values come from pelvis_form.bom.yaml (config). The core replaces today's "
                         "centre front / back shells on the torso link; the hip pieces ride on the yaw links (left = mirror).",
             measurements=rows_p, conditions={"config": "robot/body/hip-shell/hip_section/pelvis_form.bom.yaml", "glb": pk["glb"]},
             limitations=LIMITS, source_refs=[ref]),
        dict(id="clearance", title="Coarse clearances (library poses, yaw sweep)", kind="analysis",
             observation="Point samples about 0.7 mm apart. Right side measured; the left mirrors.",
             measurements=rows_c, conditions={"poses": f"{cl['design_poses']} library poses; yaw over its declared range in 5 deg steps",
                                              "method": "pelvis_form.py clear (cKDTree on surface samples)",
                                              "body": _rel(selected_manifest()) + " (the selected body)"},
             limitations="Coarse screening, not the shared checks (run.py) or exact B-rep distances.", source_refs=[ref]),
        dict(id="fit", title="Thigh top edge and battery cradle (what the closed shells cost)", kind="analysis",
             observation="The thigh top edge is fitted under the hip shell (thigh_shell.py hip_clear_req, HIP_CLEAR, library poses). "
                         "The cradle loses the material in the seam walls (its later re-cut).",
             measurements=rows_f, conditions={"poses": f"{cl['design_poses']} library poses", "thigh": _rel(THIGH_REPORT)},
             limitations=LIMITS, source_refs=[ref],
             image_groups=[{"title": "Owner's camera setups (2026-11-25: 1-9, 2026-11-26: 16-20)", "images": [
                 {"path": _rel(rend[0]), "caption": "The owner's annotated views with the same joint values (1-9 of 2026-11-25, 16-20 of "
                                                    "2026-11-26: seam-end lip at yaw 40, back corner, thigh back / front outside, bottom "
                                                    "bridge), plus standing front + side and hip yaw +40 / -40 at part height"}]}]),
    ]
    rec = {
        "id": sid, "study_id": sid, "title": title, "source": SOURCES,
        "dashboard": "design", "workspace": "Body", "robot_sections": list(q["PUB_SECTIONS"]),
        "observation": one, "measurements": "; ".join(f"{x['name']}: {x['value']} {x['unit']}" for x in rows_c[:4]),
        "limitations": LIMITS, "assets": assets, "clips": [],
        "design": {
            "id": sid, "title": title, "summary": one, "visual_kind": "native_CAD_assembly",
            "maturity": "Look-step form study: closed B-rep shells with coarse clearances; no mounts, no print test.",
            "image_path": _rel(rend[0]),
            "cad": {
                "model_units": "m",
                "views": [{"label": "Complete body with core and hip pieces (neutral; sliders move hip and knee joints)",
                           "model_path": _rel(PUB / "assembly.glb")}] + [{"label": lab, "model_path": _rel(f)} for lab, f in posed],
                "parts_path": _rel(PUB / "body.json"), "report_path": _rel(PUB / "report.json"),
                "show_shells": True, "motion_controls": list(q["PUB_MOTION"]),
                "motion_note": "Slider ranges are the declared joint ranges (inspection commands, not qualified travel); the form was sized "
                               "on the 151 library poses, which go to hip pitch -85 / +45 (see the static climb-step / deep-squat views). Parts: "
                               + ", ".join(f"{n} ({lk})" for n, lk, _ in new.values()) + ".",
                "scope": "The selected body with today's centre shells (and their screws) replaced by the core and the two hip pieces added.",
            },
            "source_refs": [ref],
            "evidence": ev,
        },
    }
    (PUB / "publication.json").write_text(json.dumps(rec, indent=1))
    print(PUB / "publication.json")


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["uncut", "inside", "build", "pieces", "clear", "kit", "owner", "close", "rims", "normals", "cradle", "why",
                                     "conflict", "package", "record", "hip-pieces", "pelvis-core", "pelvis-core-body"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="owner: comma-separated view numbers (default: all)")
    ap.add_argument("--px", type=int, default=1100, help="conflict: ray grid size per panel (longest side)")
    ap.add_argument("--dpi", type=int, default=200, help="conflict: saved dpi (18 x 7.4 in)")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a what-if variant (own B-rep folder, see --tag)")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        try:
            P[k] = float(v)
        except ValueError:
            P[k] = v
    if a.set or a.tag:
        MESH["dir"] = SCR / f"mesh{a.tag}"
    t = time.time()
    {"uncut": step_uncut, "inside": step_inside, "build": step_build, "pieces": step_pieces, "clear": step_clear, "kit": step_kit, "owner": step_owner, "close": step_close, "rims": step_rims, "normals": step_normals, "cradle": step_cradle, "why": step_why,
     "conflict": step_conflict, "package": step_package, "record": step_record, "hip-pieces": step_hip_pieces,
     "pelvis-core": step_pelvis_core, "pelvis-core-body": step_pelvis_core_body}[a.step](a)
    print(f"{time.time() - t:.0f}s")



if __name__ == "__main__":
    cli()
