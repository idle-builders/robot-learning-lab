"""Core + hip shell form, started over (Idle T-5hh75w, look step): ONE closed calm outer surface for torso and pelvis, then cut
into the fixed core and the two hip-yaw pieces along seam surfaces of revolution about the hip yaw axes.

Frame: +X right, -Y front, +Z up, mm (manifest). Every surface is closed-form; the B-rep skin is ONE bicubic B-spline surface
(periodic around, poles at top and bottom) interpolating exact sections of it (within 0.04 mm of the closed form).

  skin     plan section at height z: superellipse |x / A|^n + |(y - Yc) / B|^n = 1 (symmetric in x and about Yc).
           A, B, Yc: each one natural cubic spline in z through a few control values (S_Z; A_V, B_V, Y_V), times an end
           factor at the top and one at the bottom: e(t) = (1 - t^p)^(1/p), t from 0 where the rounding starts to 1 at the
           pole, so the sides roll over smoothly into the top (Z_TOP) and under into the seat (Z_BOT). n is a smootherstep
           blend between the chest and the seat. Rows are spaced along the meridian arc length.
  openings neck (circle about z), shoulders (ellipse about x); per leg ONE leg opening in the moving piece's cheek: in the
           pitch joint's own coordinates a rounded rectangle, angle about the hip pitch axis O_TB (back) through the
           bottom to O_TF (front) by x O_X0..O_X1, inside the seam (where the leg needs it, the seam is its inboard
           border); sized by step need (where the right leg crosses the closed skin over the 151 library poses).
  tube     per leg, on the yaw link, the moving piece's inner hip tube: superellipse sections about the pitch axis along
           x (|dy / A|^T_N + |dz / B|^T_N = 1, B = T_BU above / T_BL below), hugging the pitch motor case; above the
           case the half width flares by T_AF (T_F0..T_F1) so the tube rolls out into the cheek's roof (the gap between
           tube and cheek is the leg's path, closed above); inboard end on the cylinder rho = T_RE about the yaw axis
           (end wall T_WE), outboard end on the cheek's side wall. One slot: the sector SL_TB..SL_TF through the bottom
           from x = SL_X0 outward (the pitch output and the yellow pitch-to-roll connector), corners rounded SL_R; a
           roof hole rho <= T_RT about the yaw axis above T_ZT for the yaw-to-pitch part.
  seam     per leg a surface of revolution about the hip yaw axis: rho(z) = (S_R + S_F s(z)) g(z), s a smootherstep
           flare under the battery cells, g the design-kit dome from S_D0 to S_DT (constant gap G when the hip turns):
           hip piece = cheek + tube inside it, core = the skin outside both.
  wall     inner skin = outer skin offset by WALL along the surface normal (grid points offset, same interpolation);
           wall edges of the hip openings and seams rounded RIM (full bull-nose on the 2 mm wall).
  values   every configured value is in pelvis_form.bom.yaml (config:), read through bom_config.

Steps (run from the worktree root under memguard; scratch in .cache/work/pelvis-form, renders in ART/renders):
  need | build | contact | why | pieces | uncut | inside | clear | conflict | package | record   [--set NAME=VALUE --tag=-name for a what-if variant]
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
BASE = ROOT / "artifacts/robot/body/hip-shell/hip-section/base-body.json"
SCR = ROOT / ".cache/work/pelvis-form"
sys.path.insert(0, str(ROOT / "robot/body"))

# ------------------------------------------------------------------------------------------------------------ parameters
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("pelvis-form")   # configured values: robot/body/hip-shell/hip_section/pelvis_form.bom.yaml config:
P = {k: BOM_CONFIG.unfrozen(v) if isinstance(v, tuple) else v for k, v in dict(CFG).items()}   # --set what-ifs edit this copy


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


def load_body(path=BASE):
    from checks import core
    return core.load_body(Path(path))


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
def scene(body, faces=7000, cache=True):
    """Decimated display meshes of every visible part except the old centre shells (cached in the scratch folder)."""
    import trimesh
    from checks import bodylib as BL
    SCR.mkdir(parents=True, exist_ok=True)
    f = SCR / "scene.npz"
    if cache and f.exists():
        d = np.load(f, allow_pickle=True)
        return {n: trimesh.Trimesh(d[n + "/v"], d[n + "/f"], process=False) for n in d["names"]}
    out = {}
    for n, p in body.parts.items():
        if n in OLD or p.get("role") in SKIP_ROLES or not p.get("mesh") or BL.is_fastener(n, p):
            continue
        try:
            m = body.mesh(n)
        except Exception:  # noqa: BLE001
            continue
        if len(m.faces) > faces:
            m = m.simplify_quadric_decimation(face_count=faces)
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
def _box(x0, x1, y0, y1, z0, z1):
    bd = _bd()
    return bd.Solid.make_box(x1 - x0, y1 - y0, z1 - z0, bd.Plane(origin=(x0, y0, z0)))


def seam_rho(q, z, dr=0.0):
    """Seam profile: radius about the hip yaw axis at height z, grown by dr (radius and dome top); 0 above the dome."""
    from design_kit.shell import dome
    z = np.asarray(z, float)
    flare = q["S_F"] * smootherstep((q["S_F1"] - z) / (q["S_F1"] - q["S_F0"]))
    return (q["S_R"] + dr + flare) * dome((z - q["S_D0"]) / (q["S_DT"] + dr - q["S_D0"]), q["S_DP"])


def revolved(q, side, dr=0.0, z_lo=140.0, n=120):
    """Solid of revolution about the hip yaw axis bounded by the seam profile grown by dr, from z_lo up to the dome top."""
    bd = _bd()
    zt = q["S_DT"] + dr
    psi = np.linspace(0, np.pi / 2, n)
    z = np.r_[np.linspace(z_lo, q["S_D0"], 40)[:-1], q["S_D0"] + (zt - q["S_D0"]) * np.sin(psi)]
    rho = seam_rho(q, z, dr)
    pts = [bd.Vector(float(r_), 0, float(z_)) for r_, z_ in zip(rho, z)]
    pts[-1] = bd.Vector(0, 0, zt)
    crv = bd.Edge.make_spline(pts)
    face = bd.Face(bd.Wire([crv, bd.Edge.make_line(pts[-1], bd.Vector(0, 0, z_lo)), bd.Edge.make_line(bd.Vector(0, 0, z_lo), pts[0])]))
    sol = bd.Solid.revolve(face, 360, bd.Axis((0, 0, 0), (0, 0, 1)))
    return sol.translate((side * q["X_YAW"], q["Y_YAW"], 0))


def sector_tool(q, th_f, th_b, x0, x1, rf, clip=None):
    """Solid: the sector about the hip pitch axis from th_f (front, degrees from the top) through the bottom to th_b
    (back), between the planes x = x0 and x = x1, optionally intersected with `clip`; every edge inside the skin's range
    (the outline the tool leaves) rounded rf. In the joint's own coordinates (angle, x) it is one rounded rectangle."""
    bd = _bd()
    yc, zc = q["Y_P"], q["Z_P"]

    def P(th, r):
        return (yc - r * np.sin(np.radians(th)), zc + r * np.cos(np.radians(th)))
    th = np.linspace(th_f, 360 + th_b, 60)
    with bd.BuildSketch() as sk:                        # local (u, v) = world (y, z)
        bd.Polygon(*([(yc, zc)] + [P(t, 140) for t in th]), align=None)
    face = sk.sketch.faces()[0].moved(bd.Plane.YZ.location).translate((x0, 0, 0))
    tool = bd.Solid.extrude(face, bd.Vector(x1 - x0, 0, 0))
    if clip is not None:
        tool = max(boolean("common", tool, [clip]).solids(), key=lambda s_: s_.volume)
    edges = [e for e in tool.edges() if e.length > 1.0 and np.hypot(e.center().Y - yc, e.center().Z - zc) < 100
             and abs(e.center().X - (x1 if x1 > 150 else 1e9)) > 1e-3]
    tool, n = fillet_greedy(tool, edges, rf)
    print(f"  sector tool: {n} of {len(edges)} edges rounded")
    return tool


def opening_tool(q, side=+1):
    """Leg opening in the right cheek: sector O_TF..O_TB about the pitch axis, x O_X0..O_X1, inside the seam (shrunk O_W)."""
    t = sector_tool(q, q["O_TF"], q["O_TB"], q["O_X0"], q["O_X1"], q["O_RF"], clip=revolved(q, +1, -q["O_W"]))
    return t if side > 0 else t.mirror(_bd().Plane.YZ)


def tube_grid(q, off=0.0, x0=4.0, x1=100.0, nx=49, nt=96):
    """Hip tube side surface (nx rows of constant x, nt points round the pitch axis), offset inward by `off`:
    |dy / A|^n + |dz / B|^n = 1, B = T_BU above the axis and T_BL below; A grows from T_A0 to T_A1 above T_DZ0..T_DZ1
    and outboard of T_X0..T_X1 (smootherstep in both)."""
    xs = np.linspace(x0, x1, nx)
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    c, s_ = np.cos(t), np.sin(t)
    e = 2.0 / q["T_N"]
    G = np.empty((nx, nt, 3))
    for i, x in enumerate(xs):
        B = np.where(c > 0, q["T_BU"], q["T_BL"]) - off
        dz = B * np.sign(c) * np.abs(c) ** e
        w = smootherstep((x - q["T_X0"]) / (q["T_X1"] - q["T_X0"])) * smootherstep((dz - q["T_DZ0"]) / (q["T_DZ1"] - q["T_DZ0"]))
        A = q["T_A0"] + (q["T_A1"] - q["T_A0"]) * w + q["T_AF"] * smootherstep((dz - q["T_F0"]) / (q["T_F1"] - q["T_F0"])) - off
        G[i, :, 0], G[i, :, 1], G[i, :, 2] = x, q["Y_P"] - A * np.sign(s_) * np.abs(s_) ** e, q["Z_P"] + dz
    return G


def yaw_cylinder(q, r, z0=150.0, z1=320.0, side=+1):
    bd = _bd()
    return bd.Solid.make_cylinder(r, z1 - z0, bd.Plane(origin=(side * q["X_YAW"], q["Y_YAW"], z0)))


def tube_shell(q, inner_skin, log=print):
    """Right hip tube as a 2 mm shell: outer tube inside the inner skin and inside rho <= T_RE about the yaw axis, minus
    the inner tube (inside rho <= T_RE - T_WE: the inboard end wall), minus the roof hole and the connector slot."""
    to = grid_solid(tube_grid(q), axis=0)
    ti = grid_solid(tube_grid(q, q["WALL"], x0=2.0, x1=110.0), axis=0)
    a = max(boolean("common", to, [yaw_cylinder(q, q["T_RE"])]).solids(), key=lambda s_: s_.volume)
    a = max(boolean("common", a, [inner_skin]).solids(), key=lambda s_: s_.volume)   # one tool per common (several = their union)
    b = boolean("common", ti, [yaw_cylinder(q, q["T_RE"] - q["T_WE"])])
    b = max(b.solids(), key=lambda s_: s_.volume)
    roof = yaw_cylinder(q, q["T_RT"], q["T_ZT"], 330.0)
    slot = sector_tool(q, q["SL_TF"], q["SL_TB"], q["SL_X0"], 200.0, q["SL_R"])
    sh = boolean("cut", a, [b, roof, slot])
    sh = max(sh.solids(), key=lambda s_: s_.volume)
    log(f"  tube shell valid {sh.is_valid} {sh.volume / 1000:.1f} cm3")
    return sh


def fillet_greedy(shape, edges, r):
    """Fillet as many of the edges as OpenCascade takes (all at once first, then one by one) -> (shape, count)."""
    bd = _bd()
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet

    def tryf(es):
        mk = BRepFilletAPI_MakeFillet(shape.wrapped)
        for e in es:
            mk.Add(float(r), e.wrapped)
        try:
            mk.Build()
        except Exception:  # noqa: BLE001
            return None
        if not mk.IsDone():
            return None
        out = bd.Solid(mk.Shape())
        return out if out.is_valid else None
    tryf_inproc = tryf

    def tryf(es):                                       # in a forked child: an OCC fillet that segfaults costs that try only
        import os
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".brep")
        os.close(fd)
        try:
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    r = tryf_inproc(es)
                    if r is not None:
                        bd.export_brep(r, path)
                        code = 0
                finally:
                    os._exit(code)
            _, st = os.waitpid(pid, 0)
            if os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0:
                return bd.Solid(bd.import_brep(path).wrapped)
            if os.WIFSIGNALED(st):
                print(f"  fillet try on {len(es)} edge(s) crashed (signal {os.WTERMSIG(st)}): skipped", flush=True)
            return None
        finally:
            os.unlink(path)
    out = tryf(edges)
    if out is not None:
        return out, len(edges)
    ok = []

    def add(chunk):                                     # binary split: keep every chunk OpenCascade takes with the rest
        if not chunk:
            return
        if tryf(ok + chunk) is not None:
            ok.extend(chunk)
        elif len(chunk) > 1:
            add(chunk[: len(chunk) // 2])
            add(chunk[len(chunk) // 2:])
    for i in range(0, len(edges), 16):
        add(list(edges[i:i + 16]))
    return (tryf(ok) if ok else shape), len(ok)


def _on_rev(q, c, dr):
    return abs(np.hypot(c.X - q["X_YAW"], c.Y - q["Y_YAW"]) - float(seam_rho(q, c.Z, dr))) < 0.05


def neck_tool(q):
    bd = _bd()
    return bd.Solid.make_cylinder(q["R_NECK"], 80, bd.Plane(origin=(0, q["Y_NECK"], 360)))


def shoulder_tool(q, side=+1):
    """Elliptic cylinder along x (half axes SH_A in y, SH_B in z) through the side wall."""
    bd = _bd()
    c = bd.Solid.make_cylinder(q["SH_A"], 70.0, bd.Plane(origin=(55.0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)))
    c = bd.scale(c, (1.0, 1.0, q["SH_B"] / q["SH_A"]))
    c = c.translate((0, q["SH_Y"], q["SH_Z"]))
    return c if side > 0 else c.mirror(bd.Plane.YZ)


def round_rims(shape, r, z_max=290.0):
    """Round the wall edges the hip openings and seams left (outer and inner): edges of the hollow skin below z_max that
    are not a B-spline surface's own closure seam or poles (the neck and shoulder openings belong to the torso step)."""
    bd = _bd()
    from OCP.BRep import BRep_Tool
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, m)
    es = []
    for e in shape.edges():
        if BRep_Tool.Degenerated_s(e.wrapped):
            continue
        fs = [f for f in m.FindFromKey(e.wrapped)]
        if len(fs) != 2 or fs[0].IsSame(fs[1]):
            continue
        if e.center().Z < z_max:
            es.append(e)
    out, n = fillet_greedy(shape, es, r)
    return out, f"{n} of {len(es)}"


def build(q=None, log=print, rims=True):
    """-> dict of solids: 'skin' (outer, uncut), 'core', 'R_hip', 'L_hip' (2 mm shells with every opening; each hip piece
    = its cheek (the skin inside the seam, minus the leg opening) + its inner tube)."""
    bd = _bd()
    q = q or pv()
    t = time.time()
    S = skin_solid(q)
    Si = skin_solid(q, q["WALL"])
    H = boolean("cut", S, [Si])
    log(f"  hollow skin {time.time() - t:.0f}s")
    tools = [neck_tool(q), shoulder_tool(q, +1), shoulder_tool(q, -1), opening_tool(q, +1), opening_tool(q, -1)]
    log(f"  tools {time.time() - t:.0f}s")
    Ho = boolean("cut", H, tools)
    Ho = max(Ho.solids(), key=lambda s_: s_.volume)
    log(f"  openings {time.time() - t:.0f}s ({len(Ho.edges())} edges)")
    tube = tube_shell(q, Si, log)
    log(f"  tube {time.time() - t:.0f}s")
    out = {"skin": S}
    cheek = boolean("common", Ho, [revolved(q, +1, -q["G"] / 2)])
    rh = boolean("fuse", max(cheek.solids(), key=lambda s__: s__.volume), [tube])
    out["R_hip"] = boolean("common", rh, [revolved(q, +1, -q["G"] / 2)])
    out["core"] = boolean("cut", Ho, [revolved(q, +1, q["G"] / 2), revolved(q, -1, q["G"] / 2)])
    if rims:
        for k in ("R_hip",):          # the core's seam edges stay sharp hairlines (its fillet pass ran > 20 min, 2026-11-24)
            sol = max(out[k].solids(), key=lambda s_: s_.volume)
            print(f"  {k}: rounding rims ...", flush=True)
            out[k], n = round_rims(sol, q["RIM"])
            log(f"  {k}: {n} rim edges rounded {time.time() - t:.0f}s")
    out["L_hip"] = max(out["R_hip"].solids(), key=lambda s_: s_.volume).mirror(bd.Plane.YZ)   # the left piece is the mirror
    log(f"  pieces {time.time() - t:.0f}s " + " ".join(f"{k} {len(v.solids())} solid(s) {v.volume / 1000:.0f} cm3" for k, v in out.items()))
    return out


BREP = {"dir": SCR / "brep"}


def save(pieces):
    bd = _bd()
    BREP["dir"].mkdir(parents=True, exist_ok=True)
    for k, v in pieces.items():
        bd.export_brep(v, str(BREP["dir"] / f"{k}.brep"))


def load_pieces(names=("core", "R_hip", "L_hip")):
    bd = _bd()
    return {k: bd.import_brep(str(BREP["dir"] / f"{k}.brep")) for k in names}


LINK = {"core": "torso", "R_hip": "R_yaw_link", "L_hip": "L_yaw_link", "skin": "torso"}


def piece_meshes(pieces, lin=0.05, ang=0.1):
    return {k: display_mesh(v, lin, ang) for k, v in pieces.items()}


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


def step_clear(args):
    """Coarse clearances (point samples about 1 mm apart, so a value under about 1 mm means contact):
    (a) R hip piece vs the R leg parts over the library poses (in the yaw-link frame), (b) core vs the R leg parts over
    the library (torso frame), (c) R hip piece turning about the yaw axis (-40..40 deg) vs the fixed internals, (d) core vs
    the yaw-link parts turning (-40..40), (e) internals vs the inner wall at standing (see step inside)."""
    import trimesh
    from scipy.spatial import cKDTree
    from checks import core as CC
    body = load_body()
    pieces = load_pieces()
    pts = {}
    for k, v in pieces.items():
        m = display_mesh(v, 0.3, 0.5)
        pts[k] = trimesh.sample.sample_surface_even(m, int(m.area / 0.7), seed=1)[0]
    trees = {k: cKDTree(v) for k, v in pts.items()}
    legs = leg_parts(body, "R")
    LP = sample_pts(body, list(legs), per_mm2=1.0, cap=20000)
    poses = CC.pose_set(body, "library")
    res = {"hip": {}, "core": {}}
    for lab, fam, qq in poses:
        Ty = np.linalg.inv(body.link_T("R_yaw_link", qq))
        for n, X in LP.items():
            T = body.link_T(body.parts[n]["owning_link"], qq)
            W = X @ T[:3, :3].T + T[:3, 3]
            dc = trees["core"].query(W)[0].min()
            Yf = W @ Ty[:3, :3].T + Ty[:3, 3]
            dh = trees["R_hip"].query(Yf)[0].min()
            for key, d in (("hip", dh), ("core", dc)):
                g = legs[n]
                if g not in res[key] or d < res[key][g][0]:
                    res[key][g] = (float(d), lab, n)
    out = {"library_poses": len(poses), "hip_vs_leg": res["hip"], "core_vs_leg": res["core"]}
    # yaw sweeps
    fixed = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "torso"]
    moving = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "R_yaw_link"]
    FP = sample_pts(body, fixed, per_mm2=0.5, cap=8000)
    MP = sample_pts(body, moving, per_mm2=1.0, cap=12000)
    ax = np.array([q_ for q_ in (pv()["X_YAW"], pv()["Y_YAW"])])
    rows_h, rows_c = {}, {}
    for a in np.arange(-40, 41, 5.0):
        c, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
        R = np.array([[c, -s_], [s_, c]])
        H = pts["R_hip"].copy()
        H[:, :2] = (H[:, :2] - ax) @ R.T + ax
        th = cKDTree(H)
        for n, X in FP.items():
            d = th.query(X)[0].min()
            if n not in rows_h or d < rows_h[n][0]:
                rows_h[n] = (float(d), float(a))
        for n, X in MP.items():
            Xr = X.copy()
            Xr[:, :2] = (Xr[:, :2] - ax) @ R.T + ax
            d = trees["core"].query(Xr)[0].min()
            if n not in rows_c or d < rows_c[n][0]:
                rows_c[n] = (float(d), float(a))
    out["hip_turning_vs_fixed_internals"] = dict(sorted(rows_h.items(), key=lambda kv: kv[1][0])[:12])
    out["core_vs_yaw_link_parts_turning"] = dict(sorted(rows_c.items(), key=lambda kv: kv[1][0])[:8])
    (ART / f"clearance{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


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


def in_opening(q, X, margin=0.0):
    """Approximate membership of points in the right leg opening (fillets ignored), shrunk by margin (mm)."""
    th = np.degrees(np.arctan2(-(X[:, 1] - q["Y_P"]), X[:, 2] - q["Z_P"]))
    th = np.where(th < q["O_TF"], th + 360, th)
    r = np.hypot(X[:, 1] - q["Y_P"], X[:, 2] - q["Z_P"])
    rho = np.hypot(X[:, 0] - q["X_YAW"], X[:, 1] - q["Y_YAW"])
    dth = np.degrees(margin / np.maximum(r, 1))
    return ((th >= q["O_TF"] + dth) & (th <= 360 + q["O_TB"] - dth) & (X[:, 0] <= q["O_X1"] - margin) & (X[:, 0] >= q["O_X0"] + margin)
            & (rho <= seam_rho(q, X[:, 2], -q["O_W"]) - margin))


def step_need(args):
    """Where the right leg (library sweep, yaw-link frame) crosses the skin wall, and whether the opening covers it."""
    q = pv()
    body = load_body()
    P, pose, part, names, labels = leg_points(body)
    G, H, h = skin_hits(q, P)
    X = G[H & (G[..., 0] > 0)]
    th = np.degrees(np.arctan2(-(X[:, 1] - q["Y_P"]), X[:, 2] - q["Z_P"]))
    th = np.where(th < 0, th + 360, th)
    rho = np.hypot(X[:, 0] - q["X_YAW"], X[:, 1] - q["Y_YAW"])
    r = np.hypot(X[:, 1] - q["Y_P"], X[:, 2] - q["Z_P"])
    print("hit skin points", len(X), f"theta {th.min():.0f}..{th.max():.0f}  x {X[:, 0].min():.1f}..  r min {r.min():.1f}")
    for z0 in range(185, 265, 10):
        m = (X[:, 2] >= z0) & (X[:, 2] < z0 + 10)
        if m.any():
            print(f"  z {z0}..{z0 + 10}: x min {X[m, 0].min():5.1f}  rho max {rho[m].max():5.1f}  (opening rho {float(seam_rho(q, z0 + 5, -q['O_W'])):5.1f})")
    for t0 in range(0, 360, 15):
        m = (th >= t0) & (th < t0 + 15)
        if m.any():
            print(f"  theta {t0:3d}: x {X[m, 0].min():5.1f}..{X[m, 0].max():5.1f}  r {r[m].min():4.1f}..{r[m].max():4.1f}")
    out = ~in_opening(q, X, 1.0)
    print("hit points outside the opening (1 mm margin):", int(out.sum()))
    if out.any():
        Y = X[out]
        print(np.round(Y[np.argsort(Y[:, 2])][:: max(1, len(Y) // 15)], 1))


POSES = [  # (label, joint deltas, view)
    ("standing, front", {}, VIEWS["front"]), ("standing, side", {}, VIEWS["side"]), ("standing, back", {}, VIEWS["back"]),
    ("standing, 3/4", {}, VIEWS["3/4"]),
    ("R hip yaw 30, 3/4", {"R_hip_yaw": 30.0}, VIEWS["3/4"]),
    ("climb step (R pitch -85 / roll -30 / yaw 30, knee 95)", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0,
                                                               "R_knee": 95.0}, VIEWS["3/4"]),
    ("deep squat (both pitch -85, knees 95)", {"R_hip_pitch": -85.0, "L_hip_pitch": -85.0, "R_knee": 95.0, "L_knee": 95.0}, VIEWS["3/4"]),
    ("legs out (roll 25 both), front", {"R_hip_roll": -25.0, "L_hip_roll": -25.0}, VIEWS["front"]),
]


def step_build(args):
    pieces = build(rims=not args.norims)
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
CONTACT = [  # (label, joint deltas, view, arms shown, close-up)
    ("standing, owner camera (front + outside, 49 deg above)", {}, OWNER, True, False),
    ("standing, front", {}, VIEWS["front"], True, False),
    ("standing, side", {}, VIEWS["side"], False, False),
    ("standing, back", {}, VIEWS["back"], True, False),
    ("standing, 3/4", {}, VIEWS["3/4"], True, False),
    ("standing, top", {}, (0.0, 0.0, 1.0), False, False),
    ("close-up: R leg opening from below-front", {}, (0.42, -0.62, -0.66), False, True),
    ("R hip yaw 30, 3/4", {"R_hip_yaw": 30.0}, VIEWS["3/4"], True, False),
    ("climb step (R pitch -85 / roll -30 / yaw 30, knee 95), 3/4", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0,
                                                                     "R_knee": 95.0}, VIEWS["3/4"], True, False),
    ("deep squat (both pitch -85, knees 95), 3/4", {"R_hip_pitch": -85.0, "L_hip_pitch": -85.0, "R_knee": 95.0, "L_knee": 95.0},
     VIEWS["3/4"], True, False),
    ("deep squat, side", {"R_hip_pitch": -85.0, "L_hip_pitch": -85.0, "R_knee": 95.0, "L_knee": 95.0}, VIEWS["side"], False, False),
    ("legs out (roll 25 both), front", {"R_hip_roll": -25.0, "L_hip_roll": -25.0}, VIEWS["front"], True, False),
]


def step_contact(args):
    """The owner sheet: the cut pieces at standing (owner camera, front, side, back, 3/4, top), a close-up of the right
    leg opening from below-front, and the four poses; plain light grey."""
    body = load_body()
    sc = scene(body)
    pieces = load_pieces(("core", "R_hip", "L_hip"))
    ms = piece_meshes(pieces, 0.03, 0.08)
    cut = {k: (ms[k], LINK[k], NEWC) for k in ("core", "R_hip", "L_hip")}
    crop = np.array([[x, y, z] for x in (-120, 120) for y in (-85, 85) for z in (130, 410)], float)
    close = np.array([[x, y, z] for x in (-5, 105) for y in (-65, 65) for z in (165, 265)], float)
    owner = np.array([[x, y, z] for x in (-110, 120) for y in (-80, 80) for z in (150, 370)], float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(24, 22))
    for k, (lab, dq, w, arms, cl) in enumerate(CONTACT):
        q = {**body.standing, **dq}
        img = ray_image(posed_items(body, sc, cut, q, arms=arms), w, close if cl else owner if w == OWNER else crop, 900)
        ax = axs.flat[k]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lab, fontsize=14)
    plt.tight_layout()
    p = ART / "renders" / f"contact{args.tag}.png"
    plt.savefig(p, dpi=70)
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
    return ROOT / json.loads((ROOT / "robot/design.json").read_text())["body_manifest"]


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
GLB_LIN, GLB_ANG = 0.05, 0.1          # display tessellation of the new pieces (mm, rad): fine, with the surface normals
GLB_FACES, GLB_FACES_POSED = 30000, 6000   # decimation cap of the unchanged body parts (neutral / posed GLBs)
SOURCES = ["robot/body/hip-shell/hip_section/pelvis_form.py", "robot/body/hip-shell/hip_section/pelvis_form.bom.yaml",
           "robot/body/leg/package_complete_leg_hip.bom.yaml"]   # the leg joint ranges the sliders and design poses use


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
    """Published body: the selected manifest with the parts the core replaces left out and the three pieces added (STEP +
    closed mesh per piece, declared joint ranges) -> PUB/body.json; neutral full-body GLB (one named node per part, metres;
    the pieces from their B-rep at linear GLB_LIN / angular GLB_ANG with the surface normals, the unchanged parts decimated
    above GLB_FACES), posed static GLBs (PUB_POSES), one STEP of the three pieces."""
    import trimesh
    bd = _bd()
    q = pv()
    t0 = time.time()
    man_path = selected_manifest()
    man = json.loads(man_path.read_text())
    body = load_body(man_path)
    pieces = load_pieces()
    new = _new_parts(q)
    (PUB / "parts").mkdir(parents=True, exist_ok=True)
    drop = _replaced(q, [p["name"] for p in man["parts"]])
    man["parts"] = [p for p in man["parts"] if p["name"] not in drop]
    info = {}
    disp = {}
    for k, (n, link, col) in new.items():
        s = pieces[k]
        st, mp = PUB / "parts" / f"{n}.step", PUB / "parts" / f"{n}.npz"
        bd.export_step(s, str(st))
        tm = []
        for so in s.solids():
            v, f = so.tessellate(0.02, 0.15)
            m = trimesh.Trimesh(np.array([(a.X, a.Y, a.Z) for a in v]), np.array(f), process=True)
            if m.volume < 0:
                m.invert()
            tm.append(m)
        m = trimesh.util.concatenate(tm) if len(tm) > 1 else tm[0]
        np.savez_compressed(mp, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))
        disp[n] = display_mesh(s, GLB_LIN, GLB_ANG)
        info[n] = dict(piece=k, owning_link=link, valid=bool(s.is_valid), solids=len(s.solids()), faces=len(s.faces()),
                       brep_volume_mm3=round(float(s.volume), 1), mesh_watertight=bool(m.is_watertight),
                       display_triangles=len(disp[n].faces))
        man["parts"].append(dict(name=n, owning_link=link, role="body_shell", display_group="ape_body_shell",
                                 display_groups=["ape_body_shell"], native_step=_rel(st), native_step_sha256=_sha256(st),
                                 mesh=_rel(mp), mesh_sha256=_sha256(mp), mesh_units="mm", bounds_mm=np.round(m.bounds, 3).tolist(),
                                 volume_mm3=round(float(m.volume), 1), color=col, pelvis_form=k))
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
            m = trimesh.Trimesh(d.vertices, d.faces, vertex_normals=d.metadata["nrm"], process=False)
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
    bd.export_step(bd.Compound(children=[pieces[k] for k in new]), str(PUB / "pelvis-shell-parts.step"))
    (PUB / "package.json").write_text(json.dumps(dict(pieces=info, glb=dict(linear_mm=GLB_LIN, angular_rad=GLB_ANG,
                                                                            body_faces_cap=GLB_FACES, posed_faces_cap=GLB_FACES_POSED),
                                                      seconds=round(time.time() - t0, 1)), indent=1))
    print("packaged", PUB, f"{time.time() - t0:.0f}s")


def _m(name, value, unit, condition=None):
    out = {"name": name, "value": value, "unit": unit}
    if condition:
        out["condition"] = condition
    return out


LIMITS = ("Did not pass the look gate: independent reviewers graded the look 1-3 / 5. Rims are not rounded where OpenCascade's "
          "fillets failed (the core's seam edges are sharp hairlines; on the hip pieces only the edges OCC took are rounded). The "
          "cheek is a thin crescent: battery cells 08 / 09 sit 48 mm from the hip yaw axis, so the yaw-turning piece cannot reach "
          "further in beside them. The leg opening reaches z ~250 in front because the library's hip pitch -85 poses sweep the "
          "thigh up there. Form only: no screws, bosses or print split for the new pieces; clearances are coarse point samples "
          "(about 1 mm apart), not exact B-rep.")


def step_record(args):
    """PUB/report.json + PUB/publication.json (publish with infra/dashboard/results_hub.py publish)."""
    q = pv()
    new = _new_parts(q)
    pk = json.loads((PUB / "package.json").read_text())
    cl = json.loads((ART / "clearance.json").read_text())
    cf = json.loads((ART / "conflict.json").read_text())
    report = dict(title=q["PUB_TITLE"], config=q, package=pk, clearance=cl, conflict=cf, source=SOURCES)
    (PUB / "report.json").write_text(json.dumps(report, indent=1))
    ref = {"label": "Native report (configured values, pieces, coarse clearances, conflict numbers)", "path": _rel(PUB / "report.json")}
    rows_c = []
    for key, lab in (("hip_vs_leg", "Hip piece to the right leg"), ("core_vs_leg", "Core to the right leg")):
        for g, (d, pose, part) in sorted(cl[key].items(), key=lambda kv: kv[1][0]):
            rows_c.append(_m(f"{lab}: {g}", round(d, 2), "mm", f"min over {cl['library_poses']} library poses at {pose} ({part})"))
    for key, lab in (("hip_turning_vs_fixed_internals", "Hip piece turning (yaw -40..40) to"),
                     ("core_vs_yaw_link_parts_turning", "Core to yaw-link part turning (yaw -40..40):")):
        for n, (d, a) in list(cl[key].items())[:4]:
            rows_c.append(_m(f"{lab} {n}", round(d, 2), "mm", f"at yaw {a:g}"))
    rows_p = [_m(f"{n}: B-rep volume", v["brep_volume_mm3"], "mm3", f"{v['solids']} solid(s), {v['faces']} faces, valid {v['valid']}, "
                 f"link {v['owning_link']}") for n, v in pk["pieces"].items()]
    rows_f = [_m("Battery cells 08 / 09 to the hip yaw axis", round(cf["cells_to_yaw_axis_mm"], 1), "mm", "bounds how far in the yaw-turning cheek can reach"),
              _m("Hip pitch case to nearest cell", round(cf["case_to_cell_mm"], 1), "mm", cf["case_to_cell_part"]),
              _m("Leg sweep top in front of the hip", round(cf["leg_front_top_z"], 1), "mm (z)", f"library, deepest hip pitch {cf['ghost_hip_pitch_deg']:g}"),
              _m("Leg crosses the skin beside the cells", round(cf["leg_inboard_x_min"] - cf["cells_half_width_x"], 1), "mm (x)"),
              _m("Thigh top below the hip pitch axis, standing", round(cf["thigh_top_below_pitch_axis_mm"], 1), "mm")]
    rend = [ART / "renders" / "contact.png", ART / "renders" / "packaging-conflict.png"]
    posed = [(lab, PUB / f"posed-{slug}.glb") for lab, slug, _ in q["PUB_POSES"]]
    data = [PUB / "report.json", PUB / "body.json", PUB / "pelvis-shell-parts.step", ART / "clearance.json", ART / "conflict.json"] + \
        [PUB / "parts" / f"{n}.{e}" for n, _, _ in new.values() for e in ("step", "npz")]
    slug = lambda f: _rel(f).replace("/", "-").replace(".", "-").replace("_", "-").lower()  # noqa: E731
    sid, title = q["PUB_STUDY_ID"], q["PUB_TITLE"]
    assets = ([{"id": "neutral", "title": "Complete body with the pelvis shell core and hip pieces (neutral)", "kind": "model",
                "path": _rel(PUB / "assembly.glb")}]
              + [{"id": slug(f), "title": lab, "kind": "model", "path": _rel(f)} for lab, f in posed]
              + [{"id": slug(f), "title": f.stem.replace("-", " "), "kind": "image", "path": _rel(f)} for f in rend]
              + [{"id": slug(f), "title": f.name, "kind": "data", "path": _rel(f)} for f in data])
    one = ("One closed calm skin for torso and pelvis (one B-spline surface), cut along seams of revolution about each hip yaw "
           "axis into a fixed core and two yaw-turning pieces; each piece is the cheek (skin inside the seam, minus one leg "
           "opening) fused with an inner hip tube that hugs the pitch motor and has one slot for the pitch-to-roll connector.")
    ev = [
        dict(id="pieces", title="Pieces and configured form", kind="measurement",
             observation="Every surface is closed-form; all values come from pelvis_form.bom.yaml (config). The core replaces today's "
                         "centre front / back shells on the torso link; the hip pieces ride on the yaw links (left = mirror).",
             measurements=rows_p, conditions={"config": "robot/body/hip-shell/hip_section/pelvis_form.bom.yaml",
                                              "glb": pk["glb"]},
             limitations=LIMITS, source_refs=[ref]),
        dict(id="clearance", title="Coarse clearances (library poses, yaw sweep)", kind="analysis",
             observation="Point samples about 1 mm apart: values under about 1 mm mean contact. Right side measured; the left mirrors.",
             measurements=rows_c, conditions={"poses": f"{cl['library_poses']} library poses; yaw -40..40 in 5 deg steps",
                                              "method": "pelvis_form.py clear (cKDTree on surface samples)",
                                              "body": _rel(BASE) + " (the hip-section base snapshot of the body; leg and hip parts as in the selected body)"},
             limitations="Coarse screening, not the shared checks (run.py) or exact B-rep distances.", source_refs=[ref]),
        dict(id="conflict", title="Why a closed pelvis does not fit today's layout", kind="analysis",
             observation="The leg sweeps through the closed skin (red) where the cells and hip motors already fill the pelvis; "
                         "the moving cheek can only be a crescent outboard of the cells.",
             measurements=rows_f, conditions={"poses": "151 library poses (both legs)"}, limitations=LIMITS, source_refs=[ref],
             image_groups=[{"title": "Renders", "images": [
                 {"path": _rel(rend[0]), "caption": "Contact sheet: standing views, leg opening close-up, poses"},
                 {"path": _rel(rend[1]), "caption": "Packaging conflict: leg crossing vs cells / hip motors"}]}]),
    ]
    rec = {
        "id": sid, "study_id": sid, "title": title, "source": SOURCES,
        "dashboard": "design", "workspace": "Body", "robot_sections": list(q["PUB_SECTIONS"]),
        "observation": one, "measurements": "; ".join(f"{x['name']}: {x['value']} {x['unit']}" for x in rows_f[:3]),
        "limitations": LIMITS, "assets": assets, "clips": [],
        "design": {
            "id": sid, "title": title, "summary": one, "visual_kind": "native_CAD_assembly",
            "maturity": "Look-step form study: B-rep pieces with coarse clearances; look gate not passed, no mounts, no print test.",
            "image_path": _rel(rend[0]),
            "cad": {
                "model_units": "m",
                "views": [{"label": "Complete body with core and hip pieces (neutral; sliders move hip and knee joints)",
                           "model_path": _rel(PUB / "assembly.glb")}] + [{"label": lab, "model_path": _rel(f)} for lab, f in posed],
                "parts_path": _rel(PUB / "body.json"), "step_path": _rel(PUB / "pelvis-shell-parts.step"), "report_path": _rel(PUB / "report.json"),
                "show_shells": True, "motion_controls": list(q["PUB_MOTION"]),
                "motion_note": "Slider ranges are the declared joint ranges (inspection commands, not qualified travel); the form was sized "
                               "on the 151-pose library, which goes to hip pitch -85 (see the static climb-step / deep-squat views). Parts: "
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
    ap.add_argument("step", choices=["uncut", "inside", "build", "pieces", "clear", "contact", "need", "why", "conflict", "package",
                                     "record"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--px", type=int, default=1100, help="conflict: ray grid size per panel (longest side)")
    ap.add_argument("--dpi", type=int, default=200, help="conflict: saved dpi (18 x 7.4 in)")
    ap.add_argument("--norims", action="store_true", help="build: skip the rim rounds (quick look)")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a what-if variant (own B-rep folder, see --tag)")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        P[k] = float(v)
    if a.set:
        BREP["dir"] = SCR / f"brep{a.tag}"
    t = time.time()
    {"uncut": step_uncut, "inside": step_inside, "build": step_build, "pieces": step_pieces, "clear": step_clear, "contact": step_contact, "need": step_need, "why": step_why,
     "conflict": step_conflict, "package": step_package, "record": step_record}[a.step](a)
    print(f"{time.time() - t:.0f}s")



# ------------------------------------------------------------------------------------------------------------ B-rep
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


def bspline_solid(G, s_v=None):
    """Closed solid bounded by ONE bicubic B-spline surface interpolating the pole-capped grid G (nv, nu, 3): periodic in u
    (around), clamped in v (bottom pole to top pole), built like a sphere (seam edge + two degenerate pole edges)."""
    bd = _bd()
    from scipy.interpolate import make_interp_spline
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid
    from OCP.gp import gp_Pnt
    nv, nu = G.shape[:2]
    u = np.arange(nu + 1) / nu
    su = make_interp_spline(u, np.concatenate([G, G[:, :1]], 1), k=3, bc_type="periodic", axis=1)
    Cu = np.moveaxis(su.c, 0, 1)[:, :nu]                 # (nv, nu, 3) periodic poles per row
    tu = su.t[3:3 + nu + 1]
    if s_v is None:
        d = np.linalg.norm(np.diff(G.mean(1), axis=0), axis=1) + np.linalg.norm(np.diff(G[:, 0], axis=0), axis=1)
        s_v = np.r_[0, np.cumsum(d)] / d.sum()
    sv = make_interp_spline(s_v, Cu, k=3, axis=0)
    C = sv.c                                            # (nv, nu, 3), v axis first
    kv, mv = np.unique(sv.t, return_counts=True)
    poles = TColgp_Array2OfPnt(1, C.shape[0], 1, nu)    # (v rows) x (u columns): OCC index (u, v) -> build with u first
    poles = TColgp_Array2OfPnt(1, nu, 1, C.shape[0])
    for a in range(nu):
        for b in range(C.shape[0]):
            poles.SetValue(a + 1, b + 1, gp_Pnt(*map(float, C[b, a])))
    UK, UM = TColStd_Array1OfReal(1, nu + 1), TColStd_Array1OfInteger(1, nu + 1)
    for i, t in enumerate(tu):
        UK.SetValue(i + 1, float(t)); UM.SetValue(i + 1, 1)
    VK, VM = TColStd_Array1OfReal(1, len(kv)), TColStd_Array1OfInteger(1, len(kv))
    for i, (t, m) in enumerate(zip(kv, mv)):
        VK.SetValue(i + 1, float(t)); VM.SetValue(i + 1, int(m))
    S = Geom_BSplineSurface(poles, UK, VK, UM, VM, 3, 3, True, False)
    face = BRepBuilderAPI_MakeFace(S, 1e-6).Face()
    B = BRep_Builder()
    sh = TopoDS_Shell(); B.MakeShell(sh); B.Add(sh, face)
    so = TopoDS_Solid(); B.MakeSolid(so); B.Add(so, sh)
    fx = ShapeFix_Solid(so); fx.Perform()
    out = bd.Solid(fx.Solid())
    if out.volume < 0:
        out = bd.Solid(out.wrapped.Reversed())
    return out


def skin_solid(q, off=0.0, nu=120, nv=90):
    G = skin_grid(q, nu, nv)
    if off:
        Gd = skin_grid(q, nu, nv)
        G = G - off * grid_normals(Gd)
    return bspline_solid(G)


def boolean(kind, a, tools, fuzzy=1e-4):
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
    return bd.Compound(alg.Shape())


def display_mesh(shape, lin=0.05, ang=0.1):
    """Triangles of a shape with the surface's own normals: trimesh with metadata['nrm']."""
    import trimesh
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
    m = trimesh.Trimesh(np.array(V), np.array(Fc, np.int64), process=False)
    m.metadata["nrm"] = np.array(N)
    return m


if __name__ == "__main__":
    cli()
