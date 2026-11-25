"""Core + hip shell form (Idle T-5hh75w): ONE closed calm outer surface for torso and pelvis, cut into the fixed core and the
two hip-yaw pieces along seam surfaces of revolution about the hip yaw axes; every shell closes in itself (owner 2026-11-25).

Frame: +X right, -Y front, +Z up, mm (manifest). Every surface is closed-form; the B-rep skin is ONE bicubic B-spline surface
(periodic around, poles at top and bottom) interpolating exact sections of it (within 0.04 mm of the closed form).

  skin     plan section at height z: superellipse |x / A|^n + |(y - Yc) / B|^n = 1 (symmetric in x and about Yc).
           A, B, Yc: each one natural cubic spline in z through a few control values (S_Z; A_V, B_V, Y_V), times an end
           factor at the top and one at the bottom: e(t) = (1 - t^p)^(1/p), so the sides roll over smoothly into the top
           (Z_TOP) and under into the seat (Z_BOT). n is a smootherstep blend between the chest and the seat.
  openings neck (circle about z), shoulders (ellipse about x).
  seam     per hip a surface of revolution about the yaw axis: mid-curve rho = S_R (+ a smootherstep flare S_F at the
           bottom), a shoulder round R_SH into a shallow cone cap (CAP_SLOPE, from Z_CAP) in to the opening R_HOLE for the
           yaw link's column (inside the torso). Each shell has its own seam wall WS on its side of a hairline gap G
           (offsets of the mid-curve: piece p_i / p_o, core c_i / c_o), so at any yaw nothing inside shows through the seam.
  leg      the moving piece is cut by the leg cavity T (yaw-link frame), a prism along x of an outline in the pitch
           joint's own plane: inboard of the slot (x < X_S0) a drum R_DO about the pitch axis closes the piece under the
           pitch motor, its tangent faces rise to a front ceiling H_F and a back ceiling H_B that slopes down (V_B1, A_B);
           over the yellow pitch-to-roll yoke (from X_S0 out, the one connector slot) the outline is an arch R_A about the
           pitch axis between the same two ceilings; T ends inboard on the piece's own
           seam wall; the slot outline runs out through the skin (the skin reaches only 2..9 mm past the yoke there).
           T grown by WL gives the piece's walls round the leg. Sized to the 151 library poses only.
  wall     inner skin = outer skin offset by WALL along the surface normal; the moving piece's rims rounded RIM.
  values   every configured value is in pelvis_form.bom.yaml (config:), read through bom_config.

Steps (run from the worktree root under memguard; scratch in .cache/work/pelvis-form, renders in ART/renders):
  build | kit | owner | why | pieces | uncut | inside | clear | cradle | conflict | package | record
  [--set NAME=VALUE --tag=-name for a what-if variant in its own B-rep folder]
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
    for n, p in body.parts.items():
        if n in OLD or p.get("role") in SKIP_ROLES or not p.get("mesh") or BL.is_fastener(n, p):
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
SEAM_Z_LO, SEAM_Z_TOP = 140.0, 300.0   # tool setting: the seam solids run from below the skin to above the cap opening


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


def seam_curve(q, d, n=90):
    """The seam mid-curve offset by d (+ = away from the moving piece: out and up): (side points, shoulder arc points, cap
    line end, column top), the boundary of the solid of revolution Rev(d) = {inside the curve}. Side: offset along the
    normal; shoulder: arc of radius R_SH + d; cap: the cone line moved by d along its normal, in to the cap opening's
    cylinder rho = R_HOLE (the same for every offset, so no wall rises along the opening)."""
    side = seam_mid(q, n)
    t = np.gradient(side, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    side = side + d * np.c_[t[:, 1], -t[:, 0]]       # outward (+rho) for a curve going up
    c, a1, b = seam_cap(q)
    a = np.radians(np.linspace(0, a1, 30))[1:]
    sh = np.c_[c[0] + (q["R_SH"] + d) * np.cos(a), c[1] + (q["R_SH"] + d) * np.sin(a)]
    rh = q["R_HOLE"]                                  # the same opening radius for every offset: the walls end at it
    ze = sh[-1, 1] + (sh[-1, 0] - rh) * np.tan(b)
    return side, sh, np.array([[rh, ze]]), np.array([[rh, SEAM_Z_TOP]])


def seam_solid(q, side, d):
    """Rev(d): the solid of revolution about the hip yaw axis (side = +1 right, -1 left) inside seam_curve(d)."""
    bd = _bd()
    sd, sh, cap, top = seam_curve(q, d)
    pts = [bd.Vector(float(r_), 0, float(z_)) for r_, z_ in sd]
    e = [bd.Edge.make_spline(pts)]
    c, a1, _ = seam_cap(q)
    e.append(bd.Edge.make_circle(q["R_SH"] + d, bd.Plane(origin=(c[0], 0, c[1]), x_dir=(1, 0, 0), z_dir=(0, -1, 0)), 0, a1))
    p0 = e[-1].position_at(1)
    p1 = bd.Vector(float(cap[0, 0]), 0, float(cap[0, 1]))
    e.append(bd.Edge.make_line(p0, p1))
    p2 = bd.Vector(float(top[0, 0]), 0, SEAM_Z_TOP)
    e += [bd.Edge.make_line(p1, p2), bd.Edge.make_line(p2, bd.Vector(0, 0, SEAM_Z_TOP)),
          bd.Edge.make_line(bd.Vector(0, 0, SEAM_Z_TOP), bd.Vector(0, 0, SEAM_Z_LO)), bd.Edge.make_line(bd.Vector(0, 0, SEAM_Z_LO), pts[0])]
    gap = (e[0].position_at(1) - e[1].position_at(0)).length
    if gap > 1e-3:
        raise RuntimeError(f"seam curve not closed ({gap:.4f} mm)")
    face = bd.Face(bd.Wire(e))
    sol = bd.Solid.revolve(face, 360, bd.Axis((0, 0, 0), (0, 0, 1)))
    return sol.translate((side * q["X_YAW"], q["Y_YAW"], 0))


# seam offsets of the four wall faces (+ away from the piece): piece inner / outer, core inner / outer
def seam_offsets(q):
    return {"p_i": -(q["G"] / 2 + q["WS"]), "p_o": -q["G"] / 2, "c_i": q["G"] / 2, "c_o": q["G"] / 2 + q["WS"]}


_SEAM_SD = {}


def seam_sd(q, rho, z):
    """Signed distance (+ outside) of (rho, z) points to the seam mid region (inside the mid-curve, the cap opening's
    column included): Rev(d) = {seam_sd < d}. Raster of 0.05 mm (cached per configuration)."""
    from scipy import ndimage as nd
    key = tuple(q[k] for k in ("S_R", "S_F", "S_F0", "S_F1", "Z_CAP", "R_SH", "R_HOLE", "CAP_SLOPE"))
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
        m |= (R <= q["R_HOLE"]) & (Z <= SEAM_Z_TOP)
        m &= Z >= SEAM_Z_LO
        sd = np.where(m, -nd.distance_transform_edt(m), nd.distance_transform_edt(~m)) * s
        _SEAM_SD[key] = (sd, s)
    sd, s = _SEAM_SD[key]
    i = np.clip(((np.asarray(z) - (SEAM_Z_LO - 20)) / s).round().astype(int), 0, sd.shape[0] - 1)
    j = np.clip((np.asarray(rho) / s).round().astype(int), 0, sd.shape[1] - 1)
    return sd[i, j]


def yaw_rho(q, X, side=1):
    return np.hypot(X[:, 0] - side * q["X_YAW"], X[:, 1] - q["Y_YAW"])


# ---- the leg cavity of the moving piece, in the pitch joint's (v, h) plane: v = forward (-y) from the pitch axis, h = up
def cavity_outline(q, zone, far=160.0):
    """Cavity (the leg's space outside the moving piece) boundary in (v, h), counter-clockwise, as segments
    [('line', p0, p1) | ('arc', centre, radius, a0, a1)], for zone 'drum' (x < X_S0: drum R_DO under the pitch motor,
    vertical faces v = +-R_DO up to the front ceiling H_F and the back ceiling H_B, which slopes down from V_B1 at A_B)
    or 'slot' (from X_S0 out: the arch R_A over the yoke between the two ceilings)."""
    a = np.radians(q["A_B"])
    vb1, hb = q["V_B1"], q["H_B"]
    s_end = (vb1 - far * np.cos(a), hb - far * np.sin(a))
    if zone == "drum":
        R = q["R_DO"]
        segs = [("line", (far, q["H_F"]), (R, q["H_F"])), ("line", (R, q["H_F"]), (R, 0.0)),
                ("arc", (0.0, 0.0), R, 0.0, -180.0), ("line", (-R, 0.0), (-R, hb))]
        back0 = (-R, hb)
    else:
        R = q["R_A"]
        vf, vb = np.sqrt(R ** 2 - q["H_F"] ** 2), -np.sqrt(R ** 2 - hb ** 2)
        segs = [("line", (far, q["H_F"]), (vf, q["H_F"])),
                ("arc", (0.0, 0.0), R, float(np.degrees(np.arctan2(q["H_F"], vf))), float(np.degrees(np.arctan2(hb, vb))))]
        back0 = (vb, hb)
    segs += [("line", back0, (vb1, hb)), ("line", (vb1, hb), s_end), ("line", s_end, (s_end[0], -far)),
             ("line", (s_end[0], -far), (far, -far)), ("line", (far, -far), (far, q["H_F"]))]
    return segs


def cavity_face(q, zone, grow=0.0):
    """The cavity outline as a face in the world y-z plane (at x = 0), its corners rounded C_F (all corners of the outline
    near the hip: ceilings to faces, ceilings to the arch, ceiling to slope), grown by `grow` (exact offset)."""
    bd = _bd()

    def W(p):                                        # (v, h) -> sketch (y, z) on Plane.YZ: u = y, v = z
        return (q["Y_P"] - p[0], q["Z_P"] + p[1])
    with bd.BuildSketch() as sk:
        with bd.BuildLine():
            for s in cavity_outline(q, zone):
                if s[0] == "line":
                    bd.Line(W(s[1]), W(s[2]))
                else:
                    _, c, r, a0, a1 = s
                    pa = [W((c[0] + r * np.cos(np.radians(t)), c[1] + r * np.sin(np.radians(t)))) for t in (a0, (a0 + a1) / 2, a1)]
                    bd.ThreePointArc(*pa)
        bd.make_face()
        vs = [v for v in sk.vertices() if abs(v.X - q["Y_P"]) < 60 and abs(v.Y - q["Z_P"]) < 40
              and np.hypot(v.X - q["Y_P"], v.Y - q["Z_P"]) > 0.6 * min(q["R_DO"], q["R_A"])]
        vs = [v for v in vs if not (zone == "drum" and abs(np.hypot(v.X - q["Y_P"], v.Y - q["Z_P"]) - q["R_DO"]) < 1e-3
                                    and abs(v.Y - q["Z_P"]) < 1e-3)]   # drum to faces: tangent already
        bd.fillet(vs, q["C_F"])
    face = sk.sketch.faces()[0]
    if grow:
        face = bd.offset(face, grow, kind=bd.Kind.ARC).faces()[0]
    return face


def prism_x(face, x0, x1):
    """Extrude a section of the world y-z plane (sketch u = y, v = z) along x from x0 to x1."""
    bd = _bd()
    f = face.moved(bd.Plane.YZ.location).translate((x0, 0, 0))
    return bd.Solid.extrude(f, bd.Vector(x1 - x0, 0, 0))


def cavity_tools(q, log=print):
    """Right leg cavity T (yaw-link frame) and T grown by the lower wall WL: the drum-zone outline from the inboard side to
    the connector slot (X_S0), the slot outline (arch between the ceilings) from there out through the skin (the skin
    reaches only 2..9 mm past the yoke there: a drum outboard of the slot read as a strip). Both bounded inboard by the
    piece's inner seam face (Rev(p_i))."""
    t = time.time()
    off = seam_offsets(q)
    x_in, x_out = q["X_YAW"] - q["S_R"] - q["S_F"] - 5.0, q["X_YAW"] + 2 * q["S_R"]
    fd, fs = cavity_face(q, "drum"), cavity_face(q, "slot")
    parts = [prism_x(fd, x_in, q["X_S0"]), prism_x(fs, q["X_S0"], x_out)]
    T = max(boolean("fuse", parts[0], parts[1:]).solids(), key=lambda s_: s_.volume).clean()
    T = max(boolean("common", T, [seam_solid(q, +1, off["p_i"])]).solids(), key=lambda s_: s_.volume)
    gd, gs = cavity_face(q, "drum", q["WL"]), cavity_face(q, "slot", q["WL"])
    gparts = [prism_x(gd, x_in, q["X_S0"]), prism_x(gs, q["X_S0"] - q["WL"], x_out)]
    Tg = max(boolean("fuse", gparts[0], gparts[1:]).solids(), key=lambda s_: s_.volume)
    log(f"  cavity: valid {T.is_valid} / {Tg.is_valid}, {time.time() - t:.0f}s")
    return T, Tg


_CAV_SD = {}


def cavity_sd(q, zone):
    """Raster signed distance (+ in the cavity) of the zone's cavity outline in (v, h), 0.1 mm, corners rounded C_F."""
    from scipy import ndimage as nd
    key = (zone,) + tuple(q[k] for k in ("R_DO", "H_F", "H_B", "V_B1", "A_B", "R_A", "C_F"))
    if key not in _CAV_SD:
        s = 0.1
        V, H = np.meshgrid(np.arange(-80, 80, s), np.arange(-60, 60, s))
        r = np.hypot(V, H)
        a = np.radians(q["A_B"])
        lim = np.where(V > q["V_B1"], q["H_B"], q["H_B"] + (V - q["V_B1"]) * np.tan(a))
        if zone == "drum":
            R = q["R_DO"]
            piece = (r <= R) | ((np.abs(V) <= R) & (H >= 0)) | ((V >= R) & (H >= q["H_F"])) | ((V <= -R) & (H >= lim))
        else:
            R = q["R_A"]
            vf, vb = np.sqrt(R ** 2 - q["H_F"] ** 2), -np.sqrt(R ** 2 - q["H_B"] ** 2)
            piece = ((V >= vf) & (H >= q["H_F"])) | ((V <= vb) & (H >= lim)) | ((r >= R) & (V > vb) & (V < vf) & (H > 0))
        c = int(round(q["C_F"] / s))
        st = np.hypot(*np.mgrid[-c:c + 1, -c:c + 1]) <= c
        piece = nd.binary_opening(nd.binary_closing(piece, st, border_value=1), st, border_value=1)
        sd = np.where(piece, -nd.distance_transform_edt(piece), nd.distance_transform_edt(~piece)) * s
        _CAV_SD[key] = (sd, s)
    return _CAV_SD[key]


def in_cavity(q, X, g=0.0):
    """Points (right yaw-link frame) at least g inside the leg cavity T (slot / outboard rounds ignored; near X_S0 the
    smaller drum-zone cavity counts)."""
    v, h = -(X[:, 1] - q["Y_P"]), X[:, 2] - q["Z_P"]
    out = np.zeros(len(X), bool)
    for zone in ("drum", "slot"):
        sd, s = cavity_sd(q, zone)
        i = np.clip(((h + 60) / s).round().astype(int), 0, sd.shape[0] - 1)
        j = np.clip(((v + 80) / s).round().astype(int), 0, sd.shape[1] - 1)
        d = sd[i, j]
        xs = (X[:, 0] <= q["X_S0"] + g) if zone == "drum" else (X[:, 0] >= q["X_S0"] + g)
        out |= xs & (d >= g)
    rin = seam_sd(q, yaw_rho(q, X), X[:, 2]) <= seam_offsets(q)["p_i"] - g
    return out & rin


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


RIM_BUDGET_S = 900   # tool setting: the rim fillet search stops after this (the full search ran past 50 min, 2026-11-25)


def plug_tools(q, side=+1):
    """Yaw-link parts that pass through the moving piece's walls at the slot's inboard end, grown by PLUG_GAP: the
    yaw-to-pitch bracket (PLUG_PARTS, its STEP solid as the union of copies shifted +-gap along x, y and z) and the pitch
    case end (PLUG_CASE box [x0, x1, y0, y1, z0, z1] with its bottom corners round about the pitch axis at PLUG_CASE_R, all
    grown by the gap; the case STEP's 1176 faces stalled the boolean). The piece wraps them: a static fit."""
    bd = _bd()
    body = load_body(selected_manifest())
    g = q["PLUG_GAP"]
    out = []
    for n in q["PLUG_PARTS"]:
        s = bd.import_step(str(ROOT / body.parts[n]["native_step"]))
        s = s.solids()[0] if len(s.solids()) == 1 else boolean("fuse", s.solids()[0], s.solids()[1:])
        sh = [s.translate(tuple(g * sg * (k == i) for k in range(3))) for i in range(3) for sg in (1, -1)]
        out.append(boolean("fuse", s, sh))
    x0, x1, y0, y1, z0, z1 = q["PLUG_CASE"]
    box = bd.Solid.make_box(x1 - x0 + 2 * g, y1 - y0 + 2 * g, z1 - z0 + 2 * g, bd.Plane(origin=(x0 - g, y0 - g, z0 - g)))
    cyl = bd.Solid.make_cylinder(q["PLUG_CASE_R"] + g, x1 - x0 + 4 * g, bd.Plane(origin=(x0 - 2 * g, q["Y_P"], q["Z_P"]), z_dir=(1, 0, 0)))
    up = bd.Solid.make_box(x1 - x0 + 4 * g, 80, 60, bd.Plane(origin=(x0 - 2 * g, q["Y_P"] - 40, q["Z_P"])))
    out.append(boolean("common", box, [boolean("fuse", cyl, [up])]))
    return out if side > 0 else [o.mirror(bd.Plane.YZ) for o in out]


def round_rims(shape, r, z_max=290.0, pick=None):
    """Round wall edges (outer and inner) below z_max that are not a B-spline surface's own closure seam or poles;
    pick(edge) -> bool narrows them."""
    from OCP.BRep import BRep_Tool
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
        if e.center().Z < z_max and (pick is None or pick(e)):
            es.append(e)
    out, n = fillet_greedy(shape, es, r, budget_s=RIM_BUDGET_S)
    return out, f"{n} of {len(es)}"


def build(q=None, log=print, rims=True):
    """-> dict of solids: 'skin' (outer, uncut), 'core', 'R_hip', 'L_hip'. Each shell closes in itself (owner 2026-11-25):
    the moving piece = the hollow skin inside its seam surface Rev(p_o) with its own seam wall (Rev(p_o) - Rev(p_i)),
    minus the leg cavity T, plus T's walls (T grown by WL: drum, faces, ceilings, the slot's arch and end walls); the core
    = the hollow skin outside both Rev(c_i) with its own seam walls (Rev(c_o) - Rev(c_i)). The seam walls run round the
    yaw axis to the cap opening for the yaw link's column (R_HOLE, inside the torso)."""
    bd = _bd()
    q = q or pv()
    off = seam_offsets(q)
    t = time.time()
    S = skin_solid(q)
    Si = skin_solid(q, q["WALL"])
    H = boolean("cut", S, [Si])
    Ho = boolean("cut", H, [neck_tool(q), shoulder_tool(q, +1), shoulder_tool(q, -1)])
    Ho = max(Ho.solids(), key=lambda s_: s_.volume)
    log(f"  hollow skin {time.time() - t:.0f}s")
    rev = {k: {sd: seam_solid(q, sd, d) for sd in (1, -1)} for k, d in off.items()}
    log(f"  seam solids {time.time() - t:.0f}s")
    T, Tg = cavity_tools(q, log)
    out = {"skin": S}
    shell = boolean("common", Ho, [rev["p_o"][1]])                       # skin shell inside the seam
    sw = boolean("common", boolean("cut", rev["p_o"][1], [rev["p_i"][1]]), [S])   # own seam wall
    walls = boolean("common", boolean("cut", Tg, [T]), [S, ])            # cavity walls
    walls = boolean("common", walls, [rev["p_o"][1]])
    rh = boolean("fuse", shell, [sw, walls])
    rh = boolean("cut", rh, [T] + plug_tools(q))
    rh = max(rh.solids(), key=lambda s_: s_.volume)
    log(f"  R hip piece {time.time() - t:.0f}s ({rh.volume / 1000:.1f} cm3)")
    out["R_hip"] = rh
    core = boolean("cut", Ho, [rev["c_i"][1], rev["c_i"][-1]])
    cw = [boolean("common", boolean("cut", rev["c_o"][sd], [rev["c_i"][sd]]), [S]) for sd in (1, -1)]
    core = boolean("fuse", core, cw)
    out["core"] = max(core.solids(), key=lambda s_: s_.volume)
    log(f"  core {time.time() - t:.0f}s ({len(core.solids())} solid(s), dropped "
        f"{sum(s_.volume for s_ in core.solids()) - out['core'].volume:.0f} mm3)")
    if rims:
        print("  R_hip: rounding rims ...", flush=True)
        out["R_hip"], n = round_rims(out["R_hip"], q["RIM"], pick=lambda e: e.center().Z < q["Z_P"] + q["H_F"] + 6)
        log(f"  R_hip: {n} rim edges rounded {time.time() - t:.0f}s")
    out["L_hip"] = out["R_hip"].mirror(bd.Plane.YZ)
    log(f"  pieces {time.time() - t:.0f}s " + " ".join(f"{k} {len(v.solids())} solid(s) {v.volume / 1000:.0f} cm3 valid {v.is_valid}"
                                                    for k, v in out.items()))
    return out


def fillet_greedy(shape, edges, r, budget_s=None):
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
        ok = out.is_valid and abs(out.volume - shape.volume) < 0.05 * abs(shape.volume)   # a valid but turned-inside-out
        return out if ok else None                                                        # result keeps ~1 % of the volume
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
    t0 = time.time()

    def add(chunk):                                     # binary split: keep every chunk OpenCascade takes with the rest
        if not chunk or (budget_s and time.time() - t0 > budget_s):
            return
        if tryf(ok + chunk) is not None:
            ok.extend(chunk)
        elif len(chunk) > 1:
            add(chunk[: len(chunk) // 2])
            add(chunk[len(chunk) // 2:])
    for i in range(0, len(edges), 16):
        add(list(edges[i:i + 16]))
    return (tryf(ok) if ok else shape), len(ok)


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


def design_poses(body):
    """[(label, family, {joint: deg})]: the checks' library pose set (151 realistic poses; ranges from the body
    definitions, read through core.load_body). Only these size the form (brief 2026-11-25: stress / range-end poses never
    drive it)."""
    from checks import core as CC
    return list(CC.pose_set(body, "library"))


def step_clear(args):
    """Coarse clearances (point samples about 0.8 mm apart, so a value under about 0.8 mm means contact) on the selected
    body: (a) R hip piece vs the R leg parts over the design poses (yaw-link frame), (b) core vs the R leg parts (torso
    frame), (c) R hip piece turning about the yaw axis (declared yaw range, 5 deg steps) vs the fixed internals, (d) core vs
    the yaw-link parts turning."""
    import trimesh
    from scipy.spatial import cKDTree
    body = load_body(selected_manifest())
    pieces = load_pieces()
    pts = {}
    for k, v in pieces.items():
        m = display_mesh(v, 0.3, 0.5)
        pts[k] = trimesh.sample.sample_surface_even(m, int(m.area / 0.5), seed=1)[0]
    trees = {k: cKDTree(v) for k, v in pts.items()}
    legs = leg_parts(body, "R")
    LP = sample_pts(body, list(legs), per_mm2=1.0, cap=20000)
    poses = design_poses(body)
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
    out = {"design_poses": len(poses), "hip_vs_leg": res["hip"], "core_vs_leg": res["core"]}
    # yaw sweeps
    fixed = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "torso"]
    moving = [n for n in internal_names(body) if body.parts[n]["owning_link"] == "R_yaw_link"]
    FP = sample_pts(body, fixed, per_mm2=0.5, cap=8000)
    MP = sample_pts(body, moving, per_mm2=1.0, cap=12000)
    ax = np.array([q_ for q_ in (pv()["X_YAW"], pv()["Y_YAW"])])
    rows_h, rows_c = {}, {}
    ya, yb = body.joints["R_hip_yaw"]["range_deg"]
    for a in np.arange(ya, yb + 0.1, 5.0):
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


def skin_signed(q, X, skin=None, tree=None):
    """Signed distance of points to the outer skin (+ inside), approximate (nearest grid vertex): -> (d, skin, tree)."""
    from scipy.spatial import cKDTree
    skin = skin if skin is not None else skin_mesh(q, nu=300, nv=260)
    tree = tree if tree is not None else cKDTree(skin.vertices)
    d = tree.query(X)[0]
    return np.where(skin.contains(X), d, -d), skin, tree


def piece_conflict(q, Xy, g, skin=None, tree=None):
    """Points of a part closer than g to the right hip piece (yaw-link frame): inside the skin grown by g, inside its seam
    surface Rev(p_o) grown by g, and not g inside the leg cavity (a point deep in the piece's hollow counts too: the thigh
    can only get there through a wall)."""
    near = (seam_sd(q, yaw_rho(q, Xy), Xy[:, 2]) < seam_offsets(q)["p_o"] + g) & ~in_cavity(q, Xy, g)
    out = np.zeros(len(Xy), bool)
    if near.any():
        d, _, _ = skin_signed(q, Xy[near], skin, tree)
        out[near] = d > -g
    return out


def core_conflict(q, Xt, g, skin=None, tree=None):
    """Points (torso frame) closer than g to the core: inside the skin grown by g and outside both seam surfaces Rev(c_i)
    shrunk by g."""
    ci = seam_offsets(q)["c_i"]
    near = (seam_sd(q, yaw_rho(q, Xt, 1), Xt[:, 2]) > ci - g) & (seam_sd(q, yaw_rho(q, Xt, -1), Xt[:, 2]) > ci - g)
    out = np.zeros(len(Xt), bool)
    if near.any():
        d, _, _ = skin_signed(q, Xt[near], skin, tree)
        out[near] = d > -g
    return out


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
    pieces = build(log=lambda m: print(m, flush=True), rims=args.rims)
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
    sc = scene(body, name=f"scene-kit-{CC.sha(man)[:12]}.npz")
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
]
VIEW_LINKS = ("torso", "yaw_link", "pitch_link", "roll_link", "shin")   # links shown (no arms, head or feet: at hip pitch +45 the foot hides the hip from behind)


def owner_scene(body, man):
    from checks import core as CC
    sc = scene(body, name=f"scene-{CC.sha(man)[:12]}-s{SHELL_FACES}.npz")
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


def step_owner(args):
    """The owner's six annotated camera setups of 2026-11-25 on the current pieces and the selected body (parts in their
    own colours, the pieces light), orthographic -> ART/renders/owner-views.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    man = selected_manifest()
    body = load_body(man)
    sc = owner_scene(body, man)
    keys = [k for k in ("core", "R_hip", "L_hip") if (BREP["dir"] / f"{k}.brep").exists()]
    new = piece_items(pv(), piece_meshes(load_pieces(keys), 0.05, 0.1))
    crop = np.array(OWNER_CROP, float)
    fig, axs = plt.subplots(3, 3, figsize=(30, 31.5))
    for ax, (lab, dq, az, el) in zip(axs.flat, OWNER_VIEWS):
        q = {**body.standing, **dq}
        ax.imshow(ray_image(posed_items(body, sc, new, q, grey=False, arms=False), owner_dir((az, el)), crop, 900))
        ax.axis("off")
        ax.set_title(lab + "\n(R " + (", ".join(f"{k[2:]} {v:g}" for k, v in dq.items()) or "all joints 0") + ")", fontsize=17)
    plt.tight_layout()
    p = ART / "renders" / f"owner-views{args.tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=60)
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
           "robot/body/leg/package_complete_leg_hip.bom.yaml",   # the leg joint ranges the sliders and design poses use
           "robot/body/leg/thigh_shell.py", "robot/body/leg/thigh_shell.bom.yaml"]   # the thigh top edge fitted under the hip shell
THIGH_REPORT = ROOT / "artifacts/robot/body/leg/roll-flip/report.json"
THIGH_EDGE_BEFORE = {"-180": 190.3, "-90": 188.6, "+0": 188.4, "+90": 187.3, "+150": 192.4}   # top edge z before (source 52642cda6)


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
    new = _new_parts(q)
    pieces = load_pieces(tuple(new))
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


LIMITS = ("Form study: no screws, bosses or print split for the new pieces. Sized to the 151 library poses only (range-end "
          "and stress poses do not drive the form). The leg cavity under each moving piece is open below and to the front "
          "and back (the thigh swings there); at standing the space the thigh needs at hip pitch -85 / +45 stays empty in "
          "front of and behind the drum. The cap opening about each yaw axis (the yaw link's column, inside the torso) is the "
          "only other opening of the shells. Seam walls are 0.85 mm (2 lines of the 0.4 nozzle) to fit between the pitch "
          "case and the battery cells; the battery cradle is re-cut under them (step cradle). At the slot's inboard end the "
          "yaw-to-pitch bracket plate / arms and the pitch case end pass through the piece's walls (static fit, 0.3 mm). "
          "Edges are sharp (OpenCascade took none of the rim fillets). At hip yaw +-40 the piece's skin stands proud of the "
          "core's (the skin is not round about the yaw axis). Clearances are coarse point samples (about 0.7 mm apart), not exact B-rep.")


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
    rows_p = [_m(f"{n}: B-rep volume", v["brep_volume_mm3"], "mm3", f"{v['solids']} solid(s), {v['faces']} faces, valid {v['valid']}, "
                 f"link {v['owning_link']}") for n, v in pk["pieces"].items()]
    rows_p += [_m("Connector slot: inboard side / yoke", [q["X_S0"], YOKE_X[0], YOKE_X[1]], "mm (x)", "the slot runs from x "
                  f"{q['X_S0']:g} out through the skin; the yoke spans x {YOKE_X[0]:g}..{YOKE_X[1]:g} ({YOKE_X[1] - YOKE_X[0]:.1f} mm), the "
                  "yaw-to-pitch bracket arms hang down at x 54..60 and the roll case comes to 15.1 mm from the pitch axis at x 56..59"),
               _m("Drum wall (inner / outer radius about the pitch axis)", [form["drum_mm"]["inner"], q["R_DO"]], "mm",
                  f"pitch case corners 13.31, roll servo case 15.67 (library, inboard of the slot): gaps {form['drum_mm']['gap_inside']} / "
                  f"{form['drum_mm']['gap_outside']}"),
               _m("Seam walls (piece / gap / core)", [q["WS"], q["G"], q["WS"]], "mm",
                  f"radii about the yaw axis {form['seam_walls_mm']['piece']} / {form['seam_walls_mm']['core']}; yaw-link parts reach 45.4, cells 48.3")]
    aft = te["top_edge_z"]
    rows_f = [_m(f"Thigh top edge at {k} deg (0 outboard, -90 front, +90 back, 180 inboard)", aft.get(k, aft.get(k.replace("+150", "+135"))),
                 "mm (z)", f"was {v:g}") for k, v in THIGH_EDGE_BEFORE.items() if k in aft]
    rows_f += [_m("Thigh top edge range", te["top_edge_range_z"], "mm (z)", "3 harmonics; peak / dip caps "
                  f"{te['top_edge_limits']['peak_above_mean_mm']} / {te['top_edge_limits']['dip_below_mean_mm']} mm"),
               _m("Battery cradle material in the seam walls (to re-cut)", cr["lost"]["volume_mm3"], "mm3",
                  f"of {cr['volume_mm3']:g}; |x| {cr['lost'].get('abs_x')}, z {cr['lost'].get('z')}, at most {cr['lost'].get('max_depth_mm')} mm deep")]
    rend = [ART / "renders" / "owner-views.png", ART / "renders" / "kit-views.png"]
    posed = [(lab, PUB / f"posed-{slug}.glb") for lab, slug, _ in q["PUB_POSES"]]
    data = [PUB / "report.json", PUB / "body.json", PUB / "pelvis-shell-parts.step", ART / "clearance.json", ART / "cradle.json"] + \
        [PUB / "parts" / f"{n}.{e}" for n, _, _ in new.values() for e in ("step", "npz")]
    slug = lambda f: _rel(f).replace("/", "-").replace(".", "-").replace("_", "-").lower()  # noqa: E731
    sid, title = q["PUB_STUDY_ID"], q["PUB_TITLE"]
    assets = ([{"id": "neutral", "title": "Complete body with the pelvis shell core and hip pieces (neutral)", "kind": "model",
                "path": _rel(PUB / "assembly.glb")}]
              + [{"id": slug(f), "title": lab, "kind": "model", "path": _rel(f)} for lab, f in posed]
              + [{"id": slug(f), "title": f.stem.replace("-", " "), "kind": "image", "path": _rel(f)} for f in rend if f.exists()]
              + [{"id": slug(f), "title": f.name, "kind": "data", "path": _rel(f)} for f in data])
    one = ("One closed calm skin for torso and pelvis (one B-spline surface), cut along seams of revolution about each hip yaw "
           "axis into a fixed core and two yaw-turning pieces; each shell closes in itself with its own seam wall (0.85 mm, a "
           "0.45 mm hairline between), so at any yaw nothing inside shows. Each moving piece closes under its pitch motor with "
           f"a drum about the pitch axis (radius {q['R_DO']:g}); its only opening is the connector slot for the yellow "
           f"pitch-to-roll yoke (an arch about the pitch axis from x {q['X_S0']:g} out). The thigh swings in the "
           "cavity under the piece (front and back ceilings sized to the 151 library poses). The thigh shells' top edge is "
           "fitted under both.")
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
             image_groups=[{"title": "Owner's camera setups (2026-11-25)", "images": [
                 {"path": _rel(rend[0]), "caption": "The owner's annotated views of 2026-11-25 with the same joint values, plus standing "
                                                    "front + side and hip yaw +40 / -40 at part height"}]}]),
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
                "parts_path": _rel(PUB / "body.json"), "step_path": _rel(PUB / "pelvis-shell-parts.step"), "report_path": _rel(PUB / "report.json"),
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
    ap.add_argument("step", choices=["uncut", "inside", "build", "pieces", "clear", "kit", "owner", "cradle", "why",
                                     "conflict", "package", "record"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--px", type=int, default=1100, help="conflict: ray grid size per panel (longest side)")
    ap.add_argument("--dpi", type=int, default=200, help="conflict: saved dpi (18 x 7.4 in)")
    ap.add_argument("--rims", action="store_true", help="build: try the rim rounds (OpenCascade took 0 of 264 edges in 15 min on 2026-11-25: off by default)")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a what-if variant (own B-rep folder, see --tag)")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        try:
            P[k] = float(v)
        except ValueError:
            P[k] = v
    if a.set:
        BREP["dir"] = SCR / f"brep{a.tag}"
    t = time.time()
    {"uncut": step_uncut, "inside": step_inside, "build": step_build, "pieces": step_pieces, "clear": step_clear, "kit": step_kit, "owner": step_owner, "cradle": step_cradle, "why": step_why,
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
