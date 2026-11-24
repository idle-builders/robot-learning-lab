"""Core + hip shell form, started over (Idle T-5hh75w, look step): ONE closed calm outer surface for torso and pelvis, then cut
into the fixed core and the two hip-yaw pieces along seam surfaces of revolution about the hip yaw axes.

Frame: +X right, -Y front, +Z up, mm (manifest). Every surface is closed-form; the B-rep skin is ONE bicubic B-spline surface
(periodic around, poles at top and bottom) interpolating exact sections of it (within 0.04 mm of the closed form).

  skin     plan section at height z: superellipse |x / A|^n + |(y - Yc) / B|^n = 1 (symmetric in x and about Yc).
           A, B, Yc: each one natural cubic spline in z through a few control values (S_Z; A_V, B_V, Y_V), times an end
           factor at the top and one at the bottom: e(t) = (1 - t^p)^(1/p), t from 0 where the rounding starts to 1 at the
           pole, so the sides roll over smoothly into the top (Z_TOP) and under into the seat (Z_BOT). n is a smootherstep
           blend between the chest and the seat. Rows are spaced along the meridian arc length.
  openings neck (circle about z), shoulders (ellipse about x); per leg ONE opening in the moving piece: the sector about the
           hip pitch axis from O_TB (back) through the bottom to O_TF (front), outside the hub radius O_R0 (corners O_RK),
           outboard of x = O_X0 and inside the seam profile (so the core's seam edge is its crotch-side border); tool edges
           rounded O_RF; every wall edge of the cut pieces rounded RIM. Sized by step need: where the right leg's parts
           (library, 151 poses, yaw-link frame) cross the wall band (step why draws it).
  seam     per leg a superellipse of revolution about the hip yaw axis: rho(z) = S_A (1 - |(z - S_ZC) / S_C|^S_P)^(1/S_P)
           (constant gap G when the hip turns): hip piece = skin inside it, core = the rest.
  wall     inner skin = outer skin offset by WALL along the surface normal (grid points offset, same interpolation).

Steps (run from the worktree root under memguard; scratch in .cache/work/pelvis-form, renders in ART/renders):
  need | build | contact | why | pieces | uncut | inside | clear   [--set NAME=VALUE --tag=-name for a what-if variant]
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
P = {  # name: (value, unit, meaning)
    "Z_TOP": (391.4, "mm (z)", "top pole (top of the skin)"),
    "Z_BOT": (194.0, "mm (z)", "bottom pole (lowest point of the seat, between the legs)"),
    "S_Z": ([205.0, 230.0, 255.0, 285.0, 315.0, 350.0, 391.4], "mm (z)", "control heights of the side-view splines"),
    "A_V": ([81.0, 81.0, 81.5, 83.5, 86.0, 84.5, 85.0], "mm", "half width at S_Z (one natural cubic spline in z)"),
    "B_V": ([39.0, 41.0, 46.0, 52.0, 55.5, 54.5, 52.0], "mm", "half depth at S_Z (one natural cubic spline in z)"),
    "Y_V": ([7.0, 6.5, 5.0, 4.0, 5.0, 6.0, 7.0], "mm (y)", "section centre y at S_Z (one natural cubic spline in z)"),
    "N_UP": (2.25, "-", "plan superellipse exponent of the chest"),
    "N_LO": (2.2, "-", "plan superellipse exponent of the seat"),
    "Z_N0": (230.0, "mm (z)", "exponent blend, seat end"),
    "Z_N1": (300.0, "mm (z)", "exponent blend, chest end"),
    "ZT_A": (377.0, "mm (z)", "top rounding start of the half width (front view shoulder)"),
    "PT_A": (9.0, "-", "top rounding exponent, half width"),
    "ZT_B": (362.0, "mm (z)", "top rounding start of the half depth (side view)"),
    "PT_B": (3.2, "-", "top rounding exponent, half depth"),
    "ZB_A": (228.0, "mm (z)", "bottom rounding start of the half width (front view seat)"),
    "PB_A": (3.5, "-", "bottom rounding exponent, half width"),
    "ZB_B": (215.0, "mm (z)", "bottom rounding start of the half depth (side view seat)"),
    "PB_B": (2.5, "-", "bottom rounding exponent, half depth"),
    "WALL": (2.0, "mm", "printed shell wall (offset of the outer skin)"),
    # openings
    "R_NECK": (30.0, "mm", "neck opening radius (circle about z through (0, Y_NECK))"),
    "Y_NECK": (5.7, "mm (y)", "neck opening centre y"),
    "SH_Y": (8.9, "mm (y)", "shoulder opening centre y"),
    "SH_Z": (351.5, "mm (z)", "shoulder opening centre z"),
    "SH_A": (21.5, "mm", "shoulder opening half width (y)"),
    "SH_B": (26.0, "mm", "shoulder opening half height (z)"),
    # leg opening (right; left mirrored): one rounded outline in the moving piece, sized from the library sweep (step need)
    "O_TF": (40.0, "deg", "front edge of the leg opening: angle about the pitch axis from the top, + toward the front"),
    "O_TB": (-60.0, "deg", "back edge of the leg opening (same angle, negative = toward the back)"),
    "O_R0": (10.0, "mm", "hub: the opening keeps the skin within this radius of the pitch axis (side wall round the pitch output)"),
    "O_RK": (8.0, "mm", "corner round between the hub arc and the front / back edges (side view)"),
    "O_X0": (15.5, "mm (x)", "inner edge of the opening under the hip (plane x = O_X0)"),
    "O_W": (0.0, "mm", "opening bound inside the seam profile (0: the opening runs out to the seam, whose core edge is its crotch-side border)"),
    "O_RF": (9.0, "mm", "corner round of the opening's inner corners (tool edge fillet)"),
    "RIM": (0.9, "mm", "round on every opening's wall edge (outer and inner)"),
    # seam: superellipse of revolution about the hip yaw axis: rho(z) = S_A (1 - |(z - S_ZC) / S_C|^S_P)^(1 / S_P)
    "X_YAW": (59.0, "mm (x)", "hip yaw axis x (right; left mirrored)"),
    "Y_YAW": (2.0, "mm (y)", "hip yaw axis y"),
    "Y_P": (2.0, "mm (y)", "hip pitch axis y"),
    "Z_P": (219.0, "mm (z)", "hip pitch axis z"),
    "S_A": (56.5, "mm", "seam profile: largest radius about the yaw axis"),
    "S_ZC": (210.0, "mm (z)", "seam profile: height of the largest radius"),
    "S_C": (52.0, "mm", "seam profile: half height (top of the seam on the yaw axis at S_ZC + S_C)"),
    "S_P": (3.0, "-", "seam profile exponent (2 = ellipse, higher = straighter sides)"),
    "G": (0.6, "mm", "seam gap (hairline)"),
}


def pv(p=None):
    return {k: (v[0] if isinstance(v, tuple) else v) for k, v in (p or P).items()}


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


def ray_image(items, w, crop, px=640):
    """Orthographic ray-cast image looking along -w. items: [(trimesh posed, vertex normals posed, rgb)]. Smooth normals,
    key light from above-left of the viewer, soft fill, a little specular."""
    import trimesh
    w = np.asarray(w, float); w /= np.linalg.norm(w)
    up = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, w); right /= np.linalg.norm(right); up = np.cross(w, right)
    key = 0.65 * w + 0.6 * up - 0.45 * right; key /= np.linalg.norm(key)
    fill = 0.7 * w - 0.2 * up + 0.6 * right; fill /= np.linalg.norm(fill)
    M = trimesh.util.concatenate([m for m, _, _ in items])
    NV = np.vstack([n for _, n, _ in items])
    C = np.vstack([np.tile(c, (len(m.faces), 1)) for m, _, c in items])
    S = np.asarray(crop, float) @ np.c_[right, up]
    lo, hi = S.min(0), S.max(0)
    s = max(hi - lo) / px
    gx, gy = np.arange(lo[0], hi[0], s), np.arange(lo[1], hi[1], s)
    X, Y = np.meshgrid(gx, gy)
    o = X.ravel()[:, None] * right + Y.ravel()[:, None] * up + w * (np.abs(M.vertices @ w).max() + 50.0)
    tri, ray, loc = M.ray.intersects_id(o, np.tile(-w, (len(o), 1)), multiple_hits=False, return_locations=True)
    img = np.tile(np.array([0.965, 0.965, 0.955]), (len(o), 1))
    bc = trimesh.triangles.points_to_barycentric(M.triangles[tri], loc)
    nrm = np.einsum("ij,ijk->ik", bc, NV[M.faces[tri]]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    fn = M.face_normals[tri] * np.where(M.face_normals[tri] @ w < 0, -1.0, 1.0)[:, None]
    nrm *= np.sign(np.einsum("ij,ij->i", nrm, fn))[:, None]
    bad = nrm @ w < 0.02
    nrm[bad] = fn[bad]
    h = key + w; h /= np.linalg.norm(h)
    sh = 0.22 + 0.62 * np.clip(nrm @ key, 0, 1) + 0.2 * np.clip(nrm @ fill, 0, 1) + 0.08 * np.clip(nrm @ up, 0, 1)
    sp = 0.16 * np.clip(nrm @ h, 0, 1) ** 50
    img[ray] = np.clip(C[tri] * sh[:, None] + sp[:, None], 0, 1)
    return img.reshape(len(gy), len(gx), 3)[::-1]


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
    """Seam profile: radius about the hip yaw axis at height z (0 outside the profile's height range)."""
    t = np.clip(np.abs((np.asarray(z, float) - q["S_ZC"]) / (q["S_C"] + dr)), 0, 1)
    return (q["S_A"] + dr) * (1 - t ** q["S_P"]) ** (1 / q["S_P"])


def revolved(q, side, dr=0.0, n=90):
    """Solid of revolution about the hip yaw axis bounded by the seam profile grown by dr (radius and half height)."""
    bd = _bd()
    a, c, pp = q["S_A"] + dr, q["S_C"] + dr, q["S_P"]
    psi = np.linspace(-np.pi / 2, np.pi / 2, n)
    rho = a * np.abs(np.cos(psi)) ** (2 / pp)
    z = q["S_ZC"] + c * np.sign(np.sin(psi)) * np.abs(np.sin(psi)) ** (2 / pp)
    pts = [bd.Vector(float(r_), 0, float(z_)) for r_, z_ in zip(rho, z)]
    pts[0], pts[-1] = bd.Vector(0, 0, pts[0].Z), bd.Vector(0, 0, pts[-1].Z)
    crv = bd.Edge.make_spline(pts)
    ax = bd.Edge.make_line(pts[-1], pts[0])
    face = bd.Face(bd.Wire([crv, ax]))
    sol = bd.Solid.revolve(face, 360, bd.Axis((0, 0, 0), (0, 0, 1)))
    return sol.translate((side * q["X_YAW"], q["Y_YAW"], 0))


def opening_tool(q, side=+1):
    """Leg opening of one moving piece: the sector about the pitch axis from O_TB (back) through the bottom to O_TF (front),
    outside the hub radius O_R0 (hub corners rounded O_RK), outboard of the plane x = O_X0, and inside the seam profile
    shrunk by the rim O_W; the tool's inner edges are rounded O_RF (so the outline on the skin is one rounded loop)."""
    bd = _bd()
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    yc, zc = q["Y_P"], q["Z_P"]

    def P(th, r):
        return (yc - r * np.sin(np.radians(th)), zc + r * np.cos(np.radians(th)))
    th = np.linspace(q["O_TF"], 360 + q["O_TB"], 40)
    with bd.BuildSketch() as sk:                        # local (u, v) = world (y, z)
        with bd.Locations((yc, zc)):
            bd.Circle(130)
            bd.Circle(q["O_R0"], mode=bd.Mode.SUBTRACT)
        bd.Polygon(*([(yc, zc)] + [P(t, 300) for t in th]), align=None, mode=bd.Mode.INTERSECT)
        corners = [v for v in sk.vertices() if abs(np.hypot(v.X - yc, v.Y - zc) - q["O_R0"]) < 1e-3]
        bd.fillet(corners, q["O_RK"])
    face = sk.sketch.faces()[0].moved(bd.Plane.YZ.location).translate((q["O_X0"], 0, 0))
    sec = bd.Solid.extrude(face, bd.Vector(160, 0, 0))
    tool = boolean("common", sec, [revolved(q, +1, -q["O_W"])]).solids()
    tool = max(tool, key=lambda s_: s_.volume)
    edges = [e for e in tool.edges() if e.center().X < 100 and e.length > 1.0 and
             not abs(np.hypot(e.center().Y - yc, e.center().Z - zc) - 130) < 1]
    inner = [e for e in edges if abs(e.center().X - q["O_X0"]) < 1e-3 or
             (e.center().X > q["O_X0"] + 1e-3 and _on_rev(q, e.center(), -q["O_W"]))]
    tool, n = fillet_greedy(tool, inner, q["O_RF"])
    print(f"  opening tool: {n} of {len(inner)} inner edges rounded")
    return tool if side > 0 else tool.mirror(bd.Plane.YZ)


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
    out = tryf(edges)
    if out is not None:
        return out, len(edges)
    ok = []
    for e in edges:
        if tryf(ok + [e]) is not None:
            ok.append(e)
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


def round_rims(shape, r):
    """Round every wall edge an opening left (outer and inner): all edges of the hollow skin that are not the B-spline
    surface's own closure seam or poles."""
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
        es.append(e)
    out, n = fillet_greedy(shape, es, r)
    return out, f"{n} of {len(es)}"


def build(q=None, log=print, rims=True):
    """-> dict of solids: 'skin' (outer, uncut), 'core', 'R_hip', 'L_hip' (2 mm shells with every opening)."""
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
    out = {"skin": S}
    for s_, nm in ((+1, "R_hip"), (-1, "L_hip")):
        out[nm] = boolean("common", Ho, [revolved(q, s_, -q["G"] / 2)])
    out["core"] = boolean("cut", Ho, [revolved(q, +1, q["G"] / 2), revolved(q, -1, q["G"] / 2)])
    if rims:
        for k in ("core", "R_hip", "L_hip"):
            sol = max(out[k].solids(), key=lambda s_: s_.volume)
            out[k], n = round_rims(sol, q["RIM"])
            log(f"  {k}: {n} rim edges rounded {time.time() - t:.0f}s")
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


def leg_points(body, per_mm2=0.6):
    """Surface points of the right leg below the yaw link over the library poses, in the yaw-link frame (cached)."""
    f = SCR / "legpts.npz"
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
    return leg_points(body)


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
    return ((th >= q["O_TF"] + dth) & (th <= 360 + q["O_TB"] - dth) & (r >= q["O_R0"] + margin) & (X[:, 0] >= q["O_X0"] + margin)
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
    pieces = build()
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


def step_contact(args):
    """The owner sheet: the cut pieces at standing (front / side / back / 3/4) and in the four poses, plain light grey."""
    body = load_body()
    sc = scene(body)
    pieces = load_pieces(("core", "R_hip", "L_hip"))
    ms = piece_meshes(pieces, 0.03, 0.08)
    cut = {k: (ms[k], LINK[k], NEWC) for k in ("core", "R_hip", "L_hip")}
    crop = np.array([[x, y, z] for x in (-120, 120) for y in (-85, 85) for z in (120, 410)], float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(24, 15.5))
    for k, (lab, dq, w) in enumerate(POSES):
        q = {**body.standing, **dq}
        img = ray_image(posed_items(body, sc, cut, q, arms=abs(np.asarray(w, float)[0]) < 0.9), w, crop, 900)
        ax = axs.flat[k]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lab, fontsize=15)
    plt.tight_layout()
    p = ART / "renders" / f"contact{args.tag}.png"
    plt.savefig(p, dpi=75)
    print(p)


def step_why(args):
    """Drawing: the uncut skin, red where the right leg (library, 151 poses) passes through the 2 mm wall (+2 mm), mirrored
    for the left; amber where the skin lies within 48 mm of the hip yaw axis between z 206 and 256 is NOT (cells 08 / 09
    limit how far the yaw-turning piece may reach there)."""
    import trimesh
    q = pv()
    body = load_body()
    sc = scene(body)
    P = leg_points(body)[0]
    G, H, _ = skin_hits(q, P, nu=220, nv=200)
    # mirror: grid column u <-> the column at x -> -x (u -> pi - u)
    nu = G.shape[1]
    j = (nu // 2 - np.arange(nu)) % nu
    Hm = H | H[:, j]
    m = skin_mesh(q, nu=220, nv=200)
    V = m.vertices
    hv = np.zeros(len(V), bool)
    hv[: (G.shape[0] - 2) * nu] = Hm[1:-1].ravel()
    fh = hv[m.faces].any(1)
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


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["uncut", "inside", "build", "pieces", "clear", "contact", "need", "why"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a what-if variant (own B-rep folder, see --tag)")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        P[k] = (float(v),) + tuple(P[k][1:])
    if a.set:
        BREP["dir"] = SCR / f"brep{a.tag}"
    t = time.time()
    {"uncut": step_uncut, "inside": step_inside, "build": step_build, "pieces": step_pieces, "clear": step_clear, "contact": step_contact, "need": step_need, "why": step_why}[a.step](a)
    print(f"{time.time() - t:.0f}s")



# ------------------------------------------------------------------------------------------------------------ B-rep
def _bd():
    import build123d as bd
    return bd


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
