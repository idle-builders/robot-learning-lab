"""Core + hip shell form, started over (Idle T-5hh75w, look step): ONE closed calm outer surface for torso and pelvis, then cut
into the fixed core and the two hip-yaw pieces along seam surfaces of revolution about the hip yaw axes.

Frame: +X right, -Y front, +Z up, mm (manifest). Every surface is closed-form; the B-rep skin is ONE bicubic B-spline surface
(periodic around, poles at top and bottom) interpolating exact sections of it (within 0.04 mm of the closed form).

  skin     plan section at height z: superellipse |x / A|^n + |(y - Yc) / B|^n = 1 (symmetric in x and about Yc).
           A, B, Yc: each one natural cubic spline in z through a few control values (S_Z; A_V, B_V, Y_V), times an end
           factor at the top and one at the bottom: e(t) = (1 - t^p)^(1/p), t from 0 where the rounding starts to 1 at the
           pole, so the sides roll over smoothly into the top (Z_TOP) and under into the seat (Z_BOT). n is a smootherstep
           blend between the chest and the seat. Rows are spaced along the meridian arc length.
  openings neck (circle about z), shoulders (ellipse about x), legs: one tool for both legs: everything below the plane
           z = Z_LEG + K_LEG (Y_YAW - y) (it rises toward the front where the thigh swings up) except the keel between the
           legs, a U seen from the front (sides x = +-K_A, half-ellipse bottom K_B below K_Z); keel sides meet the plane in a
           rolling-ball round R_LC. Sized from the library sweep of the thigh, connector, roll parts and shin.
  seam     per leg a sphere about a point on the hip yaw axis (X_YAW, Y_YAW, Z_S), radius R_S (a surface of revolution about
           the yaw axis, so the hip piece turns inside the core at a constant gap G): hip piece = skin inside it, core = the
           rest. R_S / Z_S are bounded by the fixed internals the hip piece sweeps past at hip yaw +-40 (chassis, cells 05).
  wall     inner skin = outer skin offset by WALL along the surface normal (grid points offset, same interpolation).

Steps (run from the worktree root under memguard; scratch in .cache/work/pelvis-form, renders in ART/renders):
  build | contact | pieces | uncut | inside | clear   [--set NAME=VALUE --tag=-name for a what-if variant]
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
    "ZB_A": (262.0, "mm (z)", "bottom rounding start of the half width (front view seat)"),
    "PB_A": (3.4, "-", "bottom rounding exponent, half width"),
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
    "K_A": (13.2, "mm", "keel half width (leg opening inner edges, x = +-K_A)"),
    "K_Z": (220.0, "mm (z)", "keel: height where the straight sides turn into the half-ellipse bottom (cell 08 axis)"),
    "K_B": (17.0, "mm", "keel: depth of the half-ellipse bottom below K_Z"),
    "Z_LEG": (245.0, "mm (z)", "leg opening plane height above the hip yaw axis (y Y_YAW)"),
    "K_LEG": (0.28, "-", "leg opening plane rise toward the front (dz / -dy)"),
    "R_LC": (22.0, "mm", "leg opening corner round (between the plane and the keel side)"),
    # seam
    "X_YAW": (59.0, "mm (x)", "hip yaw axis x (right; left mirrored)"),
    "Y_YAW": (2.0, "mm (y)", "hip yaw axis y"),
    "Z_S": (225.0, "mm (z)", "seam sphere centre height on the yaw axis"),
    "R_S": (48.0, "mm", "seam sphere radius"),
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


def leg_tools(q):
    """Both leg openings as one tool: everything below the plane z = Z_LEG + K_LEG (Y_YAW - y) except the keel between the
    legs, whose outline seen from the front is a U: straight sides x = +-K_A above K_Z and a half ellipse below (half
    width K_A, depth K_B), extruded along y. The keel sides meet the plane in a rolling-ball round R_LC."""
    bd = _bd()
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    a = np.degrees(np.arctan(q["K_LEG"]))
    big = _box(-300, 300, -200, 200, -300, 0)
    big = big.rotate(bd.Axis((0, 0, 0), (1, 0, 0)), -a).translate((0, q["Y_YAW"], q["Z_LEG"]))
    ka, kb, kz = q["K_A"], q["K_B"], q["K_Z"]
    side = _box(-ka, ka, -250, 250, kz, kz + 300)
    ell = bd.Solid.make_cylinder(ka, 500, bd.Plane(origin=(0, -250, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)))
    ell = bd.scale(ell, (1.0, 1.0, kb / ka)).translate((0, 0, kz))
    keel = boolean("fuse", side, [ell]).solids()[0]
    t = boolean("cut", big, [keel]).solids()[0]
    def on_plane(c):
        return abs((c.Z - q["Z_LEG"]) - q["K_LEG"] * (q["Y_YAW"] - c.Y)) < 1e-3
    edges = [e for e in t.edges() if abs(abs(e.center().X) - ka) < 1e-3 and on_plane(e.center())]
    mk = BRepFilletAPI_MakeFillet(t.wrapped)
    for e in edges:
        mk.Add(float(q["R_LC"]), e.wrapped)
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError("leg tool fillet failed")
    return bd.Solid(mk.Shape())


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


def seam_ball(q, side=+1, dr=0.0):
    bd = _bd()
    return bd.Solid.make_sphere(q["R_S"] + dr).translate((side * q["X_YAW"], q["Y_YAW"], q["Z_S"]))


def build(q=None, log=print):
    """-> dict of solids: 'skin' (outer, uncut), 'core', 'R_hip', 'L_hip' (2 mm shells with every opening)."""
    q = q or pv()
    t = time.time()
    S = skin_solid(q)
    Si = skin_solid(q, q["WALL"])
    H = boolean("cut", S, [Si])
    log(f"  hollow skin {time.time() - t:.0f}s")
    tools = [neck_tool(q), shoulder_tool(q, +1), shoulder_tool(q, -1), leg_tools(q)]
    Ho = boolean("cut", H, tools)
    log(f"  openings {time.time() - t:.0f}s")
    out = {"skin": S}
    for s, nm in ((+1, "R_hip"), (-1, "L_hip")):
        out[nm] = boolean("common", Ho, [seam_ball(q, s, -q["G"] / 2)])
    out["core"] = boolean("cut", Ho, [seam_ball(q, +1, q["G"] / 2), seam_ball(q, -1, q["G"] / 2)])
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


POSES = [  # (label, joint deltas, view)
    ("standing, front", {}, VIEWS["front"]), ("standing, side", {}, VIEWS["side"]), ("standing, back", {}, VIEWS["back"]),
    ("standing, 3/4", {}, VIEWS["3/4"]),
    ("R hip yaw 30, 3/4", {"R_hip_yaw": 30.0}, VIEWS["3/4"]),
    ("climb step (R -85 / -30 / 30, knee 95), 3/4", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0, "R_knee": 95.0}, VIEWS["3/4"]),
    ("deep squat (both -85, knees 95), 3/4", {"R_hip_pitch": -85.0, "L_hip_pitch": -85.0, "R_knee": 95.0, "L_knee": 95.0}, VIEWS["3/4"]),
    ("legs out (roll -25 both), front", {"R_hip_roll": -25.0, "L_hip_roll": -25.0}, VIEWS["front"]),
    ("R pitch 45, roll -24, back", {"R_hip_pitch": 45.0, "R_hip_roll": -24.0}, VIEWS["3/4 back"]),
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
    """Contact sheet: the uncut skin (front, side, 3/4) and the cut pieces at standing and in the poses, plain grey."""
    body = load_body()
    sc = scene(body)
    pieces = load_pieces(("skin", "core", "R_hip", "L_hip"))
    ms = piece_meshes(pieces)
    skin = {"skin": (ms["skin"], "torso", NEWC)}
    cut = {k: (ms[k], LINK[k], NEWC) for k in ("core", "R_hip", "L_hip")}
    crop = np.array([[x, y, z] for x in (-125, 125) for y in (-85, 85) for z in (150, 410)], float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    jobs = [("uncut skin, front", {}, VIEWS["front"], skin), ("uncut skin, side", {}, VIEWS["side"], skin),
            ("uncut skin, 3/4", {}, VIEWS["3/4"], skin)] + [(lab, dq, w, cut) for lab, dq, w in POSES]
    fig, axs = plt.subplots(3, 4, figsize=(20, 17))
    for k, (lab, dq, w, new) in enumerate(jobs):
        q = {**body.standing, **dq}
        img = ray_image(posed_items(body, sc, new, q, arms=abs(np.asarray(w, float)[0]) < 0.9), w, crop, 700)
        ax = axs.flat[k]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lab, fontsize=12)
    for ax in list(axs.flat)[len(jobs):]:
        ax.axis("off")
    plt.tight_layout()
    p = ART / "renders" / f"contact{args.tag}.png"
    plt.savefig(p, dpi=80)
    print(p)


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["uncut", "inside", "build", "pieces", "clear", "contact"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: a what-if variant (own B-rep folder, see --tag)")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        P[k] = (float(v),) + tuple(P[k][1:])
    if a.set:
        BREP["dir"] = SCR / f"brep{a.tag}"
    t = time.time()
    {"uncut": step_uncut, "inside": step_inside, "build": step_build, "pieces": step_pieces, "clear": step_clear, "contact": step_contact}[a.step](a)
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
