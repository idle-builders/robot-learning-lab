"""Look sheets for the hip-section options (T-5hh75w step 1): the whole body in front, side and 3/4 view at standing, plus the
climb step and the deep squat from the library, with the fixed and moving pieces as simple placeholder skins (mesh, not CAD),
next to the sketch robot/shell/sketch/reference/sketch.png. A small numpy-free painter's-algorithm renderer (no GL needed).
Run from the main checkout under memguard:  .venv/bin/python -B <worktree>/.../hipsec_looks.py [O1 ...]
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hipsec_lib as C  # noqa: E402
import hipsec_measure as MS  # noqa: E402
import hipsec_options as O  # noqa: E402
import hipsec_sheets as SH  # noqa: E402
import hipsec_nested as N  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

SKETCH = C.MAIN / "robot/shell/sketch/reference/sketch.png"
MESHES = C.SCRATCH / "look-meshes"
FACES = 1800
F_COL, M_COL = np.array([0.16, 0.42, 0.42]), np.array([0.91, 0.35, 0.05])
LIGHT = np.array([-0.35, -0.6, 0.72]) / np.linalg.norm([-0.35, -0.6, 0.72])


def part_mesh(body, n):
    MESHES.mkdir(parents=True, exist_ok=True)
    f = MESHES / f"{n}.npz"
    if f.exists():
        d = np.load(f)
        return trimesh.Trimesh(d["v"], d["f"], process=False)
    m = body.mesh(n)
    if len(m.faces) > FACES:
        m = m.simplify_quadric_decimation(face_count=FACES)
    np.savez_compressed(f, v=np.asarray(m.vertices), f=np.asarray(m.faces))
    return m


def visible_parts(body):
    out = []
    for n, p in body.parts.items():
        if p.get("role") in ("fastener", "standard_fastener_reference", "fastener_proxy", "compression_limit_sleeves", "threaded_sleeve"):
            continue
        b = np.array(p["bounds_mm"])
        if p.get("role") == "body_shell" or (b[1][2] < 300 and abs(b[:, 0]).max() < 100 and b[0][2] > 100 and p["owning_link"] in
                                              ("torso", "R_pitch_link", "L_pitch_link", "R_yaw_link", "L_yaw_link", "R_roll_link", "L_roll_link")):
            out.append(n)
    return out


def view_matrix(kind):
    """rows: screen right, screen up, depth toward the camera."""
    if kind == "front":
        az = 0.0
    elif kind == "side":
        az = 90.0
    else:
        az = 35.0
    a = np.radians(az)
    # camera looks along +y at az 0 (from -y, the face side); az rotates the camera about z toward +x
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    toward = np.array([-np.sin(a), -np.cos(a), 0.0])
    up = np.array([0, 0, 1.0])
    return np.vstack([right, up, toward])


def render(ax, items, kind, lim):
    Rm = view_matrix(kind)
    polys, cols, depth = [], [], []
    for V, Fc, col, two in items:
        v = V @ Rm.T
        tri = v[Fc]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nl = np.linalg.norm(n, axis=1) + 1e-9
        n = n / nl[:, None]
        facing = n[:, 2]
        keep = np.ones(len(Fc), bool) if two else facing > -0.05
        nw = n @ Rm * 1.0
        shade = np.abs(nw @ LIGHT) if two else np.clip(nw @ LIGHT, 0, 1)
        sh = 0.35 + 0.65 * shade
        polys.append(tri[keep][:, :, :2]); cols.append(np.clip(col[None, :] * sh[keep, None], 0, 1)); depth.append(tri[keep][:, :, 2].mean(1))
    P = np.concatenate(polys); Cc = np.concatenate(cols); Dp = np.concatenate(depth)
    o = np.argsort(Dp)
    ax.add_collection(PolyCollection(P[o], facecolors=Cc[o], edgecolors="none", linewidths=0))
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")


def posed(body, meshes, q, cols, extra):
    items = []
    for n, m in meshes.items():
        p = body.parts[n]
        T = body.link_T(p["owning_link"], q)
        V = m.vertices @ T[:3, :3].T + T[:3, 3]
        items.append((V, m.faces, cols[n], False))
    for V, Fc, col, link in extra:
        T = body.link_T(link, q) if link != "torso" else np.eye(4)
        items.append((V @ T[:3, :3].T + T[:3, 3], Fc, col, True))
    return items


def main():
    body = C.core.load_body(C.MANIFEST)
    names = visible_parts(body)
    meshes = {n: part_mesh(body, n) for n in names}
    cols = {}
    for n in names:
        c = np.array(body.parts[n].get("color") or [150, 150, 150, 255], float)[:3] / 255
        cols[n] = c
    P = C.poses(body)
    pnames = [p[0] for p in P]
    idx = SH.pose_index(pnames)
    qs = {"standing": P[0][2], "climb step": P[idx[(-85.0, -30.0, -30.0, 95.0)]][2], "deep squat -85": P[idx[(-85.0, 0.0, 0.0, 95.0)]][2]}
    ang_rr = MS.core_outline({n: dict(mesh=body.mesh(n)) for n in ("center_front_shell", "center_back_shell")})
    opts = [a for a in sys.argv[1:] if a in O.OPTIONS] or [o for o in O.OPTIONS if o.startswith("O")]
    for opt in opts:
        if opt in N.NESTED:
            nums = json.load(open(SH.HERE / "numbers.json"))
            d = N.build(opt, [tuple(v) for v in nums[opt]["slits"]["list"]])
        else:
            d = O.build(opt, ang_rr)
        extra = []
        for key, col in (("F", F_COL), ("M", M_COL)):
            for sk in SH.plist(d[key]):
                m = SH.skin_mesh(sk, True)
                link = sk.link
                extra.append((m.vertices, m.faces, col, link))
                mv = m.vertices * [-1, 1, 1]
                extra.append((mv, m.faces[:, ::-1], col, link.replace("R_", "L_") if link != "torso" else "torso"))
        fig = plt.figure(figsize=(28, 20))
        ax = fig.add_subplot(2, 4, 1)
        ax.imshow(plt.imread(SKETCH)); ax.axis("off"); ax.set_title("sketch.png (reference look)", fontsize=14)
        full = ((-150, 150), (-10, 480))
        hip_lim = ((-95, 95), (130, 320))
        panels = [("front", "standing", full), ("side", "standing", ((-130, 130), (-10, 480))), ("3q", "standing", full),
                  ("front", "climb step", full), ("front", "deep squat -85", full),
                  ("front", "standing", hip_lim), ("3q", "standing", hip_lim)]
        for k, (kind, pose, lim) in enumerate(panels):
            ax = fig.add_subplot(2, 4, k + 2)
            items = posed(body, meshes, qs[pose], cols, extra)
            render(ax, items, kind, lim)
            ax.set_title(f"{kind.replace('3q', '3/4')}, {pose}" + ("  (hip close-up)" if lim is hip_lim else ""), fontsize=14)
        fig.suptitle(f"{opt}: {O.OPTIONS[opt]}.  Placeholder skins: teal = fixed piece, orange = moving piece (mesh, not CAD)", fontsize=16)
        out = SH.OUT / f"look-{opt}.png"
        fig.savefig(out, dpi=55, bbox_inches="tight")
        plt.close(fig)
        print(out, flush=True)


if __name__ == "__main__":
    main()
