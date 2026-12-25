"""The library of realistic whole-leg poses (A-11) with the paths from standing into them, every combination of the target
ranges (A-12), and closed meshes of the parts. The checks and shell builders sweep the leg over these (Idle T-czv2d8). The
motion sheets this file drew are in Git history before 2026-12-25.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import kit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("leg-motion")   # configured values: robot/body/hip-shell/sections/leg_motion.bom.yaml config:

SOLIDS = kit.ROOT / ".cache/work/hip-shell/solids"
VOX = 0.75
C = np.array([59.0, 2.0, 219.0])
J = CFG["J"]

# A-11: realistic whole-leg poses, (pitch, roll, yaw, knee) in deg; pitch < 0 = flexion, roll < 0 = leg out,
# yaw > 0 = right toes out (measured: yaw +30 moves the toe to +x), knee > 0 = bent. Both yaw signs where the motion
# can go either way. Left leg stays standing (A-13).
LIBRARY = {k: list(v) for k, v in CFG["LIBRARY"].items()}
KEY = CFG["KEY"]
STEPS = 5          # path from standing into each pose, joint-space interpolation
# A-12: every combination of the target ranges (conservative bound)
GRID = list(itertools.product(*CFG["GRID_AXES"]))


def library_poses():
    out = [("standing", (0, 0, 0, 0), True)]
    for fam, ps in LIBRARY.items():
        for p in ps:
            for k in range(1, STEPS + 1):
                out.append((fam, tuple(np.array(p, float) * k / STEPS), k == STEPS))
    return out


def solid(body, n):
    """Closed mesh of a part (voxel-filled when the CAD mesh is open), cached on disk."""
    p = body.parts[n]
    tag = kit.mesh_tag(p)                  # the file's own sha256, not the manifest's (stale after an in-place rebuild)
    f = SOLIDS / f"{n}-{tag}.npz"
    if f.exists():
        d = np.load(f); return trimesh.Trimesh(d["v"], d["f"], process=False)
    m = kit._mesh(body, n, 6000)
    if not m.is_watertight:
        from scipy.ndimage import binary_closing, binary_fill_holes
        from skimage.measure import marching_cubes
        full = body.mesh(n)
        lo = full.bounds[0] - 2 * VOX; shape = np.ceil((full.bounds[1] - lo) / VOX).astype(int) + 3
        pts = np.vstack([full.sample(int(min(3e6, max(5e4, full.area / (0.35 * VOX) ** 2)))), full.vertices])
        idx = np.clip(np.round((pts - lo) / VOX).astype(int), 0, shape - 1)
        g = np.zeros(shape, bool); g[tuple(idx.T)] = True
        g = binary_fill_holes(binary_closing(g, iterations=1))
        v, fc, _, _ = marching_cubes(np.pad(g, 1).astype(np.float32), 0.5)
        m = trimesh.Trimesh((v - 1) * VOX + lo, fc, process=True)
        if len(m.faces) > 8000:
            m = m.simplify_quadric_decimation(face_count=8000)
        if not m.is_watertight:
            m = m.convex_hull
    SOLIDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, v=np.asarray(m.vertices), f=np.asarray(m.faces))
    return m
