"""The manifest, output folder and part meshes owner_case_views.py draws from ($HIP_MANIFEST names the manifest). The cut
sheets this file drew (T-czv2d8, 2026-11-16) are in Git history before 2026-12-25.
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import kit  # noqa: E402

SHELL_PASS = kit.ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
# HIP_MANIFEST=<path> renders another manifest, e.g. the roll-flip variant (assembly-parts-roll-flip.json, T-fs5v6d)
if os.environ.get("HIP_MANIFEST"):
    SHELL_PASS = kit.ROOT / os.environ["HIP_MANIFEST"]
OUT = HERE / "drawing-sheets" / ("roll-flip" if os.environ.get("HIP_MANIFEST") else "")


def side(x):
    return np.array([[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, x], [0, 0, 0, 1]], float)


# owner 2026-11-16: the torso shell ends where the two core parts meet: the spine chassis (stage 1, z 266-388) sits
# on the lower-pelvis battery cradle (stage 2, z 209-276); the cut is at the middle of their 10 mm overlap
CORE_CUT_Z = 271.0
TORSO_SHELLS = ("center_front_shell", "center_back_shell")


def mesh(body, n):
    p = body.parts[n]
    if n in TORSO_SHELLS:
        import trimesh
        return trimesh.intersections.slice_mesh_plane(body.mesh(n), [0, 0, 1], [0, 0, CORE_CUT_Z])
    if p.get("role") == "body_shell":
        return body.mesh(n)                 # shell-pass shells at full resolution
    return kit._mesh(body, n, 20000)
