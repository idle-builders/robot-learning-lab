"""The hip roll servo case turned about its own shaft, for owner_case_views.py. The sheets that compared the ways to flip it
(D-12, 2026-11-16) are in Git history before 2026-12-25.
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import kit  # noqa: E402
from leg_motion import library_poses, solid  # noqa: E402

OUT = HERE / "drawing-sheets"
CASE = "R_roll_servo_case_reference"
AXIS_X, AXIS_Z = 56.0, 190.0


def Ry(deg, px, pz):
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.array([px, 0, pz]) - R @ np.array([px, 0, pz])
    return T


def case_mesh(body, turn, dz):
    m = solid(body, CASE).copy()
    T = Ry(turn, AXIS_X, AXIS_Z)            # turn about its own shaft (the roll axis) so the body hangs down
    m.apply_transform(T)
    m.apply_translation([0, 0, dz])
    return m
