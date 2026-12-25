"""B-rep helpers of the body builders (OpenCASCADE via OCP).

The solid helpers of the design kit (design_kit.occ_ops) under the name the builders import, and a rigid transform.
"""
from __future__ import annotations

import sys
from pathlib import Path

from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Trsf

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body"))
import bom_config as BOM_CONFIG  # noqa: E402
from design_kit.occ_ops import (  # noqa: E402
    box, common, cut, cut_many, cylinder, fuse, largest_solid, mirror_x,
    n_solids, solids, translate, unify, valid, volume,
)


def transform(s, T4):
    """Apply a 4x4 rigid transform (numpy) to a shape."""
    t = gp_Trsf()
    t.SetValues(*[float(T4[i][j]) for i in range(3) for j in range(4)])
    return BRepBuilderAPI_Transform(s, t, True).Shape()
