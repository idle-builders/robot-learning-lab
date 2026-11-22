"""Shared loading for the hip-section option drawings (T-5hh75w step 1, drawings and numbers only, no CAD).

Reads the selected body from the main checkout (read-only), takes the true-shape solids of the parts around the hip
(checks core.screen_solid) and the library poses (checks core.pose_set 'library'). Scratch lives in main's
.cache/work/hip-section/. Run with the main checkout as cwd and its .venv (see run commands in the sheet scripts).
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

MAIN = Path("/Users/tg/Development/robot-learning-lab")
sys.path.insert(0, str(MAIN / "robot/body"))
sys.path.insert(0, str(MAIN / "robot/body/checks"))
from checks import core  # noqa: E402

MANIFEST = MAIN / "artifacts/robot/body/arm/shoulder-clevis/shells/assembly-parts-shoulder-u-shells.json"
SCRATCH = MAIN / ".cache/work/hip-section"
C_PITCH = np.array([0.0, 2.0, 219.0])      # a point on the pitch axis (axis along x)
HIP_C = {"R": np.array([59.0, 2.0, 219.0]), "L": np.array([-59.0, 2.0, 219.0])}
ROLL_PT = {"R": np.array([56.0, 2.0, 190.0]), "L": np.array([-56.0, 2.0, 190.0])}

STATIC = ["center_front_shell", "center_back_shell", "combined__stage2_lower_pelvis_battery_cradle",
          "combined__stage1_center_torso_spine_chassis", "combined__stage3_front_power_electronics_carrier",
          "Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R",
          "Honeycomb_Fin_08_Lower_Pelvis_L", "Honeycomb_Fin_09_Lower_Pelvis_R",
          "lower__R_yaw_servo_case_reference", "lower__L_yaw_servo_case_reference"]
LEG = {  # per side: group -> part names ({s} = R or L)
    "yaw": ["{s}_hip_yaw_to_pitch_combined", "{s}_hip_pitch_ST3025_case", "{s}_yaw_upper_horn_reference"],
    "pitch": ["{s}_hip_pitch_ST3025_output", "{s}_hip_pitch_to_roll_roll_flip", "{s}_roll_upper_horn_reference",
              "{s}_roll_passive_idler_reference"],
    "thigh": ["{s}_thigh_shell_front", "{s}_thigh_shell_back", "{s}_thigh_roll_flip", "{s}_roll_servo_case_reference",
              "{s}_knee_ST3025_case"],
    "shin": ["{s}_shin_front_hard_cover", "{s}_shin_back_hard_cover"],
}
LINK = {"yaw": "{s}_yaw_link", "pitch": "{s}_pitch_link", "thigh": "{s}_roll_link", "shin": "{s}_shin"}


def load():
    """-> body, parts {name: dict(mesh=closed solid (standing, manifest frame), link, group, side, pts=surface samples)}"""
    body = core.load_body(MANIFEST)
    names = [(n, "static", "torso", None) for n in STATIC]
    for s in "RL":
        for g, ns in LEG.items():
            names += [(n.format(s=s), g, LINK[g].format(s=s), s) for n in ns]
    parts = {}
    for n, g, link, s in names:
        if n not in body.parts:
            print("missing", n)
            continue
        m, how = core.screen_solid(body, n, set())
        m = m.copy()
        pts = m.sample(2500 if "shell" in n and g != "static" else 1500)
        parts[n] = dict(mesh=m, link=link, group=g, side=s, pts=pts, how=how)
    return body, parts


def poses(body):
    """library poses [(name, family, q)] of the R leg (core.pose_set); the L leg stays standing."""
    return core.pose_set(body, "library")


def moved(body, parts, name, q):
    p = parts[name]
    T = body.link_T(p["link"], q)
    return T


def pose_pts(body, parts, name, q, key="pts"):
    T = body.link_T(parts[name]["link"], q)
    P = parts[name][key]
    return P @ T[:3, :3].T + T[:3, 3]


# ------------------------------------------------------------------------------------------------ cuts
CUTS = {  # name -> (point on plane, normal, 2D axes (a, b) as unit 3D vectors, labels)
    "front y=2": (np.array([0, 2.0, 0]), np.array([0, 1.0, 0]), (np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), "x (mm), +x robot right"),
    "side x=59": (np.array([59.0, 0, 0]), np.array([1.0, 0, 0]), (np.array([0, -1.0, 0]), np.array([0, 0, 1.0])), "forward -y (mm)"),
    "side x=36": (np.array([36.0, 0, 0]), np.array([1.0, 0, 0]), (np.array([0, -1.0, 0]), np.array([0, 0, 1.0])), "forward -y (mm)"),
    "plan z=220": (np.array([0, 0, 220.0]), np.array([0, 0, 1.0]), (np.array([1.0, 0, 0]), np.array([0, -1.0, 0])), "x (mm); up = forward (-y)"),
}


def section_polys(mesh, cut):
    """2D shapely polygons of mesh cut by CUTS[cut] (in the cut's (a, b) axes)."""
    from shapely.geometry import Polygon
    o, nrm, (a, b), _ = CUTS[cut]
    s = mesh.section(plane_origin=o, plane_normal=nrm)
    if s is None:
        return []
    out = []
    for c in s.discrete:
        P = np.c_[(c - o) @ a, (c - o) @ b]
        if len(P) > 3:
            g = Polygon(P).buffer(0)
            if not g.is_empty:
                out.append(g)
    return out


def posed_mesh(body, parts, name, q):
    T = body.link_T(parts[name]["link"], q)
    m = parts[name]["mesh"].copy()
    m.apply_transform(T)
    return m
