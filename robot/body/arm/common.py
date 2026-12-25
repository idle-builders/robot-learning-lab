"""Shared source pins, paths, material models, compression sleeves, 3D bevels, and integrated hard-shell mounts for the 4-stage Arm FDM connector study."""
from pathlib import Path
import math
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("build-arm-connectors")   # configured values: robot/body/arm/build_arm_connectors.bom.yaml config:


STAGE_LINKS = CFG["STAGE_LINKS"]

STAGE_PART_BASENAMES = CFG["STAGE_PART_BASENAMES"]


# Exact kinematic frames and axes on the Right arm
N_YAW = np.array(CFG["N_YAW"], dtype=float)
V_YAW = np.array(CFG["V_YAW"], dtype=float)
W_YAW = np.array(CFG["W_YAW"], dtype=float)
A_YAW = np.column_stack([N_YAW, V_YAW, W_YAW])
P_ROLL = np.array(CFG["P_ROLL"], dtype=float)
P_YAW = np.array(CFG["P_YAW"], dtype=float)

_A20 = math.radians(20.0)
ROT_ROLL = np.column_stack([
    [0.0, 1.0, 0.0],
    [math.cos(_A20), 0.0, math.sin(_A20)],
    [math.sin(_A20), 0.0, -math.cos(_A20)],
])


MATERIALS = BOM_CONFIG.material_table(CFG["MATERIALS"])


def fillet_2d_face(f, r_default: float = 2.0, skip_xy=(), r_inner: float | None = None):
    """Fillet all non-tangent 2D vertices of an outer/inner planar Face before extrusion."""
    from build123d import Vector, fillet
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt

    if r_inner is None:
        r_inner = round(max(r_default * 1.45, r_default + 0.8), 3)

    w = f.outer_wire()
    eds = list(w.edges())
    outer_xy = []
    inner_xy = []
    for v in f.vertices():
        if any((v.X - sx) ** 2 + (v.Y - sy) ** 2 < 0.05 for sx, sy in skip_xy):
            continue
        v_eds = [
            e
            for e in eds
            if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())
        ]
        if len(v_eds) == 2:
            p0 = v_eds[0].position_at(
                0.05
                if (v_eds[0].vertices()[0].X - v.X) ** 2
                + (v_eds[0].vertices()[0].Y - v.Y) ** 2
                < 1e-6
                else 0.95
            )
            p1 = v_eds[1].position_at(
                0.05
                if (v_eds[1].vertices()[0].X - v.X) ** 2
                + (v_eds[1].vertices()[0].Y - v.Y) ** 2
                < 1e-6
                else 0.95
            )
            d0 = (p0 - Vector(v.X, v.Y, v.Z)).normalized()
            d1 = (p1 - Vector(v.X, v.Y, v.Z)).normalized()
            if (d0 + d1).length > 0.08:
                b_dir = (d0 + d1).normalized()
                pt_test = gp_Pnt(float(v.X + 0.15 * b_dir.X), float(v.Y + 0.15 * b_dir.Y), float(v.Z))
                clf = BRepClass_FaceClassifier(f.wrapped, pt_test, 1e-4)
                if clf.State() == TopAbs_IN:
                    outer_xy.append((v.X, v.Y))
                else:
                    inner_xy.append((v.X, v.Y))

    def _fillet_targets(face_in, target_xys: list[tuple[float, float]], radii_try: tuple[float, ...]):
        if not target_xys:
            return face_in
        w_cur = face_in.outer_wire()
        eds_cur = list(w_cur.edges())
        matched = [
            v
            for v in face_in.vertices()
            if any((v.X - tx) ** 2 + (v.Y - ty) ** 2 < 0.04 for tx, ty in target_xys)
            and len([e for e in eds_cur if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())]) == 2
        ]
        if not matched:
            return face_in
        for r_t in radii_try:
            try:
                res = fillet(matched, r_t)
                if res.faces():
                    return res.faces()[0]
            except Exception:
                pass
        f_work = face_in
        for tx, ty in target_xys:
            w_c = f_work.outer_wire()
            eds_c = list(w_c.edges())
            v_cand = [
                v
                for v in f_work.vertices()
                if (v.X - tx) ** 2 + (v.Y - ty) ** 2 < 0.04
                and len([e for e in eds_c if any((ev.X - v.X) ** 2 + (ev.Y - v.Y) ** 2 < 1e-6 for ev in e.vertices())]) == 2
            ]
            if not v_cand:
                continue
            for r_t in radii_try:
                try:
                    res = fillet(v_cand[0], r_t)
                    if res.faces():
                        f_work = res.faces()[0]
                        break
                except Exception:
                    pass
        return f_work

    cur_f = _fillet_targets(f, inner_xy, (r_inner, r_default, r_default * 0.75, 1.2, 0.8))
    cur_f = _fillet_targets(cur_f, outer_xy, (r_default, r_default * 0.8, 1.5, 1.2, 0.8))
    return cur_f


def extrude_xy_to_x(f_yz, x0: float, x1: float, sx: float = 1.0):
    """Extrude a 2D face sketched in (Y, Z) across X in [sx*x0, sx*x1]."""
    from build123d import Axis, Solid, Vector

    xa, xb = min(sx * float(x0), sx * float(x1)), max(sx * float(x0), sx * float(x1))
    s = Solid.extrude(f_yz, Vector(0, 0, xb - xa))
    return Solid(s.rotate(Axis.Y, 90).rotate(Axis.X, 90).translate((xa, 0.0, 0.0)).wrapped)


def extrude_xy_to_y(f_xz, y0: float, y1: float, sx: float = 1.0):
    """Extrude a 2D face sketched in (sx*X, Z) across Y in [y0, y1]."""
    from build123d import Axis, Solid, Vector

    ya, yb = min(float(y0), float(y1)), max(float(y0), float(y1))
    s = Solid.extrude(f_xz, Vector(0, 0, yb - ya))
    return Solid(s.rotate(Axis.X, 90).translate((0.0, yb, 0.0)).wrapped)


def cyl_along(pt, direction, r: float, length: float):
    """Create a Solid cylinder starting at `pt` and extending `length` along `direction`."""
    from build123d import Align, Cylinder, Plane, Solid

    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    p = tuple(float(x) for x in pt)
    c = Plane(origin=p, z_dir=tuple(float(x) for x in d)) * Cylinder(
        float(r), float(length), align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return Solid(c.wrapped)


def stage_interface_specs() -> dict:
    """Return exact hole centers, per-hole outward normals, and sleeve specifications for all 4 Right-arm stages,
    exposing all dual-sided / dual-cheek C047 motor case PA2 mounting bosses in addition to the main horns and wrist pad."""
    # Stage 1: R_shoulder_pitch_to_roll (4x M3 Pitch Horn + 6x PA2 Dual-Cheek Roll Case = 10 sleeves)
    s1_horn_pts = [np.array([70.625, 9.0 + u, 352.0 + v]) for u, v in [(-7.0, 0.0), (0.0, 7.0), (7.0, 0.0), (0.0, -7.0)]]
    s1_horn_norms = [np.array([1.0, 0.0, 0.0]) for _ in s1_horn_pts]

    s1_case_rear_pts = [
        P_ROLL + ROT_ROLL @ np.array([17.575, u, v])
        for u in [-10.25, 10.25]
        for v in [8.3, 32.75]
    ]
    s1_case_pts = s1_case_rear_pts
    s1_case_norms = [np.array([0.0, 1.0, 0.0])] * 4

    # Stage 2: R_shoulder_roll_to_yaw (4x M3 Roll Horn + 4x PA2 Yaw Case = 8 sleeves)
    s2_horn_pts = [
        P_ROLL + ROT_ROLL @ np.array([-18.625, u, v])
        for u, v in [(-7.0, 0.0), (0.0, 7.0), (7.0, 0.0), (0.0, -7.0)]
    ]
    s2_horn_norms = [np.array([0.0, -1.0, 0.0]) for _ in s2_horn_pts]

    s2_case_pts = [
        P_YAW + A_YAW @ np.array([17.575, u, v])
        for u in [-10.25, 10.25]
        for v in [8.3, 32.75]
    ]
    s2_case_norms = [N_YAW.copy()] * 4

    # Stage 3: R_upper_arm_yaw_to_elbow (4x M3 Yaw Horn + 4x M3 Elbow Horn = 8 sleeves)
    s3_yaw_origin_inner = P_YAW - 18.625 * N_YAW
    s3_yaw_pts = [
        s3_yaw_origin_inner + u * V_YAW + v * W_YAW
        for u, v in [(-7.0, 0.0), (0.0, -7.0), (0.0, 7.0), (7.0, 0.0)]
    ]
    s3_yaw_norms = [-N_YAW.copy() for _ in s3_yaw_pts]
    s3_elbow_pts = [
        np.array([163.625, -3.0 + u, 252.0 + v])
        for u, v in [(-7.0, 0.0), (0.0, 7.0), (7.0, 0.0), (0.0, -7.0)]
    ]
    s3_elbow_norms = [np.array([1.0, 0.0, 0.0]) for _ in s3_elbow_pts]

    # Stage 4: R_forearm_elbow_to_wrist (6x PA2 Dual-Cheek Elbow Case + 4x M3 Wrist Pad = 10 sleeves)
    s4_case_medial_pts = [
        np.array([127.425, y, z])
        for y in [-13.25, 7.25]
        for z in [219.25, 243.70]
    ]
    s4_case_lateral_pts = [
        np.array([160.425, y, 219.25])
        for y in [-13.25, 7.25]
    ]
    s4_case_pts = s4_case_medial_pts + s4_case_lateral_pts
    s4_case_norms = [np.array([-1.0, 0.0, 0.0])] * 4 + [np.array([1.0, 0.0, 0.0])] * 2

    s4_wrist_pts = [
        np.array([x, y, 171.0])
        for x in [135.0, 142.0]
        for y in [-3.0, 5.0]
    ]
    s4_wrist_norms = [np.array([0.0, 0.0, 1.0]) for _ in s4_wrist_pts]

    return {
        "stage1_shoulder_pitch_to_roll": {
            "support": {
                "name": "pitch_main_horn",
                "normal": np.array([1.0, 0.0, 0.0]),
                "normals": s1_horn_norms,
                "plane_normal_outward": np.array([-1.0, 0.0, 0.0]),
                "centres": s1_horn_pts,
                "rocker_center": np.array([70.625, 9.0, 352.0]),
                "rocker_r": 3.0,
                "sleeve_ro": 2.25,
                "sleeve_ri": 1.65,
                "sleeve_len": 3.0,
                "patch_r": 2.8,
            },
            "load": {
                "name": "roll_motor_case",
                "normal": np.array([0.0, 1.0, 0.0]),
                "normals": s1_case_norms,
                "plane_normal_outward": np.array([0.0, -1.0, 0.0]),
                "centres": s1_case_pts,
                "sleeve_ro": 1.90,
                "sleeve_ri": 1.20,
                "sleeve_len": 3.0,
                "patch_r": 2.1,
            },
        },
        "stage2_shoulder_roll_to_yaw": {
            "support": {
                "name": "roll_main_horn",
                "normal": np.array([0.0, -1.0, 0.0]),
                "normals": s2_horn_norms,
                "plane_normal_outward": np.array([0.0, 1.0, 0.0]),
                "centres": s2_horn_pts,
                "rocker_center": np.array([112.0, -15.625, 360.0]),
                "rocker_r": 3.0,
                "sleeve_ro": 2.25,
                "sleeve_ri": 1.65,
                "sleeve_len": 3.0,
                "patch_r": 2.8,
            },
            "load": {
                "name": "yaw_motor_case",
                "normal": N_YAW.copy(),
                "normals": s2_case_norms,
                "plane_normal_outward": -N_YAW.copy(),
                "centres": s2_case_pts,
                "sleeve_ro": 1.75,
                "sleeve_ri": 1.20,
                "sleeve_len": 3.0,
                "patch_r": 2.0,
            },
        },
        "stage3_upper_arm_yaw_to_elbow": {
            "support": {
                "name": "yaw_main_horn",
                "normal": -N_YAW.copy(),
                "normals": s3_yaw_norms,
                "plane_normal_outward": N_YAW.copy(),
                "centres": s3_yaw_pts,
                "rocker_center": s3_yaw_origin_inner.copy(),
                "rocker_r": 3.0,
                "sleeve_ro": 2.25,
                "sleeve_ri": 1.65,
                "sleeve_len": 3.0,
                "patch_r": 2.8,
            },
            "load": {
                "name": "elbow_main_horn",
                "normal": np.array([1.0, 0.0, 0.0]),
                "normals": s3_elbow_norms,
                "plane_normal_outward": np.array([-1.0, 0.0, 0.0]),
                "centres": s3_elbow_pts,
                "rocker_center": np.array([163.625, -3.0, 252.0]),
                "rocker_r": 3.0,
                "sleeve_ro": 2.25,
                "sleeve_ri": 1.65,
                "sleeve_len": 3.0,
                "patch_r": 2.8,
            },
        },
        "stage4_forearm_elbow_to_wrist": {
            "support": {
                "name": "elbow_motor_case",
                "normal": np.array([-1.0, 0.0, 0.0]),
                "normals": s4_case_norms,
                "plane_normal_outward": np.array([1.0, 0.0, 0.0]),
                "centres": s4_case_pts,
                "sleeve_ro": 1.75,
                "sleeve_ri": 1.20,
                "sleeve_len": 3.0,
                "patch_r": 2.0,
            },
            "load": {
                "name": "wrist_landing_pad",
                "normal": np.array([0.0, 0.0, 1.0]),
                "normals": s4_wrist_norms,
                "plane_normal_outward": np.array([0.0, 0.0, -1.0]),
                "centres": s4_wrist_pts,
                "sleeve_ro": 2.25,
                "sleeve_ri": 1.65,
                "sleeve_len": 3.0,
                "patch_r": 2.8,
            },
        },
    }


def build_stage_sleeves(stage_key: str, side: str = "R") -> list[dict]:
    """Build all pressed-in 304 stainless steel compression sleeves for `stage_key` on `side` ('R' or 'L')."""
    from build123d import Plane, Solid

    specs = stage_interface_specs()[stage_key]
    out = []
    for role_key in ("support", "load"):
        grp = specs[role_key]
        norms = grp.get("normals", [grp["normal"]] * len(grp["centres"]))
        ro = float(grp["sleeve_ro"])
        ri = float(grp["sleeve_ri"])
        h = float(grp["sleeve_len"])
        for idx, (pt, d) in enumerate(zip(grp["centres"], norms)):
            outer = cyl_along(pt, d, ro, h)
            inner = cyl_along(pt - 0.05 * d, d, ri, h + 0.10)
            slv = Solid((outer - inner).wrapped)
            if side == "L":
                slv = Solid(slv.mirror(Plane.YZ).wrapped)
            name = f"{side}_{STAGE_PART_BASENAMES[stage_key]}__{grp['name']}_sleeve_{idx + 1}"
            vol = float(slv.volume)
            mass_g = vol * (MATERIALS["Steel_Sleeve"]["density_g_cm3"] * 1e-3)
            out.append({
                "name": name,
                "stage": stage_key,
                "side": side,
                "interface": grp["name"],
                "owning_link": f"{side}_{STAGE_LINKS[stage_key]}",
                "solid": slv,
                "od_mm": round(ro * 2.0, 2),
                "id_mm": round(ri * 2.0, 2),
                "length_mm": round(h, 2),
                "volume_mm3": round(vol, 3),
                "mass_g": round(mass_g, 4),
            })
    return out


def make_captive_nut_pocket(
    center_pt: tuple[float, float, float],
    axis_d: tuple[float, float, float],
    slot_dir_z: float = 1.0,
    h: float = 2.65,
    slot_len: float = 8.2,
):
    """Create a 2D-filleted U-shaped hex-slot captive M3 nut pocket centered at `center_pt` along `axis_d` (±X or ±Y).
    The M3 nut has across-flats 5.5 mm (circumradius 3.175 mm) and thickness 2.40 mm centered at `center_pt`.
    The pocket has width 5.84 mm (half-width 2.92 mm), thickness `h = 2.65 mm`, and opens along `slot_dir_z * Z`.
    """
    from build123d import Polygon

    cx, cy, cz = map(float, center_pt)
    dx, dy, _ = map(float, axis_d)
    sz = 1.0 if slot_dir_z >= 0.0 else -1.0

    # U-shaped hex pocket in (u, z_rel): flat sides at u = ±2.82, hex V-bottom at z_rel = -3.25 * sz, open slot to +slot_len * sz
    pts_2d = [
        (2.82, sz * slot_len),
        (-2.82, sz * slot_len),
        (-2.82, -sz * 1.63),
        (0.0, -sz * 3.25),
        (2.82, -sz * 1.63),
    ]
    if abs(dy) > 0.5:
        pts_xz = [(cx + u, cz + v) for u, v in pts_2d]
        f_xz = fillet_2d_face(
            Polygon(*pts_xz, align=None).faces()[0],
            0.55,
            skip_xy=[(cx + 2.82, cz + sz * slot_len), (cx - 2.82, cz + sz * slot_len)],
            r_inner=0.55,
        )
        return extrude_xy_to_y(f_xz, cy - 0.5 * h, cy + 0.5 * h)
    else:
        pts_yz = [(cy + u, cz + v) for u, v in pts_2d]
        f_yz = fillet_2d_face(
            Polygon(*pts_yz, align=None).faces()[0],
            0.55,
            skip_xy=[(cy + 2.82, cz + sz * slot_len), (cy - 2.82, cz + sz * slot_len)],
            r_inner=0.55,
        )
        return extrude_xy_to_x(f_yz, cx - 0.5 * h, cx + 0.5 * h)
