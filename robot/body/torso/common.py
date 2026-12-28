"""Shared geometry, material properties, and interface helpers for the APE0 Center-Body Torso Base Plate & Electronics Carrier FDM Redesign Study."""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import trimesh
from build123d import (
    Align, Axis, Box, Compound, Cylinder, Location, Plane, Pos, Rot, Shape, Solid, Sphere, Vector, Wire,
    chamfer, scale, export_step, fillet, import_step)

ROOT = Path(__file__).resolve().parents[3]
SOURCE_MANIFEST = ROOT / "artifacts/cove50-electronics-integration/r1-20261026/assembly-parts.json"


@lru_cache(maxsize=1)
def _manifest_by_name() -> dict[str, dict[str, Any]]:
    return {(p.get("name") or p.get("id")): p for p in json.loads(SOURCE_MANIFEST.read_text())["parts"]}


def _manifest_step(name: str) -> Path:
    return ROOT / _manifest_by_name()[name]["native_step"]


# Materials: entries of robot/body/checks/data/materials.json named by the definition's config (build_torso_carriers.bom.yaml);
# the old per-study table here (AlSi10Mg / PA12 baselines, PAHT-CF dry / wet 1.24, PETG-CF 1.29, SS304 7.93 g/cm3) was removed 2026-11-25.
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("build-torso-carriers")   # configured values: robot/body/torso/build_torso_carriers.bom.yaml config:
SLEEVE = BOM_CONFIG.material_row(CFG["HARDWARE_MATERIAL"])          # pressed-in steel compression sleeves


def aligned_cylinder(center: tuple[float, float, float], normal: tuple[float, float, float], radius: float, length: float) -> Solid:
    nx, ny, nz = normal
    if abs(nx) > 0.9:
        rot = Rot(0, 90, 0)
    elif abs(ny) > 0.9:
        rot = Rot(90, 0, 0)
    else:
        rot = Rot(0, 0, 0)
    return Pos(*center) * rot * Cylinder(radius, length, align=(Align.CENTER, Align.CENTER, Align.CENTER))


# Stage 3 board mounts (mm, body frame). PCB faces on the carrier side, measured on the installed boards
# (Power_supervisor_source_board -20.51, Main_precharge_source_board -33.68); the frame's rear face is -13.55 (rear plate),
# the precharge deck's rear face -28.72. Tuples: (front face Y, rear face Y, centre Y).
STAGE3_PS_BOSS_Y = (-20.51, -13.55, -17.03)
STAGE3_MP_BOSS_Y = (-33.68, -28.72, -31.20)


def stage_interface_specs() -> dict[str, dict[str, Any]]:
    """Exact bolt hole centers, axes, and pressed-in 304 SS compression sleeve specs for each center-body torso stage."""
    return {
        "stage1_center_torso_spine_chassis": {
            "support_face_label": "Bilateral Hip Yaw C047 Case Mounts (8x M2 at Z=272.95..275.00 mm, X=-49.6..-28.9 & +28.4..+49.6 mm)",
            "load_face_label": "Bilateral Shoulder Pitch C047 (8x M2 at X=+-27 mm, Z=360.3..384.8 mm) + Neck Root Cradle/XM335 (2x M3 + 4x M2)",
            "print_layer_normal": (0.0, 1.0, 0.0),
            "slice_axis": 2,  # Z slices from hip yaw / pelvis spine (Z=221.0) to shoulder pitch (Z=384.8)
            "support_bores": [
                #Left Hip Yaw C047 Case Mounts on Stage 1 Cheek Rail (4x M2 sleeves)
                {"center": (-49.60, -8.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-49.60, 12.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-28.90, -8.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-28.90, 12.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                # Right Hip Yaw C047 Case Mounts on Stage 1 Cheek Rail (4x M2 sleeves)
                {"center": (49.60, -8.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (49.60, 12.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (28.90, -8.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (28.90, 12.25, 273.75), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
            ],
            "load_bores": [
                # Left Shoulder Pitch C047 (4x M2 sleeves)
                {"center": (-30.4, -1.25, 360.30), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-30.4, 19.25, 360.30), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-30.4, -1.25, 384.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (-30.4, 19.25, 384.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                # Right Shoulder Pitch C047 (4x M2 sleeves)
                {"center": (30.4, -1.25, 360.30), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (30.4, 19.25, 360.30), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (30.4, -1.25, 384.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (30.4, 19.25, 384.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                # Neck Root XM335 Right-Cheek Mounts (4x M2 sleeves)
                {"center": (11.5, 18.0, 356.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (11.5, 27.5, 356.75), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (11.5, 18.0, 362.25), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                {"center": (11.5, 27.5, 362.25), "normal": (1.0, 0.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.6},
                # Neck Root Cradle Spine Anchors (2x M3 sleeves)
                {"center": (-29.0, 27.5, 347.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.35, "length": 3.6},
                {"center": (-21.0, 27.5, 347.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.35, "length": 3.6},
            ],
            "aux_bores": [
                # 6x Interlocking Stage-1-to-Stage-2 Waist U-Clevis & Battery-Lid Mating Sleeves at Z=271.50 mm (2 Front Ventral + 4 Rear Dorsal Valley)
                {"center": (-17.0, -3.80, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                {"center": ( 17.0, -3.80, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                {"center": (-33.6, 33.70, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": (-11.2, 33.70, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": ( 11.2, 33.70, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": ( 33.6, 33.70, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                # 4x Flat Flush Stage-1-to-Stage-3 Front Spine Mounting Sleeves on Stage 1's existing flat Y=-6.10 mm ribs (X=+-17.0 mm, Z=288.0 & 338.0 mm)
                {"center": (-17.0, -4.15, 288.00), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                {"center": (-17.0, -4.15, 338.00), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                {"center": ( 17.0, -4.15, 288.00), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                {"center": ( 17.0, -4.15, 338.00), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.8},
                # 6x Stage-1-to-Stage-4 Dorsal Honeycomb Valley Mating Sleeves at X=-33.6, -11.2, +11.2 mm, Z=304.0 & 335.0 mm
*[{"center": (x, 33.60, z), "normal": (0.0, 1.0, 0.0), "r_id": 1.30, "r_od": 1.95, "length": 3.0}   # sites: stage4_rail_sites
                  for x, z in stage4_rail_sites()],
                # 3x Direct Dorsal Center-Back-Shell M3 Sleeves on Stage 1:
                # - 2x Mid-Waist Dorsal Shell Bosses (center_back_mount_mid_L & R at X=+-49.90, Y_mate=38.20, Z=275.46 mm)
                {"center": (-49.90, 37.18, 275.46), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.05, "length": 2.0},
                {"center": ( 49.90, 37.18, 275.46), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.05, "length": 2.0},
                # - 1x Upper Dorsal Shell Boss (center_back_mount_top at X=+10.10, Y_mate=36.00, Z=377.46 mm)
                {"center": ( 10.10, 34.10, 377.46), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.35, "length": 3.6},
            ],
            "load_arm_mm": 121.0,
        },
        "stage2_lower_pelvis_battery_cradle": {
            "support_face_label": "6x M2 Interlocking Upper Waist U-Clevis & Battery-Lid Lugs to Stage 1 (Z=271.5 mm) + 4x M2 Flat Front Center-Front-Shell & Waist-Guard Mounts (X=+-16.0 mm, Y_mate=-12.0 mm) + 1x M3 Flat Rear Center-Back-Shell Mount (X=0.0, Y_mate=+28.0, Z=204.0 mm)",
            "load_face_label": "2-Cell Coaxial Lower Battery Honeycomb Column, 7-Cell Upper Battery Retention Lid & Direct Front/Rear Pelvis Shell Seats",
            "print_layer_normal": (0.0, 0.0, 1.0),
            "slice_axis": 1,  # Y slices from flat front shell mounts (Y=-12.0) to rear dorsal clevis lugs (Y=+38.45)
            "support_bores": [
                # 6x Interlocking Stage-2-to-Stage-1 Upward Waist U-Clevis & Battery-Lid Sleeves at Z=271.50 mm (coaxial with Stage 1 aux_bores)
                {"center": (-17.0, -7.875, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.2},
                {"center": ( 17.0, -7.875, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 3.2},
                {"center": (-33.6, 36.95, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": (-11.2, 36.95, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": ( 11.2, 36.95, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                {"center": ( 33.6, 36.95, 271.50), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 2.8},
                # 4x Flat Front Center-Front-Shell (Z=224.0 mm, Y_mate=-12.00 mm) & Waist-Guard Mount Sleeves (X=+-16.0 mm, Z=224.0 & 252.0 mm)
                {"center": (-16.0, -8.0, 224.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 7.6},
                {"center": ( 16.0, -8.0, 224.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 7.6},
                {"center": (-16.0, -8.0, 252.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 7.6},
                {"center": ( 16.0, -8.0, 252.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 7.6},
            ],
            "load_bores": [
                # Rear dorsal spine structural tie sleeves in the unified 2-cell honeycomb battery cradle web
                {"center": (0.0, 26.2, 224.0), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.0},
                {"center": (0.0, 26.2, 252.0), "normal": (0.0, 0.0, 1.0), "r_id": 1.05, "r_od": 1.65, "length": 3.0},
            ],
            "aux_bores": [
                # 1x Flat Rear Pelvis Center-Back-Shell M3 Sleeve on Stage 2's Y=+28.00 mm dorsal spine column (X=0.0, Z=204.0 mm)
                {"center": (0.0, 25.80, 204.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.60, "r_od": 2.05, "length": 4.2},
            ],
            "load_arm_mm": 38.0,
        },
        "stage3_front_power_electronics_carrier": {
            "support_face_label": "4x M2 Rearward Standoff Brackets (X=+-17.0 mm, Z=288.0 & 338.0 mm, Y=[-15.46, -6.15] mm) Mating Flush to Stage 1 Flat Front Mounts",
            "load_face_label": "4x M2 Power Supervisor PCB Mounts + 2x M2 Main Precharge PCB Mounts",
            "print_layer_normal": (0.0, 1.0, 0.0),
            "slice_axis": 2,  # Z slices across the 98 mm vertical electronics bay
            "support_bores": [
                # 4x M2 Rearward Standoff Bracket sleeves built into Stage 3 (coaxial with Stage 1's 4 flat front sleeves at X=+-17.0 mm, Y=-4.15 mm)
                {"center": (-17.0, -10.80, 288.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 9.2},
                {"center": (-17.0, -10.80, 338.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 9.2},
                {"center": ( 17.0, -10.80, 288.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 9.2},
                {"center": ( 17.0, -10.80, 338.0), "normal": (0.0, 1.0, 0.0), "r_id": 1.05, "r_od": 1.65, "length": 9.2},
            ],
            "load_bores": [
                # Board mounts: the boss runs from the PCB's carrier-side face (STAGE3_PS_BOSS_Y[0] / STAGE3_MP_BOSS_Y[0], 0.00 contact) to the
                # frame's rear face; the sleeve is the full thickness of that stack, flush at both ends (every clamped
                # printed hole sleeved, head on the outer face), M2 bore 2.2 (standard-parts.json sleeve.bore_for).
                # 4x M2 Power Supervisor PCB sleeves
                *[{"center": (x, STAGE3_PS_BOSS_Y[2], z), "normal": (0.0, 1.0, 0.0), "r_id": 1.10, "r_od": 1.70,
                   "length": STAGE3_PS_BOSS_Y[1] - STAGE3_PS_BOSS_Y[0]}
                  for x, z in ((48.5, 280.8), (-11.5, 280.8), (48.0, 364.0), (-11.0, 364.0))],
                # 2x M2 Main Precharge PCB sleeves (inside mp_bosses)
                *[{"center": (x, STAGE3_MP_BOSS_Y[2], z), "normal": (0.0, 1.0, 0.0), "r_id": 1.10, "r_od": 1.70,
                   "length": STAGE3_MP_BOSS_Y[1] - STAGE3_MP_BOSS_Y[0]}
                  for x, z in ((-7.0, 332.0), (37.0, 301.0))],
            ],
            "aux_bores": [],
            "load_arm_mm": 32.0,
        },
        "stage4_rear_imu_adc_carrier": {
            "support_face_label": "6x M2.5 Dorsal Honeycomb Valley Standoff Rails to Stage 1 threaded sleeves (X=-33.6, -11.2, +11.2 mm; heads on the carrier's outer face outside the IMU / ADC footprints)",
            "load_face_label": "4x M2 Body IMU 4517 Mounts (threaded steel sleeves) + 4x M2 Foot ADC 6494 Mounts (printed pilots in the plate)",
            "print_layer_normal": (0.0, 1.0, 0.0),
            "slice_axis": 2,  # Z slices from IMU (Z=297.65) through spine anchors (Z=304..335) to ADC (Z=345.35)
            # Rail screws: the carrier rail carries the full-thickness flush clearance sleeve (Stage 1 face to the outer face, head
            # on the outer face); the coaxial Stage 1 sleeve is internally threaded (owner 2026-11-22, torso_screws.py).
            "support_bores": [
                {"center": (x, (STAGE4_RAIL_Y0 + STAGE4_FRONT_Y) / 2, z), "normal": (0.0, 1.0, 0.0), "r_id": 1.30, "r_od": 1.95,
                 "length": STAGE4_FRONT_Y - STAGE4_RAIL_Y0}
                for x, z in stage4_rail_sites()
            ],
            # Board screws end in printed pilots of the plate (stage4_board_sites, from the boards' own STEP): no sleeve.
            "load_bores": [],
            "aux_bores": [],
            "load_arm_mm": 27.35,
        },
    }


# Stage 4 IMU / ADC carrier (mm, body frame). The plate's outer face is the boards' seat face (0.00 contact); the rails run from
# Stage 1's dorsal rail face (Y 35.40, builder stage 1) to it. Rail screw sites keep the old X = -33.6 / -11.2 / +11.2 and
# Z 304 / 335, except the two on X = -11.2, which sat under the IMU (Z 295.1-312.9) and the ADC (Z 330.1-347.9) boards: they
# move to the free strip between the boards, +-STAGE4_RAIL_MID_OFFSET about its middle.
STAGE4_RAIL_Y0 = 35.40
STAGE4_BOSS_REAR_Y = 37.45          # board-screw boss ends 0.23 mm in front of the low-profile fins of Cell_02 / Cell_03 (tip Y 37.22)
STAGE4_FRONT_Y = 42.00              # = the boards' back face (min Y of both supplier STEPs, checked in stage4_board_sites)
STAGE4_BOARD_SHIFT_Y = 0.0          # the boards moved along Y from their supplier STEPs (torso_screws.py sets it and STAGE4_FRONT_Y:
                                     # spine_chassis.DORSAL_BACK, T-j4yf5h)
STAGE4_RAIL_MID_OFFSET = 5.0
STAGE4_RAIL_X = (-33.6, -11.2, 11.2)    # rail columns; the one source for the sites, the rail boxes of the carrier and Stage 1's sleeves
STAGE4_RAIL_Z = (304.0, 335.0)          # the old screw rows
STAGE4_BOARDS = ("body_IMU_4517", "foot_ADC_6494")


@lru_cache(maxsize=None)
def _board_hole_faces(part: str) -> list[dict]:
    """Mount holes of a supplier board's own STEP: the cylindrical faces of radius 1.1-1.4 mm with their axis along Y (the vias are
    0.5 mm, the board's other cylinders are parts of connectors), grouped by axis position (X, Z): Y span of the faces of one hole
    and the board's extent."""
    from build123d import GeomType, import_step
    shape = import_step(str(_manifest_step(part)))
    bb = shape.bounding_box()
    holes = {}
    for f in shape.faces():
        if f.geom_type != GeomType.CYLINDER or not 1.1 < f.radius < 1.4 or abs(f.axis_of_rotation.direction.Y) < 0.99:
            continue
        a = f.axis_of_rotation.position
        h = holes.setdefault((round(a.X, 2), round(a.Z, 2)), dict(x=round(a.X, 3), z=round(a.Z, 3), r_mm=f.radius, y0=1e9, y1=-1e9))
        fb = f.bounding_box()
        h["y0"], h["y1"] = min(h["y0"], fb.min.Y), max(h["y1"], fb.max.Y)
    return [dict(board=part, board_y=(bb.min.Y, bb.max.Y), board_x=(bb.min.X, bb.max.X), board_z=(bb.min.Z, bb.max.Z), **h)
            for h in holes.values()]


_BOARD_SITES: list[dict] = []


def stage4_board_sites() -> list[dict]:
    """The 8 IMU / ADC mount holes read from the boards' own STEP files, ordered IMU first, then by Z descending and X
    ascending: board, x, z (hole axis, Y), y_seat (the board's back face on the carrier), y_top (the hole's far end, the
    face a head bears on), the board's X / Z extent."""
    if not _BOARD_SITES:
        for part in STAGE4_BOARDS:
            hs = _board_hole_faces(part)
            assert len(hs) == 4, (part, [(h["x"], h["z"]) for h in hs])
            for h in sorted(hs, key=lambda h: (-h["z"], h["x"])):
                _BOARD_SITES.append(dict(board=part, x=h["x"], z=h["z"], hole_dia_mm=round(2 * h["r_mm"], 3),
                                         y_seat=round(h["board_y"][0] + STAGE4_BOARD_SHIFT_Y, 3), y_top=round(h["y1"] + STAGE4_BOARD_SHIFT_Y, 3),
                                         board_x=h["board_x"], board_z=h["board_z"]))
    return _BOARD_SITES


_RAIL_SITES: list[tuple[float, float]] = []


def stage4_rail_sites() -> list[tuple[float, float]]:
    """(x, z) of the 6 rail screws: the old sites, the two on X = -11.2 moved into the strip between the boards."""
    if not _RAIL_SITES:
        zs = sorted(_board_hole_faces(board)[0]["board_z"] for board in STAGE4_BOARDS)
        mid = (zs[0][1] + zs[1][0]) / 2.0
        moved = {-11.2: (round(mid - STAGE4_RAIL_MID_OFFSET, 3), round(mid + STAGE4_RAIL_MID_OFFSET, 3))}
        _RAIL_SITES.extend((x, z) for x in STAGE4_RAIL_X for z in moved.get(x, STAGE4_RAIL_Z))
    return list(_RAIL_SITES)


def build_stage_sleeves(stage: str) -> tuple[Compound, float, float]:
    """Build 304 SS pressed-in compression sleeves for all bolted interfaces of a stage."""
    spec = stage_interface_specs()[stage]
    sleeves = []
    vol_mm3 = 0.0
    for bore in spec["support_bores"] + spec["load_bores"] + spec.get("aux_bores", []):
        outer = aligned_cylinder(bore["center"], bore["normal"], bore["r_od"], bore["length"])
        inner = aligned_cylinder(bore["center"], bore["normal"], bore["r_id"], bore["length"] + 0.4)
        sleeve = outer.cut(inner)
        for sol in sleeve.solids():
            sleeves.append(sol)
            vol_mm3 += float(sol.volume)
    mass_g = vol_mm3 * 1e-3 * SLEEVE["density_g_cm3"]
    return Compound(children=sleeves), vol_mm3, mass_g
