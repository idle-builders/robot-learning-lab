"""The first RS05 bodies (2026-12-05 to 12-08), before the RS05 design kit: the selected APE0 body with RobStride RS05
drums at hip pitch, knee, ankle pitch and shoulder pitch, each drum gripped by flat cheeks on both case faces (the
elbow keeps today's STS3250 unless APE0_ELBOW_MOTOR names a round elbow motor, see ELBOW_MOTOR). It builds the studies
ape0-rs05-elbow-slim and ape0-rs05-flush (rs05_elbow_slim.bom.yaml, rs05_flush.bom.yaml); the RS05 body itself is
rebuilt from the kit's patterns by rs05_body.py. Its helpers (shell growth, sweeps) serve rs05_body.py.

Design study (robot/actuators/rs05-fit, docs/research/mechanical-design.md section 15). It reads the selected body
manifest and writes a separate variant manifest; it never edits the selected body or another builder's parts.

Layout (right side; the left mirrors x). Each drum sits coaxial on its joint axis (local +z of the maker STEP = output),
the case on the parent link, the output flange on the lateral face:

  hip pitch       axis x through (y 2, z 226), output face x 66: the back face (x 22) swings clear of the midline 21700
                  cells over hip yaw +-40 deg; 7 mm above
                  today's axis so the drum clears the roll case under it (pitch-to-roll 29 -> 36 mm, hip pitch to knee
                  96 -> 103 mm; standing height unchanged)
  knee            axis x through (y 4, z 123), output face x 75: the drum lies across the leg where the ST3025 lay
  ankle pitch     axis x through (y 4, z 61), output face x 75
  elbow           axis x through (y -3, z 231.8, the raised arm), drum centre x 139, output medial (x 117) as today's horn;
                  the forearm takes the flange only (ELBOW_TWO_SIDED): a lateral idler arm made the elbow 12 mm wider
  shoulder pitch  axis x through (y 9, z 364): 12 mm above today's axis so the drum clears the dorsal cells; output
                  face x 75.5 (the ring cheek stays inside the chest side wall; a longer hub boss reaches today's
                  connector face x 83); the whole arm moves up 12 mm with it

Connectors follow the design kit (docs/design/design-kit.md section 3). Every drum is gripped on both faces of its case:
the back face (4 x M3 on r 19.25) and the housing ring around the output (8 x M3 on r 20.75; the ring is flush with
the output flange at local z 30.5, the flange is r 15, the ring starts at r 17.5). The driven link takes the output
flange (6 x M4 on r 12, three dia 4 dowels on r 9.5) through the ring cheek with 3 mm radial clearance, and its second side runs on an idler pin
bolted to the case cheek on the back face (the RS05 has no rear output), so knee and ankle stay two-sided like today's
horn + idler joints.

  hip yaw-to-pitch  Y: today's hub under the yaw horn (kept, z >= HUB_CUT) on a column, forking into a U about the
                    hip drum (back-face disc, ring cheek, an arc bar over the drum about the pitch axis)
  hip pitch-to-roll Y: a hub on the hip drum flange, a plate down to today's roll-servo arms (kept, z <= ROLL_CUT)
  thigh             H: today's roll-case cage (kept, z >= THIGH_CUT) on two cheeks that grip the knee drum, the inner
                    one carrying the knee idler pin
  shin              H: outer plate on the knee flange, inner arm on the knee idler pin; at the ankle a back-face disc
                    (with the ankle idler pin) and a ring cheek on the ankle drum
  ankle coupler     U: outer plate on the ankle flange, inner arm on the ankle idler pin, into today's foot-roll grip
                    (kept, z <= COUPLER_CUT)
  shoulder bracket  U: back-face disc and ring cheek on the shoulder drum, an arc bar over it and a foot to the chassis
  shoulder hub      a disc on the shoulder drum flange under today's pitch-to-roll connector (kept, moved up 12 mm)

Shells keep today's look: each touched shell is today's shell, pushed out only where a new part needs room (radial
growth field about the limb axis, the room each new part needs = GAP + WALL, smoothed so the skin stays calm: a
Gaussian of GROW_SIGMA mm / deg over (z, angle) after a dilation, never pulled in). Today's seams, edges and mounts
stay where they are.

    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_cheek_body.py build [--out DIR]
    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_cheek_body.py views [--out DIR]

Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
from design_kit import connector as KC  # noqa: E402
from design_kit import shell as KS  # noqa: E402

SOURCE = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # the selected body (read)
OUT = ROOT / "artifacts/robot/body/rs05-cheek"
RS05_STEP = ROOT / "artifacts/robot/actuators/interfaces/sources/RobStride_RS05-20261109.stp"
RS05_MASS_KG = 0.191
CANDIDATES = ROOT / "robot/actuators/interfaces/candidate-parts.json"

ELBOW_MOTOR = os.environ.get("APE0_ELBOW_MOTOR", "sts3250")
                           # owner 2026-12-05: the RS05 elbow (corners up to 10 mm fuller, a 44 x 46 drum in a 54 mm arm) looks
                           # too big; the elbow keeps today's STS3250 (all 59 target motions within its line, knuckle walk 1 s).
                           # rs05 rebuilds the measured RS05 elbow (knuckle walk 0.5 s, +0.23 kg); dm-j3507 and ake40-6 are the
                           # narrower round motors (owner 2026-12-05: the RS05 elbow grew the arm mostly in width).
ELBOW_RS05 = ELBOW_MOTOR != "sts3250"       # a round motor at the elbow (name kept from the RS05-only builder)
# Round motor geometry in its own frame (output +z, axis through the origin), from the makers' drawings (2026-12-05):
#   face_z    the case face the front cheek seats on; out_z the output face the hub seats on; back_z the back face
#   case_r    case radius; ring_r0 the front cheek's bore (clear of the turning output + RUN); flange_r the output radius
#   front / back / horn: (count, radius, clearance radius) of the case-front, case-back and output bolt circles
#   tail      (radius, length) behind back_z that is not a mounting face (AKE40-6: magnet hub + an encoder board, assumed)
MOTORS = {
    "rs05": dict(face_z=30.5, out_z=30.5, back_z=-13.5, case_r=23.0, ring_r0=17.5, flange_r=15.0, hub_r=14.5, mass_kg=0.191,
                 front=None, back=None, horn=None, dowels=[(-8.23, 4.75), (8.23, 4.75), (0.0, -9.5)], dowel_r=2.15, tail=None,
                 tag="RS05", label="RobStride RS05"),
    "dm-j3507": dict(face_z=0.0, out_z=1.0, back_z=-36.9, case_r=23.0, ring_r0=16.5, flange_r=15.0, hub_r=14.5, mass_kg=0.150,
                     front=(4, 20.5, 1.7), back=(4, 19.0, 1.7), horn=(6, 12.0, 1.7), dowels=[(0.0, 12.0)], dowel_r=1.6, tail=None,
                     tag="DMJ3507", label="Damiao DM-J3507"),
    "ake40-6": dict(face_z=3.0, out_z=5.0, back_z=-21.5, case_r=25.5, ring_r0=12.5, flange_r=11.0, hub_r=10.0, mass_kg=0.140,
                    front=(6, 16.0, 1.45), back=None, horn=(6, 8.0, 1.45), dowels=[(0.0, 8.0), (6.93, -4.0), (-6.93, -4.0)],
                    dowel_r=1.35, tail=(11.0, 12.0), spigot=(18.5, 3.0),
                    tag="AKE406", label="CubeMars AKE40-6"),
}
ELBOW_C = 139.0            # mm: elbow drum centre along its axis (x): the drum + medial flange stack (x 109.5-161 + cheek)
                           # sits centred in today's 56 mm arm (x 108-164); at 136 the inner-back corner of the covers grew 9.5 mm
ELBOW_TWO_SIDED = False    # the forearm takes the elbow flange only: a lateral idler arm makes the elbow 12 mm wider (measured
                           # shell growth 13.4 mm); departs from the kit's two-sided rule on the driven side (the case stays
                           # gripped on both faces); QDD humanoids drive the elbow from the actuator flange alone
EC, EP = 2.5, 3.5          # elbow case cheeks and driven plates (thinner than the leg's 3 / 4: the arm is 56 mm wide)
EM = MOTORS.get(ELBOW_MOTOR, MOTORS["rs05"])     # the elbow motor's geometry
E_HALF = 0.5 * (EM["face_z"] - EM["back_z"])     # face to case centre along the axis
ELBOW_SLIM = os.environ.get("APE0_ELBOW_SLIM", "0") == "1"
                           # owner 2026-12-06: be smarter with the space outside a wider actuator. Slim elbow: the back-face
                           # cheek and the output plate are the shell wall there (flush panels in the cover, no gap + wall
                           # outside them); a motor with a back mounting face hangs from it alone (no front ring cheek, the
                           # output plate runs RUN off the case face); the covers keep ELBOW_GAP to the drum (the upper-arm
                           # cover is on the case's link, the forearm cover turns about the drum's own axis).
ELBOW_GAP = 1.0
E_BACK_MOUNT = EM["back"] is not None or ELBOW_MOTOR == "rs05"
E_RING = not (ELBOW_SLIM and E_BACK_MOUNT)       # the front ring cheek on the case face
if ELBOW_SLIM or ELBOW_MOTOR not in ("rs05", "sts3250"):   # centre the whole stack (back cheek or tail, case, plate) in the arm
    _lat = EM["tail"][1] if EM["tail"] else (EC if E_BACK_MOUNT else 0.0)
    _med = max((EC if E_RING else 0.0) + 1.5, EM["out_z"] - EM["face_z"]) + EP
    ELBOW_C = 136.35 - 0.5 * (_lat - _med)       # today's arm skin at the elbow axis spans x 108.8-163.9
E_X_LAT = ELBOW_C + E_HALF + (EC if E_BACK_MOUNT else 0.0)                                     # real frame, lateral edge
E_X_MED = ELBOW_C - E_HALF - max((EC if E_RING else 0.0) + 1.5, EM["out_z"] - EM["face_z"]) - EP   # medial edge
# Drum placement (R side): axis point (y, z), output face x (local z 30.5), joint name
DRUMS = dict(
    hip_pitch=dict(joint="R_hip_pitch", yz=(2.0, 219.0 + 7.0), face_x=66.0, case_link="R_yaw_link", out_link="R_pitch_link"),
    knee=dict(joint="R_knee", yz=(4.0, 123.0), face_x=75.0, case_link="R_roll_link", out_link="R_shin"),
    ankle_pitch=dict(joint="R_ankle_pitch", yz=(4.0, 61.0), face_x=75.0, case_link="R_shin", out_link="R_ankle_pitch"),
    shoulder_pitch=dict(joint="R_shoulder_pitch", yz=(9.0, 364.0), face_x=75.5, case_link="torso",
                        out_link="R_shoulder_pitch_link"),
    elbow=dict(joint="R_elbow", yz=(-3.0, 219.7638 + 12.0), face_x=ELBOW_C - E_HALF, out=-1, case_link="R_upper_arm",
               out_link="R_forearm", motor=ELBOW_MOTOR),
)
# The elbow drum's output faces medially (-x, as today's elbow horn). Its connectors are built for the mirror image of the
# drum about x = ELBOW_C (output +x, the same helpers as the leg) and mirrored back; the RS05 hole patterns are radial.
DRUMS["elbow_v"] = dict(DRUMS["elbow"], face_x=ELBOW_C + E_HALF, out=1)
VIRTUAL = ("elbow_v",)
if not ELBOW_RS05:
    del DRUMS["elbow"], DRUMS["elbow_v"]
ROLL_DROP = 5.0            # mm: the hip roll axis z 190 -> 185 (roll servo, its horn, idler and the kept cage and arms move
                           # with it) so the roll case corners clear the hip drum over the declared roll range
HIP_PITCH_RAISE = 7.0      # mm: the hip pitch axis z 219 -> 226 so the drum (r 23) clears the roll case top (z 200) by 3 mm
SHOULDER_RAISE = 12.0       # mm: today's shoulder pitch axis z 352 -> 364 (drum clears dorsal cell R2 top z 340 by 1.8 mm)
FACE_Z, BACK_Z, CASE_R = 30.5, -13.5, 23.0       # local: housing ring / flange face, back face, case radius
RING_R0, FLANGE_R = 17.5, 15.0                   # housing ring inner radius, output flange radius
CHEEK_T = 3.0              # case cheeks (back-face disc, ring cheek)
PLATE_T = 4.0              # plates of the driven links
RUN = KC.RUN_CLEAR         # 1.5 mm between bodies that move against each other
HUB_R = 14.5               # hub boss on the flange: M4 bolt circle 12 + 2.5
PIN_R, BEARING_R = 4.0, 8.0                      # idler pin (steel) and the bearing boss around it
HUB_CUT, ROLL_CUT, THIGH_CUT, COUPLER_CUT = 262.0, 204.0, 152.0, 34.0   # where today's kept interface regions are cut
ELBOW_HUB_CUT, ELBOW_FORE_CUT = 270.0, 204.0     # upper-arm yaw region and forearm column kept (raised frame)
LEG_FLUSH = os.environ.get("APE0_LEG_FLUSH", "0") == "1"
                           # owner 2026-12-07 (design-kit-rs05.md P1 at knee and ankle): each link grips its RS05 from one
                           # side with a flat cap that is the leg's skin there. Thigh: the knee's back face (medial). Shin: one
                           # flat lateral plate from the knee flange down onto the ankle drum's back face (the ankle drum turns
                           # round, output medial). Ankle coupler: the ankle flange (medial). No idler pins; the shells are drawn
                           # onto the two cap planes (the leg narrows from 68 to 53.5 mm there) and seat on the caps' rims.
LEG_C = 53.0               # leg centre x (today's shells about x 53 at the knee)
LEG_SEAM_Y = 8.5           # the thigh and shin covers part front / back at y 7.8-8.8
if LEG_FLUSH:
    _cc = LEG_C - 0.5 * RUN                                   # knee case centre: the stack medial cap .. drum .. run + plate centred
    DRUMS["knee"]["face_x"] = _cc + 0.5 * (FACE_Z - BACK_Z)   # 74.25: output face, lateral
    DRUMS["ankle_pitch"].update(face_x=DRUMS["knee"]["face_x"] + RUN - (FACE_Z - BACK_Z), out=-1)   # back face on the shin plate
L_X_LAT = DRUMS["knee"]["face_x"] + RUN + PLATE_T              # lateral cap plane (outer face)
L_X_MED = DRUMS["knee"]["face_x"] - (FACE_Z - BACK_Z) - PLATE_T   # medial cap plane (outer face)
SEAT = KC.SEAT_FIT         # a shell seated on a cap rim: 0.1 mm

REMOVE = ["{s}_hip_pitch_ST3025_case", "{s}_hip_pitch_ST3025_output", "{s}_knee_ST3025_case", "{s}_knee_ST3025_output",
          "{s}_ankle_pitch_ST3025_case", "{s}_ankle_pitch_ST3025_output",
          "{s}_hip_yaw_to_pitch_combined", "{s}_hip_yaw_to_pitch_combined_steel_sleeves",
          "{s}_hip_pitch_to_roll_roll_flip", "{s}_hip_pitch_to_roll_roll_flip_steel_sleeves",
          "{s}_thigh_roll_flip", "{s}_thigh_roll_flip_steel_sleeves",
          "{s}_shin_combined", "{s}_shin_combined_steel_sleeves",
          "{s}_ankle_coupler_combined", "{s}_ankle_coupler_combined_steel_sleeves",
          "upper__{s}_pitch_C047_case", "upper__{s}_pitch_C047_main_horn", "upper__{s}_pitch_C047_rear_idler",
          "upper__A_{s}_clocked_pitch_spacer_3mm_0", "upper__A_{s}_clocked_pitch_spacer_3mm_2"]
REMOVE_ELBOW = ["upper__{s}_elbow_C047_case", "upper__{s}_elbow_C047_main_horn", "upper__{s}_elbow_C047_rear_idler",
          "upper__{s}_elbow_case_washer2", "upper__{s}_elbow_case_washer4", "upper__{s}_elbow_case_spacer2",
          "upper__{s}_elbow_case_spacer4", "upper__{s}_elbow_case_PA2x10_2", "upper__{s}_elbow_case_PA2x10_4",
          "{s}_upper_arm_yaw_to_elbow_combined", "{s}_upper_arm_yaw_to_elbow_combined_steel_sleeves",
          "{s}_forearm_elbow_to_wrist_combined", "{s}_forearm_elbow_to_wrist_combined_steel_sleeves",
          "upper__{s}_elbow_central_rocker_M3x6", "upper__{s}_elbow_horn_M3x6_1", "upper__{s}_elbow_horn_M3x6_2",
          "upper__{s}_elbow_horn_M3x6_3", "upper__{s}_elbow_horn_M3x6_4", "upper__{s}_elbow_horn_washer1",
          "upper__{s}_elbow_horn_washer2", "upper__{s}_elbow_horn_washer3", "upper__{s}_elbow_horn_washer4"]
REMOVE += ["{s}_knee_ST3025_PA2x8_0", "{s}_knee_ST3025_PA2x8_1", "{s}_knee_ST3025_PA2x8_lat0", "{s}_knee_ST3025_PA2x8_lat1",
           "{s}_shin_back_cover_cap_M3x8_button"]   # screws into the knee servo, which the RS05 replaces (2026-12-07)
if ELBOW_RS05:
    REMOVE += REMOVE_ELBOW
ROLL_PARTS = ("{s}_roll_STS3250_case", "{s}_roll_STS3250_horn", "{s}_roll_STS3250_shaft", "{s}_roll_STS3250_idler")
HAND_LINKS = ("right_finger", "left_finger",            # the twin-crawl hand, then the paw hand (robot/body/hand, 2026-12)
              "finger_front_proximal", "finger_front_distal", "finger_back_proximal", "finger_back_distal",
              "thumb_proximal", "thumb_distal")
HAND_JOINTS = ("right_finger_opening", "left_finger_opening",
               "finger_front_mcp", "finger_front_pip", "finger_back_mcp", "finger_back_pip", "thumb_mcp", "thumb_ip")
ARM_LINKS = ("shoulder_pitch_link", "shoulder_roll_link", "upper_arm", "forearm") + HAND_LINKS
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow") + HAND_JOINTS

# Shells that grow (R names; L mirrors): group -> (parts, limb axis point (x, y) for the radial field, new-part keys)
SHELLS = dict(
    upper_arm=(["R_upper_arm_lower_cover"], (ELBOW_C, -3.0), ["drum:elbow", "R_upper_arm_elbow_rs05"], 12.0, 262.0),   # no growth at the yaw seam
    forearm=(["R_fore_front_hard_cover", "R_fore_back_hard_cover"], (ELBOW_C, -3.0),
             ["drum:elbow", "R_upper_arm_elbow_rs05", "R_forearm_elbow_rs05"], 12.0),
    thigh=(["R_thigh_shell_front", "R_thigh_shell_back"], (53.0, 4.0), ["drum:knee", "R_thigh_rs05"]),
    shin=(["R_shin_front_hard_cover", "R_shin_back_hard_cover"], (53.0, 4.0),
          ["drum:knee", "drum:ankle_pitch", "R_shin_rs05", "R_ankle_coupler_rs05"]),
)
if not ELBOW_RS05:
    del SHELLS["upper_arm"], SHELLS["forearm"]
# Parts cut where a new part needs room and no shell can wrap it (the roll case sits right under the hip drum):
#   clear:KEY      the drum's cylinder + RUN; sweep:PART:JOINT  PART swept over JOINT's declared range, + RUN
CUTS = {
        "R_thigh_shell_back": ["invsweep:R_hip_pitch_to_roll_rs05:R_hip_roll", "hipsweep:drum:hip_pitch:R", "hipsweep:R_hip_yaw_to_pitch_rs05:R"],
        "R_thigh_shell_front": ["invsweep:R_hip_pitch_to_roll_rs05:R_hip_roll", "hipsweep:drum:hip_pitch:R", "hipsweep:R_hip_yaw_to_pitch_rs05:R"],
        "R_shoulder_pitch_bracket_rs05": ["kept:pelvis_core_back", "kept:pelvis_core_front", "kept:combined__neck_root_cradle"],
        "combined__neck_root_cradle": ["clear:shoulder_pitch:L"],
        "R_upper_arm_lower_cover": ["part:R_upper_arm_elbow_rs05"],
        "R_fore_front_hard_cover": ["invsweep:R_upper_arm_lower_cover:R_elbow"],
        "R_fore_back_hard_cover": ["invsweep:R_upper_arm_lower_cover:R_elbow"],
        "R_shin_back_hard_cover": ["invsweep:R_thigh_shell_back:R_knee", "invsweep:R_thigh_shell_front:R_knee"],
        "R_shin_front_hard_cover": ["invsweep:R_thigh_shell_back:R_knee", "invsweep:R_thigh_shell_front:R_knee"],
        "combined__stage3_front_power_electronics_carrier": ["clear:shoulder_pitch", "clear:shoulder_pitch:L",
                                                             "part:R_shoulder_pitch_bracket_rs05", "part:L_shoulder_pitch_bracket_rs05"],
        "pelvis_core_back": ["tight:shoulder_pitch", "tight:shoulder_pitch:L"],
        "R_hip_yaw_to_pitch_rs05": ["invsweep_kept:pelvis_core_back:R_hip_yaw", "invsweep_kept:pelvis_core_front:R_hip_yaw"],
        "R_ankle_coupler_rs05": ["sweep_kept:R_foot_boot_toe:R_ankle_roll"],
        "combined__stage1_center_torso_spine_chassis": ["clear:shoulder_pitch", "clear:shoulder_pitch:L",
                                                        "part:R_shoulder_pitch_bracket_rs05", "part:L_shoulder_pitch_bracket_rs05"]}
if not ELBOW_RS05:
    for _n in ("R_upper_arm_lower_cover", "R_fore_front_hard_cover", "R_fore_back_hard_cover"):
        del CUTS[_n]
elif ELBOW_SLIM:   # the flush cheek and plate pass through the covers; each cover clears the other link's part over the range
    CUTS["R_upper_arm_lower_cover"] = ["part:R_upper_arm_elbow_rs05", "sweep:R_forearm_elbow_rs05:R_elbow"]
    for _n in ("R_fore_front_hard_cover", "R_fore_back_hard_cover"):
        CUTS[_n] = ["invsweep:R_upper_arm_lower_cover:R_elbow", "part:R_forearm_elbow_rs05",
                    "invsweep:R_upper_arm_elbow_rs05:R_elbow"]
if LEG_FLUSH:   # the caps are the skin: each shell seats on its own link's cap and clears the other link's cap over the range
    for _n in ("R_thigh_shell_back", "R_thigh_shell_front"):
        CUTS[_n] = CUTS[_n] + ["seat:R_thigh_rs05", "sweep:R_shin_rs05:R_knee"]
    for _n in ("R_shin_back_hard_cover", "R_shin_front_hard_cover"):
        CUTS[_n] = CUTS[_n] + ["seat:R_shin_rs05", "invsweep:R_thigh_rs05:R_knee", "sweep:R_ankle_coupler_rs05:R_ankle_pitch",
                               "case:ankle_pitch"]
GAP, WALL = 1.5, 2.1       # room a new part needs inside a shell (gap + wall; thigh wall 2.1 mm)
GROW_SIGMA = (6.0, 14.0)   # smoothing of the growth field: mm along z, deg around
DENSITY_G_MM3 = 1.25e-3    # printed connector density (PETG-CF / PAHT-CF class, solid), g/mm3; a study value


# ============================================================================================ placement
def drum_T(key, side="R"):
    """4x4 transform from the RS05 STEP frame to the body (neutral pose) for drum `key` on `side`."""
    d = DRUMS[key]
    y, z = d["yz"]
    face_z = MOTORS[d.get("motor", "rs05")]["face_z"]
    T = np.eye(4)
    if d.get("out", 1) > 0:
        T[:3, :3] = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])   # local z -> +x, local x -> -z, local y -> y
        T[:3, 3] = [d["face_x"] - face_z, y, z]
    else:
        T[:3, :3] = np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])   # local z -> -x (output medial)
        T[:3, 3] = [d["face_x"] + face_z, y, z]
    if side == "L":
        T = np.diag([-1.0, 1, 1, 1]) @ T @ np.diag([-1.0, 1, 1, 1])     # mirror x (keeps a right-handed frame)
    return T


def local_to_world(T, p):
    return (T[:3, :3] @ np.asarray(p, float).T).T + T[:3, 3]


def holes(kind, motor="rs05"):
    """Local hole openings: the RS05's from candidate-parts.json ('front' 8 x M3, 'back' 4 x M3, 'horn' 6 x M4); another
    motor's from its MOTORS bolt circles (evenly spaced, the first at +y)."""
    if motor != "rs05":
        m = MOTORS[motor]
        n, r, _ = m[kind]
        zz = dict(front=m["face_z"], back=m["back_z"], horn=m["out_z"])[kind]
        a = np.radians(90.0 + 360.0 / n * np.arange(n) + (180.0 / n if kind == "horn" else 0.0))
        return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, zz)]
    c = json.loads(CANDIDATES.read_text())["motors"]["RS05"]["mount_holes"]
    pre = dict(front="RS05.case+z", back="RS05.case-z", horn="RS05.horn+z")[kind]
    return np.array([h["opening_mm"] for h in c if h["hole_id"].startswith(pre)], float)


# ============================================================================================ B-rep helpers
def disc_x(x0, x1, y, z, r):
    return KC.cyl((x0, y, z), (x1, y, z), r)


def plate_x(x0, x1, outline):
    """A plate normal to x from x0 to x1 with a 2D outline in (y, z) (a build123d face)."""
    from build123d import Plane, extrude, Pos
    s = extrude(Plane.YZ.offset(x0) * outline, amount=x1 - x0).solids()[0]
    lo = s.bounding_box().min.X
    if abs(lo - x0) > 1e-3:        # a clockwise outline (normal -x) extrudes backwards: put the plate where it was asked
        s = Pos(x0 - lo, 0, 0) * s
    return s


def stadium(p0, p1, r):
    """2D face: a rounded bar of radius r between (y, z) points p0 and p1 (a hull of two circles)."""
    from build123d import Circle, Pos, Polygon
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = np.linalg.norm(d); n = np.array([-d[1], d[0]]) / L * r
    quad = Polygon(*[tuple(p0 + n), tuple(p1 + n), tuple(p1 - n), tuple(p0 - n)], align=None)
    return (quad + Pos(*p0) * Circle(r) + Pos(*p1) * Circle(r)).clean()


def fuse(parts):
    return KC.largest(KC.boolean("fuse", parts[0], parts[1:]))


def cut(a, tools):
    return KC.largest(KC.boolean("cut", a, tools))


def ring_holes_x(T, kind, x0, x1, r, motor="rs05"):
    """Bores along x through a cheek between x0 and x1 at the drum's `kind` hole positions (another motor: its own
    clearance radius)."""
    if motor != "rs05":
        r = MOTORS[motor][kind][2]
    P = local_to_world(T, holes(kind, motor))
    return [KC.cyl((x0 - 1, p[1], p[2]), (x1 + 1, p[1], p[2]), r) for p in P]


def to_mesh(solid, tol=0.08):
    v, f = solid.tessellate(tol, 0.3)
    return trimesh.Trimesh(np.array([[q.X, q.Y, q.Z] for q in v]), np.array(f), process=True)


def mesh_union(meshes):
    import manifold3d as M
    out = None
    for m in meshes:
        mm = KS.to_manifold(m)
        out = mm if out is None else out + mm
    return KS.to_trimesh(out)


def clip(mesh, z, keep="above"):
    """The part of a closed mesh above (or below) the plane z = const, closed (manifold intersection with a box)."""
    lo, hi = mesh.bounds - 5.0, mesh.bounds + 5.0
    lo, hi = lo[0].copy(), hi[1].copy()
    if keep == "above":
        lo[2] = z
    else:
        hi[2] = z
    b = trimesh.creation.box(extents=hi - lo)
    b.apply_translation((lo + hi) / 2)
    return KS.to_trimesh(KS.to_manifold(mesh) ^ KS.to_manifold(b))


# ============================================================================================ connectors (R side)
def case_cheeks(key, back_r=CASE_R, ring_r1=24.8, back_pin=False):
    """The two case cheeks of drum `key`: a disc on the back face and a ring on the housing ring, with sleeve bores."""
    T = drum_T(key)
    y, z = DRUMS[key]["yz"]
    xb = T[0, 3] + BACK_Z            # back face x (local z -13.5)
    xf = DRUMS[key]["face_x"]          # housing ring face x
    back = disc_x(xb - CHEEK_T, xb, y, z, back_r)
    back = cut(back, ring_holes_x(T, "back", xb - CHEEK_T, xb, KC.SLEEVES["M3"][0]))
    ring = cut(disc_x(xf, xf + CHEEK_T, y, z, ring_r1), [disc_x(xf - 1, xf + CHEEK_T + 1, y, z, RING_R0 + 0.5)]
               + ring_holes_x(T, "front", xf, xf + CHEEK_T, KC.SLEEVES["M3"][0]))
    parts = [back, ring]
    if back_pin:   # idler pin boss on the back cheek (the pin itself is a steel part)
        parts.append(disc_x(xb - CHEEK_T - 2.0, xb - CHEEK_T, y, z, BEARING_R))
    return parts, xb, xf


def output_hub(key, plate_x0):
    """The hub on drum `key`'s flange: a boss r HUB_R from the flange face to plate_x0, with the 6 x M4 bores and the
    three dowel holes."""
    y, z = DRUMS[key]["yz"]
    mo = DRUMS[key].get("motor", "rs05"); m = MOTORS[mo]
    T = drum_T(key)
    xo = DRUMS[key]["face_x"] + (m["out_z"] - m["face_z"])      # the output face (RS05: flush with the case face)
    boss = disc_x(xo, plate_x0, y, z, m["hub_r"])
    dowels = local_to_world(T, [(a, b, m["out_z"] + 3.0) for a, b in m["dowels"]])   # RS05: 3 x dia 4 on dia 19, 3 mm proud
    tools = [disc_x(xo - 1, xo + 3.4, p[1], p[2], m["dowel_r"]) for p in dowels]
    tools += ring_holes_x(T, "horn", xo, plate_x0 + PLATE_T, 2.2, mo)  # M4 clearance through boss and plate (RS05)
    return boss, tools


def arc_bar_x(x0, x1, y, z, r_in, t, psi0, psi1):
    """An arc bar about the x axis through (y, z): ring r_in .. r_in + t over psi0..psi1 (deg, from +z toward -y = front)."""
    from build123d import Circle, Pos
    ro = r_in + t
    w = KC.wedge(0.0, 0.0, 2 * ro, psi0, psi1)   # psi from +second axis toward +first axis in the sketch plane
    band = (Pos(y, z) * Circle(ro) - Pos(y, z) * Circle(r_in)) & (Pos(y, z) * w)
    face = KC.fillet_2d(band.faces()[0], 1.0, r_inner=1.0)
    return plate_x(x0, x1, face)


def hip_yaw_to_pitch(src):
    """Y: today's hub under the yaw horn (z >= HUB_CUT) on a column into a U about the hip drum."""
    key = "hip_pitch"
    y, z = DRUMS[key]["yz"]
    (back, ring), xb, xf = case_cheeks(key, ring_r1=24.8)[0], *case_cheeks(key, ring_r1=24.8)[1:]
    # the bar runs behind the drum (+y), clear of the pelvis floor above the drum's inner half
    bar = arc_bar_x(xb - CHEEK_T, xf + CHEEK_T, y, z, CASE_R + RUN, 3.0, 55.0, 115.0)
    from build123d import Pos, RectangleRounded
    zt = HUB_CUT + 4.0
    z_over = z + CASE_R + RUN                  # above the drum the column stays clear of its case
    col = plate_x(xf - 13.0, xf, Pos(6.0, 0.5 * (z_over + zt)) * RectangleRounded(26.0, zt - z_over, 3.0))
    web = plate_x(xf, xf + CHEEK_T, Pos(6.0, 0.5 * (z + 14.0 + zt)) * RectangleRounded(26.0, zt - z - 14.0, 3.0))   # on the ring cheek plane
    solid = fuse([back, ring, bar, col, web])
    solid = cut(solid, [disc_x(xf - 1, xf + CHEEK_T + 1, y, z, RING_R0 + 0.5)])   # the output hub passes the web
    new = to_mesh(solid)
    old = clip(src("R_hip_yaw_to_pitch_combined"), HUB_CUT, "above")
    return mesh_union([new, old]), solid


def hip_pitch_to_roll(src):
    """Y: a hub on the hip drum flange and a plate down to today's roll-servo arms (z <= ROLL_CUT)."""
    key = "hip_pitch"
    y, z = DRUMS[key]["yz"]
    xf = DRUMS[key]["face_x"]
    x0 = xf + CHEEK_T + RUN            # plate clears the ring cheek
    boss, tools = output_hub(key, x0)
    from build123d import Circle, Pos, RectangleRounded
    zp = 190.0 - ROLL_DROP + 10.0 + 6.0 + RUN          # roll case top lifted by the roll range ends, + run clearance
    outline = (Pos(y, z) * Circle(HUB_R + 1.5) + Pos(6.5, 0.5 * (z + zp)) * RectangleRounded(46.0, z - zp, 4.0)).clean()
    outline = KC.fillet_2d(outline.faces()[0], 3.0, r_inner=6.0)
    plate = plate_x(x0, x0 + PLATE_T, outline)
    solid = cut(fuse([boss, plate]), tools)
    old = clip(src("R_hip_pitch_to_roll_roll_flip"), ROLL_CUT + 1.0, "below")
    old.apply_translation([0, 0, -ROLL_DROP])
    bridges = [to_mesh(KC.box(min(old.bounds[1][0] - 6, x0), x0 + PLATE_T, y0, y1, ROLL_CUT - ROLL_DROP - 8, zp + 3.0))
               for y0, y1 in ((-17.0, -12.5), (25.5, 30.0))]   # down the horn and idler arms only
    return mesh_union([to_mesh(solid), old] + bridges), solid


def thigh(src):
    """H: today's roll-case cage (z >= THIGH_CUT) on two cheeks that grip the knee drum; knee idler pin boss inside."""
    key = "knee"
    y, z = DRUMS[key]["yz"]
    (back, ring, pinboss), xb, xf = case_cheeks(key, back_pin=True)[0], *case_cheeks(key, back_pin=True)[1:]
    from build123d import Pos, RectangleRounded
    zt = THIGH_CUT + 4.0
    web = lambda x0, x1: plate_x(x0, x1, Pos(4.0, 0.5 * (z + 8 + zt)) * RectangleRounded(42.0, zt - z - 8, 4.0))
    cheeks = [web(xb - CHEEK_T, xb), web(xf, xf + CHEEK_T)]
    solid = fuse([back, ring, pinboss] + cheeks)
    for kind, x0, x1 in (("back", xb - CHEEK_T, xb), ("front", xf, xf + CHEEK_T)):
        solid = cut(solid, ring_holes_x(drum_T(key), kind, x0, x1, KC.SLEEVES["M3"][0]))
    solid = cut(solid, [disc_x(xf - 1, xf + CHEEK_T + 1, y, z, RING_R0 + 0.5),
                        disc_x(xb - CHEEK_T - 3.0, xb - 0.5, y, z, PIN_R)])        # the knee idler pin, pressed in
    old = clip(src("R_thigh_roll_flip"), THIGH_CUT, "above")
    old.apply_translation([0, 0, -ROLL_DROP])
    return mesh_union([to_mesh(solid), old]), solid


def shin(src):
    """H: outer plate on the knee flange, inner arm on the knee idler pin; at the ankle a back-face disc with the ankle
    idler pin and a ring cheek, joined to the outer plate above the ankle (clear of the coupler hub)."""
    kn, an = DRUMS["knee"], DRUMS["ankle_pitch"]
    yk, zk = kn["yz"]; ya, za = an["yz"]
    xfk = kn["face_x"]; xfa = an["face_x"]
    x_out0 = xfk + CHEEK_T + RUN                       # outer plate (clears the thigh ring cheek)
    boss, tools = output_hub("knee", x_out0)
    xb_k = drum_T("knee")[0, 3] + BACK_Z               # knee back face
    x_in1 = xb_k - CHEEK_T - 2.0 - RUN                 # inner arm (clears the thigh back cheek and its pin boss)
    x_in0 = x_in1 - PLATE_T
    from build123d import Circle, Pos
    outer_outline = KC.fillet_2d(stadium((yk, zk), (ya + 2.0, za + 24.0), 15.5).faces()[0], 3.0, r_inner=5.0)
    outer = plate_x(x_out0, x_out0 + PLATE_T, outer_outline)
    outer = cut(outer, [disc_x(x_out0 - 1, x_out0 + PLATE_T + 1, ya, za, RING_R0 + 1.0)])   # coupler hub passes
    inner_outline = KC.fillet_2d(stadium((yk, zk), (ya, za), 12.0).faces()[0], 3.0, r_inner=5.0)
    inner = plate_x(x_in0, x_in1, inner_outline)
    knee_bearing = disc_x(x_in0, x_in1, yk, zk, BEARING_R + 1.5)
    # ankle: back-face disc (case grip) bridging to the inner plate, and a ring cheek bridged to the outer plate
    Ta = drum_T("ankle_pitch")
    xb_a = Ta[0, 3] + BACK_Z
    back_a = disc_x(x_in1, xb_a, ya, za, CASE_R)
    ring_a = disc_x(xfa, x_out0, ya, za, 26.0)
    bridge = plate_x(xfa, x_out0 + 0.01, Pos(ya, za + 21.0) * Circle(7.0))
    solid = fuse([boss, outer, inner, knee_bearing, back_a, ring_a, bridge])
    solid = cut(solid, tools + [disc_x(x_in0 - 1, x_in1 + 1, yk, zk, PIN_R + 0.1),
                                disc_x(x_in0 - 1, xb_a - 0.5, ya, za, PIN_R),          # the ankle idler pin, pressed in
                                disc_x(xfa - 1, x_out0 + 1, ya, za, RING_R0 + 0.5)]
                + ring_holes_x(Ta, "back", x_in1, xb_a, KC.SLEEVES["M3"][0])
                + ring_holes_x(Ta, "front", xfa, x_out0, KC.SLEEVES["M3"][0]))
    return to_mesh(solid), solid


def ankle_coupler(src):
    """U: outer plate on the ankle flange, inner arm on the ankle idler pin, into today's foot-roll grip."""
    an = DRUMS["ankle_pitch"]
    ya, za = an["yz"]
    xfa = an["face_x"]
    x_out0 = xfa + CHEEK_T + RUN + PLATE_T + RUN   # outside the shin's outer plate
    boss, tools = output_hub("ankle_pitch", x_out0)
    Ta = drum_T("ankle_pitch")
    xb_a = Ta[0, 3] + BACK_Z
    shin_in0 = drum_T("knee")[0, 3] + BACK_Z - CHEEK_T - 2.0 - RUN - PLATE_T
    x_in1 = shin_in0 - RUN
    x_in0 = x_in1 - 3.5
    old = clip(src("R_ankle_coupler_combined"), COUPLER_CUT, "below")
    zb = COUPLER_CUT - 6.0
    outline_o = KC.fillet_2d(stadium((ya, za), (ya, zb), HUB_R + 1.5).faces()[0], 3.0, r_inner=5.0)
    outline_i = KC.fillet_2d(stadium((ya, za), (ya, zb), BEARING_R + 2.0).faces()[0], 3.0, r_inner=5.0)
    outer = plate_x(x_out0, x_out0 + PLATE_T, outline_o)
    inner = plate_x(x_in0, x_in1, outline_i)
    lo, hi = old.bounds
    foot_o = KC.box(min(hi[0] - 4.0, x_out0), x_out0 + PLATE_T, ya - 12, ya + 12, COUPLER_CUT - 3.0, COUPLER_CUT + 0.5)
    foot_i = KC.box(x_in0, max(lo[0] + 4.0, x_in1), ya - 9, ya + 9, COUPLER_CUT - 3.0, COUPLER_CUT + 0.5)
    solid = cut(fuse([boss, outer, inner, foot_o, foot_i]), tools + [disc_x(x_in0 - 1, x_in1 + 1, ya, za, PIN_R + 0.1)])
    return mesh_union([to_mesh(solid), old]), solid


def thigh_flush(src):
    """P1 flush cap: today's roll-case cage (z >= THIGH_CUT) on one medial plate, the knee's back-face cap (r CASE_R, 4 x M3)
    and a web up to the cage, its outer face the leg's medial skin."""
    from build123d import Circle, Pos, RectangleRounded
    key = "knee"
    y, z = DRUMS[key]["yz"]
    T = drum_T(key)
    xb = T[0, 3] + BACK_Z
    zt = THIGH_CUT + 4.0
    face = (Pos(y, z) * Circle(CASE_R) + Pos(4.0, 0.5 * (z + zt)) * RectangleRounded(42.0, zt - z, 4.0)).clean()
    face = KC.fillet_2d(face.faces()[0], 3.0, r_inner=6.0)
    solid = cut(plate_x(xb - PLATE_T, xb, face), ring_holes_x(T, "back", xb - PLATE_T, xb, KC.SLEEVES["M3"][0]))
    old = clip(src("R_thigh_roll_flip"), THIGH_CUT, "above")
    old.apply_translation([0, 0, -ROLL_DROP])
    return mesh_union([to_mesh(solid), old]), solid


def shin_flush(src):
    """P1 flush cap, I: one flat lateral plate, the leg's lateral skin from knee to ankle: on the knee flange (hub boss RUN
    off the case face, 6 x M4 + dowels) and seated on the ankle drum's back face (4 x M3)."""
    kn, an = DRUMS["knee"], DRUMS["ankle_pitch"]
    yk, zk = kn["yz"]; ya, za = an["yz"]
    x0 = kn["face_x"] + RUN
    boss, tools = output_hub("knee", x0)
    outline = KC.fillet_2d(stadium((yk, zk), (ya, za), CASE_R).faces()[0], 3.0, r_inner=5.0)
    solid = cut(fuse([boss, plate_x(x0, x0 + PLATE_T, outline)]),
                tools + ring_holes_x(drum_T("ankle_pitch"), "back", x0, x0 + PLATE_T, KC.SLEEVES["M3"][0]))
    return to_mesh(solid), solid


def ankle_coupler_flush(src):
    """P1 flush cap: a medial plate on the ankle flange (output medial; hub boss RUN off the case face), the leg's medial skin
    at the ankle, down and across under the drum into today's foot-roll grip (kept, z <= COUPLER_CUT)."""
    an = DRUMS["ankle_pitch"]
    ya, za = an["yz"]
    T = drum_T("ankle_pitch")
    xo = an["face_x"]
    x1 = xo - RUN; x0 = x1 - PLATE_T
    m = MOTORS["rs05"]
    boss = disc_x(x1, xo, ya, za, HUB_R)
    dow = local_to_world(T, [(a, b, m["out_z"] + 3.0) for a, b in m["dowels"]])
    tools = [disc_x(xo - 3.4, xo + 1.0, p[1], p[2], m["dowel_r"]) for p in dow] + ring_holes_x(T, "horn", x0, xo, 2.2)
    old = clip(src("R_ankle_coupler_combined"), COUPLER_CUT, "below")
    zb = COUPLER_CUT - 6.0
    plate = plate_x(x0, x1, KC.fillet_2d(stadium((ya, za), (ya, zb), HUB_R + 1.5).faces()[0], 3.0, r_inner=5.0))
    lo, hi = old.bounds
    # under the drum, both grip arms: 0.5 mm over the foot-roll case (top z 31.4), 2 mm under the drum (bottom z 38)
    bridge = KC.box(x0, max(hi[0] - 4.0, x1), ya - 12, ya + 12, COUPLER_CUT - 2.1, COUPLER_CUT + 2.0)
    solid = cut(fuse([boss, plate, bridge]), tools)
    return mesh_union([to_mesh(solid), old]), solid


def shoulder_bracket(src):
    """U on the torso: back-face disc and ring cheek on the shoulder drum, an arc bar over it, a foot to the chassis."""
    key = "shoulder_pitch"
    y, z = DRUMS[key]["yz"]
    (back, ring), xb, xf = case_cheeks(key)[0], *case_cheeks(key)[1:]
    bar = arc_bar_x(xb - CHEEK_T, xf + CHEEK_T, y, z, CASE_R + RUN, 3.0, 95.0, 140.0)   # low behind the drum, 2.8 mm over the cells
    foot = KC.box(xb - CHEEK_T - 12.0, xb, y + 14.0, y + 26.0, z - 8.0, z + 4.0)          # to the chassis
    return to_mesh(fuse([back, ring, bar, foot])), None


def shoulder_hub(src):
    key = "shoulder_pitch"
    xf = DRUMS[key]["face_x"]
    boss, tools = output_hub(key, 83.0 + 0.0)
    hub = to_mesh(cut(boss, tools))
    conn = src("R_shoulder_pitch_to_roll_combined").apply_translation([0, 0, SHOULDER_RAISE])
    return KS.to_trimesh(KS.to_manifold(hub) - KS.to_manifold(conn)), None


def _mirror_elbow(m):
    """Mesh of the virtual elbow (output +x) mirrored about x = ELBOW_C to the real one (output medial)."""
    m = m.copy()
    M = np.eye(4); M[0, 0] = -1.0; M[0, 3] = 2.0 * ELBOW_C
    m.apply_transform(M)
    return m


def upper_arm_elbow(src):
    """U on the upper arm: today's yaw-horn region (kept, z >= ELBOW_HUB_CUT, raised with the shoulder) on webs down to the
    elbow drum's back-face disc (lateral) and front cheek (medial), a bar over the drum. A motor with no back mounting face
    (AKE40-6) hangs from its front cheek alone, as its maker mounts it; its bar then ends over the back face."""
    key = "elbow_v"
    mo, m = ELBOW_MOTOR, EM
    y, z = DRUMS[key]["yz"]
    T = drum_T(key)
    xb, xf = T[0, 3] + m["back_z"], DRUMS[key]["face_x"]
    r_ring = m["case_r"] + 1.8
    parts = []
    if E_BACK_MOUNT:
        parts.append(cut(disc_x(xb - EC, xb, y, z, m["case_r"]), ring_holes_x(T, "back", xb - EC, xb, KC.SLEEVES["M3"][0], mo)))
        x_lo = xb - EC
    else:
        x_lo = xb
    if ELBOW_TWO_SIDED:
        parts.append(disc_x(xb - EC - 1.5, xb - EC, y, z, 7.0))
    if E_RING:
        parts.append(cut(disc_x(xf, xf + EC, y, z, r_ring), [disc_x(xf - 1, xf + EC + 1, y, z, m["ring_r0"] + 0.5)]
                         + ring_holes_x(T, "front", xf, xf + EC, KC.SLEEVES["M3"][0], mo)))
    from build123d import Pos, RectangleRounded
    zt = ELBOW_HUB_CUT + 1.0
    zr = z + m["case_r"] - 8.0
    web = lambda x0, x1: plate_x(x0, x1, Pos(y - 2.0, 0.5 * (zr + zt)) * RectangleRounded(24.0, zt - zr, 3.0))
    if x_lo < xb:
        parts.append(web(xb - EC, xb))
    x_hi = xf + EC if E_RING else xf - 1.0
    parts += ([web(xf, xf + EC)] if E_RING else []) + [KC.box(x_lo, x_hi, y - 12.0, y + 8.0, z + m["case_r"] + RUN, zt)]
    solid = fuse(parts)
    if ELBOW_TWO_SIDED:
        solid = cut(solid, [disc_x(xb - EC - 3.0, xb - 0.5, y, z, PIN_R)])
    old = clip(src("R_upper_arm_yaw_to_elbow_combined").apply_translation([0, 0, SHOULDER_RAISE]), ELBOW_HUB_CUT, "above")
    return mesh_union([_mirror_elbow(to_mesh(solid)), old]), None


def forearm_elbow(src):
    """U on the forearm: a plate on the elbow output (medial), turning in under the drum and down the arm's middle into
    today's wrist-side forearm column (kept, z <= ELBOW_FORE_CUT, raised with the shoulder)."""
    key = "elbow_v"
    m = EM
    y, z = DRUMS[key]["yz"]
    T = drum_T(key)
    xb, xf = T[0, 3] + m["back_z"], DRUMS[key]["face_x"]
    x_o0 = xf + max((EC if E_RING else 0.0) + RUN, m["out_z"] - m["face_z"])
    boss, tools = output_hub(key, x_o0)
    x_i1 = xb - EC - 1.5 - RUN
    r_ring = m["case_r"] + (1.8 if E_RING else 0.0)
    zb = ELBOW_FORE_CUT - 6.0 if ELBOW_TWO_SIDED else z - (r_ring + RUN) - 2.0
    outer = plate_x(x_o0, x_o0 + EP, KC.fillet_2d(stadium((y, z), (y, zb), m["hub_r"] + 1.0).faces()[0], 3.0, r_inner=5.0))
    if ELBOW_TWO_SIDED:
        inner = plate_x(x_i1 - EP, x_i1, KC.fillet_2d(stadium((y, z), (y, zb), 9.5).faces()[0], 3.0, r_inner=5.0))
        floor = KC.box(x_i1 - EP, x_o0 + EP, y - 11.0, y + 11.0, zb - 4.0, zb + 3.0)    # joins the two arms under the drum
        solid = cut(fuse([boss, outer, inner, floor]), tools + [disc_x(x_i1 - EP - 1, x_i1 + 1, y, z, PIN_R + 0.1)])
    else:   # the output plate turns in under the drum and runs down the arm's middle into today's forearm column
        fz0 = ELBOW_FORE_CUT - 4.0
        floor = KC.box(ELBOW_C, x_o0 + EP, y - 9.0, y + 9.0, zb - 7.0, zb + 2.0)
        column = KC.box(ELBOW_C - 8.0, ELBOW_C + 8.0, y - 8.0, y + 8.0, fz0, zb - 6.0)
        solid = cut(fuse([boss, outer, floor, column]), tools)
    old = clip(src("R_forearm_elbow_to_wrist_combined").apply_translation([0, 0, SHOULDER_RAISE]), ELBOW_FORE_CUT, "below")
    return mesh_union([_mirror_elbow(to_mesh(solid)), old]), None


def pin(key, x0, x1):
    y, z = DRUMS[key]["yz"]
    return to_mesh(disc_x(x0, x1, y, z, PIN_R))


# ============================================================================================ shells
def radial(P, c):
    d = P[:, :2] - np.asarray(c)
    return np.hypot(d[:, 0], d[:, 1]), np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0


def grow_field(shell_meshes, needs, c, zr, dz=1.0, dth=3.0):
    """Outward growth (mm) on a (z, angle) grid about the vertical axis through c: how far the room each new part needs
    lies outside today's outer skin, dilated and smoothed (never negative)."""
    from scipy.ndimage import gaussian_filter, grey_dilation
    z = np.arange(zr[0], zr[1] + dz, dz)
    th = np.arange(0.0, 360.0, dth)
    skin = np.zeros((len(z), len(th)))
    for m in shell_meshes:
        r, a = radial(m.vertices, c)
        iz = np.clip(((m.vertices[:, 2] - z[0]) / dz).round().astype(int), 0, len(z) - 1)
        ia = (a / dth).round().astype(int) % len(th)
        np.maximum.at(skin, (iz, ia), r)
    # fill holes in the skin map along the angle and z (max of neighbours) so gaps in the sampling read as skin
    skin = grey_dilation(skin, size=(3, 3), mode="wrap")
    need = np.zeros_like(skin)
    for m in needs:
        m, margin = m if isinstance(m, tuple) else (m, GAP + WALL)     # margin: mm, or a function of the points
        P = m.sample(40000) if len(m.faces) else m.vertices
        r, a = radial(P, c)
        ok = (P[:, 2] >= z[0]) & (P[:, 2] <= z[-1])
        iz = ((P[ok, 2] - z[0]) / dz).round().astype(int)
        ia = (a[ok] / dth).round().astype(int) % len(th)
        mg = margin(P[ok]) if callable(margin) else margin
        np.maximum.at(need, (iz, ia), r[ok] + mg)
    grow = np.where((need > 0) & (skin > 0), np.maximum(need - skin, 0.0), 0.0)
    grow = grey_dilation(grow, size=(9, 7), mode="wrap")
    sig = (GROW_SIGMA[0] / dz, GROW_SIGMA[1] / dth)
    sm = gaussian_filter(grow, sig, mode="wrap")
    peak = gaussian_filter(grey_dilation(grow, size=(int(4 * sig[0]) | 1, int(4 * sig[1]) | 1), mode="wrap"), sig, mode="wrap")
    field = np.maximum(sm, np.minimum(peak, grow.max())) if grow.max() > 0 else sm
    return z, th, field, float(grow.max())


def grow_field_y(shell_meshes, needs, cy, zr, xr, dz=1.0, dx=1.0):
    """Slim elbow: growth (mm) front (-y) and back (+y) only, on a (z, x) grid: how far the room each new part needs lies
    beyond today's skin along y from the plane y = cy. The arm keeps today's width (the radial field turns a need at the
    front or a corner into width as well). Returns z, x, (front, back) fields."""
    from scipy.ndimage import gaussian_filter, grey_dilation
    z = np.arange(zr[0], zr[1] + dz, dz)
    x = np.arange(xr[0], xr[1] + dx, dx)
    fields = []
    for sgn in (-1.0, 1.0):
        skin = np.zeros((len(z), len(x)))
        for m in shell_meshes:
            V = m.vertices
            d = sgn * (V[:, 1] - cy)
            ok = d > 0
            iz = np.clip(((V[ok, 2] - z[0]) / dz).round().astype(int), 0, len(z) - 1)
            ix = np.clip(((V[ok, 0] - x[0]) / dx).round().astype(int), 0, len(x) - 1)
            np.maximum.at(skin, (iz, ix), d[ok])
        skin = grey_dilation(skin, size=(3, 3))
        need = np.zeros_like(skin)
        for m in needs:
            m, margin = m if isinstance(m, tuple) else (m, GAP + WALL)
            P = m.sample(40000) if len(m.faces) else m.vertices
            d = sgn * (P[:, 1] - cy)
            ok = (d > 0) & (P[:, 2] >= z[0]) & (P[:, 2] <= z[-1]) & (P[:, 0] >= x[0]) & (P[:, 0] <= x[-1])
            iz = ((P[ok, 2] - z[0]) / dz).round().astype(int)
            ix = ((P[ok, 0] - x[0]) / dx).round().astype(int)
            mg = margin(P[ok]) if callable(margin) else margin
            np.maximum.at(need, (iz, ix), d[ok] + mg)
        grow = np.where((need > 0) & (skin > 0), np.maximum(need - skin, 0.0), 0.0)
        grow = grey_dilation(grow, size=(7, 7))
        if grow.max() > 0:         # smoothed, but the peak kept (as grow_field): the skin reaches every need
            sig = (GROW_SIGMA[0] / dz, GROW_SIGMA[0] / dx)
            sm = gaussian_filter(grow, sig)
            peak = gaussian_filter(grey_dilation(grow, size=(int(4 * sig[0]) | 1, int(4 * sig[1]) | 1)), sig)
            grow = np.maximum(sm, np.minimum(peak, grow.max()))
        fields.append(grow)
    return z, x, fields, float(max(f.max() for f in fields))


def apply_growth_y(mesh, cy, z, x, fields, band=None):
    """Stretch each half of the shell along y away from y = cy so its skin moves out by the field at (z, x); a vertex moves
    in proportion to its distance from cy relative to the skin there (inner and outer skins stay in step). With `band`
    (flush leg), the outer `band` mm move rigidly by the full field and the rest ramps to zero over FLUSH_RAMP: the
    proportional stretch moves the inner face g x wall / skin less than the skin and used up the gap over the ankle drum."""
    from scipy.interpolate import RegularGridInterpolator
    out = mesh.copy()
    V = out.vertices
    q = np.c_[np.clip(V[:, 2], z[0], z[-1]), np.clip(V[:, 0], x[0], x[-1])]
    moved = 0.0
    home = np.sign(np.median(V[:, 1]) - cy)   # band mode: a cover moves only on its own side (the back cover laps 1 mm past the seam)
    for sgn, f in zip((-1.0, 1.0), fields):
        if band is not None and sgn != home:
            continue
        d = sgn * (V[:, 1] - cy)
        side = d > 0
        g = RegularGridInterpolator((z, x), f, bounds_error=False, fill_value=0.0)(q[side])
        skin = RegularGridInterpolator((z, x), _skin_y(mesh, cy, sgn, z, x), bounds_error=False, fill_value=0.0)(q[side])
        if band is None:
            w = np.clip(d[side] / np.maximum(skin, 1.0), 0.0, 1.0)
        else:
            t = np.clip((d[side] - (skin - band - FLUSH_RAMP)) / FLUSH_RAMP, 0.0, 1.0)
            w = t * t * (3 - 2 * t)
        V[side, 1] += sgn * g * w
        moved = max(moved, float(g.max()) if len(g) else 0.0)
    return out, moved


def _skin_y(mesh, cy, sgn, z, x):
    from scipy.ndimage import grey_dilation, maximum_filter
    s = np.zeros((len(z), len(x)))
    V = mesh.vertices
    d = sgn * (V[:, 1] - cy)
    ok = d > 0
    iz = np.clip(((V[ok, 2] - z[0]) / (z[1] - z[0])).round().astype(int), 0, len(z) - 1)
    ix = np.clip(((V[ok, 0] - x[0]) / (x[1] - x[0])).round().astype(int), 0, len(x) - 1)
    np.maximum.at(s, (iz, ix), d[ok])
    return maximum_filter(grey_dilation(s, size=(3, 3)), size=(5, 5))


def _plane_points(face_fn, step=1.0):
    """(y, z) points on a grid inside a build123d face (the cap outline)."""
    from build123d import Vector
    f = face_fn()
    bb = f.bounding_box()
    ys = np.arange(bb.min.X, bb.max.X + step, step); zs = np.arange(bb.min.Y, bb.max.Y + step, step)
    Y, Z = np.meshgrid(ys, zs)
    P = np.c_[Y.ravel(), Z.ravel()]
    ok = np.array([f.is_inside(Vector(a, b, 0)) for a, b in P])
    return P[ok]


def _flush_targets_shin():
    kn, an = DRUMS["knee"], DRUMS["ankle_pitch"]
    P = _plane_points(lambda: stadium(kn["yz"], an["yz"], CASE_R).faces()[0])
    return {1.0: (L_X_LAT, P), -1.0: (L_X_MED, P)}


def _flush_targets_thigh():
    from build123d import Circle, Pos, RectangleRounded
    y, z = DRUMS["knee"]["yz"]
    zt = THIGH_CUT + 4.0
    disc = _plane_points(lambda: (Pos(y, z) * Circle(CASE_R)).faces()[0])
    med = _plane_points(lambda: (Pos(y, z) * Circle(CASE_R) + Pos(4.0, 0.5 * (z + zt)) * RectangleRounded(42.0, zt - z, 4.0)).clean().faces()[0])
    return {1.0: (L_X_LAT, disc), -1.0: (L_X_MED, med)}


FLUSH_TARGETS = dict(thigh=_flush_targets_thigh, shin=_flush_targets_shin)


FLUSH_WALL, FLUSH_RAMP = 2.5, 14.0   # the outer band that moves whole (the 2.1 mm wall + margin) and the ramp inside it, mm


def flush_field_x(shell_meshes, targets, cx, zr, dz=1.0):
    """Leg flush caps: per side (medial -1, lateral +1) the skin's reach from x = cx along z (the 99th percentile of the
    shells' vertices in each 1 mm slab, smoothed) and the x shift (mm, <= 0: inward only) that puts it on the cap plane
    where the cap outline spans that z, faded out over about 2 GROW_SIGMA beyond it. One value per z: a (z, y) grid made
    the curved side walls tear (2026-12-08)."""
    from scipy.ndimage import gaussian_filter1d
    z = np.arange(zr[0], zr[1] + dz, dz)
    skins, shifts = [], []
    for sgn in (-1.0, 1.0):
        sk = np.zeros(len(z))
        V = np.vstack([m.vertices for m in shell_meshes])
        d = sgn * (V[:, 0] - cx); ok = d > 0
        iz = np.clip(((V[ok, 2] - z[0]) / dz).round().astype(int), 0, len(z) - 1)
        for k in np.unique(iz):
            sk[k] = np.percentile(d[ok][iz == k], 99)
        has = sk > 0
        sk = np.interp(z, z[has], sk[has])
        sk = gaussian_filter1d(sk, 3.0 / dz, mode="nearest")
        xt, P = targets[sgn]
        inside = (z >= P[:, 1].min()) & (z <= P[:, 1].max())
        delta = np.where(inside, np.minimum(sgn * (xt - cx) - sk, 0.0), 0.0)
        w = gaussian_filter1d(inside.astype(float), GROW_SIGMA[0] / dz, mode="nearest")
        ext = gaussian_filter1d(delta, GROW_SIGMA[0] / dz, mode="nearest") / np.maximum(w, 1e-6)
        shift = np.where(inside, delta, ext * np.clip(w / 0.5, 0.0, 1.0))
        skins.append(sk); shifts.append(gaussian_filter1d(shift, 1.0 / dz, mode="nearest"))
    return z, skins, shifts


def apply_flush_x(mesh, cx, z, skins, shifts):
    """Move each half of the shell along x by the shift at its z: the outer FLUSH_WALL mm below the skin whole, ramping to
    nothing over FLUSH_RAMP mm further in (a monotonic map in x: nothing folds or tears)."""
    out = mesh.copy()
    V = out.vertices
    for sgn, sk, sh in zip((-1.0, 1.0), skins, shifts):
        d = sgn * (V[:, 0] - cx); side = d > 0
        S = np.interp(V[side, 2], z, sk); D = np.interp(V[side, 2], z, sh)
        t = np.clip((d[side] - (S - FLUSH_WALL - FLUSH_RAMP)) / FLUSH_RAMP, 0.0, 1.0)
        V[side, 0] += sgn * D * t * t * (3.0 - 2.0 * t)
    return out


def apply_growth(mesh, c, z, th, field):
    """Push every vertex radially out by the field at its (z, angle) (inner and outer skins move together)."""
    from scipy.interpolate import RegularGridInterpolator
    th2 = np.r_[th, 360.0]
    f2 = np.c_[field, field[:, :1]]
    it = RegularGridInterpolator((z, th2), f2, bounds_error=False, fill_value=0.0)
    r, a = radial(mesh.vertices, c)
    g = it(np.c_[np.clip(mesh.vertices[:, 2], z[0], z[-1]), a])
    d = mesh.vertices[:, :2] - np.asarray(c)
    u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    out = mesh.copy()
    out.vertices[:, :2] += u * g[:, None]
    return out, float(g.max())


# ============================================================================================ cuts
def drum_clear(key, side="R", pad=RUN):
    """The drum's case cylinder grown by pad (a cutter), in the body frame."""
    T = drum_T(key, side)
    c = trimesh.creation.cylinder(radius=CASE_R + pad, height=(FACE_Z - BACK_Z) + 2 * pad + 3.0, sections=96)
    c.apply_translation([0, 0, 0.5 * (FACE_Z + BACK_Z) + 1.5])
    c.apply_transform(T)
    return c


def case_clear(key, side="R", pad=GAP):
    """The drum's case grown by pad radially and past its back face only (a cutter): a flush cover's wall, drawn in to the
    cap plane, must not reach past its cap into the case; the face side is left as it is."""
    T = drum_T(key, side)
    c = trimesh.creation.cylinder(radius=CASE_R + pad, height=(FACE_Z - BACK_Z) + pad, sections=96)
    c.apply_translation([0, 0, 0.5 * (FACE_Z + BACK_Z - pad)])
    c.apply_transform(T)
    return c


def swept(mesh, joint, step_deg=5.0, pad=RUN, sign=1.0):
    """mesh swept about the joint's axis over its declared range (body definitions), grown by pad (a cutter)."""
    import bom_config as BOM_CONFIG
    lo, hi = BOM_CONFIG.joint_range(joint)
    j = JOINTS[joint]
    out = None
    base = KS.to_manifold(mesh)
    for a in np.arange(lo, hi + 1e-6, step_deg):
        R = trimesh.transformations.rotation_matrix(np.radians(sign * a), j["axis_world_neutral"], j["origin_world_mm"])
        m = KS.to_manifold(mesh.copy().apply_transform(R))
        out = m if out is None else out + m
    hull = KS.to_trimesh(out)
    # grow by pad: Minkowski with a small sphere is costly; offset the hull outward along vertex normals instead
    hull.vertices += hull.vertex_normals * pad
    return hull


JOINTS = {}


def hip_invsweep(mesh, pad=RUN):
    """A part fixed above the hip pitch joint, seen from the hip roll link over the pitch x roll ranges (10 deg pitch steps,
    five roll steps), grown by pad: the room a thigh part leaves it."""
    import bom_config as BOM_CONFIG
    jp, jr = JOINTS["R_hip_pitch"], JOINTS["R_hip_roll"]
    lo_p, hi_p = BOM_CONFIG.joint_range("R_hip_pitch")
    lo_r, hi_r = BOM_CONFIG.joint_range("R_hip_roll")
    acc = None
    for a in np.arange(lo_p, hi_p + 1e-6, 10.0):
        Rp = trimesh.transformations.rotation_matrix(np.radians(a), jp["axis_world_neutral"], jp["origin_world_mm"])
        for b in (lo_r, 0.5 * lo_r, 0.0, 0.5 * hi_r, hi_r):
            Rr = trimesh.transformations.rotation_matrix(np.radians(b), jr["axis_world_neutral"], jr["origin_world_mm"])
            m = KS.to_manifold(mesh.copy().apply_transform(np.linalg.inv(Rp @ Rr)))
            acc = m if acc is None else acc + m
    sw = KS.to_trimesh(acc); sw.vertices += sw.vertex_normals * pad
    return sw
CHEEK_RIM_Z = 248.0        # today's hip cheek is kept above this height (its flared rim under the pelvis)


def hip_cheek(src, new_meshes):
    """The hip cheek around the drum: a calm sleeve coaxial with the pitch axis (r CASE_R + RUN .. + 2.1 wall) from the
    back face to the ring cheek, joined to today's rim (z >= CHEEK_RIM_Z), cut where the U, the Y (over the pitch range)
    and the roll case (over pitch x roll ranges) pass. Like today's cheek it sleeves the hip-pitch motor; the Y stays
    outside it."""
    import bom_config as BOM_CONFIG
    y, z = DRUMS["hip_pitch"]["yz"]
    T = drum_T("hip_pitch")
    xb = T[0, 3] + BACK_Z
    xf = DRUMS["hip_pitch"]["face_x"]
    r0, r1 = CASE_R + RUN, CASE_R + RUN + WALL
    outer = trimesh.creation.cylinder(radius=r1, segment=[[xb - 0.5, y, z], [xf - 0.5, y, z]], sections=128)
    inner = trimesh.creation.cylinder(radius=r0, segment=[[xb - 2.0, y, z], [xf + 1.0, y, z]], sections=128)
    sleeve = KS.to_manifold(outer) - KS.to_manifold(inner)
    rim = clip(src("R_hip_cheek_shell"), CHEEK_RIM_Z, "above")
    shell = sleeve + KS.to_manifold(rim)
    shell = shell - KS.to_manifold(drum_clear("hip_pitch"))
    u = new_meshes["R_hip_yaw_to_pitch_rs05:R"].copy(); u.vertices += u.vertex_normals * RUN
    shell = shell - KS.to_manifold(u)
    shell = shell - KS.to_manifold(swept(new_meshes["R_hip_pitch_to_roll_rs05:R"], "R_hip_pitch"))
    for torso_shell in ("pelvis_core_front", "pelvis_core_back"):     # the pelvis floor over the hip yaw range
        shell = shell - KS.to_manifold(swept(src(torso_shell), "R_hip_yaw", step_deg=10.0, sign=-1.0))
    case = src("R_roll_STS3250_case").apply_translation([0, 0, -ROLL_DROP])
    jp, jr = JOINTS["R_hip_pitch"], JOINTS["R_hip_roll"]
    lo_p, hi_p = BOM_CONFIG.joint_range("R_hip_pitch")
    lo_r, hi_r = BOM_CONFIG.joint_range("R_hip_roll")
    acc = None
    for a in np.arange(lo_p, hi_p + 1e-6, 10.0):
        Rp = trimesh.transformations.rotation_matrix(np.radians(a), jp["axis_world_neutral"], jp["origin_world_mm"])
        for b in (lo_r, 0.5 * lo_r, 0.0, hi_r):
            Rr = trimesh.transformations.rotation_matrix(np.radians(b), jr["axis_world_neutral"], jr["origin_world_mm"])
            m = KS.to_manifold(case.convex_hull.copy().apply_transform(Rp @ Rr))
            acc = m if acc is None else acc + m
    sw = KS.to_trimesh(acc); sw.vertices += sw.vertex_normals * RUN
    shell = shell - KS.to_manifold(sw)
    return KS.to_trimesh(shell)


# ============================================================================================ build
def mirror_mesh(m):
    m = m.copy()
    m.apply_transform(np.diag([-1.0, 1, 1, 1]))   # trimesh flips the winding of a reflection itself
    return m


def part_row(name, link, role, mesh_path, mesh, *, kind, doc, mass_kg=None, step=None, color=(230, 120, 30, 255)):
    lo, hi = mesh.bounds
    row = dict(name=name, owning_link=link, role=role, mesh=str(mesh_path.relative_to(ROOT)), mesh_units="mm",
               bounds_mm=[[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]],
               mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(), color=list(color),
               display_group="mechanism", display_groups=["mechanism"], parent_assembly="rs05_body",
               rs05_new=True, rs05_kind=kind, notes=doc, volume_mm3=round(float(abs(mesh.volume)), 1))
    if mass_kg is not None:
        row["mass_kg"] = round(mass_kg, 4)
        row["mass_basis"] = "RS05 catalogue 191 g" if role == "motor" else (
            f"mesh volume x {DENSITY_G_MM3 * 1e3:g} g/cm3 (printed connector study density, rs05_body.py)")
    if step:
        row["native_step"] = str(step.relative_to(ROOT))
    return row


def build(out_dir=OUT):
    t0 = time.time()
    out_dir = Path(os.path.abspath(out_dir))   # keep symlinked artifacts inside the checkout
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    from bodylib import load_mesh
    man = json.loads(SOURCE.read_text())
    by = {p["name"]: p for p in man["parts"]}

    def src(name):
        p = by[name]
        m = load_mesh(p["mesh"])
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        return m

    remove = {n.format(s=s) for n in REMOVE for s in ("R", "L")}
    JOINTS.update({j["name"]: dict(j) for j in man["joints"]})
    JOINTS["R_hip_pitch"]["origin_world_mm"] = [JOINTS["R_hip_pitch"]["origin_world_mm"][0], DRUMS["hip_pitch"]["yz"][0],
                                                DRUMS["hip_pitch"]["yz"][1]]
    for jn, j in JOINTS.items():                          # arm joints move up with the shoulder
        if jn[:2] in ("R_", "L_") and any(jn.endswith(a) for a in ARM_JOINTS):
            o = j["origin_world_mm"]
            j["origin_world_mm"] = [o[0], o[1], o[2] + SHOULDER_RAISE]
    for sd in ("R", "L"):
        o = JOINTS[f"{sd}_hip_pitch"]["origin_world_mm"]
        JOINTS[f"{sd}_hip_pitch"]["origin_world_mm"] = [o[0], DRUMS["hip_pitch"]["yz"][0], DRUMS["hip_pitch"]["yz"][1]]
        o = JOINTS[f"{sd}_hip_roll"]["origin_world_mm"]
        JOINTS[f"{sd}_hip_roll"]["origin_world_mm"] = [o[0], o[1], o[2] - ROLL_DROP]
    new_rows, new_meshes, report = [], {}, dict(parts={}, shells={})

    # RS05 drums
    from build123d import import_step, export_step
    rs = import_step(str(RS05_STEP))
    rs_mesh = to_mesh(rs, 0.1)
    # the maker STEP is one fused solid: split off the output (flange r <= 15.2 above local z 28.6, with its dowels) so
    # it turns with the driven link
    cutter = trimesh.creation.cylinder(radius=15.2, height=6.0, sections=128)
    cutter.apply_translation([0, 0, 28.6 + 3.0])
    rs_out = KS.to_trimesh(KS.to_manifold(rs_mesh) ^ KS.to_manifold(cutter))
    rs_case = KS.to_trimesh(KS.to_manifold(rs_mesh) - KS.to_manifold(cutter))

    def envelope(mo):
        """Case and output meshes of a motor without a STEP here: cylinders from its drawing (case, spigot, tail, output)."""
        m = MOTORS[mo]
        def cyl(r, z0, z1):
            c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=128); c.apply_translation([0, 0, 0.5 * (z0 + z1)])
            return KS.to_manifold(c)
        z_case = m["face_z"] - (m["spigot"][1] if m.get("spigot") else 0.0)
        case = cyl(m["case_r"], m["back_z"], z_case)
        if m.get("spigot"):
            case = case + cyl(m["spigot"][0], z_case - 0.5, m["face_z"])
        if m.get("tail"):
            case = case + cyl(m["tail"][0], m["back_z"] - m["tail"][1], m["back_z"] + 0.5)
        out = cyl(m["flange_r"], m["face_z"] - 0.5, m["out_z"] + (3.0 if m["out_z"] == m["face_z"] else 0.0))
        return KS.to_trimesh(case - out), KS.to_trimesh(out)

    for key, d in DRUMS.items():
        if key in VIRTUAL:
            continue
        mo_name = d.get("motor", "rs05"); M_ = MOTORS[mo_name]; tag = M_["tag"]
        case0, out0 = (rs_case, rs_out) if mo_name == "rs05" else envelope(mo_name)
        for s in ("R", "L"):
            T = drum_T(key, s)
            mo = out0.copy(); mo.apply_transform(T)
            fo = parts_dir / f"{s}_{key}_{tag}_output.stl"; mo.export(fo)
            olink = d["out_link"].replace("R_", f"{s}_")
            new_rows.append(part_row(f"{s}_{key}_{tag}_output", olink, "output", fo, mo, kind="actuator_output",
                                     color=(90, 92, 98, 255), doc=f"{M_['label']} output on {olink}"))
            m = case0.copy(); m.apply_transform(T)
            name = f"{s}_{key}_{tag}"
            f = parts_dir / f"{name}.stl"; m.export(f)
            if mo_name == "rs05":
                step = parts_dir / f"{name}.step"
                if not step.exists():
                    export_step(KC.transformed(rs, T), str(step))
            link = d["case_link"].replace("R_", f"{s}_")
            new_rows.append(part_row(name, link, "motor", f, m, kind="actuator", step=None, mass_kg=M_["mass_kg"],
                                     color=(40, 42, 46, 255),
                                     doc=f"{M_['label']} on {s}_{d['joint'][2:]} ({'maker STEP' if mo_name == 'rs05' else 'envelope from the maker drawing'}, "
                                         f"case on {link}, output on {d['out_link'].replace('R_', s + '_')})"))
            new_meshes[f"drum:{key}:{s}"] = KS.to_trimesh(KS.to_manifold(m) + KS.to_manifold(mo))

    # connectors
    builders = [("R_hip_yaw_to_pitch_rs05", "R_yaw_link", hip_yaw_to_pitch, "Y: yaw hub (kept) into a U about the hip drum"),
                ("R_hip_pitch_to_roll_rs05", "R_pitch_link", hip_pitch_to_roll, "Y: hip drum flange to the roll-servo arms (kept)"),
                ] + ([("R_thigh_rs05", "R_roll_link", thigh_flush, "P1: roll-case cage (kept) on the knee's medial back-face cap"),
                      ("R_shin_rs05", "R_shin", shin_flush, "P1, I: lateral plate on the knee flange and the ankle drum's back face"),
                      ("R_ankle_coupler_rs05", "R_ankle_pitch", ankle_coupler_flush, "P1: medial ankle flange cap into the foot-roll grip (kept)")]
                     if LEG_FLUSH else
                     [("R_thigh_rs05", "R_roll_link", thigh, "H: roll-case cage (kept) on two knee-drum cheeks, knee idler pin boss"),
                      ("R_shin_rs05", "R_shin", shin, "H: knee flange + knee idler arm, ankle drum back disc + ring cheek"),
                      ("R_ankle_coupler_rs05", "R_ankle_pitch", ankle_coupler, "U: ankle flange + idler arm into the foot-roll grip (kept)")]) + [
                ("R_shoulder_pitch_bracket_rs05", "torso", shoulder_bracket, "U: shoulder drum case cheeks and arc bar, foot to the chassis"),
                ("R_shoulder_pitch_hub_rs05", "R_shoulder_pitch_link", shoulder_hub, "hub on the shoulder drum flange under the pitch-to-roll connector"),
                ] + ([("R_upper_arm_elbow_rs05", "R_upper_arm", upper_arm_elbow, "U: yaw-horn region (kept) on webs to the elbow drum's back disc and ring cheek"),
                      ("R_forearm_elbow_rs05", "R_forearm", forearm_elbow, "U: elbow flange plate + idler arm into the wrist-side column (kept)")]
                     if ELBOW_RS05 else [])
    for name, link, fn, doc in builders:
        tb = time.time()
        m, solid = fn(src)
        for s in ("R", "L"):
            mm = m if s == "R" else mirror_mesh(m)
            n = name if s == "R" else "L" + name[1:]
            f = parts_dir / f"{n}.stl"; mm.export(f)
            step = None
            if solid is not None and n == name and abs(abs(m.volume) - solid.volume) < 0.02 * solid.volume:   # the STEP is the whole part
                step = parts_dir / f"{n}.step"; export_step(solid, str(step))
            mass = abs(mm.volume) * DENSITY_G_MM3 / 1000
            new_rows.append(part_row(n, link.replace("R_", f"{s}_"), "printed_structural_connector", f, mm, kind="connector",
                                     doc=doc, mass_kg=mass, step=step, color=(70, 130, 220, 255)))
            new_meshes[f"{name}:{s}"] = mm
        report["parts"][name] = dict(volume_mm3=round(float(abs(m.volume)), 0), mass_g=round(abs(m.volume) * DENSITY_G_MM3, 1),
                                     watertight=bool(m.is_watertight), bounds_mm=np.round(m.bounds, 1).tolist(),
                                     seconds=round(time.time() - tb, 1))
        print(f"  {name}: {report['parts'][name]['mass_g']} g, watertight {m.is_watertight}, {time.time() - tb:.0f} s", flush=True)

    # idler pins (steel)
    xb_k = drum_T("knee")[0, 3] + BACK_Z
    xb_a = drum_T("ankle_pitch")[0, 3] + BACK_Z
    shin_in0 = xb_k - CHEEK_T - 2.0 - RUN - PLATE_T
    pins = []
    if ELBOW_RS05 and ELBOW_TWO_SIDED:
        xb_e = drum_T("elbow")[0, 3] - BACK_Z             # real back face (lateral): local -13.5 maps to +x here
        pins = [("R_elbow_idler_pin", "elbow", xb_e + 0.5, xb_e + EC + 1.5 + RUN + EP + 0.5, "R_upper_arm")]
    if not LEG_FLUSH:
        pins += [("R_knee_idler_pin", "knee", shin_in0 - 0.5, xb_k - 0.5, "R_roll_link"),
                 ("R_ankle_idler_pin", "ankle_pitch", shin_in0 - RUN - 4.0, xb_a - 0.5, "R_shin")]
    for name, key, x0, x1, link in pins:
        m = pin(key, x0, x1)
        for s in ("R", "L"):
            mm = m if s == "R" else mirror_mesh(m)
            n = name if s == "R" else "L" + name[1:]
            f = parts_dir / f"{n}.stl"; mm.export(f)
            new_rows.append(part_row(n, link.replace("R_", f"{s}_"), "bearing", f, mm, kind="pin",
                                     doc=f"steel idler pin d{2 * PIN_R:g} on the {key} axis (second side of the driven link)",
                                     mass_kg=abs(mm.volume) * 7.9e-6, color=(150, 150, 155, 255)))

    # shells: today's, grown where a new part needs room
    for g, spec in SHELLS.items():
        names, c, keys = spec[:3]
        lift = spec[3] if len(spec) > 3 else 0.0
        olds = [src(n).apply_translation([0, 0, lift]) for n in names]
        needs = []
        leg_flush = LEG_FLUSH and g in ("thigh", "shin")
        slim = (ELBOW_SLIM and g in ("upper_arm", "forearm")) or leg_flush
        xl, xm = ((L_X_LAT - PLATE_T, L_X_MED + PLATE_T) if leg_flush else (E_X_LAT - EC, E_X_MED + EP))
        cy = LEG_SEAM_Y if leg_flush else c[1]   # stretch front and back from the covers' seam (y 4 moved a front strip into the back)
        for k in keys:
            mesh = new_meshes[f"{k}:R"]
            if slim and k.startswith("drum:"):
                needs.append((mesh, ELBOW_GAP + WALL))
            elif slim:                    # the back cheek and the output plate are the wall: their outer faces are the skin
                needs.append((mesh, lambda P, xl=xl, xm=xm: np.where((P[:, 0] > xl - 0.05) | (P[:, 0] < xm + 0.05), 0.0, GAP + WALL)))
            else:
                needs.append(mesh)
        lo = min(m.bounds[0][2] for m in olds); hi = max(m.bounds[1][2] for m in olds)
        if slim:                   # front-to-back only: the arm keeps today's width
            x0 = min(m.bounds[0][0] for m in olds); x1 = max(m.bounds[1][0] for m in olds)
            z, th, fy, gmax = grow_field_y(olds, needs, cy, (lo - 2, hi + 2), (x0 - 2, x1 + 2))
            field = fy
        else:
            z, th, field, gmax = grow_field(olds, needs, c, (lo - 2, hi + 2))
        if len(spec) > 4:          # fade the growth to zero over 8 mm below zmax (a seam above stays as it is)
            zmax = spec[4]
            fade = np.clip((zmax - z) / 8.0, 0.0, 1.0)[:, None]
            field = [f * fade for f in field] if slim else field * fade
        if leg_flush:              # draw the shells onto the two cap planes
            fz, fsk, fx = flush_field_x(olds, FLUSH_TARGETS[g](), LEG_C, (lo - 2, hi + 2))
            report.setdefault("flush", {})[g] = dict(lateral_mm=[round(float(fx[1].min()), 1), round(float(fx[1].max()), 1)],
                                                    medial_mm=[round(float(fx[0].min()), 1), round(float(fx[0].max()), 1)])
        for n, om in zip(names, olds):
            gm, applied = (apply_growth_y(om, cy, z, th, field, band=4.0 if leg_flush else None) if slim
                           else apply_growth(om, c, z, th, field))
            if leg_flush:
                gm = apply_flush_x(gm, LEG_C, fz, fsk, fx)
            new_meshes[f"shell:{n}"] = gm
            new_meshes[f"shell:L{n[1:]}"] = mirror_mesh(gm)
            for s in ("R", "L"):
                mm = gm if s == "R" else mirror_mesh(gm)
                nn = n if s == "R" else "L" + n[1:]
                f = parts_dir / f"{nn}.stl"; mm.export(f)
                row = copy.deepcopy(by[nn])
                row.update(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                           bounds_mm=[[round(float(v), 3) for v in mm.bounds[0]], [round(float(v), 3) for v in mm.bounds[1]]],
                           rs05_grown=True, rs05_kind="shell")
                row.pop("native_step", None); row.pop("placement_offset_mm", None)
                new_rows.append(row)
                remove.add(nn)
        b0 = np.array([[m.bounds[0], m.bounds[1]] for m in olds])
        fa = np.maximum(*field) if slim else field
        report["shells"][g] = dict(growth_max_mm=round(gmax, 2), parts=names, growth="front-back" if slim else "radial",
                                   field_p95_mm=round(float(np.percentile(fa[fa > 0.05], 95)) if (fa > 0.05).any() else 0.0, 2),
                                   grown_area_share=round(float((fa > 0.5).mean()), 3))
        print(f"  shell {g}: growth max {gmax:.1f} mm", flush=True)

    # hip cheek: today's rim on a sleeve around the drum
    hc = hip_cheek(src, new_meshes)
    for s in ("R", "L"):
        mm = hc if s == "R" else mirror_mesh(hc)
        n = f"{s}_hip_cheek_shell"
        f = parts_dir / f"{n}.stl"; mm.export(f)
        row = copy.deepcopy(by[n])
        row.update(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                   bounds_mm=[[round(float(v), 3) for v in mm.bounds[0]], [round(float(v), 3) for v in mm.bounds[1]]],
                   rs05_kind="shell", notes="today's hip cheek rim (z >= CHEEK_RIM_Z) on a sleeve coaxial with the hip pitch drum")
        row.pop("native_step", None); row.pop("placement_offset_mm", None)
        new_rows.append(row); remove.add(n)
    report["shells"]["hip"] = dict(sleeve_r_mm=[CASE_R + RUN, CASE_R + RUN + WALL], rim_above_z=CHEEK_RIM_Z,
                                   volume_mm3=round(float(abs(hc.volume)), 0))

    # cuts (a swept tool is built once per side and reused; the flush leg made the loop pass memguard's 24 GB)
    import gc
    tool_cache = {}
    for name, cutters in CUTS.items():
        for s in ("R", "L") if name.startswith("R_") else ("",):
            n = name if s in ("R", "") else "L" + name[1:]
            base = new_meshes.get(f"shell:{n}") or new_meshes.get(f"{name}:{s or 'R'}") or src(n)
            tools = []
            for c in cutters:
                kind, *rest = c.split(":")
                if kind in ("hipsweep", "invsweep", "sweep") and (c, s) in tool_cache:
                    tools.append(tool_cache[(c, s)])
                    continue
                if kind == "clear":
                    tools.append(drum_clear(rest[0], rest[1] if len(rest) > 1 else (s or "R")))
                elif kind == "case":
                    tools.append(case_clear(rest[0], s or "R"))
                elif kind == "tight":         # a static neighbour on the same link: 0.3 mm relief on its inside
                    tools.append(drum_clear(rest[0], rest[1] if len(rest) > 1 else (s or "R"), pad=0.3))
                elif kind in ("sweep_kept", "invsweep_kept"):
                    nm = rest[0] if s != "L" else "L" + rest[0][1:] if rest[0].startswith("R_") else rest[0]
                    jn = rest[1] if s != "L" else "L" + rest[1][1:]
                    sw = swept(src(nm), jn, step_deg=10.0, sign=1.0 if kind == "sweep_kept" else -1.0)
                    tools.append(sw)
                elif kind == "sweep":
                    sw = swept(new_meshes[f"{rest[0]}:R"], rest[1])
                    tools.append(sw if s != "L" else mirror_mesh(sw))
                elif kind == "part":          # a neighbour on the same link, grown by RUN
                    nm = rest[0] if s != "L" else ("L" + rest[0][1:] if rest[0].startswith("R_") else rest[0])
                    key = f"{nm[:1].replace('L', 'R')}{nm[1:]}:{'L' if nm.startswith('L_') else 'R'}"
                    m = new_meshes[key].copy()
                    m.vertices += m.vertex_normals * RUN
                    tools.append(m)
                elif kind == "seat":          # a cap on the same link that the shell seats on: grown by SEAT
                    nm = rest[0] if s != "L" else ("L" + rest[0][1:] if rest[0].startswith("R_") else rest[0])
                    m = new_meshes[f"R{nm[1:]}:{'L' if nm.startswith('L_') else 'R'}"].copy()
                    m.vertices += m.vertex_normals * SEAT
                    tools.append(m)
                elif kind == "kept":          # a kept neighbour (same link), grown by RUN
                    m = src(rest[0]).copy()
                    m.vertices += m.vertex_normals * RUN
                    tools.append(m)
                    continue
                elif kind == "hipsweep":      # a part above the hip pitch joint, seen from the roll link over pitch x roll (main's
                    sw = hip_invsweep(new_meshes[":".join(rest)])   # thigh shells reach up to the hip drum, 2026-12-07)
                    tools.append(sw if s != "L" else mirror_mesh(sw))
                elif kind == "invsweep":      # the neighbour on the parent link, seen from this part's link
                    sw = swept(new_meshes.get(f"shell:{rest[0]}") or new_meshes[f"{rest[0]}:R"], rest[1], sign=-1.0)
                    tools.append(sw if s != "L" else mirror_mesh(sw))
            for c, t in zip(cutters, tools):
                if c.split(":")[0] in ("hipsweep", "invsweep", "sweep"):
                    tool_cache[(c, s)] = t
            v0 = abs(base.volume)
            res = KS.to_manifold(base)
            for t in tools:
                res = res - KS.to_manifold(t)
            mm = KS.to_trimesh(res)
            f = parts_dir / f"{n}.stl"; mm.export(f)
            prev = [r for r in new_rows if r["name"] == n]
            row = copy.deepcopy(prev[0] if prev else by[n])
            row.update(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                       bounds_mm=[[round(float(v), 3) for v in mm.bounds[0]], [round(float(v), 3) for v in mm.bounds[1]]],
                       rs05_cut=cutters)
            row.setdefault("rs05_kind", "cut")
            if prev and row.get("mass_kg") and row.get("rs05_kind") == "connector":
                row["mass_kg"] = round(abs(mm.volume) * DENSITY_G_MM3 / 1000, 4)
            new_meshes[f"{name}:{s or 'R'}"] = mm
            row.pop("native_step", None); row.pop("placement_offset_mm", None)
            new_rows = [r for r in new_rows if r["name"] != n]     # a grown shell that is cut again keeps one row
            new_rows.append(row)
            remove.add(n)
            report.setdefault("cuts", {})[n] = dict(removed_mm3=round(v0 - abs(mm.volume), 1), cutters=cutters)
            print(f"  cut {n}: {v0 - abs(mm.volume):.0f} mm3 removed", flush=True)
            del res, tools
            gc.collect()
    tool_cache.clear()

    # assemble the variant manifest
    out = copy.deepcopy(man)
    rows = []
    arm_links = {f"{s}_{l}" for l in ARM_LINKS for s in ("R", "L")}
    roll_parts = {n.format(s=s) for n in ROLL_PARTS for s in ("R", "L")}
    for p in out["parts"]:
        if p["name"] in remove:
            continue
        if p["owning_link"] in arm_links:
            off = list(p.get("placement_offset_mm") or [0, 0, 0])
            off[2] += SHOULDER_RAISE
            p["placement_offset_mm"] = off
            b = p["bounds_mm"]; p["bounds_mm"] = [[b[0][0], b[0][1], b[0][2] + SHOULDER_RAISE], [b[1][0], b[1][1], b[1][2] + SHOULDER_RAISE]]
        if p["name"] in roll_parts:
            off = list(p.get("placement_offset_mm") or [0, 0, 0])
            off[2] -= ROLL_DROP
            p["placement_offset_mm"] = off
            b = p["bounds_mm"]; p["bounds_mm"] = [[b[0][0], b[0][1], b[0][2] - ROLL_DROP], [b[1][0], b[1][1], b[1][2] - ROLL_DROP]]
        rows.append(p)
    for r in new_rows:
        if r["owning_link"] in arm_links:       # new arm-side parts are built at the raised axis already
            pass
        rows.append(r)
    out["parts"] = rows
    for j in out["joints"]:
        if j["name"] in ("R_hip_roll", "L_hip_roll"):
            j["origin_world_mm"] = [j["origin_world_mm"][0], j["origin_world_mm"][1], j["origin_world_mm"][2] - ROLL_DROP]
        if j["name"] in ("R_hip_pitch", "L_hip_pitch"):
            j["origin_world_mm"] = [j["origin_world_mm"][0], j["origin_world_mm"][1], j["origin_world_mm"][2] + HIP_PITCH_RAISE]
        if any(j["name"].endswith(a) for a in ARM_JOINTS) and j["name"][:2] in ("R_", "L_"):
            j["origin_world_mm"] = [j["origin_world_mm"][0], j["origin_world_mm"][1], j["origin_world_mm"][2] + SHOULDER_RAISE]
    out["rs05_body"] = dict(builder="robot/body/rs05/rs05_body.py", source=str(SOURCE.relative_to(ROOT)),
                            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), drums=DRUMS,
                            shoulder_raise_mm=SHOULDER_RAISE, elbow_motor=ELBOW_MOTOR, elbow_slim=ELBOW_SLIM, leg_flush=LEG_FLUSH, removed=sorted(remove), report=report)
    out["study_id"] = "ape0-rs05-body"
    f = out_dir / "assembly-parts-rs05.json"
    f.write_text(json.dumps(out, indent=1))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {f.relative_to(ROOT)} ({len(rows)} parts, {time.time() - t0:.0f} s)")
    return f


def views(out_dir=OUT):
    """Owner views of the study (derived; recreated here): today vs RS05 (plain colours) for the body and the right leg, and
    the RS05 leg at range ends."""
    sys.path.insert(0, str(ROOT / "robot/actuators/rs05-fit"))
    import views as V
    from PIL import Image
    out_dir = Path(os.path.abspath(out_dir))   # keep symlinked artifacts inside the checkout
    rd = out_dir / "renders"
    rd.mkdir(parents=True, exist_ok=True)
    V.PLAIN = True
    today = json.loads(SOURCE.read_text())
    rs = json.loads((out_dir / "assembly-parts-rs05.json").read_text())
    right = r"^L_|^upper__L|lower__L"
    jobs = dict(body=(None, "[[0,0,0.25],1.25]", 560), leg=(right, "[[0.04,0,0.17],0.62]", 600),
                **(dict(arm=(right, "[[0.11,0,0.25],0.6]", 480)) if ELBOW_RS05 else {}))
    base = None                    # the flush leg: the RS05 body's leg (flange plates and today's width) as the middle row
    if LEG_FLUSH and (OUT / "assembly-parts-rs05.json").exists() and out_dir != OUT:
        base = json.loads((OUT / "assembly-parts-rs05.json").read_text())
        jobs["knee"] = (right, "[[0.053,0,0.125],0.32]", 600)
    for name, (excl, focus, size) in jobs.items():
        rows = [V.render(today, rd / f"today-{name}.png", None, "solid", focus, {}, size, excl)]
        if base is not None and name in ("leg", "knee"):
            rows.append(V.render(base, rd / f"base-{name}.png", None, "solid", focus, {}, size, excl))
        rows.append(V.render(rs, rd / f"rs05-{name}.png", None, "solid", focus, {}, size, excl))
        ims = [Image.open(p) for p in rows]
        C = Image.new("RGB", (ims[0].width, ims[0].height * len(ims)), "white")
        for i, im in enumerate(ims):
            C.paste(im, (0, i * im.height))
        C.save(rd / f"compare-{name}.png")
    if base is not None:           # the right leg's outline (every leg part, standing) within one case radius of each joint axis
        LEG_LINKS = {"R_yaw_link", "R_pitch_link", "R_roll_link", "R_shin", "R_ankle_pitch", "R_foot"}

        def outline(man, zc):
            P = []
            for p in man["parts"]:
                if not p.get("mesh") or p["role"] in V.SKIP_ROLES or p.get("owning_link") not in LEG_LINKS:
                    continue
                v = V.load(p).vertices
                v = v[(np.abs(v[:, 2] - zc) <= CASE_R) & (v[:, 0] > 0)]
                if len(v):
                    P.append(v)
            P = np.vstack(P)
            return dict(width_mm=round(float(np.ptp(P[:, 0])), 1), depth_mm=round(float(np.ptp(P[:, 1])), 1),
                        x_mm=[round(float(P[:, 0].min()), 1), round(float(P[:, 0].max()), 1)])
        widths = {k: {n: outline(m, DRUMS[k]["yz"][1]) for n, m in (("today", today), ("rs05", base), ("flush", rs))}
                  for k in ("knee", "ankle_pitch")}
        (rd / "leg-widths.json").write_text(json.dumps(widths, indent=1))
        print("leg outline:", widths)
    V.PLAIN = False
    poses = [dict(R_hip_pitch=-85.0), dict(R_knee=95.0), dict(R_ankle_pitch=25.0, R_ankle_roll=20.0), dict(R_ankle_pitch=-25.0, R_ankle_roll=-20.0)]
    imgs = [Image.open(V.render(rs, rd / f"pose-{i}.png", None, "clear", "[[0.04,0,0.17],0.62]", pz, 420, right)) for i, pz in enumerate(poses)]
    C = Image.new("RGB", (imgs[0].width, imgs[0].height * len(imgs)), "white")
    for i, im in enumerate(imgs):
        C.paste(im, (0, i * im.height))
    C.save(rd / "range-ends.png")
    print("renders in", rd.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "views"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out)
    else:
        views(a.out)


if __name__ == "__main__":
    main()
