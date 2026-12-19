"""RS05 body (T-rkrjfg): the selected APE0 body with RobStride RS05 drums at hip pitch, knee, ankle pitch, shoulder pitch
and elbow, every connector a pattern of the RS05 design kit (docs/design/design-kit-rs05.md section 4, robot/body/rs05/kit/).

Design study on the branch parallel/rs05 (never the selected body). It reads the selected body manifest and writes a
separate variant manifest. The actuators sit where the kit's rigs put them (kit/rig.py: maker STEPs, terminals from
robot/actuators/interfaces), and each connector is the kit's own part (kit/patterns.py), meshed from its distance field
with its sleeves and screws:

  link (owner)            pattern                                   grips
  hip yaw  (R_yaw_link)   H2 twin blades + medial web (D4 at hip)   yaw STS3250 horn -> hip-pitch drum back face (medial)
  hip pitch (R_pitch_link) C1 lateral Y plate                       hip-pitch output -> hip-roll STS3250 horn + idler
  thigh    (R_roll_link)  B1 cradle cup + roll-case cheeks          hip-roll STS3250 case (M2) -> knee drum back face (medial)
  shin     (R_shin)       A2 stadium channel                        knee output (lateral) -> ankle drum back face (lateral)
  ankle    (R_ankle_pitch) E1 medial Y plate                        ankle output (medial) -> foot-roll C047 horn + idler
  shoulder (torso)        F5 grip printed as part of the chassis    shoulder-pitch drum back face (medial, clocked 8 deg)
  shoulder (R_shoulder_pitch_link) G1 Y plate                       shoulder-pitch output -> shoulder-roll STS3250
  upper arm (R_upper_arm) J2 drum plate and J3 horn adapter         shoulder-yaw STS3250 horn -> turned elbow drum's back face
  elbow    (R_upper_arm) L4 round gearbox housing                   turned drum's front ring; 688 and 6704 in its ends
  forearm  (R_forearm)    K3 rotor in the housing's middle          bevel gear (3 x M3 through the spigot) -> forearm column

Layout changes against the selected body: hip pitch axis +7 mm (z 226), hip roll axis -5 mm (z 185), shoulder pitch and
the whole arm +12 mm (z 364), the ankle drum turned round (output medial, back face on the shin's lateral channel), the
foot-roll C047 turned 180 deg about the vertical through its case centre (x 54.5, y -1.65; owner 2026-12-09), which moves
the ankle-roll axis from x 67 to x 42. The foot monocoque's case grip turns with it.

Torso (F5, round 2 of the kit): the old shoulder servo's posts and pads are trimmed (pad to x 27.3), the chassis is cut
around each drum, each grip is printed as part of the chassis on its tray, a 5 mm driver bore runs through each tower on
the low rear back screw's axis, the left neck-root anchor pad is removed and the left tower is the right one mirrored,
the chest shell's front mount boss is joined back to the grip by a bar in front of the drum, and the neck-root cradle is
cut to the room between the towers and screwed along y into a boss on each tower's back edge (the drums go in first:
their low rear back screws are driven through the tower bores, from where the cradle sits).

Shells keep today's outline, grown radially only where a new part needs room (rs05_cheek_body.grow_field), and are cut
where a neighbour on another link turns through them over the declared ranges.

    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_body.py build [--out DIR]
    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_body.py views [--out DIR]

The elbow is the turned elbow (T-x4drek, owner 2026-12-11; locked in for this branch 2026-12-16): the elbow RS05 turned
90 deg with its axis down the upper arm (kit/rig.py elbow_turned), driving the elbow through a 1:1 bevel pair with its
hubs turned off (rig.BEVEL) in a round housing under the motor (rig.GEARBOX: L4 on the upper arm), J2 and J3 at the
motor's top, and K3 (the forearm's rotor, turning in the housing's middle) on the forearm, the elbow covers
fitted to the new parts (fit_field: in on the elbow's sides, out where a part needs room; owner 2026-12-14, as slim as
main's elbow), and the elbow and everything below it 7 mm lower (rig.ELBOW_DROP). The earlier elbow (the drum on the
elbow axis, D4 and I1) is in Git history (commit 2a4c4c7 and before).

Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import argparse
import fnmatch
import copy
import gc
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kit"))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
import patterns as PT  # noqa: E402
import rig  # noqa: E402
import rs05_cheek_body as CB  # noqa: E402  (shell growth, sweeps, manifest rows of the earlier RS05 builder)
import sdf as S  # noqa: E402
from design_kit import shell as KS  # noqa: E402

SOURCE = CB.SOURCE                    # the selected body (read only)
OUT = ROOT / "artifacts/robot/body/rs05"
STUDY_ID = "ape0-rs05-body"
MESH_H = 0.4                          # marching-cubes pitch of the kit parts (mm), as the kit's renders and measurements
RUN = PT.RUN
SHOULDER_RAISE, ROLL_DROP, HIP_PITCH_RAISE = CB.SHOULDER_RAISE, CB.ROLL_DROP, CB.HIP_PITCH_RAISE
STEEL_KG_MM3 = 7.9e-6
TURN_C = np.array([54.5, -1.65])      # the foot-roll C047 turns 180 deg about the vertical through here (rig.foot_roll)

# the kit patterns in the body: key -> (option, part name, owning link, doc)
CONNECTORS = {
    "hip_yaw": ("H2", "R_hip_yaw_to_pitch_rs05", "R_yaw_link",
                "H2: yaw-horn collar, twin blades and a medial web onto a skirt over the hip drum and its medial back disc"),
    "hip_y": ("C1", "R_hip_pitch_to_roll_rs05", "R_pitch_link",
              "C1: hub on the hip drum output, a Y plate to the hip-roll horn and idler arms"),
    "thigh": ("B1", "R_thigh_rs05", "R_roll_link",
              "B1: cradle cup on the knee drum's back face and top, cheeks on the hip-roll case's lower M2 terminals"),
    "shin": ("A2", "R_shin_rs05", "R_shin",
             "A2: stadium channel from the knee output hub to the ankle drum's back face, with the ankle cup"),
    "ankle_y": ("E1", "R_ankle_coupler_rs05", "R_ankle_pitch",
                "E1: hub on the ankle output (medial), a Y plate to the turned foot-roll C047's horn and idler"),
    "shoulder_y": ("G1", "R_shoulder_pitch_to_roll_rs05", "R_shoulder_pitch_link",
                   "G1: hub on the shoulder drum output, a Y plate to the shoulder-roll horn and idler"),
    "upper_arm": ("J2", "R_upper_arm_elbow_bevel", "R_upper_arm",
                  "J2: drum plate on the turned elbow drum's back face (3 screws, the motor's top only), slid onto J3"),
    "yaw_adapter": ("J3", "R_upper_arm_yaw_adapter", "R_upper_arm",
                    "J3: printed horn adapter on four screws from below, after the horn's centre screw. Its horseshoe flange "
                    "slides under J2's ledges and is locked by the back screw at -45 deg"),
    "forearm": ("K3", "R_forearm_elbow_bevel", "R_forearm",
                "K3: the forearm's rotor, turning in the housing's middle, bolted to the bevel gear, straight down "
                "through the housing's slot into the kept wrist column"),
    "gearbox": ("L4", "R_elbow_gearbox", "R_upper_arm",
                "L4: round elbow gearbox housing on the turned RS05's front ring, 688 and 6704 in its ends, the "
                "forearm's rotor turning in its middle"),
}
MILLED = {}   # connectors not printed in PAHT-CF: option -> (material, g/cm3) (none: J3 is printed, owner 2026-12-19)
FOREARM_KEEP_Z = rig.K3_SEAM_Z + 6.5     # retain the hand mount's arc bar through the overlap with K3
# the housing's slot edges are finer than a 40000-face sweep tool keeps (body check 2026-12-17: K3's bridge 12 mm3 into
# L4 at elbow 95 with it)
DEC_FACES = {"R_elbow_gearbox": 120000}
BRIDGE = ((115.5, -21.0, rig.K3_SEAM_Z),       # over the hand servo (0.5 mm over its case), cheek to cheek, its top 0.5 mm
          (155.5, 11.5, rig.elbow_z() - 0.5 * rig.BEVEL["da"] - 0.5))   # under the gear's outside radius (it turns with it)

# the RS05 drums: key -> (rig factory, joint, case link, output link)
DRUMS = {
    "hip_pitch": (rig.hip_pitch, "R_hip_pitch", "R_yaw_link", "R_pitch_link"),
    "knee": (rig.knee, "R_knee", "R_roll_link", "R_shin"),
    "ankle_pitch": (lambda: rig.ankle("medial"), "R_ankle_pitch", "R_shin", "R_ankle_pitch"),
    "shoulder_pitch": (lambda: rig.shoulder_pitch(8.0), "R_shoulder_pitch", "torso", "R_shoulder_pitch_link"),
    "elbow": (rig.elbow_turned, "R_elbow", "R_upper_arm", "R_upper_arm"),   # the output turns the pinion, inside the arm
}

# parts of the selected body the RS05 body drops ({s} = R / L): the old servos of the five joints and their hardware, and
# the connectors the kit replaces with the screws that joined them
REMOVE = [
    # hip, knee, ankle: the ST3025 joints and their connectors
    "{s}_hip_pitch_ST3025_case", "{s}_hip_pitch_ST3025_output", "{s}_knee_ST3025_case", "{s}_knee_ST3025_output",
    "{s}_ankle_pitch_ST3025_case", "{s}_ankle_pitch_ST3025_output",
    "{s}_hip_yaw_to_pitch_combined", "{s}_hip_yaw_to_pitch_combined_steel_sleeves",
    "{s}_hip_pitch_to_roll_roll_flip", "{s}_hip_pitch_to_roll_roll_flip_steel_sleeves", "{s}_hip_pitch_to_roll_roll_flip_shims",
    "{s}_thigh_roll_flip", "{s}_thigh_roll_flip_steel_sleeves", "{s}_shin_combined", "{s}_shin_combined_steel_sleeves",
    "{s}_ankle_coupler_combined", "{s}_ankle_coupler_combined_steel_sleeves",
    "{s}_A14_yaw_M3x14_*", "{s}_A14_front_PA2x4_*", "{s}_A13_pitch_horn_M3x12_*", "{s}_A9_hip_M3x4_*",
    "{s}_A13_roll_face*_PA2x3_*", "{s}_knee_ST3025_PA2x8_*", "{s}_shin_back_cover_cap_M3x8_button",
    "{s}_ankle_pitch_horn_M3x6_*", "{s}_ankle_pitch_idler_M3x6_*", "{s}_B13_output_NBK_M3x4_H0p8_*",
    "{s}_knee_horn_M3x6_*", "{s}_knee_idler_M3x6_*", "{s}_shin_combined_front_steel_sleeves",
    "{s}_B13R14_raised_B11_*_PA2x6_proposal_*",
    # shoulder pitch: the STS3250, its mount posts' hardware and the pitch-to-roll connector with its screws
    "upper__{s}_pitch_STS3250_*", "upper__A_{s}_clocked_pitch_*", "upper__{s}_pitch_horn_washer*",
    "upper__{s}_pitch_central_rocker_M3x6", "{s}_shoulder_pitch_to_roll_combined", "{s}_shoulder_pitch_to_roll_combined_steel_sleeves",
    "{s}_shoulder_u_pitch_horn_screw_*", "{s}_shoulder_u_roll_horn_screw_*", "{s}_shoulder_u_roll_idler_screw_*",
    # elbow: the STS3250, its hardware, both arm connectors at the elbow and their screws
    "upper__{s}_elbow_*", "{s}_forearm_elbow_horn_screw_*", "{s}_forearm_elbow_idler_screw_*",
    "{s}_upper_arm_yaw_to_elbow_combined", "{s}_upper_arm_yaw_to_elbow_combined_steel_sleeves",
    "{s}_forearm_elbow_to_wrist_combined", "{s}_forearm_elbow_to_wrist_combined_steel_sleeves",
    "{s}_upper_arm_yaw_horn_screw_*", "upper__{s}_yaw_horn_washer*",
    # shell screws whose partner was a replaced connector (thigh cage, shin connector, hip yaw connector): the shells'
    # fastening to the kit connectors is not designed yet (the body report lists it)
    "{s}_Thigh_carrier_shell_thigh_front_*", "{s}_Thigh_rear_carrier_shell_thigh_back_*",
    "{s}_Shin_carrier_shell_shin_front_*", "{s}_shin_back_cover_PA2x8_*", "{s}_hip_cheek_mount_*",
]
REMOVE_TORSO = ["neck_anchor_M3x8_0", "neck_anchor_M3x8_1"]       # the cradle's old anchor on the left pad
TURNED = ["{s}_foot_roll_ST3215_case", "{s}_foot_roll_ST3215_horn", "{s}_foot_roll_ST3215_shaft", "{s}_foot_roll_ST3215_idler",
          "{s}_B13_front_PA2x6_0", "{s}_B13_front_PA2x6_1", "{s}_B13_rear_PA2x6_0", "{s}_B13_rear_PA2x6_1"]
ROLL_PARTS = CB.ROLL_PARTS
ARM_LINKS, ARM_JOINTS = CB.ARM_LINKS, CB.ARM_JOINTS

# shells grown radially about the limb axis where a new part needs room (grow_field): group -> (parts, limb axis (x, y),
# new-part keys, lift, fade above z, need z range)
SHELLS = dict(
    thigh=(["R_thigh_shell_front", "R_thigh_shell_back"], (53.0, 4.0), ["drum:knee", "R_thigh_rs05"], 0.0, 165.0, None),
    shin=(["R_shin_front_hard_cover", "R_shin_back_hard_cover"], (53.0, 4.0),
          ["drum:knee", "drum:ankle_pitch", "R_shin_rs05", "R_ankle_coupler_rs05"], 0.0, None, None),
    # the upper-arm cover and the forearm covers nest round the elbow (today the forearm covers' tops sit inside the
    # upper cover): one field for all three keeps that nesting (two fields pushed the forearm covers through it)
    # Keep the lower edge of the elbow shell fit above the wrist-end mounts. Near the elbow the field includes the K3 join.
    elbow=(["R_upper_arm_lower_cover", "R_fore_front_hard_cover", "R_fore_back_hard_cover"], (rig.TURNED_X, -3.0),
           ["drum:elbow", "R_upper_arm_elbow_bevel", "R_forearm_elbow_bevel", "R_elbow_gearbox", "R_elbow_bevel_hub",
            "R_elbow_bevel_shaft"], SHOULDER_RAISE, None, (196.0 - rig.ELBOW_DROP, 292.0)),
)
GROW_SIGMA = (5.0, 6.0)    # smoothing of the growth field, mm along z and deg around: the earlier builder's (6, 14) with its
                           # extra dilation spread a corner's need round the limb (knee 83 mm wide against today's 69)
GAP_WALL = CB.GAP + CB.WALL
ZWRAP = ("nearest", "wrap")   # the (z, angle) fields wrap round the angle only: wrapping in z too bled the elbow covers' top
                              # growth (up to 17 mm by the drum) into the forearm covers' wrist end and buried their screw heads
                              # (2-5 mm, T-t7vj2v)


def grow_field(shell_meshes, needs, c, zr, dz=1.0, dth=2.0):
    """Outward growth (mm) on a (z, angle) grid about the vertical axis through c: how far the room each new part needs
    (its surface + GAP_WALL) lies outside today's outer skin, smoothed by GROW_SIGMA with its peaks kept (never negative)."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    from trimesh.sample import sample_surface
    z = np.arange(zr[0], zr[1] + dz, dz)
    th = np.arange(0.0, 360.0, dth)
    skin = np.zeros((len(z), len(th)))
    for m in shell_meshes:
        r, a = CB.radial(m.vertices, c)
        iz = np.clip(((m.vertices[:, 2] - z[0]) / dz).round().astype(int), 0, len(z) - 1)
        np.maximum.at(skin, (iz, (a / dth).round().astype(int) % len(th)), r)
    skin = maximum_filter(skin, size=(3, 3), mode=ZWRAP)
    need = np.zeros_like(skin)
    for m in needs:
        m, flush_x = m if isinstance(m, tuple) else (m, None)
        P, _ = sample_surface(m, 60000, seed=0)
        r, a = CB.radial(P, c)
        ok = (P[:, 2] >= z[0]) & (P[:, 2] <= z[-1])
        margin = np.full(ok.sum(), GAP_WALL) if flush_x is None else np.where(P[ok, 0] > flush_x, 0.0, GAP_WALL)
        np.maximum.at(need, (((P[ok, 2] - z[0]) / dz).round().astype(int), (a[ok] / dth).round().astype(int) % len(th)),
                      r[ok] + margin)
    grow = np.where((need > 0) & (skin > 0), np.maximum(need - skin, 0.0), 0.0)
    sg = (GROW_SIGMA[0] / dz, GROW_SIGMA[1] / dth)
    peak = gaussian_filter(maximum_filter(grow, size=(int(4 * sg[0]) | 1, int(4 * sg[1]) | 1), mode=ZWRAP), sg, mode=ZWRAP)
    field = np.maximum(gaussian_filter(grow, sg, mode=ZWRAP), np.minimum(peak, grow.max())) if grow.max() > 0 else grow
    return z, th, field, float(grow.max())



def fit_field(shell_meshes, needs, c, zr, band, dz=1.0, dth=2.0):
    """Signed radial move (mm) on a (z, angle) grid about the vertical axis through c for the turned elbow's covers (owner
    2026-12-14: the turn is there to slim the elbow, as slim as main's): today's outer skin moves to GAP_WALL outside the
    new parts (on the housing's lateral face: onto it), out where they need more room as grow_field, and in where today's
    stands further out, the latter on the medial and lateral sides only (full within 45 deg of the elbow axis, none beyond
    70 deg) and within the z band (lo, hi, fade). The three covers nest and take one move. Growth is smoothed as in
    grow_field over a narrower window, coming in plainly, and the sum never comes closer than the raw move. (The covers' innermost
    radius per slice is no inner skin: their end caps and rims reach far in.)"""
    from scipy.ndimage import gaussian_filter, maximum_filter
    from trimesh.sample import sample_surface
    z = np.arange(zr[0], zr[1] + dz, dz)
    th = np.arange(0.0, 360.0, dth)
    sk_out = np.zeros((len(z), len(th)))
    for m in shell_meshes:
        r, a = CB.radial(m.vertices, c)
        idx = (np.clip(((m.vertices[:, 2] - z[0]) / dz).round().astype(int), 0, len(z) - 1), (a / dth).round().astype(int) % len(th))
        np.maximum.at(sk_out, idx, r)
    n_out = np.zeros_like(sk_out)
    for m in needs:
        m, flush_x = m if isinstance(m, tuple) else (m, None)
        P, _ = sample_surface(m, 80000, seed=0)
        r, a = CB.radial(P, c)
        ok = (P[:, 2] >= z[0]) & (P[:, 2] <= z[-1])
        flush = np.zeros(ok.sum(), bool) if flush_x is None else P[ok, 0] > flush_x
        idx = (((P[ok, 2] - z[0]) / dz).round().astype(int), (a[ok] / dth).round().astype(int) % len(th))
        np.maximum.at(n_out, idx, r[ok] + np.where(flush, 0.0, GAP_WALL))
    move = np.where((n_out > 0) & (sk_out > 0), n_out - sk_out, 0.0)
    lo, hi, fade = band
    wz = np.clip(np.minimum(z - lo, hi - z) / fade, 0.0, 1.0)[:, None]
    wt = np.clip((np.abs(np.cos(np.radians(th))) - np.cos(np.radians(70.0))) /
                 (np.cos(np.radians(45.0)) - np.cos(np.radians(70.0))), 0.0, 1.0)[None, :]
    move = np.where(move < 0, move * wz * wt, move)
    sg = (GROW_SIGMA[0] / dz, GROW_SIGMA[1] / dth)
    grow = np.maximum(move, 0.0)            # growth smoothed as grow_field (its peaks kept), coming in plainly smoothed
    # the peaks spread over 2 sigma (grow_field: 4), so a corner's need (the box's rounded back-lateral edge, the plate's
    # edges) does not push the whole side out
    peak = gaussian_filter(maximum_filter(grow, size=(int(2 * sg[0]) | 1, int(2 * sg[1]) | 1), mode=ZWRAP), sg, mode=ZWRAP)
    grow_s = np.maximum(gaussian_filter(grow, sg, mode=ZWRAP), np.minimum(peak, grow.max())) if grow.max() > 0 else grow
    field = np.maximum(grow_s + gaussian_filter(np.minimum(move, 0.0), sg, mode=ZWRAP), move)
    return z, th, field, float(field.max()), float(field.min())


# cuts (R names; L mirrored): clear:KEY drum cylinder + RUN; tight:KEY + 0.3; sweep:PART:JOINT a part on the child link
# swept over JOINT; invsweep:PART:JOINT a part on the parent link seen from the child; *_kept: the same for a kept part;
# hipsweep:KEY a part above the hip pitch joint seen from the roll link over pitch x roll; anklesweep:KEY a part on the
# shin seen from the foot over ankle pitch x roll; part:PART a neighbour on the same link + RUN
CUTS = {
    "R_thigh_shell_back": ["invsweep:R_hip_pitch_to_roll_rs05:R_hip_roll", "hipsweep:drum:hip_pitch", "hipsweep:R_hip_yaw_to_pitch_rs05",
                           "sweep:R_shin_rs05:R_knee"],
    "R_thigh_shell_front": ["invsweep:R_hip_pitch_to_roll_rs05:R_hip_roll", "hipsweep:drum:hip_pitch", "hipsweep:R_hip_yaw_to_pitch_rs05",
                            "sweep:R_shin_rs05:R_knee"],
    "R_shin_back_hard_cover": ["invsweep:R_thigh_shell_back:R_knee", "invsweep:R_thigh_shell_front:R_knee",
                               "invsweep:R_thigh_rs05:R_knee", "sweep:R_ankle_coupler_rs05:R_ankle_pitch"],
    "R_shin_front_hard_cover": ["invsweep:R_thigh_shell_back:R_knee", "invsweep:R_thigh_shell_front:R_knee",
                                "invsweep:R_thigh_rs05:R_knee", "sweep:R_ankle_coupler_rs05:R_ankle_pitch"],
    "R_upper_arm_lower_cover": ["part:drum:elbow", "part:R_upper_arm_elbow_bevel", "part:R_upper_arm_yaw_adapter", "part:R_elbow_gearbox",
                                "sweep:R_forearm_elbow_bevel:R_elbow", "sweep:R_elbow_bevel_hub:R_elbow"],
    "R_fore_front_hard_cover": ["invsweep:R_upper_arm_lower_cover:R_elbow", "part:R_forearm_elbow_bevel", "part:R_elbow_bevel_hub",
                                "invsweep:R_upper_arm_elbow_bevel:R_elbow", "invsweep:R_elbow_gearbox:R_elbow"],
    "R_fore_back_hard_cover": ["invsweep:R_upper_arm_lower_cover:R_elbow", "part:R_forearm_elbow_bevel", "part:R_elbow_bevel_hub",
                               "invsweep:R_upper_arm_elbow_bevel:R_elbow", "invsweep:R_elbow_gearbox:R_elbow"],
    "R_hip_yaw_to_pitch_rs05": ["invsweep_kept:pelvis_core_back:R_hip_yaw", "invsweep_kept:pelvis_core_front:R_hip_yaw",
                                "kept:R_hip_cheek_shell_steel_sleeves"],
    # the mirrored left tower's top meets the neck yaw link at neck yaw -60 (4 mm3, the body check)
    "combined__stage1_center_torso_spine_chassis": ["sweep_kept:combined__neck_yaw_to_pitch_link:neck_yaw"],
    "R_foot_boot_toe": ["invsweep:R_ankle_coupler_rs05:R_ankle_roll", "anklesweep:drum:ankle_pitch", "anklesweep:R_shin_rs05"],
    "R_foot_boot_heel": ["invsweep:R_ankle_coupler_rs05:R_ankle_roll", "anklesweep:drum:ankle_pitch", "anklesweep:R_shin_rs05"],
    "R_foot_monocoque_combined": ["invsweep:R_ankle_coupler_rs05:R_ankle_roll"],
    "combined__stage3_front_power_electronics_carrier": ["clear:shoulder_pitch", "clear:shoulder_pitch:L"],
    # G1 turns with shoulder pitch in the chest shell's shoulder opening and carries the upper-arm covers' roll joint
    "pelvis_core_front": ["sweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_pitch", "sweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_pitch:L"],
    "pelvis_core_back": ["tight:shoulder_pitch", "tight:shoulder_pitch:L", "sweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_pitch",
                         "sweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_pitch:L"],
    # the upper arm turns under these (shoulder yaw): J2's plate edge and the lower cover, grown round the drum, sweep
    # through their lower lips (the body check 2026-12-17: 9-13 and 33 mm3 at standing)
    "R_upper_arm_front_hard_cover": ["invsweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_roll",
                                     "sweep:R_upper_arm_elbow_bevel:R_shoulder_yaw", "sweep:R_upper_arm_lower_cover:R_shoulder_yaw",
                                     "sweep:drum:elbow:R_shoulder_yaw", "sweep:R_upper_arm_yaw_adapter:R_shoulder_yaw"],
    "R_upper_arm_back_hard_cover": ["invsweep:R_shoulder_pitch_to_roll_rs05:R_shoulder_roll",
                                    "sweep:R_upper_arm_elbow_bevel:R_shoulder_yaw", "sweep:R_upper_arm_lower_cover:R_shoulder_yaw",
                                    "sweep:drum:elbow:R_shoulder_yaw", "sweep:R_upper_arm_yaw_adapter:R_shoulder_yaw"],
}

BELOW_ELBOW = ("forearm",) + CB.HAND_LINKS                    # the links the turned elbow lowers by rig.ELBOW_DROP
BEVEL_PARTS = []                                              # the gear stage's part names (set by build)
CUTS["R_forearm_elbow_bevel"] = ["invsweep:R_elbow_gearbox:R_elbow", "invsweep:R_elbow_gearbox_screws:R_elbow",
                                  "invsweep:R_elbow_gearbox_sleeves:R_elbow", "invsweep:R_elbow_bevel_pinion:R_elbow",
                                  "invsweep:R_elbow_bevel_pinion_screws:R_elbow", "invsweep:R_elbow_bevel_adapter:R_elbow"]
# the rotor and its bridge over the hand servo clear the housing, its screws and the pinion stage over the elbow's range

# torso (F5): what the rebuild trims from the chassis on the right (mirrored on the left), as boxes (lo, hi)
POST = ((13.6, -3.5, 347.7), (29.9, 21.5, 400.0))       # the old shoulder servo's post on the pad (rig.Torso)
PAD_END = ((27.3, -3.5, 340.9), (31.0, 21.5, 400.0))    # the pad's lateral end under the grip's back disc
LEFT_PAD = ((-33.5, 18.6, 340.9), (-8.6, 26.0, 353.0))  # the neck-root cradle's anchor pad on the left
OLD_TOP = ((37.5, -5.0, 380.0), (47.5, 23.5, 392.0))    # the old servo's top mount bosses and sleeves over the drum
TOWER = ((8.6, 15.0, 340.9), (13.6, 33.5, 392.0))       # the right tower, mirrored onto the left
CRADLE_X = 9.2                                          # the cradle keeps |x| <= this (the towers' medial faces at 9.4)
CRADLE_SCREW = dict(x=12.9, z=360.0, y_tab=(33.5, 36.5), boss_y=(26.0, 33.5), boss_r=3.4, insert_r=2.0, insert_depth=5.7)
                                                        # the boss bulges outward only (x 9.5-16.3): the neck servo
                                                        # (|x| <= 9.5) and the cradle sit against the towers' inner faces
M3_HEAD = PT.HEAD["M3"]


# ============================================================================================ geometry helpers
def mirror(m):
    return CB.mirror_mesh(m)


def turn_c047(m, side="R"):
    """The foot-roll C047 turn: 180 deg about the vertical through TURN_C (mirrored on the left)."""
    c = TURN_C * ([1.0, 1.0] if side == "R" else [-1.0, 1.0])
    T = np.eye(4)
    T[:2, :2] = -np.eye(2)
    T[:2, 3] = 2.0 * c
    out = m.copy()
    out.apply_transform(T)
    return out


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    b = trimesh.creation.box(extents=hi - lo)
    b.apply_translation(0.5 * (lo + hi))
    return b


def mbox(lo, hi):
    """The x-mirror of a box (lo, hi)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return (np.array([-hi[0], lo[1], lo[2]]), np.array([-lo[0], hi[1], hi[2]]))


def M(m):
    return KS.to_manifold(m)


def T(m):
    return KS.to_trimesh(m)


def sdf_mesh(f, lo, hi, h=MESH_H):
    return S.mesh_of(f, np.asarray(lo, float) - 2.0, np.asarray(hi, float) + 2.0, h)


def clean(m, keep=0.1):
    """The bodies of a mesh with at least `keep` of the largest body's volume; the volumes (mm3) of the dropped ones
    over 0.5 mm3 (slivers and specks of a cut, or a loose piece the cut left: named in the report)."""
    bs = m.split(only_watertight=False)
    if len(bs) <= 1:
        return m, []
    vols = np.array([abs(b.volume) for b in bs])
    big = vols >= keep * vols.max()
    out = trimesh.util.concatenate([b for b, k in zip(bs, big) if k])
    return out, sorted((round(float(v), 1) for v, k in zip(vols, big) if not k and v > 0.5), reverse=True)


def drum_transform(D):
    """4x4 from the RS05 STEP's own frame to the body for a rig drum (world = O + R (local - pivot))."""
    Tm = np.eye(4)
    Tm[:3, :3] = D.R
    Tm[:3, 3] = D.O - D.R @ D.pivot
    return Tm


def left_case_clock(D):
    """Clock a stock left housing onto the mirrored back screws, independently of the output flange.

    The x reflection in the STEP frame preserves the M4 holes and dowels, but the four rear M3 holes
    are clocked off the STEP axes. Match their mirrored pattern with the smallest turn of the case.
    """
    rear = [D.local(h["p"]) for h in D.holes if h["member"] == "back"]
    x, y, _ = max(rear, key=lambda p: p[0])
    clock = (180.0 - 2.0 * np.degrees(np.arctan2(y, x)) + 45.0) % 90.0 - 45.0
    return trimesh.transformations.rotation_matrix(np.radians(clock), [0, 0, 1])


def engagement(s):
    """Thread engagement (mm) below a screw's terminal opening, kept inside the threaded member: the STS3250 / ST3215
    horn (4.5 thick) 4.0, its idler (2.1–2.2 at the tapped holes) 2.0, the RS05 output's M4 holes (3.5 deep)
    3.5, the RS05 case holes (7-10) 5.0, the servo case M2 holes 4.0."""
    sid = s["id"]
    if "engage" in s:          # a pattern that picked its screw and sleeve from the hardware set
        return s["engage"]
    if sid.startswith("bevel.rotor."):
        return 0.0  # the terminal is already at the bottom of the K3 insert
    if ".horn+y" in sid:
        return 4.0
    if ".idler-y" in sid:
        return 2.0
    return {"M2": 4.0, "M3": 5.0, "M4": 3.5}[s["thread"]]


def screw_parts(P, name):
    """Screw proxies (button head + shank into the thread) and one combined sleeve part for a kit part's screws."""
    screws, sleeves = [], []
    for i, s in enumerate(P.screws):
        o = np.asarray(s["out"], float) / np.linalg.norm(s["out"])
        hr, hh = PT.HEAD[s["thread"]]
        top = s["p"] + s["t"] * o
        head = trimesh.creation.cylinder(radius=hr, height=hh, sections=24, segment=[top, top + hh * o])
        d = int(s["thread"][1:]) * 0.5
        e = engagement(s)
        shank = trimesh.creation.cylinder(radius=d, height=s["t"] + e, sections=16, segment=[s["p"] - e * o, top])
        length = s["t"] + e
        screws.append((f"{name}_screw_{i}_{s['thread']}x{int(round(length))}", T(M(head) + M(shank)), s))
        L = s["t"] - s["seat_offset"]
        if L > 0.5:
            ro, ri = PT.SLEEVE[s["thread"]]
            seat = s["p"] + s["seat_offset"] * o
            sleeves.append(trimesh.creation.annulus(r_min=ri, r_max=ro, height=L, sections=24, segment=[seat, top]))
    sl = T(sum((M(x) for x in sleeves[1:]), M(sleeves[0]))) if sleeves else None
    return screws, sl


# ============================================================================================ the kit parts
def kit_part(option):
    """The kit pattern `option` (kit/patterns.py) at its body placement: (Part, actuators, mesh)."""
    P, acts, motion, (lo, hi), fem = PT.PAIRS[option[0]][0](option)
    mesh = sdf_mesh(P.sdf(), lo, hi)
    return P, acts, mesh


def f5_grip():
    """The F5 grip (disc, web and foot on the tray) on the right shoulder drum: its mesh and screws."""
    P, acts, mesh = kit_part("F5")
    return P, mesh


# ============================================================================================ torso
def low_rear_screw(P):
    """The drum's back screw whose driver path the tower covers (the low rear one: largest y, then lowest z)."""
    back = [s for s in P.screws if s["act"] == "shoulder_pitch"]
    return max(back, key=lambda s: (round(s["p"][1], 1), -s["p"][2]))


def chest_bridge():
    """The bar that joins the chest shell's front mount boss (x 41-54, z 371-384) back to the grip's disc, in front of the
    drum: clear of the drum cylinder + RUN, over the power supervisor board (top z 372) and the carrier (369)."""
    bar = S.rbox([37.0, -19.0, 376.0], np.eye(3), [9.5, 3.5, 3.5], e=1.5)
    foot = S.rbox([29.5, -17.0, 374.5], np.eye(3), [2.0, 5.5, 2.0], e=1.0)
    clear = S.disc([53.5, 9.0, 364.0], [1, 0, 0], 23.0 + RUN + 0.5, -24.0, 24.0, e=0.0)
    f = S.cut(S.blend(bar, foot, k=3.0), clear, S.half([0, 0, 372.5], [0, 0, 1]))
    return sdf_mesh(f, (24, -26, 368), (50, -10, 384))


def tower_boss():
    """A boss on the right tower's back edge for the cradle screw (along y)."""
    c = CRADLE_SCREW
    f = S.disc([c["x"], 0.0, c["z"]], [0, 1, 0], c["boss_r"], c["boss_y"][0], c["boss_y"][1], e=1.0)
    return sdf_mesh(f, (c["x"] - 5, c["boss_y"][0] - 1, c["z"] - 5), (c["x"] + 5, c["boss_y"][1] + 1, c["z"] + 5), h=0.25)


def torso(src, grip, P_f5, report):
    """The spine chassis, its sleeves and the neck-root cradle rebuilt for F5 on both sides; returns {name: mesh} and the
    new hardware rows (cradle screws, inserts)."""
    rep = report.setdefault("torso", {})
    ch0 = src("combined__stage1_center_torso_spine_chassis")
    sl0 = src("combined__stage1_center_torso_spine_chassis_steel_sleeves")
    v0 = abs(ch0.volume)
    ch = M(ch0)
    # the left side mirrors the right tower: replace the left tower region with the right one mirrored
    t_lo, t_hi = TOWER
    right_tower = T(ch ^ M(box(t_lo, t_hi)))
    ml, mh = mbox(t_lo, t_hi)
    ch = ch - M(box(ml, mh)) + M(mirror(right_tower))
    # trims: the old post, the pad end under the disc (both sides), the left anchor pad
    trims = []
    for lo, hi in (POST, PAD_END, OLD_TOP):
        trims += [box(lo, hi), box(*mbox(lo, hi))]
    trims.append(box(*LEFT_PAD))
    for t in trims:
        ch = ch - M(t)
    sl = M(sl0)
    for t in trims:
        sl = sl - M(t)
    # the drums' clear cut, both sides
    for side in ("R", "L"):
        ch = ch - M(CB.drum_clear("shoulder_pitch", side))
        sl = sl - M(CB.drum_clear("shoulder_pitch", side))
    # the grips (co-printed), the chest-boss bridges and the cradle bosses on both towers
    br = chest_bridge()
    bo = tower_boss()
    ch = ch + M(grip) + M(mirror(grip)) + M(br) + M(mirror(br)) + M(bo) + M(mirror(bo))
    # Bore the insert pockets through the joined solid, including the original tower inside each boss.
    c = CRADLE_SCREW
    y = c["boss_y"][1]
    for x in (c["x"], -c["x"]):
        pocket = trimesh.creation.cylinder(radius=c["insert_r"], sections=48,
                                           segment=[[x, y - c["insert_depth"], c["z"]], [x, y + 1.0, c["z"]]])
        ch = ch - M(pocket)
    # the 5 mm driver bore through each tower on the low rear back screw's axis
    s = low_rear_screw(P_f5)
    p = np.asarray(s["p"], float)
    for sg in (1.0, -1.0):
        bore = trimesh.creation.cylinder(radius=2.5, height=10.0, sections=48,
                                         segment=[[sg * 6.0, p[1], p[2]], [sg * 15.0, p[1], p[2]]])
        ch = ch - M(bore)
    chassis, dropped = clean(T(ch))
    rep["chassis_fragments_dropped_mm3"] = dropped
    sleeves = T(sl)
    rep["chassis"] = dict(volume_before_mm3=round(v0, 0), volume_mm3=round(float(abs(chassis.volume)), 0),
                          bodies=len(chassis.split(only_watertight=False)),
                          tower_bore=dict(r_mm=2.5, axis_y=round(float(p[1]), 2), axis_z=round(float(p[2]), 2)),
                          grip_volume_mm3=round(float(abs(grip.volume)), 0), bridge_volume_mm3=round(float(abs(br.volume)), 0))
    # the neck-root cradle: cut to the room between the towers, a back strap with a tab behind each tower's back edge
    cr0 = src("combined__neck_root_cradle")
    cr = M(cr0) ^ M(box((-CRADLE_X, 0.0, 330.0), (CRADLE_X, 50.0, 380.0)))
    strap = S.rbox([0.0, 0.5 * sum(c["y_tab"]), c["z"]], np.eye(3), [c["x"] + 5.0, 0.5 * (c["y_tab"][1] - c["y_tab"][0]), 7.0], e=1.2)
    holes = [S.disc([sg * c["x"], 0.0, c["z"]], [0, 1, 0], PT.SLEEVE["M3"][0], c["y_tab"][0] - 1.0, c["y_tab"][1] + 1.0, e=0.0)
             for sg in (1.0, -1.0)]
    # the neck servo's four M2 screws into the cradle are driven from behind through the strap
    for n in ("upper__neck_root_M2x6_0", "upper__neck_root_M2x6_1", "upper__neck_root_M2x6_2", "upper__neck_root_M2x6_3"):
        q = src(n).bounds.mean(0)
        holes.append(S.disc([q[0], 0.0, q[2]], [0, 1, 0], 2.6, c["y_tab"][0] - 1.0, c["y_tab"][1] + 1.0, e=0.0))
    strap_m = sdf_mesh(S.cut(strap, *holes), (-c["x"] - 7, c["y_tab"][0] - 1, c["z"] - 9), (c["x"] + 7, c["y_tab"][1] + 1, c["z"] + 9),
                       h=0.25)
    cradle = T(cr + M(strap_m))
    crs0 = src("combined__neck_root_cradle_steel_sleeves")
    crs = M(crs0) ^ M(box((-CRADLE_X, 0.0, 330.0), (CRADLE_X, 50.0, 380.0)))
    hw = []
    for sg, sd in ((1.0, "R"), (-1.0, "L")):
        x = sg * c["x"]
        sleeve = trimesh.creation.annulus(r_min=PT.SLEEVE["M3"][1], r_max=PT.SLEEVE["M3"][0], height=c["y_tab"][1] - c["y_tab"][0],
                                          sections=24, segment=[[x, c["y_tab"][0], c["z"]], [x, c["y_tab"][1], c["z"]]])
        crs = crs + M(sleeve)
        head = trimesh.creation.cylinder(radius=M3_HEAD[0], height=M3_HEAD[1], sections=24,
                                         segment=[[x, c["y_tab"][1], c["z"]], [x, c["y_tab"][1] + M3_HEAD[1], c["z"]]])
        shank = trimesh.creation.cylinder(radius=1.5, height=8.0, sections=16,
                                          segment=[[x, c["y_tab"][1] - 8.0, c["z"]], [x, c["y_tab"][1], c["z"]]])
        hw.append((f"neck_root_tower_{sd}_M3x8_button", T(M(head) + M(shank)), "fastener_proxy",
                   "M3x8 button head: the neck-root cradle's strap into the tower boss's insert (along y, driven from the back)"))
        ins = trimesh.creation.annulus(r_min=1.5, r_max=c["insert_r"], height=c["insert_depth"], sections=24,
                                       segment=[[x, c["boss_y"][1] - c["insert_depth"], c["z"]], [x, c["boss_y"][1], c["z"]]])
        hw.append((f"neck_root_tower_{sd}_M3_insert", ins, "threaded_sleeve",
                   "M3 heat-set insert in the tower boss (the cradle screw)"))
    rep["neck_root_cradle"] = dict(kept_x_mm=[-CRADLE_X, CRADLE_X], volume_before_mm3=round(float(abs(cr0.volume)), 0),
                                   volume_mm3=round(float(abs(cradle.volume)), 0), screws="2 x M3x8 along y into tower-boss inserts")
    return {"combined__stage1_center_torso_spine_chassis": chassis,
            "combined__stage1_center_torso_spine_chassis_steel_sleeves": sleeves,
            "combined__neck_root_cradle": cradle,
            "combined__neck_root_cradle_steel_sleeves": T(crs)}, hw


# ============================================================================================ foot
GRIP_BOX = ((18.0, -28.0, 6.5), (58.5, 25.0, 16.0))
SRC_NAMES = []                                          # the selected body's part names (set by build)   # the foot monocoque's C047 case grip (walls and bosses above the plate)


def foot_monocoque(src, side="R"):
    """The foot monocoque with its case grip turned with the C047 (the plate below z 6.5 stays)."""
    m = src(f"{side}_foot_monocoque_combined")
    lo, hi = GRIP_BOX if side == "R" else mbox(*GRIP_BOX)
    b = M(box(lo, hi))
    grip = M(turn_c047(T(M(m) ^ b), side))
    for shell in ("foot_boot_toe", "foot_boot_heel"):     # the turned grip's lateral end stays inside the boot
        grip = grip - M(src(f"{side}_{shell}"))
    out = M(m) - b + grip
    # a driver channel (r 2.6, 40 mm) outward along each turned case screw: after the turn the monocoque's un-turned
    # structure sat 5 mm from one head (the body check's assembly walk)
    for pat in ("{s}_B13_front_PA2x6_*", "{s}_B13_rear_PA2x6_*"):
        for n in sorted(k for k in SRC_NAMES if fnmatch.fnmatch(k, pat.format(s=side))):
            sm = turn_c047(src(n), side)
            lo, hi = sm.bounds
            c = 0.5 * (lo + hi)
            sg = 1.0 if c[1] > TURN_C[1] else -1.0                      # the head is on the side away from the case
            y0 = hi[1] if sg > 0 else lo[1]
            out = out - M(trimesh.creation.cylinder(radius=2.6, sections=32,
                                                    segment=[[c[0], y0 - sg * 0.5, c[2]], [c[0], y0 + sg * 40.0, c[2]]]))
    return T(out)


# ============================================================================================ sweeps (cut tools)
JOINTS = {}


def rot(joint, deg):
    j = JOINTS[joint]
    return trimesh.transformations.rotation_matrix(np.radians(deg), j["axis_world_neutral"], j["origin_world_mm"])


def sweep2(mesh, ja, jb, steps_a, steps_b, pad=RUN):
    """A part on a link two joints down, seen from the upper link (inverse of ja then jb over the given angles), grown
    by pad."""
    acc = None
    for a in steps_a:
        for b in steps_b:
            m = M(mesh.copy().apply_transform(np.linalg.inv(rot(ja, a) @ rot(jb, b))))
            acc = m if acc is None else acc + m
    sw = T(acc)
    sw.vertices += sw.vertex_normals * pad
    return sw


def ankle_sweep(mesh):
    """A part on the shin seen from the foot over ankle pitch x roll (10 deg pitch, five roll steps), grown by RUN."""
    import bom_config as BC
    lo_p, hi_p = BC.joint_range("R_ankle_pitch")
    lo_r, hi_r = BC.joint_range("R_ankle_roll")
    # child of the shin: ankle_pitch link (pitch), then the foot (roll): a shin part seen from the foot = inverse
    acc = None
    for a in np.arange(lo_p, hi_p + 1e-6, 10.0):
        for b in (lo_r, 0.5 * lo_r, 0.0, 0.5 * hi_r, hi_r):
            m = M(mesh.copy().apply_transform(np.linalg.inv(rot("R_ankle_pitch", a) @ rot("R_ankle_roll", b))))
            acc = m if acc is None else acc + m
    sw = T(acc)
    sw.vertices += sw.vertex_normals * RUN
    return sw


# ============================================================================================ build
def build(out_dir=OUT):
    t0 = time.time()
    out_dir = Path(os.path.abspath(out_dir))
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for f in parts_dir.glob("*"):
        f.unlink()
    from bodylib import load_mesh
    import bom_config as BC
    import definitions as DEF
    defs = DEF.load()
    man = json.loads(SOURCE.read_text())
    by = {p["name"]: p for p in man["parts"]}
    SRC_NAMES[:] = list(by)
    # lower the elbow and everything below it by rig.ELBOW_DROP
    below = {f"{s}_{l}" for s in ("R", "L") for l in BELOW_ELBOW}
    for p in man["parts"]:
        if p["owning_link"] in below:
            off = list(p.get("placement_offset_mm") or [0, 0, 0])
            off[2] -= rig.ELBOW_DROP
            p["placement_offset_mm"] = off
            if "bounds_mm" in p:     # the paw hand's line and springs carry no mesh and no bounds
                b = p["bounds_mm"]
                p["bounds_mm"] = [[b[0][0], b[0][1], b[0][2] - rig.ELBOW_DROP], [b[1][0], b[1][1], b[1][2] - rig.ELBOW_DROP]]

    def src(name):
        p = by[name]
        m = load_mesh(p["mesh"])
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        return m

    # joints: hip pitch up 7, hip roll down 5, the arm up 12, the ankle roll axis turned with the C047
    JOINTS.update({j["name"]: copy.deepcopy(j) for j in man["joints"]})
    for sd, sg in (("R", 1.0), ("L", -1.0)):
        o = JOINTS[f"{sd}_hip_pitch"]["origin_world_mm"]
        JOINTS[f"{sd}_hip_pitch"]["origin_world_mm"] = [o[0], 2.0, 226.0]
        o = JOINTS[f"{sd}_hip_roll"]["origin_world_mm"]
        JOINTS[f"{sd}_hip_roll"]["origin_world_mm"] = [o[0], o[1], o[2] - ROLL_DROP]
        o = JOINTS[f"{sd}_ankle_roll"]["origin_world_mm"]
        JOINTS[f"{sd}_ankle_roll"]["origin_world_mm"] = [sg * (2.0 * TURN_C[0] - abs(o[0])), 2.0 * TURN_C[1] - o[1], o[2]]
    for jn, j in JOINTS.items():
        if jn[:2] in ("R_", "L_") and any(jn.endswith(a) for a in ARM_JOINTS):
            o = j["origin_world_mm"]
            j["origin_world_mm"] = [o[0], o[1], o[2] + SHOULDER_RAISE]
        if jn[:2] in ("R_", "L_") and jn[2:] in ("elbow",) + CB.HAND_JOINTS:
            o = j["origin_world_mm"]
            j["origin_world_mm"] = [o[0], o[1], o[2] - rig.ELBOW_DROP]
    CB.JOINTS.clear()
    CB.JOINTS.update(JOINTS)

    names = [p["name"] for p in man["parts"]]
    remove = set()
    for pat in REMOVE:
        for s in ("R", "L"):
            remove |= set(fnmatch.filter(names, pat.format(s=s)))
    remove |= set(REMOVE_TORSO)
    new_rows, new_meshes, report = [], {}, dict(parts={}, shells={}, cuts={}, removed_count=0)

    def add(name, link, role, mesh, kind, doc, mass_kg=None, color=(70, 130, 220, 255), extra=None):
        f = parts_dir / f"{name}.stl"
        mesh.export(f)
        row = CB.part_row(name, link, role, f, mesh, kind=kind, doc=doc, mass_kg=mass_kg, color=color)
        row["parent_assembly"] = "rs05_body"
        if mass_kg is not None and kind in ("connector", "sleeves", "screw"):
            density = PT.DENSITY["PAHT-CF"] if kind == "connector" else STEEL_KG_MM3 * 1e6
            row["mass_basis"] = f"closed mesh volume × {density:g} g/cm³"
        row.update(extra or {})
        new_rows.append(row)
        return row

    def replace(name, mesh, extra=None):
        """A kept part of the selected body with new geometry (same row, new mesh)."""
        f = parts_dir / f"{name}.stl"
        mesh.export(f)
        row = copy.deepcopy(by[name])
        row.update(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                   bounds_mm=[[round(float(v), 3) for v in mesh.bounds[0]], [round(float(v), 3) for v in mesh.bounds[1]]],
                   volume_mm3=round(float(abs(mesh.volume)), 1), rs05_kind=row.get("rs05_kind", "changed"))
        row.pop("native_step", None)
        row.pop("placement_offset_mm", None)
        if row["role"] in ("body_shell", "printed_structural_connector", "printed_structural_carrier"):
            try:
                row.update(BC.mass_record(name, abs(mesh.volume), defs=defs, basis="Closed mesh volume"))
            except BC.Undeclared:
                row.pop("mass_kg", None)
                row.pop("mass_basis", None)
        row.update(extra or {})
        new_rows[:] = [r for r in new_rows if r["name"] != name]
        new_rows.append(row)
        remove.add(name)
        return row

    # ---- RS05 drums (maker STEP; the output flange split off to turn with the driven link)
    from build123d import import_step
    local = CB.to_mesh(import_step(str(CB.RS05_STEP)), 0.1)     # the maker STEP, closed (the kit's cached mesh is not)
    for key, (fac, joint, case_link, out_link) in DRUMS.items():
        D = fac()
        cutter = trimesh.creation.cylinder(radius=15.2, height=6.0, sections=128)
        cutter.apply_translation([0, 0, 28.6 + 3.0])
        inner = trimesh.creation.cylinder(radius=14.1, height=2.2, sections=128)   # the M4 holes (r 12 + r 2) turn
        inner.apply_translation([0, 0, 26.8 + 1.1])                                # with the output
        cutter = T(M(cutter) + M(inner))
        out0, case0 = T(M(local) ^ M(cutter)), T(M(local) - M(cutter))
        TR = drum_transform(D)
        for s in ("R", "L"):
            Tm = TR if s == "R" else np.diag([-1.0, 1, 1, 1]) @ TR @ np.diag([-1.0, 1, 1, 1])
            mc, mo = case0.copy(), out0.copy()
            mc.apply_transform(Tm if s == "R" else Tm @ left_case_clock(D))
            mo.apply_transform(Tm)
            cl, ol = case_link.replace("R_", f"{s}_"), out_link.replace("R_", f"{s}_")
            add(f"{s}_{key}_RS05", cl, "motor", mc, "actuator", f"RobStride RS05 on {s}_{joint[2:]} (maker STEP, placed as kit/rig.py)",
                mass_kg=0.191, color=(40, 42, 46, 255))
            add(f"{s}_{key}_RS05_output", ol, "output", mo, "actuator_output", f"RobStride RS05 output on {ol}",
                color=(90, 92, 98, 255))
            new_meshes[f"drum:{key}:{s}"] = T(M(mc) + M(mo))
        print(f"  drum {key}", flush=True)

    # ---- kit connectors, their sleeves and screws
    kit_P = {}
    for key, (opt, name, link, doc) in CONNECTORS.items():
        tb = time.time()
        P, acts, mesh = kit_part(opt)
        kit_P[key] = P
        if key == "forearm":     # one printed part with the kept wrist-side column below its seam
            col = src("R_forearm_elbow_to_wrist_combined").apply_translation([0, 0, SHOULDER_RAISE])
            # below K3's seam the kept mount is two cheeks down the hand servo's sides, clear of K3 (the body check
            # 2026-12-17: no common volume): a block over the servo bridges K3 to both cheeks; the cut against the housing's
            # sweep (CUTS) trims it to what clears L4 over the elbow's range
            bridge = box(BRIDGE[0], BRIDGE[1])
            mesh = T(M(mesh) + M(CB.clip(col, FOREARM_KEEP_Z, "below")) + M(bridge))
        screws, sleeves = screw_parts(P, name)
        if key == "forearm":     # the kept column's own sleeves below the seam
            cs = src("R_forearm_elbow_to_wrist_combined_steel_sleeves").apply_translation([0, 0, SHOULDER_RAISE])
            cs = CB.clip(cs, FOREARM_KEEP_Z, "below")
            sleeves = cs if sleeves is None else T(M(sleeves) + M(cs))
        for s in ("R", "L"):
            mm = mesh if s == "R" else mirror(mesh)
            n = name if s == "R" else "L" + name[1:]
            lk = link.replace("R_", f"{s}_")
            mat, rho = MILLED.get(opt, ("Bambu PAHT-CF", PT.DENSITY["PAHT-CF"]))
            add(n, lk, "printed_structural_connector" if opt not in MILLED else "machined_structural_connector", mm, "connector", doc,
                mass_kg=abs(mm.volume) * rho * 1e-6,
                extra=dict(rs05_pattern=opt, material=mat, mass_basis=f"closed mesh volume × {rho:g} g/cm³"))
            new_meshes[f"{name}:{s}"] = mm
            if screws:           # the screws and sleeves as one cutter each (the rotor clears the housing's ring screws)
                new_meshes[f"{name}_screws:{s}"] = mirror(T(sum((M(x[1]) for x in screws[1:]), M(screws[0][1])))) if s == "L" \
                    else T(sum((M(x[1]) for x in screws[1:]), M(screws[0][1])))
            if sleeves is not None:
                new_meshes[f"{name}_sleeves:{s}"] = sleeves if s == "R" else mirror(sleeves)
                sm = sleeves if s == "R" else mirror(sleeves)
                sleeve_doc = (f"304 steel sleeves pressed into {n} "
                              f"({PT.NOTE_M4 if any(x['thread'] == 'M4' for x in P.screws) else 'shop sizes'})")
                if opt == "J2":
                    sleeve_doc = ("304 steel sleeves: fit the two sleeves for the drum mounting screws before bolting J2 to the drum. "
                                  "Insert the 8 mm lock sleeve from above after sliding J2 onto J3.")
                add(f"{n}_steel_sleeves", lk, "compression_limit_sleeves", sm, "sleeves", sleeve_doc,
                    mass_kg=abs(sm.volume) * STEEL_KG_MM3, color=(190, 190, 195, 255))
            for sn, sm0, sc in screws:
                sm = sm0 if s == "R" else mirror(sm0)
                add(sn if s == "R" else "L" + sn[1:], lk, "fastener_proxy", sm, "screw",
                    f"{sc['thread']} button head, {sc['act']} {sc['id'].split('.', 1)[1]} terminal through {n}",
                    mass_kg=abs(sm.volume) * STEEL_KG_MM3, color=(120, 120, 125, 255))
        report["parts"][name] = dict(pattern=opt, volume_mm3=round(float(abs(mesh.volume)), 0),
                                     mass_g_PAHT_CF=round(abs(mesh.volume) * PT.DENSITY["PAHT-CF"] * 1e-3, 1),
                                     bodies=len(mesh.split(only_watertight=False)), screws=len(P.screws),
                                     seconds=round(time.time() - tb, 1))
        print(f"  {name} ({opt}): {report['parts'][name]['mass_g_PAHT_CF']} g, {len(P.screws)} screws, {time.time() - tb:.0f} s", flush=True)

    # ---- the turned elbow's gear stage: pinion, adapter and bearings on the upper arm, gear, spigot and shaft on the forearm
    for n, (m, link, role, kg, doc) in rig.bevel_parts().items():
        BEVEL_PARTS.append(n)
        for s in ("R", "L"):
            mm = m if s == "R" else mirror(m)
            add(n if s == "R" else "L" + n[1:], link.replace("R_", f"{s}_"), "mechanism", mm, "hardware", doc, mass_kg=kg,
                color=(150, 152, 160, 255), extra=dict(rs05_kind="elbow_bevel", mass_basis="shop data / steel volume"))
            new_meshes[f"{n}:{s}"] = mm
    report["elbow_bevel"] = dict(gear=rig.BEVEL, elbow_drop_mm=rig.ELBOW_DROP, drum_axis_x=rig.TURNED_X,
                                 parts={n: round(v[3] * 1e3, 1) for n, v in rig.bevel_parts().items()})

    # ---- torso: F5 grips in the chassis, towers, cradle
    P_f5, grip = f5_grip()
    tparts, thw = torso(src, grip, P_f5, report)
    for n, m in tparts.items():
        replace(n, m, extra=dict(rs05_kind="torso_f5"))
    for n, m, role, doc in thw:
        add(n, "torso", role, m, "hardware", doc, mass_kg=abs(m.volume) * STEEL_KG_MM3, color=(120, 120, 125, 255))
    f5_screws, f5_sleeves = screw_parts(P_f5, "torso_shoulder_grip_R")
    for s in ("R", "L"):
        sm = f5_sleeves if s == "R" else mirror(f5_sleeves)
        add(f"torso_shoulder_grip_{s}_steel_sleeves", "torso", "compression_limit_sleeves", sm, "sleeves",
            "4 x 304 steel sleeves (dia 4.5 x 3.1 x 4) in the chassis's shoulder grip (F5)", mass_kg=abs(sm.volume) * STEEL_KG_MM3,
            color=(190, 190, 195, 255))
        for sn, sm0, sc in f5_screws:
            sm = sm0 if s == "R" else mirror(sm0)
            add(sn.replace("_R_", f"_{s}_"), "torso", "fastener_proxy", sm, "screw",
                f"M3 button head, the shoulder drum's back face into the chassis grip (driven before the neck-root cradle)",
                mass_kg=abs(sm.volume) * STEEL_KG_MM3, color=(120, 120, 125, 255))
    new_meshes["combined__stage1_center_torso_spine_chassis:R"] = tparts["combined__stage1_center_torso_spine_chassis"]
    print(f"  torso: {report['torso']}", flush=True)

    # ---- the foot-roll C047 turned (case and screws on the foot, horn and idler on the ankle link), monocoque grip turned
    for pat in TURNED:
        for s in ("R", "L"):
            n = pat.format(s=s)
            replace(n, turn_c047(src(n), s), extra=dict(rs05_kind="turned", notes=(by[n].get("notes") or "") +
                                                          " [RS05 body: turned 180 deg about the vertical through the case centre]"))
    for s in ("R", "L"):
        m = foot_monocoque(src, s)
        replace(f"{s}_foot_monocoque_combined", m, extra=dict(rs05_kind="turned_grip"))
        new_meshes[f"shell:{s}_foot_monocoque_combined"] = m
        sl = src(f"{s}_foot_monocoque_combined_steel_sleeves")
        lo, hi = GRIP_BOX if s == "R" else mbox(*GRIP_BOX)
        g = T(M(sl) ^ M(box(lo, hi)))
        if len(g.faces):
            replace(f"{s}_foot_monocoque_combined_steel_sleeves", T(M(sl) - M(box(lo, hi)) + M(turn_c047(g, s))))

    # ---- shells grown where a new part needs room
    for g, (pnames, c, keys, lift, zmax, zneed) in SHELLS.items():
        olds = [src(n).apply_translation([0, 0, lift]) for n in pnames]
        needs = [new_meshes[f"{k}:R"] for k in keys]
        if zneed is not None:          # the upper-arm cover wraps the drum's top half only (the forearm covers its bottom)
            needs = [CB.clip(CB.clip(m, zneed[0], "above"), zneed[1], "below") for m in needs]
            needs = [m for m in needs if len(m.faces)]
        if g == "elbow":
            # turned elbow: the housing's lateral face with the spigot's end (L4, x 157.6, nothing else of the elbow lies
            # that far out) is the skin: the covers come onto it and are cut round it
            needs = [(m, rig.GEARBOX["x_lat"] - 0.3) for m in needs]
        lo = min(m.bounds[0][2] for m in olds)
        hi = max(m.bounds[1][2] for m in olds)
        if g == "elbow":   # the covers come in to the compact gearbox on the elbow's sides
            zs = 196.0 - rig.ELBOW_DROP
            z, th, field, gmax, gmin = fit_field(olds, needs, c, (lo - 2, hi + 2), (zs + 2.0, 290.0, 6.0))
            report.setdefault("shells_fit", {})[g] = dict(grow_max_mm=round(gmax, 2), come_in_max_mm=round(-gmin, 2))
        else:
            z, th, field, gmax = grow_field(olds, needs, c, (lo - 2, hi + 2))
        if zmax is not None:
            field = field * np.clip((zmax - z) / 8.0, 0.0, 1.0)[:, None]
        for n, om in zip(pnames, olds):
            gm, _ = CB.apply_growth(om, c, z, th, field)
            for s in ("R", "L"):
                mm = gm if s == "R" else mirror(gm)
                nn = n if s == "R" else "L" + n[1:]
                replace(nn, mm, extra=dict(rs05_kind="shell", rs05_grown=True))
                new_meshes[f"shell:{nn}"] = mm
        report["shells"][g] = dict(growth_max_mm=round(gmax, 2), parts=pnames,
                                   field_p95_mm=round(float(np.percentile(field[field > 0.05], 95)) if (field > 0.05).any() else 0.0, 2))
        print(f"  shell {g}: growth max {gmax:.1f} mm", flush=True)
    hc = CB.hip_cheek(src, new_meshes)
    for s in ("R", "L"):
        mm = hc if s == "R" else mirror(hc)
        replace(f"{s}_hip_cheek_shell", mm, extra=dict(rs05_kind="shell", notes="today's hip cheek rim on a sleeve coaxial with the hip drum"))
        new_meshes[f"shell:{s}_hip_cheek_shell"] = mm

    # ---- cuts (a swept tool is built once on the right, mirrored for the left, and dropped after its part: keeping
    # them all took the build past 24 GB)
    SWEPT = ("sweep", "invsweep", "sweep_kept", "invsweep_kept", "hipsweep", "anklesweep")

    def dec(m, faces=40000):
        """A dense mesh decimated for sweeping (the cut tool is grown by RUN anyway)."""
        return m.simplify_quadric_decimation(face_count=faces) if len(m.faces) > faces else m

    def tool(cu, s):
        kind, *rest = cu.split(":")
        if kind == "clear":
            return CB.drum_clear(rest[0], rest[1] if len(rest) > 1 else (s or "R"))
        if kind == "tight":
            return CB.drum_clear(rest[0], rest[1] if len(rest) > 1 else (s or "R"), pad=0.3)
        if kind == "part":
            m = new_meshes[f"{':'.join(rest)}:{s or 'R'}"].copy()
            m.vertices += m.vertex_normals * RUN
            return m
        if kind == "kept":           # a kept part on the same link, grown by RUN
            nm = rest[0] if s != "L" else "L" + rest[0][1:]
            m = src(nm).copy()
            m.vertices += m.vertex_normals * RUN
            return m
        if kind in ("sweep", "invsweep"):        # PART may itself hold a colon (drum:KEY); the joint is last
            pn, jn = ":".join(rest[:-1]), rest[-1]
            m0 = new_meshes.get(f"shell:{pn}") or new_meshes[f"{pn}:R"]
            return CB.swept(dec(m0, DEC_FACES.get(pn, 40000)), jn, sign=1.0 if kind == "sweep" else -1.0)
        if kind in ("sweep_kept", "invsweep_kept"):
            return CB.swept(dec(src(rest[0])), rest[1], step_deg=10.0, sign=1.0 if kind == "sweep_kept" else -1.0)
        if kind == "hipsweep":
            return CB.hip_invsweep(dec(new_meshes[":".join(rest) + ":R"]))
        if kind == "anklesweep":     # convex hull of the shin part below z 95 (the full meshes: 24 GB)
            return ankle_sweep(CB.clip(new_meshes[":".join(rest) + ":R"], 95.0, "below").convex_hull)
        raise ValueError(cu)

    arm_links_all = {f"{sd}_{l}" for l in ARM_LINKS for sd in ("R", "L")}
    for name, cutters in CUTS.items():
        swept_R = {}
        for s in (("R", "L") if name.startswith("R_") else ("",)):
            n = name if s in ("R", "") else "L" + name[1:]
            base = (new_meshes.get(f"shell:{n}") or new_meshes.get(f"{name}:{s or 'R'}") or
                    (src(n) if n in by else None))
            if base is None:
                continue
            if s and by.get(n, {}).get("owning_link") in arm_links_all and f"shell:{n}" not in new_meshes:
                base = base.copy().apply_translation([0, 0, SHOULDER_RAISE])     # a kept arm part, raised with the arm
            tools = []
            for cu in cutters:
                left = cu.endswith(":L") and cu.split(":")[0] in SWEPT        # an unsided part cut by the left twin's sweep
                cb = cu[:-2] if left else cu
                if cb.split(":")[0] in SWEPT:
                    if cb not in swept_R:
                        swept_R[cb] = tool(cb, "R")
                    tools.append(mirror(swept_R[cb]) if (s == "L" or left) else swept_R[cb])
                else:
                    tools.append(tool(cu, s))
            v0 = abs(base.volume)
            res = M(base)
            for t in tools:
                res = res - M(t)
            del tools
            mm, dropped = clean(T(res))
            del res
            if dropped:
                report.setdefault("fragments_dropped_mm3", {})[n] = dropped
            if n in by:
                replace(n, mm, extra=dict(rs05_cut=cutters))
            else:            # a new part: update its row
                f = parts_dir / f"{n}.stl"
                mm.export(f)
                for r in new_rows:
                    if r["name"] == n:
                        r.update(mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), rs05_cut=cutters,
                                 bounds_mm=[[round(float(v), 3) for v in mm.bounds[0]], [round(float(v), 3) for v in mm.bounds[1]]],
                                 volume_mm3=round(float(abs(mm.volume)), 1))
                        if r.get("mass_kg") and r.get("role") == "printed_structural_connector":
                            r["mass_kg"] = round(abs(mm.volume) * PT.DENSITY["PAHT-CF"] * 1e-6, 4)
            key = f"shell:{n}" if f"shell:{n}" in new_meshes else f"{name}:{s or 'R'}"
            new_meshes[key] = mm
            report["cuts"][n] = dict(removed_mm3=round(v0 - abs(mm.volume), 1), cutters=cutters)
            print(f"  cut {n}: {v0 - abs(mm.volume):.0f} mm3 removed", flush=True)
        del swept_R
        gc.collect()

    # ---- the variant manifest
    out = copy.deepcopy(man)
    arm_links = {f"{s}_{l}" for l in ARM_LINKS for s in ("R", "L")}
    roll_parts = {n.format(s=s) for n in ROLL_PARTS for s in ("R", "L")}
    rows = []
    for p in out["parts"]:
        if p["name"] in remove:
            continue
        if p["owning_link"] in arm_links:
            off = list(p.get("placement_offset_mm") or [0, 0, 0])
            off[2] += SHOULDER_RAISE
            p["placement_offset_mm"] = off
            if "bounds_mm" in p:         # the paw hand's line and springs carry no mesh and no bounds
                b = p["bounds_mm"]
                p["bounds_mm"] = [[b[0][0], b[0][1], b[0][2] + SHOULDER_RAISE], [b[1][0], b[1][1], b[1][2] + SHOULDER_RAISE]]
        if p["name"] in roll_parts:
            off = list(p.get("placement_offset_mm") or [0, 0, 0])
            off[2] -= ROLL_DROP
            p["placement_offset_mm"] = off
            b = p["bounds_mm"]
            p["bounds_mm"] = [[b[0][0], b[0][1], b[0][2] - ROLL_DROP], [b[1][0], b[1][1], b[1][2] - ROLL_DROP]]
        rows.append(p)
    rows += new_rows
    out["parts"] = rows
    for j in out["joints"]:
        j["origin_world_mm"] = JOINTS[j["name"]]["origin_world_mm"]
        if j["name"][2:] == "ankle_roll":
            j["geometric_output_relative_case_sign"] *= -1
            j["reason"] = "The C047 turns 180 degrees with its output on the pitch link. The functional axis convention is preserved."
        elif j["name"][2:] in DRUMS:
            for field in ("motor_command_sign_refit", "servo_mount_reversed", "motor_allocation"):
                j.pop(field, None)
            j["motor_command_sign"] = None
            j["electrical_calibration"] = "RS05 command polarity and zero are unmeasured."
            if j["name"][2:] == "elbow":
                j["transmission"] = f"1:1 bevel pair ({rig.BEVEL['part']}) from the turned RS05 (axis down the upper arm)"
    report["removed_count"] = len(remove)
    out["rs05_body"] = dict(builder="robot/body/rs05/rs05_body.py", source=str(SOURCE.relative_to(ROOT)),
                            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                            connectors={k: v[0] for k, v in CONNECTORS.items()}, shoulder_raise_mm=SHOULDER_RAISE,
                            foot_roll_turned_about=TURN_C.tolist(), removed=sorted(remove), report=report)
    out["study_id"] = STUDY_ID
    f = out_dir / "assembly-parts-rs05.json"
    f.write_text(json.dumps(out, indent=1))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {f.relative_to(ROOT)} ({len(rows)} parts, {time.time() - t0:.0f} s)")
    return f


def views(out_dir=OUT):
    """Owner views (derived; recreated here): today vs the RS05 body for the whole body, the right leg and the right arm,
    and the RS05 leg at range ends."""
    sys.path.insert(0, str(ROOT / "robot/actuators/rs05-fit"))
    import views as V
    from PIL import Image
    out_dir = Path(os.path.abspath(out_dir))
    rd = out_dir / "renders"
    rd.mkdir(parents=True, exist_ok=True)
    V.PLAIN = True
    today = json.loads(SOURCE.read_text())
    rs = json.loads((out_dir / "assembly-parts-rs05.json").read_text())
    right = r"^L_|^upper__L|lower__L"
    jobs = dict(body=(None, "[[0,0,0.25],1.25]", 560), leg=(right, "[[0.04,0,0.17],0.62]", 600),
                arm=(right, "[[0.11,0,0.27],0.6]", 480), shoulder=(None, "[[0,0.01,0.36],0.42]", 560))
    for name, (excl, focus, size) in jobs.items():
        rows = [V.render(today, rd / f"today-{name}.png", None, "solid", focus, {}, size, excl),
                V.render(rs, rd / f"rs05-{name}.png", None, "solid", focus, {}, size, excl)]
        ims = [Image.open(p) for p in rows]
        C = Image.new("RGB", (ims[0].width, ims[0].height * len(ims)), "white")
        for i, im in enumerate(ims):
            C.paste(im, (0, i * im.height))
        C.save(rd / f"compare-{name}.png")
    V.PLAIN = False
    poses = [dict(R_hip_pitch=-85.0), dict(R_knee=95.0), dict(R_ankle_pitch=25.0, R_ankle_roll=20.0),
             dict(R_ankle_pitch=-25.0, R_ankle_roll=-20.0)]
    focus = "[[0.04,0,0.17],0.62]"
    imgs = [Image.open(V.render(rs, rd / f"pose-{i}.png", None, "clear", focus, pz, 420, right))
            for i, pz in enumerate(poses)]
    C = Image.new("RGB", (imgs[0].width, imgs[0].height * len(imgs)), "white")
    for i, im in enumerate(imgs):
        C.paste(im, (0, i * im.height))
    C.save(rd / "range-ends.png")
    elbow_views(rs, rd)
    print("renders in", rd.relative_to(ROOT))


def elbow_views(man, rd):
    """The turned elbow close up without covers, at elbow 0 and 95 deg (owner views; derived)."""
    import kit_views as KV
    from bodylib import load_mesh
    J = {j["name"]: j for j in man["joints"]}
    o = np.array(J["R_elbow"]["origin_world_mm"], float)
    a = np.array(J["R_elbow"]["axis_world_neutral"], float)
    below = {f"R_{l}" for l in BELOW_ELBOW}
    drum_plate = "R_upper_arm_elbow_bevel"
    drum_screws = PT.pair_J("J2")[0].screws
    lock_index = min(range(len(drum_screws)), key=lambda i: drum_screws[i]["p"][1])
    lock_y = drum_screws[lock_index]["p"][1]

    def items(deg, slide=0.0):
        out, R = [], trimesh.transformations.rotation_matrix(np.radians(deg), a, o)
        for p in man["parts"]:
            n = p["name"]
            on_arm = p["owning_link"] in {"R_upper_arm"} | below
            if not (on_arm or (slide and n == "upper__R_yaw_STS3250_case")) or not p.get("mesh") or "cover" in n \
                    or "shell" in n or p.get("rs05_kind") == "shell":
                continue
            if slide and n.startswith(f"{drum_plate}_screw_{lock_index}_"):
                continue
            m = load_mesh(p["mesh"]).copy()
            if p.get("placement_offset_mm"):
                m.apply_translation(p["placement_offset_mm"])
            if m.bounds[1][2] < 175 or m.bounds[0][2] > 330:
                continue
            if p["owning_link"] in below:
                m.apply_transform(R)
            if slide and n == f"{drum_plate}_steel_sleeves":
                # The lock sleeve bridges the slide joint and goes in after seating.
                m = trimesh.util.concatenate([tube for tube in m.split() if abs(tube.bounds.mean(0)[1] - lock_y) > 1.0])
            if slide and not (n.startswith("upper__R_yaw") or n.startswith("R_upper_arm_yaw_adapter")):
                m.apply_translation([slide, 0, 0])     # J2 with the drum and all below it, before it slides onto J3
            col = (KV.COL["rs05"] if "RS05" in n and "screw" not in n else KV.COL["servo"] if "STS" in n or "XM" in n
                   else KV.COL["sleeve"] if n == "R_upper_arm_yaw_adapter"
                   else KV.COL["print"] if n in ("R_elbow_gearbox", "R_upper_arm_elbow_bevel")
                   else KV.COL["print2"] if n == "R_forearm_elbow_bevel" else KV.COL["sleeve"] if "bevel" in n
                   else KV.COL["screw"] if ("screw" in n or "M3" in n) else KV.COL["old"])
            out.append((m, col, 1.0))
        return out
    views = (("owner: front-lateral, above", 135, -26), ("front, from below", 90, 40), ("lateral", 180, 0), ("front", 90, 0))
    outs = []
    for deg, slide in ((0, 0.0), (95, 0.0), (0, 30.0)):
        f = rd / f"elbow-{deg}-{slide:g}.png"
        what = (f"elbow {deg} deg" if not slide else f"assembly: J2 with the drum {slide:g} mm out, sliding onto J3 from the side")
        KV.render(items(deg, slide), str(f), views=views, size=420,
                  look=[rig.TURNED_X + 0.5 * slide, -3.0, 292.0] if slide else [rig.TURNED_X, -3.0, 235.0], dist=200.0 if slide else 230.0,
                  labels=f"turned elbow, {what}: L4 housing and J2 (blue), K3 rotor into the forearm (green), RS05 (orange), "
                         "J3 printed (drawn light grey to tell it from J2), gears, spigot, pin (grey)")
        outs.append(str(f))
    KV.stack(outs, str(rd / "elbow-close.png"))
    for f in outs:                  # the rows live only in the stacked render
        Path(f).unlink(missing_ok=True)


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
