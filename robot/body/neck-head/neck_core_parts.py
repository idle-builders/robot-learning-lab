"""Neck core parts on the design kit (Idle T-v7bxz9): the printed linkage, the two servo mounts, their hardware and the
spine-chassis pocket, as native B-rep (OCC through robot/body/design_kit). neck_core.py computes the servo frames, the
defined holes and the kinematics and calls build_all(geo); this module knows the neck parts, not the body.

Kit patterns (docs/design/design-kit.md section 3; world frame of the body manifest: +x right, -y face side, +z up, mm;
neutral pose yaw 0, head pitch 0):

  neck_post             I on a hub: a hub disc on the yaw ST3215 horn (4 x ISO 7380-1 M3x6 into the horn's tapped holes,
                        pressed 304 set tubes 4.5 x 3.1 x 3), one square column (POST_HALF) up to the head cross pin. Turns
                        with neck_yaw. The column is the lifter's key; its top is a half cylinder about the cross pin.
  neck_lifter           keyed slider on the column (square bore, SLIDE per side); bearing seat (61803-2RS inner race,
                        press) under a shoulder; one tongue in front carrying the lifter pin (running). Turns with yaw,
                        lifts.
  neck_lifter_clip      flat horseshoe in the lifter's groove under the inner race, snapped over the groove root, on the lifter's land ring
                        between the post's horn screw heads: the inner race's lock against the chin-down pull (owner M-62tf9m).
  neck_lift_bearing     61803-2RS 17 x 26 x 5, inner race on the lifter, outer race in the collar.
  neck_collar_cap       flat C over the outer race behind the push link's swept sector, 2 x ISO 7380-1 M2 through pressed sleeves into
                        captive nuts in the collar's ears: the outer race's lock against the chin-down pull (owner M-62tf9m).
  neck_collar_lift      Y: a ring round the bearing's outer race (pressed in against its bottom lip) forking into two prongs that
                        hang down beside the pitch arm tips; each arm's pressed pin slides in its prong's x slot (the pin's
                        arc drifts 0.95 mm along x). Lifts, never turns.
  neck_pitch_arm_horn   flat arm (I): a hub on the pitch ST3215 horn (3 x M3x6, set tubes 4.5 x 3.1 x 3, heads in
                        counterbores), a tip boss with a 3 mm steel dowel pressed through it into the prong's bore.
  neck_pitch_arm_idler  the same on the idler (4 x M3x6, the case's static centre nub in a concentric pocket), its pin 1.5 mm further
                        out (owner M-cntx7v). The ST3215 idler turns free on the case, so this arm carries no lift: only the horn
                        arm drives the collar; the idler arm follows it on its own joint (no bar can join the two arms round the
                        case inside the torso outline; see neck_core.bom.yaml).
  neck_push_link        U fork: a wide eye on the crank pin between the head U's cheeks, a fork round the lifter's tongue
                        with the lifter pin pressed through it.
  neck_head_u           U: two cheeks on the cross pin outside the column (pin pressed in both cheeks, running in the
                        column) and on the crank pin (pressed), joined by a top bar; the cheeks' front faces are one flat
                        plane (HEAD_U_FRONT_Y) where the head carrier will bolt (its seat is the next step).
  neck_yaw_mount        U on the yaw servo: top arm on the case's horn-side face (2 x M2), bottom arm under its idler-side
                        face (2 x M2), the bar at the case's +x end, a rear flange on the chassis pad (2 x M3 into brass
                        heat-set inserts the torso builder presses into the pad from neck_anchor.json).
  neck_pitch_mount      U on the pitch servo: horn-side arm on the case's +y face (2 x M2), idler-side strip on its -y face
                        (no screw, option C1: the case's -y stop), the bar between the two servos; the
                        horn-side arm runs on over the chassis pad (2 x M3 into its inserts).

Gaps: seated faces SEAT per side, bodies that move against each other RUN or more, pin-joint side faces THRUST. Every
clamped printed hole holds a pressed 304 tube of the body's hardware set (robot/body/standard-hardware/hardware_set.py tube:
M2 3.5 / 2.1, M3 4.5 / 3.1, lengths 2 / 3 / 4 / 6 / 8; T-nbjes7), its clamped end flush on the mating face; a span one ISO 7092
M3 washer longer than the tube carries that washer on the tube's end. Horizontal holes in the print are teardrops toward the
part's print-up. Measurements only; nothing here accepts or rejects."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "robot/body", ROOT / "robot/body/bom", ROOT / "robot/body/fastening", ROOT / "robot/body/motor-refit",
           ROOT / "robot/body/standard-hardware"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from design_kit import connector as K  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): set tubes, the ISO 7092 M3 washer

ART = ROOT / "artifacts/robot/body/neck-head/core"
PARTS = ART / "parts"
DEFINITION = "neck-core"

# ---------------------------------------------------------------------------------------------- gaps and rounds
SEAT = 0.1             # seated faces (arm on horn / idler / case face), per side (kit)
CLAMP = 0.02           # screw-clamped printed faces that carry the clamp themselves (case pads, the head carrier's seat): fit class
                       # seated [0, 0.02] (checks/data/fit_classes.json); 0.1 read as a clamp-stack gap in the screws check
RUN = 1.5              # separate bodies moving against each other (kit 1.5-2)
THRUST = 0.3           # side faces of a pin joint (the pin locates them; a thrust face, not a sweep)
SLIDE = 0.2            # the lifter's keyed bore on the column, per side
STATIC = 0.3           # static neighbours (chassis, other carriers)
R_CVX, R_CCV = 0.4, 0.75   # 3D edge rounds (kit: r_outer ~0.4 touch, r_inner ~0.75 stress)
R_SEAM = 0.6           # concave seam rounds of a union (fuse_round; 0.75 failed on a boss's circle under a 2.6 mm arm)

# ---------------------------------------------------------------------------------------------- pins (steel dowels)
PIN_D = 3.0
PIN_PRESS_R = 1.5      # printed bore of a pressed dowel: nominal (the interference comes from the printer's hole offset)
PIN_RUN_R = 1.6        # printed bore a dowel turns in (0.1 per side)
PRESS_TIP_R = 4.1      # pocket over a sleeve's head end: the heated press tip (press_tools.json tool_tip_dia_mm 8) + 0.1
IDLER_HEAD_POCKET_R = 3.1   # the idler arm's head pockets: ISO 7380-1 M3 dk 5.7 + 0.25 per side
TEAR_TOP = 0.35        # flat teardrop roof this far over a horizontal bore's circle (hip_yaw_screws SLEEVE_TEAR_TOP; 0.2 left 0.11-0.22 mm
                       # edges where the M2 sleeves' roofs meet their end faces)

# ---------------------------------------------------------------------------------------------- post / lifter / collar
HUB_R = 11.5           # post hub on the yaw horn: bolt circle 7 + sleeve 2.25 + 2.25 wall (kit 2.75: the collar lip above)
HORN_POCKET_R = 3.25   # pocket round the horn's centre screw head (ISO 7380-1 M3 dk 5.7 + 0.4, hip_yaw_screws HUB_POCKET_R)
HORN_POCKET_H = 1.9    # its depth from the horn face (head 1.65 + 0.25: 1.27 mm of floor under the press-tip pockets)
NUB_POCKET_R = 3.45    # idler-side pocket round the case's static centre nub (r 3.0, 0.55 proud of the idler face): 0.45 radial gap, the
                       # widest that leaves 1.3 mm (2 lines) to the 4.5 set tube bores on the idler's r 7 bolt circle (3.7 with the
                       # 4.0 shop sleeves; hardware set, T-nbjes7)
NUB_CLEAR = 1.5        # the pocket's floor this far beyond the nub's top (owner M-cntx7v: 1.5 mm to the pitch case)
HUB_SLEEVE_OD = 4.5    # M3 set tubes of the post's and the arms' hubs (4.5 x 3.1 x 3; were shop 4.0 x 3.1): 1.25 mm walls to the r 10.5
                       # arm hub edge
POST_STACK = 3.0       # post hub: ISO 7380-1 M3x6 on 3 mm set tubes (6 - 0.5 - 2.5); the hub's top 1.1 over the centre pocket's ceiling (on 2.0
                       # the pocket's rim stood 0.75 from the column's root; the heads now stand 2.0 under the lifter at its lowest lift)
BED_CHAMFER = 0.5      # 45 deg chamfer on bore entries in the bed face (elephant foot on mating walls)
POST_HALF = 3.8        # square column half width: the horn screw heads (r 7, dk 5.7) clear its faces by 0.35
POST_CORNER_R = 0.6
LIFTER_SLEEVE_HALF = 5.5   # the lifter's keyed sleeve (square) half width above the bearing
LIFTER_SLEEVE_TOP = 405.6  # its top at neutral: + max lift stays 1.5 under the cross pin's bore in the column
SHOULDER_R, SHOULDER_H = 9.5, 1.2   # lifter shoulder over the inner race (61803 inner ring OD ~19.3)
TONGUE_HALF = 1.5      # the lifter's tongue (x) round the lifter pin
TONGUE_BOSS_R = 3.0
# inner-race clip (owner M-62tf9m): a printed horseshoe snapped into a groove under the inner race, on the lifter's land ring
CLIP_T = 1.0           # clip thickness; its top is the inner race's bottom face
GROOVE_W = 1.05        # groove width (CLIP_T + 0.05): at the lowest lift its root ring stays 1.5 over the post's horn screw heads
GROOVE_R = 7.4         # groove root radius (seat 8.5): the clip bears on the land ring from r 7.45 to 8.45 (as a DIN 471 ring on its groove's
                       # wall; round 1's 7.9 root on lands to r 10.5 left the 61803 no way onto its seat from below)
CLIP_RELIEF = 0.15     # the lifter's groove ceiling over the clip's top: the inner race alone presses the clip onto the land ring (the clip's
                       # FEM support on the ring and load under the race no longer share its inner top edge)
CLIP_R_IN, CLIP_R_OUT = 7.45, 9.5   # clip ring: 0.05 round the groove root, out to the inner ring's shoulder (OD ~19.3)
CLIP_OPEN = 14.0       # chord of the horseshoe's opening: it snaps over the 14.8 mm groove root (0.4 mm per tip)
CLIP_OPEN_DIR = (1.0, -1.0)   # opening toward the front-right diagonal (lifter frame)
CLIP_BED_R = 0.3       # round of the clip's bed face edges (it lies on the lifter's land ring: elephant foot)
LAND_T = 1.0           # the land ring under the groove
LAND_R = (6.3, 8.45)   # the land ring under the groove stays inside the 61803's bore (r 8.5): the race is pressed on from below past it
KEY_BED_CHAMFER = 0.3  # 45 deg chamfer on the key bore's bed edge
LAND_BED_R = 0.2       # the land ring's bed outline (elephant foot on the key bore; the chamfer_min the check reads)
TONGUE_UNDER = 0.4     # the tongue's top this far under the keyed sleeve's (flush, the two tops met at a mixed corner no round takes;
                       # lowered 1 mm it took material off its root: FEM 6.84 against 6.89)
COLLAR_R_OUT = 15.5
COLLAR_LIP_R = 12.3    # the collar's bottom lip (and the cap) over the outer race's faces (outer ring 11.85 .. 13)
COLLAR_LIP_H = 1.3
# outer-race cap (owner M-62tf9m): a C sector over the outer race behind the push link's swept sector, 2 x M2 into captive nuts
CAP_T = 2.0            # cap thickness (set tube 3.5 x 2.1 x 2)
CAP_R_IN = 12.3        # over the outer race's top face (outer ring 11.85 .. 13)
CAP_PHI = 66.0         # the cap spans +-66 deg about +y, its ends inside the ears (the push link, on the lifter, |x| 6.7 at y -5, sweeps +-94 deg about -y at
                       # yaw +-60 and comes within 1.5 of z 404 only there
CAP_SCREW_R = 17.3     # cap screws (and the collar's captive nuts) on r 17.3 (nut slot 1.8 off the bearing bore) at +-60 deg about +y
CAP_SCREW_PHI = 60.0
EAR_R = 5.4            # ear round each cap screw: the sleeve's press counter face (a 10 mm disc) flat on the ear, cap and collar
CAP_SLEEVE_OD = 3.5        # the set's M2 tube (were shop 3.0 x 2.1)
COLLAR_EAR_SLEEVE = 2.0    # set tube in the collar ear from its top face to the nut (3.5 x 2.1 x 2; the shop 2.5 put the nut 0.5 lower)
NUT_AF, NUT_T = 4.0, 1.6   # ISO 4032 M2
NUT_CLEAR = 0.15           # nut slot clearance per side
PRONG_X = (-12.9, -5.0)  # collar prongs (x); the slot runs over the arm pin's x drift + PIN_RUN_R
PRONG_HORN_Y = (22.8, 25.4)  # horn-side prong: 1.5 off the pitch case (y 21.3), THRUST to the arm (25.7)
PRONG_IDLER_T = 2.5    # idler-side prong thickness, THRUST from the idler arm
PRONG_WALL = 2.0       # prong material under the slot
PRONG_SIDE_WALL = 1.3  # idler prong: wall each side of its slot (x)
WEB_OUT = 1.0          # a prong's web from the ring runs this far past the prong's sides and outer face (the prong hangs from its underside)
ARM_T = 4.7            # horn arm: tube 3 (M3x6) over the 1.95 deep pocket of the horn's centre screw head, head 1.65 in its pocket
ARM_T_IDLER = 4.7      # the idler arm's heads (stack 3.0 + head 1.65) stay 0.15 under its face
IDLER_STACK = 3.0      # idler arm: M3x6 on a 3 mm tube engages the idler's whole 2.2 mm tapped-through holes, its full-diameter shank 0.3 past
                       # the back face (the point comes within 0.55 of the case); the head pockets' floor-to-wall round stays 1.39 from the nub pocket's (2.5: M3x5 engaged
                       # 2.0 of 2.2 and left 0.99 there, where the pockets overlap in plan: r 7 bolt circle, pockets r 3.1 and r 3.7)
ARM_HUB_R = 10.5       # 7 + 2.25 + 1.25 (2 lines): the torso shells' neck opening sits 0.13 over the concept arm's hub
ARM_TIP_R = 4.8         # horn arm tip boss round the pressed pin (4.5 read p99 ratio 1.69-1.71 at the prong side push; 4.8 deepens the beam)
ARM_LOBES = {"horn": ("left", "bottom"), "idler": ("left", "bottom")}   # hub sleeves with a lobe (the torso shells' neck opening over the
                       # top ones leaves no room: r 9.75 .. 10 clear by 1 mm over the sweep; the pitch mount's H plate steps down under the horn
                       # arm's bottom lobe, PITCH_H_NOTCH)
ARM_SKIP = ("top",)    # hub holes left empty (T-ehaxks round 3): the top sleeve's 10 mm press counter disc ran past the r 10.5 hub (85 %
                       # support) and a lobe there needs the torso shells cut along both halves' slide paths (their top wall stood in
                       # the lobe from y 14 to the arm (back) and from the arm to y -2.6 (front)); 3 x M3x6 left / right / bottom read the
                       # FEM 1.88 (horn) / 3.04 (idler) against 1.85 / 3.01 with 4
ARM_LOBE_R = 5.6       # lobe round such a sleeve: its press-tip pocket r 4.1 + 1.3 (2 lines) + 0.2; the 10 mm counter disc inside
ARM_LOBE_R_IN = 2.0    # the lobe's concave corners on the hub (2D)
IDLER_BEAM_R = 7.6     # the idler arm's beam leaves its r 10.5 hub as the hull of an r 7.6 circle and its tip boss (r 3.4, 1.9 mm
IDLER_TIP_R = 3.4      # round the pressed pin): its lower edge stays 1.5 over the front power carrier's ledge (z 367.5) at the lowest
                       # lift (the r 10.5 / 4.5 hull came within 0.26 mm)
LINK_HALF = 6.7        # push link's x half width (between the head U's cheeks, THRUST each side)
LINK_EYE_R = 3.0
FORK_SLOT_HALF = 1.8   # the link's fork slot round the lifter tongue (THRUST)
FORK_SLOT_R = 3.5      # slot radius round the lifter pin (tongue boss + 0.5)
HEAD_U_X = (7.0, 10.5)     # head U cheeks (|x|): RUN outside the lifter's keyed sleeve, THRUST outside the link
HEAD_U_PIN_R = 4.5         # cheek boss round the cross pin and the crank pin
HEAD_U_BAR_Z = (419.3, 421.8)  # top bar: RUN over the column's top (r 3.8 about the cross pin), 1.5 under the ROCK4D
HEAD_U_FRONT_Y = -10.0     # the cheeks' flat front face: the head carrier's seat (its pads SEAT in front of it)
HEAD_U_BACK_Y = 8.3        # the top bar's rear face (the fan bridge plate starts at y 8.6)
# The head carrier's seat (head_unit.py): a lug on each cheek's outer face, flush with the front face, holding a pressed 304 tube
# (set 4.5 x 3.1 x 3) for an ISO 7380-1 M3 from behind into the carrier pad's brass M3 x 4 insert. The lug ends 3.0 behind the
# front face (y -7.0), 0.5 in front of the crank pin's bore (y -6.5), so the pin still presses in along x; its top is the bar's top.
SEAT_X = 13.4              # |x| of the seat screws: the head (dk 5.7) clears the cheek's outer face (10.5) by 0.05 (T-ehaxks round 4; at
                           # 13.0 the heads stood 0.35 into the cheeks, 1.4 mm3 each; a relief in the cheek left 0.55 mm over the crank
                           # pin's bore, and 13.7 put the carrier's seat discs into the compute columns' base rounds)
SEAT_Z = 417.8             # the lug's top on the bar's top (421.8) with SEAT_LUG_R
SEAT_LUG_R = 4.0           # sleeve 2.25 + 1.75 wall (the head carrier's seat discs, head_unit.py)
HEAD_U_LUG_R = 5.6         # the lug's radius round the seat sleeve (its outer side runs straight up to the bed)
BED_CORNER_R = 1.2         # verticals standing on a bed face: over its edges' R_CVX, so its plan corners read round (bed check)
SEAT_SLEEVE = tuple(HS.tube("M3", 3.0)[k] for k in ("od", "id", "length"))   # set M3 tube 4.5 x 3.1 x 3 (od, id, length): the lug's
                                                                              # depth along y

# ---------------------------------------------------------------------------------------------- mounts
ANCHOR = json.loads((HERE / "neck_anchor.json").read_text())   # the chassis pad the torso builder fuses on (one source)
PAD_FACE_Y = float(ANCHOR["face_y_mm"])   # its rear face: the mounts' rear plates sit SEAT behind it
REAR_PLATE_T = 3.0     # the rear plates (pitch arm H, yaw flange) on the pad
ANCHOR_BOSS_RISE = 0.5 # a boss round each mount's two anchor screws stands this far proud of its plate's rear face (y 26.7), where the
                       # heads seat: pad face -> head 3.5, so the M3x8 engages the M3 x 4 insert's full length (4.0) with its tip in the
                       # pad's 0.6 mm tip bore (0.1 mm nominal tip clearance). Hardware set (T-nbjes7): a 3 mm set tube from the pad face
                       # to y 26.7 and an ISO 7092 M3 washer (0.5) on it in a pocket of the boss (was a shop 3.5 sleeve flush with the
                       # boss face); the 6.0 mm press tip fits the pocket.
ANCHOR_BOSS_R_POCKET = {"neck_pitch_mount": 4.4, "neck_yaw_mount": 4.0}
                       # its corner radius round each bore: the washers' pocket (WASHER_POCKET_R 3.1) + a rim of two lines of the part's
                       # nozzle (pitch mount 0.6 mm nozzle: 1.3, at 0.9 the walls check read 0.92 under 2 lines; yaw mount 0.4 mm
                       # nozzle: 0.9, and 4.4 would bring the boss to 0.1 mm of the flange's -x end). 3.6 for both before the hardware
                       # set's washer (tube 2.25 + 1.35 wall; at 3.5 the face's edge round read 1.175)
ANCHOR_BOSS_UP = 1.0   # it runs on this far along the print's up: two lines over the bores' teardrop roofs (0.83 without)
MOUNT_PAD_R = 3.25     # boss round an M2 case screw on a mount plate (tube 1.75 + 1.5 wall; the case's middle band ~3.5 off)
PITCH_H_X = (-40.1, 5.5)   # horn-side arm of the pitch mount (x), over the case (and 1.1 mm past its bosses) on to the pad; its -x end
                           # STATIC off the spine chassis' L cheek's inboard face (x -40.4): at -41.5 it stood 1.1 over the cheek, under the
                           # cheek's back step (y 23.4 below z 366.3) when seated but through the cheek above it on the way down (29.8 mm3,
                           # first contact 43.9 mm up, torso:neck-pitch-servo; T-ehaxks round 5)
PITCH_H_Z = (343.5, 366.0) # it stays RUN under the pitch arm's hub (367.5) and over the pad's root chamfer (343)
PITCH_H_END_R = 0.8        # the H plate's -x end, front vertical edge (see pitch_mount)
PITCH_HORN_SLEEVE_L = 4.0  # the horn-side case tubes' set length (3.5 x 2.1 x 4, from the case face's seat): the H plate's rear face
PITCH_BOSS_RISE = 1.0      # the horn-side bosses run 1 mm up (stadium): two lines over their sleeves' teardrop roofs (1.10 as circles; the
                           # case's raised +y band 3.5 off the holes in x leaves no room for a wider circle)
PITCH_H_NOTCH_R = 14.1     # under the horn arm's bottom lobe (r 12.6 about the output, swept -18 .. +11 deg) the H plate's top is cut
                           # by an arc about the output RUN outside it (to z 363.9 under the output; a 20 mm wide rectangular step to
                           # 363.9 read the FEM worst p99 2.25 against 2.26)
PITCH_I_X = (-39.3, -11.1)  # idler strip: its -x end 0.5 inside the spine chassis' rib at x -39.8 (y -12.6 .. -9.7, z 368 .. 380), which
                            # the unit passes on its way down into the pocket (at -41.5 it ran 12.8 mm3 into it 29 mm up)
PITCH_I_Z = (342.3, 348.25) # idler strip: over the front carrier's tab (342.0), 0.12 under the case's idler-side band (z 348.37)
IDLER_SLEEVE_OD = 3.5      # the case's idler-side holes sit 2.95 off its band: the set's 3.5 M2 tube leaves 0.9 of wall to the bottom arm's -x
                           # face (1.15 with the shop 3.0 sleeve)
PITCH_I_Y0 = -12.6         # its front face: STATIC behind the front power carrier (y -12.9)
PITCH_BAR_X = (-12.9, -11.1)  # the bar between the cases: STATIC to the pitch case, RUN to the yaw idler (x -9.6)
PITCH_BAR_Z = (342.3, 361.5)  # under the power supervisor's H4 nut (362.0): the strip's post; the bar 1 mm lower, its end inside the post
PITCH_BED_Z = 342.3        # the U's bed: H plate, bar and strip all start here (over the front carrier's tab 342.0, 0.7 over the
                           # chassis deck under the H plate 341.6): the part stands on all three members (its centre of mass inside)
PITCH_BAR_STEP = 1.5       # the bar's top steps down 1 mm this far behind the strip (its end inside the post)
PITCH_POST_W = 3.3         # the strip's post round the bar's front end: this far past the bar's -x face (to 0.3 off the case's band: the
                           # strip's stiffness, its lower part over the bed 5.6 tall)
# The chassis pad's foot on the cap (z 342.0) is rounded 1.25 all round by the torso builder (spine_chassis.py PAD_FOOT_R); the pitch
# mount's members over it stand clear of that round instead of the chassis cut clipping it (a cut through it left free sharp edges,
# 1.74 mm at x 5.8, that OCC would not all round: T-ehaxks round 5). In the round's section a bed corner of radius R standing a off
# the pad's face and b over the cap keeps 1.25 - R - |(1.25 - a - R, 1.25 - b - R)| off it.
PAD_FOOT_R = 1.25          # the torso builder's PAD_FOOT_R (spine_chassis.py)
PAD_FOOT_Z = 342.0         # the cap the pad stands on (its foot round's base)
PITCH_PAD_BED_R = 0.9      # the H plate's bed edge along the pad's rear face (a 0.1, b 0.3): 0.095 off the round (0.95, its most at
                           # 0.10, OCC refused at the plate's +x bed corner; 0.3 met the round)
PITCH_BAR_BED_R = 0.5      # the bar's +x bed edge beside the pad's -x end (a 0.3, b 0.3): 0.11 off the round
PITCH_BED_R = 0.3          # the U's other bed edges (as before round 5)
PRESS_SEAM_R = 0.3         # seam round of a boss whose foot is a sleeve's press counter face (the floor round it stays flat)
POCKET_FLOOR_R = 0.5       # floor-to-wall round of the arms' head / press-tip pockets, built into the cutter
YAW_BAR_X = (35.4, 38.2)   # the yaw mount's bar: 0.2 inside the shoulder STS3250's screw heads (x 38.4)
YAW_TOP_SLEEVE = 4.0       # top arm: a 4 mm set tube from the rim face, its end flush with the arm's upper face (shells at z 389.3)
YAW_TOP_X0 = 24.0
YAW_BOT_X0 = 30.1          # bottom arm starts 0.15 past the case's idler-side band (servo x 4.45)
YAW_BOT_Z0 = 347.61        # the bottom arm's underside, 0.11 over the chassis deck (347.5): flush with the end of its 3 mm set tube (case
                           # face 350.61 - 3.0; hardware set, T-nbjes7: the shop 2.0 sleeve and its M2x5 had the head in a pocket 1.0
                           # inside the arm; M2 x 5 is not in the set, the M2x6 on the 3 mm tube engages the same 2.3 of the case's 2.8 hole)
YAW_BOT_TUBE = 3.0         # the bottom case screw's set tube: case face -> the arm's underside, the head under the arm
YAW_BOT_FRONT = 6.25       # the bottom arm runs this far in front of the front sleeve (its 10 mm press counter disc on the arm, two lines
                           # in front of its pocket's run-out; nothing stands in front of the case's foot there)
YAW_BOSS_RISE = 1.0        # the top arm's bosses run 1 mm on toward -x (the print's up) as stadiums: two lines past their sleeves' teardrop
                           # roofs (1.11 as circles)
YAW_BAND_Y = (-4.0, 14.0)  # the yaw case's idler-side band (its underside 348.7, x < 29.6) between the bottom holes' rows (y -5.25 / 15.25)
YAW_LOBE_X0 = 27.2         # the bottom arm's lobes beside the band reach x 27.2 (the sleeves' counter discs to x 27.6, round 0.4)
YAW_LOBE_R_IN = 0.3        # their concave corners (2D), clear of the band by STATIC (0.5 left the front boss wall 1.16)
YAW_TOP_FRONT = 7.5        # the top arm's (and the bar's) front this far in front of its front screw: the sleeve's press counter face (a
                           # 10 mm disc on the boss's foot and the arm's underside) stays on the arm, and the bottom arm's front (YAW_BOT_FRONT)
                           # ends 1.25 inside the bar's front face (0.05 past it, their seam would not round); the torso front shell stands
                           # 2.2 over it
YAW_FLANGE_X0 = 19.0
YAW_FLANGE_OVER = 1.3      # the flange stands this far over the top arm's face (the L's end lies inside its front face: a closed box
                           # with the bar, 3.8 mm at the 40 % yaw stall as an L)
ANCHOR_SITES = [tuple(map(float, q)) for q in ANCHOR["sites_xz_mm"]]   # (x, z) of the pad's M3 inserts: 2 pitch, 2 yaw mount
YAW_IDLER_CLEAR_R = 9.6 + RUN    # cylinder about the yaw axis the chassis keeps clear of the yaw idler disc

PRINT_UP = {"neck_post": (0, 0, 1), "neck_lifter": (0, 0, 1), "neck_collar_lift": (0, 0, -1), "neck_lifter_clip": (0, 0, 1),
            "neck_collar_cap": (0, 0, 1),
            "neck_pitch_arm_horn": (0, 1, 0), "neck_pitch_arm_idler": (0, -1, 0), "neck_push_link": (1, 0, 0),
            "neck_head_u": (0, 0, -1), "neck_yaw_mount": (-1, 0, 0), "neck_pitch_mount": (0, 0, 1)}


# ---------------------------------------------------------------------------------------------- 2D / 3D helpers
def _b():
    import build123d as bd
    return bd


def circle(u, v, r):
    bd = _b()
    return (bd.Pos(u, v) * bd.Circle(r)).faces()[0]


def rect(u0, u1, v0, v1):
    bd = _b()
    return (bd.Pos(0.5 * (u0 + u1), 0.5 * (v0 + v1)) * bd.Rectangle(abs(u1 - u0), abs(v1 - v0))).faces()[0]


def poly(*pts):
    bd = _b()
    return bd.Polygon(*pts, align=None).faces()[0]


def union2d(*fs):
    """One face: the union of planar faces in the sketch plane (BuildSketch fuses and merges them)."""
    bd = _b()
    with bd.BuildSketch() as sk:
        for f in fs:
            bd.add(f)
    faces = sk.sketch.faces()
    if len(faces) != 1:
        raise ValueError(f"union2d: {len(faces)} faces (pieces do not touch)")
    return faces[0]


def hull2(c1, r1, c2, r2):
    """The convex hull of two circles (a stadium, radii may differ): a face."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = c2 - c1; L = float(np.linalg.norm(d)); u = d / L; n = np.array([-u[1], u[0]])
    ph = math.acos((r1 - r2) / L)
    pts = []
    for s in (1, -1):
        w = u * math.cos(ph) + s * n * math.sin(ph)
        pts.append((tuple(c1 + r1 * w), tuple(c2 + r2 * w)))
    quad = poly(pts[0][0], pts[0][1], pts[1][1], pts[1][0])
    return union2d(circle(*c1, r1), circle(*c2, r2), quad)


def ext_x(f, x0, x1):
    return K._common().extrude_xy_to_x(f, x0, x1)


def ext_y(f, y0, y1):
    return K.extrude_y(f, y0, y1)


def ext_z(f, z0, z1):
    return K.extrude_z(f, z0, z1)


def fuse(a, *bs):
    return K.unify(K.largest(K.boolean("fuse", a, list(bs))))


def cut(a, *bs):
    return K.largest(K.boolean("cut", a, list(bs)))


def box(x0, x1, y0, y1, z0, z1):
    return K.box(x0, x1, y0, y1, z0, z1)


def bore(p0, p1, r, up, top=TEAR_TOP, over=1.0):
    """A bore of radius r from p0 to p1 (+ `over` past both ends): round when it runs along the print's up, else a flat-topped
    teardrop whose roof points to `up` (r + top from the axis)."""
    bd = _b()
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a); a, b = a - over * d, b + over * d
    up = np.asarray(up, float)
    if abs(float(up @ d)) > 0.7:
        return K.cyl(a, b, r)
    u = up - (up @ d) * d; u /= np.linalg.norm(u)
    f = K.teardrop(0.0, 0.0, r, up=(0.0, 1.0), top=r + top, tip_r=0.0)
    pl = bd.Plane(origin=tuple(map(float, a)), x_dir=tuple(map(float, np.cross(u, d))), z_dir=tuple(map(float, d)))
    return K.extrude_z(f, 0.0, float(np.linalg.norm(b - a))).moved(pl.location)


def slot_x(xa, xb, z, y0, y1, r, up):
    """A slot along x (centres xa .. xb at height z) through y0 .. y1, radius r, its roof a flat teardrop toward up (+-z)."""
    s = up[2]
    pts = [(xa, z), (xb, z)]
    a = bore((xa, y0, z), (xa, y1, z), r, up, over=0.5)
    b = bore((xb, y0, z), (xb, y1, z), r, up, over=0.5)
    h = r + TEAR_TOP
    mid = box(xa, xb, y0 - 0.5, y1 + 0.5, z - r if s > 0 else z - h, z + h if s > 0 else z + r)
    return fuse(a, b, mid)


def bed_chamfer(p, into, r, c=BED_CHAMFER):
    """Cutter of a 45 deg chamfer c on a round bore's entry (radius r) in the bed face at p; `into` points into the part."""
    return K.revolved(np.asarray(p, float), into, [(0.0, -1.0), (r + c + 1.0, -1.0), (r, c), (0.0, c)])


def sector(cx, cy, r0, r1, phi0, phi1, n=24):
    """Annular sector face in (x, y) about (cx, cy) from r0 to r1, angles phi (deg) measured from +y toward +x."""
    ph = np.radians(np.linspace(phi0, phi1, n))
    outer = [(cx + r1 * math.sin(p), cy + r1 * math.cos(p)) for p in ph]
    inner = [(cx + r0 * math.sin(p), cy + r0 * math.cos(p)) for p in ph[::-1]]
    import build123d as bd
    w0 = bd.Wire([bd.ThreePointArc(bd.Vector(*outer[0], 0), bd.Vector(*outer[n // 2], 0), bd.Vector(*outer[-1], 0)),
                  bd.Line(bd.Vector(*outer[-1], 0), bd.Vector(*inner[0], 0)),
                  bd.ThreePointArc(bd.Vector(*inner[0], 0), bd.Vector(*inner[n // 2], 0), bd.Vector(*inner[-1], 0)),
                  bd.Line(bd.Vector(*inner[-1], 0), bd.Vector(*outer[0], 0))])
    return bd.Face(w0)


def near_sleeves(sleeves, tol=0.2, ends=1.0):
    """where(p) for round_all: True on the bore of a pressed sleeve (its radius within tol, along it +- ends)."""
    rows = []
    for a, b, od, _ in sleeves:
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a)); rows.append((a, (b - a) / L, L, od / 2))

    def f(p):
        p = np.asarray(p, float)
        for a, d, L, r in rows:
            t = float((p - a) @ d)
            if -ends <= t <= L + ends and abs(float(np.linalg.norm(p - a - t * d)) - r) < tol:
                return True
        return False
    return f


def round_lines(sol, r, lines, what, axis=2):
    """Pre-pass: the edges running along `axis` whose midpoints lie on one of `lines` [(u, v)] (the other two coordinates, in
    order) rounded r: plan corners of a bed outline, which a 0.4 round leaves reading as square."""
    o = [i for i in range(3) if i != axis]

    def where(p):
        return any(abs(p[o[0]] - u) < 0.05 and abs(p[o[1]] - v) < 0.05 for u, v in lines)
    out, _ = round_all(sol, r, R_CCV, where=where, what=f"{what} (plan corners r {r})", chamfer=None)
    return out


def finish(sol, what, sleeves=(), up=None, bed=None, keep=None, r_ccv=R_CCV, bed_band=0.6):
    """The edges the cuts left sharp (pocket rims, slot walls on a hub, bore entries) rounded like the rest, except a pressed sleeve's
    bore, the bed face's edges (the first layers; bed-face bore entries are chamfered) and `keep(p)`."""
    on_sl = near_sleeves(sleeves)
    u = None if up is None else np.asarray(up, float)

    def where(p):
        if on_sl(p) or (keep is not None and keep(p)):
            return False
        if u is not None and bed is not None and float(np.asarray(p, float) @ u) - bed < bed_band:
            return False
        return True
    out, _ = round_all(sol, R_CVX, r_ccv, where=where, what=f"{what} (after cuts)")
    return out


# ---------------------------------------------------------------------------------------------- edge rounding
def _fork_ok(fn):
    """Run fn() in a forked child first (an OCC fillet can crash the process); True when it came back clean."""
    sys.stdout.flush(); sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        try:
            ok = fn() is not None
        except Exception:
            ok = False
        os._exit(0 if ok else 1)
    _, st = os.waitpid(pid, 0)
    return os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0


def round_all(sol, r_cvx=R_CVX, r_ccv=R_CCV, where=None, what="part", chamfer=0.3):
    """Every sharp edge (kit sharp_edges: faces meeting at more than 20 deg) filleted, convex r_cvx / concave r_ccv: all in one
    OCC call when it builds, else the largest set found greedily; the rest is retried at half and a quarter of the radius. A
    fillet counts only when OCC returns a valid solid whose volume moves less than 2 % (OCC can return a 'valid' solid with a
    nonsense volume). What no fillet takes gets a 45 deg chamfer (`chamfer`, then half of it; 0 / None: none). Returns (solid, edges
    left sharp)."""
    cur = sol
    v0 = abs(sol.volume)

    def make(items):
        sh = K.fillet_edges(cur, items)
        if sh is None or not sh.is_valid or abs(sh.volume - cur.volume) > 0.02 * v0 or len(sh.solids()) != 1:
            return None
        return sh
    for scale in (1.0, 0.5, 0.25, 0.12):
        es = K.sharp_edges(cur, where=where)
        if not es:
            break
        items = [(e, (r_cvx if cv else r_ccv) * scale) for e, cv in es]
        if _fork_ok(lambda: make(items)):
            nxt = make(items)
            if nxt is not None:
                cur = nxt
                continue
        keep = []
        for k in range(0, len(items), 8):
            chunk = items[k:k + 8]
            if _fork_ok(lambda: make(keep + chunk)):
                keep += chunk
                continue
            for it in chunk:
                if _fork_ok(lambda: make(keep + [it])):
                    keep.append(it)
        if keep:
            nxt = make(keep)
            cur = nxt if nxt is not None else cur
        print(f"{what}: rounds x{scale}: {len(keep)} of {len(items)} edges", flush=True)
    left = K.sharp_edges(cur, where=where)
    if left and chamfer:                 # what no fillet takes (edges meeting at a mixed convex / concave vertex): a 45 deg chamfer,
        def make_c(items):               # which the edges check reads as a bevel, not as a sharp edge
            sh = _chamfer_edges(cur, items)
            if sh is None or not sh.is_valid or abs(sh.volume - cur.volume) > 0.02 * v0 or len(sh.solids()) != 1:
                return None
            return sh
        for d in (chamfer, 0.5 * chamfer):
            es = K.sharp_edges(cur, where=where)
            if not es:
                break
            keep = []
            for e, _ in es:
                if _fork_ok(lambda: make_c(keep + [(e, d)])):
                    keep.append((e, d))
            if keep:
                nxt = make_c(keep)
                cur = nxt if nxt is not None else cur
            print(f"{what}: chamfers {d:g}: {len(keep)} of {len(es)} edges", flush=True)
        left = K.sharp_edges(cur, where=where)
    print(f"{what}: {len(left)} sharp edges left, volume {sol.volume:.1f} -> {cur.volume:.1f} mm3", flush=True)
    return cur, left


# Rounding by construction (design kit section 3; head_unit.build_carrier): a part from a few prisms, each a 2D-rounded outline
# extruded normal to the face it joins, its free cap edges rounded before the union; each union rounds only its new seam (one OCC
# call). Edges on a `keep` plane (the bed's first layers, a mating face) stay sharp.
def _cap_edges(sol, axis, vals, keep=None):
    """Edges of sol lying in one of the planes (coordinate `axis`) = vals, except those whose midpoint p has keep(p)."""
    out = []
    for e in sol.edges():
        c = e.center().to_tuple()
        if any(abs(c[axis] - v) < 1e-4 and e.bounding_box().size.to_tuple()[axis] < 1e-4 for v in vals):
            if keep is None or not keep(np.asarray(c, float)):
                out.append(e)
    return out


def prism(face, axis, a0, a1, r0=R_CVX, r1=R_CVX, keep=None, what="piece", chamfer0=None):
    """A 2D-rounded outline (sketched in the two other coordinates, in order) extruded along `axis` (0 x, 1 y, 2 z) over a0 .. a1, its
    cap edges at a0 / a1 rounded r0 / r1 (None: left sharp, e.g. a cap buried in the piece it joins) except where keep(p); chamfer0:
    a 45 deg chamfer on the a0 cap instead (a bed face on a mating part: elephant foot)."""
    sol = (ext_x, ext_y, ext_z)[axis](face, a0, a1)
    for a, r, ch in ((a0, r0, chamfer0), (a1, r1, None)):
        if ch:
            es = _cap_edges(sol, axis, [a], keep)
            out = _chamfer_edges(sol, [(e.wrapped, ch) for e in es])
            if out is None:
                raise RuntimeError(f"{what}: chamfering {len(es)} cap edges at {'xyz'[axis]} {a:g} by {ch} failed")
            sol = out
        elif r:
            es = _cap_edges(sol, axis, [a], keep)
            out = K.fillet_edges(sol, [(e.wrapped, r(np.asarray(e.center().to_tuple())) if callable(r) else r) for e in es])
            if out is None:
                raise RuntimeError(f"{what}: rounding {len(es)} cap edges at {'xyz'[axis]} {a:g} by {r} failed")
            sol = out
    return sol


def _junction(sol, parts, tol=1e-3):
    """Sharp edges of sol lying on the boundary of every one of `parts`: a union's seam."""
    from build123d import Vertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    out = []
    for e, cv in K.sharp_edges(sol):
        v = Vertex(*map(float, K.edge_mid(e)))
        if all(BRepExtrema_DistShapeShape(v.wrapped, p.wrapped).Value() < tol for p in parts):
            out.append((e, cv))
    return out


def fuse_round(a, b, what, r=R_SEAM, keep=None):
    """a + b with its new seam's sharp edges rounded r (concave) / R_CVX (convex) in one OCC call, except where keep(p); raises when
    OCC cannot build it (the construction changes then; the part is never left sharp)."""
    u = fuse(a, b)
    es = [(e, cv) for e, cv in _junction(u, [a, b]) if keep is None or not keep(K.edge_mid(e))]
    if not es:
        return u
    for rr in (r, 0.45, 0.3):              # the seam's radius, else smaller (a seam over another part's round)
        out = K.fillet_edges(u, [(e, min(R_CVX, rr) if cv else rr) for e, cv in es])
        if out is not None and len(out.solids()) == 1:
            if rr != r:
                print(f"{what}: seam rounded r {rr} (r {r} failed)", flush=True)
            return out
    raise RuntimeError(f"{what}: seam rounds on {len(es)} edges ({sum(cv for _, cv in es)} convex) failed")


def _chamfer_edges(sh, items):
    """One OCC chamfer call: items = [(edge, distance)] (equal distances, 45 deg). None when OCC cannot build it."""
    from build123d import Compound
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    mk = BRepFilletAPI_MakeChamfer(sh.wrapped)
    for e, d in items:
        mk.Add(float(d), e)
    mk.Build()
    if not mk.IsDone():
        return None
    out = K.largest(Compound(mk.Shape()))
    return out if out.is_valid else None


# ---------------------------------------------------------------------------------------------- hardware plans
def screw_plan(name, hole, stack, head="ISO 7380-1", owning_link="torso", depth=None, ref=None, terminal=None, group="", index=0):
    """Plan of one screw (screw_plan.screw_mesh / neck_parts._add_screw format): head on the clamped outer face `stack` out
    of the hole's opening along its axis; the shortest standard length reaching the reference engagement with the tip in the
    hole (screw_plan.choose_length)."""
    import screw_plan as SPL
    st = SPL.standards()
    thread = hole["thread"]
    h = st["head_types"][head][thread]
    pt = float(st["point_mm"])
    depth = float(hole["depth_mm"] if depth is None else depth)
    ref = float(hole["reference_engagement_mm"] if ref is None else ref)
    pick = SPL.choose_length(stack, depth, ref, [float(L) for L in h["lengths"]], pt)
    L = pick["length_mm"]
    nm = f"{name}_{thread}x{L:g}_{index}"
    return dict(name=nm, group=group, thread=thread, thread_label=thread, head_standard=head, head_dia_mm=h["dk"],
                head_height_mm=h["k"], countersunk=False, terminal_material=terminal or hole.get("terminal_material", "plastic"),
                opening=np.asarray(hole["opening"], float), axis_out=np.asarray(hole["axis_out"], float),
                stack_mm=round(float(stack), 3), hole_depth_mm=depth, reference_engagement_mm=ref, point_mm=pt,
                hole_id=f"{hole['hole_id']}:thread", owning_link=owning_link, head_gap_mm=0.0, **pick)


def set_tube(thread, span, od=None, recess=0.0):
    """The hardware set's tube (hardware_set.tube) for a span, which must leave exactly `recess` (the builder shapes the part so the
    span is a set length, or a set length plus one ISO 7092 M3 washer); od, when given, must be the set's for the thread."""
    s = HS.tube(thread, span)
    if od is not None and abs(float(od) - s["od"]) > 1e-6:
        raise ValueError(f"{thread} tube od {od} is not the hardware set's ({s['od']})")
    if abs(s["recess"] - recess) > 0.011:
        raise ValueError(f"{thread} span {span:.3f}: the set tube {s['length']:g} x {s['pieces']} leaves {s['recess']:.3f}, not {recess:g}")
    return s


WASHER_M3 = HS.load()["washers"]["sizes"]["M3"]          # ISO 7092 M3: 3.2 / 6.0 x 0.5
WASHER_POCKET_R = WASHER_M3["outer_dia_mm"] / 2 + 0.1   # its pocket in a printed face (the 6.0 press tip fits it too)


def sleeve_on(hole, stack, part, od=None, recess=0.0):
    """Set tube(s) on a screw's axis from the hole's seat (opening + seat offset) out to the head seat: (p_in, p_out, od, id)
    per piece; the head seat is the end of the last piece (+ `recess`, a washer's thickness, when one sits there)."""
    s = set_tube(hole["thread"], stack, od, recess)
    o, a = np.asarray(hole["opening"], float), np.asarray(hole["axis_out"], float)
    base = o + a * float(hole.get("seat_mm", 0.0))
    out = []
    for i in range(s["pieces"]):
        out.append((base + a * i * s["length"], base + a * (i + 1) * s["length"], s["od"], s["id"]))
    return s, out


# ---------------------------------------------------------------------------------------------- the parts
class Part:
    def __init__(self, name, solid, link, kind, sleeves=(), screws=(), envelope=(), notes="", nuts=(), washers=()):
        self.name, self.solid, self.link, self.kind = name, solid, link, kind
        self.sleeves, self.screws, self.envelope, self.notes = list(sleeves), list(screws), list(envelope), notes
        self.nuts = list(nuts)          # (name, centre, axis, across flats, thickness, flat normal) of ISO 4032 nuts
        self.washers = list(washers)    # (name, a, b) of ISO 7092 M3 washers: from face a to face b on the screw's axis


def horn_holes(geo, servo, member):
    return [h for h in geo["holes"][servo] if h["member"] == member and not h.get("centre")]


def post(geo):
    ax, ay, zh = geo["ax"], geo["ay"], geo["z_h"]
    up = PRINT_UP["neck_post"]
    holes = horn_holes(geo, "yaw", "horn")
    stack = POST_STACK                                       # ISO 7380-1 M3x6: 6 - 0.5 - 2.5 (the column covers the centre pocket)
    hub_top = zh + stack
    hub = ext_z(circle(ax, ay, HUB_R), zh + SEAT, hub_top)
    # the column: one x extrusion of its side outline (a rectangle up to the cross pin under a half circle about it), so its top
    # is a cylinder about the pin; the vertical corners are rounded with the rest below
    col = ext_x(union2d(rect(ay - POST_HALF, ay + POST_HALF, hub_top - 0.5, geo["pitch_z"]), circle(ay, geo["pitch_z"], POST_HALF)),
                ax - POST_HALF, ax + POST_HALF)
    body = fuse(hub, col)
    body, _ = round_all(body, R_CVX, 0.3, what="neck_post")      # root rounds stay 0.3: the heads stand 0.35 off the column
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(holes):
        o = np.asarray(h["opening"], float)
        s, sl = sleeve_on(h, stack, "neck_post", HUB_SLEEVE_OD)
        sleeves += sl
        cuts.append(K.cyl(o - [0, 0, 1], o + [0, 0, stack + 1], s["od"] / 2))
        cuts.append(bed_chamfer(o + [0, 0, SEAT], (0, 0, 1), s["od"] / 2))
        screws.append(screw_plan("neck_post_horn", h, stack, owning_link="neck_yaw", group="neck_post_horn", index=i))
    cuts.append(K.cyl((ax, ay, zh - 1), (ax, ay, zh + HORN_POCKET_H), HORN_POCKET_R))
    cuts.append(bore((ax - POST_HALF, ay, geo["pitch_z"]), (ax + POST_HALF, ay, geo["pitch_z"]), PIN_RUN_R, up))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_post", sleeves, up, zh + SEAT, r_ccv=0.3)
    return Part("neck_post", sol, "neck_yaw", "yaw", sleeves, screws,
                notes=f"hub r {HUB_R} on the yaw horn, column {2 * POST_HALF} square to the cross pin z {geo['pitch_z']}")


def lifter(geo):
    """Keyed slider: the bearing seat with the shoulder over the inner race, the keyed sleeve and the push link's tongue; under the
    race a groove (root GROOVE_R) for the inner-race clip, on a land ring over the post's horn screw heads."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_lifter"]
    b = geo["bearing"]
    pin_y, pin_z = geo["ear_y"], geo["pin_z0"]
    seat = ext_z(circle(ax, ay, b["d"] / 2), L0 + CLIP_RELIEF, L0 + b["B"] + 0.3)   # the groove's ceiling stands CLIP_RELIEF over the clip
    shoulder = ext_z(circle(ax, ay, SHOULDER_R), L0 + b["B"], L0 + b["B"] + SHOULDER_H)
    top = L0 + b["B"] + SHOULDER_H
    sl_face = K.fillet_2d(rect(ax - LIFTER_SLEEVE_HALF, ax + LIFTER_SLEEVE_HALF, ay - LIFTER_SLEEVE_HALF, ay + LIFTER_SLEEVE_HALF), 1.5)
    sleeve = ext_z(sl_face, top - 0.3, LIFTER_SLEEVE_TOP)
    # the tongue: its (y, z) outline (the pin boss and a web from 0.8 inside the shoulder up to 0.4 under the sleeve's top, its front 1.5
    # ahead of the pin) rounded in 2D, extruded along x, every cap edge rounded (the rounds the shoulder and the sleeve bury change
    # nothing); joined after the body's rounds by one seam round (fuse_round)
    y_sl = ay - LIFTER_SLEEVE_HALF
    t_y0, t_y1, t_z0, t_z1 = pin_y - 1.5, y_sl + 0.5, top - 0.8, LIFTER_SLEEVE_TOP - TONGUE_UNDER
    tongue_f = K.fillet_2d(union2d(circle(pin_y, pin_z, TONGUE_BOSS_R), rect(t_y0, t_y1, t_z0, t_z1)), 1.0, r_inner=0.6)
    tongue = prism(tongue_f, 0, ax - TONGUE_HALF, ax + TONGUE_HALF, R_CVX, R_CVX, None, "neck_lifter tongue")
    z_g = L0 - GROOVE_W
    root = ext_z(circle(ax, ay, GROOVE_R), z_g, L0 + 0.5)
    # the land: one ring under the groove inside the bearing's bore (the key bore cut later), its top rim under the clip, its bed outline
    # rounded LAND_BED_R. Over the declared head pitch -30 .. +18 deg the lowest lift is -3.07 mm, so its underside stays 2.0 mm over the
    # post's horn screw
    # heads: no pockets round them (pockets under the groove root left 16 free sharp edges at the groove floor; round 2, T-ehaxks)
    kh = POST_HALF + SLIDE
    key = K.fillet_2d(rect(ax - kh, ax + kh, ay - kh, ay + kh), POST_CORNER_R + SLIDE)
    land = prism(circle(ax, ay, LAND_R[1]), 2, z_g - LAND_T, z_g, LAND_BED_R, None, what="neck_lifter land")   # (its top rim under the clip)
    body = fuse(seat, shoulder, sleeve, root, land)

    def keep(p):      # the seat and its edges (inner race), the groove's root wall and inside (the clip); the ring's rim rounds
        r = math.hypot(p[0] - ax, p[1] - ay)
        if abs(p[2] - (L0 + b["B"])) < 0.05 and abs(r - b["d"] / 2) < 0.05:
            return True
        if z_g - 0.05 <= p[2] <= L0 + CLIP_RELIEF + 0.05 and abs(r - GROOVE_R) < 0.1:
            return True
        if abs(p[2] - z_g) < 0.08 and r < LAND_R[1] + 0.1:  # the groove floor (the clip covers it to r 9.5): its corner at the root, its rim
            return True
        return z_g + 0.05 < p[2] <= L0 + CLIP_RELIEF + 0.05 and r > GROOVE_R - 0.05
    body, _ = round_all(body, R_CVX, R_CCV, where=lambda p: not keep(p), what="neck_lifter")
    body = fuse_round(body, tongue, "neck_lifter tongue", r=R_CCV)
    bed = z_g - LAND_T
    cuts = [ext_z(key, bed - 1, LIFTER_SLEEVE_TOP + 1),
            bore((ax - TONGUE_HALF, pin_y, pin_z), (ax + TONGUE_HALF, pin_y, pin_z), PIN_RUN_R, up)]
    sol = cut(body, *cuts)
    kes = [e for e in _cap_edges(sol, 2, [bed]) if math.hypot(e.center().X - ax, e.center().Y - ay) < kh + 1.0]
    out = _chamfer_edges(sol, [(e.wrapped, KEY_BED_CHAMFER) for e in kes]) if kes else None   # the key bore's bed edge (elephant foot on the
    sol = out if out is not None else sol                                                    # face that slides on the post)
    print(f"neck_lifter: key bore bed chamfer on {len(kes)} edges {'done' if out is not None else 'FAILED'}", flush=True)
    in_pin = lambda p: abs(p[0] - ax) < TONGUE_HALF - 0.05 and math.hypot(p[1] - pin_y, p[2] - pin_z) < PIN_RUN_R + TEAR_TOP + 0.05
    sol = finish(sol, "neck_lifter", (), up, bed, keep=lambda p: keep(p) or in_pin(p), bed_band=0.05)   # (the pin bore's teardrop roof
                                                                                                        # inside the tongue stays: the pin)
    return Part("neck_lifter", sol, "neck_lifter", "lift_yaw",
                notes=f"bearing seat d {b['d']} z {L0}..{L0 + b['B']}, clip groove r {GROOVE_R} z {z_g:.2f}..{L0} on a land ring r {LAND_R[1]}, "
                      f"keyed sleeve to z {LIFTER_SLEEVE_TOP}, lifter pin ({pin_y}, {pin_z})")


def lifter_clip(geo):
    """The inner race's clip: a flat horseshoe in the lifter's groove under the race, its opening snapped over the groove root; it
    holds the race against the chin-down pull (the race pushes it onto the lands). Rounded by construction: the horseshoe's ends are
    half discs (an outline without corners), its bed face (on the lifter's lands) and top face rounded."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    rm, re_ = 0.5 * (CLIP_R_IN + CLIP_R_OUT), 0.5 * (CLIP_R_OUT - CLIP_R_IN)
    phi = math.degrees(math.asin((CLIP_OPEN / 2 + re_) / rm))        # the ends' centres: CLIP_OPEN between the two half discs
    d = np.asarray(CLIP_OPEN_DIR, float); d /= np.linalg.norm(d)
    psi = math.degrees(math.atan2(d[0], d[1]))                         # the opening's direction, from +y toward +x
    face = sector(ax, ay, CLIP_R_IN, CLIP_R_OUT, psi + phi, psi + 360.0 - phi, n=36)
    ends = [circle(ax + rm * math.sin(math.radians(psi + s_ * phi)), ay + rm * math.cos(math.radians(psi + s_ * phi)), re_) for s_ in (1, -1)]
    face = union2d(face, *ends)
    sol = prism(face, 2, L0 - CLIP_T, L0, CLIP_BED_R, R_CVX, what="neck_lifter_clip")
    return Part("neck_lifter_clip", sol, "neck_lifter", "lift_yaw",
                notes=f"horseshoe r {CLIP_R_IN}..{CLIP_R_OUT}, {CLIP_T} thick, z {L0 - CLIP_T}..{L0}, half-disc ends {CLIP_OPEN} apart, "
                      f"opening toward {CLIP_OPEN_DIR}")


def bearing(geo):
    b = geo["bearing"]
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    # the envelope 0.02 inside both seats (the press fits are 0 in CAD; coincident cylinders read as overlap on meshes)
    ring = cut(ext_z(circle(ax, ay, b["D"] / 2 - 0.02), L0, L0 + b["B"]), ext_z(circle(ax, ay, b["d"] / 2 + 0.02), L0 - 1, L0 + b["B"] + 1))
    return Part("neck_lift_bearing", ring, "neck_lifter", "lift_yaw", notes="61803-2RS 17 x 26 x 5 envelope")


def cap_sites(geo):
    """(x, y) of the two cap screws (and the collar's captive nuts) and their outward radial unit vectors."""
    ax, ay = geo["ax"], geo["ay"]
    out = []
    for ph in (-CAP_SCREW_PHI, CAP_SCREW_PHI):
        u = np.array([math.sin(math.radians(ph)), math.cos(math.radians(ph))])
        out.append((np.array([ax, ay]) + CAP_SCREW_R * u, u))
    return out


def cap_outline(geo, r_in):
    """Plan outline of the cap (and the collar's ears): the sector r_in .. COLLAR_R_OUT over +-CAP_PHI with an ear round each screw."""
    ax, ay = geo["ax"], geo["ay"]
    f = sector(ax, ay, r_in, COLLAR_R_OUT, -CAP_PHI, CAP_PHI)
    ears = [circle(float(c[0]), float(c[1]), EAR_R) for c, _ in cap_sites(geo)]
    f = union2d(f, *ears).cut(circle(ax, ay, r_in))                  # the ears stop at the sector's inner arc
    f = max(f.faces(), key=lambda q: q.area) if hasattr(f, "faces") else f
    return K.fillet_2d(f, 1.0)


def collar(geo):
    """Y: the ring round the bearing's outer race (pressed in from above against the bottom lip) forks into the two prongs;
    each arm's pressed pin slides in its prong's x slot. Two ears behind carry the cap's captive M2 nuts (open slots, radial)
    under a pressed sleeve each. Rounded by construction: the ring, the ears and a web to each prong are one plan outline extruded
    over the ring's height (each web WEB_OUT wider than its prong and past its outer face); each prong is its own (x, z) outline
    extruded along y, hanging from the web's underside; only the prongs' seams round after the union. The bed (z1, print up -z) keeps
    its edges."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_collar_lift"]
    b = geo["bearing"]
    z0, z1 = L0 - COLLAR_LIP_H, L0 + b["B"]
    on_bed = lambda p: p[2] > z1 - 0.01
    pz = geo["pitch_z_out"]
    zbot = pz - PIN_RUN_R - TEAR_TOP - PRONG_WALL
    yh0, yh1 = PRONG_HORN_Y
    yi0, yi1 = geo["idler_arm_y"][1] + THRUST, geo["idler_arm_y"][1] + THRUST + PRONG_IDLER_T
    xa, xb = geo["pin_x_range"]
    xia, xib = geo["pin_x_range_idler"]
    xi0, xi1 = xia - 0.05 - PIN_RUN_R - PRONG_SIDE_WALL, xib + 0.05 + PIN_RUN_R + PRONG_SIDE_WALL
    plan, prongs = [circle(ax, ay, COLLAR_R_OUT)], []
    for (ya, yb, x0, x1) in ((yh0, yh1, *PRONG_X), (yi0, yi1, xi0, xi1)):
        sg = 1.0 if ya > ay else -1.0
        y_in = ya if sg > 0 else yb                                     # the prong's face toward the ring
        xw = max((x0 - WEB_OUT) ** 2, (x1 + WEB_OUT) ** 2)
        yr = ay + sg * (math.sqrt(COLLAR_R_OUT ** 2 - xw) - 1.0)        # the web's corners 1 mm inside the ring
        y_out = yb if sg > 0 else ya                                    # the prong's outer face
        ye = y_out + sg * WEB_OUT                                        # the web covers the prong's top and runs WEB_OUT past it
        plan.append(rect(x0 - WEB_OUT, x1 + WEB_OUT, min(yr, ye), max(yr, ye)))
        prongs.append(prism(K.fillet_2d(rect(x0, x1, zbot, z0 + 0.5), 2.0, skip_xy=[(x0, z0 + 0.5), (x1, z0 + 0.5)]), 1, ya, yb,
                            R_CVX, R_CVX, lambda p: p[2] > z0 + 0.49, "collar prong"))      # its top inside the web
    for c, u in cap_sites(geo):
        plan.append(circle(float(c[0]), float(c[1]), EAR_R))
    body = prism(K.fillet_2d(union2d(*plan), 1.0, r_inner=1.5), 2, z0, z1, R_CVX, None, on_bed, "collar ring")
    for k, pr in enumerate(prongs):
        body = fuse_round(body, pr, f"collar prong {k}")
    cuts = [ext_z(circle(ax, ay, b["D"] / 2), L0, z1 + 1), ext_z(circle(ax, ay, COLLAR_LIP_R), z0 - 1, z1 + 1),
            bed_chamfer((ax, ay, z1), (0, 0, -1), b["D"] / 2)]
    cuts.append(slot_x(xa - 0.05, xb + 0.05, pz, yh0, yh1, PIN_RUN_R, up))
    cuts.append(slot_x(xia - 0.05, xib + 0.05, pz, yi0, yi1, PIN_RUN_R, up))
    sleeves, nuts, slots = [], [], []
    for k, (c, u) in enumerate(cap_sites(geo)):
        top = np.array([c[0], c[1], z1])
        a = np.array([0.0, 0.0, 1.0])
        s_ = set_tube("M2", COLLAR_EAR_SLEEVE, CAP_SLEEVE_OD)
        p_in = top - a * s_["length"]
        sleeves.append((p_in, top, s_["od"], s_["id"]))
        cuts.append(K.cyl(p_in - a * 0.01, top + a, s_["od"] / 2))
        cuts.append(bed_chamfer(top, (0, 0, -1), s_["od"] / 2))
        nz1 = p_in[2]; nz0 = nz1 - NUT_T                                # the nut under the sleeve
        n3 = np.array([u[0], u[1], 0.0]); t3 = np.array([-u[1], u[0], 0.0])
        w = NUT_AF / 2 + NUT_CLEAR
        r_in = NUT_AF / math.sqrt(3) + NUT_CLEAR
        slot = box(-w, w, -r_in, EAR_R + 4.0, nz0 - NUT_CLEAR, nz1 + NUT_CLEAR)     # local: x along t3, y along n3 (radial, outward)
        T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = t3, n3, a, [c[0], c[1], 0.0]
        cuts.append(K.transformed(slot, T))
        slots.append((np.array([c[0], c[1]]), t3[:2], n3[:2], w, r_in, nz0 - NUT_CLEAR, nz1 + NUT_CLEAR))
        cuts.append(K.cyl((c[0], c[1], z0 - 1), (c[0], c[1], nz0), 1.1))  # the screw's tip below the nut
        nuts.append((f"neck_collar_cap_nut_M2_{k}", np.array([c[0], c[1], (nz0 + nz1) / 2]), a, NUT_AF, NUT_T, t3))
    sol = cut(body, *cuts)

    def in_slot(p):        # the nut slots' own edges stay sharp (a round in their corners stood 0.13 mm into the nut)
        for c2, t2, n2, w_, r_, za, zb in slots:
            d = np.asarray(p[:2], float) - c2
            if abs(float(d @ t2)) <= w_ + 0.05 and -r_ - 0.05 <= float(d @ n2) <= r_ + 0.5 and za - 0.05 <= p[2] <= zb + 0.05:
                return True
        return False
    seat = lambda p: (abs(math.hypot(p[0] - ax, p[1] - ay) - b["D"] / 2) < 0.1 and L0 - 0.05 <= p[2] <= z1 + 0.05) or \
        (abs(p[2] - L0) < 0.05 and math.hypot(p[0] - ax, p[1] - ay) < b["D"] / 2 + 0.1)      # the outer race's seat and lip stay sharp
    sol = finish(sol, "neck_collar_lift", sleeves, up, -z1, keep=lambda p: seat(p) or in_slot(p), r_ccv=1.2)
    return Part("neck_collar_lift", sol, "neck_lift", "lift", sleeves, (), nuts=nuts,
                notes=f"ring r {COLLAR_LIP_R}..{COLLAR_R_OUT} z {z0}..{z1}; prongs: horn x {PRONG_X[0]}..{PRONG_X[1]} y {yh0}..{yh1}, "
                      f"idler x {xi0:.2f}..{xi1:.2f} y {yi0:.2f}..{yi1:.2f}; slots x {xa - 0.05:.2f}..{xb + 0.05:.2f} / {xia - 0.05:.2f}..{xib + 0.05:.2f}; "
                      f"2 ears r {EAR_R} with captive M2 nuts at r {CAP_SCREW_R}, +-{CAP_SCREW_PHI} deg")


def collar_cap(geo):
    """The outer race's cap: a flat C over the race's top face and the collar's ears, +-CAP_PHI about +y (behind the push link's
    swept sector), 2 x ISO 7380-1 M2 through pressed sleeves into the collar's captive nuts."""
    ax, ay, L0 = geo["ax"], geo["ay"], geo["lifter_z0"]
    up = PRINT_UP["neck_collar_cap"]
    z1 = L0 + geo["bearing"]["B"]
    body, _ = round_all(ext_z(cap_outline(geo, CAP_R_IN), z1, z1 + CAP_T), R_CVX, R_CCV, what="neck_collar_cap")   # (both caps' rounds in
    # one call: the prism's cap-by-cap rounds of this outline returned a 'valid' solid that classifies its inside as ON: cuts did nothing)
    cuts, sleeves, screws = [], [], []
    for k, (c, u) in enumerate(cap_sites(geo)):
        a = np.array([0.0, 0.0, 1.0])
        bot = np.array([c[0], c[1], z1])
        s_ = set_tube("M2", CAP_T, CAP_SLEEVE_OD)
        sleeves.append((bot, bot + a * s_["length"], s_["od"], s_["id"]))
        cuts.append(K.cyl(bot - a, bot + a * (CAP_T + 1), s_["od"] / 2))
        cuts.append(bed_chamfer(bot, (0, 0, 1), s_["od"] / 2))
        nut_top = z1 - COLLAR_EAR_SLEEVE
        hole = dict(hole_id=f"neck_collar_cap_nut_M2_{k}", thread="M2", opening=[c[0], c[1], nut_top], axis_out=[0.0, 0.0, 1.0],
                    depth_mm=NUT_T + (nut_top - NUT_T - (L0 - COLLAR_LIP_H)), reference_engagement_mm=NUT_T, terminal_material="steel nut",
                    seat_mm=0.0, member="nut")
        screws.append(screw_plan("neck_collar_cap", hole, COLLAR_EAR_SLEEVE + s_["length"] * s_["pieces"], owning_link="neck_lift",
                                 group="neck_collar_cap", index=k))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_collar_cap", sleeves, up, z1)
    return Part("neck_collar_cap", sol, "neck_lift", "lift", sleeves, screws,
                notes=f"C r {CAP_R_IN}..{COLLAR_R_OUT} +-{CAP_PHI} deg about +y, z {z1}..{z1 + CAP_T}, 2 x M2 at r {CAP_SCREW_R} +-{CAP_SCREW_PHI} deg")


def arm(geo, side):
    """Flat arm (kit I) from a hub on the pitch ST3215's horn / idler to a tip boss with the pressed dowel. The idler arm's pin sits
    further out (prong_x_idler, owner M-cntx7v): it turns free on the idler and follows the collar (its own driven joint)."""
    up = PRINT_UP[f"neck_pitch_arm_{side}"]
    xp, zp = geo["pitch_x"], geo["pitch_z_out"]
    member = "horn" if side == "horn" else "idler"
    holes = [h for h in horn_holes(geo, "pitch", member) if _hole_dir(h, geo["pitch_x"], geo["pitch_z_out"]) not in ARM_SKIP]
    face = geo["pitch_horn_y"] if side == "horn" else geo["pitch_idler_y"]
    sgn = 1.0 if side == "horn" else -1.0
    y_in = face + sgn * SEAT
    y_out = y_in + sgn * (ARM_T if side == "horn" else ARM_T_IDLER)
    x_pin = geo["prong_x"] if side == "horn" else geo["prong_x_idler"]
    outline = hull2((xp, zp), ARM_HUB_R, (x_pin, zp), ARM_TIP_R) if side == "horn" else \
        union2d(circle(xp, zp, ARM_HUB_R), hull2((xp, zp), IDLER_BEAM_R, (x_pin, zp), IDLER_TIP_R))
    # a lobe round each hub sleeve whose press counter face (a 10 mm disc round its head pocket) would run past the r 10.5 hub, where the
    # neighbours leave room over the arm's sweep (ARM_LOBES): its head pocket closes inside it; the outline's corners rounded in 2D
    lobe_at = [h for h in holes if _hole_dir(h, xp, zp) in ARM_LOBES[side]]
    if lobe_at:
        outline = K.fillet_2d(union2d(outline, *[circle(float(h["opening"][0]), float(h["opening"][2]), ARM_LOBE_R) for h in lobe_at]),
                              R_CVX, r_inner=ARM_LOBE_R_IN)
    body = ext_y(outline, y_in, y_out)
    body, _ = round_all(body, R_CVX, R_CCV, what=f"neck_pitch_arm_{side}")
    stack = 3.0 if side == "horn" else IDLER_STACK               # horn M3x6 (6 - 0.5 - 2.5; a 2.0 stack left 0.05 mm over the centre
                                                                 # pocket); idler M3x6 through the idler's 2.2 mm tapped holes
    cuts, sleeves, screws = [], [], []
    for i, h in enumerate(holes):
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        s, sl = sleeve_on(h, stack, f"neck_pitch_arm_{side}", HUB_SLEEVE_OD)
        sleeves += sl
        cuts.append(K.cyl(o - a, o + a * (stack + 0.01), s["od"] / 2))
        cuts.append(bed_chamfer(o + a * SEAT, a, s["od"] / 2))
        # head + press-tip pocket, run out radially past the hub's edge (a round pocket met the edge at a shallow angle: 0.05 mm wedges)
        rad = np.array([o[0] - xp, o[2] - zp]); rad = rad / max(np.linalg.norm(rad), 1e-9)
        # horn arm: head + press-tip pocket; idler arm: a head pocket only (its sleeves are pressed from the idler side: a press-tip
        # pocket r 4.1 overlapped the nub pocket in plan and left a 0.45 mm skin between their floors)
        pr = PRESS_TIP_R if side == "horn" else IDLER_HEAD_POCKET_R
        closed = h in lobe_at or (side == "idler" and rad[0] >= 0.9)      # in a lobe, or toward the idler arm's narrow beam: no run-out
        slot = circle(o[0], o[2], pr) if closed else hull2((o[0], o[2]), pr, (o[0] + 6.0 * rad[0], o[2] + 6.0 * rad[1]), pr)
        y_a = o[1] + a[1] * s["length"] * s["pieces"]
        y_b = y_a + a[1] * (max(ARM_T, ARM_T_IDLER) + SEAT + 1.0)
        # the cutter's floor edge rounded in the cutter (its floor-to-wall corner in the arm is a round by construction)
        cuts.append(prism(slot, 1, y_a, y_b, POCKET_FLOOR_R, None, what="arm head pocket cutter"))
        screws.append(screw_plan(f"neck_pitch_arm_{side}", h, s["length"] * s["pieces"],
                                 owning_link="neck_pitch_arms" if side == "horn" else "neck_pitch_arm_idler",
                                 group=f"neck_pitch_arm_{side}", index=i))
    c = np.array([xp, face, zp])
    a = np.array([0.0, sgn, 0.0])
    if side == "horn":
        cuts.append(K.cyl(c - a, c + a * HORN_POCKET_H, HORN_POCKET_R))
    else:                                                        # the case's static centre nub: NUB_CLEAR over its top
        nub = next(h for h in geo["holes"]["pitch"] if h["member"] == "idler" and h.get("centre"))
        depth = abs(float(nub["opening"][1]) - face) + NUB_CLEAR
        cuts.append(K.cyl(c - a, c + a * depth, NUB_POCKET_R))
    cuts.append(K.cyl((x_pin, y_in - sgn, zp), (x_pin, y_out + sgn, zp), PIN_PRESS_R))   # through (the idler arm's ran y_in-1..y_out+1:
                                                                                         # a closed 13.5 mm3 void under a 0.5 mm skin)
    cuts.append(bed_chamfer((x_pin, y_in, zp), a, PIN_PRESS_R))
    sol = cut(body, *cuts)
    sol = finish(sol, f"neck_pitch_arm_{side}", sleeves, up, float(np.asarray(up, float) @ [0.0, y_in, 0.0]))
    return Part(f"neck_pitch_arm_{side}", sol, "neck_pitch_arms" if side == "horn" else "neck_pitch_arm_idler", "fork" if side == "horn" else "fork_idler",
                sleeves, screws, notes=f"y {min(y_in, y_out):.2f}..{max(y_in, y_out):.2f}, hub r {ARM_HUB_R}, pin at x {x_pin}")


def _hole_dir(h, xp, zp):
    """'left' / 'right' / 'top' / 'bottom': where a hub hole sits round the pitch output (x, z)."""
    dx, dz = float(h["opening"][0]) - xp, float(h["opening"][2]) - zp
    return ("right" if dx > 0 else "left") if abs(dx) > abs(dz) else ("top" if dz > 0 else "bottom")


def push_link(geo):
    ax = geo["ax"]
    py, pz, cy, cz = geo["ear_y"], geo["pin_z0"], geo["crank_y0"], geo["pitch_z"]
    up = PRINT_UP["neck_push_link"]
    outline = hull2((py, pz), LINK_EYE_R, (cy, cz), LINK_EYE_R)
    body = ext_x(outline, ax - LINK_HALF, ax + LINK_HALF)
    slot = ext_x(union2d(circle(py, pz, FORK_SLOT_R), rect(py - FORK_SLOT_R, py + FORK_SLOT_R, pz - 10, pz)),
                 ax - FORK_SLOT_HALF, ax + FORK_SLOT_HALF)
    body = cut(body, slot)
    body, _ = round_all(body, R_CVX, R_CCV, what="neck_push_link")
    cuts = [bore((ax - LINK_HALF, cy, cz), (ax + LINK_HALF, cy, cz), PIN_RUN_R, up),
            bore((ax - LINK_HALF, py, pz), (ax + LINK_HALF, py, pz), PIN_PRESS_R, up)]
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_push_link", (), up, ax - LINK_HALF)
    return Part("neck_push_link", sol, "neck_push_link", "link",
                notes=f"eyes ({py}, {pz}) and ({cy}, {cz}), {2 * LINK_HALF} wide, fork slot {2 * FORK_SLOT_HALF}")


def head_u(geo):
    ax, ay, pz = geo["ax"], geo["ay"], geo["pitch_z"]
    cy = geo["crank_y0"]
    up = PRINT_UP["neck_head_u"]
    zb0, zb1 = HEAD_U_BAR_Z
    prof = union2d(hull2((ay, pz), HEAD_U_PIN_R, (cy, pz), HEAD_U_PIN_R),
                   rect(HEAD_U_FRONT_Y, HEAD_U_BACK_Y, pz, zb1),
                   rect(HEAD_U_FRONT_Y, cy, pz - HEAD_U_PIN_R, zb1))
    prof = K.fillet_2d(prof, 1.5, skip_xy=[(HEAD_U_FRONT_Y, zb1), (HEAD_U_BACK_Y, zb1)])   # the bar meets the bed square: its 3D round
                                                                                           # is the bed's (as the lugs')
    xi, xo = HEAD_U_X
    # one extrusion of the cheek outline across the U, the gap between the cheeks cut out under the bar (its two inner
    # corners rounded in the cutter's profile), so cheeks and bar share one outline
    body = ext_x(prof, ax - xo, ax + xo)
    gap = ext_x(rect(HEAD_U_FRONT_Y - 5, HEAD_U_BACK_Y + 5, pz - 20, zb0), ax - xi, ax + xi)
    body = cut(body, gap)
    # the carrier seat: a lug on each cheek's outer face (a boss round the sleeve joined to the cheek over its own height, its outer
    # side straight up to the bar's top: the bed), flush with the cheeks' front face
    so, si, sl = SEAT_SLEEVE
    y0, y1 = HEAD_U_FRONT_Y, HEAD_U_FRONT_Y + sl
    lugs = []
    for s in (-1.0, 1.0):
        xc, xr = ax + s * SEAT_X, ax + s * (xo - 1.0)
        f = union2d(circle(xc, SEAT_Z, HEAD_U_LUG_R), rect(min(xc, xr), max(xc, xr), SEAT_Z - SEAT_LUG_R, zb1),
                    rect(min(xc, xc + s * HEAD_U_LUG_R), max(xc, xc + s * HEAD_U_LUG_R), SEAT_Z, zb1)).cut(rect(ax - 40, ax + 40, zb1, zb1 + 9))
        lugs.append(ext_y(max(f.faces(), key=lambda q: q.area) if hasattr(f, "faces") else f, y0, y1))
    body = fuse(body, *lugs)
    # The bed (the bar's top, print up -z) keeps a flat first layer with round plan corners: its edges round R_CVX, the edges that
    # stand on it (the cheeks' and lugs' outer verticals) BED_CORNER_R, larger, so the flat face's corners are arcs (equal radii leave
    # a square corner in plan). The r 1.5 rounds stay off the lugs' junction with the cheek: there they left 0.003 mm2 faces that
    # OCC tessellates open (the checks' press / gaps could not read the STEP).
    vert = lambda p: (abs(abs(p[0] - ax) - xo) < 0.05 and p[2] > zb1 - 6.0 and (abs(p[1] - HEAD_U_BACK_Y) < 0.05 or
                                                                              (abs(p[1] - HEAD_U_FRONT_Y) < 0.05 and False))) or \
        (abs(abs(p[0] - ax) - (SEAT_X + HEAD_U_LUG_R)) < 0.05 and p[2] > SEAT_Z and (abs(p[1] - y0) < 0.05 or abs(p[1] - y1) < 0.05))
    body, _ = round_all(body, BED_CORNER_R, R_CCV, where=vert, what="neck_head_u (verticals on the bed)")
    body, _ = round_all(body, 1.5, R_CCV, where=lambda p: abs(abs(p[0] - ax) - xo) < 0.05 and p[2] < zb1 - 0.05
                        and not (p[1] < y1 + 0.5 and p[2] > SEAT_Z - HEAD_U_LUG_R - 0.5),
                        what="neck_head_u (cheek outer faces r 1.5)")
    # Where the lug's rear face (the seat screws' head seat) meets the cheek's outer face the round is 0.05 (below print resolution): a
    # 0.75 round there stood 0.28 mm into the head's rim (0.16 mm3 each; the head clears the cheek face by 0.05 only). It goes in one
    # OCC call with the 0.75 under the lug, whose round otherwise ran on round the corner.
    lug_jn = lambda p: abs(abs(p[0] - ax) - xo) < 0.05 and y0 - 0.05 < p[1] < y1 + 0.05 and p[2] > SEAT_Z - HEAD_U_LUG_R - 0.5
    items = [(e, 0.05 if K.edge_mid(e)[1] > y1 - 0.5 else R_CCV) for e, cv in K.sharp_edges(body, where=lug_jn) if not cv]
    out = K.fillet_edges(body, items) if items else None
    print(f"neck_head_u: lug junction rounds on {len(items)} edges {'done' if out is not None else 'FAILED'}", flush=True)
    body = out if out is not None else body
    body, _ = round_all(body, R_CVX, R_CCV, where=lambda p: not lug_jn(p), what="neck_head_u")
    sleeves = []
    cuts = [bore((ax - xo, ay, pz), (ax + xo, ay, pz), PIN_PRESS_R, up),
            bore((ax - xo, cy, pz), (ax + xo, cy, pz), PIN_PRESS_R, up)]
    for s in (-1.0, 1.0):
        xc = ax + s * SEAT_X
        cuts.append(bore((xc, y0, SEAT_Z), (xc, y1, SEAT_Z), so / 2, up))
        sleeves.append(((xc, y0, SEAT_Z), (xc, y1, SEAT_Z), so, si))
    sol = cut(body, *cuts)
    sol = finish(sol, "neck_head_u", sleeves, up, -zb1, keep=lug_jn)
    return Part("neck_head_u", sol, "head", "head", sleeves,
                notes=f"cheeks |x| {xi}..{xo}, cross pin ({ay}, {pz}), crank pin ({cy}, {pz}), front face y {HEAD_U_FRONT_Y}; carrier seat "
                      f"lugs at x +-{SEAT_X}, z {SEAT_Z}, sleeves {so} x {si} x {sl} (y {y0} .. {y1})")


def _case_pads(geo, servo, labels, plate_face, sgn_out, part, up, stack_of, group="case", od=None, into_x=None, round_bore=False,
               boss=True, rise=0.0, pocket=True):
    """Bosses (MOUNT_PAD_R) on the mount plate down to CLAMP off the case face at each hole, the sleeve bores, sleeves and screws.
    plate_face: the plate's inner face coordinate along the hole axis. rise: the boss runs on this far along the print's up as a stadium
    (its sleeve bore's teardrop roof points that way; the case's raised band beside it leaves no room to grow the circle). pocket: a
    head and press-tip pocket out of the plate from the tube's end (False: the tube ends flush with the plate's outer face, the head
    seats on that face)."""
    pads, cuts, sleeves, screws = [], [], [], []
    for i, lab in enumerate(labels):
        h = next(q for q in geo["holes"][servo] if q["hole_id"] == lab)
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        seat = o + a * h["seat_mm"]
        if boss and _along(plate_face, seat, a) > CLAMP + 0.05:      # the plate stands off the face here: a boss down to it
            if abs(a[1]) > 0.9 and (rise > 0 or (into_x is not None and abs(float(seat[0]) - into_x) < MOUNT_PAD_R + 1.0)):
                # a boss on a y-axis hole: a stadium rise up (+z); beside the bar its outline runs on into the bar (x into_x), so it
                # joins the bar's face, not a sliver gap
                sx, sz = float(seat[0]), float(seat[2])
                f = hull2((sx, sz), MOUNT_PAD_R, (sx, sz + rise), MOUNT_PAD_R) if rise > 0 else circle(sx, sz, MOUNT_PAD_R)
                if into_x is not None and abs(sx - into_x) < MOUNT_PAD_R + 1.0:
                    f = union2d(f, rect(sx, into_x, sz - MOUNT_PAD_R, sz + MOUNT_PAD_R + rise))
                ya, yb = float(seat[1] + a[1] * CLAMP), float(seat[1] + a[1] * (_along(plate_face, seat, a) + 0.5))
                pads.append(ext_y(f, min(ya, yb), max(ya, yb)))
            elif abs(a[2]) > 0.9 and rise > 0:          # a z-axis boss: the stadium rises along the print's up (in x, y)
                u = np.asarray(up, float); u = u - (u @ a) * a; u /= np.linalg.norm(u)
                c2 = (float(seat[0] + rise * u[0]), float(seat[1] + rise * u[1]))
                za, zb = float(seat[2] + a[2] * CLAMP), float(seat[2] + a[2] * (_along(plate_face, seat, a) + 0.5))
                pads.append(ext_z(hull2((float(seat[0]), float(seat[1])), MOUNT_PAD_R, c2, MOUNT_PAD_R), min(za, zb), max(za, zb)))
            else:
                pads.append(K.cyl(seat + a * CLAMP, seat + a * (_along(plate_face, seat, a) + 0.5), MOUNT_PAD_R))
        s, sl = sleeve_on(h, stack_of(h), part, od)
        sleeves += sl
        L = s["length"] * s["pieces"]
        end = seat + a * L                                             # the head seats on the sleeve's end
        cuts.append(K.cyl(seat - a * 0.5, end, s["od"] / 2) if round_bore else bore(seat - a * 0.5, end, s["od"] / 2, up, over=0.0))
        if pocket:
            cuts.append(bore(end, end + a * 8.0, PRESS_TIP_R, up, over=0.0))   # head and press-tip pocket out of the plate
        screws.append(screw_plan(f"{part}_{group}", h, L + float(h["seat_mm"]), owning_link="torso", group=f"{part}_{group}", index=i))
    return pads, cuts, sleeves, screws


def _along(plane, p, a):
    """Distance along unit a from point p to the plane {x . a_axis = plane} (a is axis-aligned)."""
    k = int(np.argmax(np.abs(a)))
    return (plane - p[k]) * np.sign(a[k])


def anchor_holes(geo, xs):
    """The pad's insert holes at the given x (ANCHOR_SITES): opening on the pad face, axis +y (head side)."""
    out = []
    for x, z in ANCHOR_SITES:
        if x in xs:
            out.append(dict(hole_id=f"neck_anchor_insert_{ANCHOR_SITES.index((x, z))}", thread="M3", opening=[x, PAD_FACE_Y, z],
                            axis_out=[0.0, 1.0, 0.0], depth_mm=float(ANCHOR["insert"]["length"]) + float(ANCHOR["tip_bore_depth_mm"]),
                            reference_engagement_mm=float(ANCHOR["insert"]["length"]), terminal_material="brass", seat_mm=0.0, member="pad"))
    return out


def _anchor(geo, xs, part, up):
    """The anchor screws' bores, set tubes, washers, screws, and one stadium boss ANCHOR_BOSS_RISE proud of the rear plate round the
    mount's two screws (their circles 6.7 / 7.0 apart overlap at ANCHOR_BOSS_R_POCKET), with its construction box for the
    chassis cut. Hardware set (T-nbjes7): the pad face -> head span (REAR_PLATE_T + ANCHOR_BOSS_RISE, 3.5) is a 3 mm set tube from the
    pad face to y 26.7 and an ISO 7092 M3 washer on its end under the head, which seats where it did (the boss face); the washers lie in
    one stadium pocket (WASHER_POCKET_R round both bores) in the boss down to the tubes' ends. Compared for the pitch mount's FEM
    (lift_and_side_push_40pct, p99 strength ratio 1.97 with the shop 3.5 sleeves, peak at the boss's root): this 2.02; the boss lowered
    to the tubes' ends with the washers on its face 1.89."""
    cuts, sleeves, screws, washers, cs = [], [], [], [], []
    y_rear = PAD_FACE_Y + REAR_PLATE_T
    wt = float(WASHER_M3["thickness_mm"])
    span = REAR_PLATE_T + ANCHOR_BOSS_RISE
    for i, h in enumerate(anchor_holes(geo, xs)):
        o, a = np.asarray(h["opening"], float), np.asarray(h["axis_out"], float)
        s = set_tube(h["thread"], span, recess=wt)                       # 3 mm + the washer's 0.5
        L = s["length"] * s["pieces"]
        sleeves += [(o + a * k * s["length"], o + a * (k + 1) * s["length"], s["od"], s["id"]) for k in range(s["pieces"])]
        washers.append((f"{part}_anchor_washer_{i}", o + a * L, o + a * (L + wt)))
        cuts.append(bore(o - a * 0.5, o + a * (span + SEAT + 1.0), s["od"] / 2, up, over=0.0))
        screws.append(screw_plan(f"{part}_anchor", h, L + wt, owning_link="torso", group=f"{part}_anchor", index=i))
        cs.append((float(o[0]), float(o[2])))
    # the washers' pocket: one stadium round both bores (two circles 6.7 / 7.0 apart would leave a 0.5 / 0.8 mm rib between them) from
    # the tubes' ends (y_rear) out through the boss face; it takes the 6.0 mm press tip, so its floor-to-wall edge stays sharp (the press
    # land: a 0.3 round there stood 5.1-5.5 mm3 in the 6.0 tip's way on the yaw mount; land(p) keeps it out of finish's rounds)
    (xa_, za_), (xb_, zb2) = cs[0], cs[-1]
    pk = hull2((xa_, za_), WASHER_POCKET_R, (xb_, zb2), WASHER_POCKET_R)
    cuts.append(ext_y(pk, y_rear, y_rear + ANCHOR_BOSS_RISE + 1.0))

    def land(p):
        if abs(float(p[1]) - y_rear) > 0.05:
            return False
        q, c0, c1 = np.array([p[0], p[2]], float), np.array([xa_, za_]), np.array([xb_, zb2])
        t = float(np.clip((q - c0) @ (c1 - c0) / max(float((c1 - c0) @ (c1 - c0)), 1e-9), 0.0, 1.0))
        return float(np.linalg.norm(q - (c0 + t * (c1 - c0)))) < WASHER_POCKET_R + 0.05
    # a rounded rectangle round both bores, run on ANCHOR_BOSS_UP along the print's up (the bores' teardrop roofs point that way)
    u = np.asarray(up, float)
    br = ANCHOR_BOSS_R_POCKET[part]
    xa, xb = min(c[0] for c in cs) - br, max(c[0] for c in cs) + br
    za, zb_ = min(c[1] for c in cs) - br, max(c[1] for c in cs) + br
    xa, xb = xa + min(0.0, u[0]) * ANCHOR_BOSS_UP, xb + max(0.0, u[0]) * ANCHOR_BOSS_UP
    za, zb_ = za + min(0.0, u[2]) * ANCHOR_BOSS_UP, zb_ + max(0.0, u[2]) * ANCHOR_BOSS_UP
    boss = prism(K.rounded_rect(xa, xb, za, zb_, br - 0.01), 1, y_rear - 0.5, y_rear + ANCHOR_BOSS_RISE, None, R_CVX,
                 what=f"{part} anchor boss")
    env = [grown((xa, y_rear, za), (xb, y_rear + ANCHOR_BOSS_RISE, zb_))]
    return cuts, sleeves, screws, [boss], env, washers, land


def _chain_fillet(sol, seed, radius_at, what):
    """One OCC fillet over the tangent chain through edge seed, its radius set per edge: radius_at(midpoint) for an edge, or None
    for an edge whose radius runs linearly from its neighbours' at its two ends. Raises when OCC refuses."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp
    mk = BRepFilletAPI_MakeFillet(sol.wrapped)
    mk.Add(0.3, seed.wrapped)
    n = mk.NbEdges(1)
    es = [mk.Edge(1, i) for i in range(1, n + 1)]
    rs = [radius_at(K.edge_mid(e)) for e in es]

    def ends(e):
        p = [BRep_Tool.Pnt_s(TopExp.FirstVertex_s(e, True)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(e, True))]
        return [np.array([q.X(), q.Y(), q.Z()]) for q in p]
    for i, (e, r) in enumerate(zip(es, rs)):
        if r is not None:
            mk.SetRadius(float(r), 1, i + 1)
            continue
        a, b = ends(e)
        rr = []
        for v in (a, b):           # the radius of the neighbour that shares this end
            nb = [rs[k] for k in ((i - 1) % n, (i + 1) % n) if rs[k] is not None and min(np.linalg.norm(w - v) for w in ends(es[k])) < 1e-4]
            rr.append(nb[0] if nb else None)
        if rr == [None, None]:
            raise RuntimeError(f"{what}: edge {i + 1} at {np.round(K.edge_mid(e), 2).tolist()} has no rounded neighbour")
        rr = [q if q is not None else next(w for w in rr if w is not None) for q in rr]   # an open chain's end: its one neighbour's
        mk.SetRadius(float(rr[0]), float(rr[1]), 1, i + 1)
    try:
        mk.Build()
        ok = mk.IsDone()
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        raise RuntimeError(f"{what}: variable round over {n} edges refused")
    from build123d import Compound
    out = K.largest(Compound(mk.Shape()))
    if not out.is_valid:
        raise RuntimeError(f"{what}: variable round over {n} edges gave an invalid solid")
    print(f"{what}: {n} edges rounded {sorted({r for r in rs if r is not None})} (seam arcs in between)", flush=True)
    return out


def pitch_mount(geo):
    """U on the pitch servo, rounded by construction (print up +z, every member's bottom on the bed at PITCH_BED_Z so the U stands
    on all three: the H plate behind the case, the strip in front, the bar between them). Each member is an (x, z) outline extruded
    along y; the bar's ends lie inside the strip's post and the H plate; the horn-side bosses join the H plate (the one by the bar
    runs into the bar). Edges on the bed stay sharp (first layer); every union rounds its seam."""
    up = PRINT_UP["neck_pitch_mount"]
    zb = PITCH_BED_Z
    on_bed = lambda p: p[2] < zb + 0.01
    y_h0 = PAD_FACE_Y + SEAT
    # the plate ends at the horn-side case sleeves' end (2.6 thick, not the yaw flange's 2.9): their heads seat on its rear face with no
    # 0.3 mm head / press-tip pocket (r PRESS_TIP_R), which at x -40.1 stood 0.25 inside the plate's rounded -x end and left 11 edges no
    # round would take (T-ehaxks round 5; pressed from the boss's face instead, the strip stands in the press tool's 20 mm body's way)
    h0 = next(q for q in geo["holes"]["pitch"] if q["hole_id"] == geo["pitch_horn_holes"][0])
    y_h1 = min(y_h0 + REAR_PLATE_T - SEAT,
               float(np.asarray(h0["opening"])[1] + np.asarray(h0["axis_out"])[1] * h0["seat_mm"]) + PITCH_HORN_SLEEVE_L)
    hx0, hx1 = PITCH_H_X
    vr = lambda xs: (lambda p: BED_CORNER_R if min(abs(p[0] - x) for x in xs) < 0.01 else R_CVX)   # the end verticals
    # its -x end's front vertical PITCH_H_END_R: the case+y.3 sleeve's press anvil (dia 10) reaches 0.65 past that end (at
    # BED_CORNER_R 1.2 its counter face read 89.7 %; at R_CVX 0.4 the bed contact's plan corner read under 100 deg)
    vr0 = lambda p: PITCH_H_END_R if abs(p[0] - hx0) < 0.01 else vr((hx0, hx1))(p)
    H = prism(K.fillet_2d(rect(hx0, hx1, zb, PITCH_H_Z[1]), 2.0, skip_xy=[(hx0, zb), (hx1, zb)]), 1, y_h0, y_h1,   # on the bed: plan
              vr0, vr((hx0, hx1)), on_bed, "pitch mount H")                                                    # corners read round
    # the arc under the horn arm's bottom lobe: cut after the prism (fillet_2d rebuilds an outline from its vertices and dropped the arc),
    # its edges rounded with the rest after the cuts
    H = cut(H, K.cyl((geo["pitch_x"], y_h0 - 1.0, geo["pitch_z_out"]), (geo["pitch_x"], y_h1 + 1.0, geo["pitch_z_out"]), PITCH_H_NOTCH_R))
    hole_i = next(q for q in geo["holes"]["pitch"] if q["hole_id"] == geo["pitch_idler_hole"])
    face_i = float(np.asarray(hole_i["opening"])[1] + np.asarray(hole_i["axis_out"])[1] * hole_i["seat_mm"])
    y_i1 = face_i - SEAT              # the strip sits SEAT off the case's idler-side face (its -y stop).
                                      # The servo comes down from above, past this face and the horn-side bosses.
    ix0, ix1 = PITCH_I_X[0], PITCH_I_X[1] + 2.0
    bx0, bx1 = PITCH_BAR_X
    # option C1 (owner M-grbg3h): no idler-side case screw; the strip stays as the case's -y stop and the bar's post
    strip_f = union2d(rect(ix0, ix1, zb, PITCH_I_Z[1]), rect(bx0 - PITCH_POST_W, ix1, zb, PITCH_BAR_Z[1]))
    I = prism(K.fillet_2d(strip_f, 1.5, r_inner=0.5, skip_xy=[(ix0, zb), (ix1, zb)]), 1, PITCH_I_Y0, y_i1, vr((ix0, ix1)), vr((ix0, ix1)), on_bed,
              "pitch mount strip")
    # the bar: its (y, z) side outline extruded across x, full height (PITCH_BAR_Z) along the case, stepping down 1 mm over its front end
    # so that end lies inside the strip's post (the post stays under the power supervisor's H4 nut): a bar 1 mm lower all along read the
    # FEM worst p99 2.24 against 2.46
    yb_ = y_i1 - 0.5
    side = poly((yb_, zb), (y_h0 + 0.5, zb), (y_h0 + 0.5, PITCH_BAR_Z[1]), (y_i1 + PITCH_BAR_STEP + 1.0, PITCH_BAR_Z[1]),
                (y_i1 + PITCH_BAR_STEP, PITCH_BAR_Z[1] - 1.0), (yb_, PITCH_BAR_Z[1] - 1.0))
    side = K.fillet_2d(side, 0.8, r_inner=0.8, skip_xy=[(yb_, zb), (y_h0 + 0.5, zb), (y_h0 + 0.5, PITCH_BAR_Z[1]), (yb_, PITCH_BAR_Z[1] - 1.0)])
    bar = prism(side, 0, bx0, bx1, R_CVX, R_CVX, lambda p: on_bed(p) or p[1] < y_i1 + 0.05 or p[1] > y_h0 - 0.05, "pitch mount bar")
    body = fuse_round(H, bar, "pitch mount bar into H", keep=on_bed)
    body = fuse_round(body, I, "pitch mount strip", keep=on_bed)
    env = [grown((hx0, y_h0, zb), (hx1, y_h1, PITCH_H_Z[1]), keep_y0=PAD_FACE_Y + 0.02),
           grown((ix0, PITCH_I_Y0, zb), (ix1, y_i1, PITCH_I_Z[1])),
           grown((bx0 - PITCH_POST_W, PITCH_I_Y0, zb), (ix1, y_i1, PITCH_BAR_Z[1])),
           grown((bx0, PITCH_I_Y0, zb), (bx1, y_h1, PITCH_BAR_Z[1]))]
    pads_h, cuts_h, sl_h, sc_h = _case_pads(geo, "pitch", geo["pitch_horn_holes"], y_h0, 1, "neck_pitch_mount", up,
                                            lambda h: _along(y_h1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_horn", into_x=bx0 + 0.5, rise=PITCH_BOSS_RISE, pocket=False)
    # (no head / press-tip pocket: the tubes end on the H plate's rear face, behind which there is nothing to cut but the anchor boss,
    # r 4.4 since the hardware set's washer pocket, whose -x end the r 4.1 pocket of the case+y.4 tube clipped into a 0.005 mm wedge; the
    # 8 mm press tip there meets the boss, the 6.0 mm tip lands clear of it)
    pads_i, cuts_i, sl_i, sc_i = [], [], [], []           # option C1: no idler-side case screw
    for k, pd in enumerate(pads_h + pads_i):
        body = fuse_round(body, pd, f"pitch mount boss {k}", r=PRESS_SEAM_R, keep=on_bed)
    # the bed outline (one tangent chain through the rounded seams) rounded per edge: the H plate's front edge over the pad
    # PITCH_PAD_BED_R, the bar's +x edge PITCH_BAR_BED_R, the other straight edges PITCH_BED_R; the arcs between (seams, the H plate's
    # end corners) change linearly from one to the other. (One radius over the chain, 0.9, closed the 1.8 mm bar's bed face to a line;
    # rounded on the H plate alone first, the bar's seam into it refused.)
    def bed_r(m):
        if abs(m[0] - bx1) < 0.05 and m[1] < y_h0:
            return PITCH_BAR_BED_R
        if abs(m[1] - y_h0) < 0.05:                       # the H plate's front edge: over the pad (+x of the bar) / beside the case
            return PITCH_PAD_BED_R if m[0] > bx1 else PITCH_BED_R
        if (abs(m[0] - bx0) < 0.05 or m[1] < y_i1 + 0.05 or m[1] > y_h1 - 0.35 or abs(m[0] - hx0) < 0.05
                or abs(m[0] - hx1) < 0.05):
            return PITCH_BED_R
        return None                                       # an arc: from its neighbours'
    body = _chain_fillet(body, [e for e in _cap_edges(body, 2, [zb]) if abs(e.center().X - bx1) < 0.05][0], bed_r, "pitch mount bed outline")
    ca, sa, sca, ba, ea, wa, land = _anchor(geo, [x for x, _ in ANCHOR_SITES[:2]], "neck_pitch_mount", up)
    for k, bs in enumerate(ba):
        body = fuse_round(body, bs, f"pitch mount anchor boss {k}", keep=on_bed)
    env += ea
    sol = cut(body, *cuts_h, *cuts_i, *ca)
    sol = finish(sol, "neck_pitch_mount", sl_h + sl_i + sa, up, zb, keep=lambda p: on_bed(p) or land(p))
    return Part("neck_pitch_mount", sol, "torso", "static", sl_h + sl_i + sa, sc_h + sc_i + sca, env,
                notes="U: horn-side arm on the case's +y face and over the chassis pad, idler strip on the -y face, bar between the servos; "
                      f"every member on the bed at z {zb}", washers=wa)


def yaw_mount(geo):
    up = PRINT_UP["neck_yaw_mount"]
    case = geo["yaw_case_box"]
    y0, y1 = case[0][1] - STATIC, case[1][1] + STATIC
    top_h = next(q for q in geo["holes"]["yaw"] if q["hole_id"] == geo["yaw_top_holes"][0])
    top_face = float(np.asarray(top_h["opening"])[2] + np.asarray(top_h["axis_out"])[2] * top_h["seat_mm"])
    bot_h = next(q for q in geo["holes"]["yaw"] if q["hole_id"] == geo["yaw_bottom_holes"][0])
    bot_face = float(np.asarray(bot_h["opening"])[2] + np.asarray(bot_h["axis_out"])[2] * bot_h["seat_mm"])
    band_top = geo["yaw_top_band_z"]
    YAW_TOP_Z1 = top_face + YAW_TOP_SLEEVE
    top_z0 = band_top + STATIC
    ty0 = min(y0, min(float(np.asarray(next(q for q in geo["holes"]["yaw"] if q["hole_id"] == l)["opening"])[1]) for l in geo["yaw_top_holes"]) - YAW_TOP_FRONT)
    bot_y1 = float(ANCHOR["pad"]["y_from_mm"]) - STATIC        # the bottom arm runs back to STATIC off the chassis pad
    y_f0 = PAD_FACE_Y + SEAT
    y_f1 = y_f0 + REAR_PLATE_T - SEAT
    xb0, xb1 = YAW_BAR_X                                    # the bar; its +x face is the bed (print up -x)
    # Rounded by construction: (1) the top arm and the bar as one L (x, z) outline extruded along y from the front into the flange;
    # (2) the flange, an (x, z) plate on the pad, 1 mm over the L's top so the L's end lies inside its front face; (3) the bottom arm,
    # a (y, z) outline extruded along x into the bar's -x face; (4) the bosses under the top arm's screws. The bed plane (x = xb1) and
    # the faces on the chassis deck (z = YAW_BOT_Z0) and the case (the bosses' clamp faces) keep their edges.
    keep = lambda p: p[0] > xb1 - 0.01 or p[2] < YAW_BOT_Z0 + 0.01
    on_bed = lambda p: p[0] > xb1 - 0.01
    top_y0 = ty0
    L_face = K.fillet_2d(union2d(rect(YAW_TOP_X0, xb1, top_z0, YAW_TOP_Z1), rect(xb0, xb1, YAW_BOT_Z0, YAW_TOP_Z1)), 1.0, r_inner=1.5,
                         skip_xy=[(xb1, YAW_BOT_Z0), (xb1, YAW_TOP_Z1), (xb0, YAW_BOT_Z0)])
    body = prism(L_face, 1, top_y0, y_f0 + 1.5, R_CVX, None, keep, "yaw mount L")
    fl_z1 = YAW_TOP_Z1 + YAW_FLANGE_OVER
    fl_face = K.fillet_2d(rect(YAW_FLANGE_X0, xb1, YAW_BOT_Z0, fl_z1), 2.0, skip_xy=[(xb1, YAW_BOT_Z0), (xb1, fl_z1)])
    flange = prism(fl_face, 1, y_f0, y_f1, R_CVX, R_CVX, keep, "yaw mount flange")
    body = fuse_round(flange, body, "yaw mount L into the flange", keep=keep)
    # the bottom arm: a plan (x, y) outline extruded along z (its clamp face under the case's step, its underside over the chassis deck),
    # its end in the bar; beside each sleeve a lobe on toward -x past the case's idler-side band (y YAW_BAND_Y, its underside 348.7 there)
    # and the front YAW_BOT_FRONT past the front sleeve to support the press counter spacer.
    ys = sorted(float(np.asarray(q["opening"])[1]) for q in geo["holes"]["yaw"] if q["hole_id"] in geo["yaw_bottom_holes"])
    yb0 = ys[0] - YAW_BOT_FRONT
    by0, by1 = YAW_BAND_Y[0] - STATIC - YAW_LOBE_R_IN, YAW_BAND_Y[1] + STATIC + YAW_LOBE_R_IN
    plan = union2d(rect(YAW_BOT_X0, xb0 + 0.5, yb0, bot_y1), rect(YAW_LOBE_X0, YAW_BOT_X0 + 1.0, by1, bot_y1),
                   rect(YAW_LOBE_X0, YAW_BOT_X0 + 1.0, yb0, by0))
    plan = K.fillet_2d(plan, 1.0, r_inner=YAW_LOBE_R_IN, skip_xy=[(xb0 + 0.5, yb0), (xb0 + 0.5, bot_y1)])
    bot = prism(plan, 2, YAW_BOT_Z0, bot_face - CLAMP, None, None, None, "yaw mount bottom arm")   # (its cap edges round with the rest
                                                                    # after the cuts: rounded first, their seam with the bar would not round)
    body = fuse_round(body, bot, "yaw mount bottom arm", keep=keep)
    env = [grown((YAW_TOP_X0, top_y0, top_z0), (xb1, y_f0, YAW_TOP_Z1)),
           grown((YAW_BOT_X0, yb0, YAW_BOT_Z0), (xb1, bot_y1, bot_face - CLAMP)),
           grown((YAW_LOBE_X0, by1, YAW_BOT_Z0), (YAW_BOT_X0, bot_y1, bot_face - CLAMP)),
           grown((YAW_LOBE_X0, yb0, YAW_BOT_Z0), (YAW_BOT_X0, by0, bot_face - CLAMP)),
           grown((xb0, top_y0, YAW_BOT_Z0), (xb1, y_f0, YAW_TOP_Z1)),
           grown((YAW_FLANGE_X0, y_f0, YAW_BOT_Z0), (xb1, y_f1, fl_z1), keep_y0=PAD_FACE_Y + 0.02)]
    pads_t, cuts_t, sl_t, sc_t = _case_pads(geo, "yaw", geo["yaw_top_holes"], top_z0, 1, "neck_yaw_mount", up,
                                            lambda h: _along(YAW_TOP_Z1, np.asarray(h["opening"]) + np.asarray(h["axis_out"]) * h["seat_mm"], np.asarray(h["axis_out"], float)),
                                            group="case_top", rise=YAW_BOSS_RISE)
    # bottom: the set tube (YAW_BOT_TUBE, 3 mm) from the case face to the arm's underside (YAW_BOT_Z0, flush), the head under the arm in
    # the chassis pocket (the deck is under it): the M2x6 engages 2.3 of the 2.8 mm modelled hole, as the shop 2.0 sleeve's M2x5 did with
    # its head in a counterbore 1.0 inside the arm (hardware set, T-nbjes7: no M2 x 5, no 2.0 x 3.0 sleeve)
    assert abs(bot_face - YAW_BOT_TUBE - YAW_BOT_Z0) < 0.006, (bot_face, YAW_BOT_Z0)
    pads_b, cuts_b, sl_b, sc_b = _case_pads(geo, "yaw", geo["yaw_bottom_holes"], bot_face - CLAMP, -1, "neck_yaw_mount", up,
                                            lambda h: YAW_BOT_TUBE, group="case_bottom", od=IDLER_SLEEVE_OD, round_bore=True,
                                            pocket=False)   # (round bores: a teardrop's flat roof met the old head pocket's floor in a
    # 0.08-0.12 mm edge, and pointed it thinned the wall to the arm's end)
    for k, pd in enumerate(pads_t):
        body = fuse_round(body, pd, f"yaw mount top boss {k}", r=PRESS_SEAM_R)
    ca, sa, sca, ba, ea, wa, land = _anchor(geo, [x for x, _ in ANCHOR_SITES[2:]], "neck_yaw_mount", up)
    for k, bs in enumerate(ba):
        body = fuse_round(body, bs, f"yaw mount anchor boss {k}", keep=keep)
    env += ea
    # (the bottom tube ends flush with the arm's underside: no press-tip pocket or run-out slot there any more; the 8 mm tip lands on the
    # flat underside)
    sol = cut(body, *cuts_t, *cuts_b, *ca)
    y_case = (geo["yaw_case_box"][0][1], geo["yaw_case_box"][1][1])

    def clamp_face(p):      # the bottom arm's clamp face under the case's step keeps its edges (a mating face; rounded, they thinned the
        return abs(p[2] - (bot_face - CLAMP)) < 0.05 and y_case[0] < p[1] < y_case[1] and p[0] < xb0   # boss walls by the band to 1.16)
    sol = finish(sol, "neck_yaw_mount", sl_t + sl_b + sa, up, -xb1, keep=lambda p: on_bed(p) or clamp_face(p) or land(p))
    return Part("neck_yaw_mount", sol, "torso", "static", sl_t + sl_b + sa, sc_t + sc_b + sca, env,
                notes="U: top arm on the case's horn-side face, bottom arm under its idler-side face, bar at the +x end, flange on the pad",
                washers=wa)


# ---------------------------------------------------------------------------------------------- the chassis pocket
def grown(lo, hi, g=STATIC, keep_y0=None):
    """A construction box of a mount grown g each way: the chassis pocket's cutter; a rear plate on the pad keeps its -y face
    on the pad (keep_y0) so the pocket never thins the pad."""
    lo, hi = np.asarray(lo, float) - g, np.asarray(hi, float) + g
    if keep_y0 is not None:
        lo[1] = keep_y0
    return lo.tolist(), hi.tolist()


def chassis_cutters(geo, mounts):
    """Solids cut out of the spine chassis: each servo case's box grown STATIC, each mount's construction boxes grown STATIC, a
    cylinder RUN round the yaw idler disc."""
    cut = []
    pad_y0 = float(ANCHOR["pad"]["y_from_mm"])
    (px0, px1), py1 = ANCHOR["pad"]["x_mm"], float(ANCHOR["face_y_mm"])
    # the pad's foot round stays whole: the mounts' boxes keep out of it (their members clear it, PITCH_PAD_BED_R)
    m_ = PAD_FOOT_R + 0.05
    foot = box(px0 - m_, px1 + m_, pad_y0 - m_, py1 + m_, PAD_FOOT_Z - 0.5, PAD_FOOT_Z + m_)
    for k, (lo, hi) in enumerate((geo["yaw_case_box"], geo["pitch_case_box"])):
        # the yaw case's box runs on to the chassis pad's front face: STATIC behind the case left a 0.14 mm skin of chassis in front of
        # the pad (walls 0.05 mm, T-ehaxks round 3)
        y1 = max(hi[1] + STATIC, pad_y0) if k == 0 else hi[1] + STATIC
        cut.append(box(lo[0] - STATIC, hi[0] + STATIC, lo[1] - STATIC, y1, lo[2] - STATIC, hi[2] + STATIC))
    for m in mounts:
        for lo, hi in m.envelope:
            b_ = box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            if lo[2] < PAD_FOOT_Z + m_ and hi[2] > PAD_FOOT_Z - 0.5:
                b_ = K.largest(K.boolean("cut", b_, [foot]))
            cut.append(b_)
        for sc in m.screws:                                   # head + driver path out of the screw's head side: 6 mm
            a = np.asarray(sc["axis_out"], float); o = np.asarray(sc["opening"], float) + a * sc["stack_mm"]
            cut.append(K.cyl(o, o + a * 6.0, sc["head_dia_mm"] / 2 + STATIC))
    iz = geo["yaw_idler_z"]
    cut.append(K.cyl((geo["ax"], geo["ay"], iz[0] - RUN), (geo["ax"], geo["ay"], iz[1]), YAW_IDLER_CLEAR_R))
    # between the bar's pocket and that clearance the deck (z 347.5) and its two ribs' ends (y -3.2 .. -3.1, 0.7 .. 1.5) were left as an
    # island whose ceiling (print up -z) no edge held (5.2 mm2, T-ehaxks round 4): the clearance's floor runs on to the bar's pocket there
    x0 = PITCH_BAR_X[1] + STATIC
    cut.append(box(x0, geo["ax"] - 6.0, -3.3, 1.6, iz[0] - RUN, iz[1]))
    return cut


CUT_EDGE_R = (0.4, 0.75)   # convex / concave round of the sharp edges the pocket cut leaves in the chassis (the chassis' own EDGE_R)
CUT_EDGE_R_SMALLER = (0.25, 0.4)   # tried on the edges the full radius refuses


def _on_cutters(m, cutters, tol=2e-3):
    """True when the point m lies on the surface of one of the cutters (an edge the cut made); cutters: [(solid, lo, hi)] with
    their bounding boxes."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_ON
    from OCP.gp import gp_Pnt
    p = None
    for c, lo, hi in cutters:
        if np.any(m < lo - 0.01) or np.any(m > hi + 0.01):
            continue
        if p is None:
            p = gp_Pnt(*map(float, m))
        if BRepClass3d_SolidClassifier(c.wrapped, p, tol).State() == TopAbs_ON:
            return True
    return False


def _try_fillet(sol, items):
    try:
        out = K.fillet_edges(sol, items)
    except Exception:  # noqa: BLE001  (OCC raises Standard_Failure for some edge sets)
        return None
    return out if out is not None and len(out.solids()) == 1 else None


def round_cut_edges(sol, cutters, radii=CUT_EDGE_R, log=print):
    """The sharp edges the pocket cut made (midpoint on a cutter's face) rounded radii (convex, concave): all in one OCC call, else
    in halves recursively (a refused group splits until single edges), then the refused single edges once more at
    CUT_EDGE_R_SMALLER. Edges OCC refuses at both stay sharp and are returned."""
    cb = []
    for c in cutters:
        bb = c.bounding_box()
        cb.append((c, np.array([bb.min.X, bb.min.Y, bb.min.Z]), np.array([bb.max.X, bb.max.Y, bb.max.Z])))
    lo = np.min([q[1] for q in cb], axis=0) - 0.1
    hi = np.max([q[2] for q in cb], axis=0) + 0.1
    inside = lambda m: bool(np.all(m > lo) and np.all(m < hi))

    def cands(s):
        return [(e, cv) for e, cv in K.sharp_edges(s, where=inside) if _on_cutters(K.edge_mid(e), cb)]

    def mids(es):
        return {tuple(np.round(K.edge_mid(e), 2)) for e, _ in es}

    def rad(cv, rr):
        return rr[0] if cv else rr[1]

    refused = []

    def run(s, group, rr):
        out = _try_fillet(s, [(e, rad(cv, rr)) for e, cv in group])
        if out is not None:
            return out, []
        if len(group) == 1:
            return s, list(group)
        h = len(group) // 2
        s, bad1 = run(s, group[:h], rr)
        # the solid changed: find the second half's edges again by their midpoints
        want = mids(group[h:])
        rest = [(e, cv) for e, cv in cands(s) if tuple(np.round(K.edge_mid(e), 2)) in want]
        s, bad2 = run(s, rest, rr) if rest else (s, [])
        return s, bad1 + bad2

    es = cands(sol)
    n0 = len(es)
    sol, bad = run(sol, sorted(es, key=lambda t: tuple(K.edge_mid(t[0]))), radii)
    if bad:
        want = mids(bad)
        again = [(e, cv) for e, cv in cands(sol) if tuple(np.round(K.edge_mid(e), 2)) in want]
        sol, bad = run(sol, again, CUT_EDGE_R_SMALLER) if again else (sol, bad)
    left = cands(sol)
    log(f"chassis pocket: rounded the cut's sharp edges {n0} -> {len(left)} left sharp, valid {sol.is_valid}")
    for e, cv in left:
        refused.append((np.round(K.edge_mid(e), 2).tolist(), "convex" if cv else "concave"))
    return sol, refused


def cut_chassis(src_step, cutters, round_cut=True):
    from build123d import import_step
    ch = max(import_step(str(src_step)).solids(), key=lambda s: s.volume)
    out = K.largest(K.boolean("cut", ch, cutters))
    print(f"chassis pocket: {ch.volume - out.volume:.1f} mm3 removed ({ch.volume:.0f} -> {out.volume:.0f} mm3)", flush=True)
    # The cut's own edges rounded (T-ehaxks round 5; round 4 left them sharp after the chassis FEM went 4.14 -> 4.01 with them rounded,
    # which the lead accepted: still about 4x margin)
    if round_cut:
        out, refused = round_cut_edges(out, cutters)
        for m, kind in refused:
            print(f"  left sharp: {kind} edge at {m}", flush=True)
    return ch, out


# ---------------------------------------------------------------------------------------------- files
def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(name, shape, closed=True):
    """STEP + closed surface mesh (npz) of a solid or compound; returns the file facts of a manifest record."""
    from build123d import Compound, Solid, export_step
    PARTS.mkdir(parents=True, exist_ok=True)
    step = (PARTS / f"{name}.step").resolve()
    export_step(shape, str(step))
    tm = None
    if closed:
        try:
            from surface_mesh import step_to_closed_mesh
            import trimesh
            tm = step_to_closed_mesh(step, 0.8)
            if not tm.is_watertight:
                tm = None
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: gmsh surface mesh failed ({str(exc)[:60]}); OCC tessellation used", flush=True)
    if tm is None:
        import trimesh
        from build123d import export_stl
        stl = (PARTS / f"{name}.stl").resolve()
        export_stl(shape, str(stl), tolerance=0.03, angular_tolerance=0.2)
        tm = trimesh.load(stl, force="mesh", process=True); stl.unlink()
    v, f = np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64)
    npz = (PARTS / f"{name}.npz").resolve()
    np.savez_compressed(npz, vertices=v, faces=f)
    sols = list(shape.solids())
    return dict(native_step=str(step.relative_to(ROOT)), native_step_sha256=_sha(step), mesh=str(npz.relative_to(ROOT)),
                mesh_sha256=_sha(npz), mesh_units="mm", bounds_mm=[v.min(0).round(3).tolist(), v.max(0).round(3).tolist()],
                native_solid_count=len(sols), native_validity=[bool(s.is_valid) for s in sols],
                volume_mm3=round(float(sum(s.volume for s in sols)), 2))


def build_all(geo):
    parts = [post(geo), lifter(geo), lifter_clip(geo), bearing(geo), collar(geo), collar_cap(geo), arm(geo, "horn"), arm(geo, "idler"),
             push_link(geo), head_u(geo), yaw_mount(geo), pitch_mount(geo)]
    return {p.name: p for p in parts}
