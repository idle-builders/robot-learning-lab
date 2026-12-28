"""The hand drive's layout in the right forearm (body frame, mm; the left side is the x mirror). One source for both builders that
place it: robot/body/hand/hand.py (servo, spool, lines, whiffletree bars, pins, case screws) and robot/body/arm/stage4_y.py (stage 4's
tines and front beam on the servo's top end, the wrist block on its bottom end). Owner 2026-12-09 (T-zv3tby, M-95qqe6): the hand
closes on one catalog Waveshare / Feetech ST3215 12 V (robot/actuators/catalog.yaml feetech-st3215-c018) mounted inline as forearm
structure: stage 4 (elbow fork) screws to one end of its case, the wrist block (palm, cover mounts) to the other.

  servo     along the forearm, output end up, output axis along +x (horn lateral, idler medial). Stage 4's four tines (two per
            face, either side of the horn / idler) take the case's upper M2 holes, the wrist block's four legs its lower ones
  spool     printed, on the aluminium horn: clamped by a centre screw into the shaft, driven by its four printed pegs in the horn holes; the
            main line winds on its hub (SPOOL_R)
  route     the main line leaves the spool's top toward the front (-y), turns along -x round PIN_A (vertical) and down round PIN_B
            (along y), both pressed into stage 4's front beam, to the centre of bar 2
  bars      a two-bar whiffletree in the gap in front of the case: bar 2 (main line at its centre) carries the thumb line at its
            lateral end and bar 1 at its medial end (BAR_PIN); bar 1 carries the two finger lines. Thumb T/2, each finger T/4, and
            every digit closes until it meets something
  lines     each digit line leaves the paw through its exit sleeve, crosses the palm cavity to its LINE_HOLES sleeve in the wrist
            deck (the bend is on that steel) and rises to its bar (BAR_HOLES; the finger lines lean 2.6 mm forward)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SERVO = "ST3215"                         # robot/actuators/interfaces/standard-parts.json motors.ST3215 (frame: output axis +y through
                                         # (x -25.5, z 0); case x -35.61 .. 9.61)

# ---- servo placement: body = R @ servo + T. servo x -> -z (output end up), servo y -> +x (horn lateral), servo z -> -y
SERVO_XS = 144.6                         # body x of the servo frame's origin (hole strips: +y face x 151.0, -y face x 119.0)
SERVO_Y0 = -2.25                         # body y of the output axis (case y -14.61 .. 10.11): the front gap holds the bars, the back
                                         # 187 cover nut stays 1.1 behind the case
SERVO_TOP_Z = 197.0                      # case top (servo x -35.61); stage 4's arc bar starts at z 198.9
SERVO_R = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
SERVO_T = np.array([SERVO_XS, SERVO_Y0, SERVO_TOP_Z - 35.61])


def servo_T():
    M = np.eye(4); M[:3, :3] = SERVO_R; M[:3, 3] = SERVO_T
    return M


def to_body(p):
    return SERVO_R @ np.asarray(p, float) + SERVO_T


def case_holes():
    """The case's 8 M2 holes in the body frame: {hole_id: (opening, axis_out, face)} from the interface definitions."""
    d = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"][SERVO]
    return {h["hole_id"]: (to_body(h["opening_mm"]), SERVO_R @ np.asarray(h["axis_out"], float), h["face"])
            for h in d["mount_holes"] if h["member"] == "case"}


AXIS = to_body((-25.5, 0.0, 0.0))        # output axis point
FACE_LAT = SERVO_XS + 6.4                # +y hole strips (the case's face round its M2 holes; the horn end of the face is at 4.9,
                                         # its middle bulges to 7.5 over |servo z| <= 6.5, servo x -15 .. 9.6)
FACE_MED = SERVO_XS - 25.6               # -y hole strips (the middle bulges to -27.5 over |servo z| <= 9.3, servo x -9.5 .. 5.2)
HORN_FACE = SERVO_XS + 9.6               # aluminium horn's outer face (r 9.6)
DISC_CLEAR = 10.3                        # the tines' window round the horn / idler / spool base (about the output axis)
UPPER_Z = float(to_body((-17.2, 0.0, 0.0))[2])      # upper M2 holes (both faces)
LOWER_Z_LAT = float(to_body((3.5, 0.0, 0.0))[2])    # lower M2 holes, +y (horn) face
LOWER_Z_MED = float(to_body((7.25, 0.0, 0.0))[2])   # lower M2 holes, -y (idler) face
CASE_BOTTOM_Z = float(to_body((9.61, 0.0, 0.0))[2])
CASE_Y = (SERVO_Y0 - 12.36, SERVO_Y0 + 12.36)
HOLE_DY = 10.25                          # the M2 holes' offset either side of the axis (servo z +-10.25)
CASE_SCREW = "ISO 7380-1 M2"             # through the tine / leg and its 3.5 x 2.1 set tube into the plastic case
CASE_SCREW_L = 6.0                       # every case screw M2x6. The case's tap depth is published nowhere (the vendor CAD draws
                                         # 1.4 / 2.8 mm); the SO-101 arm (TheRobotStudio/SO-ARM100, SO101 Assembly.step, same SCS215
                                         # case CAD) drives its M2x6 motor screws through 2.0-2.2 mm plates 3.54-3.69 mm into it.
                                         # The head pockets below keep ours at 3.75 at every hole (until the hardware set 3.25 at 6
                                         # holes, 3.75 at the two thin lateral legs)
HEAD_POCKET = {("upper", "lat"): 1.5, ("upper", "med"): 1.0, ("lower", "med"): 1.0, ("lower", "lat"): 0.0}
                                         # head seat sunk into the tine / leg's outer face (mm); what is left under it is a set tube
                                         # length (hardware set, T-nbjes7: 2 mm everywhere, the pockets 0.5 deeper than with the
                                         # shop 2.5 sleeves)
HEAD_POCKET_R = 2.0                      # ISO 7380-1 M2 head r 1.75
CASE_SLEEVE = (1.75, 1.05)               # 3.5 x 2.1 set tube (M2, hardware-set.json; was the shop 3.0 x 2.1)
SEAT_GAP = 0.05                          # printed seat faces off the case's hole strips
TINE_T = {"lat": 3.5, "med": 3.0}        # stage 4's frames on the horn (lateral) / idler (medial) face (x)
LEG_T = {"lat": 2.0, "med": 3.0}         # the wrist block's legs: the lateral ones thinner, the cover narrows toward the wrist
                                         # (2.4 touched both covers, 0.4-0.5 mm3 at z 149.7)


def faces_x():
    """x spans on the two case faces: {face: ((tine x0, x1), (leg x0, x1), seat x)}."""
    lat0, med1 = FACE_LAT + SEAT_GAP, FACE_MED - SEAT_GAP
    return {"lat": ((lat0, lat0 + TINE_T["lat"]), (lat0, lat0 + LEG_T["lat"]), lat0),
            "med": ((med1 - TINE_T["med"], med1), (med1 - LEG_T["med"], med1), med1)}


def case_screw_seats():
    """[(hole_id, opening, axis_out, head face x, 'upper' | 'lower', face)]: each case M2 hole and where its screw head seats (the
    floor of its HEAD_POCKET in the outer face of stage 4's tine or the wrist block's leg)."""
    out = []
    fx = faces_x()
    for hid, (o, ax, face) in case_holes().items():
        which = "upper" if o[2] > AXIS[2] - 20.0 else "lower"
        f = "lat" if face == "+y" else "med"
        (t0, t1), (l0, l1), _ = fx[f]
        x0, x1 = (t0, t1) if which == "upper" else (l0, l1)
        pk = HEAD_POCKET[(which, f)]
        out.append((hid, o, ax, x1 - pk if f == "lat" else x0 + pk, which, f))
    return out

# ---- spool on the horn
SPOOL_R = 5.0                            # groove radius: 13.1 mm of main line in 150 deg; 111 N on the line needs 0.56 N m (the
                                         # torque limit; rated 0.98, stall 2.94 at 12 V)
SPOOL_BASE_R, SPOOL_BASE_T = 9.6, 2.0    # base flange on the horn face (the four pegs on it)
SPOOL_GROOVE_W = 1.6
SPOOL_LIP_R, SPOOL_LIP_T = 6.5, 1.4      # outer flange (1.0 left a 0.42 wall by the line anchor)
GROOVE_X = HORN_FACE + SPOOL_BASE_T + SPOOL_GROOVE_W / 2
LINE_Z = float(AXIS[2] + SPOOL_R)        # the main line's height from the spool top to PIN_B
SPOOL_PEGS = [(-32.5, 0.0), (-25.5, -7.0), (-25.5, 7.0), (-18.5, 0.0)]   # horn holes ST3215.horn+y.1 .. .4 (servo x, z): M3 taps, 2.5 bore, 2.5 deep
SPOOL_PEG_R, SPOOL_PEG_L = 1.2, 2.2      # printed pegs in them (owner 2026-12-26: no 2.5 mm pin in the hardware set), 0.05 per side, 0.3 off the case
CENTRE_SCREW = "ISO 7380-1 M3x10"        # through the spool's hub into the shaft (replaces the horn's own centre screw)

# ---- whiffletree bars in the front gap (planes normal to y)
BAR_T2, BAR_T1, BAR_H = 2.6, 2.0, 10.5   # thickness (y) of bar 2 / bar 1, height (z): 2.2 x 8.0 gave bar 2 a p99 strength ratio
                                         # of 1.08 at 111 N, 2.2 x 10.5 gave 1.27 (bar 1 4.08)
BAR2_Y, BAR1_Y = -17.0, -19.7            # bar mid-planes (bar 2 1.09 in front of the case, bar 1 0.4 in front of bar 2)
THUMB_X = 146.0                          # thumb line on bar 2's lateral end
BAR1_X = 125.5                           # bar 1's pivot on bar 2's medial end
FINGER_HALF = 3.5                        # finger lines on bar 1, either side of its pivot
BAR_END = 3.0                            # bar material beyond each line / pin
MAIN_X = 0.5 * (THUMB_X + BAR1_X)        # main line at bar 2's centre (equal arms: thumb T/2, bar 1 T/2)
BAR_Z0_OPEN = 163.0                      # bars' underside at open (the cover pads end at 160.76)
BAR_PIN_R, BAR_PIN_L = 1.0, 8.0          # ISO 2338 2 m6 x 8 through bar 2 and bar 1 at bar 1's pivot: its rear end (here) 0.5 past bar 2,
BAR_PIN_Y1 = 0.5 * (BAR1_Y + BAR2_Y) + 2.9   # 0.9 off the case, its front end 2.7 out of bar 1, 0.85 off the cover at the fist (hardware-set.json: no shorter 2 mm pin)
BAR_HOLES = {"thumb": (THUMB_X, BAR2_Y), "finger_front": (BAR1_X - FINGER_HALF, BAR1_Y), "finger_back": (BAR1_X + FINGER_HALF, BAR1_Y)}
DECK_Y = -17.0                           # the deck sleeves under the bars: the front finger's line from its paw exit clears the palm
                                         # only behind y -17.5 (at y -19.6 it ran 8-45 samples through palm material); the finger lines
                                         # lean 2.6 mm forward over their 30 mm rise to bar 1
DECK_X = {"thumb": THUMB_X - 1.0}         # the thumb's deck sleeve 1 mm in from its bar hole (at x 146 it left 0.08 mm to the palm
                                         # skin, at 144 its line ran 0.04 mm from the wrist block's front pad)
LINE_HOLES = {k: (DECK_X.get(k, x), DECK_Y) for k, (x, _) in BAR_HOLES.items()}   # wrist deck sleeves (x, y)
DECK_SLEEVE = (1.75, 1.05)               # 3.5 x 2.1 set tube (M2, hardware-set.json) in the deck: the line bends on its steel rim

# ---- the turns: two ISO 2338 3 m6 pins pressed into stage 4's front beam (3 mm: each carries up to 157 N, the two line runs at 90 deg)
PIN_R = 1.5
PIN_A = (GROOVE_X - PIN_R, BAR2_Y + PIN_R)        # vertical (x, y): the line from the spool (along -y) turns along -x
PIN_B = (MAIN_X + PIN_R, LINE_Z - PIN_R)          # along y (x, z): the line turns down to bar 2's centre
BEAM_Z = (LINE_Z + 1.6, 198.6)           # the front beam over the line (z)
BEAM_Y = (BAR1_Y - BAR_T1 / 2, CASE_Y[0] - 0.5)    # .. in front of the case (y)
PIN_A_Z = (LINE_Z - 5.0, LINE_Z + 5.0)            # ISO 2338 3 m6 x 10, its top 3.4 mm in the beam (blind, pressed from below)
PIN_B_Y = (BEAM_Y[0] - 5.0, BEAM_Y[0] + 5.0)      # ISO 2338 3 m6 x 10 through the beam's lug, 1.3 past the line's plane, 5 out of its front
