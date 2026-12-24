"""Stage 4 (right forearm: elbow STS3250 -> the hand servo's top end) and the wrist block (the hand servo's bottom end -> palm), as
design-kit pieces (concept T-stage4-y; inline hand servo owner 2026-12-09, T-zv3tby M-95qqe6):

  fork     two flat cheeks gripping the elbow servo from both sides: the horn cheek (medial, 4.98 thick, M3x8 ISO 7380 on an
           ISO 7092 washer on a 4.5 x 3.1 x 4 set tube in a 0.98 recess, as the blue U's roll horn arm) and the idler cheek
           (lateral, 3.49, M3x6 on a washer on a 4.5 x 3.1 x 3 set tube in a 0.49 recess, as the blue U's roll idler arm); each
           a 2D-rounded hub + fan (KC.hub_fan) about the elbow axis, extruded along x
  bar      one arc bar under the servo, concentric with the elbow axis (BAR_R .. BAR_R + BAR_T over BAR_PHI), from cheek to
           cheek: it hugs the axis, so the gap to the case stays constant over the elbow range
  frames   the hand servo (ST3215, drive_layout.py) stands under the bar along the forearm, output end up: on each of its two
           faces a frame of two tines either side of the horn / idler, each on one of the case's upper M2 holes (3.5 x 2.1
           set tube, ISO 7380 M2 into the plastic case), joined over the window round the output axis and up into the bar
  beam     across the two front tines over the main line: pin A (vertical) in its lateral end, pin B (along y) in a lug under
           it, the two turns of the main line on its way from the spool to the whiffletree
The wrist block (a separate part) sits on the palm: the floor (COL_FLOOR) with the 4 palm sleeves and their M3 nuts in two
twin-nut slots, the forearm covers' four mounts (stepped pads, nuts in hex pockets), a well open to the top (the nuts go in
from above before the servo), and four legs up the case's faces to its lower M2 holes. Its body is round by design
(wrist_block.py, owner 2026-12-20); here its interfaces and hardware.
Stage 4's body is round by design too (forearm.py, owner 2026-12-21: the fork, frames and beam each rounded, then their joins,
no search); here its interfaces and hardware holes. Print stage 4 on its
horn cheek's outer face (up +x on R, -x on L) and the wrist block on its palm face (up +z). Body frame, mm.

Built for the body by shoulder_clevis.py build (both sides, L = mirror x) and applied by its manifest (horn / idler screws from
the defined holes, cover screws and nuts and the wrist screws from the report's `sleeves` / `nuts`; the case screws come from
hand.py). Run alone it writes a study copy to .cache/work/stage4-y/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body/arm"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
import shoulder_clevis as SC  # noqa: E402
from shoulder_clevis import KC, _bool, largest  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body/hand"))
import drive_layout as DL  # noqa: E402  (the hand drive: line holes, redirect pin, main-line hole, servo ear shelves)
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  (the body's hardware set: tube lengths, the M3 washer)

OUT = ROOT / ".cache/work/stage4-y"

# ---- elbow servo interface (STS3250 defs, placed with SC.servo_transforms)
HORN_ARM_T = SC.HORN_ARM_T              # horn cheek 4.98 thick, as the blue U's roll horn arm (strength pass: the 2.49 cheek
                                        # bent out of plane at its hub-to-fan neck, recovery_4kg_1p5g PAHT-CF 0.75)
# Hardware set (T-nbjes7, owner 2026-12-14), as the blue U's roll horn / idler arms (SC.ROLL_HORN_TUBE / ROLL_IDLER_TUBE): each
# cheek keeps its thickness; a set tube runs from the horn / idler face to the floor of a recess in the cheek's outer face as
# deep as the tube's recess (a disc SC.RECESS_DISC_R about the elbow axis and a lobe SC.RECESS_LOBE_R round each tube, room for the
# press tool's 8 mm tip), an ISO 7092 M3 washer on the tube, the head on the washer. Horn: 4 + 0.5 = stack 4.5 (was the shop
# 5.0 sleeve, no washer: M3x8 kept, its tip 0.5 nearer the elbow case), idler: 3 + 0.5 = 3.5 as before (M3x6 kept)
HORN_TUBE = HS.tube("M3", HORN_ARM_T)   # 4.5 x 3.1 x 4, recess 0.98
IDLER_T = 3.49                          # idler cheek thickness (SC.IDLER_ARM_T)
IDLER_TUBE = HS.tube("M3", IDLER_T)     # 4.5 x 3.1 x 3, recess 0.49
M3_WASHER = HS.load()["washers"]["sizes"]["M3"]   # ISO 7092 M3: 3.2 / 6.0 x 0.5
HORN_SLEEVE = (2.25, 1.55, HORN_TUBE["length"])
HORN_SCREW = "M3x8 ISO 7380 on an ISO 7092 washer"
IDLER_SLEEVE = (2.25, 1.55, IDLER_TUBE["length"])
FACE_OFF = SC.HORN_FACE_OFF             # printed seat faces stand this far off the horn / idler faces
HUB_R = 12.0                            # cheek hub radius: bolt circle 7 + sleeve 2.25 + 2.75 wall (kit, KC.hub_radius)
ROCKER_R = 3.25                         # horn cheek: the central rocker M3x6 head (dk 5.7) passes clear (as S3_ROCKER_R)
IDLER_CENTRE_R = 3.45                   # idler cheek: clear of the case's centre boss (to x 155.03, r <= 3.0): 0.45 mm, as the
                                        # blue U (shoulder_clevis IDLER_CENTRE_R); it cannot grow: 1.3 mm wall to the r 7 sleeves
CENTRE_TOP = 3.5                        # both centre holes' teardrop roofs cut flat 3.5 above the axis: a 1.25 mm bridge to the top
                                        # sleeve bore at r 4.75 (3.85 left 0.90; the full apex 4.6 / 4.9 left 0.26 or nothing); still
                                        # clear of the rocker head (r 2.85) and the case's centre boss (r <= 3.0) by 0.65 / 0.5
LOW_SLEEVE_TOP = 2.3                    # the lower sleeve bores' (below the axis) teardrop roofs cut flat 2.3 above their centre
                                        # (a 1.3 mm bridge): the full apex (3.18) left 0.47 / 0.68 mm (idler / horn) to the centre
                                        # hole at r 3.45 / 3.25; now 1.25 / 1.45 (>= 2 lines of 0.62)
PALM_BED_CHAMFER = 0.3                  # 45 deg entry chamfer of the palm sleeve bores on the bed (elephant foot), as BED_CHAMFER
# ---- arc bar about the elbow axis (phi 0 = straight down, + toward +y / back)
BAR_R, BAR_T = 15.9, 5.0                # inner radius (case reaches r 14.3 over phi -20..120: 1.6 gap), thickness (strength pass:
                                        # 4.0 -> 5.0 for the horn cheek-bar root at the bar's back end, the peak of
                                        # recovery_4kg_1p5g once the cheek was 4.98; outer r 20.9 stays >= 2.0 from the covers)
BAR_PHI = (-21.0, 38.0)                 # span; the front end was -14 (T-8xkzgx: the horn cheek's waist, local strength ratio 1.12 -> 1.56;
                                        # the gaps to the elbow case (1.6) and the covers over 0 .. 95 deg do not change)
COL_FLOOR = 3.5                         # the wrist block's floor (was the 1.0 palm sleeve + the 2.4 wrist nut + 0.1)
PALM_Z = 138.76                         # palm_lower top (138.71) + 0.05
PALM_HOLES = [(128.0, -3.0), (128.0, 5.0), (135.0, -3.0), (135.0, 5.0)]   # current wrist sleeves (kept)
PALM_SLEEVE_L = HS.tube("M3", 2.0)["length"]   # 4.5 x 3.1 x 2 set tube from the bed face up; the wrist nut seats on its top end
# The wrist screws (shoulder_clevis.py WRIST_SCREW, M3x10 from below through the palm) end in ISO 4032 M3 nuts in the floor,
# one per palm sleeve (the floor stays one 3.5 pad). Hardware set (T-nbjes7): the set's shortest M3 tube is 2 (was the shop 1.0),
# so each nut stands 1.0 higher, its top WRIST_NUT_TOP above the floor face in the open well (the slot walls still hold its lower
# 1.5 mm); the M3x10 then reaches 1.55 past the nut (was 2.55). Nuts 7 mm apart in x leave 0.3
# mm between two hex pockets (corners along x) or 1.2 (flats along x), so each y row is one slot over both nuts: flats normal
# to y (the slot walls stop them turning), the hull of their two hexes, open up into the column. Above the floor face the
# back 178 cover nut (y >= 7.75 from z 142.6) leaves no room for a raised nut boss, hence sunk. The nuts go down the column
# before stage 4 meets the elbow servo, as the cover nuts.
WRIST_NUT_TOP = -0.9                    # nut top below the floor face (< 0: above it; was 0.1 with the 1.0 shop sleeve)
# ---- forearm-cover mounts (screw axes and cover unchanged): (name, z, y of the cover sleeve end = the pad's seat face, shop
# sleeve length, sleeve od, y of the screw head's bearing face on the cover). The nut seats on the sleeve's inner end.
COVER_X = 138.0
COVER = [("front_178", 145.76, -18.15, 2.0, 4.5, -22.15), ("front_187", 154.76, -22.25, 4.0, 4.5, -25.25),
         ("back_178", 145.76, 11.65, 2.0, 4.5, 15.65), ("back_187", 154.76, 15.65, 2.0, 4.5, 18.65)]
# Hardware set (T-nbjes7): every pad tube a set 4.5 x 3.1 length (2 / 3 / 4 / 6 / 8). The 178s 1.5 -> 2 (each nut 0.5 further in,
# the M3x10 1.6 past it, was 2.1), the front 187 4.0 x 3.1 x 4 -> 4.5 x 3.1 x 4 (bore r 2.0 -> 2.25). The back 187 1.0 -> 2 moves
# its nut 1.0 toward the hand servo's case: with the head where it was no set length fits (M3x8 0.4 short of the nut's far face,
# M3x10 0.46 into the case), so its head goes 1.0 further into the cover (19.65 -> 18.65, the cover's own tube 4 -> 3, 2.1 under
# the skin): M3x8 0.6 past the nut as before, the tip 0.54 off the case (was 1.54)
# (the 187 sleeves were 5.0 / 5.0 in the column: with the hand servo's case in the block's well, the front one is 4.0 (M3x10, tip
# 0.64 off the case) and the back one 1.0 (M3x8, nut 2.1 and tip 1.5 off the case))
# head faces set so the forearm cover's own sleeve (pad seat face .. head face, arm_shell.py) is a shop M3 4.5 x 3.1 length:
# front 4.0 / 3.0, back 4.5 / 4.0 (were 4.094 / 3.277 / 4.592 / 3.876 tube cuts at -22.244 / -25.527 / 16.242 / 19.526); the
# front 187 head goes in (it stood 0.07 under the skin), the back 187 out 0.12 (1.1 under the skin). Hardware set (T-nbjes7): the
# cover tubes are 4.5 x 3.1 x 2 / 3 / 4 / 6 / 8 only, so the back 178 head goes 0.5 further in (16.15 -> 15.65, its cover tube 4.5 -> 4,
# the M3x10 tip 2.1 past the nut, 0.9 short of the nut pocket's end)
# (178: the 1.5 sleeve, the flange between seat face and nut pocket 1.5 >= 2 lines; with the 1.0 sleeve it was 1.0)
# the cover's own bosses (measured on R_fore_*_hard_cover): two 9 x 9 blocks per side, x 133.5..142.5, the 178 face
# z 141.26..150.26, the 187 face z 150.26..159.26; between them the cover steps (an up face at z 150.26 from the 178 face out
# to the 187 face). The pad copies the step 0.5 mm higher (PAD_STEP_Z); its seats reach 1.5 past the cover blocks in x and
# above (PAD_X, PAD_TOP_Z), the 178 seat runs down to the bed. Hardware set (T-nbjes7): at + 1.15 the back 187 nut pocket's
# lower hex corner (z 151.41, the nut 1.0 nearer the case on its 2 mm tube) lay on the step over y 11.65 .. 13.65, a 0.06 mm
# skin (6 mm2 under one line); at + 0.5 it stands 0.65 over the step, the 187 sleeve bores 1.75
COVER_STEP_Z = 150.26
PAD_GAP = 1.5
PAD_STEP_Z = COVER_STEP_Z + 0.5
PAD_TOP_Z = 159.26 + PAD_GAP
PAD_X = (133.5 - PAD_GAP, 142.5 + PAD_GAP)
NUT_T = 2.4                             # ISO 4032 M3 nut height
NUT_AF, NUT_GAP = 5.5, 0.15             # M3 hex nut across flats, pocket clearance per side
M3_CLEAR = 1.7
FORK_ROOT_R = (2.0, 1.5)                # cheek-bar roots (horn side, idler side): larger where the load enters (the horn carries
                                        # the stage; recovery_4kg_1p5g peaked in the horn root at the bar's back end); 2.0 reaches
                                        # r 15.88 at the case's horn-side face (x 119.33; case r 14.3 there: 1.58 gap)
SLOT_CORNER_R = 0.5                     # wrist nut slots: plan corners (2D)
# ---- the hand servo's ends (DL: the ST3215 placement): stage 4's frames on its top end, the wrist block's legs on its bottom end
SEAT_GAP, TINE_T, LEG_T = DL.SEAT_GAP, DL.TINE_T, DL.LEG_T
TINE_OUT = (14.5, 13.5)                 # the tines end this far from the output axis, front (forearm.py: the back one now
                                        # tangent to its pad)
PIN_PRESS = 0.02                        # the line pins' holes undersize (pressed)
PIN_WALL = 1.2
PIN_B_TOP = 1.7                         # pin B's teardrop roof cut flat this far over its axis (its flared mouth clears the lug's root)
BEAM_MAIN_X = (121.0, 151.05)           # the beam's full depth (y BEAM_Y); medial of it a link back to the front medial tine
BEAM_MED_Y0 = -17.5                     # (the cover's front-medial corner)
BEAM_LAT_Y = (-18.8, -12.0)             # its lateral end round pin A, back to the front lateral tine (the case's top end is at
                                        # x <= 149.5 there)
LUG_HALF, LUG_LINE_GAP = 3.0, 0.8       # pin B's lug: half width (x), gap to the main line's plane
WB_NARROW = ((122.0, 144.5), (-16.0, 9.4), 3.0)    # the block's foot (in the palm's pocket): stage 4's old floor outline;
                                        # its front face runs up to the slab (wrist_block.py)
WB_FLARE_Z = (140.6, 150.0)             # foot -> the slab's outline (45 deg at the lateral side; at 149.5 the slab's lateral
                                        # corners came 0.1 mm into the forearm covers)
CASE_GAP = 0.5
# The medial legs need no cut round the case's -y bulge: on the case CAD (R_hand_ST3215_case) the bulge starts at z 157.2 at
# the hole strips (157.5 at its face; |y - y0| 9.0 .. 9.2), a mm above DL.BULGE_MED's box (servo x 5.2, z 156.19), and the legs'
# arcs (wrist_block.py LEG_R round the lower holes, top z 157.14) keep 0.35 mm from it. The box cut (0.5, then 0.15 round DL.BULGE_MED) left a
# 0.25-0.3 mm wall over the 3.5 mm tubes and, with the 1.0 head pockets, 4 micro-edges per block (hardware set, T-nbjes7)
WB_TOP = DL.CASE_BOTTOM_Z - 0.55        # the block's top under the case's bottom end
LEG_Y = (7.6, 13.0)                     # legs either side of the axis (|y - y0|), clear of the +y bulge (6.6): the inner side from
                                        # LEG_Y[0] (on the slab) tangent to the arc round the hole (wrist_block.py)
WB_WELL = ((123.6, 142.9), (-14.25, 7.8), 1.5)     # the well (x, y, corner r): stage 4's old hollow at the floor
NUT_POCKET_RUN = {"178": 3.0, "187": 5.0}   # cover nut pockets run this far past the nut toward the well / the case's void (the
                                        # 187s open into the void; 5.0 on the back 178 left a 0.05 sliver at the well)
UP = (0.0, 1.0)                         # print up (+z) in a (y, z) sketch


def _yz():
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = (0, 1, 0), (0, 0, 1), (1, 0, 0)   # sketch (y, z), extruded along x
    return M


def _xz():
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = (1, 0, 0), (0, 0, 1), (0, -1, 0)  # sketch (x, z), extruded along -y
    return M


def interface(Ts=None):
    """Elbow axis point E (x = horn face), the horn / idler hole openings (body frame) and their faces' x."""
    import interfaces as I
    defs = json.loads(I.DEFS.read_text())["motors"]["STS3250"]
    Ts = Ts or SC.servo_transforms()
    out = {}
    for mem in ("horn", "idler"):
        T = Ts[("R_", "elbow", mem)]
        out[mem] = [(h["hole_id"], T[:3, :3] @ np.array(h["opening_mm"], float) + T[:3, 3]) for h in defs["mount_holes"]
                    if h["member"] == mem and not h.get("centre")]
    hx = float(np.mean([p[0] for _, p in out["horn"]])); ix = float(np.mean([p[0] for _, p in out["idler"]]))
    E = np.mean([p for _, p in out["horn"]], axis=0)
    return E, hx, ix, out


def build_stage4(report=None, Ts=None):
    """(part, sleeves) in the body frame (forearm link at q = 0); Ts: SC.servo_transforms() when the caller has them."""
    import build123d as bd
    rep = {} if report is None else report
    E, hx, ix, holes = interface(Ts)
    ey, ez = float(E[1]), float(E[2])
    hx0, hx1 = hx - FACE_OFF - HORN_ARM_T, hx - FACE_OFF               # horn cheek x
    ix0, ix1 = ix + FACE_OFF, ix + FACE_OFF + IDLER_T                  # idler cheek x
    hf, if_ = hx1 - HORN_SLEEVE[2], ix0 + IDLER_SLEEVE[2]               # the recess floors (the tubes' head ends)
    tw = M3_WASHER["thickness_mm"]
    YZ = _yz()
    # 1-2. the body, round by design (forearm.py): fork with recesses and centre holes, frames, beam, rounded in fixed calls
    import forearm as FA
    body = FA.build(sys.modules[__name__], SC, E, (hx0, hx1), (ix0, ix1), holes)
    print("[stage4_y] stage 4 body built", flush=True)
    # 3. cutters: the elbow horn / idler holes, the case's upper M2 sleeves, pin B
    cut, sleeves, slist = [], [], []
    def x_hole(yc, zc, r, x0, x1, top=None):   # teardrop along x (apex +z), optionally its roof cut flat at `top`
        return KC.transformed(KC.extrude_z(KC.teardrop(yc, zc, r, up=UP, top=top, tip_r=SC.TEAR_TIP_R), x0, x1), YZ)
    for lab, p in holes["horn"]:
        cut.append(x_hole(p[1], p[2], HORN_SLEEVE[0], hx0 - 1.0, hx1 + 0.5, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([hx1, p[1], p[2]]), np.array([hf, p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, HORN_SLEEVE[0], HORN_SLEEVE[1]))
        slist.append(dict(hole=lab, screw=HORN_SCREW, shop=HORN_TUBE, at=np.round(p, 2).tolist(),
                          washer=[np.round(b, 3).tolist(), np.round(b - [tw, 0, 0], 3).tolist()], head_face_x=round(hf - tw, 3)))
    for lab, p in holes["idler"]:
        cut.append(x_hole(p[1], p[2], IDLER_SLEEVE[0], ix0 - 0.5, ix1 + 1.0, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([ix0, p[1], p[2]]), np.array([if_, p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, IDLER_SLEEVE[0], IDLER_SLEEVE[1]))
        slist.append(dict(hole=lab, screw="M3x6 ISO 7380 on an ISO 7092 washer", shop=IDLER_TUBE, at=np.round(p, 2).tolist(),
                          washer=[np.round(b, 3).tolist(), np.round(b + [tw, 0, 0], 3).tolist()], head_face_x=round(if_ + tw, 3)))
    c2, s2, l2 = case_sleeves("upper")
    cut += c2; sleeves += s2; slist += l2
    from design_kit import rounding as R
    # pin A's bore is cut in forearm.py (after rounding the joins, with a separate mouth round)
    bx_, bz_ = DL.PIN_B                        # pin B: along y through the lug (from the front), both mouths flared
    cut.append(R.flared_prism(KC.teardrop(bx_, bz_, DL.PIN_R - PIN_PRESS, up=UP, top=PIN_B_TOP, tip_r=SC.TEAR_TIP_R), "y",
                              DL.PIN_B_Y[0] - 1.0, DL.PIN_B_Y[1] + 1.0, mouths=(DL.BEAM_Y[0], DL.BAR2_Y - LUG_LINE_GAP), flare=FA.MOUTH_R))
    part = body
    for c in cut:
        part = largest(_bool("cut", part, [c]))
    print("[stage4_y] stage 4 cut", flush=True)
    # No skipped fillet attempts to report: forearm.py's rounds raise when OCC cannot build them
    rep.update(edges_left_sharp=[], volume_mm3=round(part.volume, 1), elbow_axis=np.round(E, 3).tolist(),
               horn_cheek_x=[round(hx0, 3), round(hx1, 3)], idler_cheek_x=[round(ix0, 3), round(ix1, 3)],
               recess_floor_x=dict(horn=round(hf, 3), idler=round(if_, 3)), sleeves=slist,
               hand_drive=dict(servo=DL.SERVO, pin_a=DL.PIN_A, pin_b=DL.PIN_B, beam_z=DL.BEAM_Z, beam_y=DL.BEAM_Y))
    return part, sleeves


_faces_x = DL.faces_x




def case_sleeves(which):
    """Cutters, sleeves and sleeve records for the case's M2 holes at one end ('upper': stage 4's tines, 'lower': the wrist block's
    legs): a bore along x through the tine / leg, the head pocket (DL.HEAD_POCKET) in its outer face, the set tube from its seat
    face out to the pocket floor (DL.HEAD_POCKET sets the span to a set length)."""
    cut, sleeves, slist = [], [], []
    fx = _faces_x()
    for hid, (o, ax, face) in DL.case_holes().items():
        upper = o[2] > DL.AXIS[2] - 20.0
        if upper != (which == "upper"):
            continue
        f = "lat" if face == "+y" else "med"
        (t0, t1), (l0, l1), seat = fx[f]
        x0, x1 = (t0, t1) if upper else (l0, l1)
        pk = DL.HEAD_POCKET[(which, f)]
        out = x1 - pk if f == "lat" else x0 + pk                                   # the head seat (pocket floor)
        y, z = float(o[1]), float(o[2])
        cut.append(KC.cyl((x0 - 1.0, y, z), (x1 + 1.0, y, z), DL.CASE_SLEEVE[0]))
        if pk > 0:
            cut.append(KC.cyl((out, y, z), (x1 + 1.0, y, z), DL.HEAD_POCKET_R) if f == "lat" else
                       KC.cyl((x0 - 1.0, y, z), (out, y, z), DL.HEAD_POCKET_R))
        sh = HS.tube("M2", abs(out - seat))
        assert sh["pieces"] == 1 and sh["recess"] < 0.01, sh
        end = seat + np.sign(out - seat) * sh["length"]
        sleeves.append(KC.sleeve((seat, y, z), (end, y, z), DL.CASE_SLEEVE[0], DL.CASE_SLEEVE[1]))
        slist.append(dict(hole=hid, screw=DL.CASE_SCREW, shop=sh, at=[round(seat, 3), round(y, 3), round(z, 3)], case_hole=hid,
                          head_face_x=round(out, 3), opening_x=round(float(o[0]), 3)))
    return cut, sleeves, slist


def build_wrist_block(report=None):
    """The wrist block (the hand's end of the forearm, one part): the floor on the palm (4 palm sleeves, the wrist nuts in their
    slots), the forearm covers' four mounts, a well up to the case's bottom end, and four legs on the case's lower M2 holes.
    -> (part, sleeves) in the body frame."""
    import build123d as bd
    import wrist_block as WB
    rep = {} if report is None else report
    fx = _faces_x()
    y0 = DL.SERVO_Y0
    zf = PALM_Z + COL_FLOOR
    pads = []
    for side in (-1.0, 1.0):                   # front (-y), back (+y): the 178 and 187 seat faces
        (_, _, yl, *_), (_, _, yu, *_) = [c for c in COVER if np.sign(c[2]) == side]
        pads.append((yl, yu))
    slab = ((fx["med"][1][0], fx["lat"][1][1]), (WB_NARROW[1][0], y0 + DL.HOLE_DY + WB.LEG_R))   # back pad stands 0.65 mm proud
    legs = []
    for f, hz in (("lat", DL.LOWER_Z_LAT), ("med", DL.LOWER_Z_MED)):
        _, xs, _ = fx[f]
        legs.append((xs, slab[1][0], y0 - LEG_Y[0], y0 - DL.HOLE_DY, hz))     # front: from the slab's face, clear of the bulge
        legs.append((xs, slab[1][1], y0 + LEG_Y[0], y0 + DL.HOLE_DY, hz))     # back: from the slab's face, clear of the bulge
    itf = dict(palm_z=PALM_Z, top_z=WB_TOP, flare_z=WB_FLARE_Z, narrow=WB_NARROW, slab=slab, pad_x=PAD_X,
               pad_step_z=PAD_STEP_Z, pad_top_z=PAD_TOP_Z, pads=pads, legs=legs, well=WB_WELL, floor_z=zf)
    body = WB.build(itf)
    print("[stage4_y] wrist block body built", flush=True)
    cut, sleeves, slist = [], [], []
    XZ = _xz()
    def y_hole(r, zc, ya, yb):                 # teardrop along y at x COVER_X (apex +z)
        lo, hi = sorted((-ya, -yb))
        return KC.transformed(KC.extrude_z(KC.teardrop(COVER_X, zc, r, up=UP, tip_r=SC.TEAR_TIP_R), lo, hi), XZ)
    wn = []
    for x, y in PALM_HOLES:                    # vertical (print z): plain bores, sleeves from the bed face, the nut on top
        c = 2.25 + PALM_BED_CHAMFER + 1.0
        cut.append(KC.revolved((x, y, PALM_Z - 1.0), (0, 0, 1), [(0, 0), (c, 0), (2.25, c - 2.25), (2.25, zf - PALM_Z + 2.0),
                                                                 (0, zf - PALM_Z + 2.0)]))
        sh = HS.tube("M3", PALM_SLEEVE_L)
        assert sh["length"] == PALM_SLEEVE_L and sh["pieces"] == 1, sh
        sleeves.append(KC.sleeve((x, y, PALM_Z), (x, y, PALM_Z + sh["length"]), 2.25, 1.55))
        z0 = PALM_Z + sh["length"]; z1 = z0 + NUT_T
        assert abs(z1 - (zf - WRIST_NUT_TOP)) < 1e-6, (z1, zf)
        slist.append(dict(hole=f"palm ({x}, {y})", screw="R_wrist_M3x10 from below (palm) + ISO 4032 M3 nut", shop=sh, at=[x, y, PALM_Z],
                          wrist_nut_z=[round(z0, 3), round(z1, 3)]))
        wn.append(dict(name=f"wrist ({x}, {y})", x=x, y=y, z0=round(z0, 3), z1=round(z1, 3)))
    for y in sorted({y for _, y in PALM_HOLES}):   # one twin-nut slot per row: the hull of the two hexes (flats normal to y)
        xs = [x for x, yy in PALM_HOLES if yy == y]
        a = NUT_AF / 2 + NUT_GAP; c = a / np.cos(np.radians(30))
        x0, x1 = min(xs), max(xs)
        slot = KC._sketch([(x0 - c, y), (x0 - c / 2, y - a), (x1 + c / 2, y - a), (x1 + c, y), (x1 + c / 2, y + a), (x0 - c / 2, y + a)],
                          {i: SLOT_CORNER_R for i in range(6)})
        cut.append(KC.extrude_z(slot, wn[0]["z0"], zf + 0.5))   # (zf + 1.1 left 0.05 mm under the back 178 nut pocket; the nuts
                                                # stand 0.9 over the floor face in the open well, 0.05 inside its wall at y 7.8)
    nuts = []
    for name, z, yo, L, od, yhead in COVER:    # y holes: shop sleeve from the seat in, the nut on its inner end, hex pocket
        d = -1.0 if yo > 0 else 1.0
        sh = HS.tube("M3", L)
        assert sh["length"] == L and sh["pieces"] == 1 and abs(sh["od"] - od) < 1e-6, (sh, od)
        y1 = yo + d * L
        yn = y1 + d * NUT_T
        cut.append(y_hole(M3_CLEAR, z, yo - 1.0 * d, yn + 2.0 * d))
        cut.append(y_hole(od / 2, z, yo - 0.5 * d, y1))
        sleeves.append(KC.sleeve((COVER_X, yo, z), (COVER_X, y1, z), od / 2, sh["id"] / 2))
        need = abs(yn - yhead) + 0.5
        Ls = min(l for l in (8, 10, 12, 14, 16) if l >= need - 1e-6)
        slist.append(dict(hole=f"cover {name}", screw=f"M3x{Ls} (head face y {yhead}) + ISO 4032 M3 nut", shop=sh, at=[COVER_X, yo, z],
                          cover=name, screw_mm=Ls, head_face_y=yhead,
                          nut_y=[round(y1, 3), round(yn, 3)], screw_tip_y=round(yhead + d * Ls, 3),
                          protrusion_mm=round(Ls - abs(yn - yhead), 3)))
        nuts.append(dict(name=name, y0=y1, y1=yn, z=z))
        a = NUT_AF / 2 + NUT_GAP; c = a / np.cos(np.radians(30))
        hexf = bd.Polygon(*[(COVER_X, z + c), (COVER_X + a, z + c / 2), (COVER_X + a, z - c / 2), (COVER_X, z - c),
                            (COVER_X - a, z - c / 2), (COVER_X - a, z + c / 2)], align=None).faces()[0]
        lo, hi = sorted((-y1, -(yn + NUT_POCKET_RUN[name.split("_")[1]] * d)))
        cut.append(KC.transformed(KC.extrude_z(hexf, lo, hi), XZ))
    c2, s2, l2 = case_sleeves("lower")
    cut += c2; sleeves += s2; slist += l2
    part = body
    for c in cut:
        part = largest(_bool("cut", part, [c]))
    # No skipped fillet attempts to report. round_body raises if it cannot build the rounds.
    rep.update(wrist_block=dict(edges_left_sharp=[], volume_mm3=round(part.volume, 1), top_z=round(WB_TOP, 3)),
               nuts=nuts, wrist_nuts=wn)
    rep["sleeves"] = rep.get("sleeves", []) + slist
    return part, sleeves


def to_mesh(sh, tol=0.03, ang=0.2):
    import trimesh
    v, f = sh.tessellate(tol, ang)
    return trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f)


if __name__ == "__main__":
    import build123d as bd
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    for nm, fn in (("stage4_y", build_stage4), ("wrist_block", build_wrist_block)):
        part, sleeves = fn(rep)
        rep[f"{nm}_sleeves_volume_mm3"] = round(sum(s.volume for s in sleeves), 2)
        rep[f"{nm}_mass_g_paht_cf"] = round(part.volume * 1.06e-3, 2)
        bd.export_step(part, str(OUT / f"{nm}.step"))
        for n2, sh in ((nm, part), (f"{nm}_sleeves", bd.Compound(sleeves))):
            m = to_mesh(sh)
            np.savez_compressed(OUT / f"{n2}.npz", vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
        print(nm, "valid", part.is_valid, "solids", len(part.solids()), "volume", round(part.volume, 1))
    (OUT / "stage4_y_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "sleeves"}, default=str))
