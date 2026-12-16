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
from above before the servo), and four legs up the case's faces to its lower M2 holes.
Members are built from boxes, discs and 2D-rounded sketches, fused, the joins rounded, then the cutters. Print stage 4 on its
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
from shoulder_clevis import KC, _bool, _round_each, largest  # noqa: E402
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
BAR_PHI = (-14.0, 38.0)                 # span: front end clear of the case's r 17.5 lobe at phi < -20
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
PAD_TOP_R, PAD_LEDGE_R = 1.0, 0.4      # 2D: seat top corner, ledge outer corner
PAD_END_R = (0.4, 1.0)                  # the pad's x ends (plan corners): round the 178 seat, round the 187 seat
NUT_T = 2.4                             # ISO 4032 M3 nut height
NUT_AF, NUT_GAP = 5.5, 0.15             # M3 hex nut across flats, pocket clearance per side
M3_CLEAR = 1.7
EDGE_R, ROOT_R = 0.4, 1.2               # every edge / join roots (kit)
FORK_ROOT_R = (2.0, 1.5)                # cheek-bar roots (horn side, idler side): larger where the load enters (the horn carries
                                        # the stage; recovery_4kg_1p5g peaked in the horn root at the bar's back end); 2.0 reaches
                                        # r 15.88 at the case's horn-side face (x 119.33; case r 14.3 there: 1.58 gap)
RIM_BEVEL = 2.0                         # 45 deg bevel round the horn cheek's outer face at the arc's outer radius (kit: bevels on
                                        # flat cheeks): the 4.98 cheek's face (x 112.64) came within 0.81 mm of the back forearm
                                        # cover's medial wall (x 111.9) at the bar's back end (1.65 to the front cover)
BACK_CHAMFER_A, BACK_CHAMFER_B = (4.8, 202.5), (9.5, 214.0)   # 45 deg chamfer of the horn cheek's lower back corner (outer
BACK_CHAMFER_D = 2.9                    # face): a plane through the (y, z) trace A-B, the cheek cut where its outer face lies
                                        # less than the in-plane distance beyond the trace, at most D deep. The back forearm
                                        # cover's medial wall rounds outward there (x 111.5 at y 7 / z 204, 112.4 at y 10): the
                                        # flat 4.98 face left 0.95 mm, the rim bevel alone 1.2. The hub and the horn screw heads
                                        # (back head to y 6.85 at z 219.8, 7 mm off the trace) stay flat.
STEP_R = 0.3                            # the pad step's concave corner (y 178 seat, z PAD_STEP_Z): with the step 0.5 over the cover's
                                        # its fillet must stay above z 150.36, the forearm cover's 178 boss reach (arm_shell.py
                                        # fore_mounts: r 4.6 round the 178 axis), or the cover tubes come out short of the pad's
                                        # (0.4 grazes it; the 1.2 the pads' pass used to run into it left 0.31 at the front)
SLOT_CORNER_R = 0.5                     # wrist nut slots: plan corners (2D)
SLOT_FLOOR_R = 0.14                     # wrist nut slots: concave floor rim (nut side gap NUT_GAP 0.15)
# ---- the hand servo's ends (DL: the ST3215 placement): stage 4's frames on its top end, the wrist block's legs on its bottom end
SEAT_GAP, TINE_T, LEG_T = DL.SEAT_GAP, DL.TINE_T, DL.LEG_T
TINE_IN = 10.6                          # tines start this far from the output axis (|y - y0|): clear of the r 10.3 window
TINE_OUT = (14.5, 13.5)                 # .. and end this far, front / back (the back corner of the cover is tighter)
FRAME_TOP_Z = 200.0                     # the frames' full width ends here; a neck inside the bar's span runs up into it
PAD_R = 3.0                             # M2 seat pad round each case hole (sleeve r 1.5 + 1.5; 2.8 left a 1.21 boss wall)
PIN_PRESS = 0.02                        # the line pins' holes undersize (pressed)
PIN_WALL = 1.2
BEAM_MAIN_X = (121.0, 151.05)           # the beam's full depth (y BEAM_Y); medial of it a link back to the front medial tine
BEAM_MED_Y0 = -17.5                     # (the cover's front-medial corner)
BEAM_LAT_Y = (-18.8, -12.0)             # its lateral end round pin A, back to the front lateral tine (the case's top end is at
                                        # x <= 149.5 there)
LUG_HALF, LUG_LINE_GAP = 3.0, 0.8       # pin B's lug: half width (x), gap to the main line's plane
WB_NARROW = ((122.0, 144.5), (-16.0, 9.4), 3.0)    # the block's foot (in the palm's pocket): stage 4's old floor outline
WB_WIDE = None                          # set below from the legs: (x, y, corner r)
WB_FLARE_Z = (140.6, 149.5)             # foot -> wide outline (45 deg at the lateral side)
CASE_GAP = 0.5
# The medial legs need no cut round the case's -y bulge: on the case CAD (R_hand_ST3215_case) the bulge starts at z 157.2 at
# the hole strips (157.5 at its face; |y - y0| 9.0 .. 9.2), a mm above DL.BULGE_MED's box (servo x 5.2, z 156.19), and the legs'
# arcs (PAD_R round the lower holes, top z 157.14) keep 0.35 mm from it. The box cut (0.5, then 0.15 round DL.BULGE_MED) left a
# 0.25-0.3 mm wall over the 3.5 mm tubes and, with the 1.0 head pockets, 4 micro-edges per block (hardware set, T-nbjes7)
WB_TOP = DL.CASE_BOTTOM_Z - 0.55        # the block's top under the case's bottom end
LEG_Y = (7.6, 13.0)                     # legs either side of the axis (|y - y0|), clear of the +y bulge (6.6); each leg is the hull of
                                        # this and its pad round the hole (PAD_R): the union left a 0.35 mm sliver gmsh could not mesh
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
    psi0, psi1 = 180.0 - BAR_PHI[1], 180.0 - BAR_PHI[0]                # sketch angle from +z toward +y
    ro = BAR_R + BAR_T
    # 1. fork: the two cheeks (hub + fan out to the bar) and the arc bar, fused, then rounded
    cheek = KC.hub_fan(ey, ez, HUB_R, ro, psi0, psi1, r=2.0, r_inner=4.0)
    ch_h = KC.transformed(KC.extrude_z(cheek, hx0, hx1), YZ)
    ch_i = KC.transformed(KC.extrude_z(cheek, ix0, ix1), YZ)
    # each cheek's inner (seat-side) outline rounded while it is a prism (the hub disc runs past the horn / idler disc, so
    # that edge is free); where the bar meets the face the round is buried in the bar
    ch_h = SC._round(ch_h, EDGE_R, None, where=lambda m: abs(m[0] - hx1) < 0.05, what="stage 4 horn cheek inner outline")
    ch_i = SC._round(ch_i, EDGE_R, None, where=lambda m: abs(m[0] - ix0) < 0.05, what="stage 4 idler cheek inner outline")
    band = KC.arc_band(ey, ez, BAR_R, BAR_T, psi0, psi1, corner_r=1.0)
    bar = KC.transformed(KC.extrude_z(band, hx0, ix1), YZ)
    fork = KC.unify(largest(_bool("fuse", bar, [ch_h, ch_i])))
    root_r = lambda m: FORK_ROOT_R[0] if m[0] < (hx1 + ix0) / 2 else FORK_ROOT_R[1]  # noqa: E731
    fork = SC._round(fork, EDGE_R, root_r, what="stage 4 fork"); left0 = []
    # the horn cheek's outer rim bevelled 45 deg (RIM_BEVEL): a cone ring about the elbow axis cut from the rounded fork (cut
    # before the rounding, OCC could not round the roots with BAR_T 5), its new edges rounded EDGE_R
    bevel = KC.revolved((hx0 - 1.0, ey, ez), (1, 0, 0), [(ro - RIM_BEVEL - 1.0, 0.0), (ro + 2.0, 0.0), (ro + 2.0, RIM_BEVEL + 3.0)])
    fork = KC.unify(largest(_bool("cut", fork, [bevel])))
    (ay, az), (by, bz), dch = BACK_CHAMFER_A, BACK_CHAMFER_B, BACK_CHAMFER_D
    t = np.array([0.0, by - ay, bz - az]); t /= np.linalg.norm(t); n = np.cross(t, [1.0, 0.0, 0.0])   # n: in-plane, off the trace
    if n[1] < 0:
        n = -n                                                                                        # toward +y (the corner)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (1, 0, 0), n, np.cross([1.0, 0, 0], n), (0.0, ay, az)
    ch = SC._prism_z([(hx0 - 1.0, -1.0), (hx0 + dch, dch), (hx0 + dch, 40.0), (hx0 - 1.0, 40.0)], -40.0, 40.0)
    fork = KC.unify(largest(_bool("cut", fork, [KC.transformed(ch, M)])))
    fork, left0 = _round_each(fork, EDGE_R, EDGE_R, where=lambda m: m[0] < hx0 + max(RIM_BEVEL, dch) + 0.5,
                              what="stage 4 horn rim bevel + back chamfer")
    # 2. the servo's top end: one frame per case face (tines either side of the horn / idler, joined over the window round the
    # output axis and up into the bar), the front beam across them carrying the two line pins, then fused with the fork
    body = KC.unify(largest(_bool("fuse", fork, servo_frames(ey, ez))))
    print("[stage4_y] frames fused", flush=True)
    body, left1 = _round_each(body, EDGE_R, ROOT_R, where=lambda m: m[2] < ez - BAR_R + 2.0, what="stage 4 servo frames")
    print("[stage4_y] frames rounded", flush=True)
    # 3. cutters: the elbow horn / idler holes, the case's upper M2 sleeves, the two line pins
    cut, sleeves, slist = [], [], []
    def x_hole(yc, zc, r, x0, x1, top=None):   # teardrop along x (apex +z), optionally its roof cut flat at `top`
        return KC.transformed(KC.extrude_z(KC.teardrop(yc, zc, r, up=UP, top=top, tip_r=SC.TEAR_TIP_R), x0, x1), YZ)
    for lab, p in holes["horn"]:
        cut.append(x_hole(p[1], p[2], HORN_SLEEVE[0], hx0 - 1.0, hx1 + 0.5, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([hx1, p[1], p[2]]), np.array([hf, p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, HORN_SLEEVE[0], HORN_SLEEVE[1]))
        slist.append(dict(hole=lab, screw=HORN_SCREW, shop=HORN_TUBE, at=np.round(p, 2).tolist(),
                          washer=[np.round(b, 3).tolist(), np.round(b - [tw, 0, 0], 3).tolist()], head_face_x=round(hf - tw, 3)))
    cut.append(x_hole(ey, ez, ROCKER_R, hx0 - 1.0, hx1 + 0.5, top=CENTRE_TOP))
    for lab, p in holes["idler"]:
        cut.append(x_hole(p[1], p[2], IDLER_SLEEVE[0], ix0 - 0.5, ix1 + 1.0, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([ix0, p[1], p[2]]), np.array([if_, p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, IDLER_SLEEVE[0], IDLER_SLEEVE[1]))
        slist.append(dict(hole=lab, screw="M3x6 ISO 7380 on an ISO 7092 washer", shop=IDLER_TUBE, at=np.round(p, 2).tolist(),
                          washer=[np.round(b, 3).tolist(), np.round(b + [tw, 0, 0], 3).tolist()], head_face_x=round(if_ + tw, 3)))
    cut.append(x_hole(ey, ez, IDLER_CENTRE_R, ix0 - 0.5, ix1 + 1.0, top=CENTRE_TOP))
    for x0_, x1_, hs_ in ((hx0 - 1.0, hf, holes["horn"]), (if_, ix1 + 1.0, holes["idler"])):   # the recesses over the tubes' ends
        cut.append(KC.cyl((x0_, ey, ez), (x1_, ey, ez), SC.RECESS_DISC_R))
        cut += [KC.cyl((x0_, p[1], p[2]), (x1_, p[1], p[2]), SC.RECESS_LOBE_R) for _, p in hs_]
    c2, s2, l2 = case_sleeves("upper")
    cut += c2; sleeves += s2; slist += l2
    ax_, ay_ = DL.PIN_A                        # pin A: vertical, pressed up into the beam (blind, from below)
    cut.append(KC.cyl((ax_, ay_, DL.PIN_A_Z[0] - 1.0), (ax_, ay_, DL.PIN_A_Z[1]), DL.PIN_R - PIN_PRESS))
    bx_, bz_ = DL.PIN_B                        # pin B: along y through the lug (from the front)
    cut.append(KC.transformed(KC.extrude_z(KC.teardrop(bx_, bz_, DL.PIN_R - PIN_PRESS, up=UP, tip_r=SC.TEAR_TIP_R),
                                           -(DL.PIN_B_Y[1] + 1.0), -(DL.PIN_B_Y[0] - 1.0)), _xz()))
    part = body
    for c in cut:
        part = largest(_bool("cut", part, [c]))
    # the idler centre hole's and the rocker hole's outer mouths (no sleeve, no mate there) rounded G_MOUTH_R, as the M2 sleeve
    # mouths and the pin holes'
    print("[stage4_y] stage 4 cut", flush=True)
    # the recess rims (convex) rounded SC.S1_SPOT_R, the floor corners sharp (the washer seats), as the blue U
    on_rim = lambda m, hs_: (abs(np.hypot(m[1] - ey, m[2] - ez) - SC.RECESS_DISC_R) < 0.05   # noqa: E731
                             or any(abs(np.hypot(m[1] - p[1], m[2] - p[2]) - SC.RECESS_LOBE_R) < 0.05 for _, p in hs_))
    spot = lambda m: ((hx0 - 0.05 < m[0] < hf + 0.05 and on_rim(m, holes["horn"]))   # noqa: E731
                      or (if_ - 0.05 < m[0] < ix1 + 0.05 and on_rim(m, holes["idler"])))
    part, left5 = _round_each(part, SC.S1_SPOT_R, None, where=spot, what="stage 4 recess rims")
    part, left6 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 idler centre mouth",
                              where=lambda m: abs(m[0] - if_) < 0.05 and np.hypot(m[1] - ey, m[2] - ez) < IDLER_CENTRE_R * 1.5)
    part, left7 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 rocker hole mouth",
                              where=lambda m: abs(m[0] - hf) < 0.05 and np.hypot(m[1] - ey, m[2] - ez) < ROCKER_R * 1.5)
    pins = [np.array([ax_, ay_, DL.BEAM_Z[0]]), np.array([bx_, DL.PIN_B_Y[0], bz_])]
    part, left8 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 pin mouths",
                              where=lambda m: any(np.linalg.norm(np.asarray(m[:3]) - q) < DL.PIN_R + 0.6 for q in pins))
    left6 = left5 + left6 + left7 + left8
    still = {tuple(np.round(KC.edge_mid(e), 2)) for e, _ in SC._sharp(part)}
    left = sorted({tuple(q) for q in left0 + left1 + left6 if tuple(np.round(q, 2)) in still})
    rep.update(edges_left_sharp=[list(q) for q in left], volume_mm3=round(part.volume, 1), elbow_axis=np.round(E, 3).tolist(),
               horn_cheek_x=[round(hx0, 3), round(hx1, 3)], idler_cheek_x=[round(ix0, 3), round(ix1, 3)],
               recess_floor_x=dict(horn=round(hf, 3), idler=round(if_, 3)), sleeves=slist,
               hand_drive=dict(servo=DL.SERVO, pin_a=DL.PIN_A, pin_b=DL.PIN_B, beam_z=DL.BEAM_Z, beam_y=DL.BEAM_Y))
    return part, sleeves


def _xhull(x0, x1, ya, yb, zb, yc, zc, r):
    """A prism along x over x0..x1: the (y, z) hull of the bottom edge (ya .. yb at zb) and the circle (yc, zc, r) above it, two
    tangent lines and the arc over the top (r wider or narrower than the base)."""
    import build123d as bd
    def tangent(py, side):
        d = np.array([py - yc, zb - zc]); L = float(np.hypot(*d))
        th, ph = np.arctan2(d[1], d[0]), np.arccos(r / L)
        ts = [(yc + r * np.cos(th + s * ph), zc + r * np.sin(th + s * ph)) for s in (-1.0, 1.0)]
        return min(ts) if side < 0 else max(ts)
    P = lambda y, z: bd.Vector(x0, y, z)  # noqa: E731
    ta, tb = tangent(ya, -1), tangent(yb, 1)
    w = bd.Wire([bd.Edge.make_line(P(ya, zb), P(*ta)), bd.Edge.make_three_point_arc(P(*ta), P(yc, zc + r), P(*tb)),
                 bd.Edge.make_line(P(*tb), P(yb, zb)), bd.Edge.make_line(P(yb, zb), P(ya, zb))])
    return bd.Solid.extrude(bd.Face(w), bd.Vector(x1 - x0, 0, 0))


def _xprism(x0, x1, pts=None, box=None, circle=None):
    """A prism along x over x0..x1: a (y, z) box (y0, y1, z0, z1) or circle (y, z, r)."""
    if box is not None:
        y0, y1, z0, z1 = box
        return KC.box(x0, x1, y0, y1, z0, z1)
    y, z, r = circle
    return KC.cyl((x0, y, z), (x1, y, z), r)


_faces_x = DL.faces_x


WB_WIDE = ((DL.FACE_MED - SEAT_GAP - LEG_T["med"], DL.FACE_LAT + SEAT_GAP + LEG_T["lat"]), (DL.CASE_Y[0] - 1.0, DL.CASE_Y[1] + 1.0), 6.5)


def servo_frames(ey, ez):
    """Stage 4's members on the servo's top end (solids to fuse with the fork): per case face a frame (two tines on the upper M2
    holes either side of the horn / idler, joined over the window round the output axis, up into the arc bar's span), and the
    front beam across the two front tines over the main line, with the lug that holds pin B."""
    y0, zc = DL.SERVO_Y0, float(DL.AXIS[2])
    out = []
    for face, ((x0, x1), _, _) in _faces_x().items():
        span = (ey + BAR_R * np.sin(np.radians(BAR_PHI[0])) + 0.3, ey + BAR_R * np.sin(np.radians(BAR_PHI[1])) - 0.3)
        fr = KC.unify(largest(_bool("fuse", _xprism(x0, x1, box=(y0 - TINE_OUT[0], y0 + TINE_OUT[1], DL.UPPER_Z, FRAME_TOP_Z)),
                                    [_xprism(x0, x1, box=(span[0], span[1], FRAME_TOP_Z - 1.0, ez - BAR_R + 4.0))])))
        fr = largest(_bool("cut", fr, [_xprism(x0 - 1, x1 + 1, circle=(y0, zc, DL.DISC_CLEAR)),
                                       _xprism(x0 - 1, x1 + 1, box=(y0 - TINE_IN, y0 + TINE_IN, DL.UPPER_Z - 5.0, zc))]))
        pads = [_xprism(x0, x1, circle=(y0 + s * DL.HOLE_DY, DL.UPPER_Z, PAD_R)) for s in (-1.0, 1.0)]
        fr = KC.unify(largest(_bool("fuse", fr, pads)))
        fr = largest(_bool("cut", fr, [_xprism(x0 - 1, x1 + 1, circle=(y0, zc, DL.DISC_CLEAR)),
                                       _xprism(x0 - 1, x1 + 1, circle=(ey, ez, BAR_R))]))
        out.append(fr)
    (mx0, _), _, _ = _faces_x()["med"]; (_, lx1), _, _ = _faces_x()["lat"]
    by0, by1 = DL.BEAM_Y; bz0, bz1 = DL.BEAM_Z
    beam = [KC.box(BEAM_MAIN_X[0], BEAM_MAIN_X[1], by0, by1, bz0, bz1),
            KC.box(mx0, BEAM_MAIN_X[0] + 0.5, BEAM_MED_Y0, by1, bz0, bz1),            # medial link to the front medial tine
            KC.box(BEAM_MAIN_X[1] - 0.5, DL.PIN_A[0] + DL.PIN_R + PIN_WALL, BEAM_LAT_Y[0], BEAM_LAT_Y[1], bz0, bz1),   # pin A end
            KC.box(DL.PIN_B[0] - LUG_HALF, DL.PIN_B[0] + LUG_HALF, by0, DL.BAR2_Y - LUG_LINE_GAP,
                   DL.PIN_B[1] - DL.PIN_R - PIN_WALL, bz0 + 0.5)]                       # the lug under it, in front of the line
    out.append(KC.unify(largest(_bool("fuse", beam[0], beam[1:]))))
    return out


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
    rep = {} if report is None else report
    YZ = _yz()
    fx = _faces_x()
    (n_x, n_y, n_r), (w_x, w_y, w_r) = WB_NARROW, WB_WIDE
    def wire(xs, ys, r, z):
        return (bd.Pos(0, 0, z) * KC.rounded_rect(xs[0], xs[1], ys[0], ys[1], r)).outer_wire()
    base = [KC.extrude_z(KC.rounded_rect(n_x[0], n_x[1], n_y[0], n_y[1], n_r), PALM_Z, WB_FLARE_Z[0]),
            bd.Solid.make_loft([wire(n_x, n_y, n_r, WB_FLARE_Z[0]), wire(w_x, w_y, w_r, WB_FLARE_Z[1])], ruled=True),
            KC.extrude_z(KC.rounded_rect(w_x[0], w_x[1], w_y[0], w_y[1], w_r), WB_FLARE_Z[1], WB_TOP)]
    body = KC.unify(largest(_bool("fuse", base[0], base[1:])))
    # cover pads (one stepped block per side, the cover's 178 / 187 bosses copied, as stage 4's column had them)
    pads, steps, pad_y = [], [], []
    for side in (-1.0, 1.0):                   # front (-y), back (+y)
        (_, _, yl, *_), (_, _, yu, *_) = [c for c in COVER if np.sign(c[2]) == side]
        yi = yl - side * 8.0
        prof = [(yi, PALM_Z), (yl, PALM_Z), (yl, PAD_STEP_Z), (yu, PAD_STEP_Z), (yu, PAD_TOP_Z), (yi, PAD_TOP_Z + abs(yu - yi))]
        f = KC._sketch(prof, {3: PAD_LEDGE_R, 4: PAD_TOP_R})
        blk = KC.transformed(KC.extrude_z(f, *PAD_X), YZ)
        inside = lambda m, yi=yi, side=side: side * (m[1] - yi) < 0.5  # noqa: E731
        roof = lambda m, yu=yu, side=side: side * (m[1] - yu) < -0.3 and m[2] > PAD_TOP_Z + 0.3  # noqa: E731
        r_end = lambda m, yl=yl, side=side: PAD_END_R[1] if side * (m[1] - yl) > 0.6 else PAD_END_R[0]  # noqa: E731
        blk = SC._round(blk, r_end, None, what="wrist block pad ends",
                        where=lambda m, yl=yl, i=inside, rf=roof: m[2] > PALM_Z + 0.05 and not i(m) and not rf(m)
                        and not (abs(m[1] - yl) < 0.05 and abs(m[2] - PAD_STEP_Z) < 0.05))
        pads.append(blk); steps.append(yl); pad_y.append((yl, yu))
    body = KC.unify(largest(_bool("fuse", body, pads)))
    for yl, yu in pad_y:                       # the step's concave corner sharp: outward of the 178 seat and under the step is empty
        lo, hi = sorted((yl, yu + np.sign(yu) * 2.0))
        body = KC.unify(largest(_bool("cut", body, [KC.box(PAD_X[0] - 2.0, PAD_X[1] + 2.0, lo, hi, PALM_Z - 1.0, PAD_STEP_Z)])))
    # the pads end flat at PAD_TOP_Z: the column's 45 deg roofs back into it rose into the whiffletree bars' space (73 mm3 into bar 2)
    for yl, yu in pad_y:
        lo, hi = sorted((yu + np.sign(yu) * 2.0, DL.CASE_Y[0] - CASE_GAP if yu < 0 else DL.CASE_Y[1] + CASE_GAP))
        body = KC.unify(largest(_bool("cut", body, [KC.box(PAD_X[0] - 2.0, PAD_X[1] + 2.0, lo, hi, PAD_TOP_Z, PAD_TOP_Z + 30.0)])))
    # the step's concave corner rounded STEP_R now: left to the end, the pads' ROOT_R pass ran its fillet on along the pad ends
    # into it (1.2 at the front, 0.6 at the back)
    at_step0 = lambda m: (PAD_X[0] - 0.5 < m[0] < PAD_X[1] + 0.5 and PAD_STEP_Z - 0.7 < m[2] < PAD_STEP_Z + 0.05  # noqa: E731
                          and any(-0.05 < np.sign(yl) * (m[1] - yl) < 0.7 for yl in steps))
    body, left1 = _round_each(body, None, STEP_R, where=at_step0, what="wrist block pad step corner")
    # the case's bottom end: everything over the block's top inside the case's outline (+ CASE_GAP) goes, then the legs
    y0 = DL.SERVO_Y0
    void = KC.box(DL.BULGE_MED[0] - CASE_GAP, DL.BULGE_LAT[0] + CASE_GAP, DL.CASE_Y[0] - CASE_GAP, DL.CASE_Y[1] + CASE_GAP, WB_TOP, 240.0)
    body = KC.unify(largest(_bool("cut", body, [void])))
    legs = []
    for f, hz in (("lat", DL.LOWER_Z_LAT), ("med", DL.LOWER_Z_MED)):
        _, (x0, x1), _ = fx[f]
        for s in (-1.0, 1.0):
            a, b = sorted((y0 + s * LEG_Y[0], y0 + s * LEG_Y[1]))
            legs.append(_xhull(x0, x1, a, b, WB_TOP - 2.0, y0 + s * DL.HOLE_DY, hz, PAD_R))
    body = KC.unify(largest(_bool("fuse", body, legs)))
    print("[stage4_y] wrist legs fused", flush=True)
    near_new = lambda m: m[2] > WB_FLARE_Z[0] - 0.5 and not (PAD_X[0] - 3.0 < m[0] < PAD_X[1] + 3.0 and abs(m[1] - y0) > 11.0)  # noqa: E731
    # the roots first, then the top's lateral edge (the lateral legs' outer faces are flush with the block's side), then the rest:
    # in one pass OCC left that edge sharp once the legs' edges were round, and gmsh could not mesh the 0.08 mm2 patch where a leg's
    # edge fillet ran into it (it rounded by chance while the medial legs had the bulge cut)
    body, left2 = _round_each(body, None, ROOT_R, where=near_new, what="wrist block roots")
    top_lat = lambda m: abs(m[2] - WB_TOP) < 0.05 and abs(m[0] - fx["lat"][1][1]) < 0.05  # noqa: E731
    body, left2b = _round_each(body, EDGE_R, None, where=top_lat, what="wrist block top, lateral edge")
    body, left3 = _round_each(body, EDGE_R, ROOT_R, where=near_new, what="wrist block legs and top")
    near_pad = lambda m: (PAD_X[0] - 3.0 < m[0] < PAD_X[1] + 3.0 and PALM_Z + 0.05 < m[2] < PAD_TOP_Z + 12.0  # noqa: E731
                          and abs(m[1]) > 8.0 and not any(abs(m[1] - yl) < 0.1 and abs(m[2] - PAD_STEP_Z) < 0.1 for yl in steps)
                          and not (abs(m[2] - WB_TOP) < 0.6 and DL.CASE_Y[0] - 1.0 < m[1] < DL.CASE_Y[1] + 1.0))
    # (the pads' joins to the block's top round the case's end stay sharp: three fillets met there in a 0.0005 mm edge gmsh
    # could not mesh)
    body, left4 = _round_each(body, EDGE_R, ROOT_R, where=near_pad, what="wrist block pads")
    body, left5 = _round_each(body, EDGE_R, None, where=lambda m: m[2] < PALM_Z + 0.05, what="wrist block foot (bed outline)")
    print("[stage4_y] wrist rounded", flush=True)
    # the well: from the floor up through the top (the wrist nuts and the cover nuts go in from above before the servo)
    zf = PALM_Z + COL_FLOOR
    (hx_, hy_, hr_) = WB_WELL
    hol = KC.extrude_z(KC.rounded_rect(hx_[0], hx_[1], hy_[0], hy_[1], hr_), zf, WB_TOP + 5.0)
    hol = KC.round_edges(hol, 1.0, where=lambda m: m[2] < zf + 0.05 and min(abs(m[1] - y) for y in hy_) > 0.1,
                         what="wrist block well floor")    # the long front / back floor edges sharp: the 178 nut pockets run
                                                            # into the well there (a 1.0 fillet left a 0.05 sliver under them)
    body = largest(_bool("cut", body, [hol]))           # (unify segfaults on this cut in OCC)
    print("[stage4_y] wrist well cut", flush=True)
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
    at_step = lambda m: (PAD_X[0] - 0.5 < m[0] < PAD_X[1] + 0.5 and PAD_STEP_Z - 0.7 < m[2] < PAD_STEP_Z + 0.05  # noqa: E731
                         and any(-0.05 < np.sign(yl) * (m[1] - yl) < 0.7 for yl in steps))
    part, left8 = _round_each(part, SC.G_MOUTH_R, STEP_R, where=at_step, what="wrist block pad step")
    rows = sorted({y for _, y in PALM_HOLES}); a_s = NUT_AF / 2 + NUT_GAP; c_s = a_s / np.cos(np.radians(30))
    xs_s = (min(x for x, _ in PALM_HOLES) - c_s - 0.05, max(x for x, _ in PALM_HOLES) + c_s + 0.05)
    in_slot = lambda m: xs_s[0] < m[0] < xs_s[1] and any(abs(m[1] - y) < a_s + 0.05 for y in rows)  # noqa: E731
    part, left9 = _round_each(part, SC.G_MOUTH_R, None, what="wrist block slot mouths",
                              where=lambda m: in_slot(m) and zf - 0.05 < m[2] < zf + 0.6)
    part, left10 = _round_each(part, None, SLOT_FLOOR_R, what="wrist block slot floors",
                               where=lambda m: in_slot(m) and abs(m[2] - wn[0]["z0"]) < 0.05)
    still = {tuple(np.round(KC.edge_mid(e), 2)) for e, _ in SC._sharp(part)}
    left = sorted({tuple(q) for q in left1 + left2 + left2b + left3 + left4 + left5 + left8 + left9 + left10
                   if tuple(np.round(q, 2)) in still})
    rep.update(wrist_block=dict(edges_left_sharp=[list(q) for q in left], volume_mm3=round(part.volume, 1), top_z=round(WB_TOP, 3)),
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
