"""Stage 4 (right forearm: elbow STS3250 -> wrist block on the palm) as a design-kit Y + I (concept, T-stage4-y):

  fork     two flat cheeks gripping the elbow servo from both sides: the horn cheek (medial, x HORN_X, 4.98 thick, M3x8 ISO
           7380 without washer on a 4.5 x 3.1 x 5.0 shop sleeve, as the blue U's roll horn arm) and the idler cheek (lateral,
           x IDLER_X, M3x6 on a 4.5 x 3.1 x 3.5 shop sleeve, as the blue U's roll idler arm); each a 2D-rounded hub + fan
           (KC.hub_fan) about the elbow axis, extruded along x
  bar      one arc bar under the servo, concentric with the elbow axis (BAR_R .. BAR_R + BAR_T over BAR_PHI), from cheek to
           cheek: it hugs the axis, so the gap to the case stays constant over the elbow range
  column   one smooth hollow loft (I) from the bar straight down to the wrist block on the palm: three rounded-rectangle
           sections (COL_S), wall COL_WALL, open up through the bar (driver path to the 4 palm screws before the servo goes
           in), its floor (COL_FLOOR) the palm pad with the 4 palm sleeves at the current screw positions, each with an
           ISO 4032 M3 nut on its top end, sunk into the floor in two twin-nut slots (WRIST_NUT_*)
  pads     the 4 forearm-cover mounts (screw / nut positions unchanged) are bosses through the column's front / back walls,
           each nut in a hex pocket open to the column's inside
Members are built from 2D-rounded sketches, fused, the joins rounded (as build_stage3), then the cutters. Print: palm face on
the bed (z up); the horizontal holes are teardrops (apex +z). Body frame, mm.

Built for the body by shoulder_clevis.py build (both sides, L = mirror x) and applied by its manifest (horn / idler screws from
the defined holes, cover screws and nuts from the report's `sleeves` / `nuts`). Run alone it writes a study copy to
.cache/work/stage4-y/."""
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

OUT = ROOT / ".cache/work/stage4-y"

# ---- elbow servo interface (STS3250 defs, placed with SC.servo_transforms)
HORN_ARM_T = SC.HORN_ARM_T              # horn cheek 4.98 thick, as the blue U's roll horn arm (strength pass: the 2.49 cheek
                                        # bent out of plane at its hub-to-fan neck, recovery_4kg_1p5g PAHT-CF 0.75)
HORN_SLEEVE = (2.25, 1.55, HORN_ARM_T)  # 4.5 x 3.1 x 5.0 shop sleeve, modelled 0.02 short: stack 4.985 from the horn face ->
                                        # M3x8 ISO 7380 (no washer) engages the horn's thread 3.0 mm, as the blue U horn arm
HORN_SCREW = "M3x8 ISO 7380 (no washer)"
IDLER_SLEEVE = (2.25, 1.55, 3.49)       # 4.5 x 3.1 x 3.5 shop sleeve, modelled 0.01 short (SC.IDLER_ARM_T): M3x6 2.0 of 2.1, kept
                                        # (2026-12-06; full thread puts the tip 0.3 from the case, see SC.IDLER_ARM_T)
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
# ---- column (outer sections: z, (x0, x1), (y0, y1), corner r)
COL_S = [(138.76, (122.0, 144.5), (-16.0, 9.4), 3.0),
         (158.0, (122.0, 144.5), (-17.6, 11.2), 3.0),   # the smooth loft stays >= 0.67 mm behind the 178 seats up to the
                                                        # pad step (front -17.48 / back 10.82 at z 151.76; with -18.8 / 12.6
                                                        # it came through the seats into the cover's 178 bosses)
         (203.5, (125.0, 145.0), (-6.5, 8.0), 3.0)]
COL_WALL = 1.6                          # >= 2 lines of a 0.6 nozzle + margin
COL_WALL_FRONT = 1.75                   # the front wall leans back up to 23 deg (y0 -17.6 -> -6.5): its sections sit 1.6 / cos further
                                        # in, so the wall stays ~1.6 normal to the surface
COL_FLOOR = 3.5                         # palm pad thickness: the 1.0 palm sleeve + the 2.4 wrist nut + 0.1
PALM_Z = 138.76                         # palm_lower top (138.71) + 0.05
PALM_HOLES = [(128.0, -3.0), (128.0, 5.0), (135.0, -3.0), (135.0, 5.0)]   # current wrist sleeves (kept)
PALM_SLEEVE_L = 1.0                     # 4.5 x 3.1 x 1.0 shop sleeve from the bed face up; the wrist nut seats on its top end
# The wrist screws (shoulder_clevis.py WRIST_SCREW, M3x10 from below through the palm) end in ISO 4032 M3 nuts sunk into the
# floor, one per palm sleeve, nut top 0.1 under the floor face (the floor stays one 3.5 pad). Nuts 7 mm apart in x leave 0.3
# mm between two hex pockets (corners along x) or 1.2 (flats along x), so each y row is one slot over both nuts: flats normal
# to y (the slot walls stop them turning), the hull of their two hexes, open up into the column. Above the floor face the
# back 178 cover nut (y >= 7.75 from z 142.6) leaves no room for a raised nut boss, hence sunk. The nuts go down the column
# before stage 4 meets the elbow servo, as the cover nuts.
WRIST_NUT_TOP = 0.1                     # nut top below the floor face
# ---- forearm-cover mounts (screw axes and cover unchanged): (name, z, y of the cover sleeve end = the pad's seat face, shop
# sleeve length, sleeve od, y of the screw head's bearing face on the cover). The nut seats on the sleeve's inner end.
COVER_X = 138.0
COVER = [("front_178", 145.76, -18.15, 1.5, 4.5, -22.15), ("front_187", 154.76, -22.25, 5.0, 4.0, -25.25),
         ("back_178", 145.76, 11.65, 1.5, 4.5, 16.15), ("back_187", 154.76, 15.65, 5.0, 4.0, 19.65)]
# head faces set so the forearm cover's own sleeve (pad seat face .. head face, arm_shell.py) is a shop M3 4.5 x 3.1 length:
# front 4.0 / 3.0, back 4.5 / 4.0 (were 4.094 / 3.277 / 4.592 / 3.876 tube cuts at -22.244 / -25.527 / 16.242 / 19.526); the
# front 187 head goes in (it stood 0.07 under the skin), the back 187 out 0.12 (1.1 under the skin)
# (178: the 1.5 sleeve, the flange between seat face and nut pocket 1.5 >= 2 lines; with the 1.0 sleeve it was 1.0)
# the cover's own bosses (measured on R_fore_*_hard_cover): two 9 x 9 blocks per side, x 133.5..142.5, the 178 face
# z 141.26..150.26, the 187 face z 150.26..159.26; between them the cover steps (an up face at z 150.26 from the 178 face out
# to the 187 face). The pad copies the step 1.15 mm higher (PAD_STEP_Z) so only its seat faces come near the cover (at + 1.5
# the 187 sleeve bore left 0.9 mm under the step); its seats reach 1.5 past the cover blocks in x and above (PAD_X,
# PAD_TOP_Z), the 178 seat runs down to the bed.
COVER_STEP_Z = 150.26
PAD_GAP = 1.5
PAD_STEP_Z = COVER_STEP_Z + 1.15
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
STEP_R = 0.4                            # the pad step's concave corner (y 178 seat, z PAD_STEP_Z)
SLOT_CORNER_R = 0.5                     # wrist nut slots: plan corners (2D)
SLOT_FLOOR_R = 0.14                     # wrist nut slots: concave floor rim (nut side gap NUT_GAP 0.15)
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
    import shop_sleeves as SHOP
    rep = {} if report is None else report
    E, hx, ix, holes = interface(Ts)
    ey, ez = float(E[1]), float(E[2])
    hx0, hx1 = hx - FACE_OFF - HORN_SLEEVE[2], hx - FACE_OFF          # horn cheek x
    ix0, ix1 = ix + FACE_OFF, ix + FACE_OFF + IDLER_SLEEVE[2]           # idler cheek x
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
    # 2. column: outer loft (into the bar); the pads go on it before it meets the fork (its creases round there, they did
    # not once the column was fused with the fork)
    def sec(s, off):                           # off: one inward offset, or (x0, x1, y0, y1) per side
        z, (a0, a1), (b0, b1), r = s
        o = (off,) * 4 if np.isscalar(off) else off
        f = KC.rounded_rect(a0 + o[0], a1 - o[1], b0 + o[2], b1 - o[3], max(r - min(o), 0.5))   # corners >= min(o) from the outer
        return (bd.Pos(0, 0, z) * f).outer_wire()
    outer = bd.Solid.make_loft([sec(s, 0.0) for s in COL_S])
    # 3. cover pads (one stepped block per side, the cover's 178 / 187 bosses copied): a (y, z) profile from the 178 seat
    # (down to the bed) out to the 187 seat at PAD_STEP_Z (the relief over the cover's step: that concave corner stays sharp,
    # a round would grow toward the cover), up to PAD_TOP_Z, then a 45 deg roof back into the column; extruded over PAD_X,
    # its outer corners rounded in 2D, fused before the hollow is cut (what reaches into it goes), then its joins rounded
    pads, steps, pad_y = [], [], []
    for side in (-1.0, 1.0):                   # front (-y), back (+y)
        (_, _, yl, *_), (_, _, yu, *_) = [c for c in COVER if np.sign(c[2]) == side]
        yi = yl - side * 8.0                   # inside the column
        prof = [(yi, PALM_Z), (yl, PALM_Z), (yl, PAD_STEP_Z), (yu, PAD_STEP_Z), (yu, PAD_TOP_Z),
                (yi, PAD_TOP_Z + abs(yu - yi))]
        f = KC._sketch(prof, {3: PAD_LEDGE_R, 4: PAD_TOP_R})
        blk = KC.transformed(KC.extrude_z(f, *PAD_X), YZ)
        # its x ends rounded while it is a prism: PAD_END_R[1] round the 187 seat (4 mm proud), PAD_END_R[0] round the 178 seat
        # (the column lies 0.67 behind it at the step); not the bed outline, the step's concave corner or what lies inside
        # (not the roof's ends either: rounded there, the roof-column crease could not be rounded after the fuse)
        inside = lambda m, yi=yi, side=side: side * (m[1] - yi) < 0.5  # noqa: E731
        roof = lambda m, yu=yu, side=side: side * (m[1] - yu) < -0.3 and m[2] > PAD_TOP_Z + 0.3  # noqa: E731
        r_end = lambda m, yl=yl, side=side: PAD_END_R[1] if side * (m[1] - yl) > 0.6 else PAD_END_R[0]  # noqa: E731
        blk = SC._round(blk, r_end, None, what="stage 4 pad ends",
                        where=lambda m, yl=yl, i=inside, rf=roof: m[2] > PALM_Z + 0.05 and not i(m) and not rf(m)
                        and not (abs(m[1] - yl) < 0.05 and abs(m[2] - PAD_STEP_Z) < 0.05))
        pads.append(blk); steps.append(yl); pad_y.append((yl, yu))
    body = KC.unify(largest(_bool("fuse", outer, pads)))
    is_step = lambda m: any(abs(m[1] - yl) < 0.1 and abs(m[2] - PAD_STEP_Z) < 0.1 for yl in steps)  # noqa: E731
    near_pad = lambda m: (PAD_X[0] - 3.0 < m[0] < PAD_X[1] + 3.0 and PALM_Z + 0.05 < m[2] < PAD_TOP_Z + 12.0  # noqa: E731
                          and abs(m[1]) > 8.0 and not is_step(m))
    body, left3 = _round_each(body, None, ROOT_R, where=near_pad, what="stage 4 pad-column creases")   # creases first
    body, left4 = _round_each(body, EDGE_R, None, where=near_pad, what="stage 4 pad edges")
    body, left5 = _round_each(body, EDGE_R, None, where=lambda m: m[2] < PALM_Z + 0.05, what="stage 4 foot (bed outline)")
    left3 = left3 + left4 + left5
    # the step's concave corner back to sharp: OCC carries the crease rounds along the tangent chain of the pad ends into it
    # (a round there leaves 0.3 mm to the cover's step corner); everything outward of the 178 seat plane and under the step
    # is empty by design, so that box is cut
    for yl, yu in pad_y:
        lo, hi = sorted((yl, yu + np.sign(yu) * 2.0))
        body = KC.unify(largest(_bool("cut", body, [KC.box(PAD_X[0] - 2.0, PAD_X[1] + 2.0, lo, hi, PALM_Z - 1.0, PAD_STEP_Z)])))
    # column (with pads) into the fork, the column-bar crease rounded
    body = KC.unify(largest(_bool("fuse", fork, [body])))
    body, left1 = _round_each(body, EDGE_R, ROOT_R, where=lambda m: m[2] > PAD_TOP_Z + 20.0, what="stage 4 column-bar crease")
    # 3b. the hand servo's two ear shelves (DL.EAR_SHELVES) on the column's outer side, fused before the hollow is cut (what
    # reaches into it goes), their free edges rounded
    shelves = [KC.extrude_z(KC.rounded_rect(lo[0], hi[0], lo[1], hi[1], DL.EAR_SHELF_R), lo[2], hi[2]) for lo, hi in DL.EAR_SHELVES]
    body = KC.unify(largest(_bool("fuse", body, shelves)))
    in_shelf = lambda m: any(lo[0] + 0.3 < m[0] < hi[0] + 0.3 and lo[1] - 0.3 < m[1] < hi[1] + 0.3 and lo[2] - 0.3 < m[2] < hi[2] + 0.3  # noqa: E731
                             for lo, hi in DL.EAR_SHELVES)
    body, left11 = _round_each(body, EDGE_R, None, where=in_shelf, what="stage 4 servo ear shelves")   # joins left sharp: OCC crashes rounding them (1.2 and 0.5 tried)
    # 4. hollow: the outer sections offset inward at the same z, so the inner loft follows the outer one (lofted from the
    # floor instead, its spline bent away and left 1.09 mm in the front wall); the front by COL_WALL_FRONT, as it leans back.
    # Cut off at the floor, carried straight up through the bar (the hand / tool path to the cover nuts), floor rim rounded
    zf = PALM_Z + COL_FLOOR
    s2 = COL_S[2]; s3 = (ez - BAR_R + 10.0,) + COL_S[2][1:]   # the window runs out through the bar (no flat step in its arc)
    wo = (COL_WALL, COL_WALL, COL_WALL_FRONT, COL_WALL)
    hol = bd.Solid.make_loft([sec(s, wo) for s in COL_S])
    hol = KC.unify(largest(_bool("cut", hol, [KC.box(100.0, 170.0, -40.0, 40.0, PALM_Z - 1.0, zf)])))
    (a0, a1), (b0, b1) = s2[1], s2[2]
    top = KC.extrude_z(KC.rounded_rect(a0 + wo[0], a1 - wo[1], b0 + wo[2], b1 - wo[3], max(s2[3] - min(wo), 0.5)),
                       s2[0] - 0.01, s3[0])
    hol = KC.unify(largest(_bool("fuse", hol, [top])))
    hol = KC.round_edges(hol, 1.0, where=lambda m: m[2] < zf + 0.05, what="stage 4 hollow floor")
    body = KC.unify(largest(_bool("cut", body, [hol])))
    body, left2 = _round_each(body, EDGE_R, None, where=lambda m: m[2] > s2[0] - 3.0, what="stage 4 bar window")
    # 5. cutters
    cut, sleeves, slist = [], [], []
    XZ = _xz()
    def y_hole(r, zc, ya, yb):                 # teardrop along y at x COVER_X (apex +z)
        lo, hi = sorted((-ya, -yb))
        return KC.transformed(KC.extrude_z(KC.teardrop(COVER_X, zc, r, up=UP, tip_r=SC.TEAR_TIP_R), lo, hi), XZ)
    def x_hole(yc, zc, r, x0, x1, top=None):   # teardrop along x (apex +z), optionally its roof cut flat at `top`
        return KC.transformed(KC.extrude_z(KC.teardrop(yc, zc, r, up=UP, top=top, tip_r=SC.TEAR_TIP_R), x0, x1), YZ)
    for lab, p in holes["horn"]:
        cut.append(x_hole(p[1], p[2], HORN_SLEEVE[0], hx0 - 1.0, hx1 + 0.5, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([hx1, p[1], p[2]]), np.array([hx1 - HORN_SLEEVE[2], p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, HORN_SLEEVE[0], HORN_SLEEVE[1]))
        slist.append(dict(hole=lab, screw=HORN_SCREW, shop=SHOP.shop_sleeve("M3", HORN_SLEEVE[2] + 0.02),
                          at=np.round(p, 2).tolist()))
    cut.append(x_hole(ey, ez, ROCKER_R, hx0 - 1.0, hx1 + 0.5, top=CENTRE_TOP))
    for lab, p in holes["idler"]:
        cut.append(x_hole(p[1], p[2], IDLER_SLEEVE[0], ix0 - 0.5, ix1 + 1.0, top=LOW_SLEEVE_TOP if p[2] < ez - 1.0 else None))
        a, b = np.array([ix0, p[1], p[2]]), np.array([ix0 + IDLER_SLEEVE[2], p[1], p[2]])
        sleeves.append(KC.sleeve(a, b, IDLER_SLEEVE[0], IDLER_SLEEVE[1]))
        slist.append(dict(hole=lab, screw="M3x6 ISO 7380", shop=SHOP.shop_sleeve("M3", IDLER_SLEEVE[2] + 0.01), at=np.round(p, 2).tolist()))
    cut.append(x_hole(ey, ez, IDLER_CENTRE_R, ix0 - 0.5, ix1 + 1.0, top=CENTRE_TOP))
    wn = []
    for x, y in PALM_HOLES:                    # vertical (print z): plain bores, sleeves from the bed face, the nut on top
        c = 2.25 + PALM_BED_CHAMFER + 1.0      # entry chamfer: the cone reaches the bore radius 0.3 above the bed
        cut.append(KC.revolved((x, y, PALM_Z - 1.0), (0, 0, 1), [(0, 0), (c, 0), (2.25, c - 2.25), (2.25, zf - PALM_Z + 2.0),
                                                                 (0, zf - PALM_Z + 2.0)]))
        sh = SHOP.shop_sleeve("M3", PALM_SLEEVE_L)
        assert sh["length"] == PALM_SLEEVE_L and sh["pieces"] == 1, sh
        sleeves.append(KC.sleeve((x, y, PALM_Z), (x, y, PALM_Z + sh["length"]), 2.25, 1.55))
        z0 = PALM_Z + sh["length"]; z1 = z0 + NUT_T
        assert z1 <= zf - WRIST_NUT_TOP + 1e-6, (z1, zf)
        slist.append(dict(hole=f"palm ({x}, {y})", screw="R_wrist_M3x10 from below (palm) + ISO 4032 M3 nut", shop=sh, at=[x, y, PALM_Z],
                          wrist_nut_z=[round(z0, 3), round(z1, 3)]))
        wn.append(dict(name=f"wrist ({x}, {y})", x=x, y=y, z0=round(z0, 3), z1=round(z1, 3)))
    for y in sorted({y for _, y in PALM_HOLES}):   # one twin-nut slot per row: the hull of the two hexes (flats normal to y)
        xs = [x for x, yy in PALM_HOLES if yy == y]
        a = NUT_AF / 2 + NUT_GAP; c = a / np.cos(np.radians(30))
        x0, x1 = min(xs), max(xs)
        # its 6 corners rounded SLOT_CORNER_R in 2D (each 0.08 mm in from the hull, the nut's corners keep 0.10), so its mouth and
        # floor rims are one tangent chain each and round in one call
        slot = KC._sketch([(x0 - c, y), (x0 - c / 2, y - a), (x1 + c / 2, y - a), (x1 + c, y), (x1 + c / 2, y + a), (x0 - c / 2, y + a)],
                          {i: SLOT_CORNER_R for i in range(6)})
        cut.append(KC.extrude_z(slot, wn[0]["z0"], zf + 1.1))   # up through the hollow floor's 1.0 rim round
    # the hand drive (DL): the three lines up through the floor, the redirect pin across the column (front and back walls), the
    # main line out through the outer wall, an M2 hole and a nut pocket (from below) in each ear shelf
    for x, y in DL.LINE_HOLES.values():
        cut.append(KC.cyl((x, y, PALM_Z - 1.0), (x, y, zf + 1.0), DL.FLOOR_HOLE_R))
    rx, rz = DL.REDIRECT
    cut.append(KC.transformed(KC.extrude_z(KC.teardrop(rx, rz, DL.REDIRECT_R, up=UP, tip_r=SC.TEAR_TIP_R), -40.0, 40.0), XZ))
    cut.append(x_hole(DL.PLATE_MAIN[1], DL.LINE_Z, DL.MAIN_HOLE_R, 138.0, 150.0))
    for (hx, hy), (lo, hi) in zip(DL.EAR_HOLES, DL.EAR_SHELVES):   # M2 clearance (the M2x8 up from below, its nut on the ear)
        cut.append(KC.cyl((hx, hy, lo[2] - 1.0), (hx, hy, hi[2] + 1.0), 1.1))
    nuts = []
    for name, z, yo, L, od, yhead in COVER:    # y holes: shop sleeve from the seat in, the nut on its inner end, hex pocket
        d = -1.0 if yo > 0 else 1.0             # into the column
        sh = SHOP.shop_sleeve("M3", L, od=od)
        assert sh["length"] == L and sh["pieces"] == 1, sh
        y1 = yo + d * L                         # sleeve end = nut seat
        yn = y1 + d * NUT_T                     # nut's far face
        cut.append(y_hole(M3_CLEAR, z, yo - 1.0 * d, yn + 2.0 * d))
        cut.append(y_hole(od / 2, z, yo - 0.5 * d, y1))
        sleeves.append(KC.sleeve((COVER_X, yo, z), (COVER_X, y1, z), od / 2, sh["id"] / 2))
        need = abs(yn - yhead) + 0.5            # head face .. nut far face + 0.5 protrusion
        Ls = min(l for l in (8, 10, 12, 14, 16) if l >= need - 1e-6)
        slist.append(dict(hole=f"cover {name}", screw=f"M3x{Ls} (head face y {yhead}) + ISO 4032 M3 nut", shop=sh, at=[COVER_X, yo, z],
                          cover=name, screw_mm=Ls, head_face_y=yhead,
                          nut_y=[round(y1, 3), round(yn, 3)], screw_tip_y=round(yhead + d * Ls, 3),
                          protrusion_mm=round(Ls - abs(yn - yhead), 3)))
        nuts.append(dict(name=name, y0=y1, y1=yn, z=z))
        # hex pocket (flats normal to x, corners along z, as the nut), from the seat through the wall into the hollow
        a = NUT_AF / 2 + NUT_GAP; c = a / np.cos(np.radians(30))
        hexf = bd.Polygon(*[(COVER_X, z + c), (COVER_X + a, z + c / 2), (COVER_X + a, z - c / 2), (COVER_X, z - c),
                            (COVER_X - a, z - c / 2), (COVER_X - a, z + c / 2)], align=None).faces()[0]
        lo, hi = sorted((-y1, -(yn + 3.0 * d)))
        cut.append(KC.transformed(KC.extrude_z(hexf, lo, hi), XZ))
    part = body
    for c in cut:
        part = largest(_bool("cut", part, [c]))
    # what the pads' step cut left sharp: the step's concave corner (y = 178 seat plane, z PAD_STEP_Z) rounded STEP_R, small
    # enough to stay 1.1 mm off the cover's step corner (1.15 below it), and the short corners where the cut meets the pad
    # ends' rounds G_MOUTH_R. Rounded on the finished part: rounded before the hollow cut, that boolean came out invalid
    at_step = lambda m: (PAD_X[0] - 0.5 < m[0] < PAD_X[1] + 0.5 and PAD_STEP_Z - 0.7 < m[2] < PAD_STEP_Z + 0.05  # noqa: E731
                         and any(-0.05 < np.sign(yl) * (m[1] - yl) < 0.7 for yl in steps))
    part, left8 = _round_each(part, SC.G_MOUTH_R, STEP_R, where=at_step, what="stage 4 pad step")
    # the wrist nut slots: mouths on the floor face rounded G_MOUTH_R, their floor's concave rim SLOT_FLOOR_R (inside the
    # nut's 0.15 side gap; the nut seats on the sleeve end and the floor inside the rim)
    rows = sorted({y for _, y in PALM_HOLES}); a_s = NUT_AF / 2 + NUT_GAP; c_s = a_s / np.cos(np.radians(30))
    xs_s = (min(x for x, _ in PALM_HOLES) - c_s - 0.05, max(x for x, _ in PALM_HOLES) + c_s + 0.05)
    in_slot = lambda m: xs_s[0] < m[0] < xs_s[1] and any(abs(m[1] - y) < a_s + 0.05 for y in rows)  # noqa: E731
    part, left9 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 wrist slot mouths",
                              where=lambda m: in_slot(m) and zf - 0.05 < m[2] < zf + 0.6)
    part, left10 = _round_each(part, None, SLOT_FLOOR_R, what="stage 4 wrist slot floors",
                               where=lambda m: in_slot(m) and abs(m[2] - wn[0]["z0"]) < 0.05)
    # the idler centre hole's outer mouth (no sleeve, no mate there) rounded G_MOUTH_R
    part, left6 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 idler centre mouth",
                              where=lambda m: abs(m[0] - ix1) < 0.05 and np.hypot(m[1] - ey, m[2] - ez) < IDLER_CENTRE_R * 1.5)
    # the rocker hole's outer mouth (on the 4.98 cheek's outer face, free since the washers went) rounded G_MOUTH_R too
    part, left7 = _round_each(part, SC.G_MOUTH_R, None, what="stage 4 rocker hole mouth",
                              where=lambda m: abs(m[0] - hx0) < 0.05 and np.hypot(m[1] - ey, m[2] - ez) < ROCKER_R * 1.5)
    # the drive's holes: their mouths rounded G_MOUTH_R (floor holes top and bottom, the redirect pin's two, the main line's, the
    # shelves' four)
    drive_pts = [np.array([x, y, z]) for x, y in DL.LINE_HOLES.values() for z in (PALM_Z, zf)] + \
        [np.array([hx, hy, z]) for (hx, hy), (lo, hi) in zip(DL.EAR_HOLES, DL.EAR_SHELVES) for z in (lo[2], hi[2])]
    near_drive = lambda m: any(np.linalg.norm(np.asarray(m[:3]) - q) < 2.0 for q in drive_pts) or (  # noqa: E731
        abs(m[0] - DL.REDIRECT[0]) < 1.6 and abs(m[2] - DL.REDIRECT[1]) < 1.6) or (abs(m[1] - DL.PLATE_MAIN[1]) < 1.6 and abs(m[2] - DL.LINE_Z) < 1.6)
    part, left12 = _round_each(part, SC.G_MOUTH_R, None, where=near_drive, what="stage 4 hand-drive hole mouths")
    left6 = left6 + left7 + left8 + left9 + left10 + left11 + left12
    still = {tuple(np.round(KC.edge_mid(e), 2)) for e, _ in SC._sharp(part)}
    left = sorted({tuple(q) for q in left0 + left1 + left2 + left3 + left6 if tuple(np.round(q, 2)) in still})
    rep.update(edges_left_sharp=[list(q) for q in left], volume_mm3=round(part.volume, 1), elbow_axis=np.round(E, 3).tolist(),
               horn_cheek_x=[round(hx0, 3), round(hx1, 3)], idler_cheek_x=[round(ix0, 3), round(ix1, 3)], sleeves=slist,
               nuts=nuts, wrist_nuts=wn, hand_drive=dict(line_holes=DL.LINE_HOLES, redirect=DL.REDIRECT, ear_shelves=DL.EAR_SHELVES))
    return part, sleeves


def to_mesh(sh, tol=0.03, ang=0.2):
    import trimesh
    v, f = sh.tessellate(tol, ang)
    return trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f)


if __name__ == "__main__":
    import build123d as bd
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    part, sleeves = build_stage4(rep)
    rep["sleeves_volume_mm3"] = round(sum(s.volume for s in sleeves), 2)
    rep["mass_g_paht_cf"] = round(part.volume * 1.06e-3, 2)
    bd.export_step(part, str(OUT / "stage4_y.step"))
    bd.export_step(bd.Compound(sleeves), str(OUT / "stage4_y_sleeves.step"))
    for nm, sh in (("stage4_y", part), ("stage4_y_sleeves", bd.Compound(sleeves))):
        m = to_mesh(sh)
        np.savez_compressed(OUT / f"{nm}.npz", vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
    (OUT / "stage4_y_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "sleeves"}, default=str))
    print("valid", part.is_valid, "solids", len(part.solids()))
