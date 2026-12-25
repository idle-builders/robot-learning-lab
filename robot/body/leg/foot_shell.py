"""Foot shell ("boot") and TPU sole: the foot's cover as ONE parametric surface on the arm-shell recipe, plus the sole
under it (owner 2026-12-08: "Foot shell and bottom need a complete redesign. That currently is basically throw away.").
Candidate 3, chosen by the owner 2026-12-11 ("Take C3, fix turn in control"; the clockwise-turn falls are controller work,
Idle T-ekfqjr). `build` writes its three parts per foot into the body chain (generator foot-shell, foot_shell.bom.yaml) and
replaces today's boot (R/L_foot_boot_shell, R/L_foot_boot_heel_shell and their PA2x8 / M2 washer retention), sole shell
(R/L_foot_sole_shell) and TPU pad (R/L_sensor_pocket_pad_v19) in the roll-flip manifest; the left foot is the x-mirror.
The foot plate (R_foot_monocoque_combined), the foot-roll ST3215, the ankle coupler, the FSR stacks and the sole bond film
(R_sole_pad_bond_v19, 3M 467MP, recessed into the sole's top) stay. Candidate 3 is candidate 2 (form approved 2026-12-08)
with a medial heel taper (HEEL_*, heel_taper): physics on candidate 2 had the soles meet at the medial heel corners in the
clockwise turn in place. Candidates 1, 2 and 2b, and the C2 / C3 comparison, are in Git history.

Kit pattern (docs/design/design-kit.md section 2):

  master    design_kit.shell.Sweep with a straight horizontal spine along the foot (heel -> toe, -y) at the sole top Z_BASE:
            planar sections normal to y, a superellipse |u/a|^n + |v/b|^n = 1 (u = x: a_out outboard, a_in inboard; v = z:
            b above the sole; the half below is the mirror and is cut off at Z_BASE, so the side walls meet the sole
            vertically). Departs from the kit's natural cubic: every ring column is one quintic spline over the stations
            (C4) with zero slope and zero curvature at the end stations, the spine exactly straight, and the dome caps at
            both ends (g(q) = (1 - h^q)^(1/q), q > 2, also zero slope and curvature at their base) join curvature-continuous
            (G2). Caps' exponents and tips are fitted with the stations.
  needs     true distances: every requirement point is inflated to a sphere of its need and the sphere held radially
            (`inflate`), so the need holds along the skin's normal in the caps and on the slopes too (candidate 1 used the
            radial gap in the section, short in the caps). The shin covers swept over pitch x roll stay RUN_CLEAR outside
            (an EXCLUDE set) wherever there is wall.
  wall      WALL 2.1 mm inward along the surface normal (as the thigh: 5 lines of 0.42); open at the bottom (the plate and sole
            close it).
  opening   one closed curve in the roll joint's own coordinates (phi about the roll axis from outboard +x toward up +z, y
            along the axis), cut through the wall: the main mouth, a superellipse (the arm hood's rim pattern) holding every
            wall point the ankle-pitch link comes within RUN_CLEAR of over roll -20..20 (true distance, 81 poses), joined by
            a soft minimum to a small relief superellipse holding the wall points the swept shin covers come within RUN_CLEAR
            of. The relief exists because at pitch -25 / roll +20 the front cover's inboard bottom corner comes 2.8 mm from
            the roll servo case's top edge, where a closed wall needs GAP + WALL + RUN_CLEAR = 5.1 mm. Nothing else is open.
  split     the coupler plate behind the roll servo goes through the boot to the horn, so no single direction puts a
            closed boot on: a plane 0.5 mm toe-side of the opening's back edge (0.3 mm gap, the kit's static split) makes the
            toe part (slides on from the toe along +y) and the heel cap (slides on from behind along -y), both after the foot
            screws and the coupler. Measured with straight-path overlap (`assembly`). The toe part's two corner strips between
            the opening and the plane are cut away where narrower than 1.5 mm, so the opening's back corners are not one
            curve with it (the kit's approved exception, owner 2026-12-12; SPLIT).
  retention one M2x6 per part along its slide direction into a brass M2 x 3 heat-set insert in each of the plate's two boot
            bosses (toe x 52 z 9.7, heel x 50.5 z 8; the manifest's shell_pass.boot.screws; foot_screws.py cuts the insert's
            hole): a pad inside the part seats on the boss face, a pressed set tube 3.5 / 2.1 x 2 carries the clamp, the
            button head sits in a dia 4.0 well under the skin (RET, `retain`; hardware set, T-g66znp; the insert is
            foot_screws.py's part).
  heel      candidate 3: the medial half-section's width scales with w(y) from y 12 to the heel tip, the boot's base outline
            an elastica in plan between the parts' need, the toe part's slide line over the plate rail, candidate 2's
            outline and today's foot outline (see HEEL_*); the sole follows the footprint. measure also writes the physics
            contact mesh (the sole + the boot below 15 mm above the ground, filled): R_foot_contact_c<N>.stl.
  sole      TPU 95A, bottom at GROUND (z -2, today's ground plane) with the clipped, chamfered contact face, bevelled out to
            the boot's footprint at Z_BASE (the monocoque bottom); top-open pockets for the three FSR 402 stacks at today's
            sites (foot-contact-coupon.json stack: head 19.4, neck 14, tail 10 x 22, floors at the actuator and tail bottoms).

  .venv/bin/python -B robot/body/components/parts.py build foot.shell --level final                             # build
  python3 infra/tools/memguard.py --timeout-s 1800 -- .venv/bin/python -B robot/body/leg/foot_shell.py design   # stations + caps + opening, printed
  python3 infra/tools/memguard.py --timeout-s 900 -- .venv/bin/python -B robot/body/leg/foot_shell.py margins   # requirement margins per point set
  python3 infra/tools/memguard.py --timeout-s 1800 -- .venv/bin/python -B robot/body/leg/foot_shell.py measure  # all measurements -> report
  python3 infra/tools/memguard.py --timeout-s 900 -- .venv/bin/python -B robot/body/leg/foot_shell.py views    # renders + skin profile
  ... foot_shell.py taper                                    # the heel taper fit
  ... foot_shell.py views standing                          # a subset of the renders
  ... foot_shell.py views body                              # as built in the body, with the retention close-ups
  ... foot_shell.py split 0 0.5 -0.5:1.5                    # split options (shift[:trim]) from the opening's back edge
`build` reads the roll-flip manifest (BUILD_MANIFEST) before the foot shell is in it and writes BUILD_OUT; the other
commands read the body manifest (bom_config.body_manifest()) of BODY_ROOT (default this checkout; APE_BODY_ROOT points at
another checkout, read only). Derived meshes and the report go to OUT (.cache/work/foot-shell); renders to RENDERS.
Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
from checks import bodylib as F  # noqa: E402
from design_kit import shell as K  # noqa: E402

BODY_ROOT = Path(os.environ.get("APE_BODY_ROOT", str(ROOT)))
MANIFEST = None        # the manifest every body read uses: the body manifest (read only), or BUILD_MANIFEST in `build`
BUILD_MANIFEST = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"   # build edits it in place
BUILD_OUT = ROOT / "artifacts/robot/body/leg/foot-shell"   # build: parts/<side>_foot_{boot_toe,boot_heel,sole_tpu}.stl, report.json
OUT = Path(os.environ.get("FOOT_OUT", str(ROOT / ".cache/work/foot-shell")))
RENDERS = Path(os.environ.get("FOOT_RENDERS", str(ROOT / ".bookkeeping/foot-shell/renders")))
PREFIX = "foot-shell"     # render file names

WALL = 2.1            # boot wall along the normal (as the thigh shell, 5 lines of 0.42)
GAP = 1.5             # static: inner face to the foot link's own parts (as the leg shell)
RUN_CLEAR = 1.5       # moving pairs (owner 1.5-2 mm)
Z_BASE = 2.0          # monocoque bottom = sole top = boot rim
GROUND = -2.0         # sole bottom (today's ground plane: the TPU pad bottom)
PLATE = dict(x=(17.6, 95.6), y=(-67.45, 44.4))   # R_foot_monocoque_combined bounds (mm): today's footprint 78 x 112
PLATE_PART = "R_foot_monocoque_combined"
CX = round((PLATE["x"][0] + PLATE["x"][1]) / 2.0, 2)   # spine x: the plate's centre line
ROLL_O = np.array([67.0, -13.5, 19.0])           # R_ankle_roll origin (manifest); axis +y
# the shin covers' clearance envelope (candidate 2b; candidate 2 used the box pitch -40..30 x roll +-20, a stress test, not
# an owner target): the declared range (pitch +-25 x roll +-20) united with the motion library's ankle paths, every frame
# widened by LIB_MARGIN deg in pitch and in roll (a square). The library: R qpos 21 / 22 (pitch, roll), L qpos 27 / 28 as the
# right foot unchanged (the manifest's L_ankle_roll axis is -y, the mirror of R's +y, and both pitch axes +x, so mirroring
# keeps the values; side-sway's R / L roll correlate -1.0). motions.json's joint_names order is not the qpos order.
LIB_MARGIN = 2.0
LIB_QPOS = dict(R=(21, 22), L=(27, 28))
COVER_BOX = (-40.0, 30.0)        # the shin covers' pitch range (candidates 2, 3); the envelope is measured for information
ENV_RES = 0.25                   # deg: the envelope's mask grid (its outline is within this of the true one, inward)
NO_WALL_D = float(os.environ.get("FOOT_NO_WALL_D", 7.0))   # see requirements(): the least relief of the feasible ones (scan 2026-12-09)
NO_WALL_PHI = float(os.environ.get("FOOT_NO_WALL_PHI", 150.0)); NO_WALL_Y = 5.0   # and the inboard flank in front of the mouth
TIP = dict(toe=PLATE["y"][0] - GAP - WALL, heel=PLATE["y"][1] + GAP + WALL)   # cap tips by rule
# station rule: y at the plate's toe rounding, the roll case's front face (with the idler), the case centre, its back face
# (with the horn), the heel block; x centre = the plate centre, z centre = Z_BASE. Columns as design_kit.shell.COLS:
# a_out (+x), a_in, b_front = below the sole (tied to b_back, cut off), b_back = height above the sole, n.
#                name        centre x, y, z             tilt  a_out  a_in   b_dn   b_up   n
STATIONS = (("toe",       (CX, -50.00, Z_BASE),      1.0, 43.16, 43.10, 16.06, 16.06, 2.72),
            ("instep",    (CX, -21.00, Z_BASE),      1.0, 42.86, 43.10, 32.57, 32.57, 3.40),
            ("ankle",     (CX, -1.65, Z_BASE),       1.0, 43.04, 43.10, 34.39, 34.39, 3.40),
            ("heel top",  (CX, 17.00, Z_BASE),       1.0, 41.97, 42.69, 34.64, 34.64, 2.82),
            ("heel",      (CX, 32.00, Z_BASE),       1.0, 40.52, 41.54, 32.27, 32.27, 2.67))
# fitted 2026-12-09, candidate 2 (`design` with the covers over COVER_BOX, FIT below: least boot volume + smoothness +
# exponents toward 2.6 / caps toward 3, every requirement held at its true distance; candidate 1's values in its report;
# candidate 2b's refit on the library envelope in Git history)
CAPS = dict(toe=dict(tip=-71.30, p=2.85, p_y=2.90), heel=dict(tip=48.23, p=2.77, p_y=2.78))   # plan / side dome
# exponents and tips: fitted with the stations (start: the rule tips + 2.5 so every point starts inside)
# smooth 50: the leg's 400 scaled to the foot's 82 mm spine (the area term grows as length^2, the curvature term as
# length^-2: 400 x (82 / 150)^4 ~ 36); 25 drops the heel into a step behind the mouth, 100 / 400 lift it to the ankle's height.
# Caps: exponents 2.6..4.5 (above 2 so the dome starts with zero curvature: G2 at the joint), pulled toward 3 (curvature
# then grows linearly from the joint); tips within a few mm of the rule. tol: the sphere sampling's worst shortfall
# (128 directions, 0.065 mm at 3.6 mm) rounded up; tol_in more on the inside sets (the static gaps read 1.49 with 0.1:
# the measure's surface sampling). raise_w: the look target, per station a pull on its height against the
# volume term: the heel cap rises 2.3 mm so its top lines up with the ankle hump (0.25 makes a tall heel counter up to the
# back cover, foot-redesign2-heel-options.png; in front of the coupler the front cover already binds the top).
# soft_exclude: the shin covers enter as a penalty (per mm^2 of shortfall, summed over the binding points), not a hard
# constraint: near the roll case no wall fits (the cover comes 0.05..2.8 mm from the case at the envelope's toe-up,
# roll + corner), so the skin gives way as far as the case allows and the opening's relief takes the rest.
FIT = dict(smooth=50.0, n_pref=2.6, n_weight=0.5, w_min=6.0, w_max=60.0, n_min=2.2, n_max=3.4, cap_p=(2.6, 4.5), cap_pref=3.0,
           toe_tip=(TIP["toe"] - 6.0, TIP["toe"] + 1.0), heel_tip=(TIP["heel"] - 1.0, TIP["heel"] + 6.0), tol=0.1, tol_in=0.15, raise_w={"heel top": 0.1, "heel": 0.1},
           soft_exclude=0.0)
# opening: superellipses in (phi deg about the roll axis from +x toward +z, y mm), |dphi/phi_h|^m + |dy/y_h|^m < 1, r0 < rho < r1:
# the main mouth (the coupler) joined by a soft minimum with the relief (the front shin cover's inboard corner)
MOUTH_M, RELIEF_M, MOUTH_K, RELIEF_OVERLAP = 8.0, 4.0, 12.0, 2.0
MOUTH = dict(main=dict(phi_c=103.54, phi_h=73.50, y_c=11.52, y_h=12.06, m=8.0),
             relief=dict(phi_c=145.52, phi_h=26.51, y_c=-7.18, y_h=8.64, m=4.0), k=MOUTH_K, r0=4.0, r1=80.0)
# fitted 2026-12-09, candidate 2 (`design`, covers over COVER_BOX): main phi 30.0..177.0 deg, y -0.5..23.6; relief phi
# 119.0..172.0, y -15.8..1.5 (the cover need: phi 119.0..171.7, y -15.8..-1.0). The relief exists because at pitch -25 /
# roll +20 the front cover's inboard bottom corner comes 2.8 mm from the roll case, under the 5.1 mm a wall needs.
# toe part / heel cap (fix A, owner 2026-12-12: "Fix A, then merge"): a plane normal to the roll axis `shift` mm from the
# opening's back edge (split_of; -: toward the toe), so the heel cap's front is one plane, with the toe part's two corner
# strips behind the opening cut away where narrower than `trim` mm (trim_cutter). At the edge itself the toe part ended in a
# knife edge (54.5 mm2 of wall under one line, features down to 0.01 mm); screened 2026-12-12 (`split`): -0.5:1.5 leaves no
# wall under two lines and no thin feature, the toe's medial end at x 14.63 (rail 14.7), the toe's path 0.07 mm3, the heel
# cap's free; the opening grows about 5 mm2 at its two back corners. The heel taper keeps the edge (heel_taper).
SPLIT = dict(gap=0.3, shift=-0.5, trim=1.5)
MATERIAL = dict(boot="Bambu ABS", sole="Bambu TPU 95A HF")   # measure's masses; build takes each part's from its definition
SOLE_EDGE = 0.8                  # sole bottom edge chamfer (mm)
# the sole's medial (inboard) edge at today's line (R_sensor_pocket_pad_v19 / plate x min): physics on candidate 1 (its
# contact face 3.7 mm further inboard) had the swing foot land on the other sole in all four turns in place, 55-150 mm2,
# 12 of 16 worlds fell in the clockwise 30 deg/s turn (coordinator 2026-12-09). The extra width stays outboard, toe, heel.
# This clips the outline before the ground chamfer; the medial bevel opens out from the clip to the boot's footprint.
SOLE_MEDIAL_X = PLATE["x"][0]
SOLE_MEDIAL_R = 6.0              # rounding of the clipped outline's two corners (mm)
# the boot's medial face is held by the plate's inboard rail (x 17.6, up to z 13.8 over y -26..16) + GAP + WALL: x 14.0 at
# best; the fit may not go further inboard than this (it would, to dodge the shin covers with lower shoulders)
BOOT_MEDIAL_X = 13.5
# candidate 3, the medial heel. Physics on candidate 2 (2026-12-10, cove50-wbc-foot-sole-c2-20261210; docs/research/
# mechanical-design.md section 7): in the clockwise 30 deg/s turn in place the soles met at the MEDIAL HEEL CORNERS (R foot
# frame x -45..-50 = manifest y 31.5..36.5; L x -58 = y 39 on the right foot), the other foot 1.5-11 mm up, and 13 of 16
# worlds fell (today's foot: none); today's heel tapers on the medial side, candidate 2's did not. Candidate 3 changes only
# that: the boot's medial half-width at the base w(y) (inboard of the spine; the medial half-section scales with it at every
# height, so its widest point stays the base and the face below 15 mm above the ground is never inboard of the footprint)
# narrows from HEEL_START to the heel tip, and the sole, the footprint clipped at SOLE_MEDIAL_X, follows it. w is the
# smoothest (least integral of w''^2) between: candidate 2's (never wider); the foot link's parts (every requirement point
# inside at its true distance + the fit's tol); the toe part sliding on over the plate's medial rail (x 17.6, z 2..13.8,
# y -26..16): its outer face at most HEEL_SLIDE_X up to the split, the heel cap free; and from HEEL_TODAY_Y on, today's
# outline + HEEL_MARGIN, or the parts' need + HEEL_SLACK where the plate's heel corner + GAP + WALL leaves no room for it.
# Today's: the R3 foot x 1.3 in physics (feet-c2.json arms.baseline.R footprint, its bottom face), medial side, manifest
# (x, y) mm, from the mid-foot to the medial end of its heel edge (the edge runs on to x 68.38, y 44.28).
TODAY_HEEL = ((17.714, -41.174), (17.945, 19.954), (18.839, 24.073), (19.992, 27.149), (20.605, 28.445), (20.977, 29.232),
              (22.205, 31.280), (25.363, 35.296), (27.450, 37.308), (30.311, 39.530), (36.542, 42.633), (40.620, 43.800))
HEEL_START = 12.0        # y: candidate 2's below
# the toe part's medial outer face at the base up to the split: it slides on over the rail, and its wall leans in 0.5-1 mm
# by the rail's top (z 13.8); at 15.2 the path overlaps the plate 4.7 mm3, at 14.9 2.1, at 14.7 0.28 (candidate 2: 0.24)
HEEL_SLIDE_X = PLATE["x"][0] - WALL - 0.8
# from y 26 (22 mm before the heel tip) on: the toe part's slide line holds x <= 14.7 up to the split (y 23.4), today's is
# at 19.5 by y 25; the bend just behind the split has a 2.4 mm plan radius from 26, 2.9 from 27, 3.6 from 28 (scan
# 2026-12-11, `taper`)
HEEL_TODAY_Y = float(os.environ.get("FOOT_HEEL_TODAY_Y", 26.0))
HEEL_MARGIN = 0.3        # mm outboard of today's outline
HEEL_SLACK = 1.0         # mm: where today's is out of reach (or within this of it), the outline within this of the parts'
# need; 0.25 pins it to the need and the back corner's plan radius drops to 1.6 mm (1.0: 2.7), 2 and more leave a step
HEEL_DY = 0.1            # mm: the need's node spacing in y
HEEL_DPHI = 0.25         # deg: the plan curve's node spacing about (CX, HEEL_START)
# FSR 402 stack pockets (robot/electronics/sensing/foot-contact-coupon.json "stack"); tail direction per site from the
# sensor's own extent (toe: +y, heel: -y, mid: +x)
POCKET = dict(head_d=19.4, head_floor=0.77, neck_w=14.0, neck=(6.0, 12.0), tail_w=10.0, tail_len=22.0, tail_floor=0.95)
SITES = ("toe_lateral", "heel_lateral", "mid_medial")
# Hardware set (T-g66znp; owner T-nbjes7: PA2 thread-forming screws become M2 screws into the M2 x 3 heat-set insert): the screw
# is the set's M2 button head into a brass M2 x 3 insert flush with the boss face (foot_screws.py: hole INSERT_HOLE_D, tip bore
# beyond it to the old pilot's 6.0 mm), the sleeve the set's M2 tube 3.5 / 2.1 at the longest set length not over the 2.5 span
# below (hardware_set.tube: 2), so the head seat drops 0.5 mm toward the boss and its well deepens by that much. The head top
# is below the skin by at least 0.41 mm at the heel and 2.94 mm at the toe, measured over the head rim. The screw is the shortest set M2 length whose
# thread fills the insert (M2x6: 3.0 of 3.0 in the insert, the end 2.0 mm off the tip bore's bottom). The PA2 text below is the
# design before the set.
# Boot retention (owner 2026-12-11, "Fix both, then merge"): one PA2x8 per boot part into the foot plate's two boot bosses,
# which stay as they are (foot_screws.py boot_bosses; sites, pilot dia 1.7 x 6 from the face, from the manifest's
# shell_pass.boot.screws, which ape-proportions/shells.py writes: toe x 52 z 9.7 face y -63.25 screw +y, heel x 50.5 z 8 face
# y 44.35 screw -y; right foot). Kit fasteners (design-kit.md 2.7 and 3): the screw goes through a well in the shell into
# the boss; a round pad on the part's inside bridges its static gap (toe 4.9 mm, heel 1.7 mm on the axis) and seats on the
# boss face; a pressed shop sleeve 3.5 / 2.1 x 2.5 (the M2 default outer, shop_sleeves.json) from the boss face to the head
# seat carries the clamp; the button head sits in a dia 4.0 well (as the shin back cover's). The heel sets the length: boss
# face to skin on its axis is 3.78 mm (wall 2.1 + gap 1.68), so head 1.3 + sleeve 2.5 puts the head's top 0.02 mm over the
# skin at the axis; the 2.0 sleeve would run the screw tip to the 6.0 mm pilot's bottom. The toe takes the same sleeve (one
# size), its head 2.3 mm under the skin. Pad: wall 2.25 round the sleeve, 2.0 round the well, straight up to the skin above it
# (a round top met the toe's inner skin in a 0.05 mm slit); its bottom stays PAD_CLEAR over the plate under it (the toe's
# front ledge, z 5.4).
# Press access (T-2zsx4w; owner rule M-evmrv6, tool sizes robot/body/checks/data/press_tools.json): the heel's sleeve is pressed
# from inside (its boss-face end; the short heel cap leaves the dia 8 tip and dia 20 body free), the toe's from outside: on the
# inside the toe's crown meets the tool body (232 mm3), and the dia 4 well met the dia 8 tip (161 mm3). So the toe's well is a
# dia 8.1 press bore from the head seat out through the skin, its pad 1.0 mm round it (r 5.05, square below the axis), and the
# pad open below the bore down through its floor (the bore's bottom, z 5.65, lies under the pad floor, z 5.9; a round bore would leave a knife wedge).
def _set_retention(span=2.5):
    """(screw, sleeve, insert) of the boot retention from the hardware set (T-g66znp): the set M2 tube for the old 2.5 sleeve's span
    (hardware_set.tube), the M2 x 3 insert, and the shortest set M2 button head whose thread fills the insert from the tube's end."""
    sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import hardware_set as HS
    import screw_plan as SP
    import bom_config
    hs = HS.load()
    t = HS.tube("M2", span)
    assert t["pieces"] == 1, t
    sleeve_bom = HS.bom_line(t["line"])
    sleeve_spec = sleeve_bom["spec"]
    insert_bom = HS.bom_line("insert:M2x3-brass-heat-set")
    ins = insert_bom["spec"]
    st = SP.standards()
    h, pt = st["head_types"][hs["screws"]["head"]]["M2"], st["point_mm"]
    L = float(min(l for l in hs["screws"]["lengths_mm"]["M2"] if l - pt - t["length"] >= ins["length_mm"] - 1e-6))
    screw_bom = HS.bom_line(f"hw:M2-x-{L:g}-{hs['screws']['head'].replace(' ', '-')}")
    screw = dict(label=screw_bom["name"], name=f"M2x{L:g}", bom=screw_bom,
                 length=L, head_d=h["dk"], head_h=h["k"], shank_d=2.0, point=pt, thread_point=pt)
    sleeve = dict(od=sleeve_spec["outer_dia_mm"], id=sleeve_spec["inner_dia_mm"], length=float(sleeve_spec["length_mm"]), bom=sleeve_bom)
    insert = dict(length=ins["length_mm"], knurl_d=ins["outer_dia_mm"], hole_d=bom_config.section("foot-screws")["INSERT_HOLE_D"],
                  bore_d=1.567, bom=insert_bom)   # bore: ISO 724 M2 minor dia (the modelled thread)
    return screw, sleeve, insert


_SCREW, _SLEEVE, _INSERT = _set_retention()
RET = dict(screw=_SCREW, sleeve=_SLEEVE, insert=_INSERT, pad_r=4.0, well_d=4.0, pad_clear=0.5,
           press=dict(d=8.1, wall=1.0, halves=("toe",)))


def pad_r(half):
    """Pad radius of a boot part's retention: RET pad_r, or round a press bore its wall."""
    p = RET["press"]
    return max(RET["pad_r"], p["d"] / 2 + p["wall"]) if half in p["halves"] else RET["pad_r"]
HARDWARE_MATERIAL = "Steel 304 sleeve"   # materials.json entry of the screws and sleeves (as hardware.json's screw material)


# ---------------------------------------------------------------------------------------------- body (read only)
_MAN = None
_MESH = {}


def manifest():
    global _MAN, MANIFEST
    if _MAN is None:
        if MANIFEST is None:
            import bom_config
            MANIFEST = BODY_ROOT / bom_config.body_manifest()
        _MAN = json.loads(Path(MANIFEST).read_text())
    return _MAN


def body():
    return F.Body(manifest())


def mesh(name):
    """A manifest part's mesh (zero pose), from BODY_ROOT."""
    if name not in _MESH:
        p = body().parts[name]
        f = BODY_ROOT / p["mesh"]
        if f.suffix == ".npz":
            z = np.load(f)
            m = trimesh.Trimesh(np.asarray(z["vertices"], float), np.asarray(z["faces"]), process=True)
        else:
            m = trimesh.load(f, force="mesh", process=True)
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        _MESH[name] = m
    return _MESH[name]


def ranges():
    import bom_config
    r = bom_config.joint_ranges()
    return {k: tuple(r[k]) for k in ("R_ankle_pitch", "R_ankle_roll")}


OLD = ("boot", "sole_shell", "sensor_pocket_pad")    # today's boot (and its retention), sole shell and pad: replaced by build
NEW = ("foot_boot_toe", "foot_boot_heel", "foot_sole_tpu")    # this builder's parts (<side>_<name>)
BOND = "sole_pad_bond_v19"     # the sole bond film (3M 467MP) between plate and sole: stays, recessed into the sole's top


def foot_parts():
    """The foot link's parts the boot holds (today's boot, sole shell and pad left out; FSR stack bits lie in the sole)."""
    b = body()
    return [k for k, p in b.parts.items() if p.get("owning_link") == "R_foot" and p.get("role") != "body_shell"
            and not any(s in k for s in OLD + NEW) and not any(s in k for s in ("_sensor", "_backing", "_bond", "_actuator"))]


def coupler_parts():
    """The ankle-pitch link's parts (coupler, foot-roll horn and idler, their screws, the pitch servo output)."""
    return [k for k, p in body().parts.items() if p.get("owning_link") == "R_ankle_pitch" and k.startswith("R_")]


SHIN_COVERS = ("R_shin_front_hard_cover", "R_shin_back_hard_cover")


def rel_T(link, q):
    """Pose of `link` in the foot frame (zero-pose coordinates of the foot) at joint values q {joint: deg}."""
    b = body()
    return np.linalg.inv(b.link_T("R_foot", q)) @ b.link_T(link, q)


def _pts(names, n=4000):
    out = []
    for k in names:
        m = mesh(k)
        out.append(np.vstack([m.vertices, trimesh.sample.sample_surface(m, n, seed=1)[0]]))
    return np.vstack(out) if out else np.zeros((0, 3))


def roll_swept(P, steps=9):
    """Points P of the ankle-pitch link swept over the roll range, in the foot frame (pitch 0)."""
    lo, hi = ranges()["R_ankle_roll"]
    return np.vstack([trimesh.transform_points(P, rel_T("R_ankle_pitch", {"R_ankle_roll": a})) for a in np.linspace(lo, hi, steps)])


# ---------------------------------------------------------------------------------------------- the master surface
def sphere_dirs(n=128):
    """n unit directions spread evenly over the sphere (Fibonacci)."""
    i = np.arange(n) + 0.5
    po = np.arccos(1.0 - 2.0 * i / n); az = np.pi * (1.0 + 5 ** 0.5) * i
    return np.c_[np.cos(az) * np.sin(po), np.sin(az) * np.sin(po), np.cos(po)]


def cap_fill(p, p_y, n=400):
    """Volume share of a dome cap against the prism of its base section over the same length: int_0^1 g_x g_y dh."""
    h = (np.arange(n) + 0.5) / n
    return float(np.mean(K.dome(h, p) * K.dome(h, p_y)))


class FootSweep(K.Sweep):
    """design_kit Sweep on a straight spine along -y (sections normal to y: U = +x, V = -z) with a dome cap at both ends
    (caps: {"toe": dict(tip, p, p_y), "heel": ...}; tip = the cap's y).

    Departs from the kit's natural cubic spline on purpose: the spine is exactly straight (centre y = y0 + t, nothing
    interpolated), and each ring column (a_out, a_in, b, n) is one quintic spline (C4) with zero slope AND zero curvature
    at both end stations. The caps g(q) = (1 - h^q)^(1/q) with q > 2 also start with zero slope and zero curvature, so the
    caps join the body curvature-continuous (G2). (Candidate 1 clamped the spine's own y column with the ring columns, so
    the rows bunched at the end stations and the body met the toe dome with a 30.8 deg slope kink, the heel's 8.4 deg:
    the crease line in the renders.)"""

    def __init__(self, stations, caps=CAPS, wall=WALL, taper=None):
        super().__init__(stations, tilt_axis=(0.0, -1.0, 0.0), up=(0.0, -1.0, 0.0), u_ref=(1.0, 0.0, 0.0), cap=None, wall=wall)
        self.caps = caps
        self.taper = taper          # candidate 3: w(y), the medial half-width at the base (heel_taper), or None
        C = np.array([s[1] for s in self.st], float)
        assert np.allclose(C[:, [0, 2]], C[0, [0, 2]]) and np.all(np.diff(C[:, 1]) > 0), "straight spine along +y expected"

    def with_stations(self, stations, caps=None):
        return FootSweep(stations, caps or self.caps, self.wall)

    def _a_in(self, y, prm, gx):
        """Ring values with the medial half-width a_in replaced where the taper applies (y from its start to the heel tip):
        a_in = w(y) / gx, so the base half-width a_in x gx is w(y)."""
        if self.taper is None:
            return prm
        y = np.atleast_1d(np.asarray(y, float)); gx = np.broadcast_to(np.asarray(gx, float), y.shape)
        on = (y >= self.taper.y0) & (y <= self.caps["heel"]["tip"]) & (gx > 1e-9)
        if not on.any():
            return prm
        prm = np.array(prm, float, copy=True)
        prm[on, 1] = np.minimum(self.taper(y[on]) / gx[on], prm[on, 1])
        return prm

    @staticmethod
    def spline(tk, Vk):
        from scipy.interpolate import make_interp_spline
        z = np.zeros(np.shape(Vk)[1:])
        return make_interp_spline(tk, Vk, k=5, bc_type=([(1, z), (2, z)], [(1, z), (2, z)]), axis=0)

    def frames(self, t):
        """Centre (exactly on the straight spine), the constant frame U = +x, V = -z, N = -y, and the ring values."""
        tk, Vk = self.knots()
        t = np.clip(np.atleast_1d(np.asarray(t, float)), tk[0], tk[-1])
        n = len(t)
        C = np.c_[np.full(n, Vk[0, 0]), Vk[0, 1] + t, np.full(n, Vk[0, 2])]
        U = np.tile([1.0, 0.0, 0.0], (n, 1)); V = np.tile([0.0, 0.0, -1.0], (n, 1)); N = np.tile([0.0, -1.0, 0.0], (n, 1))
        return C, U, V, N, self.spline(tk, Vk[:, 4:])(t)

    @staticmethod
    def cap_h(ncap):
        """Height shares of the cap rows: dense at the base (the G2 joint) and at the tip (where the dome turns down)."""
        ph = np.linspace(0.0, np.pi / 2, ncap)[1:-1]
        return np.unique(np.r_[np.sin(ph) ** (2.0 / 3.0), np.linspace(0.0, 0.5, 51)[1:]])

    def _cap_rows(self, end, th, ncap):
        tk, _ = self.knots()
        C, U, V, N, prm = self.frames([0.0 if end == "toe" else tk[-1]])
        c0, U0, V0, p0 = C[0], U[0], V[0], prm[0]
        cp = self.caps[end]
        L = abs(cp["tip"] - c0[1]); d = np.array([0.0, -1.0 if end == "toe" else 1.0, 0.0])
        h = self.cap_h(ncap)
        gx = K.dome(h, cp["p"])
        P0 = np.repeat(p0[None, :], len(h), 0)
        if end == "heel":
            P0 = self._a_in(c0[1] + L * h, P0, gx)
        Rc = K.ring_r(th[None, :], P0[:, None, :], gx[:, None], K.dome(h, cp["p_y"])[:, None])
        rows = (c0 + d * (L * h)[:, None])[:, None, :] + Rc[..., None] * (np.cos(th)[None, :, None] * U0 + np.sin(th)[None, :, None] * V0)
        return rows, c0 + d * L, np.broadcast_to(c0, (len(rows), 3))

    def grid(self, dt=0.5, nth=256, ncap=60):
        tk, _ = self.knots()
        th = np.linspace(-np.pi, np.pi, nth, endpoint=False)
        t = np.arange(0.0, tk[-1] + 1e-9, dt)
        if t[-1] < tk[-1] - 1e-6:
            t = np.r_[t, tk[-1]]
        C, U, V, N, prm = self.frames(t)
        prm = self._a_in(C[:, 1], prm, 1.0)
        R = K.ring_r(th[None, :], prm[:, None, :])
        body_ = C[:, None, :] + R[..., None] * (np.cos(th)[None, :, None] * U[:, None, :] + np.sin(th)[None, :, None] * V[:, None, :])
        toe, toe_pole, toe_c = self._cap_rows("toe", th, ncap)
        heel, heel_pole, heel_c = self._cap_rows("heel", th, ncap)
        G = np.concatenate([toe[::-1], body_, heel], 0)
        cen = np.concatenate([toe_c, C, heel_c], 0)
        dth = np.roll(G, -1, 1) - np.roll(G, 1, 1)
        up = np.concatenate([np.broadcast_to(toe_pole, (1,) + G.shape[1:]), G[:-1]], 0)
        dn = np.concatenate([G[1:], np.broadcast_to(heel_pole, (1,) + G.shape[1:])], 0)
        Nv = np.cross(up - dn, dth)
        Nv /= np.linalg.norm(Nv, axis=-1, keepdims=True)
        if np.mean(np.einsum("ijk,ijk->ij", Nv, G - cen[:, None, :])) < 0:
            Nv = -Nv
        return G, (toe_pole, heel_pole), Nv

    def master(self, end_out=0.0):
        """(outer solid, inner solid) as trimesh; the boot wall is outer - inner, cut at Z_BASE."""
        G, (tp, hp), Nv = self.grid()
        outer = K.closed_solid(G, tp, hp)
        inner = K.closed_solid(G - self.wall * Nv, tp + [0.0, self.wall, 0.0], hp - [0.0, self.wall, 0.0])
        return outer, inner

    def local(self, P, dt=None):
        """Section parameter t (clipped to the body), angle th, radius rho, skin radius r_skin at th and the cap share h
        (> 0 in a cap, >= 1 past the tip)."""
        P = np.asarray(P, float)
        tk, Vk = self.knots()
        y0 = Vk[0, 1]
        t = P[:, 1] - y0
        tc = np.clip(t, 0.0, tk[-1])
        C, U, V, N, prm = self.frames(tc)
        d = P - C
        u, v = d[:, 0], -d[:, 2]
        th = np.arctan2(v, u); rho = np.hypot(u, v)
        h = np.zeros(len(P)); gx = np.ones(len(P)); gy = np.ones(len(P))
        for end, sel, dist in (("toe", t < 0.0, -t), ("heel", t > tk[-1], t - tk[-1])):
            if sel.any():
                cp = self.caps[end]
                L = abs(cp["tip"] - (y0 + (0.0 if end == "toe" else tk[-1])))
                h[sel] = dist[sel] / L
                gx[sel] = K.dome(h[sel], cp["p"]); gy[sel] = K.dome(h[sel], cp["p_y"])
        prm = self._a_in(P[:, 1], prm, gx)
        rs = K.ring_r(th, prm, gx, gy)
        return tc, th, rho, rs, h

    def margin(self, P, need, exclude=False):
        _, _, rho, rs, h = self.local(P)
        if exclude:
            return np.where(h >= 1.0, 99.0, rho - rs - need)
        return np.where(h >= 1.0, -need - 1.0, rs - rho - need)

    def fit(self, P, sg, need, *, smooth=None, n_pref=None, n_weight=None, raise_w=None, band=8.0, maxiter=400, verbose=True):
        """Ring values of every station and the caps (tip, p, p_y per end): the least boot volume (body sections + caps)
        + smooth x squared half-width curvature + pull of the exponents toward their preferred values - sum of raise_w[station]
        x that station's height above the sole (the look target: the top reaches up toward the shin covers where they
        leave room), with every point inside (sg +1) or outside (sg -1) the skin by `need`, radially in its section. The
        sets come inflated (`req_points`), so radial here = true distance there. Returns (V (stations, 5), caps, result,
        margins)."""
        from scipy.optimize import minimize
        smooth = FIT["smooth"] if smooth is None else smooth
        n_pref = FIT["n_pref"] if n_pref is None else n_pref
        n_weight = FIT["n_weight"] if n_weight is None else n_weight
        raise_w = FIT["raise_w"] if raise_w is None else raise_w
        tk, Vk = self.knots()
        y0, y1 = Vk[0, 1], Vk[-1, 1]
        t = P[:, 1] - y0
        tc = np.clip(t, 0.0, tk[-1])
        u, v = P[:, 0] - Vk[0, 0], -(P[:, 2] - Vk[0, 2])
        th, rho = np.arctan2(v, u), np.hypot(u, v)
        toe, heel = t < 0.0, t > tk[-1]
        dist = np.where(toe, -t, np.where(heel, t - tk[-1], 0.0))
        ns = len(tk)
        B = self.spline(tk, np.eye(ns))(tc)
        td = np.linspace(0.0, tk[-1], 400)
        Bd, Bdd = self.spline(tk, np.eye(ns))(td), self.spline(tk, np.eye(ns))(td, 2)
        V0 = Vk[:, 4:].copy()
        c0 = [self.caps["toe"][k] for k in ("tip", "p", "p_y")] + [self.caps["heel"][k] for k in ("tip", "p", "p_y")]

        def unpack(x):
            V = V0.copy()
            X = x[:4 * ns].reshape(-1, 4)
            V[:, 0], V[:, 1], V[:, 2], V[:, 3], V[:, 4] = X[:, 0], X[:, 1], X[:, 2], X[:, 2], X[:, 3]
            c = x[4 * ns:]
            return V, dict(toe=dict(tip=c[0], p=c[1], p_y=c[2]), heel=dict(tip=c[3], p=c[4], p_y=c[5]))

        x0 = np.r_[np.c_[V0[:, 0], V0[:, 1], V0[:, 3], V0[:, 4]].ravel(), c0]
        bnd = [(FIT["w_min"], FIT["w_max"]), (FIT["w_min"], Vk[0, 0] - BOOT_MEDIAL_X), (FIT["w_min"], FIT["w_max"]), (FIT["n_min"], FIT["n_max"])]
        bnd = bnd * ns + [FIT["toe_tip"], FIT["cap_p"], FIT["cap_p"], FIT["heel_tip"], FIT["cap_p"], FIT["cap_p"]]

        def obj(x):
            V, cp = unpack(x); W = Bd @ V
            vol = np.mean((W[:, 0] + W[:, 1]) * W[:, 3]) * tk[-1]
            for end, i in (("toe", 0), ("heel", -1)):
                L = abs(cp[end]["tip"] - (y0 if end == "toe" else y1))
                vol += L * (V[i, 0] + V[i, 1]) * V[i, 3] * cap_fill(cp[end]["p"], cp[end]["p_y"])
            dd = Bdd @ V[:, [0, 1, 3]]
            pull = n_weight * (np.sum((V[:, 4] - n_pref) ** 2) + sum((cp[e][k] - FIT["cap_pref"]) ** 2 for e in cp for k in ("p", "p_y")))
            return float(vol / (100.0 * tk[-1]) + smooth * np.mean(dd ** 2) * 100.0 + pull - sum(w * V[self.names.index(n), 3] for n, w in raise_w.items()))

        def cons_all(x):
            V, cp = unpack(x)
            prm = B @ V
            gx = np.ones(len(P)); gy = np.ones(len(P)); past = np.zeros(len(P))
            for end, sel, ye in (("toe", toe, y0), ("heel", heel, y1)):
                L = abs(cp[end]["tip"] - ye)
                h = dist[sel] / L
                gx[sel] = K.dome(h, cp[end]["p"]); gy[sel] = K.dome(h, cp[end]["p_y"])
                past[sel] = np.maximum(dist[sel] - L, 0.0)        # beyond the tip: continued so the tip feels the point
            return sg * (K.ring_r(th, prm, gx, gy) - past - rho) - need
        act = (cons_all(x0) < band) | toe | heel | (sg < 0)   # points within `band` of binding at the start (caps, covers: all)
        P, sg, need, th, rho, tc, dist, toe, heel = P[act], sg[act], need[act], th[act], rho[act], tc[act], dist[act], toe[act], heel[act]
        B = B[act]
        soft = FIT["soft_exclude"]

        def obj_soft(x):          # the exclude sets as a stiff penalty: the skin gives way where it can, the rest opens
            c = cons_all(x)[sg < 0]
            return obj(x) + soft * float(np.sum(np.minimum(c, 0.0) ** 2))
        cons = (lambda x: cons_all(x)[sg > 0]) if soft else cons_all
        r = minimize(obj_soft if soft else obj, x0, method="SLSQP", bounds=bnd, constraints=[dict(type="ineq", fun=cons)],
                     options=dict(maxiter=maxiter, ftol=1e-9))
        V, cp = unpack(r.x)
        m = cons(r.x)
        if verbose:
            print(f"  {int(act.sum())} of {len(act)} points within {band} mm of binding at the start", flush=True)
        if verbose:
            print(f"fit: {r.message} ({r.nit} it); worst margin {m.min():.3f} mm over {len(m)} points; objective {r.fun:.3f}", flush=True)
        return V, cp, r, m

    def stations_text(self, V, caps=None, fmt="{:.2f}"):
        lines = ["STATIONS = ("]
        for i, s in enumerate(self.st):
            c = s[1]
            lines.append(f'    ("{s[0]}", (CX, {c[1]:.2f}, Z_BASE), {s[2]}, ' + ", ".join(fmt.format(v) for v in V[i]) + "),")
        out = "\n".join(lines + [")"])
        if caps:
            out += "\nCAPS = dict(" + ", ".join(f"{e}=dict(tip={c['tip']:.2f}, p={c['p']:.2f}, p_y={c['p_y']:.2f})" for e, c in caps.items()) + ")"
        return out


def sweep(st=None, caps=None):
    """The master surface: the given stations / caps, else the candidate's (with the heel taper)."""
    return FootSweep(st or STATIONS, caps or CAPS, taper=heel_taper() if st is None and caps is None else None)


class Taper:
    """w(y) through the nodes (C2 cubic spline), from y0 on."""

    def __init__(self, y, w):
        from scipy.interpolate import CubicSpline
        self.y, self.w, self.y0 = np.asarray(y, float), np.asarray(w, float), float(y[0])
        self.f = CubicSpline(self.y, self.w, bc_type="not-a-knot")

    def __call__(self, y):
        return np.maximum(self.f(np.clip(y, self.y[0], self.y[-1])), 0.0)


_TAPER = None


def today_x(y):
    """Today's medial outline x at y (TODAY_HEEL; y up to 43.8, its heel edge's medial end)."""
    T = np.asarray(TODAY_HEEL)
    return np.interp(y, T[:, 1], T[:, 0])


def c2_half_width(y):
    """Candidate 2's ring at y (array): (base medial half-width a_in x gx, a_in, b_up, n, gx, gy)."""
    S = FootSweep(STATIONS, CAPS)
    tk, Vk = S.knots()
    y = np.asarray(y, float)
    _, _, _, _, prm = S.frames(np.clip(y - Vk[0, 1], 0.0, tk[-1]))
    cp = CAPS["heel"]; y1 = Vk[-1, 1]
    h = np.clip((y - y1) / (cp["tip"] - y1), 0.0, 1.0)
    gx, gy = K.dome(h, cp["p"]), K.dome(h, cp["p_y"])
    return prm[:, 1] * gx, prm[:, 1], prm[:, 3], prm[:, 4], gx, gy


_NEED = {}


def plan_radius(Y, X, y_max=None, h=0.25, arc=False):
    """Least radius of curvature (mm) of the plan curve (x, y), overall and where it bends concave (away from the foot's
    inside, the medial face hollow), resampled every h mm of arc length (arc=True: the points in order along the curve;
    else x(y)), up to y_max; and the least before y 46 (ahead of the heel's back corner)."""
    if arc:
        P = np.c_[X, Y]; s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        ss = np.arange(0.0, s_[-1], h); xx, yy = np.interp(ss, s_, X), np.interp(ss, s_, Y)
    else:
        y_max = CAPS["heel"]["tip"] - 0.5 if y_max is None else y_max
        yy = np.arange(Y[0], y_max, h); xx = np.interp(yy, Y, X)
    dx, dy = np.gradient(xx), np.gradient(yy); ddx, ddy = np.gradient(dx), np.gradient(dy)
    k = (dy * ddx - dx * ddy) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-12)    # > 0: convex (toward the inside, +x)
    i, j = int(np.argmax(np.abs(k))), int(np.argmin(k))
    a = yy < 46.0; ia = int(np.argmax(np.abs(k) * a))
    return dict(min_mm=round(float(1.0 / abs(k[i])), 1), at_y=round(float(yy[i]), 2), at_x=round(float(xx[i]), 2),
                concave_min_mm=round(float(1.0 / max(-k[j], 1e-9)), 1), concave_at_y=round(float(yy[j]), 2),
                before_y46_min_mm=round(float(1.0 / abs(k[ia])), 1), before_y46_at_y=round(float(yy[ia]), 2))


def _heel_need(Y):
    """Per node y (HEEL_DY grid) the least base half-width w that keeps every point of the inside requirement sets (the
    foot link's parts, GAP + WALL; the roll horn and idler swept, RUN_CLEAR + WALL), inflated by its need as the fit does,
    inside the medial half-section at the fit's tol (candidate 2's b and n; a superellipse: w >= |u| / (1 - |v/b|^n)^(1/n)),
    each point at its own y, on the nearest node (the rows between nodes are checked by the measure's static gaps)."""
    key = (round(float(Y[0]), 4), len(Y))
    if key not in _NEED:
        tip = CAPS["heel"]["tip"]
        S0 = FootSweep(STATIONS, CAPS)
        Q = np.vstack([inflate(P, nd, S0, True) for P, nd, inside in requirements(covers=False).values() if inside])
        Q = Q[(Q[:, 0] < CX) & (Q[:, 1] > Y[0] - 1.0) & (Q[:, 1] < tip)]
        tol = FIT["tol"] + FIT["tol_in"]
        u, v = Q[:, 0] - CX, -(Q[:, 2] - Z_BASE)
        sc = (np.hypot(u, v) + tol) / np.hypot(u, v)
        u, v = u * sc, v * sc
        _, _, b, n, _, gy = c2_half_width(Q[:, 1])
        f = 1.0 - np.abs(v / (b * gy)) ** n
        wq = np.where(f > 1e-6, np.abs(u) / np.maximum(f, 1e-6) ** (1.0 / n), 0.0)
        # as a reduction from candidate 2's at the point's own y (near the tip w changes 1 mm per 0.06 mm of y), the least
        # per nearest node
        red = np.full(len(Y), np.inf)
        k = np.clip(np.round((Q[:, 1] - Y[0]) / HEEL_DY).astype(int), 0, len(Y) - 1)
        np.minimum.at(red, k, np.maximum(c2_half_width(Q[:, 1])[0] - wq, 0.0))
        _NEED[key] = np.where(np.isfinite(red), c2_half_width(Y)[0] - red, 0.0)
    return _NEED[key]


def heel_taper(verbose=False, today_y=None, slack=None):
    """Candidate 3's medial heel taper w(y) (see HEEL_*). The medial outline of the boot's base from HEEL_START to the heel
    tip is solved in plan as a polar curve r(phi) about (CX, HEEL_START) (phi from the medial -x axis toward the heel +y),
    the least integral of its curvature squared (an elastica; scipy least_squares, every node's r between bounds): outside
    the parts' need, outboard of the toe part's slide line up to the split, inside candidate 2's outline, and from today_y
    inside today's outline + HEEL_MARGIN (or the need + HEEL_SLACK where that is out of reach). Candidate 2's at the start
    and the tip. Returns a Taper (cached for the module's constants) with the bounds and the plan radius as attributes.
    On today's body it is the taper the heel is built with (the skeleton's); solved there again on today's parts (`taper`,
    or with today_y / slack) it comes out up to 1.8 mm different."""
    global _TAPER
    if _TAPER is not None and today_y is None and slack is None:
        return _TAPER
    if not verbose and today_y is None and slack is None and not _source_body():
        t = _skeleton()["taper"]
        _TAPER = Taper(t["y"], t["w"])
        return _TAPER
    import scipy.sparse as sps
    slack = HEEL_SLACK if slack is None else slack
    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares
    today_y = HEEL_TODAY_Y if today_y is None else today_y
    tip = CAPS["heel"]["tip"]
    Y = np.r_[np.arange(HEEL_START - 2.0, tip, HEEL_DY), tip]
    wc2 = c2_half_width(Y)[0]
    need = _heel_need(Y)
    # the toe part's slide line up to the opening's back edge (as solved before fix A moved the split 0.5 mm toe-side)
    sp = dict(split_of(MOUTH)); sp["y"] = sp["edge"]
    c0 = np.array([CX, HEEL_START])

    def polar(x, y):
        return np.degrees(np.arctan2(y - c0[1], c0[0] - x)), np.hypot(c0[0] - x, y - c0[1])
    PH = np.r_[np.arange(-1.0, 90.0, HEEL_DPHI), 90.0]
    n = len(PH)

    def on_grid(x, y, how):
        """A curve's points (x, y) as r per phi node: the max (how "max") or min of the points on each node, gaps
        interpolated; nan where the curve does not reach."""
        ph, r = polar(np.asarray(x, float), np.asarray(y, float))
        k = np.round((ph - PH[0]) / HEEL_DPHI).astype(int); ok = (k >= 0) & (k < n)
        out = np.full(n, -np.inf if how == "max" else np.inf)
        (np.maximum if how == "max" else np.minimum).at(out, k[ok], r[ok])
        got = np.isfinite(out)
        if got.sum() < 2:
            return np.full(n, np.nan)
        span = (PH >= PH[got].min()) & (PH <= PH[got].max())
        res = np.full(n, np.nan); res[span] = np.interp(PH[span], PH[got], out[got])
        return res
    r_c2 = on_grid(CX - wc2, Y, "min")
    lo_pts = [(CX - need[need > 0], Y[need > 0])]
    toe = Y < sp["y"] - sp["gap"] / 2.0
    lo_pts.append((np.full(toe.sum(), HEEL_SLIDE_X), Y[toe]))
    r_lo = np.nanmax(np.vstack([on_grid(x, y, "max") for x, y in lo_pts] + [np.zeros(n)]), axis=0)
    yt = Y[(Y >= today_y) & (Y <= TODAY_HEEL[-1][1])]
    r_today = on_grid(today_x(yt) + HEEL_MARGIN, yt, "min")
    r_hi = r_c2.copy()
    reg = np.isfinite(r_today)
    r_hi[reg] = np.minimum(r_c2[reg], np.maximum(r_today[reg], r_lo[reg] + slack))
    r_lo = np.minimum(r_lo, r_hi)
    fix = np.zeros(n, bool); fix[:3] = True; fix[-1] = True
    u = np.c_[-np.cos(np.radians(PH)), np.sin(np.radians(PH))]
    free = ~fix

    def pts(rf):
        r = r_c2.copy(); r[free] = rf
        return c0 + r[:, None] * u

    def res(rf):
        P = pts(rf); d = np.diff(P, axis=0); L = np.linalg.norm(d, axis=1)
        turn = np.arctan2(d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0], np.einsum("ij,ij->i", d[:-1], d[1:]))
        return turn / np.sqrt(0.5 * (L[:-1] + L[1:]))
    J = sps.lil_matrix((n - 2, int(free.sum())))
    col = np.cumsum(free) - 1
    for i in range(n - 2):
        for j in (i, i + 1, i + 2):
            if free[j]:
                J[i, col[j]] = 1
    x0 = np.clip(r_c2[free], r_lo[free], r_hi[free])
    sol = least_squares(res, x0, bounds=(r_lo[free], np.maximum(r_hi[free], r_lo[free] + 1e-6)), jac_sparsity=J, method="trf",
                        x_scale=1.0, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000)
    rr = r_c2.copy(); rr[free] = sol.x
    # back to w(y): the curve sampled finely, x at each y node (the curve rises monotonically in y toward the tip)
    f = CubicSpline(PH, rr)
    ph = np.linspace(PH[0], 90.0, 40001); P = c0 + f(ph)[:, None] * np.c_[-np.cos(np.radians(ph)), np.sin(np.radians(ph))]
    yy = np.maximum.accumulate(P[:, 1])
    Yw = np.r_[np.arange(HEEL_START, tip, HEEL_DY / 2.0), tip]
    w = np.clip(CX - np.interp(Yw, yy, P[:, 0]), 0.0, None); w[-1] = 0.0
    T = Taper(Yw, np.minimum(w, c2_half_width(Yw)[0]))
    T.phi, T.r, T.r_lo, T.r_hi, T.r_c2, T.today_y, T.status, T.cost = PH, rr, r_lo, r_hi, r_c2, today_y, sol.status, float(sol.cost)
    T.radius = plan_radius(P[:, 1], P[:, 0], arc=True)
    if verbose:
        q = T.radius
        q2 = plan_radius(np.r_[Y[Y < 12], 12.0], np.r_[CX - wc2[Y < 12], CX - wc2[Y >= 12][0]], arc=True)
        print(f"taper (today from y {today_y}, slack {slack}): status {sol.status}, cost {sol.cost:.4f}; least plan radius {q['min_mm']} mm at y {q['at_y']} "
              f"(before y 46: {q['before_y46_min_mm']} at y {q['before_y46_at_y']}; concave {q['concave_min_mm']} mm at y {q['concave_at_y']}); x at y 24 / 26 / 28 / 30: "
              f"{np.round(CX - T(np.array([24.0, 26, 28, 30])), 2).tolist()}, today + margin {np.round(today_x(np.array([24, 26, 28, 30])) + HEEL_MARGIN, 2).tolist()}; "
              f"x at y 40..48: {np.round(CX - T(np.arange(40, 48.3, 0.5)), 2).tolist()}", flush=True)
    T.slack = slack
    if today_y == HEEL_TODAY_Y and slack == HEEL_SLACK:
        _TAPER = T
    return T


def _extremes(P, S, inside, y_bin=0.5, th_deg=2.0, r_bin=0.5):
    """The points that can bind: per (y, angle) bin the outermost (inside sets) or innermost (exclude sets) in the
    section, and in the caps also per (angle, radius) bin the one furthest toward (inside) or nearest to (exclude) the
    tip."""
    if not len(P):
        return P
    t, th, rho, _, _ = S.local(P)
    tk, Vk = S.knots()
    sgn = 1.0 if inside else -1.0
    a = np.floor(np.degrees(th) / th_deg)
    keys = [np.c_[np.floor(P[:, 1] / y_bin), a]]
    vals = [sgn * rho]
    end = np.where(P[:, 1] < Vk[0, 1], -1.0, np.where(P[:, 1] > Vk[-1, 1], 1.0, 0.0))
    keys.append(np.c_[a, np.floor(rho / r_bin) + 1e4 * end])
    vals.append(np.where(end != 0, sgn * end * P[:, 1], -np.inf))
    pick = np.zeros(len(P), bool)
    for kk, vv in zip(keys, vals):
        ok = np.isfinite(vv)
        idx = np.flatnonzero(ok)
        o = np.lexsort((-vv[idx], kk[idx, 1], kk[idx, 0]))
        _, first = np.unique(kk[idx][o], axis=0, return_index=True)
        pick[idx[o[first]]] = True
    return P[pick]


def inflate(P, r, S, inside, dirs=None):
    """The sphere of radius r about every binding point (so a radial requirement on them is a true-distance requirement
    on P), reduced to its binding points again. Inside sets drop sphere points below the sole top (the sole is there)."""
    dirs = sphere_dirs() if dirs is None else dirs
    P = _extremes(P, S, inside)
    Q = (P[:, None, :] + r * dirs[None, :, :]).reshape(-1, 3)
    if inside:
        Q = Q[Q[:, 2] > Z_BASE]
    return _extremes(Q, S, inside, y_bin=0.25, th_deg=1.0, r_bin=0.25)


def _library_dir():
    """The motion library: FOOT_LIBRARY, else this checkout's, else the main checkout's (.cache is per checkout); None when there
    is none (the ape library of 2026-12 is gone with the control work it came from)."""
    if os.environ.get("FOOT_LIBRARY"):
        return Path(os.environ["FOOT_LIBRARY"])
    rel = Path(".cache/work/wbc-ape-body-r3/ape-library")
    import subprocess
    common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    for base in (ROOT, Path(common).parent if common else ROOT):
        if (base / rel / "motions.json").exists():
            return base / rel
    return None


_LIB = None


def library_frames():
    """Every library frame of both feet as the right foot: dict(pr (n, 2) deg [pitch, roll], motion, foot, frame)."""
    global _LIB
    if _LIB is None:
        d = _library_dir()
        js = json.loads((d / "motions.json").read_text())
        pr, mo, ft, fr = [], [], [], []
        for m in js["motions"]:
            q = np.load(d / m["motion"])["qpos"]
            for foot, (ip, ir) in LIB_QPOS.items():
                pr.append(np.degrees(np.c_[q[:, ip], q[:, ir]])); mo += [m["name"]] * len(q); ft += [foot] * len(q); fr.append(np.arange(len(q)))
        _LIB = dict(pr=np.vstack(pr), motion=np.array(mo), foot=np.array(ft), frame=np.concatenate(fr), dir=str(d))
    return _LIB


def envelope_mask(res=ENV_RES):
    """(pitch grid, roll grid, mask): the declared range united with the library frames widened by LIB_MARGIN (square),
    roll within its joint range."""
    from scipy.spatial import cKDTree
    (plo, phi_), (lo, hi) = ranges()["R_ankle_pitch"], ranges()["R_ankle_roll"]
    L = library_frames()["pr"]
    p0 = min(plo, np.floor((L[:, 0].min() - LIB_MARGIN) / res) * res); p1 = max(phi_, np.ceil((L[:, 0].max() + LIB_MARGIN) / res) * res)
    P = np.arange(p0, p1 + 1e-9, res); R = np.arange(lo, hi + 1e-9, res)
    G = np.stack(np.meshgrid(P, R, indexing="ij"), -1).reshape(-1, 2)
    d, _ = cKDTree(np.unique(np.round(L / 0.05) * 0.05, axis=0)).query(G, p=np.inf, distance_upper_bound=LIB_MARGIN + 1e-6)
    M = (d <= LIB_MARGIN + 1e-6) | ((G[:, 0] >= plo - 1e-9) & (G[:, 0] <= phi_ + 1e-9))
    return P, R, M.reshape(len(P), len(R))


def cover_poses(dp=2.5, dr=5.0, region="box"):
    """Ankle poses for the shin covers' clearance. region "box" (candidates 2 and 3: the body's contact-free range): pitch
    COVER_BOX x roll over its range, the ends included; "envelope" (candidate 2b's, information): the grid (steps dp / dr
    deg) inside the envelope (envelope_mask) plus its outline thinned to min(dp, dr) apart."""
    lo, hi = ranges()["R_ankle_roll"]
    if region == "box":
        P = np.linspace(COVER_BOX[0], COVER_BOX[1], int(round((COVER_BOX[1] - COVER_BOX[0]) / dp)) + 1)
        R = np.linspace(lo, hi, int(round((hi - lo) / dr)) + 1)
        return [{"R_ankle_pitch": float(p), "R_ankle_roll": float(a)} for p in P for a in R]
    P, R, M = envelope_mask()
    gp = np.r_[np.arange(0.0, P[0] - 1e-9, -dp)[::-1][:-1], np.arange(0.0, P[-1] + 1e-9, dp)] if P[0] < 0 else np.arange(P[0], P[-1] + 1e-9, dp)
    gp = gp[(gp >= P[0] - 1e-9) & (gp <= P[-1] + 1e-9)]
    gr = np.linspace(lo, hi, int(round((hi - lo) / dr)) + 1)
    ip = np.clip(np.round((gp - P[0]) / ENV_RES).astype(int), 0, len(P) - 1); ir = np.clip(np.round((gr - R[0]) / ENV_RES).astype(int), 0, len(R) - 1)
    out = [(float(p), float(a)) for p, i in zip(gp, ip) for a, j in zip(gr, ir) if M[i, j]]
    pad = np.pad(M, 1, constant_values=False)
    edge = M & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    E = np.stack(np.meshgrid(P, R, indexing="ij"), -1)[edge]
    E = E[np.lexsort((-np.abs(E[:, 1]), E[:, 0]))]        # deepest pitch, then largest |roll| first
    s = min(dp, dr) - 1e-6
    keep = []
    for e in E:
        if not keep or np.min(np.max(np.abs(np.asarray(keep) - e), axis=1)) >= s:
            keep.append(e)
    out += [(float(p), float(a)) for p, a in keep]
    out = sorted(set((round(p, 3), round(a, 3)) for p, a in out))
    return [{"R_ankle_pitch": p, "R_ankle_roll": a} for p, a in out]


def cover_swept(n=6000, z_max=66.0, dp=2.5, dr=5.0):
    """The shin covers' points in the foot frame over cover_poses, z <= z_max."""
    P0 = _pts(SHIN_COVERS, n)
    out = []
    for q in cover_poses(dp, dr):
        Q = trimesh.transform_points(P0, rel_T("R_shin", q))
        out.append(Q[Q[:, 2] <= z_max])
    return np.vstack(out)


def requirements(mo=None, covers=True):
    """{name: (points, need mm, inside?)}: the foot link's parts above the sole top (static, GAP + WALL), the roll horn and
    idler with their screws (coaxial with the roll axis; swept over the roll range, RUN_CLEAR + WALL), and the shin covers
    swept over pitch x roll (must stay outside, RUN_CLEAR) except where the opening `mo` is (no wall there). The coupler
    plate, which goes out through the boot, sets the opening instead."""
    fp = _pts(foot_parts())
    fp = fp[fp[:, 2] > Z_BASE + 0.05]
    # the roll servo's output members (ST3215 horn / shaft stub / idler; the C047 STEP's main horn / rear idler before 2026-12-09,
    # whose case carried the shaft on the foot link)
    hi = [k for k in coupler_parts() if "foot_roll" in k and any(s in k for s in ("horn", "idler", "shaft"))]
    hp = roll_swept(_pts(hi, 2000), steps=41)
    out = {"foot link parts (static)": (fp, GAP + WALL, True), "roll horn + idler (swept)": (hp, RUN_CLEAR + WALL, True)}
    from scipy.spatial import cKDTree
    if covers:
        cv = cover_swept()
        if mo is not None:              # no wall in the main mouth
            ph, _, y = roll_polar(cv)
            cv = cv[_se(ph, y, mo["main"]) >= 1.0]
        # no wall where a cover comes within NO_WALL_D of a foot part (a wall there needs GAP + WALL + RUN_CLEAR = 5.1;
        # NO_WALL_D is the least that leaves the superellipse sections a calm way round): the relief opens there
        d, _ = cKDTree(_cloud(foot_parts(), 0.5)).query(cv, distance_upper_bound=NO_WALL_D + 1.0)
        ph, _, y = roll_polar(cv)
        cv = cv[(d >= NO_WALL_D) & ~((ph >= NO_WALL_PHI) & (y < NO_WALL_Y))]
        out["EXCLUDE shin covers (swept pitch x roll)"] = (cv, RUN_CLEAR, False)
    return out


def design(rounds=2):
    """The whole fit: the stations on the static parts alone, the opening on that, then `rounds` times the stations with
    the shin covers outside the opening and the opening again. Prints the STATIONS / CAPS / MOUTH literals."""
    S = fit(req=requirements(covers=False), rounds=1)
    mo = fit_mouth(S.st, S.caps)
    for i in range(rounds):
        S = fit(req=requirements(mo), rounds=1)
        mo = fit_mouth(S.st, S.caps)
    print(S.stations_text(np.array([s[3:] for s in S.st]), S.caps))
    print("MOUTH = " + repr(mo))
    return S, mo


def req_points(S, req=None):
    """The requirement sets inflated by their needs: (P, sign, need) for FootSweep.fit, and per-set slices."""
    req = req or requirements(MOUTH)
    Ps, sg, sl = [], [], {}
    k = 0
    for name, (P, need, inside) in req.items():
        Q = inflate(P, need, S, inside)
        Ps.append(Q); sg.append(np.full(len(Q), 1.0 if inside else -1.0)); sl[name] = slice(k, k + len(Q)); k += len(Q)
    return np.vstack(Ps), np.concatenate(sg), sl


def fit(verbose=True, rounds=2, req=None, **kw):
    """Fit the stations and caps; the binding points are re-picked on the fitted surface (rounds)."""
    S = sweep()
    req = req or requirements(MOUTH)
    for i in range(rounds):
        P, sg, sl = req_points(S, req)
        V, cp, r, _ = S.fit(P, sg, np.where(sg > 0, FIT["tol"] + FIT["tol_in"], FIT["tol"]), verbose=verbose, **kw)
        st = [(s[0], s[1], s[2]) + tuple(float(x) for x in V[j]) for j, s in enumerate(S.st)]
        S = FootSweep(st, cp)
    if verbose:
        _, _, rho, rs, h = S.local(P)
        m = np.where(h >= 1.0, np.where(sg > 0, -1.0, 99.0), sg * (rs - rho))
        for name, s in sl.items():
            i = s.start + int(np.argmin(m[s]))
            print(f"  {name:45s} worst {m[i]:.3f} mm at {np.round(P[i], 1)} (true distance after the need, sphere-sampled)")
        print(S.stations_text(V, cp))
    return S


def margins(st=None, caps=None, mo=None):
    """Worst true-distance margin per requirement set on the given surface (after the need), mm."""
    S = sweep(st, caps)
    P, sg, sl = req_points(S, requirements(mo or MOUTH))
    _, _, rho, rs, h = S.local(P)
    m = np.where(h >= 1.0, np.where(sg > 0, -1.0, 99.0), sg * (rs - rho))
    out = {}
    for name, s in sl.items():
        i = int(np.argmin(m[s]))
        out[name] = dict(points=int(s.stop - s.start), min_mm=round(float(m[s][i]), 2), at=np.round(P[s][i], 1).tolist())
        print(f"{name:45s} min {m[s][i]:6.2f} mm at {np.round(P[s][i], 1)}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------- mouth (about the roll axis)
def roll_polar(P):
    """(phi deg from +x toward +z about the roll axis, rho mm, y) of points P."""
    d = np.asarray(P, float)[:, [0, 2]] - ROLL_O[[0, 2]]
    return np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.hypot(d[:, 0], d[:, 1]), np.asarray(P, float)[:, 1]


def _se(phi, y, e):
    """Normalised superellipse radius of (phi, y) for e = dict(phi_c, phi_h, y_c, y_h, m): 1 on the curve, < 1 inside."""
    u = np.degrees(np.angle(np.exp(1j * np.radians(np.asarray(phi, float) - e["phi_c"])))) / e["phi_h"]
    v = (np.asarray(y, float) - e["y_c"]) / e["y_h"]
    return (np.abs(u) ** e["m"] + np.abs(v) ** e["m"]) ** (1.0 / e["m"])


def mouth_F(phi, y, mo=None):
    """< 1 inside the opening: the main mouth's superellipse, smoothly joined (soft minimum, sharpness k) with the relief's
    where the front shin cover needs one (None: no relief)."""
    mo = mo or MOUTH
    g = _se(phi, y, mo["main"])
    if mo.get("relief"):
        g2 = _se(phi, y, mo["relief"])
        k = mo["k"]
        g = -np.logaddexp(-k * g, -k * g2) / k
    return g


def mouth_polygon(mo=None, res=0.05):
    """The opening's outline in (y, phi deg): the level 1 of mouth_F, as one closed polygon."""
    import contourpy
    mo = mo or MOUTH
    es = [mo["main"]] + ([mo["relief"]] if mo.get("relief") else [])
    plo = min(e["phi_c"] - e["phi_h"] for e in es) - 3; phi_ = max(e["phi_c"] + e["phi_h"] for e in es) + 3
    ylo = min(e["y_c"] - e["y_h"] for e in es) - 3; yhi = max(e["y_c"] + e["y_h"] for e in es) + 3
    Y, PH = np.meshgrid(np.arange(ylo, yhi, res * 4), np.arange(plo, phi_, res * 4), indexing="ij")
    lines = contourpy.contour_generator(Y, PH, mouth_F(PH, Y, mo)).lines(1.0)
    assert len(lines) == 1, f"the opening is {len(lines)} curves"
    return np.asarray(lines[0])[:-1]


def mouth_cutter(mo=None):
    """The opening as a solid (manifold): (phi, y) inside the curve, r0 < rho < r1, as a 2D polygon in (y, phi) extruded in
    rho and warped to the roll axis' coordinates."""
    import manifold3d as M
    mo = mo or MOUTH
    poly = mouth_polygon(mo)
    cs = M.CrossSection([poly[::-1].tolist()]) if M.CrossSection([poly.tolist()]).area() <= 0 else M.CrossSection([poly.tolist()])
    m = M.Manifold.extrude(cs, mo["r1"] - mo["r0"]).translate([0.0, 0.0, mo["r0"]]).refine_to_length(1.5)

    def w(v):
        v = np.array(v, float); ph = np.radians(v[:, 1])
        return np.c_[ROLL_O[0] + v[:, 2] * np.cos(ph), v[:, 0], ROLL_O[2] + v[:, 2] * np.sin(ph)]
    out = m.warp_batch(w)
    assert out.volume() > 0
    return out


# ---------------------------------------------------------------------------------------------- solids
def _box(lo, hi):
    return K.to_manifold(trimesh.creation.box(bounds=[lo, hi]))


def boot(st=None, mo=None, cut_mouth=True, caps=None):
    """The boot wall (manifold): outer - inner above Z_BASE, less the mouth."""
    outer, inner = sweep(st, caps).master()
    w = (K.to_manifold(outer) - K.to_manifold(inner)).trim_by_plane([0.0, 0.0, 1.0], Z_BASE)
    return w - mouth_cutter(mo) if cut_mouth else w


def mouth_edge(mo=None):
    """The opening's back edge: its largest y (mm)."""
    return round(float(mouth_polygon(mo)[:, 0].max()), 2)


def split_of(mo=None):
    """The split for an opening (SPLIT): the plane y = its back edge + SPLIT["shift"], with `edge` the back edge."""
    e = mouth_edge(mo)
    return dict(SPLIT, y=round(e + SPLIT["shift"], 2), edge=e)


def split(w, sp, mo=None):
    """(toe part, heel cap) of the boot wall w at the plane y = sp["y"], each sp["gap"] / 2 off it; with sp["trim"], the toe
    part's corner strips behind the opening narrower than that are cut away (trim_cutter)."""
    g = sp["gap"] / 2.0
    toe = w ^ _box([-200, -300, -50], [300, sp["y"] - g, 200])
    heel = w ^ _box([-200, sp["y"] + g, -50], [300, 300, 200])
    if sp.get("trim"):
        toe = toe - trim_cutter(sp["y"] - g, sp["trim"], mo)
    return toe, heel


# the toe part slides on along +y past the plate's lateral face (x 95.6, z 2-5.4); its rear rim narrows with the boot to
# x 95.5 behind that face, so it scraped the face over the last 69 mm of the slide (0.07 mm3, assembly check). The plate's
# lateral strip, swept along y and widened by SLIDE_CLEAR, is cut from the toe part's inner face (<= 0.15 mm off a 2.1 mm wall).
SLIDE_CLEAR = 0.1
SLIDE_BAND = 1.0     # the plate's lateral strip: x within this of the plate's widest x


def slide_channel(y1, clear=SLIDE_CLEAR, band=SLIDE_BAND, dy=0.5):
    """Where the plate's lateral strip passes through the toe part as it slides on along +y (manifold): at each y, the strip's
    outline (x, z) at all y' <= y (it travels to larger y in the toe's frame), widened by clear; y in bins of dy from the
    strip's front end to y1, each bin using the outline up to its back edge."""
    import manifold3d as M
    hi = mesh(PLATE_PART).bounds[1]
    strip = _mf(mesh(PLATE_PART)) ^ _box([hi[0] - band, -300, -50], [300, 300, 200])
    b = strip.bounding_box()
    out = []
    for y in np.arange(b[1], y1, dy):
        part = strip ^ _box([-200, -300, -50], [300, min(y + dy, b[4]), 200])
        if part.is_empty():
            continue
        sec = part.rotate([90.0, 0.0, 0.0]).project().offset(clear, M.JoinType.Round)   # (x, -z) seen along y
        out.append(sec.extrude(dy).translate([0.0, 0.0, y]).rotate([-90.0, 0.0, 0.0]))
    return M.Manifold.batch_boolean(out, M.OpType.Add)


def _skeleton():
    """What today's foot shell is built from (`components/foot.py extract shell` wrote it)."""
    return json.loads((BODY_ROOT / "robot/body/skeleton/foot-shell.json").read_text())


def _source_body():
    """Whether the manifest is the one the skeleton is extracted from (it carries shell_pass), not today's body."""
    return bool(((manifest().get("shell_pass") or {}).get("boot") or {}).get("screws"))


def retention_sites():
    """{toe, heel: site} of the plate's two boot bosses (right foot): the source body's shell_pass.boot.screws, for today's
    body the skeleton's."""
    sites = manifest()["shell_pass"]["boot"]["screws"] if _source_body() else _skeleton()["boot_screws"]
    out = {s["half"]: s for s in sites}
    assert set(out) == {"toe", "heel"}, f"the manifest names boot bosses {sorted(out)}, not toe and heel"
    return out


def _ycyl(x, z, y0, y1, r, n=64):
    return K.boss([x, 0.0, z], [0.0, 1.0, 0.0], r, min(y0, y1), max(y0, y1), sections=n)


def _plate_top_under(s, r, reach=8.0):
    """Highest z of the foot plate under a pad of radius r on site s, from its face outward `reach` mm (ray grid)."""
    pl = mesh("R_foot_monocoque_combined")
    d = s["dir"]
    xs = np.linspace(s["x"] - r, s["x"] + r, 17)
    ys = np.linspace(s["face_y"] - d * 0.05, s["face_y"] - d * reach, 17)
    O = np.array([[x, y, 60.0] for x in xs for y in ys])
    loc, _, _ = pl.ray.intersects_location(O, np.broadcast_to([0.0, 0.0, -1.0], O.shape))
    return float(loc[:, 2].max()) if len(loc) else Z_BASE


def retention_stack(s):
    """Axial stations (y, manifest frame) of one site's screw: boss face, seat (sleeve end = head bearing face), head top, tip."""
    d, R = s["dir"], RET
    seat = s["face_y"] - d * R["sleeve"]["length"]
    top = seat - d * R["screw"]["head_h"]
    return dict(face=s["face_y"], seat=seat, head_top=top, tip=top + d * (R["screw"]["head_h"] + R["screw"]["length"]))


def pad_floor(s):
    return max(_plate_top_under(s, pad_r(s["half"])), Z_BASE) + RET["pad_clear"]


def retain(part, half, outer):
    """The boot part (manifold) with its retention: the pad on the inside (round below the axis, straight up to the skin above
    it, so no slot between pad and skin; cut to the outer skin, its bottom PAD_CLEAR over the plate), the press bore for the sleeve from the boss face to the head seat and the head well out through the skin;
    on a part pressed from outside (RET press halves) the well is the press bore and the pad is open below it."""
    import manifold3d as M
    s = retention_sites()[half]
    d, x, z, R = s["dir"], s["x"], s["z"], RET
    q = retention_stack(s)
    r = pad_r(half)
    y0, y1 = sorted((q["face"], q["face"] - d * 30.0))
    up = _box([x - r, y0, z], [x + r, y1, z + 60.0])     # up to the skin above it: no slot over the pad
    fl = pad_floor(s)
    pad = ((_ycyl(x, z, q["face"], q["face"] - d * 30.0, r, 96) + up) ^ K.to_manifold(outer)).trim_by_plane([0.0, 0.0, 1.0], fl)
    press = half in R["press"]["halves"]
    if press:                            # square below the axis too (a round pad would thin to a knife beside the slot), open below the
        rb = R["press"]["d"] / 2.0       # press bore from the head seat outward
        ys = sorted((q["seat"], q["face"] - d * 30.0))
        pad = (pad + (_box([x - r, y0, fl - 1.0], [x + r, y1, z]) ^ K.to_manifold(outer)).trim_by_plane([0.0, 0.0, 1.0], fl)) \
            - _box([x - rb, ys[0], fl - 1.0], [x + rb, ys[1], z])
    m = part + pad
    m = m - _ycyl(x, z, q["face"] + d * 1.0, q["seat"], R["sleeve"]["od"] / 2.0, 64)
    m = m - _ycyl(x, z, q["seat"], q["face"] - d * 40.0, (R["press"]["d"] if press else R["well_d"]) / 2.0, 96 if press else 64)
    assert m.status() == M.Error.NoError
    return m


def retention_hardware(half):
    """(screw proxy, sleeve) trimeshes of one site (right foot): the set M2 button head's envelope (head dk x k, shank 2, 0.5 mm
    point) and the set tube from the boss face to the head seat (the insert in the boss is foot_screws.py's part)."""
    s = retention_sites()[half]
    d, R = s["dir"], RET
    q = retention_stack(s)
    c = R["screw"]
    prof = [(0.0, 0.0), (c["head_d"] / 2, 0.0), (c["head_d"] / 2, c["head_h"]), (c["shank_d"] / 2, c["head_h"]),
            (c["shank_d"] / 2, c["head_h"] + c["length"] - c["point"]), (0.0, c["head_h"] + c["length"])]
    sc = trimesh.creation.revolve(np.array(prof), sections=48)
    T = np.eye(4); T[:3, :3] = [[1, 0, 0], [0, 0, d], [0, -d, 0]]      # axis z -> d y (head first)
    T[:3, 3] = [s["x"], q["head_top"], s["z"]]
    sc.apply_transform(T)
    if sc.volume < 0:
        sc.invert()
    sl = K.to_trimesh(K.sleeve_tube([s["x"], 0.0, s["z"]], [0.0, 1.0, 0.0], min(q["face"], q["seat"]), max(q["face"], q["seat"]),
                                    R["sleeve"]["od"], R["sleeve"]["id"]))
    return sc, sl


def retention_report(outer=None):
    """Per site: the stack (sleeve, screw in the boss, engagement, tip to the pilot's bottom), the head against the skin, the
    walls round sleeve and well, the pad's seat on the boss face and its floor over the plate (mm)."""
    from shapely.geometry import Point, box
    outer = outer if outer is not None else sweep().master()[0]
    R, out = RET, {}
    for half, s in retention_sites().items():
        d, x, z = s["dir"], s["x"], s["z"]
        q = retention_stack(s)

        def skin(r, a):
            o = [x + r * np.cos(a), q["face"] - d * 40.0, z + r * np.sin(a)]
            loc, _, _ = outer.ray.intersects_location([o], [[0.0, d, 0.0]])
            return float(loc[np.argmin(np.abs(loc[:, 1] - o[1])), 1]) if len(loc) else np.nan
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        sk0 = skin(0.0, 0.0)
        below = lambda y: round(float(d * (q["head_top"] - y)), 3)   # noqa: E731  > 0: the head's top under the skin there
        into = R["screw"]["length"] - R["sleeve"]["length"]          # the screw past the boss face
        fl = pad_floor(s)
        r, wd = pad_r(half), (R["press"]["d"] if half in R["press"]["halves"] else R["well_d"])
        disc = Point(x, z).buffer(r, 128).union(box(x - r, fl, x + r, z) if half in R["press"]["halves"] else Point(x, z)).intersection(
            box(-1e3, fl, 1e3, 1e3))
        seat = disc.intersection(box(s["boss_lo"][0], s["boss_lo"][2], s["boss_hi"][0], s["boss_hi"][2])).difference(
            Point(x, z).buffer(R["sleeve"]["od"] / 2, 128))
        out[half] = dict(site=dict(x=x, z=z, face_y=s["face_y"], screw_dir_y=d, pilot_dia_mm=s["pilot_dia_mm"], pilot_depth_mm=s["pilot_depth_mm"]),
                         sleeve=dict(od_mm=R["sleeve"]["od"], id_mm=R["sleeve"]["id"], length_mm=R["sleeve"]["length"], y=[q["face"], q["seat"]]),
                         head_top_y=round(q["head_top"], 3), skin_y_on_axis=round(sk0, 3),
                         head_top_under_skin_on_axis_mm=below(sk0),
                         head_top_under_skin_over_head_rim_min_mm=min(below(skin(R["screw"]["head_d"] / 2, a)) for a in ang),
                         head_top_under_skin_over_well_rim_min_mm=min(below(skin(wd / 2, a)) for a in ang),
                         well_dia_mm=wd, pressed_from="outside (the head seat end)" if half in R["press"]["halves"] else "inside (the boss face end)",
                         well_depth_on_axis_mm=round(float(d * (q["seat"] - sk0)), 3),
                         screw=R["screw"]["label"], screw_in_boss_mm=round(into, 3),
                         hardware_bom=[R[key]["bom"] for key in ("screw", "sleeve", "insert")],
                         insert=dict(length_mm=R["insert"]["length"], hole_dia_mm=R["insert"]["hole_d"], from_boss_face=True),
                         engagement_mm=round(max(0.0, min(into - R["screw"]["thread_point"], R["insert"]["length"])), 3),
                         reference_engagement_mm=R["insert"]["length"],
                         tip_to_tip_bore_bottom_mm=round(s["pilot_depth_mm"] - into, 3),
                         pad_radius_mm=r, pad_floor_z=round(fl, 3), pad_floor_over_plate_mm=R["pad_clear"],
                         wall_round_sleeve_mm=round(r - R["sleeve"]["od"] / 2, 3),
                         wall_round_well_mm=round(r - wd / 2, 3),
                         wall_under_well_mm=round(z - wd / 2 - fl, 3),
                         pad_seat_on_boss_face_mm2=round(seat.area, 1),
                         boss_face_x_z=[s["boss_lo"][0], s["boss_hi"][0], s["boss_lo"][2], s["boss_hi"][2]])
    return out


def footprint(st=None, caps=None):
    """The boot's outline at Z_BASE (shapely polygon): the outer skin's section there."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    outer, _ = sweep(st, caps).master()
    s = outer.section([0, 0, 1], [0, 0, Z_BASE + 1e-3])
    ring = max(s.discrete, key=lambda a: Polygon(a[:, :2]).area)
    return orient(Polygon(ring[:, :2]).buffer(0), 1.0)


def site_geometry():
    """Per FSR site: head centre (x, y) from the backing disc and the tail direction from the sensor's extent."""
    out = {}
    for s in SITES:
        bk = mesh(f"R_{s}_backing").bounds; se = mesh(f"R_{s}_sensor").bounds
        c = (bk[0, :2] + bk[1, :2]) / 2.0
        sc = (se[0, :2] + se[1, :2]) / 2.0
        d = sc - c
        d = np.array([np.sign(d[0]), 0.0]) if abs(d[0]) > abs(d[1]) else np.array([0.0, np.sign(d[1])])
        out[s] = dict(c=c, d=d)
    return out


def sole_outline(st=None, caps=None):
    """The sole outline before the ground chamfer: the boot's footprint clipped on its medial (inboard, -x) side at
    SOLE_MEDIAL_X, with the two clipped corners rounded SOLE_MEDIAL_R."""
    from shapely.geometry import box
    from shapely.geometry.polygon import orient
    fp = footprint(st, caps).intersection(box(SOLE_MEDIAL_X, -500.0, 500.0, 500.0))
    r = SOLE_MEDIAL_R
    return orient(fp.buffer(-r, join_style=1).buffer(r, join_style=1).simplify(0.05), 1.0)


def sole(st=None, caps=None, pockets=True):
    """TPU sole (manifold): the contact outline (sole_outline) from GROUND to Z_BASE, bottom edge chamfered SOLE_EDGE, its
    medial side bevelled out to the boot's footprint at Z_BASE (_sole_bevel), less the three top-open FSR pockets."""
    import manifold3d as M
    from shapely.geometry.polygon import orient
    fp = sole_outline(st, caps)
    H = Z_BASE - GROUND
    body_ = M.Manifold.extrude(M.CrossSection([fp.exterior.coords[:-1]]), H - SOLE_EDGE).translate([0, 0, GROUND + SOLE_EDGE])
    inset = orient(fp.buffer(-SOLE_EDGE, join_style=1), 1.0)
    # chamfer: hull of the inset outline at the ground and the full outline SOLE_EDGE up (a stepped loft if not convex)
    a = M.Manifold.extrude(M.CrossSection([inset.exterior.coords[:-1]]), 0.01).translate([0, 0, GROUND])
    b = M.Manifold.extrude(M.CrossSection([fp.exterior.coords[:-1]]), 0.01).translate([0, 0, GROUND + SOLE_EDGE])
    ch = M.Manifold.batch_hull([a, b]) if _convex(fp) else _chamfer_band(fp, inset)
    s = body_ + ch
    bev = _sole_bevel(fp, footprint(st, caps))
    if bev is not None:
        s = s + bev
    for site in (site_geometry().values() if pockets else ()):
        s = s - pocket(site)
    return s


def _sole_bevel(fp, top, dy=1.0):
    """The sole's medial bevel (manifold): the boot rim lands on the sole all round (owner 2026-12-13: the boot's medial wall
    stood up to 4.3 mm past the clipped sole, open into the boot from below). The boot's footprint `top` at Z_BASE is lofted
    down to the contact outline fp at GROUND + SOLE_EDGE, so the ground face stays the clipped one; built strip by strip in
    y (the hull of each 1 mm strip's two sections), which keeps the footprint's concave bends. None where they agree."""
    import manifold3d as M
    from shapely.geometry import box
    from shapely.geometry.polygon import orient
    xe = SOLE_MEDIAL_X + SOLE_MEDIAL_R + 4.0    # the strips' lateral cut: past the clip and its roundings
    diff = top.difference(fp).intersection(box(-500.0, -500.0, xe, 500.0))
    if diff.area < 1.0:
        return None
    x0, y0, x1, y1 = diff.bounds
    z0 = GROUND + SOLE_EDGE

    def slab(poly, z):
        g = orient(max(getattr(poly, "geoms", [poly]), key=lambda q: q.area), 1.0)
        return M.Manifold.extrude(M.CrossSection([np.asarray(g.exterior.coords)[:-1]]), 0.01).translate([0, 0, z])
    out = []
    ys = np.arange(y0 - dy, y1 + dy + 1e-9, dy)
    for a, b in zip(ys[:-1], ys[1:]):
        bx = box(-500.0, a, xe, b)
        lo, hi = fp.intersection(bx), top.intersection(bx)
        if lo.area < 1e-3 or hi.area < 1e-3:
            continue
        out.append(M.Manifold.batch_hull([slab(lo, z0), slab(hi, Z_BASE - 0.01)]))
    return M.Manifold.batch_boolean(out, M.OpType.Add) if out else None


def _convex(p):
    return p.convex_hull.area - p.area < 1e-3 * p.area


def _chamfer_band(fp, inset, n=48):
    """The chamfer ring under a non-convex outline: lofted between the inset at GROUND and the outline at GROUND + SOLE_EDGE
    (as a stack of thin offsets)."""
    import manifold3d as M
    from shapely.geometry.polygon import orient
    out = None
    for i in range(n):
        f0 = i / n
        z0 = GROUND + f0 * SOLE_EDGE
        p = orient(fp.buffer(-SOLE_EDGE * (1.0 - (i + 0.5) / n), join_style=1), 1.0)
        sl = M.Manifold.extrude(M.CrossSection([p.exterior.coords[:-1]]), SOLE_EDGE / n + 1e-3).translate([0, 0, z0])
        out = sl if out is None else out + sl
    return out


def pocket(site):
    """The top-open pocket of one FSR 402 stack (manifold): head disc, neck and tail along the site's tail direction."""
    P = POCKET
    c, d = np.asarray(site["c"], float), np.asarray(site["d"], float)
    e = np.array([-d[1], d[0]])
    top = Z_BASE + 1.0
    head = K.boss([c[0], c[1], P["head_floor"]], [0, 0, 1], P["head_d"] / 2.0, 0.0, top - P["head_floor"], sections=96)

    def rect(s0, s1, w, z0):
        pts = [c + d * s0 + e * w / 2, c + d * s1 + e * w / 2, c + d * s1 - e * w / 2, c + d * s0 - e * w / 2]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return _box([min(xs), min(ys), z0], [max(xs), max(ys), top])
    return head + rect(0.0, P["neck"][1], P["neck_w"], P["tail_floor"]) + rect(0.0, P["tail_len"], P["tail_w"], P["tail_floor"])


# ---------------------------------------------------------------------------------------------- parts, measurements, views
def parts(st=None, mo=None, caps=None, retention=True):
    """{name: trimesh} of the candidate: the boot's toe part and heel cap (with their retention pads, sleeve bores and head
    wells) and the TPU sole (right foot, zero pose); the sole's top is recessed by the bond film (R_sole_pad_bond_v19, 0.05 mm)
    where the manifest has it, as today's pad was."""
    toe, heel = split(boot(st, mo, caps=caps), split_of(mo), mo)
    if retention:
        outer = sweep(st, caps).master()[0]
        toe, heel = retain(toe, "toe", outer), retain(heel, "heel", outer)
    toe = toe - slide_channel(float(np.asarray(toe.bounding_box()[4])) + 1.0)
    so = sole(st, caps)
    if f"R_{BOND}" in body().parts:
        so = so - K.to_manifold(mesh(f"R_{BOND}"))
    return {"R_foot_boot_toe": K.to_trimesh(toe), "R_foot_boot_heel": K.to_trimesh(heel), "R_foot_sole_tpu": K.to_trimesh(so)}


def _mat(k):
    return MATERIAL["sole" if "tpu" in k else "boot"]


def _density(k):
    """g/cm3 of part k's material (robot/body/checks/data/materials.json)."""
    import bom_config
    return bom_config.material_row(_mat(k))["density_g_cm3"]


def _mf(t):
    import manifold3d as M
    t = t.copy(); t.merge_vertices()
    return M.Manifold(M.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))


GAP_UB = 6.0     # gaps are measured exactly up to this (mm); larger ones read as 6.0 ("> 6")


class Gap:
    """Distance (mm) from points to a solid's surface, negative inside it: a k-d tree over dense surface samples (spacing
    `res`, error <= res / 2) and the solid's containment test. (manifold3d min_gap ran past 24 GB on these meshes.)"""

    def __init__(self, solid, res=0.2):
        from scipy.spatial import cKDTree
        self.m = solid
        n = int(solid.area / res ** 2)
        self.kd = cKDTree(np.vstack([solid.vertices, trimesh.sample.sample_surface_even(solid, n, seed=4)[0]]))

    def points(self, P, ub=GAP_UB):
        d, _ = self.kd.query(P, distance_upper_bound=ub)      # far points (exact NN is slow there) read as ub
        d = np.minimum(d, ub)
        # inside test only near the surface: the boot wall is 2.1 thick and the sole 4, so no point deeper than 3 mm
        box = np.all((P >= self.m.bounds[0] - 1e-6) & (P <= self.m.bounds[1] + 1e-6), axis=1) & (d < 3.0)
        if box.any():
            ins = np.zeros(len(P), bool); ins[box] = self.m.contains(P[box]); d[ins] = -d[ins]
        return d

    def to(self, part, T=None, n=8000):
        """(min gap mm, the part's point there) for a trimesh part placed by T."""
        P = _pts_of(part, n)
        if T is not None:
            P = trimesh.transform_points(P, T)
        d = self.points(P)
        i = int(np.argmin(d))
        return round(float(d[i]), 2), np.round(P[i], 1).tolist()


def _pts_of(m, n=8000):
    V = m.vertices if len(m.vertices) <= 4 * n else m.vertices[np.random.default_rng(1).choice(len(m.vertices), 4 * n, replace=False)]
    return np.vstack([V, trimesh.sample.sample_surface_even(m, n, seed=1)[0]])


def wall_thickness(st=None, caps=None, n=20000):
    """Wall thickness (mm): from inner-skin vertices above Z_BASE to the outer skin (closest point)."""
    outer, inner = sweep(st, caps).master()
    V = inner.vertices[inner.vertices[:, 2] > Z_BASE + 0.2]
    V = V[np.random.default_rng(0).choice(len(V), min(n, len(V)), replace=False)]
    _, d, _ = trimesh.proximity.closest_point(outer, V)
    i = int(np.argmin(d))
    return dict(min_mm=round(float(d.min()), 3), at=np.round(V[i], 1).tolist(), p01_p50_mm=np.round(np.percentile(d, [1, 50]), 3).tolist(),
                nominal_mm=WALL, points=int(len(V)))


def measure(st=None, mo=None, out=None, caps=None):
    """All measurements of the candidate (native units) -> dict (and OUT/report.json)."""
    import time
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest()
    rep = dict(stations=[list(s) for s in (st or STATIONS)], caps=caps or CAPS, mouth=mo or MOUTH, split=split_of(mo), wall_mm=WALL, gap_mm=GAP,
               run_clear_mm=RUN_CLEAR, manifest=str(MANIFEST))
    S = sweep(st, caps)
    rep["smoothness"] = S.smoothness()
    rep["profile"] = profile(st, caps)["joints"]
    rep["requirement_margins_fit_points"] = margins(st, caps, mo)
    pt = parts(st, mo, caps)
    for k, m in pt.items():
        m.export(OUT / f"{k}.stl")
    mf = {k: _mf(m) for k, m in pt.items()}
    rep["volume_mass"] = {k: dict(volume_cm3=round(mf[k].volume() / 1000.0, 2),
                                  mass_g=round(mf[k].volume() / 1000.0 * _density(k), 1), density=f"{_mat(k)} {_density(k):g} g/cm3",
                                  watertight=bool(m.is_watertight), bounds=np.round(m.bounds, 1).tolist()) for k, m in pt.items()}
    fp = footprint(st, caps)
    b = fp.bounds
    rep["footprint"] = dict(width_x_mm=round(b[2] - b[0], 1), length_y_mm=round(b[3] - b[1], 1), x=[round(b[0], 1), round(b[2], 1)],
                            y=[round(b[1], 1), round(b[3], 1)], area_cm2=round(fp.area / 100.0, 1),
                            today_plate_mm=[round(PLATE["x"][1] - PLATE["x"][0], 1), round(PLATE["y"][1] - PLATE["y"][0], 1)])
    so = sole_outline(st, caps); sb = so.bounds; cf = so.buffer(-SOLE_EDGE, join_style=1).bounds
    rep["sole"] = dict(outline_x=[round(sb[0], 2), round(sb[2], 2)], outline_y=[round(sb[1], 2), round(sb[3], 2)],
                       contact_face_x=[round(cf[0], 2), round(cf[2], 2)], contact_face_y=[round(cf[1], 2), round(cf[3], 2)],
                       contact_face_mm=[round(cf[2] - cf[0], 1), round(cf[3] - cf[1], 1)], area_cm2=round(so.area / 100.0, 1),
                       medial_x=dict(boot_at_sole_top=round(b[0], 2), sole_outline=round(sb[0], 2), contact_face=round(cf[0], 2),
                                     today_pad=PLATE["x"][0], boot_min_any_height=round(float(sweep(st, caps).master()[0].bounds[0][0]), 2)))
    rep["wall_thickness"] = wall_thickness(st, caps)
    rep["medial_heel"] = medial_heel(pt, st, caps)
    if st is None and caps is None:
        T = heel_taper()
        rep["heel_taper"] = dict(today_from_y=HEEL_TODAY_Y, start_y=HEEL_START, slide_x=round(HEEL_SLIDE_X, 2), margin_mm=HEEL_MARGIN,
                                 slack_mm=HEEL_SLACK,
                                 nodes_1mm=[[round(float(y), 2), round(float(CX - T(np.array([y]))[0]), 3)] for y in np.r_[np.arange(HEEL_START, CAPS["heel"]["tip"], 1.0), CAPS["heel"]["tip"]]])
    rep["contact_mesh"] = contact_mesh(pt, st, caps)
    print(f"[{time.time() - t0:.0f} s] parts, mass, footprint, wall, medial heel, contact mesh", flush=True)
    boots = {k: v for k, v in pt.items() if "boot" in k}
    gaps = {k: Gap(m) for k, m in pt.items()}
    # static: boot parts to the foot link's own parts; the retention pads' seats on the plate's boss faces (by design 0, the pad's
    # edges 0.3-0.4 mm from the boss's sides and the plate's rear face beside it) are left out of the plate's points (within 1 mm
    # of a boss face plane and of a pad's outline) and reported with the retention (static_clearance_at_seats)
    rep["retention"] = retention_report()
    seats = [(s, s["face_y"]) for s in retention_sites().values()]

    def off_seats(P):
        keep = np.ones(len(P), bool)
        for s, fy in seats:
            pad = (np.hypot(P[:, 0] - s["x"], P[:, 2] - s["z"]) < pad_r(s["half"]) + 1.0) | ((np.abs(P[:, 0] - s["x"]) < pad_r(s["half"]) + 1.0) & (P[:, 2] > s["z"]))
            keep &= ~((np.abs(P[:, 1] - fy) < 1.0) & pad)
        return keep
    stat = []
    for n in foot_parts():
        if mesh(n).bounds[1][2] < Z_BASE + 0.1:
            continue
        for k in boots:
            if n == "R_foot_monocoque_combined":
                P = _pts_of(mesh(n), 30000); P = P[off_seats(P)]
                dd = gaps[k].points(P); i = int(np.argmin(dd))
                d, at = round(float(dd[i]), 2), np.round(P[i], 1).tolist()
            else:
                d, at = gaps[k].to(mesh(n), n=30000)
            stat.append((d, k, n, at))
    seat_rows = []
    for k in boots:
        P = _pts_of(mesh("R_foot_monocoque_combined"), 30000); P = P[~off_seats(P)]
        dd = gaps[k].points(P); i = int(np.argmin(dd))
        seat_rows.append(dict(mm=round(float(dd[i]), 2), boot=k, at=np.round(P[i], 1).tolist()))
    rep["static_clearance_at_seats"] = seat_rows
    stat.sort(key=lambda r: r[0])
    rep["static_clearance_foot_parts"] = [dict(mm=d, boot=k, part=n, at=at) for d, k, n, at in stat[:8]]
    print(f"[{time.time() - t0:.0f} s] static", flush=True)
    # moving: the ankle-pitch link over roll (2.5 deg steps), the shin covers over pitch x roll (9 x 9, range ends included)
    lo, hi = ranges()["R_ankle_roll"]; plo, phi_ = ranges()["R_ankle_pitch"]
    rows = []
    cps = {n: _pts_of(mesh(n), 12000) for n in coupler_parts()}
    for a in np.linspace(lo, hi, 17):
        T = rel_T("R_ankle_pitch", {"R_ankle_roll": a})
        for n in coupler_parts():
            P = trimesh.transform_points(cps[n], T)
            for k in boots:
                d = gaps[k].points(P); i = int(np.argmin(d))
                rows.append((round(float(d[i]), 2), k, n, dict(R_ankle_roll=round(float(a), 1)), np.round(P[i], 1).tolist()))
    rows.sort(key=lambda r: r[0])
    ex = {}
    for r in rows[:10]:
        if r[0] < 0.5:
            T = rel_T("R_ankle_pitch", r[3])
            ex[id(r)] = round(float((_mf(mesh(r[2])).transform(T[:3].tolist()) ^ mf[r[1]]).volume()), 3)
    rep["coupler_clearance_over_roll"] = [dict(mm=r[0], boot=r[1], part=r[2], pose=r[3], at=r[4], exact_overlap_mm3=ex.get(id(r))) for r in rows[:10]]
    per_part = {}
    for r in rows:
        per_part.setdefault(r[2], r)
    rep["coupler_clearance_per_part"] = {k: dict(mm=v[0], boot=v[1], pose=v[3], at=v[4]) for k, v in sorted(per_part.items(), key=lambda x: x[1][0])}
    print(f"[{time.time() - t0:.0f} s] coupler", flush=True)
    # shin covers: over the box (pitch COVER_BOX x roll, 2 x 2 deg, + the declared 9 x 9) and, for information, over
    # candidate 2b's envelope; sampled gap per pose, exact overlap at the worst cells; then every library frame
    decl = [{"R_ankle_pitch": float(p), "R_ankle_roll": float(a)} for p in np.linspace(plo, phi_, 9) for a in np.linspace(lo, hi, 9)]
    box = cover_clearance(pt, mf, gaps, cover_poses(2.0, 2.0, "box") + decl)
    rep["shin_cover_clearance_box"] = dict(pitch=list(COVER_BOX), roll=[lo, hi], step_deg=2.0, plus="the declared 9 x 9",
                                           **{k: v for k, v in box.items() if k != "per_pose"})
    rep["shin_cover_clearance_per_pose"] = box["per_pose"]
    rep["shin_cover_clearance_declared_5x5"] = {f"pitch {p:+.1f} roll {a:+.1f}": box["per_pose"].get(f"pitch {p:+.1f} roll {a:+.1f}")
                                                for p in np.linspace(plo, phi_, 5) for a in np.linspace(lo, hi, 5)}
    library = _library_dir() is not None
    skipped = "not measured: no motion library (point FOOT_LIBRARY at one: motions.json and its clips)"
    if library:
        env = cover_clearance(pt, mf, gaps, cover_poses(2.0, 2.0, "envelope"), n_exact=0)
        rep["shin_cover_clearance_envelope_info"] = dict(region=f"declared pitch {plo:+.0f}..{phi_:+.0f} x roll {lo:+.0f}..{hi:+.0f} united with the "
                                                         f"library's ankle paths + {LIB_MARGIN} deg", step_deg=2.0, plus="its outline",
                                                         **{k: v for k, v in env.items() if k != "per_pose"})
    else:
        rep["shin_cover_clearance_envelope_info"] = skipped
        print(f"library frames and their envelope {skipped}", flush=True)
    print(f"[{time.time() - t0:.0f} s] shin covers", flush=True)
    rep["library_frames_under_run_clear"] = library_clearance(pt, gaps) if library else skipped
    rep["assembly"] = assembly(pt)
    print(f"[{time.time() - t0:.0f} s] assembly", flush=True)
    rep["mouth_area_mm2"] = mouth_area(st, mo, caps=caps)
    rep["visible_coupler_standing"] = visible_coupler(pt)
    rep["sole_pockets"] = dict(sites={k: dict(head_centre_xy=np.round(v["c"], 2).tolist(), tail_dir=v["d"].tolist()) for k, v in site_geometry().items()},
                               pocket=POCKET, floor_under_head_mm=round(POCKET["head_floor"] - GROUND, 2),
                               floor_under_tail_mm=round(POCKET["tail_floor"] - GROUND, 2))
    (out or OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    return rep


def cover_clearance(pt, mf, gaps, poses, n_exact=12):
    """The boot parts and the sole against the shin covers over `poses`: sampled true gap per pose and pair, the exact
    manifold overlap volume (mm3) at the n_exact worst cells, the minimum per pair with its pose."""
    cov = {n: _pts_of(mesh(n), 12000) for n in SHIN_COVERS}
    cmf = {n: _mf(mesh(n)) for n in SHIN_COVERS}
    rows = []
    for q in poses:
        T = rel_T("R_shin", q)
        for n in SHIN_COVERS:
            P = trimesh.transform_points(cov[n], T)
            for k in pt:
                d = gaps[k].points(P); i = int(np.argmin(d))
                rows.append((round(float(d[i]), 2), k, n, dict(R_ankle_pitch=round(q["R_ankle_pitch"], 2), R_ankle_roll=round(q["R_ankle_roll"], 2)),
                             np.round(P[i], 1).tolist()))
    rows.sort(key=lambda r: r[0])
    for i, r in enumerate(rows[:n_exact]):      # exact: manifold intersection volume at the worst cells
        T = rel_T("R_shin", r[3])
        rows[i] = r + (round(float((cmf[r[2]].transform(T[:3].tolist()) ^ mf[r[1]]).volume()), 3),)
    mpp = {}
    for r in rows:
        mpp.setdefault(f"{r[1]} vs {r[2]}", dict(mm=r[0], pose=r[3], at=r[4]))
    worst_pose = {}
    for r in rows:
        worst_pose.setdefault((r[3]["R_ankle_pitch"], r[3]["R_ankle_roll"]), r[0])
    return dict(poses=len(poses), worst=[dict(mm=r[0], part=r[1], cover=r[2], pose=r[3], at=r[4], exact_overlap_mm3=r[5] if len(r) > 5 else None)
                                        for r in rows[:n_exact]],
                min_per_pair=mpp, poses_under_run_clear=int(sum(v < RUN_CLEAR for v in worst_pose.values())),
                per_pose={f"pitch {p:+.1f} roll {a:+.1f}": v for (p, a), v in sorted(worst_pose.items())})


def library_clearance(pt, gaps, coarse=0.5, slack=0.6, fine=dict(cover=0.05, coupler=0.1)):
    """Every library frame (both feet as the right foot): the boot parts and the sole against the shin covers (pitch x
    roll) and against the ankle-pitch link (roll only). First per pose rounded to `coarse` deg, then every frame whose
    rounded pose reads under RUN_CLEAR + slack (the rounding moves a point up to ~0.5 mm) again at its pose rounded to
    fine[kind] deg (<= 0.05 mm at the boot's reach). Returns the frames under RUN_CLEAR grouped in runs per motion and
    foot, and the closest frame overall."""
    L = library_frames()
    pr = L["pr"]
    sets = dict(cover=({n: _pts_of(mesh(n), 12000) for n in SHIN_COVERS}, "R_shin"),
                coupler=({n: _pts_of(mesh(n), 12000) for n in coupler_parts()}, "R_ankle_pitch"))

    def gap_at(kind, p, r):
        cl, link = sets[kind]
        q = {"R_ankle_pitch": float(p), "R_ankle_roll": float(r)} if kind == "cover" else {"R_ankle_roll": float(r)}
        T = rel_T(link, q)
        best = (GAP_UB, None, None)
        for n, P0 in cl.items():
            P = trimesh.transform_points(P0, T)
            P = P[np.all((P >= lo_b) & (P <= hi_b), axis=1)]      # only points that can come within GAP_UB of a part
            if not len(P):
                continue
            for k in pt:
                d = gaps[k].points(P); i = int(np.argmin(d))
                if d[i] < best[0]:
                    best = (float(d[i]), k, n)
        return best
    lo_b = np.min([m.bounds[0] for m in pt.values()], 0) - GAP_UB; hi_b = np.max([m.bounds[1] for m in pt.values()], 0) + GAP_UB
    out_rows = np.full(len(pr), GAP_UB); who = [None] * len(pr)
    for kind in ("cover", "coupler"):
        key = np.round(pr / coarse) * coarse if kind == "cover" else np.c_[np.zeros(len(pr)), np.round(pr[:, 1] / coarse) * coarse]
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        g = np.array([gap_at(kind, p, r)[0] for p, r in uk])
        cand = np.flatnonzero(g[inv.ravel()] < RUN_CLEAR + slack)
        fk = np.round(pr[cand] / fine[kind]) * fine[kind]
        if kind == "coupler":
            fk[:, 0] = 0.0
        uf, inv2 = np.unique(fk, axis=0, return_inverse=True)
        res = [gap_at(kind, p, r) for p, r in uf]
        for j, c in enumerate(cand):
            d, k, n = res[inv2.ravel()[j]]
            if d < out_rows[c]:
                out_rows[c] = d; who[c] = (k, n)
        print(f"  library {kind}: {len(uk)} rounded poses, {len(cand)} frames re-measured at {len(uf)} poses ({fine[kind]} deg)", flush=True)
    under = np.flatnonzero(out_rows < RUN_CLEAR)
    runs = []
    for (m, ft) in sorted(set(zip(L["motion"][under], L["foot"][under]))):
        sel = under[(L["motion"][under] == m) & (L["foot"][under] == ft)]
        fr = L["frame"][sel]
        cuts = np.flatnonzero(np.diff(fr) > 1) + 1
        for grp in np.split(np.arange(len(sel)), cuts):
            i = sel[grp][int(np.argmin(out_rows[sel[grp]]))]
            runs.append(dict(motion=m, foot=ft, frames=[int(fr[grp][0]), int(fr[grp][-1])], n=int(len(grp)), min_mm=round(float(out_rows[i]), 2),
                             at_frame=int(L["frame"][i]), pose=dict(R_ankle_pitch=round(float(pr[i, 0]), 2), R_ankle_roll=round(float(pr[i, 1]), 2)),
                             pair=list(who[i])))
    i = int(np.argmin(out_rows))
    return dict(frames_total=int(len(pr)), frames_under=int(len(under)), motions_under=sorted(set(L["motion"][under].tolist())),
                closest=dict(mm=round(float(out_rows[i]), 2), motion=str(L["motion"][i]), foot=str(L["foot"][i]), frame=int(L["frame"][i]),
                             pose=dict(R_ankle_pitch=round(float(pr[i, 0]), 2), R_ankle_roll=round(float(pr[i, 1]), 2)),
                             pair=list(who[i]) if who[i] else None),
                runs=runs, note=f"frames whose rounded ({coarse} deg) pose reads >= {RUN_CLEAR + slack} mm are not re-measured (their gap reads {GAP_UB} = '> 6' here); the rest at {fine} deg")


CONTACT_Z = GROUND + 15.0     # the physics contact mesh: the sole + the boot below 15 mm above the ground


def foot_frame(x, y):
    """Manifest (x, y) mm -> the R3 R_foot frame (mm): (-(y + 13.5), x - 67) (control/wbc/feet.py to_foot)."""
    return -(np.asarray(y, float) - ROLL_O[1]), np.asarray(x, float) - ROLL_O[0]


def _xmin_at(poly, y):
    from shapely.geometry import LineString
    g = LineString([(-200.0, y), (300.0, y)]).intersection(poly)
    return float(g.bounds[0]) if not g.is_empty else float("nan")


def medial_heel(pt, st=None, caps=None, ds=(5.0, 10.0, 15.0, 20.0, 25.0)):
    """The medial heel: today's outline (TODAY_HEEL), the sole outline and its contact face (outline - SOLE_EDGE), and the
    boot's medial-most point below CONTACT_Z at y = heel tip - d (manifest; the R foot frame beside it); and over the last
    25 mm the least of (boot below CONTACT_Z - sole outline) (< 0: the boot inboard of the sole) and of (sole - today)."""
    tip = (caps or CAPS)["heel"]["tip"]
    so = sole_outline(st, caps); cf = so.buffer(-SOLE_EDGE, join_style=1)
    B = np.vstack([np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, int(m.area / 0.04), seed=7)[0]]) for k, m in pt.items() if "boot" in k])
    B = B[B[:, 2] < CONTACT_Z]

    def boot_x(y, hw=0.15):
        s = B[np.abs(B[:, 1] - y) <= hw]
        return float(s[:, 0].min()) if len(s) else float("nan")
    rows = {}
    for d in ds:
        y = tip - d
        r = dict(y=round(y, 2), today=round(float(today_x(y)), 2) if y <= TODAY_HEEL[-1][1] else None, sole_outline=round(_xmin_at(so, y), 2),
                 contact_face=round(_xmin_at(cf, y), 2), boot_below_15mm=round(boot_x(y), 2))
        r["foot_frame_R"] = dict(x=round(float(foot_frame(0, y)[0]), 2), **{k: round(float(foot_frame(v, y)[1]), 2) for k, v in r.items()
                                                                          if k in ("today", "sole_outline", "contact_face", "boot_below_15mm") and v is not None})
        rows[f"{d:g} mm before the heel end"] = r
    Y = np.arange(tip - 25.0, tip - 0.5, 0.25)
    bs = np.array([boot_x(y) - _xmin_at(so, y) for y in Y]); i = int(np.nanargmin(bs))
    Yt = Y[Y <= TODAY_HEEL[-1][1]]
    st_ = np.array([_xmin_at(so, y) - today_x(y) for y in Yt]); j = int(np.argmin(st_))
    under = Yt[st_ < 0.0]
    return dict(heel_end_y=round(tip, 2), today_heel_end_y=44.28, at=rows,
                boot_minus_sole_min_mm=round(float(bs[i]), 2), boot_minus_sole_at_y=round(float(Y[i]), 2),
                sole_minus_today_min_mm=round(float(st_[j]), 2), sole_minus_today_at_y=round(float(Yt[j]), 2),
                sole_inboard_of_today_y=[round(float(under.min()), 2), round(float(under.max()), 2)] if len(under) else None,
                note="x manifest mm (+x outboard, medial = smaller x); foot_frame_R: the R3 R_foot frame of the physics (x toward the toe, "
                     "y outboard). today: the R3 foot x1.3 bottom face (feet-c2.json baseline). boot_minus_sole over the last 25 mm, "
                     "z < 15 mm above the ground.")


def contact_mesh(pt, st=None, caps=None, out=None):
    """The physics collision mesh: the sole (its FSR pockets left solid) united with the boot below CONTACT_Z (15 mm above
    the ground), FILLED (the boot's outer skin closed over the plate, which fills it on the robot; no opening reaches that
    low), one closed mesh -> OUT/R_foot_contact.stl; its sha256, volume, bounds, bodies."""
    import hashlib
    outer, _ = sweep(st, caps).master()
    slab = K.to_manifold(outer) ^ _box([-200.0, -300.0, Z_BASE], [300.0, 300.0, CONTACT_Z])
    u = slab + sole(st, caps, pockets=False)
    assert len(u.decompose()) == 1 and u.genus() == 0
    # as vertex positions (STL) the union's flush heel edge leaves a zero-area sliver: drop it, keep the closed body
    m = trimesh.Trimesh(*(lambda t: (t.vertices, t.faces))(K.to_trimesh(u)), process=True)
    m = max(m.split(only_watertight=False), key=lambda b_: abs(b_.volume))
    f = Path(out or OUT / "R_foot_contact.stl")
    m.export(f)
    bodies = len(m.split(only_watertight=False))
    return dict(file=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), volume_cm3=round(float(m.volume) / 1000.0, 2),
                watertight=bool(m.is_watertight), bodies=int(bodies), bounds=np.round(m.bounds, 2).tolist(), z_top=CONTACT_Z)


def visible_coupler(pt, res=0.25):
    """What the ankle-pitch link shows at standing (pitch 0, roll 0), orthographic, per view: visible area (mm2) and, in the
    front and side views, the height of the visible band (z span of its visible pixels, mm, and at the centre column)."""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    ms = scene({}, pt)
    V = np.vstack([t.vertices for t, _, _ in ms]); off = np.cumsum([0] + [len(t.vertices) for t, _, _ in ms])[:-1]
    Fc = np.vstack([t.faces + o for (t, _, _), o in zip(ms, off)])
    lab = np.concatenate([np.full(len(t.faces), body().parts.get(n, {}).get("owning_link") == "R_ankle_pitch") for t, _, n in ms])
    sc = trimesh.Trimesh(V, Fc, process=False)
    rx = RayMeshIntersector(sc)
    out = {}
    for nm, v in (("front (-y)", (0.0, -1.0, 0.0)), ("outboard side (+x)", (1.0, 0.0, 0.0)), ("owner camera", OWNER)):
        v = np.asarray(v, float); v /= np.linalg.norm(v)
        upv = np.array([0.0, 0.0, 1.0]); r = np.cross(upv, v); r /= np.linalg.norm(r); u = np.cross(v, r)
        c0 = np.array([56.0, -10.0, 40.0]); g = np.arange(-80.0, 80.0, res)
        X, Y = np.meshgrid(g, g)
        O = c0 + X.ravel()[:, None] * r + Y.ravel()[:, None] * u + v * 1000.0
        f = rx.intersects_first(O, np.broadcast_to(-v, O.shape))
        hit = f >= 0
        cp = np.zeros(len(f), bool); cp[hit] = lab[f[hit]]
        row = dict(area_mm2=round(float(cp.sum() * res * res), 0))
        if nm != "owner camera":
            yv = Y.ravel()[cp] + c0[2]
            row["band_z_mm"] = [round(float(yv.min()), 1), round(float(yv.max()), 1)] if cp.any() else None
            col = cp & (np.abs(X.ravel() - ((CX - c0[0]) if v[1] != 0 else 0.0)) < res)
            zc = Y.ravel()[col] + c0[2]
            row["centre_column_visible_mm"] = round(float(col.sum() * res), 1)
            row["centre_column_z_mm"] = [round(float(zc.min()), 1), round(float(zc.max()), 1)] if col.any() else None
        out[nm] = row
    return out


def profile(st=None, caps=None, ths=(-90.0, -45.0, -135.0)):
    """Slope (deg) and curvature (1/mm) along the outer skin from the toe tip to the heel tip, per section angle th (deg
    from +x toward -z: -90 the top centre line, -45 the outboard shoulder, -135 the inboard), from the master grid; and at
    the two cap joints the jump of slope and of curvature across the joint (the crease measure)."""
    S = sweep(st, caps)
    G, _, _ = S.grid()
    tk, Vk = S.knots()
    th = np.linspace(-np.pi, np.pi, G.shape[1], endpoint=False)
    out = dict(curves={}, joints={})
    for a in ths:
        j = int(np.argmin(np.abs(th - np.radians(a))))
        P = G[:, j]
        q = P[:, [1, 2]] if abs(a + 90) < 1 else np.c_[P[:, 1], np.linalg.norm(P[:, [0, 2]] - [Vk[0, 0], Vk[0, 2]], axis=1)]
        d = np.diff(q, axis=0); s = np.linalg.norm(d, axis=1)
        ok = s > 1e-6
        d, s, mid = d[ok], s[ok], ((q[1:] + q[:-1]) / 2)[ok]
        ang = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
        k = np.radians(np.diff(ang)) / ((s[1:] + s[:-1]) / 2)
        ym = (mid[1:, 0] + mid[:-1, 0]) / 2
        out["curves"][a] = dict(y=ym, slope_deg=(ang[1:] + ang[:-1]) / 2, k=k)
        jt = {}
        for nm, yj in (("toe joint", Vk[0, 1]), ("heel joint", Vk[-1, 1])):
            sel_l = (ym > yj - 3.0) & (ym < yj - 0.2); sel_r = (ym > yj + 0.2) & (ym < yj + 3.0)
            sl = (ang[1:] + ang[:-1]) / 2
            jt[nm] = dict(slope_jump_deg=round(float(abs(np.median(sl[sel_r][:3]) - np.median(sl[sel_l][-3:]))), 2),
                          curvature_left_right=[round(float(np.median(k[sel_l][-3:])), 4), round(float(np.median(k[sel_r][:3])), 4)],
                          max_abs_curvature_change_per_mm=round(float(np.max(np.abs(np.diff(k[(ym > yj - 4) & (ym < yj + 4)]) /
                                                                                     np.maximum(np.diff(ym[(ym > yj - 4) & (ym < yj + 4)]), 1e-3)))), 4))
        out["joints"][f"th {a:+.0f}"] = jt
    return out


def mouth_area(st=None, mo=None, n=400000, caps=None):
    """Area (mm2) of the outer skin above Z_BASE inside the mouth, and what the split's trim (SPLIT trim, trim_cutter) opens
    besides: the toe part's skin in the trim band short of its end, outside the mouth."""
    outer, _ = sweep(st, caps).master()
    P, fi = trimesh.sample.sample_surface(outer, n, seed=3)
    A = outer.area
    up = P[:, 2] > Z_BASE
    ph, rho, y = roll_polar(P)
    inside = (mouth_F(ph, y, mo) < 1.0) & up
    main = (_se(ph, y, (mo or MOUTH)["main"]) < 1.0) & up
    sp = split_of(mo); yb = sp["y"] - sp["gap"] / 2.0
    trim = np.zeros(len(P), bool)
    if sp.get("trim"):
        lo, hi = trim_band(yb, sp["trim"], mo)
        trim = up & ~inside & (ph >= lo) & (ph <= hi) & (y >= yb - sp["trim"] - 0.5) & (y < yb)
    return dict(open_mm2=round(A * inside.sum() / n, 0), split_trim_mm2=round(A * trim.sum() / n, 1),
                open_with_trim_mm2=round(A * (inside | trim).sum() / n, 0), main_mouth_mm2=round(A * main.sum() / n, 0),
                skin_above_sole_mm2=round(A * up.sum() / n, 0))


def assembly(pt=None, step=1.0, retention=True):
    """Straight-path overlap (mm3) of each boot half against the preceding parts, including at the seat.

    The toe half and its screw precede the heel half. The sole goes on after both halves.
    """
    if pt is None:
        pt = parts(retention=retention)
    pm = {n: _mf(mesh(n)) for n in foot_parts() + coupler_parts() + list(SHIN_COVERS)}
    out = {}
    for half, dy in (("toe", 1.0), ("heel", -1.0)):
        k = f"R_foot_boot_{half}"
        d = np.array([0.0, dy, 0.0])
        m = _mf(pt[k])
        if retention:
            screw, sleeve = retention_hardware(half)
            m = m + _mf(sleeve)
        b = pt[k].bounds
        L = float((b[1] - b[0]) @ np.abs(d)) + 10.0
        worst = {}
        for s in np.r_[L, np.arange(0.0, L, step)[::-1]]:
            mm = m.translate((-d * s).tolist())
            lo, hi = np.asarray(mm.bounding_box()[:3]), np.asarray(mm.bounding_box()[3:])
            for n, o in pm.items():
                ob = o.bounding_box()
                if np.any(hi < np.asarray(ob[:3])) or np.any(lo > np.asarray(ob[3:])):
                    continue
                v = (mm ^ o).volume()
                if v > worst.get(n, (0.0, 0.0))[0]:
                    worst[n] = (v, float(s))
        out[k] = dict(direction=d.tolist(), path_mm=round(L, 1), step_mm=step,
                      overlaps={n: dict(max_mm3=round(v[0], 2), at_mm_before_seat=round(v[1], 1))
                                for n, v in sorted(worst.items(), key=lambda x: -x[1][0]) if round(v[0], 2) > 0.0})
        pm[k] = m
        if retention:
            pm[f"{k}_{RET['screw']['name']}"] = _mf(screw)
    return out


BOOT_RGB = (231, 222, 201)      # as the shin covers (one body)
SOLE_RGB = (58, 62, 70)


def scene(q=None, pt=None, explode=0.0, leg=True):
    """[(trimesh, rgb 0..1, label)] in the leg frame at joint values q: the foot link (today's boot / sole / pad left out),
    the candidate, the ankle-pitch link and the shin covers (with the shin parts below z 150)."""
    q = q or {}
    b = body()
    pt = pt or parts()
    out = []
    Tf = b.link_T("R_foot", q)
    keep = foot_parts() + [k for k in b.parts if k.startswith("R_") and any(x in k for x in ("_sensor", "_backing", "_actuator"))
                            and b.parts[k].get("owning_link") == "R_foot" and not any(o in k for o in OLD)]
    links = [(n, "R_foot") for n in keep] + [(n, "R_ankle_pitch") for n in coupler_parts()]
    if leg:
        links += [(n, "R_shin") for n, p in b.parts.items() if p.get("owning_link") == "R_shin" and n.startswith("R_")
                  and (p.get("bounds_mm") or [[0, 0, 0]])[0][2] < 150]
    for n, ln in links:
        t = mesh(n).copy(); t.apply_transform(b.link_T(ln, q))
        out.append((t, np.array((b.parts[n].get("color") or [170, 170, 170])[:3]) / 255.0, n))
    for k, m in pt.items():
        t = m.copy()
        if explode:
            t.apply_translation([0.0, -explode if "toe" in k else explode if "heel" in k else 0.0, -0.6 * explode if "tpu" in k else 0.0])
        t.apply_transform(Tf)
        out.append((t, np.array(SOLE_RGB if "tpu" in k else BOOT_RGB) / 255.0, k))
    return out


def render(ax, ms, v, c0, half, title="", up=(0.0, 0.0, 1.0), drop=None, px=900):
    """Orthographic ray-cast render (one ray per pixel, embree; correct occlusion) of meshes ms [(trimesh, rgb, label)] seen
    from direction v (toward the camera), centred on c0, half-size `half` mm. drop(label) -> True leaves a mesh out."""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    v = np.asarray(v, float); v /= np.linalg.norm(v)
    upv = np.asarray(up, float)
    if abs(upv @ v) > 0.99:
        upv = np.array([0.0, -1.0, 0.0]) if v[2] > 0 else np.array([0.0, 1.0, 0.0])
    r = np.cross(upv, v); r /= np.linalg.norm(r); u = np.cross(v, r)
    L = 0.75 * v + 0.55 * u - 0.35 * r; L /= np.linalg.norm(L)
    keep = [(t, c) for t, c, n in ms if not (drop and drop(n))]
    V = np.vstack([t.vertices for t, _ in keep]); off = np.cumsum([0] + [len(t.vertices) for t, _ in keep])[:-1]
    Fc = np.vstack([t.faces + o for (t, _), o in zip(keep, off)])
    col = np.vstack([np.broadcast_to(c, (len(t.faces), 3)) for t, c in keep])
    sc = trimesh.Trimesh(V, Fc, process=False)
    c0 = np.asarray(c0, float)
    g = np.linspace(-half, half, px)
    X, Y = np.meshgrid(g, g[::-1])
    O = c0 + X.ravel()[:, None] * r + Y.ravel()[:, None] * u + v * 1000.0
    f = RayMeshIntersector(sc).intersects_first(O, np.broadcast_to(-v, O.shape))
    img = np.ones((px * px, 3))
    hit = f >= 0
    nn = sc.face_normals[f[hit]]
    nn = nn * np.sign(nn @ v)[:, None]
    img[hit] = np.clip(col[f[hit]] * (0.30 + 0.70 * np.clip(nn @ L, 0, 1))[:, None] + 0.08 * (nn @ v)[:, None] ** 4, 0, 1)
    ax.imshow(img.reshape(px, px, 3), extent=[-half, half, -half, half], interpolation="lanczos")
    ax.axis("off"); ax.set_title(title, fontsize=13)


OWNER = (0.464, -0.464, 0.755)   # front (-y) + outside (+x), 49 deg above


def b_shin(n):
    return body().parts.get(n, {}).get("owning_link") == "R_shin"


def views(out=None, st=None, mo=None, caps=None, which=None):
    """Renders: standing views, the sole, the range ends, the combined range ends, the envelope and the assembly (PNG into
    RENDERS); which: a subset of {standing, sole, range-ends, combined, envelope, assembly}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out or RENDERS); out.mkdir(parents=True, exist_ok=True)
    pt = parts(st, mo, caps)
    lo, hi = ranges()["R_ankle_roll"]; plo, phi_ = ranges()["R_ankle_pitch"]
    C0 = np.array([56.0, -10.0, 40.0])
    if which is None or "standing" in which:
        f, a = plt.subplots(2, 2, figsize=(18, 18), dpi=90)
        ms = scene({}, pt)
        for ax, (nm, v) in zip(a.flat, (("owner camera (front + outside, 49 deg above)", OWNER), ("front (-y)", (0, -1, 0)),
                                        ("outboard side (+x)", (1, 0, 0)), ("top (+z), shin left out", (0, 0, 1)))):
            render(ax, ms, v, C0, 80, nm, drop=(lambda n: b_shin(n)) if v == (0, 0, 1) else None)
        f.suptitle(f"Foot shell (candidate 3), zero pose: boot (cream: toe part + heel cap), TPU sole (dark), with the coupler and shin covers", fontsize=15)
        f.tight_layout(rect=(0, 0, 1, 0.95)); f.savefig(out / f"{PREFIX}-standing.png"); plt.close(f); print(out / f"{PREFIX}-standing.png", flush=True)

    if which is None or "sole" in which:
        f, a = plt.subplots(1, 3, figsize=(27, 10), dpi=90)
        fsr = [(t, c, n) for t, c, n in scene({}, pt, leg=False) if any(x in n for x in ("_sensor", "_backing", "_actuator"))
               and not any(o in n for o in OLD)]
        render(a[0], [(pt["R_foot_sole_tpu"], np.array(SOLE_RGB) / 255.0 * 1.8, "sole")] + fsr, (0, 0, 1), (56, -12, 0), 68,
               "TPU sole from above: the three FSR 402 pockets (stacks shown)", up=(0, 1, 0))
        render(a[1], scene({}, pt, leg=False), (0, 0, -1), (56, -12, 0), 68, "from below (ground side)", up=(0, 1, 0))
        ax = a[2]
        y0 = float(site_geometry()["toe_lateral"]["c"][1])
        for nm, m, col in [("sole", pt["R_foot_sole_tpu"], "0.25"), ("boot", pt["R_foot_boot_toe"], "#c9b98f"),
                           ("plate", mesh("R_foot_monocoque_combined"), "#d4863a")] + \
                [(n, mesh(n), "r") for n in ("R_toe_lateral_sensor", "R_toe_lateral_backing", "R_toe_lateral_actuator_v17")]:
            sec = m.section([0, 1, 0], [0, y0, 0])
            if sec is None:
                continue
            for pl in sec.discrete:
                ax.fill(pl[:, 0], pl[:, 2], color=col, alpha=0.85, lw=0.5)
        ax.axhline(GROUND, color="k", lw=0.8, ls="--"); ax.set_xlim(55, 102); ax.set_ylim(-4, 16); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_title(f"section y = {y0:.1f} through the toe-lateral pocket (x-z, mm)", fontsize=13)
        f.tight_layout(); f.savefig(out / f"{PREFIX}-sole.png"); plt.close(f); print(out / f"{PREFIX}-sole.png", flush=True)

    if which is None or "range-ends" in which:
        poses = (("roll +20", {"R_ankle_roll": hi}), ("roll -20", {"R_ankle_roll": lo}), ("pitch +25", {"R_ankle_pitch": phi_}),
                 ("pitch -25", {"R_ankle_pitch": plo}))
        f, a = plt.subplots(2, 4, figsize=(36, 18), dpi=80)
        for j, (nm, q) in enumerate(poses):
            ms = scene(q, pt)
            render(a[0, j], ms, OWNER, C0, 85, f"{nm}: owner camera")
            render(a[1, j], ms, (0, -1, 0) if "roll" in nm else (1, 0, 0), C0, 85, f"{nm}: {'front' if 'roll' in nm else 'outboard side'}")
        f.suptitle("Range ends (shin fixed, foot moves)", fontsize=16)
        f.tight_layout(); f.savefig(out / f"{PREFIX}-range-ends.png"); plt.close(f); print(out / f"{PREFIX}-range-ends.png", flush=True)

    if which is None or "combined" in which:
        f, a = plt.subplots(2, 4, figsize=(36, 18), dpi=80)
        for j, (p, r) in enumerate(((phi_, hi), (phi_, lo), (plo, hi), (plo, lo))):
            ms = scene({"R_ankle_pitch": p, "R_ankle_roll": r}, pt)
            render(a[0, j], ms, OWNER, C0, 85, f"pitch {p:+.0f}, roll {r:+.0f}: owner camera")
            render(a[1, j], ms, (-0.55, 0.65, 0.5), C0, 85, f"pitch {p:+.0f}, roll {r:+.0f}: inboard-back")
        f.suptitle("Combined range ends", fontsize=16)
        f.tight_layout(); f.savefig(out / f"{PREFIX}-combined.png"); plt.close(f); print(out / f"{PREFIX}-combined.png", flush=True)

    if which is None or "envelope" in which:
        f, a = plt.subplots(2, 4, figsize=(36, 18), dpi=80)
        # the envelope's corners: the library's deepest toe-up corner (+2 deg), the declared toe-up corners, the declared toe-down
        for j, (p, r) in enumerate(((-37.0, 15.5), (plo, hi), (plo, lo), (phi_, hi))):
            ms = scene({"R_ankle_pitch": p, "R_ankle_roll": r}, pt)
            render(a[0, j], ms, OWNER, C0, 85, f"pitch {p:+.0f}, roll {r:+.1f}: owner camera")
            render(a[1, j], ms, INBOARD_FRONT, C0, 85, f"pitch {p:+.0f}, roll {r:+.1f}: inboard-front")
        f.suptitle(f"The ankle envelope (declared +-25 x +-20 united with the library's ankle paths + {LIB_MARGIN:g} deg): "
                   "the shin covers against the boot at its corners", fontsize=16)
        f.tight_layout(rect=(0, 0, 1, 0.95)); f.savefig(out / f"{PREFIX}-envelope.png"); plt.close(f); print(out / f"{PREFIX}-envelope.png", flush=True)

    if which is None or "assembly" in which:
        f, a = plt.subplots(1, 2, figsize=(26, 13), dpi=80)
        ms = scene({}, pt, explode=45.0)
        render(a[0], ms, OWNER, C0 + [0, 0, -5], 110, "assembly: toe part slides on along +y, heel cap along -y (after the foot screws and coupler)")
        render(a[1], ms, (1, 0, 0.15), C0 + [0, 0, -5], 110, "outboard side, exploded 45 mm")
        f.tight_layout(); f.savefig(out / f"{PREFIX}-assembly.png"); plt.close(f); print(out / f"{PREFIX}-assembly.png", flush=True)

    if which is not None and "body" in which:     # as built in the body manifest (only on request: reads the body's meshes)
        b = body()
        built = {k: mesh(k) for k in ("R_foot_boot_toe", "R_foot_boot_heel", "R_foot_sole_tpu")}
        hw = [n for n in (f"R_foot_boot_{h}_{k}" for h in ("toe", "heel") for k in (RET["screw"]["name"], "steel_sleeve")) if n in b.parts]
        hw += [n for n in (f"R_foot_monocoque_combined_insert_{h}" for h in ("toe", "heel")) if n in b.parts]
        Tf = b.link_T("R_foot", {})
        ms = scene({}, built) + [(mesh(n).copy().apply_transform(Tf), np.array(b.parts[n]["color"][:3]) / 255.0, n) for n in hw]
        S = retention_sites(); sp = split_of(MOUTH)
        f, a = plt.subplots(4, 3, figsize=(27, 36), dpi=80)
        render(a[0, 0], ms, OWNER, C0, 80, "standing: owner camera (front + outside, 49 deg above)")
        render(a[0, 1], ms, (1, 0, 0), C0, 80, "standing: outboard side (+x)")
        render(a[0, 2], ms, (0, 0, -1), (56, -12, 0), 68, "from below (ground side)", up=(0, 1, 0))
        t, h = S["toe"], S["heel"]
        render(a[1, 0], ms, (0.25, -1, 0.3), (t["x"], t["face_y"] - 7, t["z"]), 11, "toe screw: head in its well at the toe tip (from the front)")
        render(a[1, 1], ms, (0.25, 1, 0.3), (h["x"], h["face_y"] + 4, h["z"]), 11, "heel screw: head in its well at the heel (from behind)")
        render(a[1, 2], ms, (-0.45, 0.35, 0.82), (46, sp["y"], 26), 24, f"split line (y {sp['y']:g}, {sp['gap']:g} mm seam) behind the opening, inboard-top",
               drop=lambda n: b_shin(n))
        for ax, (nm, s) in zip(a[2, :2], (("toe", t), ("heel", h))):
            for lbl, m, col in [("boot", built[f"R_foot_boot_{nm}"], "#c9b98f"), ("plate", mesh("R_foot_monocoque_combined"), "#d4863a"),
                                ("sole", built["R_foot_sole_tpu"], "0.25")] + [(n, mesh(n), "#9aa4b0" if n.endswith(RET["screw"]["name"]) else "#c8a040" if n.endswith("insert") else "#d7dde6")
                                                                       for n in hw if f"_{nm}_" in n or n.endswith(f"_{nm}")]:
                sec = m.section([1, 0, 0], [s["x"], 0, 0])
                if sec is None:
                    continue
                for pl in sec.discrete:
                    ax.fill(pl[:, 1], pl[:, 2], color=col, alpha=0.9, lw=0.4, ec="k")
            q = retention_stack(s)
            ax.set_xlim(min(q["head_top"], q["tip"]) - 4, max(q["head_top"], q["tip"]) + 4); ax.set_ylim(0, 18); ax.set_aspect("equal"); ax.grid(alpha=0.3)
            ax.set_title(f"{nm} screw: section x = {s['x']:g} (y-z, mm): boot + pad (cream), sleeve, {RET['screw']['name']}, insert (brass), plate boss (orange)", fontsize=12)
        ax = a[2, 2]
        for n_, m_ in (("toe part", built["R_foot_boot_toe"]), ("heel cap", built["R_foot_boot_heel"])):
            s_ = m_.section([0, 0, 1], [0, 0, 30.0])
            for pl in ([] if s_ is None else s_.discrete):
                ax.fill(pl[:, 0], pl[:, 1], color="#c9b98f" if "toe" in n_ else "#a99b70", alpha=0.9, lw=0.4, ec="k")
        ax.axhline(sp["y"], color="r", lw=0.8, ls="--"); ax.set_xlim(10, 100); ax.set_ylim(sp["y"] - 12, sp["y"] + 12); ax.set_aspect("equal")
        ax.grid(alpha=0.3); ax.set_title("section z = 30 at the split (x-y, mm): toe part (light), heel cap (dark), split plane (red)", fontsize=12)
        # the split's trim (SPLIT): the toe part's two corner strips behind the opening, cut where under sp["trim"] wide
        yb = sp["y"] - sp["gap"] / 2.0; tlo, thi = trim_band(yb, sp["trim"]); tv = built["R_foot_boot_toe"].vertices
        tph, trho, ty = roll_polar(tv)
        # the right foot's inboard corner faces -x, out of the owner camera's sight; the camera sees it on the left foot, whose
        # view is the right foot's seen from the x-mirrored camera
        for ax, (nm_, ph0, v_, how) in zip(a[3, :2], (("outboard", tlo, OWNER, "owner camera"),
                                                      ("inboard", thi, (-OWNER[0], OWNER[1], OWNER[2]), "owner camera, left foot"))):
            k = (np.abs(tph - ph0) < 4.0) & (ty > yb - 4.0)
            c = tv[k][np.argmax(trho[k])] if k.any() else ROLL_O + [0, yb - ROLL_O[1], 0]
            render(ax, ms, v_, c, 9, f"trimmed {nm_} corner ({sp['trim']:g} mm face, phi {ph0:.0f} deg): {how}", drop=lambda n: b_shin(n))
        ax = a[3, 2]
        e = MOUTH["main"]; pp = mouth_polygon(MOUTH)
        ax.plot(pp[:, 1], pp[:, 0], "k", lw=1.0, label="opening (one curve)")
        ax.fill([tlo, thi, thi, tlo], [yb - sp["trim"] - 0.5, yb - sp["trim"] - 0.5, yb, yb], color="#d95f02", alpha=0.35,
                label=f"trim band: cut from the toe part where the strip is under {sp['trim']:g} mm")
        ax.axhline(sp["edge"], color="0.5", lw=0.8, ls=":", label=f"opening's back edge y {sp['edge']:g} (the split before)")
        ax.axhline(sp["y"], color="r", lw=0.8, ls="--", label=f"split y {sp['y']:g} (toe part ends at {yb:g})")
        ax.set_xlim(e["phi_c"] - e["phi_h"] - 5, e["phi_c"] + e["phi_h"] + 5); ax.set_ylim(yb - 8, sp["edge"] + 2); ax.grid(alpha=0.3)
        ax.set_xlabel("phi about the roll axis (deg, 0 = outboard +x, 90 = up)"); ax.set_ylabel("y (mm)"); ax.legend(fontsize=10, loc="lower center")
        ax.set_title("the opening's back, unrolled about the roll axis", fontsize=12)
        f.suptitle("APE0 right foot as built in the body (foot shell candidate 3): boot toe part + heel cap (cream), TPU sole (dark), "
                   f"one {RET['screw']['name']} per boot part on a pressed {RET['sleeve']['od']:g} / {RET['sleeve']['id']:g} x {RET['sleeve']['length']:g} "
                   "tube into an M2 x 3 heat-set insert in the plate's boot bosses", fontsize=15)
        f.tight_layout(rect=(0, 0, 1, 0.96)); f.savefig(out / f"{PREFIX}-body.png"); plt.close(f); print(out / f"{PREFIX}-body.png", flush=True)


INBOARD_FRONT = (-0.7, -0.6, 0.4)


SAMPLE_RES = 0.3     # surface sampling of the moving parts and the wall for the mouth (mm); its worst error is res / sqrt(3)


def _cloud(names, res=SAMPLE_RES):
    """Vertices + even surface samples (spacing ~res) of the parts, zero pose."""
    out = []
    for n in names:
        m = mesh(n)
        out.append(np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, max(500, int(m.area / res ** 2)), seed=2)[0]]))
    return np.vstack(out)


def wall_points(st=None, caps=None, res=SAMPLE_RES):
    """Points through the uncut wall's thickness (outer skin, mid-wall, inner skin along the face normal) above Z_BASE."""
    S = sweep(st, caps)
    outer, _ = S.master()
    P, fi = trimesh.sample.sample_surface_even(outer, int(outer.area / res ** 2), seed=5)
    N = outer.face_normals[fi]
    W = np.vstack([P - f * S.wall * N for f in (0.0, 0.5, 1.0)])
    return W[W[:, 2] > Z_BASE + 0.05]


def profile_view(out=None, st=None, caps=None, ref=None, ref_label="candidate 1"):
    """Slope and curvature along the skin, toe tip -> heel tip, on the top centre line and both shoulders (PNG); ref: the
    same curves of an earlier candidate ({th: dict(y, slope_deg, k)}) drawn dashed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out or RENDERS); out.mkdir(parents=True, exist_ok=True)
    pr = profile(st, caps)
    tk, Vk = sweep(st, caps).knots()
    f, a = plt.subplots(2, 3, figsize=(24, 10), dpi=80, sharex=True)
    for j, (th, nm) in enumerate(((-90.0, "top centre line"), (-45.0, "outboard shoulder (45 deg)"), (-135.0, "inboard shoulder (45 deg)"))):
        c = pr["curves"][th]
        a[0, j].plot(c["y"], c["slope_deg"], "C0", lw=1.5, label="candidate 3")
        a[1, j].plot(c["y"], c["k"], "C0", lw=1.5, label="candidate 3")
        if ref and th in ref:
            a[0, j].plot(ref[th]["y"], ref[th]["slope_deg"], "C3--", lw=1.2, label=ref_label)
            a[1, j].plot(ref[th]["y"], ref[th]["k"], "C3--", lw=1.2, label=ref_label)
        for ax in a[:, j]:
            for yj in (Vk[0, 1], Vk[-1, 1]):
                ax.axvline(yj, color="0.5", ls=":", lw=1)
            ax.grid(alpha=0.3); ax.legend(fontsize=10)
        a[0, j].set_title(f"{nm}: slope of the skin along y (deg)", fontsize=12)
        a[1, j].set_title(f"{nm}: curvature (1/mm); dotted = cap joints", fontsize=12); a[1, j].set_xlabel("y (mm), toe -> heel")
        a[1, j].set_ylim(-0.35, 0.35)
    f.tight_layout(); f.savefig(out / f"{PREFIX}-profile.png"); plt.close(f); print(out / f"{PREFIX}-profile.png", flush=True)
    return pr


def mouth_need(st=None, caps=None, steps=81, covers=False):
    """Wall points (through the thickness) that the ankle-pitch link comes within RUN_CLEAR of, swept over the roll range in
    `steps` (true distance to dense surface samples; + the sampling error): the mouth must hold their (phi, y). With
    covers=True the same for the shin covers over cover_poses (2 x 2.5 deg). Returns (wall points, mask)."""
    from scipy.spatial import cKDTree
    W = wall_points(st, caps)
    lo, hi = ranges()["R_ankle_roll"]; plo, phi_ = ranges()["R_ankle_pitch"]
    lim = RUN_CLEAR + SAMPLE_RES / np.sqrt(3.0)
    if covers:
        kd = cKDTree(_cloud(SHIN_COVERS)); link = "R_shin"
        poses = cover_poses(2.0, 2.5)
    else:
        kd = cKDTree(_cloud(coupler_parts())); link = "R_ankle_pitch"
        poses = [{"R_ankle_roll": float(a)} for a in np.linspace(lo, hi, steps)]
    hit = np.zeros(len(W), bool)
    for q in poses:
        Wc = trimesh.transform_points(W, np.linalg.inv(rel_T(link, q)))
        d, _ = kd.query(Wc, distance_upper_bound=lim + 0.01)
        hit |= d < lim
    return W, hit


def _fit_se(ph, y, m_exp, extra_cons=(), area=None):
    """The least (phi_h x y_h) superellipse in (phi, y) holding the points; returns the dict."""
    from scipy.optimize import minimize
    c0 = [float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ph)))))), max((ph.max() - ph.min()) / 1.6, 3.0),
          (y.max() + y.min()) / 2, max((y.max() - y.min()) / 1.6, 2.0)]

    def e(v):
        return dict(phi_c=float(v[0]), phi_h=float(v[1]), y_c=float(v[2]), y_h=float(v[3]), m=m_exp)
    cons = [dict(type="ineq", fun=lambda v: 1.0 - _se(ph, y, e(v)))] + [dict(type="ineq", fun=(lambda v, f=f: f(e(v)))) for f in extra_cons]
    r = minimize(area or (lambda v: v[1] * v[3]), c0, method="SLSQP", constraints=cons, options=dict(maxiter=500))
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e(r.x).items()}, r


def fit_mouth(st=None, caps=None, verbose=True, need=None):
    """The opening: the least main superellipse (m = MOUTH_M) holding the wall points the ankle-pitch link comes within
    RUN_CLEAR of over roll; where the swept shin covers come within RUN_CLEAR of the wall, the least relief superellipse
    (m = RELIEF_M) holding those, its back edge reaching RELIEF_OVERLAP into the main one so the two join into one opening
    (soft minimum, k = MOUTH_K). need: precomputed (W, coupler mask, cover mask)."""
    if need is None:
        W, m1 = mouth_need(st, caps)
        _, m2 = mouth_need(st, caps, covers=True)
    else:
        W, m1, m2 = need
    ph, _, y = roll_polar(W[m1])
    main, r1 = _fit_se(ph, y, MOUTH_M)
    out = dict(main=main, relief=None, k=MOUTH_K, r0=4.0, r1=80.0)
    if m2.any():
        ph2, _, y2 = roll_polar(W[m2])
        out_main = _se(ph2, y2, main) >= 1.0          # cover points already in the main mouth need no relief
        ph2, y2 = ph2[out_main], y2[out_main]
        front = main["y_c"] - main["y_h"]
        relief, r2 = _fit_se(ph2, y2, RELIEF_M, extra_cons=[lambda e: e["y_c"] + e["y_h"] - (front + RELIEF_OVERLAP)])
        out["relief"] = relief
        # the soft join adds a little everywhere both are near 1; check the union still holds every need point
    if verbose:
        print(f"mouth: {int(m1.sum())} coupler wall points phi {ph.min():.1f}..{ph.max():.1f}, y {y.min():.1f}..{y.max():.1f}; "
              f"{int(m2.sum())} cover wall points" + (f" phi {ph2.min():.1f}..{ph2.max():.1f}, y {y2.min():.1f}..{y2.max():.1f}" if m2.any() else ""))
        ins = np.r_[mouth_F(*roll_polar(W[m1 | m2])[::2], out)] if (m1 | m2).any() else np.zeros(0)
        print(f"  need points outside the opening: {int((ins >= 1.0).sum())}")
        print("MOUTH = " + repr(out))
    return out


# ---------------------------------------------------------------------------------------------- build (the body chain)
BUILD_ROWS = dict(   # manifest row per part: role, colour, display
    foot_boot_toe=dict(role="body_shell", color=list(BOOT_RGB) + [255], display_group="ape_body_shell",
                       what="toe part of the boot, slides on from the toe along +y over the plate's medial rail"),
    foot_boot_heel=dict(role="body_shell", color=list(BOOT_RGB) + [255], display_group="ape_body_shell",
                        what="heel cap of the boot, slides on from behind along -y"),
    foot_sole_tpu=dict(role="produced_holder", color=list(SOLE_RGB) + [255], display_group="ape_body_shell",
                       what="TPU sole under plate and boot, with the three FSR 402 stack pockets; bonded by the sole bond film"))
PRINT_CLEAN_MM = 0.001     # mm: facets whose removal moves the surface less than this are merged away (as thigh_shell.py)


def crossing_faces(msh):
    """Number of facets that cross another facet of the closed mesh (pymeshlab)."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(msh.vertices, float), np.asarray(msh.faces, np.int32)))
    ms.compute_selection_by_self_intersections_per_face()
    return int(ms.current_mesh().selected_face_number())


def print_clean(msh):
    """The mesh without sliver facets that cross their neighbours once the STL rounds them to float32 (thigh_shell.py's rule):
    simplified by PRINT_CLEAN_MM, up to 10x that while a float32 copy still has crossing facets."""
    import manifold3d as M
    m = M.Manifold(M.Mesh64(np.asarray(msh.vertices, np.float64), np.asarray(msh.faces, np.uint64)))
    assert m.status() == M.Error.NoError, m.status()
    for tol in (PRINT_CLEAN_MM, 3 * PRINT_CLEAN_MM, 10 * PRINT_CLEAN_MM):
        k = m.simplify(tol).to_mesh64()
        t = trimesh.Trimesh(np.asarray(k.vert_properties)[:, :3], np.asarray(k.tri_verts, np.int64), process=False)
        if crossing_faces(trimesh.Trimesh(np.asarray(t.vertices, np.float32).astype(float), t.faces, process=False)) == 0:
            break
    return t


def mirror_x(m):
    v = m.vertices.copy(); v[:, 0] *= -1
    return trimesh.Trimesh(v, m.faces[:, ::-1], process=False)


def build():
    """Chain step (generator foot-shell, after shin-cover): the right foot's parts from the roll-flip manifest's foot link,
    the left foot's as their x-mirror (the manifest's left foot is the x-mirror of the right), as closed STLs in
    BUILD_OUT/parts; then the roll-flip manifest edited in place: today's boot (with its retention screws and washers),
    sole shell and pad out, the six new rows in, each with its mass from its definition's declared material, and per boot part
    its retention screw (R/L_foot_boot_{toe,heel}_M2x6) into the boss's heat-set insert (foot_screws.py) and pressed sleeve
    (R/L_foot_boot_{toe,heel}_steel_sleeve)."""
    import hashlib
    import time
    import bom_config
    global MANIFEST, _MAN
    t0 = time.time()
    MANIFEST, _MAN = BUILD_MANIFEST, None
    _MESH.clear()
    man = json.loads(BUILD_MANIFEST.read_text())

    def replaced(p):
        n = p["name"]
        return n[:2] in ("R_", "L_") and p.get("owning_link") == f"{n[0]}_foot" and (any(s in n[2:] for s in OLD) or n[2:] in NEW)
    gone = sorted(p["name"] for p in man["parts"] if replaced(p))
    T = heel_taper()
    pt = parts()
    (BUILD_OUT / "parts").mkdir(parents=True, exist_ok=True)
    rows, rec = [], {}
    for k, m in pt.items():
        m = print_clean(m)
        for side, msh in (("R", m), ("L", mirror_x(m))):
            nm = side + k[1:]
            f = BUILD_OUT / "parts" / f"{nm}.stl"
            msh.export(f)
            saved = trimesh.load(f, force="mesh"); n_cross = crossing_faces(saved)
            if n_cross:            # float32 rounding of the STL made slivers cross: clean the saved copy and save again
                print_clean(saved).export(f); saved = trimesh.load(f, force="mesh"); n_cross = crossing_faces(saved)
            assert saved.is_watertight and n_cross == 0, f"{nm}: print file watertight {saved.is_watertight}, {n_cross} crossing facets"
            vol = float(saved.volume)
            r = BUILD_ROWS[k[2:]]
            mr = bom_config.mass_record(nm, vol, basis="closed mesh volume")
            row = dict(name=nm, owning_link=f"{side}_foot", role=r["role"], mesh=str(f.relative_to(ROOT)),
                       mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                       bounds_mm=[np.round(saved.bounds[0], 3).tolist(), np.round(saved.bounds[1], 3).tolist()],
                       volume_mm3=round(vol, 1), **mr, material=f"{bom_config.material(nm)} (process.material of the part's print setting)",
                       color=r["color"], display_group=r["display_group"], display_groups=[r["display_group"]], display_opacity=1.0,
                       parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False,
                       foot_shell=f"foot shell candidate 3 (foot_shell.py build): {r['what']}" + ("; x-mirror of the right foot's" if side == "L" else ""))
            rows.append(row)
            rec[nm] = dict(volume_mm3=row["volume_mm3"], mass_g=round(mr["mass_kg"] * 1000.0, 2), bounds_mm=row["bounds_mm"],
                           watertight=bool(saved.is_watertight), crossing_faces=n_cross, mesh_sha256=row["mesh_sha256"])
            print(nm, rec[nm], flush=True)
    # retention hardware: per boot part one set M2 screw proxy and its pressed set tube (a one-sleeve set, as the shin back cover's);
    # the brass insert in the plate's boss is foot_screws.py's part (hardware set, T-g66znp)
    rho = bom_config.density_g_mm3(HARDWARE_MATERIAL) * 1e-3                 # kg / mm3
    hw_basis = f"mesh volume x {rho * 1e6:g} g/cm3 ({HARDWARE_MATERIAL}, foot_shell.py HARDWARE_MATERIAL)"
    R = RET
    for half in ("toe", "heel"):
        sc, sl = retention_hardware(half)
        for side in ("R", "L"):
            for kind, m in ((R["screw"]["name"], sc), ("steel_sleeve", sl)):
                nm = f"{side}_foot_boot_{half}_{kind}"
                f = BUILD_OUT / "parts" / f"{nm}.stl"
                (m if side == "R" else mirror_x(m)).export(f)
                saved = trimesh.load(f, force="mesh")
                assert saved.is_watertight, f"{nm}: not closed"
                vol = float(saved.volume)
                part = f"{side}_foot_boot_{half}"
                if kind == R["screw"]["name"]:
                    extra = dict(bom_group=nm, role="fastener_proxy", color=[195, 204, 214, 255],
                                 material=(f"{R['screw']['label']} button head in the dia {R['press']['d'] if half in R['press']['halves'] else R['well_d']:g} well of {part}, on the end of its "
                                           f"pressed {R['sleeve']['od']:g} / {R['sleeve']['id']:g} x {R['sleeve']['length']:g} set tube, into the brass M2 x "
                                           f"{R['insert']['length']:g} heat-set insert in the foot plate's boot boss (envelope: head dia {R['screw']['head_d']:g} x "
                                           f"{R['screw']['head_h']:g}, shank dia {R['screw']['shank_d']:g}, {R['screw']['point']:g} mm point)"))
                else:
                    extra = dict(bom_group=nm, role="compression_limit_sleeves", color=[215, 222, 230, 255],
                                 material=(f"{R['sleeve']['bom']['name']}, "
                                           f"pressed into the pad of {part} from its end face; its far end seats on the foot plate's boot boss, "
                                           "the M2 head bears on its near end"))
                rows.append(dict(name=nm, physical_part_id=nm, owning_link=f"{side}_foot", mesh=str(f.relative_to(ROOT)),
                                 mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                                 bounds_mm=[np.round(saved.bounds[0], 3).tolist(), np.round(saved.bounds[1], 3).tolist()],
                                 volume_mm3=round(vol, 3), mass_kg=round(vol * rho, 7), mass_basis=hw_basis, display_group="mechanism",
                                 display_groups=["mechanism"], overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                                 inspection_reference=False, foot_shell=f"boot retention (foot_shell.py build), {half} site"
                                 + ("; x-mirror of the right foot's" if side == "L" else ""), **extra))
                rec[nm] = dict(volume_mm3=round(vol, 3), mass_g=round(vol * rho * 1000.0, 3), bounds_mm=rows[-1]["bounds_mm"])
    adds = [r["name"] for r in rows]
    man["parts"] = [p for p in man["parts"] if not replaced(p)] + rows
    man.setdefault("roll_flip", {})["foot_shell"] = dict(replaces=[n for n in gone if n not in adds], adds=adds,
                                                        source=str(Path(__file__).relative_to(ROOT)), candidate=3, wall_mm=WALL, gap_mm=GAP,
                                                        run_clear_mm=RUN_CLEAR, split=split_of(MOUTH), retention=retention_report())
    BUILD_MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    rep = dict(manifest=str(BUILD_MANIFEST.relative_to(ROOT)), replaced=man["roll_flip"]["foot_shell"]["replaces"], parts=rec,
               split=split_of(MOUTH), heel_taper=dict(lsq_status=int(T.status), cost=round(T.cost, 6), plan_radius=T.radius),
               bond_recess=f"R_{BOND}" in body().parts, seconds=round(time.time() - t0, 1))
    (BUILD_OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "parts"}, indent=1, default=float))


# ---------------------------------------------------------------------------------------------- split trim and options
def trim_band(yb, w_min, mo=None):
    """(phi lo, phi hi) deg about the roll axis where the main mouth's back edge comes within w_min of the toe part's end yb."""
    e = (mo or MOUTH)["main"]
    ph = np.linspace(e["phi_c"] - e["phi_h"], e["phi_c"] + e["phi_h"], 34001)
    u = np.abs((ph - e["phi_c"]) / e["phi_h"])
    y_edge = e["y_c"] + e["y_h"] * np.clip(1.0 - u ** e["m"], 0.0, None) ** (1.0 / e["m"])
    sel = y_edge >= yb - w_min
    return float(ph[sel].min()), float(ph[sel].max())


def trim_cutter(yb, w_min, mo=None):
    """The toe part's corner strips behind the main mouth, where narrower than w_min between the mouth's back edge and the
    toe part's end yb, cut away (a band in (phi, y) about the roll axis, warped as the mouth cutter); each strip then ends
    in a face w_min wide."""
    import manifold3d as M
    mo = mo or MOUTH
    lo, hi = trim_band(yb, w_min, mo)
    rect = [[yb - w_min - 0.5, lo], [yb + 1.0, lo], [yb + 1.0, hi], [yb - w_min - 0.5, hi]]
    cs = M.CrossSection([rect]) if M.CrossSection([rect]).area() > 0 else M.CrossSection([rect[::-1]])
    m = M.Manifold.extrude(cs, mo["r1"] - mo["r0"]).translate([0.0, 0.0, mo["r0"]]).refine_to_length(1.5)

    def w(v):
        v = np.array(v, float); p = np.radians(v[:, 1])
        return np.c_[ROLL_O[0] + v[:, 2] * np.cos(p), v[:, 0], ROLL_O[2] + v[:, 2] * np.sin(p)]
    return m.warp_batch(w)


def split_screen(options):
    """The split plane moved by d mm (+: toward the heel) from the opening's back edge (the build: SPLIT), optionally with the toe part's corner
    strips under w_min mm cut away (trim_cutter): per option the walls and thin features of both parts (the checks' own
    measures, line 0.42, layer 0.2, print +z), the toe part's medial base x at its end (the plate rail allows 14.7) and the
    straight assembly paths (`assembly`). The heel taper stays as it is (solved with today's split). Measurements only."""
    from checks.modules import walls as W, small_features as SF
    heel_taper()
    edge = split_of(MOUTH)["edge"]
    w, so = boot(), K.to_trimesh(sole())
    out = {}
    for d, w_min in options:
        sp = dict(SPLIT, y=round(edge + d, 2), trim=w_min); yb = sp["y"] - sp["gap"] / 2.0
        toe, heel = split(w, sp)
        pt = {"R_foot_boot_toe": K.to_trimesh(toe), "R_foot_boot_heel": K.to_trimesh(heel), "R_foot_sole_tpu": so}
        r = dict(split_y=sp["y"], toe_end_y=yb, toe_medial_x_at_end=round(float(CX - heel_taper()(np.array([yb]))[0]), 3))
        for k in ("R_foot_boot_toe", "R_foot_boot_heel"):
            t = pt[k]; wm = W.measure(t, 0.42); th = SF.thin_features(t, 0.2, 0.42)
            r[k] = dict(wall_under_1_line_mm2=wm["wall_under_1_line_mm2"], wall_under_2_lines_mm2=wm["wall_under_2_lines_mm2"],
                        thin_features_under_1_line=sum(f["width_mm"] < 0.42 for f in th), thin_features_under_2_lines=len(th),
                        thinnest=[dict(width_mm=f["width_mm"], z=f["z_mm"], xy=f["xy_mm"]) for f in sorted(th, key=lambda f: f["width_mm"])[:3]])
        r["assembly"] = {k: v["overlaps"] for k, v in assembly(pt, retention=False).items()}
        out[f"shift {d:+.2f}, trim {w_min:g}"] = r
        print(f"shift {d:+.2f} trim {w_min:g}:", json.dumps(r, default=float), flush=True)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fit"
    {"build": lambda: build(), "fit": lambda: fit(), "design": lambda: design(), "margins": lambda: margins(), "mouth": lambda: fit_mouth(), "measure": lambda: measure(),
     "assembly": lambda: print(json.dumps(assembly(), indent=1)), "views": lambda: (views(which=sys.argv[2:] or None), None if sys.argv[2:] else profile_view()),
     "taper": lambda: heel_taper(verbose=True),
     "split": lambda: split_screen([tuple(float(v) for v in (a.split(":") + ["0"])[:2]) for a in sys.argv[2:]] or [(0.0, 0.0)])}[cmd]()
