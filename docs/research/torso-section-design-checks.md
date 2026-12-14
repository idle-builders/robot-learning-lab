# Torso and waist / pelvis: design-check ledger

Where the body's core stands against the owner's goal (Idle T-j4yf5h, M-92z2jd, M-8ggjn3): every check of the parts in
sections `Torso` and `Waist / pelvis` reads clean and the BOM is fully correct. One document, updated in place. Classes as in
`hip-section-design-checks.md`: DEFECT, BY-DESIGN (one line with its measurement in the part's definition notes), TOOLING
(the check reads something it should not count; reported to the design-verification tooling session, M-97jz3x) and OTHER
(another section's file).

Scope: the spine chassis (stage 1), the battery cradle (stage 2), the front power carrier (stage 3), the rear IMU / ADC
carrier (stage 4), their sleeves, screws and threaded sleeves, the front spacers, the cells, fins and insulators. The pelvis
core halves and the chest accent are in section Torso but are Hip's (pelvis_form.py); the neck servo pockets in the chassis
are Neck's (neck_core.py, M-hnkamg).

## Reports

Branch `torso`, `.cache/work/cad-speed/checks/<label>/report.json` in the torso worktree.

| Label | What ran | Scope |
|---|---|---|
| `torso-base` | candidate, library poses, on the body built 2026-12-12 (main d5f593db2) | section Torso, 37 parts |
| `waist-base` | candidate, library poses | section Waist / pelvis, 7 parts |

## Baseline (2026-12-12)

Four legacy printed parts carry nearly every count. Each was built as a union of boxes and cylinders (build_torso_carriers.py,
the cove50 blank-slate builders), then edited by later tasks (torso_screws.py, neck_core.py, a convex-hull cut for the cradle).
Rounding the chassis in place fails: OCC refuses its edges (`ChFi3d_Builder: only 2 faces`, non-manifold edges from the legacy
booleans).

| Part | Free sharp edges | Other main counts |
|---|---|---|
| spine chassis | 945 (7117 mm), 422 corners | walls 0.05 mm (5990 mm2 under 1 line); 93 micro-edges; 50 mm bridge; 4 partial bores (shoulder pitch sleeves break out, 247 deg wrap); 2 x 289 deg (retired back shell); press support 39-57 % on 21 sleeves |
| cradle (stage 2) | 925 (3493 mm), 307 corners | 395 micro-edges, 8 sliver faces; 6 features under 1 line (0.07 mm); walls 0.05 mm |
| front power carrier (stage 3) | 263 (3858 mm) | 84 mm bridge; 12.9 mm3 overlap with the chassis; boss wall 0.71 mm |
| rear IMU / ADC carrier (stage 4) | 48 (678 mm) | boss wall 0.81 mm; unchamfered mating bed edge |

Assembly gaps (real, first logged in `design-checks.md` 2026-11-19, still open):

- The hip yaw servos (ST3215, each carries a whole leg) sit in chassis pockets with none of their 8 M2 case holes screwed. The
  chassis' 8 vertical sleeves for them (z 273.75) are 1.1 mm off the case holes in x.
- The front power carrier has 4 sleeves to the chassis and the chassis 4 opposite, no screws: the chassis sleeve at x +-17,
  y -4.15 runs into the core cells' pockets, so torso_screws.py skips those joints.
- The cradle's 2 front sleeves (x +-17) have no screw; the chassis keeps 3 sleeves of the retired back shell (x +-49.9 and
  x 10.1) with nothing in them.
- Shoulder pitch PA2x10 (8): 1.8 of 3.0 mm engagement; their driver path runs through the chassis (25 mm from the head).

Other counts (pelvis core, accent, neck mounts, front spacers without process) are listed by check below once the rebuild
lands.

## Rebuild (2026-12-13)

The four printed parts were rebuilt from rounded profiles on the design kit, every interface kept:
`robot/body/torso/spine_chassis.py` (chassis), `robot/body/torso/torso_carriers.py` (front and rear carriers, cradle), wired
in by `torso_screws.py` and `pelvis_cradle.py`.

| Part | Before | Now | What changed |
|---|---|---|---|
| spine chassis | 87.8 cm3 | 110.9 cm3 | one closed cell pocket (no 0.5 mm webs), 1.4 mm tube wall, flat back at y 38, yaw saddles (rail with a leg for the front-low core post, deck), cheeks with a nose for the front-up core post, stage-3 joint blocks |
| front power carrier | 17.8 cm3 | 23.8 cm3 | framed back plate, the supervisor and precharge stacks unchanged, 4 joints at x +-20, columns past the supervisor |
| rear IMU / ADC carrier | 10.5 cm3 | 10.3 cm3 | 4 mm plate on the flat back |
| cradle | 21.4 cm3 | 22.8 cm3 | floor with a plug into the cell pocket (0.2 under the cans), 4 rear lugs, lid with pads over cell 09 |

Decisions (mine, inside the intent; the owner can revisit any):

- Hip yaw ST3215 cases: screwed for the first time, 2 M2 x 10 from below through the rail into the horn-face holes and 2 M2 x 8
  from above through the deck into the top-face holes, the inboard holes (x +-30.0 / +-26.25). The outboard holes lie in the yaw
  bracket's swept zone (below) and next to the idler (above). Kit departure: the case is gripped at its inboard end on both faces.
- Stage joints: threaded M2 sleeves 3.5 x 3.0 in the chassis (14), ISO 7380-1 M2 screws from the carrier side. Stage 4 went from
  M2.5 to M2: no M2.5 sleeve is a shop size.
- The clearance sleeves and spacers use shop sizes (M-stwfam): M2 3.5 x 2.1, M3 4.5 x 3.1, the pitch spacers 4.0 x 2.1 x 3.0,
  the precharge front spacers 4.0 x 2.1 x 2.0 (now scripted; were printed parts without a process). The 18 internally threaded
  M2 sleeves (3.5 mm OD x 3.0 mm) still need a source.
- Shoulder pitch clocked screws PA2 x 10 -> PA2 x 12 (1.8 -> 4.28 of the case hole's 4.8, reference 3.0).
- Pelvis core front-low mount 2 mm inboard (pelvis_form.bom.yaml CORE_MOUNTS front_low x 47 -> 45, Hip's builder, section Torso):
  its post lands on the rail's front face, clear of the yaw hub's sweep and the supervisor's lower-right boss.
- Mass: +23 cm3 on the chassis (about +28 g in PAHT-CF), +6 cm3 on the front carrier; to be traded down once the checks read.

## Round 1 (2026-12-13, reports `torso-r1`, `waist-r1`)

First check of the rebuilt parts against the baseline:

| Count | Baseline | Round 1 |
|---|---|---|
| free sharp edges, Torso | 1256 | 41 (about 20 are the neck's pocket cuts in the chassis: OTHER) |
| free sharp edges, Waist / pelvis | 925 | 0 |
| micro-edges, sliver faces | 93 + 395, 8 | 0 |
| thin features under 1 line, Waist / pelvis | 6 (145 in the 2026-11-27 baseline) | 2 |
| walls under 1 line | 2 parts | 0 |
| sleeves without a screw | 21 + 2 | 0 |
| partial sleeve bores | 6 | 0 |

New findings of round 1 and what was done:

- chassis x core back half 16 mm3 and cradle x core back half 91 mm3: the core's wall curves in to y 37.4 at x +-60 low down. Fixed:
  the chassis' low outer back corners cut, the cradle's back strip within +-40.
- chassis x cradle 168 mm3: the floor kept 0.3 inside the rail legs instead of outside (sign). Fixed.
- rail and deck 0.23 / 0.2 mm into the yaw case's horn and top faces (measured on the case mesh: 277.92, 309.95). Fixed.
- fin corners in the window slots' semicircle ends (2.4-4.1 mm3). Fixed: rounded-rectangle windows.
- rail screw heads inside the rail leg (2.95 mm3). Fixed: leg x 32.6 .. 44.5; front-low core mount x 46.3 (pelvis_form.bom.yaml).
- press support on the cheek sleeves (74 %: the anvil ran off the cheek): cheeks 1 mm wider in front, 0.5 higher.
- front carrier: joint bosses r 5 and press flanges r 5.3 at the board-side ends (30 % flat support before).

Open (owner decision): the hip yaw cases' back face stands 0.25 mm off the dorsal cells' pockets, so the dorsal tubes' front wall
overlaps each case, about 290 mm3 per side (static_audit). Openings in the wall (annulus sectors and a corner cylinder; 0.0 mm3
left against the case mesh) build and round on the tube alone, but where the rail's seat and the deck's clamp face meet them OCC
refuses or crashes; they are parked behind `CASE_OPENINGS` in spine_chassis.py. Moving the four outer dorsal cells about 1.5 mm
back would let a wall fit, at the cost of moving the back face, the rear carrier and the IMU / ADC boards with them.

## Rounds 2-3 (2026-12-13, reports `torso-r2/r3`, `waist-r2/r3`)

Fixed:

- cradle STEP read back as an open shell (2 of 449 faces lost: the STEP writer drops extrusions of offset curves); the checks could not
  mesh it (geometry, press failed). `torso_carriers.step_safe` converts those surfaces to B-splines: 449 of 449 faces, a solid.
- chassis bottom outline (24 free sharp edges, the print's top): rounded r 0.4 on the finished solid in one call
  (`spine_chassis._round_bottom`; in the tube it broke the post and leg junctions).
- cheek tops 0.26-0.42 mm into the core halves' ceiling (a dome, z 389.13-389.44): `CHEEK_Z_TOP` 389.5 -> 388.9.
- hip yaw case sleeves: boss walls 1.19 / 1.23 mm (ridge channel, inner dorsal pocket) -> OD 3.0 x 2.1 shop sleeves (`YAW_SLEEVE`).
- front carrier: the upper left column sat behind the top-left joint boss (bore 0.22 mm wall, screw head 5.1 mm3 in the plate): column
  z 336 -> 322; driver holes r 2.5 in the frame on the top joints' axes; press flanges 0.02 off the boards (were 0.03 into them) and 1.3
  thick (1.0 read as a wall under 2 lines).
- elephant foot (10 runs): the sleeve bores' mouths on both carriers' bed faces rounded 0.5.
- rear carrier press support 88.6 / 89.7 %: outline 6 mm round the low joint sleeves.
- cradle: lugs' seat edges stay sharp (their rounds bulged 1 mm3 each into the chassis), lugs 11 wide (press 88.9 %), fin slot 0.5 a side
  (0.319 read, loose band 0.35), floor plan to the back face 2.0 round the plug.
- core posts' faces 0.01 behind their sleeves' ends (seated band read -0.003).
- pelvis_form.bom.yaml: the core halves' fit class for the cradle slide -> clear (2.17 / 2.20 mm, no contact since the rebuild).
- FEM setups for both carriers (loads are connector plug forces and a 6 g fall of the boards; assumptions, no board mass is recorded).

Owner decision (2026-12-13): the hip yaw cases stood 0.25 mm off the outer dorsal cells' pockets (tube wall through each case, ~230 mm3 a
side). Dorsal cells 01 / 02 / 04 / 05 with their fins and top insulators moved 1.5 mm back (`spine_chassis.DORSAL_BACK`); the back face,
the rear carrier, the IMU / ADC boards and their screws, and the cradle's lugs moved with them; the chassis' low outer back corners are
cut to z 290 (the core back half's wall). On the chassis STEP before the rebuild: 7.85 mm3 a side left (1 mm mesh).

## Round 4 (2026-12-13, reports `torso-r4`, `waist-r4`, `updir-*`)

After the cell move: yaw case x chassis 7.85 mm3 a side and cradle x chassis 3.66 mm3, both confirmed by exact OCC commons of the STEPs.
Neither was the dorsal tube:

- the shoulder cheeks started at the deck's underside inside the deck's pocket over the yaw case's raised top, 1 mm into the case
  (x 40.4 .. 41.7, y -5.3 .. 11.2). The cheeks are now cut by the same pocket: 0.0 mm3.
- the cradle lugs' rounded front corners made their floor junction one tangent chain with the seat edge, which OCC rounded into the
  chassis (0.89 mm3 a lug). The seat face's edges stay sharp: 0.0 mm3.
- assembly: steps for the stage-3 joints and the 8 hip yaw case screws (drafted by `assembly_seed.py propose`); the stale stage-2 / M2.5
  names in the steps renamed (screws in no step 20 -> 0 of the torso's own).

Print directions, four each with `run.py --process up=...` (bed, overhang, small_features, walls; the numbers are in each part's
`up_source`): chassis -z (the only direction with a bed: 119.5 mm2 on the cheek tops), front carrier -y, rear carrier -y, cradle -y (445
mm2 beyond 70 deg against 4203 seeded +z). The front carrier's back was not flat: its joint bosses stood 1.15 mm proud of the plate and
held it 1.15 over the bed (a 91 mm bridge, 7996 mm2 beyond 70 deg). The chassis' rail, deck and top-block front faces came forward to the
plate (`STAGE3_FRONT_Y` -12.4 -> -13.55, +1.2 cm3), the bosses end in the plate (joint sleeves 5.5 -> 4.0, screws M2 x 10 -> M2 x 8): a
5201 mm2 flat back.

## Rounds 5-8 (2026-12-13 .. 14, reports `torso-r5..r8`, `waist-r5..r8`)

Bad-event counts (all checks, the section's scope, Hip's and Neck's parts in it included): torso 211 (r4) -> 183 -> 171 -> 124 -> 114,
waist 26 (r4) -> 14 -> 14 -> 13 -> 15.

Fixed in the core:

- front carrier: the power supervisor's sleeves 0.02 off its PCB; the post notch feet rounded (bed corners); a notch at x -27 .. -19 from
  z 363.9 (r 2.0) for the neck idler arm's low point (12.9 mm3 in the carrier's top left corner after Neck's round): 1.72 mm at standing.
  Its FEM load holes search 1.5 mm (`gap_mm`): the supervisor board's vendor mesh is not closed, and at 1.0 its 4 holes were not loaded.
- rear carrier: the plate under the IMU's low holes (their screws stood in air); IMU screws M2 x 6 into threaded steel sleeves
  (`THREADED_M2`); their bores run through the plate (a blind bore left a 1.0 mm floor ring, walls under 2 lines, 25.8 mm2) with both
  mouths rounded 0.5 (4 free sharp edges on the seat face, torso-r8).
- chassis: cheek tops as half cones (bed corners); core post nut slots sideways, their 8 slot mouths declared (`nut_slot_mouth`: 4 rims
  refused rounding at 0.4 and 0.25); the cap at 342.0 under the neck pitch mount; uniform cheek rounding; meshing healed.
- chassis against Neck's cut (`neck_core.chassis_cutters`, its pitch mount's H-plate box x -41.8 .. 5.8, y 23.72 .. 27.0, z 342.0 ..
  366.3): the left cheek's back face steps in to y 23.4 below z 366.3 (`CHEEK_BACK_LOW`) and its foot is rounded 0.25 (`CHEEK_FOOT_R`;
  0.75 reached y 24.15 and left a sliver against the box, 8 sharp edges; a step at 22.9 dropped the cheek sleeve's press support to
  89.2 %); the pad's foot is rounded 1.25 (`PAD_FOOT_R`, per edge through `_round_piece(radius_at=...)`: OCC carries a round along a
  tangent chain, so an excluded edge cannot stay sharp; 1.5 refused): the 0.12 mm micro edge it left is gone.
- cradle: the back strip 0.5 shorter (`FLOOR_BACK_Y` + 5.0; + 5.5 left 0.61 mm to the core back half, under the 0.8 clear band: now 1.08);
  its ends square with their y edges rounded 1.0 (rounded in the (x, z) sketch, the strip's top curving down left a pinched sliver of the
  floor's back face whose round rose 0.027 mm over the seat plane into the chassis: fit_class -0.019 in r7 and r8; the 0.4 round alone
  leaves the bed face's corners square, 90.5 deg); the floor beside the rail legs cut flush at y 15.95 (`WEDGE_Y`: the yaw sweep's arc met
  the leg cut in a 44 deg wedge 0.65 tall, thin features 0.375 mm in 2 layers once the strip moved the print's origin 0.5 mm); the yaw
  sweep is cut in the floor's plan (with the wedge, so the 2D round takes their corners; as a 3D cut the floor's rounding refused).
- cradle lugs' seat faces declared sharp (`edges.sharp_ok_boxes`, M-444xnf): one side edge's lowest 0.4 mm stands beside the chassis'
  rounded bottom edge, over 0.3 off it, and read free.

FEM (r7, r8): chassis (h 2.2), both carriers and the cradle (h 2.2 and 1.5): no findings. Cradle mesh convergence 2.2 -> 1.5 (r8):
p99 +0.8 .. +1.6 %, peak +5.5 .. +27.7 % (a node), displacement +1.9 .. +3.3 %.

## Round 9 (2026-12-14, reports `torso-r9`, `waist-r9`, commit 324e96591)

Bad-event counts: torso 114 -> 109, waist 15 -> 10 (waist: the IMU heads 4 and 6 vendor parts without a STEP). The three core findings of r8 read 0: the rear carrier's free sharp edges (4, the
IMU bores' far mouths), the cradle's seated fit into the chassis (-0.019) and the cradle's thin wedge beside the rail legs (waist
small_features 2). Every core part (chassis, front carrier, rear carrier, cradle) has 0 bad events in every check except the rows below.

FEM (`core-fem-small-r9`, `cradle-fem-h15-r9`, `chassis-fem-r9`): no findings. Cradle mesh convergence 2.2 -> 1.5 mm (219144 -> 371865
nodes): p99 von Mises +0.8 .. +2.0 %, displacement +0.9 .. +3.3 %, the one-node peak +6.0 .. +17.4 % (worst case p99 2.99 MPa, 0.211 mm).

What is left, by owner (OTHER: another section's file; TOOLING: the check reads the design wrong):

| check | events | part / where | class | why |
| --- | --- | --- | --- | --- |
| edges | 1 | chassis x 5.8, 1.7 mm | OTHER (Neck) | the edge of Neck's H-plate box cut (`neck_core.chassis_cutters`) |
| walls | 1 | chassis pad, 0.6 mm | OTHER (Neck) | the same cut thins the neck pad |
| walls | 1 | pelvis_core_front, 0.499 gap | OTHER (Hip) | pelvis_form.py |
| small_features | 2 | chassis x +-49.7, z 383.95, 0.64 mm | OTHER (Hip) | one-layer tops where Hip's pelvis form cuts the front-up mount's tilt |
| bed | 37 | pelvis_core_front / back (34 corners, 2 centres of mass outside, 1 speck) | OTHER (Hip) | pelvis_form.py |
| fem_setup | 4 | pelvis_core_front | OTHER (Hip) | its surface mesh does not fill in 300 s; setup in pelvis_form.bom.yaml |
| press | 8 | chassis core-post sleeves 16-23 (74.4-82.2 % spacer support) | OTHER (Hip) | nut pocket open on one side: a spacer under the open side; the posts carry Hip's pelvis core |
| press | 6 | chassis yaw rail / deck sleeves, tool obstruction | TOOLING | drawn in with an M2 screw, washer and nut (owner M-vcxfb4) |
| screws | 8 | yaw case M2 x 10 / x 8, 1.4-1.78 mm engaged of 4.0 | TOOLING | vendor CAD draws the ST3215 tap 1.78 deep; no source gives the real depth |
| gaps | 2 | sleeves 0.0 mm into their parts | TOOLING | press fit, exact OCC common volume 0 |
| geometry | 3 + 21 | chassis load-path branches; parts without STEP | TOOLING | the neck pad ends where its load comes in; vendor meshes |
| holes | 4 | boss walls 1.35-1.44 mm round sleeves; 57 horizontal holes | TOOLING | every horizontal hole takes a pressed sleeve |
| overhang | 5 + 6 | rail tops 49.1 mm, front carrier frame 73.2 mm; floating ceilings | TOOLING | printed on support (owner M-gvmyp5) |
| fastener_motion (waist) | 4 | IMU M2 x 6 heads | TOOLING | the IMU vendor mesh is read as the screws' own plate |

Assembly order (Codex review, measured with `run.py --section Torso --checks assembly`, reports `asm-head` / `asm-codex`): cells
01-07 go in with their top insulators through the chassis' open bottom (+z) before the cradle, the upper fins through their side
windows before their carriers, fin 09 up into the cradle slot with cell 09's bay empty. Parts touching something on the way in: 20 ->
2. Left: the neck pitch servo case (Neck, 29.5 mm3 against the chassis 44 mm out) and the power supervisor board (156 mm3 against
the chassis 79 mm up, its step coming down -z; every other axis is worse: +-x 169-179 mm3 into the front carrier, +z 1571 mm3
through the lower cells, +-y 4047-10252 mm3). The board needs a two-leg path or room over it in the chassis; not changed here. Screw
steps with an obstruction: 2 in both (the shoulder pitch PA2 x 12, 78.8 mm from the head, closed in later by the neck), Shoulder's.
