# Design kit for the RS05 bodies

The `parallel/rs05` exploration (never merged to main) builds APE0 with RobStride RS05 drums. The servo kit
(`design-kit.md`) still sets the look, the shell recipe, the vocabulary (U / H / I / Y) and the print, sleeve and gap
rules. This file holds what changes for a round aluminium joint actuator: how a link grips it, and where a connector
and the shell become one part. Measurements, not gates; edited in place as patterns are approved or rejected.

## 1. What the RS05 offers a connector

From the maker's STEP (`robot/actuators/interfaces/candidate-parts.json`):

| Face | Holes | What fixes to it |
|---|---|---|
| Output flange (front) | 6 x M4 on dia 24, 3 dowels dia 4 on dia 19 | the driven link |
| Housing ring (front, around the flange) | 8 x M3 on dia 41.5 | the parent link, next to the output |
| Back face | 4 x M3 on dia 38.5 | the parent link, opposite the output |

The case is a 46 x 44 mm aluminium drum, 191 g, 5.5 N m peak torque. There is no rear output. A second support for
the driven link is a steel idler pin pressed into the parent's back cheek, with the driven link's inner arm running on it.
The maker's documents give no rating for axial, radial or tilting load on the output bearing (searched
2026-12-07: RobStride's product-information README lists torque, speed and mass only, and its manual links are dead).
Treat the bearing's moment capacity as unknown until measured.

## 2. FEM of the patterns

`robot/body/rs05/kit/connector_fem.py` -> `robot/body/rs05/kit/connector-fem.json`. Each test piece is one link on
one RS05 in the same frame: axis x, link 60 mm down to a clamped end block, actuator side a rigid load patch on the
bores the pattern uses (an idler pin may turn about the axis). Layers are normal to the plate (printed flat). Mesh 1.2 mm.

Load cases, at the case centre: **stall** 5.5 N m about the axis; **landing** stall plus 160 N along the link (5.45 kg
at 3 g on one leg); **fall_side** 160 N along the axis; **knock_fore** 60 N across the link.

p99 strength ratio (material strength over p99 von Mises) and largest displacement, PAHT-CF / PETG-CF:

| Pattern | Grip | Piece mass, PAHT g | Width outside the case, mm | stall | landing | fall_side | fall_side displacement, mm |
|---|---|---|---|---|---|---|---|
| out_plate | flange, 4 mm plate | 14.7 | 8.5 | 10.4 / 7.0 | 1.8 / 1.2 | 0.97 / 0.65 | 27 / 42 |
| out_plate6 | flange, 6 mm plate | 20.6 | 10.5 | 15.7 / 10.5 | 3.4 / 2.3 | 2.0 / 1.3 | 9.3 / 14.6 |
| out_disc | flange, flush r 26 disc | 19.5 | 8.5 | 10.5 / 7.0 | 1.8 / 1.2 | 1.0 / 0.67 | 31 / 49 |
| out_disc_shell | flush disc + shell side walls | 35.3 * | 8.5 | 16.1 / 10.8 | 2.6 / 1.7 | 3.3 / 2.2 | 3.9 / 6.2 |
| out_u | flange + idler pin (U) | 44.0 ** | 8.5 + 10.5 | 11.3 / 7.6 | 11.0 / 7.4 | 5.3 / 3.6 | 1.3 / 2.1 |
| case_back | back face, 4 mm | 15.0 | 4 | 10.4 / 6.9 | 2.0 / 1.4 | 0.97 / 0.65 | 30 / 47 |
| case_back6 | back face, 6 mm | 22.4 | 6 | 15.5 / 10.4 | 3.8 / 2.6 | 2.0 / 1.3 | 10 / 16 |
| case_ring | housing ring, 4 mm | 10.8 | 4 | 10.5 / 7.0 | 2.0 / 1.4 | 0.95 / 0.64 | 30 / 47 |
| case_back_shell | back face + shell side walls | 31.1 * | 4 | 13.8 / 9.3 | 3.1 / 2.1 | 3.2 / 2.1 | 3.6 / 5.7 |
| case_u | back face + ring (U) | 42.1 ** | 4 + 4 | 21.3 / 14.3 | 19.2 / 12.8 | 7.3 / 4.9 | 0.7 / 1.1 |

\* includes about 16 g of shell wall that the body carries anyway. \** the test piece's straight bar is a 60 mm block;
a real U's bar is an arc and lighter.

What the numbers say:

- **Torque is not the design load.** Every pattern carries the 5.5 N m stall at a strength ratio of 7 or more in
  PETG-CF. Bolt circles, dowels and plate outline can be chosen for fit and look.
- **Load across the plate is.** A one-sided plate takes a side fall and the landing force (which passes the drum
  centre 26 mm beside the plate) as bending out of its plane. That is the only case where any pattern drops below
  a ratio of 2. A 4 mm one-sided plate reaches 0.97 / 0.65 and bends tens of millimetres; 6 mm doubles it.
- **Two-sided is still the strongest** (U: 5.3-7.3 in a side fall, about 1 mm displacement). It costs the second stack
  of 8-10 mm across the joint, which is what made the RS05 arm and leg wide.
- **The shell can be the second side.** A one-sided flush disc joined to the shell's two side walls is a channel. It
  reaches 3.3 / 2.2 in a side fall, 3x the bare plate, at the plate's width. The body carries those walls anyway.
- **Flush disc vs hub-and-plate:** the same strength (the disc adds 4.8 g). Making the plate the round cap is free
  structurally; it is a look and part-count choice.
- **Ring vs back face** for the parent: the same strength one-sided; the ring is 4 g lighter but sits in the same
  plane as the output, so the driven plate must stack outside it (1.5 mm run + plate).

### Flush caps on the leg (ape0-rs05-flush)

`robot/body/rs05/kit/leg_flush_fem.py` -> `robot/body/rs05/kit/leg-flush-fem.json`, on the parts of the flush leg
(`APE0_LEG_FLUSH=1`): each grip held at its far joint (shin: the knee horn bores; thigh: its top 3 mm) and loaded rigidly
on the drum's bores, alone and joined to its shell parts as one body. Hold and load act on the connector's own walls only.
Linear tets cut straight from a 0.5 mm voxel fill; mean load-patch displacement and the p99 von Mises of the connector's
and the shell's cells. PAHT-CF solved; PETG-CF scaled by its whole-body ratios.

| Grip | Mass, PAHT g | Side fall: connector ratio | patch displacement, mm | shell ratio | Landing ratio |
|---|---|---|---|---|---|
| shin on the ankle, alone | 14.2 | 1.85 / 1.24 | 3.9 / 6.1 | - | 2.84 / 1.90 |
| shin joined to its covers | 33.9 | 2.41 / 1.61 | 2.5 / 3.9 | 3.75 / 2.51 | 4.03 / 2.70 |
| thigh on the knee, alone | 24.7 | 3.61 / 2.42 | 2.4 / 3.9 | - | 3.28 / 2.20 |
| thigh joined to its shells | 48.5 | 3.93 / 2.63 | 2.3 / 3.7 | 14.2 / 9.5 | 3.69 / 2.47 |

- The shell is the second side where the grip is weakest: the bare shin plate is the leg's lowest side-fall ratio,
  and joining the covers raises it 30 % and cuts its deflection by a third. The thigh grip is already a deep part;
  its shells add about 9 %.
- Leg outline width at the knee / ankle: today 69.3 / 69.0, RS05 body 80.7 / 84.8, flush 66.1 / 65.7 mm (depth
  +2 / +9 mm over today).
- **Mesh method.** gmsh at h 1.5 mm locks in bending on these 4 mm plates: the bare shin's side-fall ratio was 2.41
  there against 1.97 on voxel tets, its largest displacement 4.1 against 5.7 mm. The table in section 2 used gmsh at
  1.2 mm, so its plate ratios are likely optimistic by a similar margin; the ranking holds. Voxel results still move
  about 20 % in patch displacement between 0.35, 0.5 and 0.7 mm pitch; compare cases at one pitch.
- Two pitfalls met: a cover wall that crosses a bore circle joins the patch unless the patch is limited to the
  connector, and the ankle coupler is two bodies as built (the foot boot's roll sweep cuts its bridge, in the RS05
  body too), so it has no FEM yet.

## 3. Structures between two actuators (the plan, written before the designs; T-sy4b26)

The servo kit's connectors (rendered side by side, 2026-12-08) get their calm look from a few habits: a round hub
concentric with each output, a lobe of material around each sleeve, an arc bar concentric with the axis it turns about,
and, where the link runs between two joints, one lofted tube whose section changes smoothly from the round collar of one
actuator to the clevis of the next (the upper-arm yaw-to-elbow connector). No straight walls meeting at corners, no
stacked blocks.

### What a printed part can hold on to

| Actuator | Terminals (from the maker STEP) | What the part does there |
|---|---|---|
| RS05 output | 6 x M4 on dia 24, 3 dowels | a **hub**: a disc on the flange (driven link) |
| RS05 front ring | 8 x M3 on dia 41.5, in the output's plane | a **collar**: an annulus round the output (parent link) |
| RS05 back face | 4 x M3 on dia 38.5 | a **back disc** (parent link) |
| STS3250 horn / idler | 4 x M3 on dia 14 each, on the two output faces | a **U** on horn and idler (the servo kit) |
| STS3250 case | 4 x M2 on each output face, beside the horn and idler | an **H** cheek on the case faces |

The RS05's round side carries no terminal: the 8 radial holes 3 mm behind the ring are the housing's closing screws
(unthreaded, not in the drawing). So every screwed contact with an RS05 is a disc or annulus normal to its axis, and the
drum's side can be hugged by a skirt but not screwed to. That answers the owner's "attach to the body" for the knee: the
thigh can wrap the drum, while its screws stay on the faces.

Grips on one RS05, each a surface of revolution about the drum's axis:

- **Hub**: the driven link on the output. Radius about 17 (M4 circle 12 + sleeve + wall), clear of the ring screw heads
  (r 18-23.5) by 1 mm. Ring screws under a driven arm are reached by turning the joint.
- **Cup**: the back disc plus a skirt along the drum. The skirt turns the disc from a plate that bends in a side fall into
  a shell (the shell walls tripled the flush cap's side-fall ratio).
- **Collar**: the ring annulus plus a skirt backward along the drum.
- **Socket**: back disc and ring collar joined by a skirt over part of the drum: the RS05's U, two-sided in one part. The
  drum slides in sideways, so the skirt spans at most 180 deg and the ring annulus is a horseshoe open on that side; it
  keeps the 3 ring screws opposite the opening (with the 4 back screws, 7 M3).
- A driven link may also carry a **hood** about the drum's axis (a skirt of revolution 1.5 mm off the case) to stiffen
  its hub without a second terminal.

### What makes a printed connector calm and robust

- **Load path.** Torque is not the design load (section 2); the side fall and the landing force across a plate are. The
  connector turns them from bending of a plate into stress in a section: a cup, a channel, a tube. Depth, not thickness.
- **One continuous body.** A grip at each actuator and one bone between them, the bone's section changing smoothly
  (tapered, lofted) from one grip to the other, blended into the grips with large radii (3-6 mm). Shapes from few
  parameters: discs, round cones, arcs about the axes, and smooth blends between them.
- **Surfaces of revolution next to a moving neighbour** (hub, hood, the arc of a Y about the next joint's axis).
- **Print.** One print direction per part; supports are allowed (owner 2026-11-30) but a part whose screw faces lie in
  one plane can print with them on the bed. Walls at least 2 lines, no slit under 1 mm, no knife edge.
- **Screws.** Every screw on a straight driver path along its axis from outside, or reached by turning the joint;
  sleeves pressed from the head side onto a flat counter face. Each pattern lists each screw's free driver length.
- **Space (owner 2026-12-08: the RS05 is bulky; the body has to fit in nearly the same shell).** An RS05 is 44 mm long
  plus 3 mm of dowels. A grip on a face adds its plate (4 mm) on that side, the output side another 1.5 mm run. So:
  - one plate per face: the case is held on its back face and the output side carries only the driven hub (joint
    44 + 4 + 4.5 = 52.5 mm, the dowels inside the hub). A ring collar beside the output makes the hub stack outside
    it (about +6 mm) or shrink to r 16 inside its bore;
  - **the case side wraps, the output side hubs.** The link that holds the case may hug the drum with a skirt (they do
    not move against each other); the driven link takes the hub and leaves in the sector the case's link leaves free;
  - a skirt costs 2.8 mm radially (0.4 gap + 2.4 wall), no more than the shell's own gap + wall, so where a skirt
    is, it should be the shell's skin (the flush cap P1 grown into a cup);
  - bones run in the gaps between actuators or in a face's own plane, never round the outside.

### Pairs and orientations

| # | Pair | Axes | Where in the RS05 body | Structures to try |
|---|---|---|---|---|
| A | RS05 output to RS05 case | parallel, offset across the axes | knee to ankle (shin) | same-side bone with rolled edges (a channel), one-sided at both drums; bone to an ankle socket; crossing bone (output and back face on opposite sides) |
| B | STS3250 case to RS05 case | perpendicular, offset along the link | hip roll and knee (thigh) | H cheeks on the roll case into a tube that ends in a knee socket; into a knee cup |
| C | RS05 output to STS3250 outputs | perpendicular, offset along the link | hip pitch to roll | Y: hub, stem, fork into a U on horn and idler, the U's bar an arc about the roll axis; saddle over the roll case |
| D | STS3250 output to RS05 case | the horn's axis along the link, the drum across it | shoulder yaw to elbow (upper arm), hip yaw to pitch | loft from a round horn collar to a socket or a cup on the drum |
| E | RS05 output to C047 outputs | perpendicular | ankle to foot roll | as C, on the C047 |
| F | RS05 case to the torso | - | shoulder pitch (the hip-pitch case hangs on the yaw link: D) | cup or socket with a foot to the frame |
| G | RS05 output to STS3250 outputs | perpendicular, offset across the drum's axis | shoulder pitch to roll | as C, the roll axis lateral of the drum face |
| - | RS05 output to RS05 case, perpendicular; RS05 case to RS05 case; RS05 output to RS05 output | - | a body with more RS05 (hip roll, shoulder roll) | not needed by today's RS05 bodies |

Round 1 designs A to D on the two actuators alone at their body spacing; E reuses C's form on the C047. Round 2
(T-qn5xgc) designs F against the torso round the shoulder drum and G, the shoulder's C.

## 4. Patterns

### Round 1 on two actuators (2026-12-08 / 09)

`robot/body/rs05/kit/patterns.py` builds each pattern as one printed part on the two actuators alone at their RS05-body
spacing (`rig.py`: maker STEPs placed as the body has them, terminals from `robot/actuators/interfaces/*-parts.json`;
the C047 foot roll is the ST3215 STEP with its own terminals). The forms are plain parametric pieces (`sdf.py`): flat
plates whose outline is the tangent hull of a few circles, straight tapered bars, walls of revolution about the joint
axes, about 2 mm fillets where they meet (owner 2026-12-08: "simple calm parametric curves", no over-optimised shapes).
Seats and sleeve bores are cut sharp. The roll-case cheeks clear the highest point of the STEP in their footprints and
reach each screw land with a pad (below the print and press table).
Run `patterns.py` as shown in its header to recreate the option renders and `sheet-A.png` through `sheet-G.png`
in `.cache/work/rs05-kit/patterns/`. The builder writes the measurements to `patterns.json`. Maximum sampled intrusion
at the standing STEP mesh vertices is 0.01 mm at the STS3250 case for B1–B3 and 0.00 mm elsewhere. Clearance is
measured separately against the actuator envelopes (a
seated face reads 0; a drum that turns against the part is measured outside its flange; the roll and yaw servos are
swept over their ranges, and the 0.4 mm read on C and E is the static gap round the idler's centre boss, which turns
about its own axis). Every screw has an 80 mm straight driver path along its axis except D's yaw-horn screws (38.5-40
mm to the elbow skirt): there a 2 mm or 2.5 mm L-key's short arm (18-20 mm) reaches each screw and its long arm swings
free through 150-210 deg in D4 (60 deg per stroke turns a hex).

| Option | Pattern | Mass, PAHT-CF / PETG-CF g | Beyond the actuators along the axes, medial / lateral mm | Outside the actuators' hull, max mm | Clearance, mm | Screws |
|---|---|---|---|---|---|---|
| A1 | stadium plate + ankle cup (ankle output medial) | 32.8 / 38.7 | 0.0 / 2.3 | 5.9 | ankle 0; knee 1.46 | 4 M3, 6 M4 |
| A2 | stadium channel: A1 + a rim, rounded shoulders | 42.9 / 50.6 | 0.0 / 3.0 | 6.9 | ankle -0.0; knee 1.46 | 4 M3, 6 M4 |
| A3 | crossing web to a medial ankle cup (ankle output lateral) | 39.6 / 46.7 | 5.0 / 2.0 | 5.0 | ankle 0; knee 1.47 | 4 M3, 6 M4 |
| B1 | cradle cup: medial back disc + top skirt + roll-case cheeks | 22.3 / 26.3 | 4.3 / 0.0 | 5.0 | knee 0; hip roll 0.2 | 4 M2, 4 M3 |
| B2 | cradle socket: B1 + lateral horseshoe collar | 23.8 / 28.0 | 4.3 / 1.0 | 5.0 | knee 0; hip roll 0.2 | 4 M2, 6 M3 |
| B3 | B1 with 6 mm roll-case cheeks | 26.6 / 31.4 | 4.3 / 0.0 | 5.1 | knee 0; hip roll 0.2 | 4 M2, 4 M3 |
| C1 | lateral Y plate: tangent hull of hub and two ears | 11.2 / 13.2 | 0.0 / 4.6 | 7.8 | hip pitch 1.36; hip roll 0.36 | 8 M3, 6 M4 |
| C2 | lateral wishbone: two straight bars from the hub to the ears | 8.6 / 10.2 | 0.0 / 4.6 | 7.7 | hip pitch 1.4; hip roll 0.36 | 8 M3, 6 M4 |
| D1 | fork cup: two legs to a top skirt + lateral back disc | 27.5 / 32.5 | 0.0 / 4.3 | 5.0 | elbow 0; shoulder yaw 3.0 | 8 M3 |
| D2 | fork socket: D1 + medial horseshoe collar | 28.9 / 34.1 | 0.0 / 4.3 | 5.0 | elbow 0; shoulder yaw 3.0 | 11 M3 |
| D3 | single column behind the horn screws + cup | 26.1 / 30.8 | 0.0 / 4.3 | 5.0 | elbow 0; shoulder yaw 3.0 | 8 M3 |
| D4 | twin blades: two flat side-plane plates, collar to skirt | 28.8 / 34.0 | 0.0 / 4.3 | 5.0 | elbow 0; shoulder yaw 3.0 | 8 M3 |
| E1 | medial Y plate (C1's form): tangent hull of hub and two ears | 10.3 / 12.1 | 3.2 / 0.0 | 9.1 | ankle 1.45; foot roll 0.37 | 8 M3, 6 M4 |
| E2 | E1 with deeper arms (ears r 7, arms 5 mm) | 13.0 / 15.4 | 3.3 / 0.0 | 11.6 | ankle 1.46; foot roll 0.36 | 8 M3, 6 M4 |

FEM (owner 2026-12-08: "run simulations and FEM to decide which shapes work the best"): `patterns_fem.py` ->
`patterns-fem.json`. Voxel tets at 0.5 mm straight from each part's distance field (every option meshed alike; a part
in two bodies is reported, not solved quietly). Held on the driving actuator's sleeve bore walls, a rigid load patch on
the driven actuator's sleeve bore walls (a compression-limiting sleeve carries the screw's load by bearing on its bore,
not by clamping the print), loaded at the drum's centre or midway between the servo's horn and idler seats; on C and E
the idler turns free about the roll axis, so the horn carries the roll torque. Cases: stall 5.5 N m about the joint
axis, landing stall + 160 N up, side fall 160 N along x, knock 60 N fore-aft, and for C and E the roll servo's stall
(STS3250 4.9 N m, C047 1.9 N m). p99 strength ratio, Bambu PAHT-CF solved (layers normal to x), PETG-CF estimated by the
strength ratio 59 / 88:

| Option | stall | landing | side fall | knock | roll stall | side-fall displacement, mm | worst, PAHT-CF (PETG-CF est.) |
|---|---|---|---|---|---|---|---|
| A1 | 17.97 | 2.73 | 1.61 | 12.0 | - | 14.5 | fall side 1.61 (1.08) |
| A2 | 29.58 | 6.76 | 3.61 | 24.46 | - | 4.0 | fall side 3.61 (2.42) |
| A3 | 9.2 | 2.43 | 1.4 | 11.64 | - | 19.2 | fall side 1.4 (0.94) |
| B1 | 10.11 | 7.96 | 14.85 | 23.76 | - | 0.4 | landing 7.96 (5.34) |
| B2 | 14.07 | 10.75 | 19.75 | 35.67 | - | 0.2 | landing 10.75 (7.21) |
| B3 | 13.89 | 9.53 | 17.34 | 34.41 | - | 0.3 | landing 9.53 (6.39) |
| C1 | 4.35 | 2.99 | 2.97 | 18.31 | 1.71 | 3.1 | roll stall 1.71 (1.15) |
| C2 | 2.08 | 1.41 | 1.21 | 6.92 | 0.84 | 7.8 | roll stall 0.84 (0.56) |
| D1 | 5.67 | 4.93 | 1.76 | 7.23 | - | 9.0 | fall side 1.76 (1.18) |
| D2 | 7.49 | 7.04 | 1.78 | 7.84 | - | 8.8 | fall side 1.78 (1.19) |
| D3 | 2.29 | 2.11 | 1.26 | 3.55 | - | 15.5 | fall side 1.26 (0.84) |
| D4 | 6.26 | 6.02 | 2.81 | 7.83 | - | 4.7 | fall side 2.81 (1.88) |
| E1 | 3.75 | 2.57 | 2.69 | 15.78 | 3.9 | 3.6 | landing 2.57 (1.72) |
| E2 | 6.9 | 4.53 | 3.39 | 21.16 | 6.74 | 2.4 | fall side 3.39 (2.27) |

What decided it (owner approved A2, B1, C1 and D4 as renders, 2026-12-09: "The options all make sense ... The rest is
good and approved"; E1 the same day):

- **A shin: A2 stadium channel, approved.** A one-sided plate (A1, A3) bends 14-19 mm in a side fall (ratio
  1.61 / 1.4, about 1 in PETG-CF). The rim that turns the plate into a channel takes it to 3.61 and
  4.0 mm for 10 g and 0.7 mm of width; A3's web through the gap does not help, the load still crosses the
  one-sided knee plate. The owner asked to round down the corners that stood out beside the knee hub like wings:
  rounding the stadium's top corners with a 12 mm blend kept the strength. Letting the rim fade into the narrow knee
  end instead removed them but dropped the side fall to 2.10 (8.3 mm, the earlier patch setup): the rim beside the knee
  carries the load up to the hub.
- **B thigh: B1 cradle cup, approved.** All three hold every case at 7.96 or more. B2's collar on the knee ring
  would push the shin hub out (about +6 mm) or shrink it, against the space rule; B3's 6 mm cheeks add 4 g for no need.
  The 4 M2 terminals on the roll case are the joint's narrowest point (B1's peak stress sits at the front cheek's bore).
- **C hip Y: C1 lateral Y plate, approved.** The wishbone's round bars fail the roll stall (0.84); the plate holds
  1.71 (its roll stall, the horn carrying it alone) at 11.2 g in the same slab and width.
- **D upper arm: D4 twin blades, approved (added after the FEM of D1-D3).** Round legs and a column bend sideways in a
  side fall (ratio 1.26-1.78, 8.8-15.5 mm). Two flat blades deep along x, in front of and behind the horn
  screws, take it to 2.81 and 4.7 mm at about the same mass; the D2 collar adds nothing in a side fall.
- **E ankle to foot roll: E1, the approved C1 form on the C047 turned 180 deg, approved (owner 2026-12-09).** The
  ankle output is medial in the A2 layout, so the Y plate lies in the hub's medial slab (x 25.5-29.5). With the C047
  as the RS05 body has it (output lateral, x 67) the arms ran 40 mm under the drum and bent in a landing (1.57, 9.3 mm,
  the earlier setup). The owner turned the C047 180 deg about the vertical through its case's centre: the case fills
  the same space, its output moves to x 42 beside the ankle's output, and the arms shrink to about 15 mm. E1 then
  holds every case at 2.57 or more for 10.3 g; deeper arms (E2) add 0.82 at the worst case for 2.7 g.
  This moves the ankle-roll axis 25 mm medially in the body.
- **F drum to torso** was deferred to round 2 (owner 2026-12-09, "Study F first"), below. The hip yaw to hip pitch
  link shares pair D's terminals and orientation. D4 is the starting pattern for fitting that link at hip spacing
  during the body rebuild. The D4 measurements above are from the upper-arm rig.
- **Rejected:** A1, A3 (one-sided plate, side fall), B2 (collar on the output side costs the hub's width), B3 (thicker
  cheeks not needed), C2 (round bars, roll stall), D1, D2, D3 (round legs, side fall), E2 (little gain once the C047 is
  turned).
- The approved cups hold the drums by their back faces and leave the output side to the hub (section 3). The approved
  patterns extend 5.0-9.1 mm outside the actuators' hull. At the C and E plates the ears and arms account for the
  7.8 and 9.1 mm extensions.
- The six M4 sleeves at each RS05 output are drawn at Ø5.5 × Ø4.1 × 4.5 mm for the pattern study. The shop list
  (`shop_sleeves.json`) has no M4 sleeve. Sourcing the output stack belongs to the body rebuild (T-rkrjfg).
- The first FEM pass (before the T-sy4b26 Codex review) also loaded facets at the sleeve ends and locked the idler, and
  its B parts carried a back cheek that no longer reached the skirt once seated on the lugs; the tables above are the
  corrected rerun, and the ranking of every pair is unchanged.

Print and press of the approved patterns (`patterns.json` `print`, `press`). Build direction: the one of +-x, +-y, +-z
that leaves the least down-facing area steeper than PAHT-CF's 70 deg overhang limit off the bed (supports are allowed,
owner 2026-11-30). Each sleeve is pressed before assembly from its head face with the 4.5-5 mm flat heated tip, the
seat face on a flat anvil: the tip's free straight path along the axis (up to 40 mm) and the largest anvil radius that
meets no part material within 15 mm on the counter side (3-8 mm tried):

| Pattern | Build up | Support area, mm2 (best / worst direction) | Sleeves | Press path, mm (min) | Anvil radius, mm (min) |
|---|---|---|---|---|---|
| A2 | -z | 955 / 4485 | 10 | 40.0 | 4.0 |
| B1 | -z | 764 / 2004 | 8 | 40.0 | 3.5 |
| C1 | +z | 143 / 1288 | 14 | 40.0 | 8.0 |
| D4 | +z | 1092 / 2930 | 8 | 40.0 | 4.0 |
| E1 | +z | 140 / 1317 | 14 | 40.0 | 8.0 |

The smallest clear anvil radius among the approved patterns is 3.5 mm (B1's idler-side pads, a 2 mm land round the 3.0 mm sleeve). The B2 and D2 collars have two and three
sleeve positions, respectively, where the skirt obstructs a 3 mm radius anvil. The FEM uses a common x layer normal.
The body rebuild's design checks use the print direction per part.

The roll case's lower M2 terminals sit on lands 0.2 mm proud of the tabulated openings, and the idler face carries lugs
1.9 mm above those lands (from r 3.5-4 mm round each hole). The B cheeks clear the lugs, so under each screw a printed
pad (r 3.0 mm, the land is flat to r 3.5) reaches down to the land, and the steel sleeve runs from the land to the
head in one shop length (M2 3.0 x 2.1: 4.5 mm on the horn side, 5.0 mm on the idler side, the cheek grown to it): the
screw's preload goes through steel into the case. B1 then reads 7.96 at its worst (landing).

### Round 2 on the shoulder (2026-12-09, T-qn5xgc)

The shoulder-pitch drum (axis x through y 9, z 364; back face x 31.5, output x 75.5) sits 0.5 mm over the dorsal
cells, 3 mm under the chest shell and 2.6 mm behind the power supervisor board; the clear cut for it left the chassis
nothing to screw it to (the old servo's four mount sleeves are inside the drum). The free room is medial: 18 mm between
the drum's back face and the chassis tower beside the neck (lateral face x 13.4), over the battery tray. `rig.py`
places the drum clocked 8 deg so its four back-face screws sit on the diagonals, the roll servo as the body has it
(turned 20 deg about y, fitted to the placed mesh), and the torso as obstacles (`Torso`: chassis and sleeves/inserts,
neck-root cradle, front carrier, power supervisor board and chest shells as meshes, cells and neck-yaw servo as boxes).

- **F's terminals.** For F1–F4, attach the grip to the drum's back face on the bench, then screw it down onto the tray
  from above before the chest shells. The M3 heat-set inserts sit in new chassis bosses at z 347.5, 7 mm above the
  cells. The old mount pad is trimmed to x 27.3 and flattened at z 347.5.
- **G** is C turned. The roll axis runs along y at x 106, z 372, 30.5 mm lateral of the drum face. The hub seats on
  the flange and the horn and idler arms join the plate in its lateral slab (x 77–81). The six M4 hub screws have
  80 mm of sampled driver path with the roll servo off and 9–17 mm with it in place.

| Option | Pattern | Mass, PAHT-CF / PETG-CF g | Beyond the actuator bounds along x, medial / lateral mm | Clearance, mm | Screws |
|---|---|---|---|---|---|
| F1 | back bridge: back disc + foot on the chassis tray + central web | 9.5 / 11.2 | 18.7 / 0.0 | cells 1.0, neck yaw 3.3, chest shells 0.4 | 4 M3 + 2 M3 inserts |
| F2 | cradle: F1 + back-top skirt + front-ring collar | 15.7 / 18.5 | 18.7 / 1.0 | 2.0 into the back chest shell, 1.2 into chassis hardware | 5 M3 + 2 M3 inserts |
| F3 | back cup: F1 + back-top skirt over the medial half | 12.0 / 14.2 | 18.7 / 0.0 | cells 1.0, chest shells 0.35, 1.2 into chassis hardware | 4 M3 + 2 M3 inserts |
| F4 | F1 on four chassis inserts (second pair at x 24) | 9.4 / 11.0 | 18.7 / 0.0 | cells 1.0, neck yaw 3.3, chest shells 0.4 | 4 M3 + 4 M3 inserts |
| F5 | F4's grip printed as part of the chassis | 9.7 / 11.4 (in the chassis) | 18.7 / 0.0 | cells 1.0, neck yaw 3.3, chest shells 0.4 | 4 M3 |
| G1 | Y plate in the hub's slab (C1's form) | 9.4 / 11.0 | 0.0 / 0.0 | drum 1.40, roll servo 0.36 (swept -12.5..95 deg) | 6 M4, 8 M3 |
| G2 | wishbone: two straight bars hub to ears (C2's form) | 8.6 / 10.2 | 0.0 / 0.0 | drum 1.42, roll servo 0.38 (same sweep) | 6 M4, 8 M3 |

F's width is measured from the drum alone. Its medial 18.7 mm occupies the space between the drum and the tower.
G's width is measured from the combined drum and roll-servo bounds. On the right-hand rig the F5 grip clears the
power supervisor board by 7.32 mm and the front carrier by 0.63 mm. FEM uses the round 1 loads. F1–F4 are held on
the insert bores and loaded through the case bores at the drum centre. F5 is held on its tray footprint. G follows
C with the idler free about the roll axis and 4.9 N m roll stall torque.

| Option | stall | landing | side fall | knock | roll stall | landing displacement, mm | worst, PAHT-CF (PETG-CF est.) |
|---|---|---|---|---|---|---|---|
| F1 | 2.94 | 1.91 | 5.58 | 12.22 | - | 1.9 | landing 1.91 (1.28) |
| F2 | 3.23 | 2.23 | 6.51 | 13.61 | - | 3.2 | landing 2.23 (1.5) |
| F3 | 3.07 | 2.04 | 6.0 | 12.81 | - | 2.4 | landing 2.04 (1.37) |
| F4 | 4.84 | 3.87 | 9.54 | 17.84 | - | 0.6 | landing 3.87 (2.59) |
| F5 | 11.54 | 5.95 | 11.07 | 28.69 | - | 0.4 | landing 5.95 (3.99) |
| G1 | 2.25 | 2.28 | 10.23 | 11.42 | 2.21 | 1.9 | roll stall 2.21 (1.48) |
| G2 | 2.0 | 2.02 | 8.2 | 10.55 | 1.97 | 2.2 | roll stall 1.97 (1.32) |

- **F4, the FEM's pick among the separate brackets.** In F1-F3 the peak sits at the two insert bores (35 mm from the drum centre): skirt
  and collar add 0.1-0.3 for 2.5-6 g. A second pair of inserts 6 mm lateral doubles the worst case (3.87) and cuts the
  landing deflection from 1.9 to 0.6 mm at the same mass. F2 also runs 2.0 mm into the back chest shell where it curves
  in beside the drum (the shell would grow about 5 mm there), pushes G 4 mm outward past its collar, and one collar
  sleeve has no clear anvil.
- **F5: the grip is the chassis, approved (owner 2026-12-09; on F4: "F4 shouldn't exist that should directly mount
  to the core piece").** F4's disc, web and foot printed as part of the chassis, one part and four inserts fewer.
  The FEM fixes 1,038 nodes on 235 mm² of tray footprint at 0.5 mm voxel pitch. F5's lowest p99 strength ratio is
  5.95 in landing (PETG-CF estimate 3.99), with 0.419 mm maximum displacement. F4 on four inserts reached 3.87 and
  0.598 mm in the same load case.
- **F5 assembly.** Drive the drum's back screws from between the shoulders before fitting the neck-root cradle.
  Three have 57.5 mm of straight path for a 4 mm driver. The right tower spans 121° of the back-screw circle, so it
  covers at least one of the screws spaced at 90° at any clocking. At the kit's 8° clocking, the affected screw is
  the low rear one. Its path rises from 12.0 mm to 40.5 mm with a 5 mm tower bore at (y 22.6, z 350.4), 7.8 mm
  from the cradle's sleeves. Remove the cradle first when servicing a shoulder drum.
- **Left shoulder and neck anchor.** Where the right side has the tower, the chassis's left side
  has the neck-root cradle's anchor pad (y 17–25, top z 351.5, heat-set inserts along y). The assembly's
  `neck_anchor_M3x8_0` touches the left drum envelope (0.0 mm). With the grip mirrored onto the existing left
  chassis, the low rear screw has 6.5 mm of straight driver path with either tower-bore variant. A 1° screen over
  one 90° repeat used the projected pad bounds (y 17–25, z 341–351.5) and the nominal foot bounds (y −1.1–19.1,
  z 347.5–351.5). The best sampled angle left 2.75 mm between its tightest screw axis and those bounds, for an
  M3 button head of radius 2.85 mm. All five F options share that
  foot. The rebuild moves the left cradle attachment onto a mirrored tower, with the cradle fastened along x and a
  driver bore for the drum.
- **G: G1 is the FEM's pick**, the plate over the round bars as in C (roll stall 2.21 against 1.97). **Approved by the
  owner 2026-12-09** ("G1 makes sense"). The roll sweep includes 95 deg. On the moving STEP case, the tightest
  sampled clearance is about 0.40 mm at the idler boss.
- **Rejected:** F1-F3 (two inserts carry the arm, skirt and collar add little; F2 also into the chest shell), F4 (a
  separate bracket the chassis can be: owner), G2 (round bars, roll stall).
- **Print and press.** The isolated F5 grip has 132 mm² of estimated support at +y and 163 mm² at +z. Its four
  sleeve seats show 40 mm of press path and 8 mm of anvil clearance radius. F4 at +z has 124 mm² of support and
  3.0 mm of anvil clearance at the x 24 screws. G1 at +z has 187 mm² of support, 40 mm of press path and 8 mm of
  anvil clearance.
- **F5 in the body rebuild.** Co-print the disc, web and foot on both tray footprints at z 347.5. Trim the old pad
  to x 27.3 on the right and mirror that trim on the left. Remove the old posts and sleeves and clear the deck
  under each drum, where the case overlaps it by 0.6 mm. Restore the chassis load path to the chest shell's front
  mount boss (x 41–54, z 371–384 on the right), which the drum cut disconnects. Clock the drums as in the rig and
  put a 5 mm driver bore through each tower on the low rear screw axis. Recheck both driver paths with the moved
  left anchor and final hardware. Check print orientation and press access on the complete chassis, and press the
  four Ø4.5 × Ø3.1 × 4 mm M3 sleeves per grip before installing the drums. Install both drums before the neck-root cradle.
- **G1 in the body rebuild.** Confirm a catalogue M4 sleeve and fit the six hub seats to it. The study uses
  Ø5.5 × Ø4.1 × 4.5 mm and the shop list has no M4 entry. Fit the eight M3 horn and idler sleeves to the measured
  4 mm stack, fit the hub before the roll servo, and check the assembled shoulder through pitch and roll with the
  rebuilt torso and shells in place.

### Round 3 in the body rebuild (2026-12-09, T-rkrjfg)

Two links of the RS05 body had no approved pattern: the hip yaw to hip pitch link (pair D's terminals at hip spacing,
D4 named as its starting pattern) and the forearm on the elbow output (the RS05 elbow that D4 grips). Both are kit
pairs now (`patterns.py` pair_H, pair_I), measured and FEM-ranked as the others (round 1 loads; H held on the yaw horn
bores and loaded on the drum's back-face bores; I held on the elbow output bores and loaded through its bonded seam to
the kept forearm column at z 196). H turns with hip yaw under the pelvis: it stays under the torso's floor seen from
the yaw link (`rig.yaw_floor`, every angle, smoothed: the battery cradle, the pelvis shells' floor, z 255 at 20 mm from
the yaw axis down to 248 at 45 mm, open inside 20 mm, and the spine chassis's yaw-servo mount, z 266 from 12.3 mm) less
1.5 mm, and medial of the hip drum's face (x 66). So on the horn it is a hub of radius 12 and 11 mm deep (the old
connector's hub was as narrow), flaring below the chassis into the blades over the drum.

| Option | Pattern | Mass, PAHT-CF / PETG-CF g | Beyond the actuators along x, medial / lateral mm | Clearance, mm | Shortest driver path, mm | stall | landing | side fall | knock | side-fall displacement, mm |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | D4 twin blades at the hip: horn hub r 12 x 11 flaring to r 18, blades at y -13..-9 / 13..17 onto a top skirt + medial back disc | 27.4 / 32.3 | 4.3 / 0.0 | yaw case 3.0 over +-40 deg | 13.5 with the drum in place, 80 before it | 5.93 | 5.01 | 10.63 | 16.64 | 0.7 |
| H2 | H1 + a medial web across the blades (x 41-45) | 27.5 / 32.5 | 4.3 / 0.0 | yaw case 3.0 | 13.5 / 80 | 6.16 | 5.15 | 10.67 | 17.00 | 0.7 |
| I1 | channel: plate in the hub's medial slab, its outline below the elbow axis turned laterally as a 2.5 mm rim into the column | 12.6 / 14.9 | 3.3 / 0.0 | elbow case 1.46 | 80 | 9.49 | 2.66 | 3.27 | 13.99 | 1.9 |
| I2 | L: the same plate and a flat 4 mm floor under the drum (the earlier builder's form) | 12.1 / 14.3 | 3.3 / 0.0 | elbow case 1.46 | 80 | 7.05 | 2.26 | 2.84 | 10.86 | 2.3 |

- **H2, the FEM's pick, by a small margin.** With the solid hub both carry the leg through the hub: worst case 5.15
  (landing) against H1's 5.01 for 0.1 g; the web is mostly cut away under the floor. Two earlier passes ranked them the
  same way (under the battery cradle alone: 4.87 against 3.76; with the pelvis floor and a 15 mm collar: 4.30 against
  3.68), until the body check found that collar in the chassis's yaw-servo mount (500 mm3 at standing). Fit the part to
  the yaw horn before the hip drum: the horn screws then have 80 mm of straight path (13.5 mm with the drum in place).
- **B1 and A2 together in the body.** The body check put the shin's A2 rim (x 62-79.5) into B1's skirt over the knee
  drum at knee 95 deg (150 mm3). B1's skirt now ends at x 60.5 (it ran to 73.5): worst case 7.44 (landing) against 7.96,
  19.7 g against 22.3. The next run found the rim's back part under B1's lateral idler-side M2 pad from knee 30 deg (82
  mm3 at 57 deg); A2 now gives way to B1 swept over the knee range (`swept_relief`): 41.8 g, worst case side fall 3.21
  (PETG-CF est. 2.15, 5.1 mm) against 3.61 (4.0 mm); landing 5.78 against 6.76. I1's rim corner gives way to D4's front blade at elbow 95 deg in the body (a 0.5 cm3 cut by D4's sweep).
- **Horn rocker screw.** Every grip on an STS3250 or C047 horn (C1, D4, E1, G1, H) now has a 6.7 mm hole over the
  horn's central rocker screw, whose head sat inside D4 and G1 in the body check (42 mm3). FEM after the hole: C1 1.70,
  D4 2.80, E1 2.55, G1 2.20 (0.01-0.02 below the tables above), H2 5.15 and H1 5.01.
- **I1, the FEM's pick.** The rim turns the plate into a channel under the drum (landing 2.66 against 2.26, side fall
  3.27 against 2.84) at 0.5 g more. The weakest case is the landing, as a fall onto the hands.
- **M4 output sleeve (both rounds' open item).** A shop sells it: 304 A2, 4.1 x 6 x 4.5 mm (eBay.de 358802415154, the
  seller of the M2 sleeves, read from the live page 2026-12-09; `shop_sleeves.json`). Nothing narrower than OD 6 with a
  4.1-4.2 bore was found. Every kit part's M4 seats are cut for it now (radius 3.0); the FEM rows above and of rounds 1
  and 2 were solved with the 5.5 mm seats.

### P1 Flush cap (shell-connector merge)

Where a link's grip on the RS05 meets the shell surface, the grip is the shell. The flange plate (driven side) or the
back-face cheek (parent side) is a flat disc flush with the shell skin, the hinge seam's round disc of the servo kit
(the arm elbow disc `R_d`, the thigh's knee round cap). It is joined along its rim to the link's shell walls, so the
shell and the plate make a channel. References: the slim RS05 elbow (`APE0_ELBOW_SLIM=1`, back-face cheek lateral and
output plate medial, both flush, margin 0); main's knee round cap (`thigh_shell.py` `cap_mount`).

- Use it where the joint is in the silhouette and width matters (elbow, knee, ankle).
- The joined shell walls must reach the plate rim in one piece, at least 2.1 mm, and run past the drum to where the
  link's load leaves.
- Width per side: plate 4 mm (+1.5 mm run on the output side). Measured slim elbow: today's arm width, +17.1 mm depth;
  flush knee and ankle: 3 mm under today's leg width, +2 / +9 mm depth (ape0-rs05-flush).
- Screws under the cap go in before the shell part that covers them (the front shin cover over 2 of the 6 knee horn
  screws).

### P2 Two-sided U

Parent: back cheek + housing-ring cheek, joined by an arc bar around the case. Driven: flange plate + inner arm on the
idler pin, joined around the case. Use it where width is free and the load across the plate is high (hip pitch inside
the pelvis, shoulder pitch inside the chest).

### Avoid

- A bare one-sided plate that is not part of a channel (a ratio under 1 in a side fall in both materials).
- Dowels as the only torque path into a print: the 3 dowels stand 3 mm proud, so each carries about 190 N at stall
  on 12 mm2 of printed bore. The 6 x M4 with sleeves carry it at about 76 N each.

### Screened: the elbow RS05 turned along the upper arm with a bevel pair (2026-12-11, T-x4drek)

Owner idea: turn the elbow drum 90 deg (axis down the upper arm) and bring the motion back onto the elbow axis with a
gear stage. A 1:1 bevel pair turns the axis. Paper screen on the RS05 body's manifest before any CAD
(`robot/body/rs05/kit/elbow_bevel_screen.py` at commit `2e32c087e`):

- Gear: the smallest stock steel pair rated over the RS05's 5.5 N m peak is Maedler 38551100 (spiral 1:1, m1, 20/20,
  outside dia 31.4, hub dia 25, bore 8 H7 plain, mounting distance 26 mm, 6.3 N m admissible to DIN 3991 at 10,000 h,
  112 g per pair, 55 EUR in the original screen). Lighter or smaller shortlisted pairs are rated 2.2-2.5 N m. KHK MMSB1.5-20
  has a similar outside diameter (31.9 mm) and 0.05-0.15 mm catalog backlash. At its 15 mm pitch radius that is about
  0.0033-0.010 rad, or 7-20% of the 0.05 rad arm-tracking reference. The Mädler pair's backlash is unmeasured.
  [Mädler shop listing](https://maedler.ch/product/1643/1619/273/2511/kegelradsaetze-aus-stahl-spiralverzahnt-uebersetzung-11),
  [Mädler rating assumptions](https://smarthost.maedler.de/datenblaetter/kegelraeder_EN.pdf#page=3),
  [KHK catalog](https://catalog.khkgears.us/item/miter-gears/spiral-miter-gears-mmsa-mmsb/mmsb1-5-20l).
- Stack: gear 26 + adapter 4 + RS05 44 + plate 4 = 78 mm from the elbow axis to the shoulder-yaw horn, against 66.6 mm
  of room. The elbow drops 11-14 mm (upper arm 144 -> about 157 mm) or the gear needs custom machining.
- Arm mass +152 g (gears 112, adapter and shaft with bearings about 40), 0.321 -> 0.473 kg of the parts with a declared
  mass. Inertia about the shoulder: pitch x1.21-1.25, roll x1.23-1.27 with the elbow lowered (x1.04 / x1.07 if it fit
  without): the steel at the elbow outweighs moving the drum up.
- Elbow outline (estimate from the gear and drum sizes): width about today's 67 mm (the gear's 26 mm mounting distance
  and the shaft bearings on one side, the pinion on the other), depth about 49 against 59; the upper arm round the drum
  about 58-60 mm.

### Selected: the turned elbow, a round housing with the forearm turning in its middle (2026-12-14, T-x4drek)

The RS05 body's elbow (`robot/body/rs05/rs05_body.py`, study `ape0-rs05-body`; parameters in `kit/rig.py` `BEVEL` and
`GEARBOX`), locked in for the RS05 branch by the owner on 2026-12-16; the earlier elbow (the drum on the elbow axis, D4
and I1) is in Git history. The turn is there to slim the elbow (owner 2026-12-14). The first closed gearbox (box, lid and a
U round it, 2026-12-13) made it 74.9 mm wide. A compact box with the forearm as one lateral plate matched main's width but
was rejected the same day ("Why is this rectangular", "Why so far outside", "a round housing that moves a rotating piece
in the middle"):

- Gear stage: Maedler 38551100 with both soft hubs turned off; the gears take x 118.8-152.1 along the elbow axis. Stack
  73.6 mm against 66.6 (J 8 mm), putting the elbow 7 mm lower. The stock pair's 6.3 N m catalog rating is 0.8 N m above the RS05's
  5.5 N m peak under the catalog assumptions. Torque capacity after hub removal and drilling is unverified. The pinion
  sits on a 4 mm 7075 adapter: the adapter's 6 M4 go into the RS05 output first, then the pinion goes on the adapter's
  pilot with 4 x M2x12 from its toe face (heads turning within r 7.75, 0.95 mm inside the gear's toe face). Screws into
  the pinion's back face from the motor side would leave the M4 heads under it (Codex review 2026-12-17).
- L4 housing: a knuckle round the elbow axis (r 19.7, 2.5 mm wall, x 113-157.6) under a round hood on the RS05 front ring
  (r 24: the ring screws' sleeves reach r 23). The 688 sits in its medial end, the 6704 in its lateral end; between them
  the bottom front is open (the slot, cut from the rotor's sweep).
- K3 rotor: the forearm's own hub turns in the housing's middle under the pinion (x 122-143.2). It is cleared of the
  pinion's sweep over the elbow's range, which leaves it full only from 230 to 40 deg round the axis, so its three M3
  inserts sit at 250, 310 and 10 deg. Screws come from the housing's lateral face through a 7075 spigot (in the 6704) and
  the gear. A pilot on the spigot and a 1 mm boss on K3 centre the gear; an 8 mm pin pressed into K3 runs in the 688. K3 goes
  in through the slot without the pin, which is pressed in last through an 8.5 mm hole in the housing's medial end (with
  the pin in, K3 would need 5.5 mm of travel along the axis where the slot gives 1.5). From the side only the housing
  and the spigot's end show. K3 ends 0.5 mm above the hand servo; a block over the servo bridges it to the kept wrist
  mount's two cheeks (body check 2026-12-17: K3 had run into the servo's case and had not touched the cheeks).
- Assembly inside the housing: the 688 and the 6704 through the hood's top, the gear down 14 mm medial of its seat and
  out along the axis, K3 up through the slot 1.5 mm medial and onto the gear's 1 mm boss, the spigot and its screws from
  the side, the pin last through the medial end. `kit/elbow_bevel_screen.py paths` walks the gear's and K3's moves (0 mm3
  shared at every step).
- The motor hangs by its top only, inside the drum's outline, from two printed parts (T-t7vj2v): J3 on the yaw horn (its
  4 screws seated at its bottom, from below, after the horn's centre screw) and J2 on the drum's back face (2 back screws
  from above). J2 with the drum comes in from the side and slides onto J3's horseshoe flange (4 mm, round its lateral end);
  the third back screw, beside the servo (60 mm of free driver path), goes through J2 and the flange and locks it. A
  one-plate J1 could not be screwed together in any order. Printed J3 went from 0.75 (2.2 mm flanges, a tab, pockets through
  its stem) to 3.00 with the horseshoe, deep screw seats on set sleeves and the elbow 3 mm lower for the flanges (owner
  2026-12-19: printed). Its screws and sleeves are from the hardware set (J3 M3x10 / M3x12 on 6 / 8 mm sleeves; J2 M3x12 / M3x16,
  5.6 mm of thread in the RS05's back holes).
- Kit FEM, worst p99 strength ratio PAHT-CF: J2 3.21, J3 3.00, K3 14.3 (4.73 as built with its bridge, loaded at the hand servo) (landing, 0.05 mm; the rotor above its seam), L4 16.7; D4 2.80, I1 2.66 (2.28 mm).
- Against the branch's source body with the STS3250 elbow (`kit/elbow-bevel.json`, labelled `main body` there):

  | | STS3250 elbow | Turned elbow |
  |---|---|---|
  | At the elbow axis | 54.9 x 39.3 | 52.7 x 39.4 |
  | Maxima of five sections within 23 mm | 54.9 x 48.7 | 54.0 x 50.5 |
  | Upper arm through the drum | 52.8 x 52.6 | 54.7 x 54.4 |

  With the same five sections, the earlier RS05 elbow measured 66.5 x 59.2 mm. Declared right-arm mass was 385 g
  versus 472 g in the turned-elbow build. Point-mass inertia ratios were 1.028 about shoulder pitch and 1.035 about roll
  (the earlier comparison is in `kit/elbow-bevel.json` at commit `2a4c4c7a8`).
- Open: lathe work on both gears and backlash. The hood keeps the
  elbow deeper than main's above the axis (44.9 against 36.4 mm at 12 mm).

## 5. Open questions

- Support removal is not measured (only the support area), and the FEM assumes layers normal to x rather than each
  part's build direction; both come with the body rebuild's design checks.
- The RS05 output bearing's moment rating (a one-sided driven link puts the whole side-fall moment through it).
- The test pieces clamp the link end. In the body the next joint and its connector set that boundary, so check
  candidates with the body FEM once the RS05 parts carry sleeve companions and FEM setups.
