# Design kit: shells and connectors

The look and build rules for APE0's printed parts. They come from what the owner approved and rejected (quotes and
decision IDs below). Read this before you design or redesign a shell or a connector. Start from a reference builder.
Do not ask the owner to explain the aesthetics again. If a part departs from the kit, say so next to its renders and
give the measured reason. The kit grows: when the owner approves or rejects a new pattern, add it here, edited in
place (owner, 2026-11-24).

Like everything else here, the numbers are reference values, not gates (`evaluation-principles.md`). A design is
shown with its measurements and renders, and the owner judges the look.

## 1. Shared principles

- **Few parameters, simple analytic functions.** Owner 2026-11-19: "simple smooth parametric courses, the less
  parameters the better". 2026-11-22: "Make use of gently and simple parametric functions to define the shape".
  Shape parameters are named code constants with a comment, set by a rule (joint centre, axis, neighbour) or by a
  small fit. They are never free-form edits.
- **Design about the joint axes.** Every surface that sits next to a moving neighbour is a surface of revolution
  about that joint's axis: an arc bar, a seam, a cut-in or a dish. Then the gap stays constant through the motion and
  nothing has to follow a swept volume.
- **Sleek ape silhouette.** Parts stay inside the limb and torso outline. Owner 2026-11-16 (D-09): "anything that
  creates an outward bulbous design you can directly disregard ... a sleek body".
- **Not sheet metal, not organic.** No bent-plate look. No visible topology-optimisation webs on the selected body.
  Topology optimisation may show where the load goes, but the part that ships is a plain U / H / I / Y (section 3).
- **Render before judging.** Show the owner camera (front + outside, 49 deg above), front, side and top, at standing
  and at the range ends, together with the measurements. Look trade-offs go to the owner as renders.

## 2. Shells

**References:** the arm shell, `robot/body/arm/arm_shell.py` (owner-approved 2026-11-24, M-eb6cxz, candidate
arm-shell-3), which is the template. Also the thigh shell (`robot/body/leg/thigh_shell.py`) and the shoulder shells
(`robot/body/arm/shoulder_shells.py`).

### The look

Owner 2026-11-23: "an aesthetic design of simple continuous and calm curves ... think of the entire arm as one
continuous design".

- **Calm and continuous.** No kinks, no steps, no local bumps. Curvature changes slowly along the limb.
- **Looks closed.** From the normal viewpoints the mechanism is not visible, apart from the few parts the design
  shows on purpose (the hip's yellow pitch-to-roll connector, D-12). Openings are small, simple, and only where a
  moving part has to pass.
- **One body, not a kit of covers.** No loose plates, pods, bolted-on covers or dark-gap layering copied from current
  humanoids (D-05). Neighbouring shells continue each other's outline: the thigh's lower section runs into the shin
  covers' top outline, and the forearm end is as wide as the hand's top.
- **Round, soft sections.** Superellipse sections lean toward round (exponent about 2.4). Hoods and caps are domes.
- **Do not follow the mechanism closely.** Owner 2026-11-22: the shell "follows the sweep of the motors to closely".
  The shell holds the parts with a margin, and the margin varies smoothly.

### How to build one (the arm-shell recipe)

1. **One master surface per limb, or per region,** made as a sweep of planar sections along a spine:
   - **Stations:** a few planar stations (the arm has 9). Each has a centre, a tilt, four half-widths (out, in,
     front, back) and one exponent n.
   - **Centres and tilts:** set by rule, from the joint centres and axes.
   - **Splines:** every station column is one natural cubic spline over the chord length of the centres (C2).
   - **Section:** a superellipse, |u/a|^n + |v/b|^n = 1.
   - **Cap:** g(q) = (1 - h^q)^(1/q) shrinks the section to a dome.
   - **Wall:** constant, offset inward along the surface normal (arm 0.9 mm, thigh 2.1 mm).
2. **Requirements as point sets with a radial need.** These are the only inputs the fit sees:

   | Kind | Need |
   |---|---|
   | static parts of the shell's own link | WALL + any optional fit allowance |
   | parts turning inside it, swept over the declared range | RUN_CLEAR (1.5-2 mm, owner) + WALL |
   | screw heads in their wells | 0.3 mm |
   | parts that must stay outside (EXCLUDE sets, e.g. the torso beside the arm) | RUN_CLEAR |

   Look targets may be requirements too, such as the forearm end held as wide as the hand.
   A static part needs no 1.5 mm gap to the shell, only no contact outside intended mating faces (owner,
   2026-12-13). The 1.5-2 mm is for parts that move against the shell.
3. **Fit the half-widths and exponents.** Minimise section area + smoothness (integrated squared second derivative
   of each half-width) + a pull of n toward 2.4, with every requirement point inside with its need. Arm settings:
   `FIT` (n 2.2-3.4 off the hood). Centres, tilts and seam circles stay fixed by rule.
4. **Cut the master into parts at analytic seams,** after it is made:
   - **Rotating joint, axis along the limb (shoulder yaw):** a plane normal to the axis. Around it the master is a
     circle about the axis (two stations, n = 2). The lower part carries a thin lip up inside the upper one.
   - **Hinge (elbow):** sectors bounded by planes through the axis, plus a cylinder about it, so each part turns
     inside the other. The sector angles = range + margin.
   - **Static split (forearm front / back):** a plane with a 0.3 mm gap.
5. **Free edges** that a moving neighbour passes (the thigh top) are low, calm periodic curves: 3 Fourier harmonics,
   peaks and dips capped about the mean (4.5 mm), slope 0.35 or less, below the swept neighbour. Fabric covers what
   lies above them.
6. **Openings and cut-ins** are one simple closed curve in the joint's own coordinates. Example: the arm hood's rim
   is a superellipse in (angle about the roll axis, position along it) over the sector the blue U sweeps. Nothing
   else is open.
   Exception: at a static split just behind an opening, the part's corner strips between the opening and the split
   may be cut away where narrower than 1.5 mm, though the opening's edge then stops being one curve (foot boot,
   owner 2026-12-12).
7. **Mounts:**
   - Screws go through wells in the shell into pads or posts on a connector. Never into a floating boss.
   - Button or flat heads sit flush in the wells.
   - Every clamped printed hole carries a pressed 304 sleeve. Size the joint for a sleeve sold at the required length (owner decisions 2026-11-18 and 2026-12-04).
   - Captive nuts sit in open slots.
   - A fall on a skin far from its screws pries the screw bosses. Rest the skin on the connector there with two or three
     ribs behind it, 0.1-0.2 mm off the connector: at 0.3-0.4 mm most of the bending comes before contact (thigh shells
     and hip cheeks, T-8xkzgx). Give the fem support `stop_gap_mm`.

### What to report with a shell candidate

- **Spine smoothness** (`spine_smoothness`): minimum bend radius (arm 32.8 mm), maximum curvature change, maximum
  half-width slope (arm 0.45) and its curvature, exponent range (arm 1.98-4.33).
- **Requirement margins** per point set, in mm, worst first.
- **Growth** against the previous skin (p05 / p50 / p95 and the maximum outward, in mm).
- **Visible open area** (mm²) from the owner camera, front and side: at standing and at the range ends.
- **Checks:** `run.py --checks candidate` on the shell parts and their neighbours, `clearance` over the library
  poses, and `fit` once on the candidate you show.
- **Build time:** draft and final seconds of its component (section 6).

## 3. Connectors

**References:** the shoulder U connectors in `robot/body/arm/shoulder_clevis.py` ("Much better the two U connectors
look clean now", owner 2026-11-20, M-rya3ty; arc bar approved 2026-11-24, M-eb6cxz). Also the thigh H-cage
(`robot/body/leg/build_upper_hip_connectors.py`, D-15) and the forearm clevis
(`robot/body/ape-proportions/forearm_clevis.py`).

### Vocabulary: I, U, H, Y

| Shape | What it is | Example |
|---|---|---|
| **U (clevis)** | Two flat arms grip one actuator from both sides, horn arm and idler arm, joined by one bar | blue and green shoulder U |
| **H** | Two U's back to back on one web, each gripping its own actuator; may turn 90 deg in the middle | thigh H-cage (roll case + knee case; owner 2026-11-19: "an H connector with a 90 deg rotation in the middle") |
| **I** | A straight column or tube between two two-sided ends, going the direct way | forearm column (owner 2026-11-13: "the connector should go straight down, not along the side") |
| **Y** | One hub (a horn or a round boss) that forks into a U | hip pitch-to-roll: a plate on the pitch wheel, two arms down to the roll horn and idler |

Build a connector from these shapes. If a part fits none of them, rethink the layout before adding features.

### Rules

- **Grip every actuator from two sides.** Use the horn on one side and an idler on the other, with a symmetric
  screw pattern on each face (2 + 2). If the servo has no idler, add a rear idler (the shoulder roll got one) before
  you accept a one-sided mount.
  - The single-sided hip pitch-to-roll connector, on the pitch side, was the weakest leg link: strength ratio 1.70 at
    stall in PAHT-CF, 1.28 in PETG-CF.
  - Mirror both faces where the actuator allows it (owner 2026-11-20: "why not make it symmetric the wings of the H?").
- **Flat, plain members.** Use flat arms, a plain plate or bar, and flat outer cheeks. Owner 2026-11-22 on a sloped
  cheek: "the outside has a weird sloped part, what is the reason for that?". The cheek was then made flat.
  - Green U: "No ribs / gussets / fillers".
  - Add a gusset (45 deg) or thicken an arm only where FEM shows the need. Then name the case that needs it.
- **Hug the axis.** Where a bar passes the joint it turns about, make it an arc concentric with that axis (blue U:
  ARC_R 15.9 mm, ARC_T 2.9 mm; owner 2026-11-23: "hug tight"). It then sweeps a thin shell of revolution, and a
  closed cover can follow it.
- **Rounded everywhere:**
  - Plan corners: radius 1-3 mm (arm corners and plate 3.0, arc ends 1.0).
  - Root fillets: 1.2-1.5 mm, larger where the load enters.
  - 3D edges: `bevel_3d_edges` in `{arm,leg,neck-head}/common.py`, with r_outer about 0.4 (touch) and r_inner about
    0.75 (stress).
  - Bevels: 45 deg chamfers on flat cheeks.
  - Keep sleeve faces flat.
- **Hubs and bosses:**
  - Hub radius = bolt circle + sleeve radius + about 2.75 mm wall (shoulder: r 7 + 2.25 + 2.75 = 12).
  - A stress spot at a sleeve's edge: lengthen its grip first (set tube 2 -> 4 mm, plate with it). It roughly doubled the
    local strength ratio of the upper arm's yaw plate, more than a wider hub does (T-8xkzgx).
  - Boss wall around a sleeve: 1.5-2 mm. Head pockets keep at least 2 mm of wall.
- **Fasteners:**
  - A pressed 304 sleeve in every clamped printed hole. Use stocked sleeve and spacer sizes from `robot/body/checks/data/shop_sleeves.json`.
  - Every sleeve must be pressable, with a flat counter face and a path for the heated press (owner 2026-11-17, D-14).
  - Inserts only where no press path exists. Horizontal holes are teardrops.
  - When a servo hub has to pass a clamping ring during slide-on, cut a hub channel through the ring and leave the one
    horn hole in its path empty (owner 2026-12-09).
- **Gaps that survive printing and hand assembly:**
  - Seated faces: arm on horn or idler face, 0.1 mm per side.
  - Separate bodies that move against each other: 1.5-2 mm.
  - Never a slit under 1 mm between members. Owner 2026-11-19: the 0.15 mm plate-to-arm gaps "will not hold for
    printed parts and hand assembly".
- **Print:**
  - Choose one print direction per part, so that bridges are under 40 mm, overhangs are within the material's limit,
    and the layers are not peeled by the main load.
  - Walls: at least 2 line widths.
  - No knife edges, and no rims thinner than one print line.
- **Mount pads for the shell belong on the connector,** with the sleeve and nut slot designed in. No floating
  bosses.

### Patterns to avoid (each one happened)

- **Thin bridges:** a 21 mm² neck bridge on arm r12, stage 1.
- **Floating mount bosses:** shell bosses with no bracket behind them.
- **Slits under 1 mm:** a 0.15 mm slit beside the H-cage bridge gave a 49 MPa peak.
- **Knife edges:** a 57 deg edge with 0.03-0.75 mm walls on hip stage 5.
- **Thin walls left by a hole:** a 0.55 mm wall where a hole was carried through the bar.
- **One-sided cantilevered servo mounts.**
- **Sleeves the press cannot reach:** 280 of 281 on the body before T-gckc6p.

### What to report with a connector candidate

- **Mass** per part.
- **FEM:** strength ratio and layer ratio for each load case and material (PAHT-CF and PETG-CF), and displacement.
- **Press check** for each sleeve.
- **Clearance and fit** over the library poses.
- **Print checks:** overhang, walls, bed, holes.
- **Which kit shape the part is,** and how it grips each actuator.
- **Build time:** draft and final seconds of its component (section 6).

## 4. Code

The kit is also code, in `robot/body/design_kit/` (`from design_kit import shell, connector`, with `robot/body` on
`sys.path`). Like the checks, it knows no part, link or joint: positions, axes and faces come in as arguments.

- **`shell.Sweep`** is the master surface of section 2. It takes the stations, the tilt axis, the up direction, the
  U reference direction, an optional dome cap and the wall. Its methods:
  - `frames`, `grid` and `master` build the surface: the section frames, the skin grid and the outer / inner solids.
  - `local` gives the local coordinates of points against the surface.
  - `margin` and `report_margins` measure the requirement point sets.
  - `smoothness` gives the bend radius, curvature change, slopes and exponent range.
  - `fit` finds the half-widths and exponents. Stations can be fixed or tied, and the bounds come from the caller.
  - `stations_text` prints the fitted `STATIONS` literal, ready to paste.
- **The rest of `shell`:**
  - `growth` measures the new skin against the previous covers.
  - Seam cutters: `seam_sector` (hinge), `seam_cylinder` and `tube` (the lip under a rotating seam).
  - Mount pieces: `boss` and `sleeve_tube`.
  - The trimesh / manifold3d converters.
- **`connector`:**
  - The sleeve table `SLEEVES` and `hub_radius`.
  - OCC primitives: `box`, `cyl`, `boolean`, `largest`, `transformed`, `mirror_x`, and `cut_all` (a solid less many
    tools in one boolean, section 6 item 4).
  - Edges: `sharp_edges` (edges over 20 deg with their convexity, only where a predicate holds when given one),
    `fillet_edges` (one OCC fillet call) and `round_edges`.
  - `sleeve` and `bore`.
  - 2D outlines: `rounded_rect`, `wedge`, `arc_band` (the arc bar about an axis), `hub_fan` (an arm: a hub plus a
    fan to the bar).
  - `root_fillet`, `fillet_2d`, `extrude_y` / `extrude_z` and `bevel_3d`.

- **`rounding`** (round by design, section 6): 2D profiles rounded in 2D (`rounded`, `stadium`, `rect`, `circle`,
  `polygon`), `extrude` along a body axis, `fuse`, `round_body` (tries selected sharp edges together, then concave and convex
  separately if needed) and the flared cutters `flared_bore` / `through_bore`. References:
  `robot/body/leg/foot_plate.py` and `robot/body/motor-refit/ankle_coupler.py`.

- **`raster`**: binary morphology with a disk or ball (`disk_erode`, `disk_dilate`, `disk_close`, `disk_open`) from the
  exact distance transform, the same pixels as `scipy.ndimage` in 2D and 3D (section 6 item 8).

`robot/body/arm/arm_shell.py` and `robot/body/arm/shoulder_clevis.py` are built on these modules. Read them as
worked examples. A new shell or connector builder imports the kit and does not copy these functions.

## 5. Using the kit

1. Copy the closest reference builder's structure (the section, the parameters as constants, `fit`, `margins`,
   `views`), on top of `design_kit`. Do not start from scratch.
2. Before you write CAD, write the part's kit pattern down in its builder docstring: which shell sections, seams and
   openings, or which connector shape, and which actuators it grips on which faces.
3. Run the checks (`.agents/skills/ape-cad/references/checks.md`). Build the component at draft and final and
   note the seconds. If it is slow, profile and fix the cause with section 6 before showing it. Render the owner views.
4. Show the candidate with its measurements, its renders, and the list of places where it departs from the kit,
   with the reason for each.

## 6. Build time

A part is designed to build fast, the same way it is designed to print. Each component should rebuild in seconds to
about a minute (owner 2026-12-19). A slow build is a design defect with a cause, not a fact of the part. Add newly
measured causes here with their numbers.

### Measure it with every change

- Run `.venv/bin/python -B robot/body/components/parts.py build COMPONENT --level draft --no-final`, then
  repeat with `--level final` in place of `--level draft --no-final`. Report both levels with every candidate
  alongside FEM and fit. Record elapsed and geometry seconds separately. Elapsed includes memguard waits and
  exports. A `reused` line shows historical elapsed time only. Read `geometry_s` from that version's `build.json`
  or use `--force` for a fresh measurement. Give the laptop's load (concurrent runs were 10-35 % slower).
- Apply the ape-cad loop’s rough 30 s draft and 60 s final thresholds to build work after excluding
  memguard waits. Profile slow builds before editing. Time the builder's stages in one process (cProfile or timers around each stage) and say where the
  time goes. Fix the cause and remeasure. Do not shrink the shape or skip a check to save time.
- Before you show a part, compare it with the version that was built before: volume, bounds, surface distance and the
  check results. A speed-up keeps the resulting CAD, not the bits (owner 2026-12-21): the same shape far below print
  resolution (hip.core: shells within 0.0016 mm, volume +0.0015 %) is the same part. A changed shape needs the owner's
  approval from renders.

### Causes measured, and what fixed them

1. **Rounding after the fact.** A feature added to a part whose rounds go in one call can
   break that call and send it into the edge-by-edge search: the hip yaw bracket's 1.9 mm pad took its body from 0.6 to
   35 s (final 40 -> 72 s) because its root has no room for the 1.0 round. Add the feature after the body's call and
   round it in one of its own, at the radius that fits (final 27 s, the identical solid). A fallback search should also
   work per group of touching edges, not over all edges at once (same bracket's hole mouths 20 -> 10 s). `rf_round` in `robot/body/leg/build_upper_hip_connectors.py` tries
   all selected edges together, then retries smaller groups down to single edges and smaller radii. The legacy
   roll-flip builder spent about 800 s of 15 min in 377 rounding calls. Accepted steps require a closed mesh
   at 0.03 mm and a STEP round trip, and those checks are the cost, not the fillets: on `leg.pitch-roll` (369 s final,
   2026-12-20) 279 fillet calls took 19 s in total, the slowest 0.25 CPU s, while 100 checks took 288 s (STEP round
   trip 192 s, closed mesh 91 s). Each accepted step builds on the last, so trying candidates in parallel gave the same
   result at the same speed. Round profiles in 2D instead, fuse, use `design_kit.rounding.round_body`
   and cut flared bores last. Final component times fell from 5555 to 19 s for the foot plate and 4288 to
   10.4 s for the ankle coupler (new geometry times 12 and 6.3 s respectively). Where a builder stays, name the edges
   and their radii by design and round them in one call, validated once (`rf_round_once`): rounding was 1823 of 1941 s
   shin-frame geometry, 720 of 854 s thigh and 362 of 426 s pitch-roll; finals fell from 2034 to 72 s (shin frame, new
   construction in `shin_frame.py`), 1162 to 98 s (thigh) and 296 to 46 s (pitch-roll). The arm's `_round_each`
   falls back edge by edge and classifies every edge of the solid again on each retry: 974 of 1135 s on the forearm,
   235 of 329 s on the wrist block. Rebuilt in fixed calls, the forearm final fell from 880-1060 to 33 s and the wrist
   block from 314-428 to 14.5 s (`forearm.py`, `wrist_block.py`). Where one call on the whole part fails, round each
   member alone, fuse, round the joins in one call (radii as functions of the edge's midpoint), then cut and round
   shallow recesses in one more (`round_body(convex_first=True)`: concave first, or both together, failed).
2. **Fillet calls that fail.** A rounded profile corner within about one fillet radius of another feature (a step,
   a clearance circle, an outline arc, a cutter's flare) can break the whole call (plate step 0.4 mm from the rim).
   Move the construction. Keep the radii. Edges in one tangent chain are rounded together even when you keep one of them: the coupler's
   hub slot and ear rim gave a 0.45 mm boss wall that way. Also measured on the thigh, pitch-roll and shin frame:
   outlines 0.15-0.73 mm apart (share one outline, or sit flush), cusps where circles overlap (make one stadium), mixed
   radii or mixed concave and convex corners on one tangent chain (one radius per chain), and a kept edge with no job
   (a mating face within the classifier's reach: force the round, or move the face onto the seat). The 2D
   `fillet_2d_face` rounds only a face's outer wire and silently skips line-arc corners whose fillet throws: round
   windows before cutting them, and check the corners it skipped. Measured on the wrist block and forearm (2026-12-21):
   a flare whose junction loop turns from concave to convex (the foot's face running straight up instead); a member
   standing less than its two radii proud of a face (the back pad 0.65 mm: 0.3 mm rounds along its whole root chain, a
   radius changing partway along one chain failed); three tangencies in one point (build the member 0.5 mm past the
   face and cut it back); a 2D corner round smaller than the 3D convex round that follows it (it self-intersects; a
   slab corner below r 0.6 failed for the same reason); a cut that clips 0.1-0.3 mm off a rounded corner (a disc
   clearance 0.11 into a pad, a window side 0.3 outside its circle: make them tangent or cut decisively); and `unify`
   on the fused body, which left an invalid solid (+622 mm3) the fillets then failed on. Measured on the green U and the
   upper arm (2026-12-21): a cutter ending 0.3 mm past a face whose 2D end corners were rounded 0.5 (the face clipped
   the rounds; run it 1.0 past); a bore mouth inside the 0.05 mm floor ring a counterbore's floor round leaves round it
   (no radius builds: keep it sharp where it has a job, here the tube's end under the head); bosses clipped by a band
   into a D with sharp corners (round the D in 2D) and standing 0.4-0.7 mm from a rounded rim (no room for a root
   round); a member poking past another's flank, its back face left exposed (keep members inside each other's outline);
   and a crease that ends inside another member's rounded edge (a column leaning out through a plate's face at 28 deg).
   What fixed the upper arm: plate, cheek and arm as one U (one (x, z) section along y, side outlines per region that agree
   wherever two regions meet, roots rounded in 2D in the section); the column standing on the U's top all round, its
   -y edge following the column's outline at the plate top 1.9 mm out (a 0.75 crease at 62 deg needs 1.25 mm, plus the
   0.4 edge); a pad standing above the plate's underside beyond the plate's face cut flat below it (no lump).
3. **One parameter value that fails.** OCC failed one convex edge at a taper of exactly 8.0 mm and built 6-7.5 mm
   and 8.5-9 mm. Build with the measured interface values, not rounded ones, before running checks. If one value
   fails, move off it rather than adding retries.
4. **Cutting tools one at a time.** The chassis cut 84 bores and pockets one boolean at a time: 53 s. One boolean
   with every tool (`connector.cut_all`) gives the same solid in 1 s. The neck pocket's 25 tools went from 14 s to
   0.4 s.
5. **Measuring before filtering.** `connector.sharp_edges` measured face normals on every eligible edge and then dropped the
   edges outside the region asked for. With the position filter first, the result is the same: 33 s to 16 s over the
   chassis' 39 calls.
6. **Repeated field evaluation.** The hip core computed its skin distance three times on the same
   points (core field, core solid, keel wall). Computing it once, and reusing the table lookups for the gradient (3
   lookups instead of 7), plus the KD-tree change below and caching part definitions in `print_up`, cut core-half
   field evaluation from 44 to 11 µs per point in one process. Then (2026-12-21) the vertex projection's value and six
   difference steps went into one pooled evaluation per Newton step (seven before, each forking its pool), and the skin
   table is looked up once per distinct height (a grid chunk holds a few hundred): CPU seconds, old against new, run
   alternately, hip.pieces final 166–169 -> 131–133 s, hip.core final 1817 -> 1718 s (5 % less CPU time).
   The core took 380 s wall at load 22 before the change and 464 s at load 33 after it.
7. **A KD-tree on a regular grid.** scipy's `cKDTree` with its default median splits was 10-15x slower per query on
   the hip's (u, v) skin grid of 3.4 M points. `balanced_tree=False, compact_nodes=False` (sliding-midpoint) gives
   the same nearest points and distances (`pelvis_form.py`).
8. **Morphology with a large structuring element.** The hip cheek’s binary closing and opening with a 61 x 61 pixel disk took 9 s
   per zone. A threshold on the exact squared distance transform gives the same pixels in 0.35 s
   (`design_kit.raster`, item 17).
9. **A grid finer than the job needs.** Signed-distance shells cost points times evaluation (51 M points per core
   half at 0.35 mm). Drafts use 4x the spacing: the core draft went from 446 s to 85 s, and then to 31 s with
   the hip optimizations. At 4x spacing walls thin and volumes fall 4.4-4.8 % for core halves and 6.9 % for
   the chest accent, with bounds within 0.09 mm. Sampling only near the surface is item 23.
10. **A pool sized for the wrong grid.** The core builder pooled the field evaluation only above 300 000 points. At
    draft spacing the vertex projection then ran in one process: 300 s of a 390 s core half. Lowering the threshold to
    20 000 points took the draft from 782 s to 446 s. Scale such thresholds with the work, not with one grid. The hip
    builder now evaluates every field of more than 64 points in its workers (item 27).
11. **Final-only work in drafts.** Load the shin frame's neighbour triangles only for final edge jobs
    (`components/_leg_shin.py`). Draft skips 3D rounding. Shin-frame geometry took 79 s draft and 2034 s
    final across all stage differences (before its redesign, item 1). The cost of loading triangles alone was not measured.
12. **Reading another section's outputs.** A knee/torso screw edit changed a shared manifest and put nine
    generators in line to rebuild, including the 27 min shoulder clevis. Record interfaces in the skeleton
    (`robot/body/skeleton/*.json`). Keep shared helpers independent of section settings, as in `shape_helpers.py`.
    `parts.py` rejects reads of the source manifest and `assembly-parts*.json` under `artifacts/`. The last such
    dependency, the motor-refit head-skin mesh `neck.head-skin` read, is gone: `neck-head/head_skin_profile.py` makes the
    skin from its parameters (2026-12-22, T-j5fwzv; the halves are the same, the notch motor-refit had cut lies inside the
    neck opening).
13. **Editing a legacy STEP.** Rebuilding the edited TopOpt plate and refit coupler parametrically removed the
    search in item 1. Free sharp edges across both sides fell from 594 and 430 to zero. Candidate warnings
    fell from 722 to 23 and 536 to 42 respectively. Recheck load and assembly after a redesign. The coupler's
    worst spacer support dropped from 74.2 % to 68.3 % and stall p99 stress rose from 50.5 to 52.0 MPa.
14. **Building unrelated parts together.** The old arm builder took 1592 s (median), including expensive
    stages measured at 809 s for stage 4 and 284 s for the wrist. Split components so edits rebuild only
    affected geometry. The pilot's individual drafts took 6-27 s with 3D rounding deferred to final.
15. **Measurements inside builders.** The legacy shoulder-shell generator measured a 181k-point enclosure
    and took 14 min median overall. Move enclosure measurements to checks and keep them in the candidate
    report. The study did not time the enclosure calculation separately.

16. **A classifier rebuilt per probe.** `connector.sharp_edges` built a `BRepClass3d_SolidClassifier` for every edge's
    convexity probe, loading the whole solid each time. Loading it once and calling `Perform` per probe gives the same
    edges and convexity on eight parts (chassis, neck mounts, head carrier, foot plate, ankle coupler, forearm, front
    carrier, shin frame). One call on the whole solid went from 92 to 5.2 s (chassis), 72 to 3.4 s (shin frame), 29 to 4.1 s
    (forearm) and 17 to 1.4 s (head carrier). Any OCC query with a setup cost (classifiers, distance tools, bounding
    trees) is built once per solid, not per point.
17. **A generic fix kept inside one builder.** The distance-transform morphology of item 8 is now kit code,
    `design_kit.raster` (`disk_erode`, `disk_dilate`, `disk_close`, `disk_open`; the same pixels as `scipy.ndimage`
    for both border values, in 2D and 3D, checked 2026-12-21). When a speed fix knows no part, move it into the kit so
    the next builder imports it.
18. **Re-reading a supplier STEP in every component.** Each of the seven neck core components imports the ST3215
    STEP and tessellates it (`neck_core.servo_meshes`): about 11 s of a 14-17 s draft. The tessellation now reads into
    numpy (item 33); the STEP import per component stays.
19. **Copying the definitions on every read.** `definitions.load` returns a deep copy, and `bom_config` reads it
    for every part's material: 124 reads, about 22 ms each, 2-3 s of a torso build. Not fixed: `bom_config.py` and
    `definitions.py` are read by every generator and component, so an edit puts all of them out of date for that gain.
    Weigh a shared-file edit by everything that reads it.
20. **An evenly spaced point cloud built by rejection.** `rf_edge_classifier` samples every neighbour's surface with
    `trimesh.sample.sample_surface_even` at 0.1 mm: it draws three times the points and drops close pairs with a KD-tree
    pair query. On the thigh final (2026-12-21, load 14) that was 20 of the build process's 49 s (26 calls), more than
    its fillets. Not fixed: another cloud (or an exact distance) moves which edges count as near a mate, so every part
    rounded by the classifier (thigh, pitch-roll, shin frame) would need its checks again for about 20 s. A new
    classifier should measure distance to the neighbours' triangles directly.
21. **An exact volume for a sanity check.** The arm's `_fillet` accepts a fillet when the volume stays within -10 / +5 %,
    and computes the exact volume (0.45 s on the green U) of both solids on every attempt, the same input again each
    time: 60 of the green U's 93 s geometry. An adaptive volume to 1e-3 is 2 ppm off and 7x faster, and remembering
    the input's volume halves the calls: 93 -> 62 s with the same accept decisions. Not landed (the parts are being
    redesigned instead); a sanity bound never needs an exact integral. The green U's redesign (four fixed calls, no
    mouth loop) leaves 72 volume calls, 3 s of its 25 s geometry.

22. **Computing a term where its weight is zero.** The hip core's `outer_floor` takes the outer solid's gradient
    (12 evaluations of it) on every point of a 1.8 mm band, then blends the result in with a weight that is 0 above
    z 248, on 80 % of that band: half the core field's time on surface points. Computing it only where the weight is
    not 0 gives the same values. Likewise the shoulder-case pocket's 68 chamfer planes only raise its box distance, so
    they are measured only where the box lets the pocket reach the field (12 %). Per surface point 28.7 -> 15.9 µs
    (2026-12-21). Before profiling deeper, look for work whose result a later weight, min or max throws away.
23. **Evaluating the whole grid for one surface.** Marching cubes reads exact values only in cells whose corners change
    sign; every other node needs only its sign. `pelvis_form.grid_field` evaluates every 4th node first, then all nodes
    of coarse cells with mixed signs or a corner within twice the half diagonal of zero. That covers 18 % of a core
    half's 51 M nodes and took the grid from 78–91 to 20–27 s per half. The factor of 2 gives margin over the 1.6
    gradient measured at rounded intersections. The keel fill steps by 1 mm, so there is no global gradient guarantee.
    After field or spacing changes, compare with a full grid for missed crossings between like-signed corners.
24. **Newton steps on points already there.** Projecting marching-cubes vertices onto the exact level took 3 steps of 7
    evaluations on every vertex, about 120 s per core half. Two thirds of the vertices start within 1e-4 mm of the
    level, and after one step 95 % are: stepping only those further off (`PROJ_TOL` 1e-4 mm) took it to 8-11 s.
25. **Independent work in sequence.** The two core halves meshed one after the other, each with an 8-worker pool, while
    each half's start-up (skin tree, tables), marching cubes and decimation run in one process. Both at once, each pool
    with half the cores: final 93 -> 58 s. Count the parallel version's memory: with 8 workers per half memguard
    measured 9.8-11 GB (it sums the forked workers' shared pages), with 5 per half 7.5 GB (5.3 GB in sequence).
26. **Table lookups and tree queries in random order.** `np.interp` searches from the last index found: on sorted
    heights it is 4x faster with the same values (`_skin_dims` sorts). A KD-tree query on spatially ordered points was
    1.8x faster than on shuffled ones (the grid and marching-cubes vertices are already ordered; a random sample is not,
    so a profile on random points overstates the tree).
27. **A forked pool after BLAS.** A matrix product of a few thousand rows in the parent starts Accelerate's threads;
    every child forked after that segfaults in its first `cblas_dgemv` ("crashed on child side of fork"), and
    `multiprocessing.Pool` re-forks the dead workers and waits for their lost tasks for ever: the hip drafts hung at 0 %
    CPU until memguard's 30 min timeout (2026-12-21). Do the work in the workers, never in the parent before a fork, and
    use `concurrent.futures.ProcessPoolExecutor`, which raises `BrokenProcessPool` when a worker dies.
28. **A mesh read vertex by vertex in Python.** build123d's `Shape.tessellate` returns a Python `Vector` per vertex: the
    STS3250 case at 0.02 mm took 14 s of every upper-arm and green-U build (only for four ray gaps to the case faces).
    Reading OCC's triangulation into numpy (`shoulder_clevis._occ_mesh`) gives the same gaps to 1e-6 mm in 1.9 s
    (2026-12-21). Profile with wall-clock timers too: cProfile reported 6 s of a 25 s draft and missed this. The kit's
    `design_kit.mesh.tessellate` does this with build123d's own arrays (item 33).
29. **A 2D offset kept as an offset curve.** The upper arm's plan offset its column outline with `bd.offset`; the solid was
    valid in memory, but its STEP read back as an open shell and every STEP-based check (geometry, press, FEM setup)
    failed. Refit such curves as a spline through points before they become faces, and read each new part's STEP back
    once (one solid, closed shell) before running checks.

Measured on the last five slow parts (2026-12-22, T-znanaq). Each fix gives the stored STEPs text for text (meshes for
mesh parts: volume, bounds and surface deviation 0). Profiled with a wall-clock stack sampler: cProfile's numbers on
these builds were garbled (fillets in forked children, recursion in build123d's `compute_mass`), and it showed 32 of
the thigh's 122 s.

30. **An exact query on edges a box would have ruled out.** The head carrier's `_junction` (the seam edges of each fused
    member) took the face normals of every edge of the growing carrier and an OCC distance from each midpoint to both
    members: 18 of the draft's 33 s. A seam edge lies in the overlap of the members' boxes; filtering there first
    (`sharp_edges(where=...)`) gives the same edges. Use OCC's quick box (`BRepBndLib.Add`, it encloses the shape) for
    such filters: build123d's `bounding_box()` is the optimal one, and on the rounded carrier it took 35 s of the final.
    Head carrier draft 34 -> 15-19 s, final 35 -> 18-24 s.
31. **A boolean with the whole supplier assembly for one section.** The thigh's key pockets take 18 sections of each
    ear boss's root as `common` of the whole STS3250 case compound with a thin slab, and three pockets share each root:
    44 of the final's 99 s. The slab only meets the solids whose box reaches it, and the same (case, y) gives the same
    section: `rf_ear_boss_outline` now cuts from those solids and keeps each section. Thigh draft 64 -> 25 s.
32. **A volume to pick from one candidate.** `connector.largest` computed the exact volume of every solid, also when a
    boolean left one: 21 of the chassis final's 72 s. Take the only solid as it is.
33. **build123d's tessellate in the kit.** `design_kit.mesh.tessellate` meshes as `Shape.tessellate` does and reads the same
    faces in the same order into arrays: the same vertices and triangles, bit for bit, about 6x faster. It was 37 of the
    shin frame final's 70 s (the edge classifier's neighbours, the closed-mesh check, the front lips) and 14 s of the
    chassis final (the core posts' ray mesh). Shin frame final 72 -> 31-43 s.
34. **A distance transform for a small ball.** `thigh_shell.voxel_clean` (the shin cover's opening and closing, ball r 0.4
    on a 0.15 mm grid of 50 M voxels) ran six full Euclidean distance transforms, 33 of the draft's 60 s. A ball of 2.7
    voxels only reaches +-2 per axis, so the squared distance capped just above it is a min-plus pass of +-2 per axis
    (`design_kit.raster.sqdist_small`, `ball_erode_small`): the same voxels, 10x faster. The marching-cubes field reads
    the signed distance only at corners of cubes holding both kinds of voxel, where it is 1, 2 or 3 voxels squared:
    formed as scipy forms it, the mesh is the same (checked on ambiguous random fields and on the cover).
35. **A general point-in-polygon on a grid.** The same raster's sections went through matplotlib's `contains_points`, every
    point of each polygon's box against every edge: 7.6 s. `design_kit.raster.polygon_evenodd` applies matplotlib's
    crossing rule row by row, only on the rows an edge crosses: the same pixels (616 sections, 3000 random polygons with
    vertices on grid points), 16x faster. Shin cover draft 67 -> 27 s, final 65 -> 27 s.

Recorded slow finals (2026-12-19 to 21) include `hip.core` at 464 s wall, 1718 CPU s (2026-12-21, load 33,
with 92–99 s for the 0.35 mm grid and 80–135 s for marching cubes and projection per half; the remaining lever
is the grid, item 9); now 58 s final (load 19) and 12-15 s draft (items 22-27), and `hip.pieces` 15.6 s final, 6.3 s
draft. `leg.shin-frame` (2034 s) and `leg.thigh` (1162 s) are now 72 and 98 s (item 1); the thigh's draft is 61 s of construction, and its final spends 20 s on the classifier's cloud (item 20).
`arm.forearm` (880-1060 s) and `arm.wrist` (314-428 s) are now 33 and 14.5 s (item 1), `arm.green-u` (93-103 s) 32 s
(items 1, 2), `arm.upper-arm` (83-94 s final, 24-26 s draft) 24-35 s final and 11-15 s draft (items 1, 2, 28;
T-gjdf2a). The last round (2026-12-22, T-znanaq, items 30-35; alone, draft / final): `leg.thigh` 64 / 98 -> 25 / 48 s,
`torso.chassis` final 90 -> 52 s, `leg.shin-frame` final 72 -> 37 s, `leg.shin-cover` 67 / 65 -> 27 / 27 s,
`neck.head-carrier` 34 / 35 -> 16 / 24 s. In the 3-job rebuild the thigh (30 / 64 s) and `hip.core` (70 s final) stay at
or over the limits: the thigh's 31 section cuts of the STS3250 housing and its classifier cloud, beside hip.core's pools.
Detailed measurements are in `docs/research/build-and-landing.md`.
