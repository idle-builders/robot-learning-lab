# Hip section: design-check ledger

Where the Hip section stands against the owner's goal (Idle T-zqs8fr, M-92z2jd, M-8ggjn3, M-9hgvsd, M-386yga): every
check of the section's parts reads clean and the BOM is fully correct. This page lists every bad-event count the checks
report for the Hip parts and the parts this task made or changed, and says for each one what it is: a design defect,
a reading of the design (with its measurement), a check-tool defect, or another section's item. One document, updated
in place.

Scope: the parts whose body definition says `section: Hip` (motor_refit, hip_yaw_screws, build_upper_hip_connectors,
roll_flip_checks, thigh_shell, pelvis_form, assemble_complete_fdm_body), plus what this task added: the pelvis core
halves, the chest accent in the core, the neck cowl's M2 nuts in the core, the cradle re-cut, and the chassis posts and
yaw-hub bore.

Classes used below:

- **DEFECT**: a real design fault. Fixed in this round, or listed as open with the reason.
- **BY-DESIGN**: the count describes the design. One line with its measurement is in the part's definition notes.
- **TOOLING**: the check reads something it should not count. The item number refers to Idle T-qcem3q (`Q`) or
  T-vftxyn (`V`).
- **OTHER**: owned by another section's definition or task.

## Reports

All reports are on the selected body of branch `hip`, under `.cache/work/cad-speed/checks/<label>/report.json` in the
hip worktree.

| Label | What ran | Scope |
|---|---|---|
| `final-candidate` | candidate + fem + slicer, library poses (343 with the region poses) | R/L hip pieces, yaw brackets, pitch cases, Stage 4/5, roll STS3250 members, thigh shells, pelvis core halves, chest accent, cowl nuts |
| `final-fit-r` | fit, fit poses | R side (L mirrors R) |
| `final-sweep-r` | range_sweep, collision_sweep | R side |
| `final-body` | assembly, bom, connectivity | whole body |
| `rollflip-final` | candidate + fem, library poses, on the merged and rebuilt body | Stage 4 and Stage 5 R/L |

## Summary

State on 2026-11-30, evening (second session, before landing). Reports `rollflip-final` (Stage 4 / Stage 5 R/L, candidate +
fem, library poses) and `final-body` are on the rebuilt body after `git merge main` (the edges check that counts edges with a
job as intended, 80f7c2350). Defects on Hip parts: none open. Owner decisions 2026-11-30: look approved (renders vs main),
lateral cheek thickened (`RF_SHELL_CLEAR` 0.36), sharp edges with a job count as intended, ball-end driver reach counts
(memories M-444xnf and the T-zqs8fr decision).

Left, with numbers, after this round:
- edges: Stage 4 0 free sharp edges (2026-12-04, was 2 per side): the roof cutter's whole end face is rounded 0.2 (`rf_roof_pocket`).
  Overhang: Stage 4 0 floating ceilings (was 4 per side): the shell posts' tip walls stand on the bed on a 9.2 mm wide block
  (`rf_post_body`; feet 14.4 mm2 or more, bed contact 199.7 -> 275.9 mm2, sharp bed corners 16 -> 15 R / 16 L; FEM 10.93 / 10.85,
  wall 1.275, mating support 0.0; fit and collision sweep in the library poses without overlap). Tried and dropped: a narrow cap on
  the bed (1.7 mm2 feet, 4 sharp edges per side), a full-width square (8 sharp edges per side). Stage 5 0 free (was 4 concave
  6.2 mm edges at the hub pocket floor, x 63.3; the hub recess cutter now carries a 1.0 mm floor round, ef2ccefb8).
- fem of the mesh-only shells: all 8 solve since 786218f6a (T-qcem3q, 2026-12-02; run by the checks session, label shells-fem,
  mesh h 1.0; not re-run by Hip). p99 strength ratio, body weight 25.7 N / 5 x fall 128 N: hip pieces R 15.93 / 3.18, L 16.2 /
  3.24; thigh shell front R 8.01 / 1.60, L 7.99 / 1.60; thigh shell back R 18.23 / 3.65, L 18.03 / 3.61; core front 39.42 / 7.88;
  core back 38.25 / 7.65. Re-run by Hip on
  the cleaned thigh shells (shells-clean, h 1.0): front R 1.61, L 1.60; back R 3.71, L 3.63 (fall). Not settled: R front fall
  ratio 1.61 / 1.53 / 1.44 / 1.40 at h 1.0 / 0.7 / 0.5 / 0.4 (p99 25.5 / 26.9 / 28.5 / 29.3 MPa, displacement 3.02 / 3.41 / 3.79 /
  3.95 mm, labels front-h*); extrapolating the last two points to h 0 gives about 1.27 (linear) to 1.34 (quadratic), an
  estimate. The local peak (57 to 128 MPa, near the upper front boss (43-46, -28, 167-173)) is above the material strength
  (41 MPa) at every h and grows with refinement; whether it is the clamped-edge singularity alone was not tested.
- front thigh shell boss roots rounded 3.0 mm (`boss_fillet`, 2026-12-03): the overstress sat 1.5-4 mm off the clamped faces and grew
  with refinement (14 / 25 / 31 mm3 over 41 MPa at h 1.0 / 0.7 / 0.5), so it was not only the clamped edge. Fall ratio R 1.53 -> 1.86
  (h 0.7), 1.44 -> 1.76 (h 0.5), displacement 3.79 -> 2.61 mm, 13788.9 -> 13880.9 mm3; L the same within 0.01. Still over 41 MPa
  locally (peak 90 R / 72 L MPa at h 0.5) and still not settled with h. boss-print / boss-fit: clearance to Stage 4 0.4 mm, no fit,
  wall, hole, press or screw event; 8 bed corners and 1 floating ceiling per shell as before (known).
- thigh shell print meshes: crossing facets fixed (2026-12-02): slivers merged at 0.001 mm in double precision before the STL is
  written (`print_clean`); 0 crossing facets (were 22 / 24 front R / L, 4 back, pymeshlab) and the build stops if they return.
- fit classes: 10 clamped faces press -> seated, pairs_outside_band 0 (hip-fit-seated); chassis faces read -0.0 mm, overlap
  0.005-0.017 mm3, at the band's lower edge.
- pelvis core: 3 floating ceilings under 2 mm2 (front 2, back 1, the caps' domes) and the front half's 23 sharp bed corners, centre of
  mass 19.2 mm outside the contact: by design, printed on support (part notes, M-9hgvsd; no print direction has more bed).
  Assembly, Hip files: A14 driver path 133.6 mm3 (ball-end accepted), p001 yaw idler (check fault, withdrawn by T-qcem3q), core seat 0.006 mm3.
- pelvis core keel, inside faces (T-csnwc7, 2026-12-19, owner: "looks weird"): `keel_wall_sd` ended under the cells (z 209.25) in a
  0.7-1.2 mm step and at its side limit (|x| 13.5) in a crease against the seam face. It now fades into the core's own wall over
  6 mm below the cell bottoms (`KEEL_WALL_RUNOUT`) and across the last 1 mm toward |x| 13.5 (`KEEL_WALL_X_FADE`).
  The height fade reaches full weight at z 209.25. The side fade still applies above that height. Face at y 20 over
  z 205-209: 11.14 / 11.71 / 12.50 / 13.36 / 13.49 mm, no jump (was 12.30 -> 13.50 between z 209 and 209.5). Edges over 15 deg on
  the keel sides at z 205-212: front 431 -> 158, back 563 -> 180 (the z 212-226 background is about 130); volume 77.72 / 80.06
  cm3 (was 77.72 / 80.10). Bed and overhang findings the same as before, to the decimal.
- everything else is BY-DESIGN, TOOLING (T-qcem3q / T-vftxyn) or OTHER, as below.

Builder robustness (320ab601d): a fillet must leave a sound B-rep (`_rf_sound`: a far point classifies outside, the shape
copies through a mirror). With `RF_SHELL_CLEAR` 0.36 one Stage 4 fillet passed BRepCheck but made OCC call all space
inside: the shell-post bores were never cut (5 mm short; the thigh shell chose M3x12 / M3x10 instead of M3x16 / M3x12,
13 bom findings) and L could not be mirrored. No ShapeFix repair (it had closed the bores); `rf_valid` stops the build.

## Defects

| Defect | Where | Value | State |
|---|---|---|---|
| Support on mating faces | R / L thigh roll-flip key pockets' lower walls | 58.6 -> 0.0 mm2 | fixed: front pocket open through the plates' lower edge, rear pocket floor a 30 deg roof (`RF_KEY_FLOOR_ROOF_DEG`) |
| Walls under 2 lines | R / L thigh roll-flip: front pocket strip 0.994 mm; lateral knee cheek's rounded corners 1.214 mm | 3.6 -> 0.0 mm2 | fixed: strip gone; cheek 1.25 -> 1.31 mm (owner); thinnest wall now 1.275 mm |
| Stage 4 shell-post bores uncut after an unsound fillet | R / L thigh roll-flip (found while thickening the cheek) | 5 mm short, 13 bom findings | fixed in the builder (320ab601d) |
| Cradle sleeve set 9 declared vs 6 | motor_refit.bom.yaml | 9 vs 6 | fixed |
| Retired centre shells still declared | shoulder_shells.bom.yaml | 8 -> 0 findings | fixed on `hip` (837262019); Shoulder session told |

`rollflip-final` Stage 4 R (rounded roof, 2026-12-01): mating-face support 0.0 mm2, thinnest wall 1.275 mm (0.0 mm2 under 2
lines), FEM min p99 strength ratio 10.85, 15689.9 mm3, 2 free sharp edges; Stage 5 R (hub pocket floor rounded, 2026-12-01): 0.0 mm2, 1.453 mm, FEM 3.54 (roll_stall), 0 free sharp edges. L mirrors
R. `final-body`: bom 51 findings, none naming a Hip file; Hip assembly step with an obstructed straight driver path only
right/left_leg:s004 (A14 yaw M3x14, 133.6 mm3; ball-end 0.0, owner: counts).

## Ledger by check (`final-candidate`, unless the row names another report)

Each row is one bad-event count. Pairs and screws come in R / L twins; the value is per side unless it says otherwise.

### Motion: fastener_motion, clearance, fit, sweeps

| Check: count | Item (part x mate, pose) | Value | Class |
|---|---|---|---|
| fastener_motion: screws_overlapping_other_link 4 | R / L thigh-shell back M3x12 x Honeycomb_Cell_08, torso corner yaw +40, pitch +45, roll +25 | 37.4 mm3 (shank) | TOOLING Q14: all three hip joints at an end (D-15 controller limit); the 151 leg library poses read 0 |
| | R / L A13 roll face PA2x3 x Cell_08, torso corner yaw -40, pitch -85, roll +25 | 20.4 mm3 | TOOLING Q14, as above |
| fastener_motion: screws_head_inside_own_plate 4 | IMU_M2x6_0..3 x body_IMU_4517, standing | 2.5-2.65 mm3 | OTHER: Torso (torso_screws.bom.yaml parts[10], the IMU's own screws; no Hip feature) |
| clearance: controller_limit_contact_pairs 46 | thigh, Stage 4, roll case, knee case, thigh shells x cells 08 / 09 and the core halves at the two torso corners above | listed apart | BY-DESIGN: D-15 controller limits, reported apart by the check; library minimum 1.13 mm (thigh shell front x core front, wide squat) |
| clearance: other_limb_pairs_left_out 1488 | pairs on two limbs | not measured | BY-DESIGN: WBC self-collision limits, by rule |
| fit (`final-fit-r`): mesh_pairs_overlapping 2 | R thigh shell back x Cell_08 / Fin_08 at fit pose ext40_roll_in25_yaw40 (pitch +40, roll +25, yaw +40) | 597.7 / 51.7 mm3 (closed meshes) | TOOLING Q15: the combination is outside the library (M-386yga); already in the thigh shell back's notes |
| fit: beyond_declared_range_pairs_overlapping 2 | R thigh roll-flip x R shin at knee 125 deg; R yaw bracket x roll case at hip pitch -90 deg | 48.4 / 2.6 mm3 | BY-DESIGN: stress poses past the declared ranges (knee 0..95, pitch -85..45), never a requirement (AGENTS.md); counted as a bad event: TOOLING Q10 |
| fit: neighbours_without_native_step 18, mesh_pairs_measured_approximate 183 | mesh-only neighbours (cells, shells) | 0 design-pose overlaps besides the two above | TOOLING V1 (mesh-only parts) / informational |
| collision_sweep (`final-sweep-r`): overlapping_pairs 16 | thigh / thigh shells / Stage 4 x core halves, cells 08 / 09, fins at two-joint corners: yaw -40 with pitch -85 / -75 / -65, yaw +40 with pitch +45, pitch +45 with roll +25 | 0.09-1055.7 mm3 (largest: Stage 4 x core front 1055.7 at yaw -40, pitch -85) | TOOLING Q6: none of these combinations is a library pose; over the library the same pairs keep 1.13 mm or more (clearance) |
| collision_sweep: controller_limit_contact_pairs 14 | the same pairs at the three-joint corners | listed apart | BY-DESIGN: D-15 |
| range_sweep: beyond_declared_range_contact_pairs 14 | contacts past the declared ranges (stress extent) | listed apart | BY-DESIGN: stress, not a requirement |

### Standing: gaps, static_audit, fit_class

| Check: count | Item | Value | Class |
|---|---|---|---|
| gaps: parts_overlapping_at_standing 9 (pairs over 0.1 mm3, both directions) | R / L hip pitch ST3025 case x its own output (4 of 9) | 1.13 / 0.63 mm3 | TOOLING Q17: two members of one vendor STEP (the output's bearing seat); line in motor_refit.bom.yaml |
| | L / R Stage 5 x own sleeves | 1.09 / (0.12) mm3 | TOOLING Q16: mesh boolean of coincident press-fit cylinders; geometry's exact OCC common 0.0 |
| | L thigh roll-flip x own sleeves | 0.39 mm3 | TOOLING Q16: exact OCC common of the STEPs 0.0 (measured 2026-11-30) |
| | pelvis_core_front x chest accent (2 of 9) | 0.18 mm3 | TOOLING Q9: co-printed in its pocket (joined_to), coincident walls; line in pelvis_form.bom.yaml |
| static_audit: overlapping_pairs_standing 3 | ST3025 case x output R / L; accent x core front | 1.13 / 0.63 / 0.18 mm3 | TOOLING Q17 / Q9, as above |
| fit_class: pairs_outside_band 8 | yaw bracket x pitch case (R / L, both directions) | 0.012 mm vs press band -0.15..0 | TOOLING Q3: a clamped seat, no seated band; line in hip_yaw_screws.bom.yaml |
| | yaw bracket x hip piece (R / L, both directions) | 0.011 mm | TOOLING Q3, as above |
| fit_class: pairs_without_class 5 | pitch case x yaw-bracket sleeves (R / L) | 0.012 mm | TOOLING Q3: sleeve ends seated on the case face; a press class would only move the pair to outside_band |
| | pitch output x Stage 5 sleeves (R / L) | 0.0 mm | TOOLING Q3, as above |
| | core front x L shoulder pitch C047 case | 0.994 mm | TOOLING Q11: static clearance between the loose band's 0.8 mm end and the 1.0 mm pair radius; line in pelvis_form.bom.yaml |

### Fasteners: screws, driver_access, press

| Check: count | Item | Value | Class |
|---|---|---|---|
| screws: screws_with_gap_over_0p05mm 18 | 14 A9 M3x4 (Stage 5 arms on the roll horn / idler, R / L) | +0.2 mm | BY-DESIGN: the arms' running fit RF5_RUN_FIT 0.2 to the horn / idler faces, closed by the screws; in the Stage 5 notes (TOOLING V3 for a band) |
| | 4 hip-piece mount M3x10 (front / back, R / L) | +2.6 mm | BY-DESIGN / TOOLING V2: the sleeve runs through the bracket arm's floor to the nut (steel-only stack); the floor is not a clamp layer; in the hip piece's notes |
| screws: screws_with_engagement_shortfall 8 | A13 pitch horn M3x12 (4) and A9 M3x4 (4) | 0.001-0.002 mm | TOOLING V18: under the check's own resolution |
| screws: mount_hole_faces_with_unused_holes 14 | STS3250 case ear faces: 2 of 4 per face (4 faces) | 2 holes open per face | BY-DESIGN: the plates' upper edge is cut back under the swept Stage 5 arms; new line in the STS3250 case entries |
| | STS3250 idler -y face 3 of 4, idler centre hole (R / L) | 1 + 1 open | BY-DESIGN: idler-y.3 lies on the rear stub's slot path (rf5_stub_slot); new line |
| | ST3025 hip pitch case+z 3 of 7, case-z 0 of 4 (R / L) | 4 + 4 open | BY-DESIGN: the yaw bracket grips the case on its horn-end face only (kit departure); bracket FEM min p99 strength ratio 1.56; new line |
| | ST3025 hip pitch output centre hole (R / L) | 1 open | BY-DESIGN: the servo's own horn screw; new line |
| driver_access: screws_with_obstruction_within_tool_length 10 | A14 yaw M3x14 _1 / _2 (R / L) | 186-187 mm3, 7.25 mm from the head | TOOLING Q13 / V15: judged on the finished body; a 2.5 mm ball-end key at 25 deg reads 0.0 mm3 |
| | A14 yaw M3x14 _3 (R / L) | 110.8 mm3 at 27.2 mm (Stage 5) | TOOLING Q13: Stage 5 goes on after the yaw screws; ball-end at 15 deg 0.0 mm3 |
| | A14 yaw M3x14 _0 (R / L) | 79.5 mm3 at 9.75 mm (pitch case) | see driver_access at its step, below |
| | hip-piece back M3x10 (R / L) | 0.67 mm3 at 36.4 mm (Stage 5) | TOOLING Q13: driven at s064, before Stage 5 |
| driver_access: obstructed_at_best_ball_end_tilt 2 | A14 yaw M3x14 _0 (R / L) | 11.8 mm3 at 15 deg | see below |
| driver_access: screws_whose_path_a_body_shell_covers 30 | shells go on last | listed apart | BY-DESIGN: covered_later_by |
| press: sleeves_with_support_below_90pct 4 | Stage 4 front case-ear sleeves (x 45.75 / 66.25, z 161, R / L) | 84.2 % spacer support | TOOLING Q8: the case's ear boss stands 1.2 mm proud inside the 10 mm support disc; a stepped spacer fits; in the Stage 4 notes |
| press: old_post_model 80 / 56, parts_measured_from_own_mesh 8 | superseded fixed-post model; mesh-only parts | informational | TOOLING Q10 |

### Print: overhang, bed, walls, small_features, elephant_foot, holes, slicer

| Check: count | Item | Value | Class |
|---|---|---|---|
| overhang: parts_with_support_on_mating_faces 2 -> 0 (`stage4-roof`) | R / L thigh roll-flip (Stage 4): the key pockets' lower walls | 58.6 -> 0.0 mm2 | DEFECT, fixed (see Defects) |
| overhang: bridges_over_limit 2 | pelvis_core_back: two near-level ceilings 0.67-0.68 mm over the bed round the neck opening (chest top) | spans 70.7 / 51.6 mm (limit 40), 757 / 759 mm2 | BY-DESIGN: the slicer supports them (tree, 32.2 g of 109.3 g), nothing is bridged; a level bed cut was tried and taken back (d0cf87b40); new line |
| overhang: floating_ceilings 88, parts_with_beyond_limit_area 14 | teardrop roof flats (1-1.2 mm), closed curved shells | per part in the notes | TOOLING Q5 / BY-DESIGN (shells need support, M-9hgvsd) |
| bed: parts_with_small_islands 2 | R / L hip piece (cheek shell): 1 island | 0.54 mm2 | BY-DESIGN: no direction gives a flat (3000-direction search: none over 43 mm2 with the centre of mass inside); in the hip piece's notes |
| bed: specks_under_line_width_sq 1 | pelvis_core_front by the neck opening | 0.062 mm2 | BY-DESIGN: a facet of the skin's crown in the first layer; new line |
| bed: sharp_contact_corners 110, parts_com_outside_contact 6 | rim strips, seam cuts, shells on support | per part in the notes | BY-DESIGN (documented per part) |
| walls: parts_with_walls_under_2_lines 2 (`stage4-roof`) | R / L thigh roll-flip: the lateral knee cheek, 1.25 mm by design (2 lines of the 0.6 nozzle + 0.01), reads 1.205-1.21 mm where the rounds of its outer face run in at the lower corners (x 73.15, y 16.0 / -8.4, z 138-140) | 1.214 mm, 1.7 mm2 | OWNER: thicken the cheek 0.06 mm (`RF_SHELL_CLEAR` 0.42 -> 0.36) or count readings in a round's taper as edge readings (check); the front-pocket defect behind it is fixed |
| walls: parts_with_edge_readings_under_2_lines 10 | readings off fillets, chamfers, wedge tips | reported apart | BY-DESIGN / informational |
| small_features: z_steps_under_layer 2 | R / L hip piece: two flat facets of the cap ceiling's crown (x 77.8, y 2.0, z 254.4) | 0.002 mm step, 0.0 mm2 overlap | BY-DESIGN: mesh facets of a curved face; new line |
| small_features: thin_tops 12, near_level_facet_pairs 2287 | crowns of curved faces, facets within 1 deg of level | informational | TOOLING Q10 |
| small_features: parts_with_support_on_part 10 | shells and connectors with support on their own faces, none on a mating face but Stage 4 above | per part | BY-DESIGN (shells, M-9hgvsd) |
| elephant_foot: parts_with_mating_bed_edge 6 | yaw brackets, Stage 4, core halves | 0.0 mm unchamfered on every one | informational: TOOLING Q10 |
| holes: horizontal / teardrop / partial bores | 87 horizontal, 44 teardropped with hardware, 41 partial sleeve bores | counts | BY-DESIGN: teardrops by rule; TOOLING V16 (flat-roofed teardrops read as round) |
| geometry: unrounded_chamfer_edges 4 | R / L Stage 4: the two 0.7 mm 45 deg bed chamfers | 8.3 / 7.6 mm long | BY-DESIGN: elephant-foot chamfers on the bed edge at the case face; in the Stage 4 notes |
| geometry: bought_parts_not_audited 12, parts_without_native_step 9 | vendor STEPs; mesh-only shells | counts | informational / TOOLING V1 |
| edges: sharp_edges_free 572, on_mating_faces 520, sharp_corners_free 69, soft_kinks 28 | yaw bracket 66 free (captive-nut pockets), Stage 4 177-179 free, Stage 5 42 free | every one has a job in the builder's sharp_edges_kept (bed + first layer, press lands, mating faces, bore floors) | TOOLING Q1 / V13 / V14: 0 exposed sharp edges by the builders' classification |
| fem: parts_with_setup_not_run 4; fem_setup: printed_parts_without_fem_setup 5, setups_not_checked 4 | thigh shells (setups, mesh only); hip pieces, core halves, accent (body shells, mesh only) | min p99 strength ratios of what ran: yaw bracket 1.56, Stage 4 10.69, Stage 5 3.54 | TOOLING V1: fem needs a native STEP |
| fem_setup: round_or_partial_faces_left_out_of_hole_patches 15 | rounds and fillets are never in a hole patch | informational | TOOLING Q10 |
| heat: parts_in_contact 9, contact_pairs 12 | yaw brackets / Stage 4 on the servo cases (PAHT-CF, 100 C margin to HDT 1.8 MPa); hip pieces 1.0-1.3 mm2 at 0.28 mm off the pitch case (ABS, 14 C); core halves on cell 08 (60 C cell, 24 C margin) | per part | BY-DESIGN (M-9hgvsd: servo contact with heat margin); in each part's notes |
| print_setup: without_native_step 9 | mesh-only shells | count | informational / TOOLING V1 |

## Whole-body checks (`final-body`)

Only the items that name a Hip definition file or a part this task made or changed; the rest are counted by owning
definition at the end.

| Check: count | Item | Value | Class |
|---|---|---|---|
| bom: contains_differs_from_cad 1, contains_size_differs_from_cad 1 | cradle sleeve set (motor_refit.bom.yaml) declared 9 sleeves, the re-cut cradle STEP holds 6: the old centre shells' two post-tab sleeves 3.3 x 2.1 x 7.6 and the low-screw sleeve 4.1 x 3.2 x 4.2 left with them (pelvis_cradle.py RETIRED_SLEEVES) | 9 vs 6 | DEFECT, fixed: the two lines removed, one note |
| bom: entry_matches_nothing 2, quantity_differs 2; assembly: step_after_unknown 2, step_matches_nothing 2 | `robot/body/arm/shoulder_shells.bom.yaml` parts[0] / [1] (`center_front_shell`, `center_back_shell`) and steps final_body:p003 / p005: the centre shells this task retired (the pelvis core replaces them) | 8 -> 0 findings | DEFECT, fixed on `hip` (837262019): entries and steps deleted; nothing pointed at them |
| bom: contains_size_differs_from_cad 1 | chassis sleeve set (torso_screws.bom.yaml): 2 M3 x 4 brass heat-set inserts declared, the STEP models them as tubes 4.0 x 2.45 x 4.0 | 2 | OTHER: Neck (the neck anchor inserts, T-jxshhv); the core posts' 4.5 x 3.2 x 2 sleeves of this task read 8 of 8 |
| bom: connector_without_fem 2 (torso_screws.bom.yaml) | front power-electronics carrier, rear IMU / ADC carrier | 2 | OTHER: Torso |
| assembly: screw_steps_with_obstruction (right_leg / left_leg s004) | A14 yaw M3x14 at their step | 133.6 / 133.7 mm3 straight | TOOLING Q2 / V15: a 2.5 mm ball-end key at 25 deg reads 0.0 mm3 (driver_access tilt sweep) |
| assembly: screw_steps_closed_in_by_later_part (s064, R / L) | hip-piece mount screws, closed in by Stage 5 later | 0.0 mm3 at the step | BY-DESIGN: driven before Stage 5 goes on |
| assembly: part_steps_with_contact_on_path (right_leg / left_leg p013) | Stage 4 rising onto the hanging roll case | 58.8 mm3 at 21.8 mm | TOOLING Q2 / Q4: exact OCC over 0..22 mm below the seat reads 0.0 |
| assembly: part_steps_with_seat_overlap_after_exact (final_body p022 / p020) | core halves on the chassis posts | 0.017 / 0.005 mm3 | BY-DESIGN / TOOLING Q18: coincident faces on meshes; new lines |
| assembly (right_leg / left_leg p030) | shin back cover x shin | 0.001 mm3 | OTHER: Knee (section Knee in build_upper_hip_connectors.bom.yaml) |
| connectivity: contact_only_break_points | chassis -> R / L hip yaw servo case (54 parts beyond: the whole leg) | contact only | OTHER: Torso (the yaw servos' mount screws to the chassis are not seen as screw edges; their entry is section Torso in assemble_complete_fdm_body.bom.yaml) |
| connectivity | pelvis_core_back -> battery cell 08 (3 parts beyond) | contact only | BY-DESIGN: the cell is held between the core's saddle ribs and the cradle; a cell takes no screw; new line |
| neck cowl | the neck section's rear cowl STEP stands 145.8 mm3 into the core back's top and ends 1.86 mm short of the cowl nuts' clamp face | 145.8 mm3, 1.86 mm | OTHER: Neck (already in the pelvis_core_back notes: reshape the cowl or ask for a notch) |

Whole-body findings after this round (`final-body`, 2026-11-30): bom 51 findings (61 before), none naming a Hip file or
shoulder_shells.bom.yaml: assemble_complete_fdm_body 17, ape-proportions build 10, fsr_pucks 6, build_neck_head_connectors
6, shells 4, torso_screws 3, motor_refit 1 (head skin, Neck), build_torso_carriers 1, held_parts 1, foot_screws 1,
ankle_coupler_screws 1. Assembly: the arm steps p022 (elbow C047 case through the battery cradle, 25.6k mm3) are the arm
assembly order's (29.2k on main; the cradle re-cut shrank it). Connectivity: 34 contact-only break points, of them the two
Hip-related ones above.
