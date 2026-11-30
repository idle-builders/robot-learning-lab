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
| `ledger-after` | candidate + fem, library poses, after the fixes of this round | thigh roll-flip (Stage 4) R/L |

## Summary

State on 2026-11-30 (session handed off; nothing landed in main yet). Every count of the `final-*` reports on a Hip
part or a part this task made has a class below. Real defects: 3 found in this round. One is fixed and checked (the cradle
sleeve lines), one is fixed in code but not yet re-measured (Stage 4 front key-pocket walls), and one is open (Stage 4
support on mating faces). The Shoulder section's retired centre-shell entries are open in that section's file. Everything
else is BY-DESIGN (a line in the part's notes), TOOLING (T-qcem3q / T-vftxyn) or OTHER (Torso, Neck, Knee).

**Next steps for the session taking over** (worktree `robot-learning-lab.worktrees/hip`, branch `hip`):

1. Rebuild: `.venv/bin/python -B robot/body/bom/make.py body`. It was stopped while pelvis-core was rebuilding; the
   listing change comes from the edited pelvis_form.bom.yaml notes, so the outputs should come out equal. Stage 4 rebuilds
   because of `RF_KEY_RELIEF_UP_FRONT`.
2. Re-measure Stage 4 R/L: candidate + fem on the library poses (label `ledger-after`). Expected: walls 0 on the thigh
   roll-flip parts.
3. Fix the open Stage 4 defect (overhang `parts_with_support_on_mating_faces`): the key pockets' lower walls sit 0.05 mm
   under the ear bosses' lower faces (front z 154.84, rear z 160.25), so the slicer supports 15.8 + 42.7 mm2 of mating
   face. Bring the pocket floor level with the boss face, or chamfer it 45 deg so it self-supports. Re-measure.
4. Shoulder file (`robot/body/arm/shoulder_shells.bom.yaml`): the centre shells' parts[0]/[1] and steps final_body:p003 /
   p005 are to be deleted, and any `after` that points to them repointed. Agree it with the Shoulder session, or make the
   change on `hip` and tell them.
5. Rerun `final-body` (assembly, bom, connectivity) and update this page in place.
6. Land: `python3 infra/tools/worktree.py land` from the hip worktree. Then tell the Shoulder session (chassis bore,
   centre-shell cleanup) and the Neck session (cowl against the core back: 145.8 mm3 into the core, 1.86 mm short of
   the nut clamp face).
7. Update Idle T-zqs8fr (feedback / outcome). T-r3hc7q still needs a review by another session before T-zqs8fr can be
   claimed.

Open owner check: robot/body/bom/make.py change `compose_changed` (a composing generator reruns when its compose entries
change) is in the branch and was flagged for the owner's review.

## Defects

| Defect | Where | Value | State |
|---|---|---|---|
| Walls under 2 lines under the front key pocket's corner reliefs | R / L thigh roll-flip (Stage 4), x 63.0, y -9.8, z 153.4 | 0.994 mm, 3.6 / 3.5 mm2 | fixed in code (`RF_KEY_RELIEF_UP_FRONT = True`: reliefs up the side walls, 1.44 mm); not yet re-measured |
| Support on mating faces | R / L thigh roll-flip: key pockets' lower walls 0.05 mm under the ear bosses' lower faces | 58.6 mm2 (front 15.8, rear 42.7) | open: next step 3 |
| Cradle sleeve set 9 declared vs 6 in the STEP | motor_refit.bom.yaml | 9 vs 6 | fixed: the two retired sleeve lines removed, with a note |
| Retired centre shells still declared | shoulder_shells.bom.yaml parts[0]/[1], steps p003 / p005 | 8 findings | open: Shoulder section's file, next step 4 |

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
| overhang: parts_with_support_on_mating_faces 2 | R / L thigh roll-flip (Stage 4): the key pockets' lower walls 0.05 mm under the ear bosses' lower faces (front z 154.84, rear z 160.25) | 58.6 mm2 (front 15.8, rear 42.7) | DEFECT, open (see Defects) |
| overhang: bridges_over_limit 2 | pelvis_core_back: two near-level ceilings 0.67-0.68 mm over the bed round the neck opening (chest top) | spans 70.7 / 51.6 mm (limit 40), 757 / 759 mm2 | BY-DESIGN: the slicer supports them (tree, 32.2 g of 109.3 g), nothing is bridged; a level bed cut was tried and taken back (d0cf87b40); new line |
| overhang: floating_ceilings 88, parts_with_beyond_limit_area 14 | teardrop roof flats (1-1.2 mm), closed curved shells | per part in the notes | TOOLING Q5 / BY-DESIGN (shells need support, M-9hgvsd) |
| bed: parts_with_small_islands 2 | R / L hip piece (cheek shell): 1 island | 0.54 mm2 | BY-DESIGN: no direction gives a flat (3000-direction search: none over 43 mm2 with the centre of mass inside); in the hip piece's notes |
| bed: specks_under_line_width_sq 1 | pelvis_core_front by the neck opening | 0.062 mm2 | BY-DESIGN: a facet of the skin's crown in the first layer; new line |
| bed: sharp_contact_corners 110, parts_com_outside_contact 6 | rim strips, seam cuts, shells on support | per part in the notes | BY-DESIGN (documented per part) |
| walls: parts_with_walls_under_2_lines 2 | R / L thigh roll-flip: under the front key pocket's corner reliefs, to the plates' lower edge (x 63.0, y -9.8, z 153.4) | 0.994 mm, 3.6 / 3.5 mm2 | DEFECT, fixed (see Defects) |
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
| bom: entry_matches_nothing 2, quantity_differs 2; assembly: step_after_unknown 2, step_matches_nothing 2 | `robot/body/arm/shoulder_shells.bom.yaml` parts[0] / [1] (`center_front_shell`, `center_back_shell`) and steps final_body:p003 / p005: the centre shells this task retired (the pelvis core replaces them) | 8 findings | DEFECT, open: the file belongs to the Shoulder section. Change needed: delete the two parts entries and the steps p003 / p005, and repoint any `after: final_body:s002` / `s004` |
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

Whole-body findings that name no Hip file: bom 49 of its 61 findings (ape-proportions build 10, assemble_complete_fdm_body
17 (arm and hand rows, fan, hand bushes), fsr_pucks 6, build_neck_head_connectors 6, shells 4, motor_refit 1 (head skin,
Neck), held_parts 1, foot_screws 1, ankle_coupler_screws 1, build_torso_carriers 1, torso_screws 3 above); assembly
steps with a reading in other sections 93 (assemble_complete_fdm_body 32, motor_refit 15, build 12,
build_torso_carriers 8, build_neck_head_connectors 7, arm_shell 6, torso_screws 5, held_parts 2, shoulder_clevis 2,
ankle_coupler_screws 2, foot_screws 2); connectivity break points 32 outside the hip (cells on the chassis, hands, fan
leads, boards).
