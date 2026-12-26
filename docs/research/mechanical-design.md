# Mechanical design: frame, joints, packaging and printable structure

Results for the 50 cm ape (APE0). Every number is a CAD, FEM or simulation measurement. No printed part has been
built, weighed or loaded. The check tool and its per-check results are in `design-checks.md`; the hip shell look and
its references are in `hip-shell-covering.md`; motors, power and electronics are in
`actuators-power-and-electronics.md`.

## 1. Current body (2026-11-20)

The robot is the complete printed FDM body refitted to the locked three-tier servos (owner 2026-11-12, Idle M-zh6fxd).
Its manifest is declared in `body:` of `robot/body/complete_body.bom.yaml`; design checks run on it.

How it was built:

| Step | What | Date |
|---|---|---|
| Four FDM part studies | lower body, 6 stages (`robot/body/leg`); arm, 4 stages (`arm`); neck / head, 4 stages (`neck-head`); torso, pelvis and 9-cell battery carrier, 4 stages (`torso`) | selected 2026-11-02 to 11-06 |
| r1 assembly | the four studies joined (`robot/body/assembly`) | 2026-11-09 |
| Motor refit | r1 refitted to ST3025 / STS3250 / C047 (`robot/body/motor-refit`) | selected 2026-11-12 |
| Roll-flip | hip-roll STS3250 case moved into the thigh, output bolted to the pitch-to-roll connector; roll axis stays at z 190 (owner D-12 / D-13, `robot/body/hip-shell/DECISIONS.md`) | 2026-11-16 onward |
| Ape proportions | upper arm 55.6 → 87.2 mm (elbow and hand 32 mm lower), foot monocoque 60 x 86 → 78 x 112 mm (Idle T-gqwdrn) | 2026-11-19 |

Motor refit changes (2026-11-12, T-jrnxfn; history: the refit report `artifacts/robot/body/motor-refit/report.json` was
compiled by `robot/body/motor-refit/report.py` from stored outputs of the retired per-study sweep and FEM scripts and cannot
be recreated, so both were removed 2026-11-25; the script and these numbers are in git history before that date, e.g. `eb1fccc92`):
- Hip-pitch output faces +4 mm per side (spacing 118 → 126 mm). Knee and ankle output span 37.2 → 51.0 mm. Lower-pelvis
  cells lie horizontally on the midline.
- Printed structure 476.3 → 492.0 g. Leg and arm servos 1,100 → 1,685 g. Model mass 3.830 → 4.495 kg
  (`robot/model/motor-map/README.md`).
- The neck keeps its XM335 pair (owner, M-revtdr). The neck collar lost its front (6,033 → 2,558 mm³) because the head
  skin sweeps through it over neck pitch.

The refit's FEM table (pre-roll-flip connectors, retired evaluator, old material keys) is in git history with the report.
The FEM of the current parts is the shared check, `robot/body/checks/run.py --checks fem,fem_setup`, with each part's
setup in its body definition and the declared datasheet materials (`robot/body/checks/data/materials.json`).

Joint ranges: the refit kept the per-joint ranges. Corner contacts between limbs, or a limb and the body, are
handed to the WBC as self-collision limits (owner, 2026-11-12). The refit's final sweeps listed 47 such contact pairs over
the hip pitch range, 27 over hip roll, 28 over the elbow, 22 over the knee (its `self-collision-limits.json`, written by the
same removed report script; git history). On the current body the `range_sweep`, `collision_sweep`, `clearance` and `fit`
checks count and list these pairs (`other_limb_pairs`).

Open on this body:
- The WBC training plant still uses R3 kinematics; the 4 mm hip shift (and now roll-flip and ape proportions) needs a
  model re-export before the WBC uses the body.
- 18 r1 sleeves were dropped with the old C047 screw positions; the new M2 / M3 holes carry no pressed sleeves yet.
  Every sleeve must be pressable: flat counter face and a path for the heated press (owner D-14, 2026-11-17).
- Front shell lower attachment: two M2 posts at z 257.5 with screw heads on the lower belly (visible).
- Not measured: press-fit retention, bolt preload relaxation, interlaminar fatigue under landing, creep near warm
  servos, harness loops, enclosed-shell battery thermal behaviour.

Baseline for the printed connectors (r1, PAHT-CF dry, min FEM safety factor over load cases), against the sheet-metal
parts they replaced:

| Subsystem | Printed | Sheet metal | Change | Min safety factor |
|---|---:|---:|---:|---:|
| Lower body (12 parts) | 187.6 g | 332.8 g | -44% | 2.86 |
| Arm structure (8 parts, plus 8 hand parts) | 74.7 g | 136.1 g | -45% | 1.65 |
| Neck and head (4 parts) | 28.6 g | 52.7 g | -46% | 2.34 |
| Torso, pelvis, battery carrier (4 parts) | 178.2 g | 251.8 g | -29% | 1.55 |

## 2. Owner decisions that bound the body

- 2026-10-10: the exposed 21-axis "Direct Frame" (selected 2026-10-08) rejected (Idle D-sznrsa). The redesign kept the
  sculpted 50 cm Cove hull as exterior datum and rebuilt the body section by section. The October section selections
  (direct serial hip, double-moving-case neck, foot-fixed-roll ankle, bent-aluminium upper body, symmetric geared
  hand) live in Git tags `design/<study>`; the FDM studies replaced them.
- 2026-11-08: three-tier motor set locked (M-44khpr). 2026-11-12: neck stays XM335 (M-revtdr).
- 2026-11-16: sleek ape silhouette, no outward bulbous joint covers; keep today's hip actuators; two hip shells, each
  covering two axes, with edges as tight arcs about the joint axis; roll motor flipped into the thigh (D-09, D-11,
  D-12, D-13).
- 2026-11-17: finish the whole body design before any training or controller work (M-evsb2n). Every steel sleeve
  pressable (D-14).

## 3. Proportions and joint count

Current: the owner's Cove ape sketch (`robot/shell/sketch/reference/sketch.png`) sets the proportions: tall rounded
torso, outward shoulder line, short legs, brief-style pelvis, broad boots. 22 actuated joints: hip yaw, roll, pitch,
knee, ankle pitch and ankle roll per leg; shoulder pitch, roll, yaw and elbow per arm; neck yaw and pitch; a geared
gripper per hand. The 2026-11-19 ape proportions lengthen the arms and feet (section 1).

What the early screens showed (35-45 cm bodies, 2026-09-26 to 09-30, authored or short-PPO controllers; weak evidence
for ranking, kept for the direction):
- Low shoulders with arms long enough to reach the floor helped floor work most. Feet fixed, deep crouch, target 13 cm
  forward / 10 cm left / 5 cm high: a 45 cm low-shoulder body (shoulder 30 cm, arm 22 cm) reached it; a balanced body
  missed by 3 cm, ToddlerBot (56 cm) by 8 cm, long legs with short arms by 10 cm.
- A waist pitch joint restored far reach but peaked at 38.5 N combined sole force (22.8 N without) and saturated the
  waist actuator on 6.75% of steps.
- The elbow was added on 2026-09-29: a straight 25 cm arm at the 35 cm body's shoulder height would sit about 46 mm
  below the floor. Extra shoulder axes on a straight arm change hand orientation, not reach.
- A packaged multi-axis joint reduces parts, not controlled DOF. Passive or sequential motion is not an actuated axis.

Open: no proportion ranking with a controller trained per body exists on the 50 cm ape.

### Joint ranges against the target (T-h6s4jc, 2026-12-21)

How much range each `playful-ape-t1` move asks for on the RS05 body (`control/wbc/agility/range_needs.py`,
kinematics only; evidence `artifacts/runs/ape0-range-needs-20261221/`). The script tries the library stance grid
with wide IK bounds and again at each range set. On all fours it tries R3 and up to five alternatives ranked by
static pose excess. One alternate rock stance reaches the wide shoulder yaw bound of +130° at four tempos. 55
of 59 target and 32 of 35 held-out moves are measured; the forward walks and bilateral arms are R3 rollouts whose
traces are not retained (7 moves). The stops are the body definitions' and RS05's: hip pitch −85..45, knee 0..95,
ankle pitch ±25, shoulder yaw ±70, elbow 0..95 deg.

| Range set | Changes against today's stops | Moves built inside it, target / held out |
|---|---|---|
| Today | — | 20 / 10 |
| Cheap | ankle pitch to −35, knee to 105, shoulder yaw to ±75 | 33 / 22 |
| Medium | cheap, ankle pitch to −40, hip pitch to −105 | 44 / 26 |
| Full | medium, hip pitch to −115, elbow to 125 | 55 / 32 |

The saved runs also relaxed positive ankle and hip pitch. Rechecking all frames against the original +25° and
+45° stops gives the same counts. Every cheap and medium move also has a saved solution within today's ±70°
shoulder yaw. Only the chest beats and their combinations require extra yaw among the full set's saved solutions.

What each set adds:
- Cheap: the deep squats and rises (knee 4, ankle 9 deg past the stop), turns (ankle about 8), march (knee about 6),
  side rock reach and all standalone side shuffles (0.6 s needs about 1 deg more stance pitch).
- Medium: all-fours drop, bounce and walk (hip 6–18, ankle 8–15 deg).
- Full: all-fours rock and sway (hip 26–28 deg beyond the stop at the listed ankle range) and every chest beat (elbow 118 against 95, shoulder yaw 72 against 70).

Ankle "past the stop" means dorsiflexion with the foot on the floor; a swinging foot tilts instead. The span
prediction matched every built count except today's, where five side shuffles fit in stance but failed leg IK.
Their wide solutions reach −38.1° in swing. The saved first errors just exceed the 0.0005 IK tolerance
(position in metres or rotation residual). The failed builds record neither toe angle nor ground clearance.
The chest beats and squats are authored in joint angles, so they need the range itself; a chest beat
refitted to a 95 deg elbow would remove the elbow from the full set.

Rough CAD cost estimates from the declared stops and earlier sweeps. Actuator travel and clearance at the proposed stops still need verification.

| Widening | Work | Size |
|---|---|---|
| Ankle pitch to −35 | coupler notch extended, boot refit; shin cover sweep extends to −40 (`foot_shell.py` `COVER_BOX`) | about a day |
| Ankle pitch to −40 and beyond | shin back cover rework, possibly the coupler | larger |
| Knee to 105 | shell recut and chamfer; shin meets the knee cheek from 105 (hip-shell F-04) | small |
| Hip pitch to −105 / −115 | Stage 5–6 connector reshape, taller pelvis drum ceiling; F-05 measured 0.55 mm between stages at −90 on the roll-flip design | medium to large |
| Elbow to 125 | recut forearm and upper-arm covers from the wider sweep (`arm_shell.py`), recheck connector clearance and FEM | medium |
| Shoulder yaw ±75 | check stage 3 and yaw case clearance on both sides, recut where needed | small |

Open: the owner's choice between widening (and how far) and refitting the target moves to the body.

## 4. Mass and materials

Current: model mass 4.495 kg with the three-tier servos (section 1). Printed structure 492 g. Battery cells alone
639 g (nine supplier-maximum P50B cells). Nothing weighed.

- Density references: PAHT-CF 1.06 g/cm³ (Bambu data sheet; the checks' material table holds the data-sheet values),
  PETG-CF 1.25, PETG 1.24-1.30, PA12 SLS 0.93, 6061 aluminium 2.71, steel 7.7-8.1, brass inserts 8.3-8.8, TPU 1.12.
  A printed part's real mass needs a weighed sample.
- Datasheet servo mass (e.g. 55 ± 1 g) excludes horns, screws and cable.
- Lesson (35 cm and Direct Frame bodies): a simulator mass that no buildable part owns acts as a free training weight.
  Derive link mass and inertia from the part ledger and re-adapt the policy when it changes. The 35 cm ape compiled
  at 2.27 kg with 1.0 kg of unallocated "structure"; the first 50 cm body had 1.41 kg of its 3.20 kg with no
  buildable owner.

## 5. Hip

Current (right side; left mirrors x): hip yaw axis vertical through (x 59, y 2); hip pitch along x through (y 2, z 219);
they meet at C = (59, 2, 219). Hip roll runs along y through (x 56, z 190), 29 mm below C. The chain is yaw → pitch →
roll (stages hip yaw-to-pitch, hip pitch-to-roll); roll-flip puts the STS3250 roll case in the thigh. The hip shell over it is the open look task
(`hip-shell-covering.md`, Idle T-czv2d8).

- Hip roll is the load driver. In the older single-support sims it reached its rated torque first; in the trained
  tier-3 check it runs at 0.63 rated RMS over the target tape, 0.98 in the worst segment
  (`robot/model/motor-map/README.md`). A stronger roll servo moved the limiter to the stance ankle; the cause is stance
  load and foot placement as much as the motor.
- Yaw swings the pitch servo (45 mm inboard of C), the pitch bracket and the leg under the pelvis: 5 of the 6 worst
  realistic-pose contacts in the hip-shell study are yaw-driven (toes-in climb step: 9,200 mm³ against the battery
  cradle).

Lessons from the October exposed-frame hips (kept short; designs in `design/hip-direct-serial-low-roll`):
- A belt-driven yaw/roll/pitch stack had its vertical yaw spindle intersecting the roll spindle (144 mm³) and the
  pitch-fork bridge (113 mm³) at neutral. A controller that walked 16/16 on that body walked through solid metal.
  Check adjacent stages for interference before trusting a gait.
- Fixed-pose clearance gives no joint limits. A 59-pose grid kept 352-374 hard-part intersection records on every hip
  variant while the saved walk poses were clear. Task-like corridors (right turn ±12 deg yaw / ±4 deg roll) are not
  rectangular ranges.
- Supplier STEP spline datum sat 12.5 mm from the case bounding-box centre, not the 10.11 mm from the drawing: a
  2.39 mm axis error caught in review. Take axes from native frames and supplier solids, not drawings or part names.

## 6. Drive layout

Current (since 2026-10-08): direct drive. The servo case sits on the parent link close to the pivot, the output faces
the pivot, and a short hub bolts to the child. One-to-one belts add no torque. The switch cut hip motor-centre offsets
from 75/86/51 mm to 22/38/39 mm (yaw / roll / pitch) and removed 16 belts.

Not shown: radial and moment load on the servo output bearing, printed seats under cyclic load.

## 7. Knee, ankle and foot

The six-stage lower body (shin, ankle coupler, foot monocoque, thigh, hip pitch-to-roll, hip yaw-to-pitch) uses ST3025
at knee and ankle pitch and Waveshare ST3215 at ankle roll. The foot monocoque grew to 78 x 112 mm (section 1).
The physics comparisons below use the experimental long-arm R3 model and its C047 ankle-roll actuator.

TPU sole candidate 1 in physics (2026-12-09, `cove50-wbc-foot-sole-c1-20261209`; `control/wbc/feet.py`,
`control/wbc/agility/foot_measure.py`). Today's controller on the long-arm R3 body, the sole's collision shape the only
change (117 x 85 mm contact face against today's 112 x 78 mm, same ankle height, mass and friction 0.8), 94 plane
motions and 14 stress motions, each with 16 worlds. The baseline repeat's per-motion changes span roughly ±1 mm
of slide, ±3 N of peak force and ±0.1 mm of margin or lift over the central 80% of plane motions.
- The wider sole holds a planted foot a little better: centre-of-pressure margin p5 1.3 to 2.6 mm (median over
  motions), share of supporting frames with the centre of pressure on the edge 7.8% to 3.8%, planted-foot lift 1.06 to
  0.80 mm. Plane slip (p95 2.2-2.3 mm/s) and friction use (p95 0.41-0.42) changed little. The 1-4 cm hops peaked at
  113-149 N on one foot, up from 103-143 N with the baseline.
- Its inside edge reaches 4.0 mm further inboard. Ground-plane projections of the footprints overlapped in all five
  turns, versus a peak overlap of 4.2 mm2 in two baseline worlds of the clockwise 30 deg/s turn. In that turn, 12 of
  16 worlds fell between 2.88 and 7.02 s. One world fell in the turn with arm display. The baseline had no falls.

TPU sole candidate 2 in physics (2026-12-10, `cove50-wbc-foot-sole-c2-20261210`, the same capsule as c1 apart from
the sole; `control/wbc/agility/foot_overlap.py` for the turns). 118 x 80.5 mm contact face, medial edge at x 18.4 mm
(baseline 17.7, c1 13.75). Its baseline and repeat matched c1's run within the repeat noise. Medians over the 94 plane
motions, today / c1 / c2:
- It holds a planted foot about as c1 does, a little closer to the edge: centre-of-pressure margin p5 1.3 / 2.6 / 2.1
  mm, p50 24.4 / 30.1 / 28.6 mm; edge share 7.8% / 3.8% / 4.7%; planted-foot lift 1.05 / 0.80 / 0.78 mm (worst world
  2.05 / 1.68 / 1.78). Slip at the centre of pressure p95 2.2 / 2.3 / 2.2 mm/s, slide per planted interval 2.4 / 2.3 /
  2.2 mm (worst world 4.7 / 4.8 / 4.5), friction use p95 0.41 / 0.42 / 0.42, one-foot peak 43 / 42 / 42 N, and leg and
  arm tracking error (0.019 and 0.029-0.030 rad) do not change beyond 0.001 rad or the repeat noise.
- Stress tape (14 motions, no falls on any foot): margin p50 18 / 27 / 26 mm, edge share 14.6% / 10.9% / 12.0%; hop
  landings on one foot 103-143 / 113-149 / 116-153 N over the 1-4 cm hops, about 10 N above today on both candidates.
- It still falls in the clockwise 30 deg/s turn: 13 of 16 worlds (c1 12, today 0), first falls at 2.9-7.1 s (c1 mostly
  2.9-3.0 s); none in the other four turns (c1 one, in the turn with arm display). Sole overlap on the ground, per world
  up to its fall, median / worst world: clockwise 24 / 81 mm2 in all 16 worlds (c1 126 / 435 in 16, today 0 / 4 in 2);
  counter-clockwise 30 deg/s 0 / 3 mm2 in 5 worlds (c1 83 / 154 in 16), with arm display 5 / 25 in 14 (c1 139 / 199 in
  16); 45 and 60 deg/s at most 2.2 mm2. Moving the medial edge out cut the clockwise overlap by about a factor of five,
  while the fall count rose from 12 to 13 worlds.
- The overlap moved from c1's mid-medial edge to the medial heel corners of both feet (foot frames: R about x -45 to
  -50 mm, L about -58 mm), with the other foot 1.5-11 mm up; falls come 0.5-0.7 s after the last overlap. Today's heel
  tapers on the medial side: 10 mm before its end its medial edge is 8 mm further outboard than c2's (R foot at x -50
  mm: today -40.4 mm, c2 -48.6 mm), 4 mm further at 15 mm before the end. The remaining overlap was at the heel corners.

Foot candidate 3 in physics (2026-12-11, `cove50-wbc-foot-sole-c3-20261211`, the same capsule apart from the foot).
c3 tapers the medial heel. At R-foot x -45 mm, its CAD edge is at -39.6 mm and its collision edge at -41.3 mm (c2
-48.6, baseline -44.6). Its collision shape joins the TPU sole and lower boot up to 15 mm above ground
(`feet.py build --sole-top`). The sole cells
alone touch the floor as before, boot cells above them carry the boot's outline, which bulges up to 4.3 mm past the
sole on the medial side (R foot y -53 to -54 mm from x +40 to -30 mm, the sole -48.6). c1 and c2 modelled only the
sole, with the much smaller R3 foot pieces above it. Baseline and repeat matched the earlier runs. Medians over the 94 plane
motions, today (this run's baseline) / c1 / c2 / c3:
- Planted foot: centre-of-pressure margin p5 1.3 / 2.6 / 2.1 / 1.9 mm, p50 24.4 / 30.1 / 28.6 / 28.5 mm; edge share
  7.6% / 3.8% / 4.7% / 5.2%; planted-foot lift 1.07 / 0.80 / 0.78 / 0.81 mm (worst world 2.05 / 1.68 / 1.78 / 2.02).
  Slip, slide, friction use, peaks and tracking stay near c2's readings. Stress tape: no falls, margin
  p50 26 mm (today 18), one-foot hop landings 107-150 N (today 105-142).
- All 16 falls in 1,504 plane runs occurred in the clockwise 30 deg/s turn, at 2.9-5.2 s (c1 12 falls in this turn,
  c2 13, baseline 0). The stress tape had zero falls. Sole overlap on the ground is gone outside the clockwise turn (counter-clockwise
  0 / 0 mm2, c2 0 / 3; with arm display 0 / 0, c2 5 / 25; median / worst world) and 0 / 506 mm2 in it (2 worlds, as
  they fall; c2 24 / 81 in 16).
- The logged poses place one foot's collision vertices inside the other's convex pieces on 16-36% of the sampled
  pre-fall frames in each clockwise-turn world. The same check found no vertex penetration in the other turns.
  In 11 worlds the deepest penetration is 0.2-0.5 mm, where the lifted left foot's medial heel at the sole top
  (L frame x -44 mm) meets the stance right boot's medial bulge near its modelled top (R frame x -26 to -30 mm,
  y -52 mm). The heel taper reduced sole overlap. The lower boot's medial bulge still interferes in the clockwise
  turn, and the model uses R3 pieces above 15 mm. The owner selected c3 for the body and assigned the turn to control.

The archived FSR load summaries included unconverged pressure fits. Across the 94 plane motions, 43,646-43,688
supporting foot-frames per baseline and 44,616-47,327 per candidate had no converged fit. Updated measurement code
reports that coverage and estimates each site's load only on fitted frames. The archived load percentiles and
zero-load shares cannot establish the FSR loads for the printed foot.

Lessons that still apply:
- Foot shape steers the gait. Changing only the sole in simulation moved a learned walk's yaw from +0.055 to
  +0.258 rad and worst lateral drift from 0.98 to 1.22 m over 8 s (same policy, 16 worlds). Soles must match CAD
  before a gait is judged.
- Static sole clearance does not measure contact release. Lifting the swing ankle +0.10 / +0.20 rad gave +3.3 / +7.0 mm
  static clearance, but natively the lowest corner stayed 0.6-0.9 mm below the floor and stance slip reached 42-48 mm.
  Sole-centre height misleads the same way: the foot pivots on its lowest corner.
- A stronger ankle moves the limiter instead of removing it (ankle ST-3215 → ST-3250 lowered the any-leg-at-rated
  share from 91.8% to 87.6% forward, while hip roll rose from 26.3% to 39.6%).
- Knee case versus stance ankle case: 0.88 mm penetration in single-support release on the old body; static legal
  swing shapes cleared it by 11.6 mm, but the native state did not reach the commanded shape.

## 8. Arm and hand

Current: four-stage FDM arm (shoulder pitch-to-roll, roll-to-yaw, upper-arm yaw-to-elbow, forearm elbow-to-wrist),
STS3250 at all four arm joints, symmetric geared gripper (8 hand parts). Upper arm lengthened by 32 mm (section 1).
FEM loads: 1.5 kg reach up to 4 kg at 1.5 g recovery, 6 kg at 1 g support.

Lessons from the older XL330-jaw hand (2026-10-09/10, 20 mm, 6.25 g floor cube), carried into the geared hand:
- Aperture alone does not make a pinch. The old jaw closed to 20.135 mm on a 20 mm cube (0.135 mm clearance, no
  compression margin); the forearm frame intruded into the jaw opening; 0 of 916 two-jaw contacts were clean.
- Pad contact height and opposing flat side faces set the grasp. Score a hand on side-face location and entry clearance
  before training a closure.
- Arm mass is a small COM lever for this body: moving both arms toward the swing side shifted the COM by tens of mm,
  not enough to unload the stance hip alone.
- A shoulder-yaw coupling once had screws at 30 mm spacing, not the 46 mm the slope arithmetic assumed. Check axes
  from native frames.

Open: the geared hand has not been tested on a floor cube; servo duty at the gripper.

### Hand redesign: one servo, three fingers (T-zv3tby, 2026-12-07)

The owner rejected the geared gripper's look as bulky and not round, and noted that it has no defined servo. They asked
for three fingers closed by one servo, with the servo allowed in the forearm. The concept study is
`robot/body/hand/concepts.py`. Its renders and `report.json` go to `.cache/work/hand-concepts/`.

Starting points (survey 2026-12-07, read from the sources):
- [Yale OpenHand Model T](https://www.eng.yale.edu/grablab/openhand/model_t.html): one servo drives 4 fingers through a
  pulley/whiffletree tree. It holds 10-13 N. Spectra line runs over steel guide pins, because the line cuts printed
  plastic.
- [NASA three-finger hand](https://www.techbriefs.com/component/content/article/29527-npo20907): one winch, about 5 cm
  across. Each flexor ends in a series spring.
- [BRL/Pisa/IIT SoftHand](https://arxiv.org/abs/2206.12655): one motor, rubber-band return. 5.5 N per finger.
- No single-servo hand was found on InMoov, Poppy, Robotis OP3, Berkeley Humanoid Lite or Microduck. No published robot
  fist is built for knuckle-walking loads.

Rules carried into the concepts:
- An equal-arm whiffletree gives the thumb T/2 and each finger T/4.
- Every bend in the tendon path is a free pulley or a steel pin. The capstan loss is about 15-30 % per 90° over a fixed
  pin, with μ 0.10-0.22 for UHMWPE on steel.
- Fist load in the closing direction ends on hard stops. A tendon only pulls, so the servo stays unloaded. Only loads
  that open the fist reach the drive.
- Keep the thumb tucked above the knuckle pad.

Concept numbers (statics and volume estimates, servo STS3032):

| Concept | Wrist to fingertip | Wrist to fist bottom | Hand mass | Inertia about the elbow | Finger force, rated / stall |
|---|---|---|---|---|---|
| A: palm servo, linkage | 82.3 mm | 50.9 mm | 61.7 g with servo | 0.92 g·m² | 1.4 / 4.2 N |
| B: forearm servo, tendon | 66.3 mm | 34.9 mm | 36.8 g | 0.54 g·m² | 1.0 / 3.0 N |
| C: forearm servo, linkage | 66.3 mm | 34.9 mm | 38.4 g | 0.56 g·m² | 1.4 / 4.2 N |

- Inertia about the elbow includes the servo.
- Finger force is per finger, at 25 mm.
- For reference, today's hand prints 35.4 g solid and has 0.41 g·m² about the elbow without its servo. It is 42 x 39 x 41
  mm.

The owner chose B (decision M-w37qdv). The detailed builder is `robot/body/hand/hand.py`, defined in `hand.bom.yaml`
(2026-12-08, owner accepted the rendered candidate):
- Printed: wrist piece (palm_lower) and paw, two fingers of 20 + 13 mm, a thumb of 10 + 7.5 mm, the whiffletree; 33.6 g
  per hand.
- Pins and springs: finger knuckles on 3 mm dowels and 3 mm torsion springs; finger middle joints and both thumb joints on
  2 mm dowels and 2 mm springs.
- Lines run in channels through the middle of each phalanx. Moment arms are 3.9 / 3.3 mm (finger) and 3.3 / 3.3 mm
  (thumb).
- Line taken up open to fist: 10.4 mm per finger, 7.9 mm for the thumb. The whiffletree's finger end rises to z 132.7
  under the deck at 133.2.
- FEM, hand envelope plus jam and stall cases: lowest p99 strength ratio 4.65, the whiffletree at 88 N servo stall.
  Distal phalanges are 6.5-8.3; the palm parts are above 44.
- The thumb tip and the finger knuckles pass through windows in the back of the paw while closing. Keeping them inside
  would need a fuller paw back of about 2 mm.

Rework, 2026-12-09: the owner found that this hand had no open pose (it rested closed and folded further in) and that the
thumb was small next to the fingers. The changes:
- The hand rests open and closes to a fist. The rest pose is finger -25°, thumb -40°, which gives 49.8 mm between the
  finger tips and the thumb tip. The fist is finger 90° / 90°, thumb 95° / 95°.
- The thumb is 16 + 11 mm and thicker (decision M-jwv8dw). Printed mass is 34.2 g per hand.
- The line travel open to fist is 13.0 mm (finger) and 13.3 mm (thumb). That does not fit under the deck, so the
  whiffletree became a floating triangle plate in stage 4's hollow column: the thumb line at one corner, the finger lines
  at the other two, the main line at the weighted centre (thumb T/2, each finger T/4). The plate is 4 mm thick and lifts
  13.1 mm, to 0.57 mm under the redirect pin.
- Each digit line bends on a 3.0 x 2.1 steel sleeve in the wrist deck and rises through a 1.2 mm hole in stage 4's floor.
  The main line turns over a 2 x 28 mm steel dowel across the column and runs out through its outer wall to a 3.95 mm
  spool. That spool turns 190.5° open to fist.
- The STS3032 is upside down beside the column under the forearm cover. Its ears rest on two shelves on stage 4, held by
  M2x8 screws from below into nuts on the ears. Each ear's outer edge is cut back 3.35 mm.
- The forearm cover is 3.2 mm fuller on its outer side and slightly squarer there (decision M-5cbnxa). The servo case
  clears the cover by 0.57 mm at its closest corner.

FEM, lowest p99 strength ratio per part:
- Plate: 1.53 at servo stall (111 N on the main line; 3 mm gave 1.08 because the knot recesses left 1.8 mm). At rated
  torque the line pulls about 37 N.
- Spool: 4.81 at stall. Phalanges: 9.05 (thumb tip, 20 N jam) and up.
- Stage 4 with the shelves and line holes: 1.59 at the 1.5 g recovery load, against 1.58 on main without them. Its
  load cases do not include the servo's own reaction.

Remaining readings (hand section and forearm, candidate checks):
- Both PETG-CF covers sit 0.6-1.8 mm from the servo case (no contact). The heat check rates the case at 70 °C against
  PETG-CF's 68 °C HDT: a margin of -2 °C on 4 pairs. Stage 4 (PAHT-CF) carries the servo with a 100 °C margin.
- The two servo shelves add 41 mm of sharp edges on stage 4, because OCC crashes when rounding their joins. They also
  leave a 0.1 mm crevice of 0.7 mm² that fuses when printed.
- The servo envelope has no vendor STEP (2 geometry readings).
- The front ear screw lies within the 4 mm selection ring of the front cover, which goes on later. The real gaps are
  1.7 mm (head) and 1.5 mm (nut).

Inline ST3215, 2026-12-10: the owner questioned the STS3032 (not in the catalog, needs a 6 V buck adapter) and its
place beside the column, and chose a catalog Waveshare / Feetech ST3215 12 V standing inline in the forearm as structure
(decision M-95qqe6), output end up (M-9bbkmy: turned over, its spool would cross the cover where it narrows at the wrist,
by 1.5-4 mm). The shared layout is `robot/body/hand/drive_layout.py`:
- Stage 4 keeps its elbow fork and holds the servo's top end: two frames, each with two tines on the case's upper M2
  holes either side of the horn or idler, and a front beam that carries the two 3 mm turning pins. Its column is gone.
  A new part, the wrist block, holds the case's bottom end on four legs. It carries the palm's four wrist holes and the
  four forearm cover mounts that the column carried before.
- The spool is on the aluminium horn: an M3 centre screw into the shaft and two 2.5 mm dowels in horn holes (since
  2026-12-26, T-9rxe6h, four printed pegs 2.4 × 2.2 mm in the four horn holes; local strength ratio 4.1 at the 111 N limit
  held by the pegs alone, about 0.8 at the servo's full stall, as with the dowels: the torque limit must be set). The review
  added a 4.5 × 3.1 × 3.5 mm compression sleeve under the screw head. The main
  line winds on r 5 and turns 150.5° open to fist. It turns along -x round pin A and down round pin B to a two-bar
  whiffletree in the gap in front of the case. Bar 2 carries the thumb and bar 1, which carries the two fingers. The
  111 N FEM load corresponds to 0.555 N·m on the 5 mm spool. The ST3215 is rated at 0.98 N·m and stalls at
  2.94 N·m (588 N ideal line tension at stall). The servo's percentage limit needs to be calibrated against
  measured line tension before relying on the FEM load. [Waveshare ST memory table](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation)
- Each digit line bends on its deck sleeve and rises through the palm's flat top ring. The thumb bore continues through
  the ring. The finger bores end at the deck's top, and one box above them (1.6 mm clear of each line along x and to the
  front, 1.8 mm behind) lets the 3 mm sleeves press through from above. The palm's FEM fill (gmsh) is fragile here: at
  mesh size 0.9 mm every box wide enough for the sleeves failed every surface rung (overlapping facets, with no thin wall
  or self-intersection to show), so the palm meshes at 1.0 mm. The thumb sleeve is at x 145, 1 mm in from its bar hole,
  so its line clears the wrist block's front pad.
- Stage 4 prints on its horn cheek's outer face. Upright, its bed contact was 2.7 mm² in four islands; on its side it is
  397 mm² in one.

Against the STS3032 layout (commit da8a9c46f), with the same hand and fuller cover. The ST3215 column is after the
review edits; its stage 4 and wrist block loads now include the fingers and thumb (lowest point z 75.9 mm instead of the
palm at z 104.15 mm). The STS3032 layout was not rerun with that load, so its stage 4 figure is on the old palm-only load
(the ST3215 layout read 1.60 on that same load).

| | STS3032 beside the column | ST3215 inline |
|---|---|---|
| Servo | 20.6 g + 6 V buck adapter, stall 0.44 N·m at 6 V | 55 g, 12 V bus, rated 0.98 / stall 2.94 N·m |
| Printed forearm end | stage 4 18.45 g | stage 4 10.65 g + wrist block 7.5 g |
| Stage 4, p99 strength ratio at 1.5 g recovery | 1.59 (palm-only load) | 1.42 (layer normal x, layer ratio 2.32) |
| Whiffletree at 111 N on the main line | plate 1.53 | bar 2 1.42, bar 1 4.67 |
| Spool | 4.81 | 8.26 (with its steel sleeve) |
| Wrist block | (stage 4's column) | 10.4 |
| Palm | above 44 | 63.8 |

Remaining readings (hand section and forearm, candidate checks):
- Case screw depth (2026-12-11). No source publishes the tap depth of the case's M2 holes: not Waveshare's FAQ, wiki or
  2D drawing, and not Feetech. The vendor CAD draws them 1.4 mm (horn side) and 2.8 mm (idler side) deep, which real
  screws contradict. The SO-101 arm ([SO101 Assembly.step](https://github.com/TheRobotStudio/SO-ARM100/tree/main/STEP/SO101),
  the same SCS215 case CAD, holes drawn 1.4 / 2.8 mm) fastens its motors with M2x6 ([LeRobot SO-101 assembly](https://huggingface.co/docs/lerobot/so101)).
  Measured along each covered hole in that assembly, the plate under the head is 2.0 mm (base motor, 0.46 mm off the case)
  and 2.2 mm (gripper motor, 0.11-0.24 mm off). So its M2x6 tips reach 3.54-3.69 mm into the case, 0.7-2.1 mm past the
  drawn bottoms, on an arm built many times. Our M2x6 screws have 1.0 mm head pockets in the lateral tines and 0.5 mm pockets
  in the medial tines and legs. The tips reach 3.25 mm into the case at those six holes and 3.75 mm at the two 2.0 mm lateral
  legs, where the heads sit on the surface. This measures penetration past the opening. Usable engagement remains unknown.
  Before, M2x8 screws reached 4.25-4.75 mm on six of the eight holes.
  Rebuilt and checked: every head sits flat on its sleeve; stage 4 (p99 strength ratio 1.42) and the wrist block (10.4)
  are unchanged; the pockets leave a rim of 0.87-0.98 mm (1.4-1.6 lines) round them, 0.5-1.0 mm deep and off the load path.
  [Waveshare ST3215 mounting FAQ](https://docs.waveshare.com/ST3215_Servo/FAQ)
- Old gripper and the arm's hand load (2026-12-11). The assembler no longer makes the geared gripper's fingers or their opening
  joints (6 BOM findings gone); its palms, case and bushes stay as reference geometry for arm_shell.py and shoulder_clevis.py and
  are removed by the hand's compose entry. The upper-arm FEM setups put the hand tip at the box of the parts they name; with the old
  fingers gone they had fallen back to the palm bottom (z 104.2) instead of this hand's fingertips (z 75.9), 28 mm short. Pointed at
  R_finger_* / R_thumb_*, recovery 4 kg x 1.5 g p99 strength ratios (PAHT-CF, right side): shoulder stage 1 1.36 -> 1.26, stage 2
  8.69 -> 8.47, stage 3 6.42 -> 5.98; stage 4 already used the fingertips and stays 1.42. The arm pose regions now include the
  fingers and thumb and a fist pose; at the fist the thumb's two segments touch 0.7 mm3 at the end of its declared range.
- The forearm geometry audit counts one dead-end branch in stage 4's z slabs (174-218 mm): the tine tips, where the case
  screws bring the load in.
- Stage 4 and the wrist block keep sharp edges where OCC rounding failed or left open fillet loops that gmsh could not
  mesh: the legs' tangent hull, the pads' joins to the block's top, the well's long floor edges.
- Bar 1 is 2.0 mm thick round 1.2 mm line holes, which leaves 0.4 mm walls. Printed with layer normal y, they are top
  and bottom skins, not perimeters.
- Both covers sit 2.8-2.9 mm from the ST3215 case (0.6-1.8 mm from the STS3032). The heat check still rates the case at
  70 °C against PETG-CF's 68 °C HDT: a margin of -2 °C on 4 pairs, as before.

## 9. Neck and head

Current: four-stage FDM neck and head (neck root cradle, yaw-to-pitch L-link, pitch-to-head cradle, head sensor /
compute carrier), two XM335, 28.6 g printed, min safety factor 2.34 (r1). Front camera window, torso neck recess,
underside service opening and tool bores are owner-accepted look and service choices.

Service-access lessons (older head, 2026-09-18/20):
- A 5.5 mm open-end wrench has a 13.4-15.1 mm head; M3 nuts 10 mm apart need side entry from outside.
- A CAD screw head without a socket proves no driver access. Measure the swept path of the real tool; the shared
  `driver_access` check now does this per screw.

Open: servo output bearing capacity under head loads; cable loop through neck motion.

## 10. Torso, pelvis and battery carrier

Current (2026-11-06, refit 2026-11-12): 7-cell honeycomb torso spine with hip / shoulder / neck tower; pelvis column
with the battery retention lid and 6-bolt waist U-clevis; front power supervisor and precharge frame; dorsal body-IMU
and foot-ADC carrier. Nine 21700 cells (3S3P) with nine 6063-T5 fin strips, two-piece centre shell plus chest
indicator. 178.2 g printed (r1), min safety factor 1.55 (1 g upright, 3 g gait, 6 g fall, multi-limb stall). The refit
lays the lower-pelvis cells horizontally on the midline. A lumped 12-node thermal model existed
(torso `thermal_evaluate.py`, removed 2026-11-25; the `heat` check keeps its HDT margin); enclosed-shell thermal cycling under gait is not measured.

## 11. Packaging facts for the selected servos

Prices, ratings and duty are in the actuator topic; these are the facts that shape the frame.
- ST3025 (fast leg tier): 40 x 20 x 40 mm, 124 g with wheels. STS3250 and C047 (strong and light tiers): 45.2 x 24.7 x
  35 mm, 74.5 g and 55 g.
- Shaft datum: the Feetech output is normal to the broad 45.2 x 24.7 mm face, about 10 mm from the case centre by the
  drawing, 12.5 mm by the supplier STEP. Several early cases were rotated as if the shaft left the long side.
- Brick servos are off-centre about their own axis (shaft 10 mm from one end: 9-14 mm off-centre, r 31-37 mm swept),
  and U-brackets reach r 48 (pitch) and r 67 (roll). Round joint covers must be sized for that sweep.
- Shell references (Cove redraw at 500 mm): 319.9 mm wide, 137.1 mm deep, 2 mm skin; open interior torso
  210 x 101 x 165 mm, thigh 70 x 72 x 134 mm, shin 55 x 52 x 97 mm.
- Direction kept from the 2026-10 shell-fit study: keep the exact motors, rotate and move cases inside their parent
  link, redesign the cover topology, and add transmissions last.

## 12. Clearance: CAD versus physics

The learning body, the CAD body and the hardware agree only where they are explicitly joined.
- Old collision proxies let an elbowed 35 cm ape stand on one foot with arm-thigh contact in 297 of 300 frames
  (5.36 mm penetration). A corrected proxy plus a self-collision cost removed it.
- Joint spacing alone broke an adapted walker: forward 0.3 m/s for 4 s went from +1.07 m to -0.15 m, and left-step
  foot clearance from 35.5 to 7.2 mm. A policy must be re-adapted for every body change.
- A catalogue torque-speed envelope cut an ideal-servo walk from 3.45 to 1.48 m in 8 s; 50 more PPO updates under the
  envelope restored 2.56 m. Train with the motor envelope in the loop.
- All CAD checks are sampled poses. Continuous swept-volume clearance and coupled corner cases remain open.

## 13. Printable structure

Current: home FDM (Bambu X2D, PAHT-CF or PETG-CF) with pressed-in 304 stainless compression sleeves and metal screws.
Print setup, material limits and printability results are in `design-checks.md`.

- Layer direction and moisture dominate strength: PA612-CF15 dry tensile 91.9 MPa in XY vs 48.3 MPa in Z (35.6 MPa wet
  Z). Do not infer fatigue or creep from a carbon-fibre label.
- An insert gives threads, not creep resistance in the clamped plastic. Measure insert pull-out and bolt retention on
  the real small bosses.
- Generator method (2026-10-29 shoulder pilot): a conditions-first generator (neural field or density topology
  optimisation, physics in the loop) responded to the load case locally; the direct density baseline had lower
  compliance than the neural family. Literature: topology-derived FDM brackets about 20% lighter at similar
  displacement; CF/PLA FEM overpredicted stiffness by 14-52%. Measure printed assemblies and fixture compliance
  separately. The truss family stays in `robot/body/leg/build_truss_box.py`; the topology family builder is in Git history.

## 14. Open questions, ordered by what changes decisions

1. Printed structure under load: sleeve retention, preload relaxation, interlaminar fatigue at landing, creep near
   warm servos, tolerance stack. No printed part has been loaded.
2. Hip shell over the roll-flip hip (Idle T-czv2d8): a sleek closed shell over 80-85 deg flexion.
3. Simulation model of the current body: hip shift, roll-flip and ape proportions are not in the WBC plant.
4. Hip-roll, knee and ankle duty on a real servo: catalogue ratings only.
5. Continuous swept clearance; thermal and harness routing; the geared hand on a real cube.

## 15. RS05 fit study (2026-12-04 / 05)

The owner asked which joints gain agility from the RobStride RS05 (Ø46 × 47 mm drum, 191 g, 5.5 N·m, about 50 rad/s at
48 V; `actuators-power-and-electronics.md`), and for a CAD body that keeps today's size and look with the RS05 where it
helps. How the polished and the small humanoids package round actuators is in `landscape-and-references.md` section 12.

### 15.1 Which joints gain: per-joint inverse dynamics

`robot/actuators/rs05-fit/per_joint.py` reads `control/wbc/agility/allocation.py` runs: the locked three-tier set, and the
same set with the RS05 on one joint group at a time (actuator-dynamics revision 5: RS05 law at 36 V, rotor about
200 g cm² × 7.75², 191 g at the joint), on the 59 target motions and 41 stress tempos (agility catalogue: hops, 0.2 s
crouch, 0.33 s march, 3.5 Hz bounce, faster arm play), long-arm body. Measures are exact per frame: share of frames past
the actuator's torque-speed line, RMS torque over rated. Grades 0-5 as the tier pick (2.5 at 2 % past the line, 0.7 ×
rated over the tape, 1.6 × rated in the hardest motion). Inverse dynamics of existing references, a lower bound for a
perfect controller; summary in `robot/actuators/rs05-fit/per-joint.json`.

| Joint (today) | Grade today → RS05 | Target motions > 2 % past the line | Stress motions > 2 % | What the RS05 frees |
|---|---|---|---|---|
| Hip pitch (ST3025) | 3.63 → 3.89 | 1 → 0 | 6 → 0 | 3.5 Hz bounce (16 % today), hops 1-4 cm, 0.2 s crouch, 0.33 s march, 0.27 s crouch |
| Knee (ST3025) | 3.92 → 4.15 | 2 → 0 | 5 → 0 | 0.5 s march, 0.4 s shuffle; hops (6-8 %), 0.33 s march (9 %) |
| Ankle pitch (ST3025) | 3.86 → 4.07 | 0 → 0 | 2 → 0 | hops 2-4 cm (3 %) |
| Shoulder pitch (STS3250) | 3.77 → 4.43 | 0 → 0 | 1 → 0 | 2 Hz arm display (25 % today) |
| Hip yaw (C047) | 3.56 → 4.58 | 1 → 0 | 2 → 0 | walk at 1.1-1.5 × tempo |
| Elbow, shoulder roll / yaw (STS3250) | 3.74-3.75 → 4.49-4.81 | 0-1 → 0 | 1 → 0 | one fast arm beat each; the grade gain is mostly heat headroom |
| Ankle roll (C047) | 3.78 → 4.19 | 0 → 0 | 1 → 0 | 2.5 Hz sway |
| Hip roll (STS3250) | 3.40 → 3.37 | 0 → 0 | 1 → 0 | 2.5 Hz sway, but its tape heat stays at 0.39 × rated: low-speed torque, where the 1:345 brick is as good |

- The locked set already carries the target tape: every joint grades 3.4-3.9 and at most two target motions per joint
  run more than 2 % of their frames past the line. The RS05's gain is headroom: the faster stress tempos and hops, which
  are stress tests and never targets.
- A heavier RS05 costs the other joints little: the worst knock-on is +0.01 to +0.03 × rated RMS (hip roll after a leg
  swap, hip pitch after a shoulder swap).
- With the four joints together (`tier3-rs05-legs-shoulder`): hip pitch 3.82, knee 4.05, ankle pitch 4.01, shoulder
  pitch 4.44; hip roll 3.27 (from 3.40, the added mass); model mass 4.58 → 5.21 kg (+0.64 kg).
- The gain needs the 36 V line: on 6S the RS05 is weaker at low speed than the STS3250 at hip roll and leaves target
  motions past the line at hip pitch (first screen, `joint_benefit.py`). An RS05 body needs a 10S pack, a 12 V converter
  for the remaining Feetech joints and a CAN bus.
- Picked for the CAD: hip pitch, knee, ankle pitch (needed with the other two for hops) and shoulder pitch (torso-mounted:
  its mass does not swing). Left on bricks: hip roll (no gain), hip yaw (walk tempo only), ankle roll and the distal arm
  joints (one stress tempo each, 136 g more at a limb end).

### 15.1b All fours and the elbow (2026-12-05)

The target's 16 all-fours moves were in 15.1, but no faster all-fours tempo was, so the elbow was never pushed the way the
legs were. `library.py --catalogue knuckle-stress` adds faster versions from the same generators (stress tests, never
on a training tape): knuckle walk 0.6 / 0.5 / 0.4 s, drop 0.35 / 0.3 s, rock 2.5 / 3 Hz, sway 2 / 2.5 Hz, bounce 3 / 3.5 Hz.

- The elbow limits all-fours walking. On the target tape it is the worst joint of the 0.8 s knuckle walk (4.7 % of frames
  past its line) and its heat climbs 0.18 → 0.67 × rated from the 2 s to the 0.8 s walk. At 0.6 / 0.5 / 0.4 s it runs
  8.1 / 8.0 / 7.5 % past the line at 1.1-2.1 × rated; every other joint stays within its line.
- The four RS05 joints of 15.1 do not change that (elbow still 7.5-8 %). With the elbow as well, the walk stays within 2 %
  down to 0.5 s; hip yaw is next (1.0-1.9 %, 2.4 % at 0.4 s). Fast drops are limited by shoulder pitch and hip pitch,
  which the four already fix; those drop references also ask 13-22 % of body weight more than the floor can carry.
- Cost on the target tape: model mass 5.21 → 5.45 kg; elbow grade 3.83 → 4.58; other joints −0.04 to −0.10 (shoulder roll
  3.75 → 3.65, shoulder pitch 4.44 → 4.34, hip pitch 3.82 → 3.74, hip roll 3.27 → 3.23).

The RS05 elbow was built (15.2) and dropped: its drum made the arm up to 10 mm fuller at the elbow corners, and the owner
judged it too big for the look (2026-12-05). The 0.5 s knuckle walk is a stress tempo, not a target; today's STS3250
carries all target motions (elbow grade 3.83) and knuckle walking at 1 s. `ELBOW_RS05 = True` in the builder rebuilds it.

### 15.2 The RS05 body (`robot/body/rs05/rs05_body.py`, study `ape0-rs05-body`)

A variant manifest of the selected body (`artifacts/robot/body/rs05/assembly-parts-rs05.json`); nothing in the selected
body changes. Each RS05 sits coaxial on its joint axis, case on the parent link, output on the lateral face.

- **Gripped from two sides, like today's horn + idler.** The case is held on its back face (4 × M3 on r 19.25) and its
  housing ring (8 × M3 on r 20.75). The ring is flush with the output flange at the STEP's z 30.5 (flange r 15, ring from
  r 17.5), so a ring cheek passes the driven hub with 3 mm radial clearance. The flange carries 6 × M4 on r 12 and three
  Ø4 dowels on Ø19 (the drawing's "spigot dia 19" is that dowel circle). The driven link's second side runs on a Ø8 idler
  pin pressed into the case cheek on the back face (the RS05 has no rear output).
- **Connectors on the design kit:** hip yaw-to-pitch Y (today's yaw hub on a column into a U about the drum, the bar
  behind the drum), hip pitch-to-roll Y (flange hub, plate down the roll horn and idler arms), thigh H (today's roll cage
  on two knee-drum cheeks), shin H, ankle coupler U, shoulder bracket U and flange hub. Where a mount is unchanged (yaw
  horn, roll servo, foot-roll servo) today's connector region is kept as is.
- **Joint changes, each measured:** hip pitch axis +7 mm and hip roll axis −5 mm, because the roll case sits right under
  the hip drum (its top corner rises 15.6 mm over the roll range at 12 mm from the roll axis); hip drum face at x 66 so
  its inner end swings clear of the midline cells over yaw ±40; shoulder pitch axis +12 mm so the drum clears the dorsal
  cells (they stand on the battery cradle and cannot drop). Standing height and leg length are unchanged; pitch-to-roll
  goes 29 → 41 mm.
- **Shells keep today's look:** thigh and shin covers are today's, pushed out only where a drum needs room (radial growth
  field, smoothed: thigh up to 6.5 mm, shin up to 10.6 mm, mostly front and back at the knee and the lower shin); the
  shin covers get a cut-in for the grown thigh over the knee range. The hip cheek is today's rim on a sleeve coaxial with
  the hip drum, cut only where the Y and the roll case pass: the hip reads as a round joint under the pelvis. The chest
  is unchanged outside; inside, the spine chassis and front power carrier are cut around the shoulder drums.
- **Clearance** (`robot/body/checks/run.py --manifest` on the variant, 151 leg poses and the arm corners, both sides): new
  overlaps 0.7 mm³ (shin back cover × thigh at knee 95) and 0.1 mm³ (each drum × its own output, split surfaces); the
  torso keeps only the four static contacts today's body has. The RS05 elbow (dropped) measured at most 1.2 mm³ (forearm
  connector × upper-arm cover at elbow 95).
- **Movement at each set's top tempo** (`robot/actuators/rs05-fit/motion_clips.py`, kinematic playback on both CAD
  bodies, owner 2026-12-05: no learned movement): fastest tempo whose worst joint stays within 2 % of frames past its
  line, today → RS05: knee bounce 2.5 → 3.5 Hz, quick crouch 0.35 → 0.2 s, march none (0.5 s at 3.0 %) → 0.33 s, side
  shuffle 0.5 → 0.4 s, arm display 1 → 2 Hz, hop none (6.4-8.4 %) → 4 cm (1.1 %), knuckle walk 1 s (0.5 s only with an
  RS05 elbow, dropped).
- **Elbow (built, then dropped for the look):** the drum lay across the arm on the elbow axis (centre x 139, output medial like today's horn), the upper
  arm grips its back face and ring under today's yaw-horn region, the forearm takes the flange and turns in under the drum
  into today's forearm column. The forearm runs on the flange only: a lateral idler arm (the kit's two-sided rule) made
  the elbow about 12 mm wider. Even so the arm grows up to 9-10 mm at the elbow's corners: seen from above the drum is a
  44 × 46 mm rectangle whose corners reach 31.8 mm from the arm axis, where the rounded 54 mm arm reaches about 24 mm. The
  knee absorbs the same footprint because the leg is 74 mm wide. The owner kept the STS3250 elbow (2026-12-05): the body
  carries RS05 drums at four joints and today's arm.
- Leg width unchanged (the drum lies across the leg where the ST3025 lay); the visible differences are a fuller knee, a
  lower shin up to about 6 mm fuller at the ankle, the round hip sleeve and the flange face beside the pitch-to-roll arm.
