# Movement set from chimp video

Owner reset (2026-12-23): the movements are the requirements; everything else earns its keep against them. The pipeline:
generated chimp clips, then tracked 2D joints (`control/wbc/agility/ape_track.py`), then a copy onto a body, then what
the copy needs (`ape_demand.py`).

## 1. Tracking (2026-12-24)

25 generated side-view clips, tracked with RTMPose-x halpe26 (human model) and ViTPose-b APT-36K (animal model) on SAM
2.1 mask boxes. Mean confidence was 0.55-0.86 (human model) and 0.74-0.91 (animal model). The owner judged the tracked
joints "very good": tracking from generated video joins the pipeline.

## 2. Copy onto APE0 main (`ape_retarget.py`, 2026-12-24)

A floor-aware least-squares fit keeps no part more than 3 mm below the floor in any clip. The copy still does not follow,
for two reasons that no fit can remove:

- **Proportions.** Scaled to the same leg (hip to ankle), APE0 main's arms are 1.88 leg lengths and the chimp's are
  1.15. Its sole is 0.75 leg lengths and the chimp's 0.38. Its thigh is 61% of the leg and the chimp's 46%. Its trunk is
  0.84 leg lengths and the chimp's 1.05. The arms reach the floor first and push the trunk upright.
- **Range.** The chimp folds its hips to about 145 deg and its knees to about 118 deg. APE0 main stops at 85 and 95 deg.

The chimp proportions are the median of 12 clips, each segment taken at its 90th-percentile image length (the least
foreshortened view). Clip-to-clip spread is about ±0.1 leg lengths.

## 3. The generated videos run slow (2026-12-24)

A flight phase is ballistic, so a parabola through the hips gives each clip's own gravity. The four clean flights
(knuckle-walk-bounce-a, vertical-jump-a, biped-hops-a twice) give 3.0-8.1 leg lengths/s², median 4.5. A real chimp with a
0.45 m leg is at 21.8, so the generated clips play about 2.2x slower than real time. At the robot's 0.17 m leg, gravity
is 57 leg lengths/s², so a clip plays in robot time at 0.25-0.38x its video length (median 0.28). The size scaling and
the slow motion together make an APE0 copy about 3.5x faster than the video. Copies at video time float: the main jump
in vertical-jump-a hangs 0.75 s, and a jump that high lasts 0.22 s on the robot.

## 4. What an exact copy needs (`ape_demand.py`, 2026-12-24)

The body is planar and chimp-proportioned, 50 cm standing (owner 2026-12-24): leg 17.3 cm (thigh 8.0, shin 9.3), trunk
18.1 cm, upper arm 9.2 cm, forearm 10.8 cm, sole 6.6 cm. It has no joint stops and keeps APE0 main's segment masses
(4.49 kg). Each copy uses the tracked segment directions, pinned onto the floor outside the clean flights, with a
ballistic COM in the flights, at true time. Inverse dynamics then gives the joint torques, with contact forces from
non-negative least squares inside a friction cone of 0.8.

Measurements are the 95th percentile over each move's frames, median over the 12 moves (worst move in brackets). The
current main motors at 11.1 V are ST3025 on the legs (3.6 Nm stall, 8.2 rad/s no-load) and STS3250 on the arms (4.4 Nm,
7.3 rad/s).

| intensity (playback speed) | hip Nm | hip rad/s | knee Nm | knee rad/s | ankle Nm | ankle rad/s | shoulder Nm | elbow Nm | frames needing phantom force |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 (true time) | 5.5 (9.9) | 10.1 (18) | 3.1 (6.8) | 12.6 (32) | 2.4 (3.4) | 9.6 (39) | 1.4 (7.0) | 0.8 (7.0) | 20% |
| 0.8 | 4.6 (8.0) | 8.3 (14) | 2.5 (5.3) | 10.4 (26) | 2.3 (3.0) | 7.8 (31) | 1.0 (5.2) | 0.6 (5.8) | 13% |
| 0.6 | 4.1 (6.4) | 6.3 (11) | 2.2 (3.9) | 7.9 (19) | 2.1 (2.6) | 5.8 (26) | 0.8 (3.6) | 0.5 (4.0) | 7% |
| 0.4 | 3.5 (5.3) | 4.3 (7) | 2.0 (3.3) | 5.3 (13) | 1.9 (2.2) | 4.0 (16) | 0.6 (2.9) | 0.4 (2.8) | 3% |

- The hip is the limit, and its demand is mostly holding the long trunk in a crouch. Even at 0.4x it needs 3.5 Nm, about
  the ST3025's stall torque. Knee and ankle speed are the next limit: at true time they need 10-13 rad/s, above the
  ST3025's 8.2 rad/s. At 0.6x, speed fits the current motors and hip torque does not.
- Arm/leg ratio at the same height (0.7-1.3x the chimp's): longer arms move load from the hips (5.5 to 3.6 Nm at 1.3x) to
  the shoulders (1.4 to 2.4 Nm). Speeds do not change, because joint angles and timing are copied.
- Limits of the method: 13-32% of frames at true time need a force no contact can give (phantom force above 10% of body
  weight). This is mostly 24 fps tracking noise amplified by the 3.5x time compression. Peaks are unreliable, so the
  table reports 95th percentiles. The body has no hands (the wrist is the end point, so knuckle-walking reaches the
  floor through the arm tip) and stays in a single plane. Kinematic and inverse-dynamic analysis only, not a simulation.
- The physics-true version of this sweep is GPU tracking of the same body with oversized motors. The policy finds the
  feasible motion closest to the copy, and sweeping the motor caps there gives the sweet spot.

## 5. A 3D chimp-proportioned body for simulation (2026-12-24)

The owner chose the 3D chimp body in simulation before any CAD. `robot/model/chimp/build.py` generates
`artifacts/robot/model/ape0-chimp` from APE0 main's model:
- Same joints, motors, sensors and segment masses (4.49 kg).
- Joints moved to the chimp lengths from section 4; 0.500 m standing.
- One convex box per segment, a round head and fists.
- Chimp-like joint ranges (hip flexion 145°, knee 130°, ankle ±50°). The model declares `ranges_from_model`, so the
  hip-range estimates in the r4 actuator sidecar do not override them.
- The thigh may fold against the trunk without contact, as a chimp's does against its belly.

`ape_motions.py --true-time` exports the twelve clips onto it at true time: 0.25-0.38x the video length, references
capped at 35.6 rad/s. Two moves (vertical-jump-a, sit-stand-a) push a shin up to 16 mm into the trunk box at their
deepest fold; the floor clearance is within 3 mm except getup-back-a (10 mm). The GPU pilot `chimp-train-chimp-20261224`
puts the oversized probe motor (`chimp-oversized`: 15.7 Nm, 35.6 rad/s on every joint, actuator sidecar revision 7) on
this body, to measure what the moves use rather than where a motor gives out.

First GPU run (2026-12-24, L4, 23 min including evaluation, 300 PPO updates from the t1 teacher):
- Every one of the 16 worlds per move ended in the native termination within 0.1-0.8 s (median 0.1-0.76 s by move).
- Joint error was about 0.2 rad at the median, and actuators were at their limit 24-35% of the time.
- The cause was the probe motor, not the moves. It kept the ST3025's duty gain, so its 4x stall torque made a 4x stiffer
  position loop (100 Nm/rad) that the 20 ms command delay could not hold. Large torques flipped sign on 38% of joint
  steps, against 0.6% on the main body's ladder run.
- The probe now keeps the ST3025's stiffness and back-EMF damping; only its torque and speed ceilings are 4x. The rerun
  has 900 updates.

Rerun (2026-12-24, L4, 53 min including evaluation, 900 updates; reward per chunk rose from 2.2 to 10.3 and had not
levelled off):
- Completed in all 16 worlds: knuckle-walk-bounce-b, both crate jump-downs, both belly get-ups. Joint error 0.07-0.09 rad.
- Ended early: biped-run-b in 7 of 16 worlds (median 1.5 s). Every world ended early in knuckle-walk-bounce-a (2.0 s),
  vertical-jump-a (1.0 s, at the jump), biped-hops-a (1.5 s), sit-stand-a (1.3 s) and both back get-ups (0.8-0.9 s).
- What the controller used, before any termination: 95th / 99th percentile over all moves and both sides. The current
  ST3025 gives 3.6 Nm and 8.2 rad/s at 11.1 V.

| joint | torque Nm | speed rad/s | power W |
|---|---|---|---|
| hip pitch | 3.4 / 5.3 | 7.2 / 13.4 | 13 / 32 |
| knee | 2.3 / 3.5 | 5.9 / 11.0 | 8 / 21 |
| ankle pitch | 1.8 / 2.6 | 6.9 / 11.2 | 7 / 14 |
| hip roll | 1.1 / 1.7 | 1.9 / 3.7 | 1 / 3 |
| shoulder pitch | 2.6 / 4.5 | 6.9 / 13.4 | 10 / 27 |
| elbow | 1.7 / 3.0 | 6.4 / 10.6 | 7 / 21 |

- The controller uses less than the inverse dynamics of the exact copy (section 4, hip 5.5 Nm at the 95th percentile),
  because it does not follow the hardest parts. It fails exactly where the moves are most intense: the jump's push-off,
  the hops and the back get-ups. These are usage numbers of a partly trained controller, not requirements yet.

## 6. The same moves on APE0 main (2026-12-24, L4, 44 min, 300 updates)

APE0 main ran the twelve moves as fitted inside its own stops (section 2), at the clips' video time (about 3.5x slower
than true time for the chimp body), with its real tier-3 motors (ST3025 legs, 3.6 Nm and 8.2 rad/s at 11.1 V). Reward
per chunk rose from 4.7 to 14.1 and levelled off.
- Completed: knuckle-walk-bounce-b 14/16, vertical-jump-a 12/16, jump-down-crate-b 14/16, jump-down-crate-a 7/16.
  Every world ended early in the other eight moves (median 0.8-3.1 s), including both belly get-ups, which the chimp body
  completes 16/16.
- Hip pitch is at its motor limit: 3.3 Nm at the 95th percentile and 3.6 Nm (the ST3025 ceiling) at the 99th. Actuators
  are at their limit 17-37% of the time in the run, hops, sit-stand and knuckle-walk-bounce-a. Speeds stay low (about 2 /
  4 rad/s, p95 / p99), because these copies play 3.5x slower than true time.
- Not a like-for-like comparison: main plays the slow video time inside its narrower stops, while the chimp body plays
  true time with wide ranges and oversized motors. Even so, main runs out of hip torque on slowed-down copies, and the
  chimp-proportioned body uses about the same hip torque (3.4 Nm p95) at 3.5x the speed while completing more of the
  floor moves.

## 7. Calculating motor needs directly from the copied joints (`ape_needs.py`, 2026-12-24)

Superseded by section 9: the torques in sections 7 and 8 are wrong. The 3D inverse dynamics also counted the model's own
floor contacts and joint stops, which double-counted the ground. The speeds in section 7 stand.

Owner 2026-12-24: the motor requirements should be calculated from the tracked joint positions, not learned. The
calculation, on the 3D chimp body at true time, has three parts:
- speeds are the time derivatives of the joint positions;
- torques are inverse dynamics with the floor forces solved inside a friction pyramid;
- intensity is swept by playing the moves slower.

- **Speeds are robust:** they are the joint positions' derivative, low-passed at 6 Hz. 95th / 99th percentile over all
  12 moves: hip 7.3 / 11.1 rad/s, knee 7.8 / 12.5, ankle 4.7 / 7.8, shoulder 7.0 / 14.2, elbow 6.4 / 12.0. The ST3025
  gives 8.2 rad/s.
- **Holding torques are robust at the 95th percentile:** the torque to hold each pose against gravity, with the floor
  carrying it, is hip 4.8 Nm, knee 2.8, ankle 1.9, shoulder 0.3, elbow 0.1. The 99th percentile includes frames where
  the copied pose is not supported (hip 47 Nm) and is not a requirement.
- **Dynamic torques are not yet usable:** they need accelerations, and 24 fps tracking of a clip played 3.5x faster
  cannot resolve them. In a calm knuckle-walk the body's centre accelerates at 3.4 g at the 95th percentile. Hip torque
  at the 95th percentile comes out at 10-27 Nm with 4-12 Hz low-pass filters (static 2-3 Nm). In 14-38% of frames no
  floor force can explain the motion, whatever the filter. The planar copy (section 4: hip 5.5 Nm at p95) pins the
  floor and makes the flights ballistic, which is why it is cleaner. For comparison, the trained controller used hip
  3.4 / 5.3 Nm (section 5).
- The fix is a physically consistent copy: adjust the copied motion as little as possible so that floor forces inside
  friction explain every frame (a trajectory optimisation, still a calculation), or track the clips at a higher frame
  rate.

## 8. Motor needs at the clips' own timing (`ape_needs.py`, 2026-12-24)

Superseded by section 9 (same bug as section 7).

Owner 2026-12-24: "The clips should never be played faster or slower. From the clips you should be calculating a single
model and the required motor torques. The sensitivity is then from there going down step by step in torque to see how
much speed we would get in our movements," and about 30% above the tracked torque. Section 3's true-time scaling is
dropped. The chimp body copies the twelve clips at their filmed timing (`ape_motions.py` without `--true-time`).

- **Required torque**, per joint group: the median over moves of each move's 99th percentile, over the frames a floor
  force can explain. Hip pitch 5.0 Nm, knee 2.6, ankle pitch 2.4, hip roll 1.0, hip yaw 1.1, ankle roll 1.3, shoulder
  pitch 0.9, elbow 0.4. The ST3025 gives 3.6 Nm.
- **Speeds at filmed timing are low:** 99th percentile hip 3.9 rad/s, knee 4.3, ankle 2.9, shoulder 3.9, elbow 3.6.
  21% of frames still need a force no floor contact gives, mostly the jumps' flights, which hang too long for gravity at
  this size.
- **The torque is set by the poses, not the tempo.** For each move, the 99th-percentile torque as filmed, 1.3x faster
  and 10x slower:

| move | hip pitch Nm | knee Nm | shoulder Nm |
|---|---|---|---|
| knuckle-walk-bounce-b | 5.4 / 7.4 / 3.4 | 2.6 / 3.5 / 2.0 | 0.3 / 0.4 / 0.2 |
| biped-run-b | 4.3 / 4.2 / 3.4 | 2.6 / 2.4 / 1.8 | 1.3 / 1.9 / 0.3 |
| getup-belly-a | 5.7 / 6.3 / 4.6 | 5.8 / 6.0 / 4.3 | 1.0 / 1.3 / 0.4 |
| getup-back-b | 8.3 / 9.0 / 6.7 | 5.4 / 6.1 / 4.7 | 9.9 / 12.0 / 8.2 |
| sit-stand-a | 55 / 57 / 53 | 9.3 / 9.3 / 7.9 | 0.4 / 0.7 / 0.2 |
| vertical-jump-a | 39 / 41 / 34 | 7.1 / 7.8 / 6.3 | 0.4 / 0.7 / 0.2 |

  Playing a move 10x slower lowers its torque by only 10-35%. So cutting torque does not buy a slower version of the
  move: below the holding torque of its deepest pose, the move cannot be done at any tempo.
- **The tempo sweep**, with the pitch joints limited to f x the required torque, gives the fastest playback each move
  still allows:
  - At 130%: hops 1.2x, run 0.9x, knuckle-walks 0.8-0.9x, crate jump-down b 0.9x; the other six moves not at all.
  - At 100%: hops 1.0x, run 0.8x, knuckle-walks 0.5-0.7x, crate jump-down b 0.6x.
  - At 80%: hops only. Below 80%: none.
- The hip outliers in sit-stand-a and vertical-jump-a (40-55 Nm at any tempo) come from copied poses the floor barely
  supports (one contact far from the centre of mass). They need a physically consistent copy before they count as
  requirements.

## 9. Motor needs of all 25 clips, compared with the motor list (2026-12-25)

Calculation only (`ape_needs.py`, `ape_motor_fit.py`), on the chimp body with a 3.5 cm folded hand (`robot/model/chimp/build.py`:
the tracked wrist stays 0.2 leg lengths above the ground in the knuckle-walks). Every clip plays at its filmed timing.
The retarget puts the hand on the floor wherever the tracked wrist is that low (`ape_retarget.py`, `W_HAND`). Inverse
dynamics now runs on the body alone (`mjDSBL_CONSTRAINT`, no armature), with the floor solved for. Review page with
videos: https://claude.ai/artifact/1vBeB3NRBdP3J1YaKknv9h.

- **Joint needs**, all 25 moves pooled (95th / 99th percentile): hip pitch 1.7 / 2.65 Nm, knee 0.9 / 1.6, ankle pitch
  1.0 / 1.3, shoulder pitch 0.8 / 2.3, elbow 0.8 / 1.9. Speeds 99th percentile: 3.4-5.3 rad/s. Mechanical power 99th
  percentile: at most 4 W per joint.
- **Impossible frames:** 40% of frames need a push or turn no floor contact gives. These are mostly the flights (the
  clips hang longer than gravity allows at 50 cm), the log and crate climbs (props not in the scene) and the rolls (out
  of plane). Those frames are left out, so their real peaks are missing from the numbers above.
- **Moves at filmed speed**, with each motor on every pitch joint (99% of frames inside its torque-speed line):

| motor | at filmed speed | at any speed |
|---|---|---|
| ST3215-C047 | 3 | 19 |
| ST3215-HS | 1 | 6 |
| GIM3505-8 | 0 | 1 |
| ST3025 (current legs) | 16 | 24 |
| STS3250 (current arms) | 16 | 25 |
| DM-J3507 | 16 | 24 |
| RSBL85-12 | 17 | 25 |
| GIM4305-10 | 21 | 24 |
| AK45-10, AKE40-6, EduLite 05, DM-J4310, RS05 | 23 | 25 |
| AK60-6, RS00 | 24 | 25 |
| RS01, RS02, RS03, RS04, RS06 | 25 | 25 |

- The body mass stays 4.49 kg for every motor; a heavier motor's own weight is not yet counted.

## 10. Why 40% of frames are impossible (`ape_needs_causes.py`, 2026-12-25)

Not the video and not tracking noise; mostly the copy. Of the impossible frames across the 25 moves:

- Airborne frames are 0-7% of each move (the generated clips' slow flights). Small.
- A 200 ms smoothing in place of 60 ms leaves the share unchanged (46% to 44% at most): not tracking jitter.
- Most are poses that would tip over even standing still: the centre of mass sits 2-9 cm outside what touches the
  floor. Of those, 35% lean only forward or back, 16% only sideways and 44% both.
- Sideways: typically 4.5 cm, with one body part touching (biped hops 80-100%, chest beat 94-99%). The side view has no
  depth, so the copy can stand on one foot where the chimp stood on two.
- Forward/back: the copy matches segment directions, not balance, so a body with other mass distribution leans past
  its feet or hands.

Next: a balance term in the copy (centre of mass over the touching points, both feet down when the view cannot tell).

### Balance in the copy (2026-12-25)

Three changes to `ape_retarget.py`, each measured on test clips, then all 25 (`ape_needs_causes.py`, `ape_needs.py`):

- Balance term: in frames the ape is on the ground, the centre of mass outside the convex outline of the points
  touching the floor costs W_BALANCE 100 per m. A sideways sway (hips tilt, ankles keep the soles flat, up to the
  ankle roll's 20 deg) lets the pelvis go over one foot; the side view cannot see it.
- Lying: the tracked hips, neck and shoulders are joints inside the body, so the core target sits half the trunk's
  depth lower. Before, the back hovered and the body rested on one forearm with the centre of mass 13 cm away.
- Upsampling the root's rotation with a rotation spline instead of Slerp (constant turning speed between video frames).
  No measurable change; kept as correct.

Tried and reverted: a second pass balancing the push centre the first pass's acceleration needs (zero-moment point
without the turning term). Worse on all six test clips (e.g. log scramble 39% to 61%): accelerations from 24 fps
tracking are too noisy to steer the pose, and each pass moves the motion it was computed from.

Result: impossible frames 40% to 25% (mean over moves). Large gains in getups (8-20%), crate jumps (4-11%), log
scramble A (84% to 38%), sit-stand A (39% to 11%); little change in the biped hops (36-42%), knuckle-walk bounces
(15-26%), vertical jumps (18-21%) and chest beat A (39%). Requirements (median of per-move p99) barely move: hip 2.57,
knee 1.49, ankle 1.31, shoulder 1.30, elbow 1.03 N m. At filmed speed ST3025 covers 15 of 25 moves, STS3250 17, RS05 24,
RS00 25.

Cost: the copy leaves the video by more. Mean side-view angle error per segment rises by a few degrees, up to 8-13 deg
in some (log scramble A trunk 0.7 to 8.8 deg, sit-stand A shin 3.4 to 16 deg). Part of the remaining gap is what one
side view cannot show (depth, which foot carries the weight).

## 11. Two camera views in one generated clip (2026-12-25)

Separate generations from other angles would not repeat the same motion, so each clip asks Google Flow for a split
screen: side view left, front view right, "two synchronized static cameras filming the same moment". Three moves (biped
hops, chest beat, knuckle-walk bounce), one 4 s 720p clip each, halves cut to 640x720 and tracked with `ape_track.py`
(mean scores 0.74-0.96). Inputs: `.cache/work/ape-video/multiview/<move>-split.mp4`.

Same motion in both halves, up to a time offset (best-lag correlation of the vertical joint tracks, side vs front):

- Knuckle-walk bounce: every joint 4-5 frames apart (r 0.81-1.00), a steady offset that can be removed.
- Chest beat: shoulders and wrists in step (lag 0, r 0.97); hips and ankles barely move, so they carry no timing.
- Biped hops: hop peaks at frames 36/37, 61/62, 84/82 in the two views; correlation lags of 0 to 4 frames, as the
  views foreshorten the legs differently.

So a split screen gives two views of one motion within about 0.2 s, enough to merge into 3D after aligning time.

### Three ways to 3D from the two views (`ape_multiview.py`, 2026-12-25)

Same three split-screen clips, 91-96 frames each after aligning time (front view 3, 0 and -5 frames off; vertical
agreement after scaling 13-30 px rms). All methods use the balanced copy; only how the two views become 3D differs.

| method | impossible frames (hops / chest beat / knuckle-walk) | mean | angle error side / front view, deg |
|---|---|---|---|
| side view only | 54% / 21% / 30% | 35% | 4.4-8.9 / 31 |
| merge joints after tracking | 51% / 26% / 37% | 38% | 4.7-12.0 / 11-17.5 |
| 3D skeleton first (fixed bones, smooth) | 42% / 24% / 28% | 31% | 5.4-15.3 / 9.3-17.8 |
| body fitted to both views | 60% / 30% / 31% | 40% | 4.6-7.2 / 11-12.1 |

- The body fitted to both views follows the videos best: front-view error 11-12 deg against 31 for side view only, and
  the side view stays as good. Physically it is the worst: unsupported frames from motion rise (e.g. hops 10% to 22%),
  as the front view's tracking jitter becomes sideways acceleration.
- The 3D skeleton (constant bones, smooth motion) is the most physical: 31% against 35%, and poses that tip over while
  standing still drop to 1-8%.
- What remains is not depth: the hops clip is 26-28% airborne frames (the generated hops float, in every method), and
  the rest is motion the 24 fps tracks cannot make consistent (a 200 ms smoothing in place of 60 ms takes the
  skeleton to 38% / 14% / 16%).

## 12. Which motor manages which of our animated ape movements, 10-130% speed (`ape_moves_*.py`, 2026-12-28)

Owner 2026-12-28: judge the motors against the movements we animated on our ape models, not against videos; pick the relevant motors from the full research list by weight, price and whether they fit the specs, not by brand;
show how much slower each has to go, or how much faster (up to 30%) it still could, and how many movements it manages, legs and arms apart. Calculation only: no physics rollout, no controller. Input: the source animations
(`moves.py`, `plain_ape.py`) of the 50 kept clips, 19 movements. Scripts: `ape_moves_body.py` (movement onto the body), `ape_moves_needs.py` (forces, motors), `ape_moves_table.py` (tables, picture, sets), `ape_moves_check.py` (hand check).

**Which motors.** From the 269 entries of `robot/actuators/parts.csv`, cross-checked with the 64 entries of `category-round/catalogue.json`, by what the knuckle walk asks at true speed: at least 16 rad/s without load (knee), at least 1.4 N m (arms), driver included,
at most $160 and 410 g. 15 are left and were calculated. A motor *fits* a half of the body when it is at most 60 mm wide (the thigh is 87 mm long), manages two thirds of the movements at 80% speed when they are repeated without a
pause, and no other motor does as much or more at all 13 speed thresholds for at most 1.1x its weight and price (equal counts favour the smaller weight × price). The limits are chosen here, not given by the owner. Left out before calculating:
- bus servos from the shortlist. Today's ST3025, STS3250 and C047 were also swept as baselines. Bus servo speeds are typically 3-12 rad/s without load (one variant of the ST3025 reaches 17.7, but has no price and 2 N m);
- too dear or too heavy: AK60-6 ($230-299), CyberGear ($179-202, and RS00 is lighter, cheaper and stronger), Axion R1 ($193-201), RMD-X2 and X4 ($390-540), RS03, RS04, RS06, AK70, all harmonic joints;
- without driver: AKE60-8 ($219), AKE40-6. Too weak: GIM3505-8 (1.3 N m). Too slow: J4340, AK45-36, GIM4310-36 (geared 36:1 or 40:1). DM-J6006: weight not found, RS00 is stronger and cheaper. Without price or full figures: GIM6010-6 (76 mm), ATAR, Plapivot, Makon.

**Answer.** Movements managed, one motor type on all joints of that half, today's motors on the other half. 100% = the ape's movement scaled to the robot; the animation as it plays is 51-56%. Counts include faster steps. Each movement needs one common step across its apes. Brackets show the repeat estimate from rated torque.

| legs | weight | price | peak, no-load speed | at 60% (of 18) | 80% (of 17) | 100% (of 15) | 130% (of 10) | below 100% or the judged limit, whichever is lower |
|---|---|---|---|---|---|---|---|---|
| GIM4305-10 | 150 g | $128 | 3.8 N m, 42 rad/s | 15 (14) | 15 (14) | 13 (12) | 5 (5) | carry walk (no), reach up (80%), upright walk (30%), chest beat (40%), gallop (no) |
| AK40-10 | 185 g | $100 | 4.1 N m, 46 rad/s | 15 (15) | 15 (15) | 13 (13) | 6 (5) | carry walk (no), reach up (80%), upright walk (30%), chest beat (40%), gallop (no) |
| RS05 | 191 g | $110 | 5.5 N m, 37 rad/s | 17 (15) | 16 (15) | 14 (14) | 8 (8) | carry walk (80%), upright walk (20%), chest beat (60%), gallop (no) |
| EduLite 05 | 242 g | $80 | 6.0 N m, 45 rad/s | 17 (16) | 16 (15) | 14 (14) | 8 (8) | carry walk (80%), upright walk (30%), chest beat (60%), gallop (no) |
| AK45-10 | 262 g | $120 | 7.0 N m, 19 rad/s | 16 (16) | 14 (14) | 12 (12) | 7 (7) | carry walk (20%), climb (80%), squat jump (60%), upright walk (10%), chest beat (60%), gallop (no) |
| RS00 | 310 g | $125 | 14.0 N m, 33 rad/s | 18 (18) | 17 (17) | 14 (14) | 9 (9) | carry walk (90%) |
| DM-J4310P | 325 g | $155 | 12.5 N m, 47 rad/s | 18 (18) | 17 (17) | 15 (15) | 10 (9) | nothing |

| arms | weight | price | peak, no-load speed | at 60% (of 18) | 80% (of 17) | 100% (of 15) | 130% (of 10) | below 100% or the judged limit, whichever is lower |
|---|---|---|---|---|---|---|---|---|
| GIM4305-10 | 150 g | $128 | 3.8 N m, 42 rad/s | 14 (13) | 13 (12) | 11 (10) | 7 (5) | climb down (no), climb (no), arm hang (no), squat jump (90%), swing along (no), gallop (no) |
| AK40-10 | 185 g | $100 | 4.1 N m, 46 rad/s | 14 (14) | 13 (13) | 9 (9) | 5 (5) | knuckle walk (80%), climb down (no), climb (no), arm hang (no), squat jump (80%), reach up (90%), swing along (no), gallop (no) |
| RS05 | 191 g | $110 | 5.5 N m, 37 rad/s | 16 (14) | 13 (13) | 10 (10) | 5 (5) | knuckle walk (90%), climb down (60%), climb (70%), arm hang (no), squat jump (90%), swing along (no), gallop (no) |
| EduLite 05 | 242 g | $80 | 6.0 N m, 45 rad/s | 16 (14) | 13 (13) | 8 (8) | 6 (6) | knuckle walk (80%), climb down (60%), climb (70%), look around (90%), arm hang (no), squat jump (80%), reach up (90%), swing along (no), gallop (no) |
| RS00 | 310 g | $125 | 14.0 N m, 33 rad/s | 17 (16) | 17 (16) | 12 (11) | 5 (5) | knuckle walk (80%), climb down (90%), squat jump (80%), chest beat (50%) |
| DM-J4310P | 325 g | $155 | 12.5 N m, 47 rad/s | 18 (16) | 17 (15) | 15 (14) | 8 (8) | nothing |
| GIM4315-8 | 372 g | $136 | 14.2 N m, 42 rad/s | 18 (13) | 17 (12) | 15 (10) | 8 (7) | nothing |

- **Legs.** RS00 reaches 14 of 15 at 100% and 9 of 10 at 130%. Carry walk tops out at 90%. DM-J4310P reaches 15 and 10, dropping to 9 at 130% on repeat. EduLite 05 costs $45 less than RS00 and weighs 68 g less. It reaches 30% upright, misses gallop and exceeds rated torque on repeated carry walks.
- **Arms: on the ground the four light motors do about the same, 13 of 17 at 80%.** None of them hangs, swings or gallops, and they climb badly or not at all. RS00 reaches 12 of 15 at 100%. DM-J4310P and GIM4315-8 both reach 15, dropping to 14 and 10 on repeat.
- **Strength and speed together decide.** Knuckle walk, carry walk and squat jump ask the elbow for 18–24 rad/s and at most 1.4 N m at the 99th percentile. Hanging, swinging and climbing ask for about 5–8 N m at the shoulder. The legs need up to 7 N m and 28 rad/s.
- **Faster than 100%** is limited mostly by the movement: at 130% only 10 of 19 retain enough explained frames.
- The counts include movements where a half does little (legs while hanging, arms while sitting). All cells are below.

**Whole sets, with their full weight on the body** (this costs a few movements against the tables above):

| motors | body | legs + arms, USD | legs at 60 / 80 / 100 / 130% | arms at 60 / 80 / 100 / 130% |
|---|---|---|---|---|
| today (ST3025, STS3250, C047) | 4.5 kg | 691 + 513 = 1,204 | 8 / 7 / 5 / 4 | 4 / 3 / 2 / 1 |
| RS05 legs, RS05 arms | 6.6 kg | 1320 + 880 = 2,200 | 15 / 13 / 11 / 5 | 14 / 13 / 11 / 5 |
| EduLite 05 legs, GIM4305-10 arms | 6.9 kg | 960 + 1022 = 1,982 | 15 / 15 / 12 / 7 | 14 / 13 / 11 / 7 |
| EduLite 05 legs, RS05 arms | 7.2 kg | 960 + 880 = 1,840 | 15 / 15 / 12 / 6 | 14 / 13 / 11 / 6 |
| EduLite 05 legs, EduLite 05 arms | 7.6 kg | 960 + 640 = 1,600 | 15 / 12 / 10 / 5 | 14 / 13 / 8 / 6 |
| RS00 legs, GIM4305-10 arms | 7.7 kg | 1500 + 1022 = 2,522 | 18 / 17 / 14 / 9 | 14 / 13 / 10 / 7 |
| RS00 legs, RS05 arms | 8.0 kg | 1500 + 880 = 2,380 | 18 / 17 / 14 / 9 | 14 / 13 / 11 / 5 |
| RS00 legs, EduLite 05 arms | 8.4 kg | 1500 + 640 = 2,140 | 18 / 17 / 14 / 9 | 14 / 13 / 8 / 6 |
| RS00 legs, RS00 arms | 9.0 kg | 1500 + 1000 = 2,500 | 18 / 16 / 14 / 9 | 17 / 16 / 11 / 5 |
| RS00 legs, DM-J4310P arms | 9.1 kg | 1500 + 1240 = 2,740 | 18 / 16 / 14 / 8 | 18 / 16 / 13 / 8 |
| DM-J4310P legs, DM-J4310P arms | 9.3 kg | 1860 + 1240 = 3,100 | 18 / 17 / 15 / 9 | 17 / 16 / 13 / 8 |
| can be judged | | | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 10 |

- Cheaper legs with nearly the same result: RS00 at hip pitch and knee, EduLite 05 on the other four joints per leg, with RS05 at shoulder pitch and elbow and RS00 at shoulder roll and yaw (the `floor, all` set), $1,140 instead of $1,500 (18 / 17 / 14 / 9; without a pause 17 / 16 / 14 / 9).
- The sweep uses 48 V for EduLite 05, RS00, RS02 and DM-J4310P, 36 V for RS05 and RS01, and 24 V for the other candidates. RS05 uses 37.4 rad/s at 36 V. Its separate 48 V figure of 50.3 rad/s was not swept. Mixed-voltage sets assume those rails are available, with no allowance for converter cost or weight.
- **Correction:** the first version of this section priced GIM4305-10 at $70. That is without its driver; the shop's options go up to $127.80 (`parts.csv`), another shop asks $132. The set it called cheapest at $1,420 costs about $2,460.
- **Heat:** none of the tested whole sets that manages arm hang stays within rated torque on repeat. The RMS estimate covers explained frames only. Actual temperatures depend on cooling.
- **Joint ranges, whatever the motor** (1st-99th percentile at true speed, against today's stops in `package_complete_leg_hip.bom.yaml`): hip pitch folds past 85 deg in 31 of 32 motions, sitting to 168 deg (the bonobo's crouch before
  the squat jump to 194); the knee past 95 deg in 24, up to 145; ankle pitch past 25 deg in all 32, up to 64. Hip yaw, hip roll and ankle roll stay inside. Elbow up to 145 deg, shoulder pitch from -67 to 202.
  With the hip's order yaw, pitch, roll, a hip folded 90 deg (all fours) turns yaw and roll about the same axis, so the leg loses its own twist just where the knuckle walk uses it.

**How sure the counts are.** Movements managed at 60 / 80 / 100 / 130%, under other rules. "97%": three instead of one frame in a hundred may lie outside the motor's line. "Every slower step too": a motor that fails at some slower
step counts only up to there. "x1.3": the motor must have 30% more torque than asked for, a reserve for pushes and errors.

**lower body**, movements managed at 60% / 80% / 100% / 130%

| motor | rule | 97% of the frames | every slower step too | torque x1.3 |
|---|---|---|---|---|
| DM-J3507 | 14 / 13 / 9 / 5 | 15 / 15 / 13 / 8 | 11 / 9 / 7 / 4 | 10 / 8 / 5 / 3 |
| GIM4305-10 | 15 / 15 / 13 / 5 | 15 / 15 / 13 / 8 | 14 / 11 / 8 / 4 | 14 / 13 / 9 / 5 |
| AK40-10 | 15 / 15 / 13 / 6 | 15 / 15 / 14 / 9 | 15 / 15 / 9 / 4 | 15 / 13 / 9 / 5 |
| RS05 | 17 / 16 / 14 / 8 | 18 / 16 / 14 / 9 | 16 / 15 / 13 / 8 | 15 / 15 / 13 / 6 |
| GIM4310-10 | 17 / 15 / 13 / 8 | 18 / 16 / 15 / 9 | 16 / 14 / 13 / 8 | 16 / 15 / 13 / 6 |
| EduLite 05 | 17 / 16 / 14 / 8 | 18 / 16 / 15 / 9 | 16 / 15 / 14 / 8 | 15 / 15 / 12 / 6 |
| GIM3510-8 | 18 / 16 / 14 / 9 | 18 / 16 / 15 / 9 | 17 / 15 / 14 / 9 | 16 / 15 / 13 / 8 |
| AK45-10 | 16 / 14 / 12 / 7 | 17 / 16 / 14 / 7 | 16 / 14 / 12 / 7 | 16 / 13 / 10 / 6 |
| DM-J4310 | 16 / 15 / 12 / 7 | 18 / 16 / 14 / 7 | 16 / 14 / 12 / 7 | 16 / 14 / 11 / 6 |
| RS00 | 18 / 17 / 14 / 9 | 18 / 17 / 15 / 10 | 17 / 16 / 14 / 9 | 18 / 17 / 14 / 8 |
| DM-J4310P | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 10 | 18 / 16 / 15 / 9 |
| GIM4315-8 | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 10 | 18 / 16 / 15 / 10 |
| RS01 | 18 / 17 / 15 / 9 | 18 / 17 / 15 / 10 | 17 / 16 / 15 / 9 | 18 / 17 / 14 / 9 |
| GIM6010-8 | 18 / 16 / 15 / 9 | 18 / 17 / 15 / 10 | 18 / 16 / 15 / 9 | 18 / 16 / 14 / 9 |
| RS02 | 18 / 17 / 15 / 9 | 18 / 17 / 15 / 10 | 18 / 17 / 15 / 9 | 18 / 17 / 15 / 9 |

**upper body**, movements managed at 60% / 80% / 100% / 130%

| motor | rule | 97% of the frames | every slower step too | torque x1.3 |
|---|---|---|---|---|
| DM-J3507 | 14 / 13 / 8 / 6 | 14 / 13 / 11 / 8 | 14 / 12 / 7 / 5 | 14 / 11 / 6 / 5 |
| GIM4305-10 | 14 / 13 / 11 / 7 | 14 / 13 / 12 / 9 | 14 / 13 / 11 / 7 | 14 / 13 / 9 / 6 |
| AK40-10 | 14 / 13 / 9 / 5 | 14 / 13 / 11 / 8 | 14 / 12 / 8 / 5 | 14 / 12 / 6 / 5 |
| RS05 | 16 / 13 / 10 / 5 | 16 / 15 / 12 / 8 | 16 / 13 / 10 / 5 | 14 / 13 / 7 / 5 |
| GIM4310-10 | 16 / 14 / 7 / 5 | 18 / 16 / 13 / 6 | 14 / 12 / 7 / 5 | 15 / 10 / 7 / 5 |
| EduLite 05 | 16 / 13 / 8 / 6 | 16 / 15 / 11 / 8 | 16 / 13 / 7 / 5 | 14 / 12 / 6 / 5 |
| GIM3510-8 | 16 / 13 / 12 / 8 | 16 / 15 / 12 / 9 | 16 / 13 / 11 / 8 | 14 / 13 / 11 / 8 |
| AK45-10 | 15 / 7 / 6 / 4 | 15 / 13 / 8 / 4 | 14 / 5 / 5 / 4 | 13 / 7 / 5 / 4 |
| DM-J4310 | 15 / 8 / 5 / 4 | 15 / 14 / 8 / 5 | 14 / 8 / 5 / 4 | 13 / 8 / 5 / 4 |
| RS00 | 17 / 17 / 12 / 5 | 18 / 17 / 15 / 7 | 17 / 16 / 11 / 5 | 17 / 14 / 8 / 5 |
| DM-J4310P | 18 / 17 / 15 / 8 | 18 / 17 / 15 / 9 | 18 / 17 / 15 / 8 | 18 / 15 / 12 / 8 |
| GIM4315-8 | 18 / 17 / 15 / 8 | 18 / 17 / 15 / 9 | 18 / 17 / 15 / 8 | 18 / 16 / 13 / 8 |
| RS01 | 18 / 17 / 13 / 5 | 18 / 17 / 15 / 7 | 18 / 17 / 13 / 5 | 17 / 17 / 11 / 5 |
| GIM6010-8 | 18 / 15 / 11 / 7 | 18 / 16 / 15 / 8 | 17 / 14 / 11 / 6 | 16 / 14 / 8 / 6 |
| RS02 | 18 / 17 / 14 / 8 | 18 / 17 / 15 / 8 | 18 / 17 / 14 / 6 | 18 / 16 / 11 / 7 |

- With the 30% reserve RS00, DM-J4310P and GIM4315-8 legs lose at most one movement; GIM4305-10 and AK40-10 legs fall from 13 to 9 at 100%: 3.8 N m are needed at the hip in the knuckle walk, about what they have at standstill.

**What 100% means.** Two questions, one scale:
- *True speed at robot size* (main): lengths shrink to the robot's 17.3 cm leg, time by the square root of that (equal Froude number): 1.8x faster than the ape, gorilla 2.0x. It is the main one because gravity
  does not shrink: only then does a small body fall, swing and jump as the ape does.
- *The ape's clock*, as the clips play: 55% (chimp), 56% (bonobo), 51% (gorilla) on the same scale. This is section 8's "never faster or slower". Flights and swings do not work there: a jump would hang in the air.

At 90% takeoff speed, ballistic rise would be 81%. The calculation frees the trunk acceleration in flight. It does not check that takeoff and landing join up.

**Method**
- The painted clips' joints are samples of the source animation (`moves.py`, `plain_ape.py`), so the animation is used at 120 steps per second. 47 of 50 clips match it within 0.5 mm; two bonobo climbs are 5.5 mm off, and
  bonobo sit-down m12 was painted from an older sitting pose (19 cm off; the current pose is used). The 50 clips hold **32 different motions**: clips of one ape and movement differ in camera, fur and start.
- Body: `ape0-chimp` (section 5), 4.49 kg. Planted toes and knuckles are matched to millimetres. The robot's hips and shoulders are wider than an ape's, so its limbs stand wider apart, except on pole and branch. Hands on a pole or
  branch may pull any way; soles only press. The robot's grip itself is not judged.
- **Balance:** copied as it is, 10-15% of the knuckle walk and 89% of the upright walk cannot be explained by any floor force. The hips therefore follow a smooth extra path, as small as possible, that brings the forces
  within reach (convex least squares, per movement and speed; up to 7 cm, chest beat 10). Exact animation instead of tracked video makes this work, where section 10 had to give it up. What still cannot be explained, or needs more than 6 cm, is left out;
  a speed counts only when at least two thirds of the frames remain. The 6 cm limit measures deviation from the median hip offset. The same frames selected on the 4.49 kg body are used for every motor, so the counts do not establish balance with heavier sets.
- Of all force splits that carry the body, the one with the least joint torque counts. Each motor also turns its own rotor and friction and carries its own weight at its joint (as `tracking.heavier_servos`).
- Possible = on every joint of that half 99% of the frames lie inside the motor's straight torque-speed line, at that speed or a faster one (single steps hang on one frame). The repeat estimate also requires RMS torque within the rating at that same step. Slower steps can have gaps. Each half is counted independently, including in the whole sets.
- Upper and lower body: the split of `demand.py` and `allocation.py` (legs = hip, knee, ankle; arms = shoulder, elbow) and the legs-only comparisons of `actuators-power-and-electronics.md` and the RS05 study. A sweep of speed per half was
  not found in any branch; it is new here.
- Hand check: a still crouch, knee 0.927 N m by hand and 0.926 calculated; a swinging arm agrees within 0.1%.
- Smoothing (60 ms of ape time), tried up to 100% speed, at 42 ms: 97% of the table within one step of 10%, needs unchanged in the median. At 120 ms: 85% within one step, on average 5 points lower. Single cells can move by up to 60 points, so read the pattern, not one cell.

**Needs at true speed** (or as judged; worst ape; N m / rad/s / W, each its own 99th percentile over the explained frames). Movements with many unexplained frames miss their hardest moments:
chest beat (its assumed hand travel at 24 beats a second shakes a 4.5 kg body off its feet), gallop (nothing published, the invented trunk path does not fly), swinging along, and the landing of the squat jump.

| movement | clips | not explained at 100% / 50% / 10% | judged up to | hip pitch | knee | ankle pitch | shoulder pitch | shoulder roll | elbow |
|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 18 | 12 / 0 / 0% | 130% | 3.8 / 12 / 7 | 1.8 / 16 / 11 | 1.6 / 13 / 7 | 1.4 / 14 / 10 | 1.1 / 1 / 0 | 1.4 / 18 / 14 |
| carry walk | 2 | 12 / 11 / 15% | 130% | 5.0 / 12 / 22 | 2.7 / 18 / 33 | 2.0 / 13 / 13 | 1.6 / 16 / 10 | 0.8 / 1 / 0 | 1.0 / 22 / 8 |
| climb down | 2 | 7 / 0 / 0% | 130% | 1.8 / 14 / 11 | 2.2 / 18 / 8 | 1.1 / 11 / 3 | 4.7 / 11 / 15 | 3.3 / 12 / 15 | 3.8 / 7 / 6 |
| drink | 3 | 0 / 0 / 0% | 130% | 0.7 / 4 / 1 | 0.3 / 5 / 1 | 0.6 / 2 / 0 | 0.3 / 3 / 1 | 0.2 / 0 / 0 | 1.0 / 6 / 4 |
| forage | 1 | 0 / 0 / 0% | 130% | 1.0 / 0 / 0 | 0.5 / 0 / 0 | 1.2 / 0 / 0 | 0.2 / 4 / 0 | 0.4 / 2 / 0 | 1.0 / 8 / 1 |
| sit beg | 1 | 0 / 0 / 0% | 130% | 0.5 / 0 / 0 | 0.1 / 0 / 0 | 0.1 / 0 / 0 | 0.2 / 2 / 0 | 0.1 / 0 / 0 | 0.1 / 4 / 1 |
| sit down | 2 | 6 / 0 / 0% | 130% | 4.1 / 8 / 13 | 1.3 / 8 / 4 | 1.6 / 6 / 7 | 0.8 / 13 / 8 | 0.3 / 1 / 0 | 0.5 / 18 / 3 |
| sit eat | 2 | 0 / 0 / 0% | 130% | 1.7 / 2 / 1 | 0.4 / 1 / 0 | 0.7 / 1 / 0 | 0.5 / 9 / 3 | 0.3 / 2 / 1 | 0.2 / 15 / 3 |
| sit scratch | 1 | 0 / 0 / 0% | 130% | 1.6 / 1 / 1 | 0.3 / 1 / 0 | 0.5 / 1 / 0 | 0.2 / 8 / 1 | 0.3 / 3 / 1 | 0.2 / 10 / 2 |
| swagger | 2 | 20 / 16 / 17% | 130% | 2.2 / 9 / 13 | 2.0 / 4 / 5 | 2.0 / 5 / 4 | 0.9 / 19 / 9 | 0.6 / 5 / 2 | 0.6 / 22 / 7 |
| climb | 2 | 18 / 0 / 0% | 120% | 2.2 / 18 / 14 | 1.9 / 19 / 12 | 1.2 / 11 / 3 | 4.6 / 22 / 24 | 2.4 / 6 / 7 | 3.9 / 9 / 8 |
| look around | 1 | 20 / 10 / 12% | 120% | 2.1 / 8 / 12 | 0.7 / 4 / 1 | 1.6 / 4 / 2 | 0.9 / 11 / 5 | 0.3 / 1 / 0 | 0.6 / 12 / 3 |
| arm hang | 2 | 23 / 30 / 28% | 110% | 0.4 / 2 / 1 | 0.2 / 2 / 0 | 0.0 / 4 / 0 | 1.6 / 23 / 9 | 5.8 / 4 / 4 | 1.3 / 20 / 5 |
| squat jump | 2 | 26 / 15 / 0% | 110% | 3.5 / 16 / 20 | 1.9 / 21 / 19 | 1.3 / 9 / 3 | 2.0 / 15 / 23 | 0.4 / 1 / 0 | 0.6 / 24 / 6 |
| reach up | 2 | 24 / 19 / 18% | 100% | 4.6 / 10 / 11 | 2.8 / 7 / 15 | 1.8 / 5 / 6 | 1.3 / 20 / 14 | 0.5 / 2 / 1 | 0.6 / 18 / 6 |
| upright walk | 1 | 34 / 47 / 5% | 90% | 5.8 / 15 / 24 | 2.3 / 28 / 24 | 2.6 / 15 / 11 | 1.4 / 15 / 11 | 0.4 / 3 / 1 | 0.3 / 18 / 3 |
| swing along | 2 | 57 / 17 / 66% | 80% | 0.5 / 6 / 3 | 0.3 / 5 / 1 | 0.0 / 8 / 0 | 3.1 / 21 / 15 | 8.0 / 11 / 8 | 1.6 / 27 / 15 |
| chest beat | 2 | 60 / 14 / 13% | 70% | 6.8 / 11 / 33 | 3.7 / 16 / 8 | 2.3 / 6 / 5 | 1.5 / 17 / 18 | 0.6 / 2 / 1 | 0.9 / 34 / 25 |
| gallop | 2 | 56 / 30 / 93% | 50% | 6.5 / 19 / 48 | 3.6 / 25 / 26 | 3.2 / 26 / 41 | 3.7 / 22 / 40 | 3.7 / 2 / 2 | 2.7 / 24 / 24 |

**All 15 motors.** Lower body: the motor on all 12 leg joints; upper body: on all 8 arm joints; today's motors on the other half. First how many movements a motor manages at that speed or faster, then the fastest speed per movement
in %. In brackets: when repeated without a pause (0 = none). "+" = the fastest speed that can be judged.

**lower body, how many movements** (in brackets: without a pause)

| motor | g | USD | mm wide | N m peak / rated | rad/s | left out because | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| can be judged | | | | | | | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 17 | 16 | 15 | 14 | 12 | 10 |
| DM-J3507 | 150 | 89 | 46 | 3.0 / 0.8 | 48 | 7 at 80% | 16 (10) | 16 (10) | 15 (10) | 15 (10) | 15 (10) | 14 (9) | 13 (9) | 13 (7) | 10 (5) | 9 (5) | 6 (4) | 5 (3) | 5 (3) |
| GIM4305-10 | 150 | 128 | 53 | 3.8 / 1.1 | 42 | **fits** | 17 (14) | 17 (14) | 17 (14) | 16 (14) | 15 (14) | 15 (14) | 15 (14) | 15 (14) | 13 (12) | 13 (12) | 12 (12) | 10 (10) | 5 (5) |
| AK40-10 | 185 | 100 | 53 | 4.1 / 1.3 | 46 | **fits** | 17 (16) | 17 (16) | 17 (15) | 16 (15) | 15 (15) | 15 (15) | 15 (15) | 15 (15) | 13 (13) | 13 (13) | 12 (12) | 10 (10) | 6 (5) |
| RS05 | 191 | 110 | 46 | 5.5 / 1.6 | 37 | **fits** | 18 (16) | 18 (16) | 17 (16) | 17 (16) | 17 (16) | 17 (15) | 16 (15) | 16 (15) | 14 (14) | 14 (14) | 13 (13) | 10 (10) | 8 (8) |
| GIM4310-10 | 227 | 147 | 53 | 8.0 / 1.6 | 22 | EduLite 05 does more | 18 (16) | 18 (16) | 18 (16) | 18 (16) | 18 (16) | 17 (15) | 17 (15) | 15 (15) | 14 (14) | 13 (13) | 12 (12) | 10 (10) | 8 (8) |
| EduLite 05 | 242 | 80 | 46 | 6.0 / 1.8 | 45 | **fits** | 18 (16) | 18 (16) | 18 (16) | 17 (16) | 17 (16) | 17 (16) | 16 (15) | 16 (15) | 14 (14) | 14 (14) | 13 (13) | 11 (11) | 8 (8) |
| GIM3510-8 | 260 | 146 | 46 | 6.3 / 1.0 | 62 | 9 at 80% | 18 (10) | 18 (10) | 18 (10) | 18 (10) | 18 (10) | 18 (10) | 17 (9) | 16 (9) | 15 (8) | 14 (7) | 13 (7) | 11 (6) | 9 (6) |
| AK45-10 | 262 | 120 | 53 | 7.0 / 2.5 | 19 | **fits** | 18 (17) | 17 (17) | 16 (16) | 16 (16) | 16 (16) | 16 (16) | 14 (14) | 14 (14) | 12 (12) | 12 (12) | 10 (10) | 8 (8) | 7 (7) |
| DM-J4310 | 300 | 116 | 57 | 7.0 / 3.0 | 21 | RS00 does more | 18 (17) | 17 (17) | 17 (17) | 17 (17) | 17 (17) | 16 (16) | 16 (16) | 15 (15) | 12 (12) | 12 (12) | 11 (11) | 9 (9) | 7 (7) |
| RS00 | 310 | 125 | 57 | 14.0 / 5.0 | 33 | **fits** | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 17 (17) | 16 (16) | 14 (14) | 13 (13) | 11 (11) | 9 (9) |
| DM-J4310P | 325 | 155 | 57 | 12.5 / 3.5 | 47 | **fits** | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 17 (17) | 16 (16) | 15 (15) | 14 (14) | 12 (11) | 10 (9) |
| GIM4315-8 | 372 | 136 | 57 | 14.2 / 1.6 | 42 | RS00 does more | 19 (16) | 19 (16) | 19 (16) | 19 (16) | 19 (15) | 18 (15) | 18 (15) | 17 (15) | 16 (14) | 15 (13) | 14 (11) | 12 (8) | 10 (7) |
| RS01 | 380 | 130 | 78.5 | 17.0 / 6.0 | 33 | 78.5 mm wide | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 17 (17) | 16 (16) | 15 (15) | 14 (14) | 11 (11) | 9 (9) |
| GIM6010-8 | 388 | 105 | 80 | 11.0 / 5.0 | 44 | 80 mm wide | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 16 (16) | 15 (15) | 15 (15) | 14 (14) | 11 (11) | 9 (9) |
| RS02 | 405 | 145 | 78.5 | 17.0 / 6.0 | 43 | 78.5 mm wide | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 17 (17) | 16 (16) | 15 (15) | 14 (14) | 11 (11) | 9 (9) |

**lower body**

| movement | DM-J3507 | GIM4305-10 | AK40-10 | RS05 | GIM4310-10 | EduLite 05 | GIM3510-8 | AK45-10 | DM-J4310 | RS00 | DM-J4310P | GIM4315-8 | RS01 | GIM6010-8 | RS02 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 80 | 120 | 130 (120) | 130 | 130 | 130 | 130 (90) | 110 | 120 | 130 | 130 | 130 (110) | 130 | 130 | 130 |
| carry walk | 0 | 0 | 0 | 80 (0) | 50 (0) | 80 (0) | 90 (0) | 20 | 50 | 90 | 130 (110) | 130 (0) | 110 | 110 | 110 |
| climb down | 100 (70) | 120 | 120 | 130 | 120 | 130 | 130 (0) | 100 | 110 | 130 | 130 | 130 (100) | 130 | 130 | 130 |
| drink | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| forage | 130 (0) | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit beg | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit down | 60 (50) | 120 | 120 | 120 | 130 | 120 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit eat | 100 | 120 | 120 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit scratch | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| swagger | 130 (0) | 130 | 130 | 130 | 130 | 130 | 130 (0) | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| climb | 90 (70) | 120+ | 120+ | 120+ | 110 | 120+ | 120+ (60) | 80 | 80 | 120+ | 120+ | 120+ (90) | 120+ | 120+ | 120+ |
| look around | 100 (0) | 100 (0) | 100 | 110 | 120+ | 120+ | 120+ (0) | 120+ | 120+ | 120+ | 120+ | 120+ | 120+ | 120+ | 120+ |
| arm hang | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ |
| squat jump | 80 (0) | 110+ | 110+ | 110+ | 90 | 110+ | 110+ (0) | 60 | 80 | 110+ | 110+ | 110+ | 110+ | 110+ | 110+ |
| reach up | 50 (0) | 80 | 80 | 100+ | 100+ | 100+ | 100+ (0) | 100+ | 100+ | 100+ | 100+ | 100+ | 100+ | 100+ | 100+ |
| upright walk | 0 | 30 (0) | 30 (0) | 20 (0) | 70 (0) | 30 (0) | 60 (0) | 10 (0) | 10 (0) | 90+ | 90+ | 90+ (0) | 90+ | 70 | 90+ |
| swing along | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ | 80+ |
| chest beat | 20 (0) | 40 (0) | 40 (20) | 60 (50) | 70+ (50) | 60 | 70+ (0) | 60 | 70+ | 70+ | 70+ | 70+ (40) | 70+ | 70+ | 70+ |
| gallop | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50+ | 50+ | 50+ (0) | 50+ | 50+ | 50+ |

**upper body, how many movements** (in brackets: without a pause)

| motor | g | USD | mm wide | N m peak / rated | rad/s | left out because | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| can be judged | | | | | | | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 17 | 16 | 15 | 14 | 12 | 10 |
| DM-J3507 | 150 | 89 | 46 | 3.0 / 0.8 | 48 | 11 at 80% | 14 (12) | 14 (12) | 14 (12) | 14 (12) | 14 (12) | 14 (12) | 14 (12) | 13 (11) | 11 (9) | 8 (6) | 7 (4) | 7 (4) | 6 (4) |
| GIM4305-10 | 150 | 128 | 53 | 3.8 / 1.1 | 42 | **fits** | 14 (13) | 14 (13) | 14 (13) | 14 (13) | 14 (13) | 14 (13) | 14 (13) | 13 (12) | 13 (12) | 11 (10) | 8 (7) | 8 (7) | 7 (5) |
| AK40-10 | 185 | 100 | 53 | 4.1 / 1.3 | 46 | **fits** | 14 (14) | 14 (14) | 14 (14) | 14 (14) | 14 (14) | 14 (14) | 14 (14) | 13 (13) | 11 (11) | 9 (9) | 8 (8) | 8 (8) | 5 (5) |
| RS05 | 191 | 110 | 46 | 5.5 / 1.6 | 37 | **fits** | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 15 (14) | 13 (13) | 13 (13) | 10 (10) | 8 (8) | 8 (8) | 5 (5) |
| GIM4310-10 | 227 | 147 | 53 | 8.0 / 1.6 | 22 | 11 at 80% | 18 (14) | 18 (14) | 18 (14) | 18 (14) | 17 (13) | 16 (13) | 16 (13) | 14 (11) | 11 (10) | 7 (7) | 5 (5) | 5 (5) | 5 (5) |
| EduLite 05 | 242 | 80 | 46 | 6.0 / 1.8 | 45 | **fits** | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 15 (14) | 13 (13) | 11 (11) | 8 (8) | 8 (8) | 8 (8) | 6 (6) |
| GIM3510-8 | 260 | 146 | 46 | 6.3 / 1.0 | 62 | 11 at 80% | 16 (12) | 16 (12) | 16 (12) | 16 (12) | 16 (12) | 16 (12) | 15 (12) | 13 (11) | 13 (10) | 12 (9) | 11 (7) | 9 (6) | 8 (5) |
| AK45-10 | 262 | 120 | 53 | 7.0 / 2.5 | 19 | 7 at 80% | 16 (14) | 16 (14) | 16 (14) | 16 (14) | 15 (13) | 15 (13) | 9 (8) | 7 (7) | 7 (7) | 6 (6) | 4 (4) | 4 (4) | 4 (4) |
| DM-J4310 | 300 | 116 | 57 | 7.0 / 3.0 | 21 | 8 at 80% | 16 (16) | 16 (16) | 16 (16) | 16 (16) | 15 (15) | 15 (15) | 12 (12) | 8 (8) | 7 (7) | 5 (5) | 5 (5) | 5 (5) | 4 (4) |
| RS00 | 310 | 125 | 57 | 14.0 / 5.0 | 33 | **fits** | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 17 (16) | 17 (16) | 17 (16) | 14 (13) | 12 (11) | 8 (8) | 8 (8) | 5 (5) |
| DM-J4310P | 325 | 155 | 57 | 12.5 / 3.5 | 47 | **fits** | 19 (17) | 19 (17) | 19 (17) | 19 (17) | 19 (17) | 18 (16) | 18 (16) | 17 (15) | 16 (15) | 15 (14) | 11 (11) | 10 (10) | 8 (8) |
| GIM4315-8 | 372 | 136 | 57 | 14.2 / 1.6 | 42 | **fits** | 19 (13) | 19 (13) | 19 (13) | 19 (13) | 19 (13) | 18 (13) | 18 (13) | 17 (12) | 16 (12) | 15 (10) | 12 (9) | 10 (8) | 8 (7) |
| RS01 | 380 | 130 | 78.5 | 17.0 / 6.0 | 33 | 78.5 mm wide | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 17 (17) | 17 (17) | 15 (15) | 13 (13) | 10 (10) | 10 (10) | 5 (5) |
| GIM6010-8 | 388 | 105 | 80 | 11.0 / 5.0 | 44 | 80 mm wide | 19 (18) | 19 (18) | 19 (18) | 19 (18) | 19 (18) | 18 (17) | 17 (16) | 15 (14) | 13 (13) | 11 (11) | 9 (9) | 9 (9) | 7 (7) |
| RS02 | 405 | 145 | 78.5 | 17.0 / 6.0 | 43 | 78.5 mm wide | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 19 (19) | 18 (18) | 18 (18) | 17 (17) | 16 (16) | 14 (14) | 10 (10) | 10 (10) | 8 (8) |

**upper body**

| movement | DM-J3507 | GIM4305-10 | AK40-10 | RS05 | GIM4310-10 | EduLite 05 | GIM3510-8 | AK45-10 | DM-J4310 | RS00 | DM-J4310P | GIM4315-8 | RS01 | GIM6010-8 | RS02 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 80 | 100 | 80 | 90 | 90 | 80 | 110 | 60 | 70 | 80 | 110 | 110 | 80 | 80 | 100 |
| carry walk | 120 (100) | 130 (120) | 120 | 120 | 70 | 120 | 130 (100) | 60 | 70 | 120 | 130 | 130 | 120 | 130 | 130 |
| climb down | 0 | 0 | 0 | 60 (0) | 90 (0) | 60 (0) | 60 (0) | 60 (0) | 60 | 90 | 100 | 100 (0) | 100 | 70 | 100 |
| drink | 130 (0) | 130 | 130 | 130 | 130 | 130 | 130 (0) | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| forage | 130 (0) | 130 (0) | 130 | 130 | 130 | 130 | 130 (0) | 130 | 130 | 130 | 130 | 130 (0) | 130 | 130 | 130 |
| sit beg | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit down | 100 | 120 | 120 | 120 | 100 | 120 | 130 | 70 | 70 | 100 | 130 | 130 | 120 | 120 | 130 |
| sit eat | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 100 | 120 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit scratch | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| swagger | 130 | 130 | 120 | 120 | 70 | 130 | 130 | 60 | 60 | 120 | 130 | 130 | 120 | 130 | 130 |
| climb | 0 | 0 | 0 | 70 (0) | 80 (0) | 70 (0) | 70 (0) | 70 (0) | 70 | 120+ | 120+ | 120+ (0) | 120+ | 120+ | 120+ |
| look around | 90 | 100 | 100 | 100 | 100 | 90 | 120+ | 100 | 90 | 100 | 120+ | 120+ | 120+ | 100 | 120+ |
| arm hang | 0 | 0 | 0 | 0 | 80 (0) | 0 | 0 | 0 | 0 | 100 (50) | 100 (0) | 100 (0) | 100 | 80 (0) | 100 |
| squat jump | 80 | 90 | 80 | 90 | 80 | 80 | 110+ (80) | 60 | 80 | 80 | 100 | 110+ (90) | 90 | 90 | 90 |
| reach up | 90 | 100+ | 90 | 100+ | 90 | 90 | 100+ | 60 | 60 | 100+ | 100+ | 100+ | 100+ | 100+ | 100+ |
| upright walk | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ | 90+ |
| swing along | 0 | 0 | 0 | 0 | 50 (0) | 0 | 0 | 0 | 0 | 80+ | 80+ (0) | 80+ (0) | 80+ | 60 | 80+ |
| chest beat | 70+ | 70+ | 70+ | 70+ | 40 | 70+ | 70+ | 40 | 40 | 50 | 70+ | 70+ | 60 | 70+ | 70+ |
| gallop | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50+ | 50+ | 50+ (0) | 50+ | 50+ | 50+ |

**Measured, assumed, uncertain**
- Measured: timing of knuckle walk, upright walk, climbing up, the squat jump's flight and push, and the beat rate of the chest beat. Assumed: all other timing (14 of 19 movements; climbing down borrows it from climbing up), most amplitudes, and every trunk movement except the walking gorillas'.
- Motor figures are makers' figures, none measured here; peak of the SteadyWin motors is a stall figure. SteadyWin read at the maker on 2026-12-28 ([GIM4305-10](https://www.steadywin.cn/en/h-pd-9.html), [GIM4310-10](https://www.steadywin.cn/en/h-pd-10.html),
  [GIM4315-8](https://www.steadywin.cn/en/h-pd-177.html), [GIM6010-8](https://www.steadywin.cn/en/h-pd-116.html), [GIM3510-8](https://www.steadywin.cn/en/h-pd-162.html)); their prices are the dearest option in `parts.csv` (October), so with driver, perhaps too high.
  DM-J4310P ([aifitlab](https://aifitlab.com/products/damiao-dm-j4310p-2ec-motor), [openelab](https://openelab.io/products/damiao-brushless-servo-dm-j4310p)) only from search results about shop pages, not from the maker: check before relying on it.
  EduLite 05 is $80 at the maker, $102 at [Robotics Center](https://www.roboticscenter.ai/store/product/robstride-edulite-05); RS05 $110 at the maker, $155 there. AK40-10 is the first version at $99.90; V3 costs $135.90.
  Rotor inertia of the RobStride, SteadyWin and Damiao motors is estimated.
- These scores assume perfect control and omit tracking errors. Bigger motors also need room and structure that are not in the weight.
- The robot's wide shoulders (25 cm between the arms, 2.9x an ape's in proportion) make hanging from one branch harder than for an ape; narrower shoulders would lower the arm need. Not calculated.

    M=/Users/tg/Development/robot-learning-lab; O=.cache/work/ape-motors   # about 25 min on 8 cores; add --margin 1.3 and another --out for the torque reserve
    .venv-control/bin/python -B control/wbc/agility/ape_moves_needs.py --model $M/artifacts/robot/model/ape0-chimp --clips $M/.cache/work/worldmodel/reader/job/data/painted.npz --out $O
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O                       # writes $O/sets.json
    (first command again with --sets $O/sets.json)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O --draw movement-motors.png
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O --rules DIR_WITH_MARGIN
