# Finding an ape's joints in a video

Which tools find ape joints, how well, and how to run them. Code: `control/ape_movement/trackers/`; the first two-view solver and the 2D tracker of the robot studies are in `control/wbc/agility/`. Data with hand-marked joints: [ape-data-sources.md](ape-data-sources.md).

## What works now, and how to run it

| tool | gives | error | known faults | run | weights and licence |
|---|---|---|---|---|---|
| **OpenApePose** HRNet-W48 | 16 points in the picture | plain apes: elbows and knees 3.5-5.6 % of the shoulder-to-hip distance, hips 7-8, wrists and ankles 13-17. Real apes in DeepWild, % of the ape's larger side: shoulder 4.1, knee 4.9, elbow 5.9, ankle 9.5, wrist 15.0 | names left and right no better than a coin; wrists and ankles sit on hands and feet; its confidence does not tell good from bad; weak on small, sitting, overlapping apes | `trackers/ape_pose.sh DIR [CLIP ...]` (locked in) | Zenodo 22989835, `openapepose_hrnet_w48_fp16.safetensors`, md5 ac686bc866d8cf8dad0dc59bdef805f9, 125 MB, MIT; photos eLife 86873 |
| **our joint finder** (DINOv2-large in front of MoCapAnything V2's decoder, trained further) | 19 joints in 3D and in the picture | real forest apes 6.5-6.7 % of ape size (OpenApePose 10.0); painted clips, 3D: 12.7 % of the trunk for new movements, 9.4 for new clips | fails on the back, when rolling and out of the picture; bones vary 6-14 %; gives no path of the hips; depth on real apes never measured; strongly bent arms | `trackers/read_video.py pack`, job `read-video` on a T4 (11 min for ten clips), then `trackers/joints_look.py` | `joint-finder/reader-dino.pt` on the Drive (21 MB, `store.py get joint-finder`), sha256 2acc28ec...; trained by us on MIT weights, with DeepWild and ChimpACT (CC BY-NC) marks: private use |
| MoCapAnything V2 as published | 3D joints of any skeleton | painted clips 21 / 30 % of the trunk | needs the ape cut out on white | inside `reader.py` (`alone`) | github code and 464 MB weights, MIT; the commit and file are `CODE` and `WEIGHTS` in `reader.py` |
| RTMPose-x (human, 26 points) and ViTPose-b (animal, 17 points) on SAM 2.1 masks | points in the picture | on the unpainted render 5.1-6.5 % and 14.4 % of body length | RTMPose cannot read a silverback (73 % off); near and far limbs swap | `control/wbc/agility/ape_track.py` | fetched by the script |
| own skeleton solver on two views | 3D, fixed bones | 3 % of a leg without perspective, 22 % with it (not converged) | dropped by the owner 2026-12-25 | `control/wbc/agility/chimp_mocap.py`, proof `chimp_mocap_check.py`; the simpler merging of two views is `ape_multiview.py` | none |
| fit of our body to marks in one real video | 3D joints | elbow or knee limits missed: 5 of 12 inside the limits | unfinished | `video_fit.py` on the local branch `ape-movements-unfinished` (5cd0914d7), see [ape-movement-physics.md](ape-movement-physics.md) | none |

**Use now:** the sides and places of our own joints are known, so a painted clip is checked with OpenApePose against the plain render (`ape_pose_check.py`, called by `videos/variety.py check`). For any other video take the joint finder and look at 12 pictures a clip.

```sh
# a check of painted clips: DIR/in/CLIP.mp4 (and CLIP.npy with boxes) -> DIR/out/CLIP.npz; the weights lie in DIR/w48.safetensors
bash control/ape_movement/trackers/ape_pose.sh DIR
# joints of whole videos: pack on the laptop, read on a Colab T4, look at the result
.venv-pose/bin/python control/ape_movement/trackers/read_video.py pack JOB/data artifacts/ape-movement/joint-finder/reader-dino.pt WINDOWS_DIR CLIP.mp4=TRACK.npz=chimp
.venv-colab/bin/python -B control/ape_movement/shared/launch.py --job read-video bundle --work JOB
.venv-colab/bin/python -B -u control/ape_movement/shared/wait_for_card.py --jobs read-video=JOB
.venv-pose/bin/python control/ape_movement/trackers/joints_look.py JOB/result/evidence/read/joints.npz CLIP_DIR OUT_DIR --fps 24
```

For `WINDOWS_DIR`, copy the DeepWild and ChimpACT pairs of `out/windows.{npz,mp4}` as `real.{npz,mp4}` and `zoo.{npz,mp4}`. Add `painted.{npz,mp4}` with `training_data/reader_data.py painted WINDOWS_DIR/painted.npz artifacts/ape-movement/painted-clips`. The packer uses all three tables and only the painted video. The training job needs all six files in `JOB/data`. The first reader's original scoring code is at `1ca363482`. The current `trackers/trials/openapepose_yardstick.py` takes the centre of the 17-frame windows. Use `trackers/trials/video_consistency.py JOINTS.npz` for projection and bone statistics and `pose_overlay.py` for the earlier OpenApePose comparison.

**What is left of the training runs.** The finder's weights are safe. The answers and reports of its two runs and the joints read from the 27 generated clips were lost on 2026-12-28 with the cache (owner's go to another session); the numbers below are the record. The last training samples (665 MB: DeepWild, ChimpACT and painted windows) are in the Drive's job folder `robot-learning-lab/v1/cove50-wbc-joint-reader/*/input.tar.gz`; otherwise cut them again with `reader_data.py`.

**Training the joint finder again** (later phases): samples with `training_data/reader_data.py` (deepwild, chimpact, painted), job `joint-reader` on an L4 or `trackers/trials/rent_reader.sh` on a rented card (RTX 6000 Ada, 1.9 h, $2.02 for twelve runs of 2,000 steps); on a T4 24 min a run of 2,500 steps. `trackers/trials/reader_dry_run.py` is a historical CPU training rehearsal. Current rules reserve training and smoke checks for GPU jobs. Scores against OpenApePose and against Cosmos: `trials/{openapepose_yardstick,compare_first_run,compare_cosmos_dino}.py`.

## Experiments

| when | question | answer | script |
|---|---|---|---|
| 12-24 | 2D tracks of generated clips as motion for the robot | tracks look good; 8 of 12 moves ended early in simulation, 25-40 % of the pictures physically impossible | `ape_track.py`; [movement-set.md](movement-set.md) 1-11 |
| 12-25 | one skeleton fitted to two views in one split-screen clip | the two halves do not show the same motion (hop wrists 50-80 % of a leg apart); with perspective not converged | `chimp_mocap.py`, `ape_multiview.py` |
| 12-26 | an ape-trained model instead of a human one | reads all three species, mixes up the sides | `ape_pose.py` |
| 12-27 | that model against hand marks | good trunk, elbows and knees; bad wrists | `deepwild.py`, `chimpact.py` |
| 12-27 | MoCapAnything V2 trained further on ours | a third less error than OpenApePose on a forest never seen; painted clips give the depth | `reader.py` |
| 12-28 | the same on 27 generated clips | follows almost all by eye | `read_video.py` |
| 12-28 | 3D joints on ten Cosmos Super clips, by an independent viewer | 5 of 10 followed (its 2D points 7 of 10), hypothesis of 7 refuted. Both counts were made by an AI viewer, not by a person | `joints_look.py`, `trials/count_*.py` |
| 12-28 | is depth right on a real ape, two phones (MBW-Zoo) | cannot be tested, the cameras stand side by side | `mbw.py`, `mbw.sh` |
| not run | CAST-L or ActionMeshV2, published trackers with fixed bones | planned as the next comparison, dropped when joints began to come from our own animation (T-thr4ec) | none |
| not run | marks by people on 5 key pictures a second and a point tracker between them | method research only; no ready tracker has a published 3D error on a real ape; 30-60 min a clip is a guess | T-38vkey |

**What the reviews of the two-view solver found** (Gemini, three rounds, 2026-12-25; the code has the fixes): three-angle shoulders and hips lock at 90 degrees, which apes use, so ball joints; dividing the error by the fitted camera scale lets the skeleton shrink, so the scale is fixed; swapping left and right has to swap the confidences too and must come before smoothing, or a swap smears over 9 pictures; comparing time offsets over windows of different length rewards extreme offsets; a missing joint filled in by interpolation still pulls the fit. A limb is called a tracker error when the two trackers differ by more than 15 % of a leg, a generator error when they agree but the views differ by more than 18 %.

**First run of the reading job on Super's clips:** 3D against own 2D is 3.8-5.1 % also where the left arm or the legs are plainly wrong, so that number does not reveal misses; the sheets with 12 pictures do.

The parts below are the record of each experiment.

## Record, as written at the time

**Pose model.** OpenApePose HRNet-W48 (72 000 photos of six ape species), run only through `ape_pose.sh`, which locks it in. Tested first on the plain apes, whose joints are
known: elbows and knees 3.5-5.6 % of the shoulder-to-hip distance off, hips 7-8; wrists and ankles 13-17, mostly because it marks hands and feet a little lower. It reads the silverback,
which the human-trained finder could not. It mixes up left and right.

**Our ape model against people's marks (217 marked apes from DeepWild, boxes from the marks, % of the ape's larger side):**

| joint | median | within 10 % |
|---|---|---|
| shoulder | 4.1 | 82 % |
| elbow | 5.9 | 71 % |
| knee | 4.9 | 75 % |
| ankle | 9.5 | 53 % |
| wrist | 15.0 | 24 %: it sits about a third of a forearm too far down, on the hand |

This is with left and right limbs sorted out afterwards: **the model names them no better than a coin (49-51 % swapped)**, and its confidence does not tell good joints from bad. So it can check
painted clips, whose sides we know, but cannot mark real videos alone; hand-marked frames come first, and some DeepWild clips stay out of training as the test.

On 240 apes of the ChimpACT sample the same model is weaker: seen elbows, knees and shoulders within 10 % in 57, 62 and 57 %, hidden ones in 14-22 %, left and right swapped in 24 %. Small,
sitting and overlapping apes are the hard case.

### One pose layout, and why it must end in 3D (2026-12-27, `layout.py`)

| | our painted clips | DeepWild | ChimpACT |
|---|---|---|---|
| shoulders, elbows, wrists, knees, ankles, neck | exact | by hand | by hand |
| hips | left and right | left and right | one point, low on the rump |
| face | head joint inside the skull | eyes, ears, nose | eyes, lips |
| knuckles, toes | yes | no | no |
| hidden joints | exact | left out | estimated, flagged |
| depth (3D), every frame, timing | yes | no | no |

- **Shared layout: 13 points every source has (face, neck, hips' middle, 5 each side) and 4 only ours has (knuckles, toes).** A missing point is left empty and teaches nothing.
- **Target: 3D.** The robot needs joint angles and their timing; in a flat picture a bent knee and a leg pointing at the camera look the same. The reader puts out 17 points in 3D, seen from the camera
  and in trunk lengths, since one camera cannot tell size. Our painted clips teach depth directly. Real clips teach through the picture: the 3D pose, projected, has to land on the hand marks.
- **Bones keep their length** over a clip; that ties depth down on real clips too. Angles then come from fitting one skeleton of fixed bone lengths (`plain_ape.py` has it) to the 3D points.
- **The same word means different places:** ChimpACT's hip lies at the bottom of the rump, DeepWild's neck on the hump between the shoulders. So each real source gets its own small learned offset
  per joint instead of pulling the skeleton about.
- **What we cannot test:** no real ape video with true 3D joints is known to us. On real clips the test is 2D (held-out hand marks) plus steady bone lengths; 3D is only measured on painted clips held out by
  movement, place and species.

### Step A: MoCapAnything V2 on apes, as published and trained further (2026-12-27, Colab T4, 1.5 h, no rental)

`reader_data.py` and `shared/locked.sh` cut the samples (2,728 DeepWild, 1,037 ChimpACT, 50 painted clips), `reader.py` trains and scores, `reader_look.py` shows. Used: the video-to-pose half only (3D places); its rotations are left
aside, angles come from the places. 2,500 steps, **one random start each**, not the planned three (24 min a run on a T4). Held back as planned: 826 apes of the Budongo forest (29 clips), 147 of one zoo clip, 14 painted clips.

| | real forest: median off, % of ape's size | within 10 % | sides swapped | zoo: median | painted, 3D off, % of trunk: new movements / new clips | elbow, knee, hip off, degrees (new movements) |
|---|---|---|---|---|---|---|
| average pose | 30.1 | 10 % | 55 % | 18.7 | 55 / 46 | 94, 47, 38 |
| OpenApePose, its marking habits corrected | 10.0 | 50 % | 41 % | 16.5 | no 3D | - |
| the same with sides told | 6.9 | 61 % | - | 15.2 | no 3D | - |
| MoCapAnything V2 as published, ape cut out on white | not measured | | | | 21 / 30 | 40, 44, 13 |
| trained on real and painted | **6.5** | 68 % | 13 % | 8.8 | **12 / 10** | 16, 12, 7 |
| trained on real only | **6.0** | 71 % | 13 % | 7.7 | 30 / 44 | 31, 23, 11 |
| trained on painted only | 12.8 | 37 % | 17 % | 10.7 | 13 / 11 | 14, 10, 7 |

- **A ready-made decoder of 10 million weights, trained 24 minutes, beats the finder we used** on real apes in a forest it never saw: a third less error (resampling whole clips: 16-49 % less, better in 21 of 29 clips), and it
  names left and right. Against OpenApePose with the sides told it is 11 % better, not certain (24 % better to 3 % worse).
- **Painted clips are what gives depth:** without them the 3D is 30-44 % of the trunk off (17 % even after turning and sizing every frame onto the truth, 8 % with them).
- **They do not make it better at finding joints in real pictures:** 7.5 % worse than real only (1-15 %). Not a fair test yet: with both, half of each batch is painted, so it saw half as many real apes.
- Weakest: strongly bent arms in a movement it never saw (drinking: elbow 32-41 degrees off, in the other clips 5-24), limbs reaching out sideways are read too narrow, front views (gorilla02: 23 % of the trunk).
- Bones change length by 4.8 % within a clip; the skeleton of fixed lengths is not fitted yet.
- The 3D score is the best case (same painter, same ape model); on real apes the 3D is unmeasured and only looks plausible.

**Step 2, stopped before any GPU time (2026-12-28, `mbw.py`, `mbw.sh`).** The ape of MBW-Zoo is a young gorilla; 13 frames are marked by hand in both views, all 16 joints. The two phones stood almost side by side: the background puts them
about 2-7 degrees apart (rough, focal length unknown), and after matching size, turn and shift the marks of the two views differ by 4.3 % of ape size, sideways barely more than up and down (4.1 against 3.5 %). A second camera beside the first can move joints sideways
only, so about 2 % is depth and the rest marking error: right and wrong depth would score alike. Usable as a real 2D test on a gorilla (26 marked pictures), not for depth. No other open video of an ape from two cameras was found.
Owner, 2026-12-28: depth test skipped for now; every movement read from video carries that doubt.

**First job with it (T4, `read_video.py`).** The DINOv2 reader follows the ape in almost all of 27 generated clips (Google Flow, Cosmos Super), including hops, walking upright, climbing over a log and jumping from a crate. It fails on the back,
when rolling and when the ape leaves the picture. Bones vary 6-14 %, and the 3D skeleton lies 3-7 % from the reader's own 2D. Nothing here measures true depth.

### Joints on those ten (2026-12-28, `read_video.py`, Colab T4, 11 min; `joints_look.py`)

An independent viewer scored the reader’s **2D predictions** on 12 evenly spaced frames per clip (120 total). Under the rule set before viewing, the visible head, trunk, hips, knees, ankles, shoulders, elbows and wrists must lie within about one limb width of the correct part. Hidden joints, fingers and toes do not count. A clip needs at least 10 of 12.

The revised video plays all 189 frames per clip at the requested 60 frames/s, overriding the files’ 24 frames/s metadata. It overlays the **3D projection**. The sheets retain the scored 2D predictions. For each frame we fit scale and translation to those predictions using the camera-facing coordinates of the 3D joints. The gap is the median joint distance as a percentage of the larger 2D joint span (width or height), then the median over all 189 frames. Bone variation is the median across 18 bones of each length’s standard deviation over time divided by its own mean.

| clip | frames on the ape, of 12 | bone variation (%) | 3D to own 2D gap (%) | the video itself |
|---|---|---|---|---|
| hops | 12 | 7.8 | 3.5 | |
| run on two legs | 12 | 7.6 | 3.2 | crouched, mostly on four limbs, not a two-legged run; near and far leg swap at 177-181 |
| chest beat | 12 | 6.5 | 5.1 | |
| knuckle walk | 12 | 6.2 | 3.4 | |
| leap onto a crate | 12 | 8.5 | 5.3 | top of the head cut off from about 86 |
| vertical jump | 11 | 11.3 | 4.2 | head and arms out of the picture, about 69-172 |
| scramble over a log | 10 | 8.1 | 5.2 | far hand without a forearm, 104-128 |
| forward roll | 9 | 18.0 | 6.9 | body melts, about 68-126 |
| side tumble | 9, 1 unsure | 14.0 | 6.5 | extra limb 72-96; rolls onto the back and returns the same way |
| get up from the back | 7 | 13.5 | 5.3 | the legs swap identity while rolling over |

**7 of 10 followed in 2D.** In the vertical jump the reader invents the arms it cannot see; counted as wrong, that clip has 8 of 12 and the result is 6 of 10. Hands and toes are clearly worse than the main joints. Where the reader fails the video is
often wrong too, so a better reader alone will not rescue the roll. Agreement between the two predictions cannot establish true depth.

**The same rule on the projected 3D joints: 5 of 10, the hypothesis of 7 fails** (a second independent viewer, same 120 frames). These are the joints that would go onto APE0, so this count is the one that matters. Joints drawn for parts outside the
picture are not counted against a frame unless they displace visible ones, as in the vertical jump.

| clip | on / off / unsure, of 12 | what is wrong |
|---|---|---|
| knuckle walk, hops, chest beat | 12 / 0 / 0 each | |
| run on two legs | 11 / 1 / 0 | right arm once |
| leap onto a crate | 10 / 1 / 1 | left ankle, right knee too low; exactly at the limit |
| scramble over a log | 8 / 3 / 1 | wrists, head |
| vertical jump | 7 / 4 / 1 | hips and knees too low while the upper body is out of the picture |
| forward roll | 8 / 2 / 2 | skeleton collapses, where the ape melts |
| side tumble | 8 / 3 / 1 | legs collapse |
| get up from the back | 7 / 3 / 2 | knees on the belly, legs tangled |

## The two-view solver of 2026-12-25: aim

How we get a chimpanzee's 3D motion per move, with a confidence per frame, from which APE0's proportions and motor
needs follow. Owner's direction (2026-12-25): a realistic chimp skeleton model whose joint curves are physically
possible; tracking is an optimization of that model against the videos; reason about what cannot change in a real
skeleton, separate physics from AI artifacts and tracking errors; bring several sources together (generated multi-view
video, CGI-style re-tracking with a 3D chimp model, world models, real chimp footage) and fuse them by how far each can
be trusted; cross-examine each piece with Gemini Neon (`agy`) and iterate.

### Two-view solver: What cannot change (the invariants)

| scope | invariant | how it enters |
|---|---|---|
| one video | bone lengths, joint structure (hinge vs ball), joint limits, left = right | one skeleton per video, hard joint bounds |
| one video set (views generated together) | the same chimp: same skeleton, same motion at the same time, static cameras, one floor | one skeleton per set; views share states; per-view camera and time offset |
| all sets | the same species: proportions within growth and individual variation | per-set skeleton pulled to one consensus; consensus pulled to the literature |
| physics | gravity: in flight the centre of mass falls at g and angular momentum is constant; no floor penetration; a supporting foot or hand does not slide; contact forces push only, inside friction; joint speed and acceleration within what muscle can make | soft terms in the fit; their residuals are the artifact detectors |

Literature skeleton: Schoonaert et al. 2007 (J Anat 210:518, PMC2375742), Table 2, 53 chimpanzees, immature (n = 14,
under 12 years) separate: segment lengths as % of stature (trunk + thigh + shank): trunk (acromion to greater
trochanter) 48.8, upper arm 27.1, forearm 27.8, hand 23.6, thigh 26.2, shank 25.0, foot 23.0, head 23.2; segment masses
(% body mass): trunk 55.8, head 6.6, thigh 6.3, upper arm 3.5, shank 2.9, forearm 2.7, foot 1.8, hand 1.6. No breadths
(shoulder, hip) found yet; joint ranges of motion: no chimpanzee table found (PMC4023689: apes' hips abduct and rotate
more), so the limits are anatomical guesses and an open question.

### Two-view solver: Where errors come from, and how each shows

| source | examples | signature in the fit |
|---|---|---|
| tracker | left/right swap, occluded joint guessed, jitter, human-model joint offsets on a chimp | one joint, one view, often low confidence, high frequency; the other view disagrees |
| AI video generator | slow or floating flight, a limb that stretches or morphs, views that do not show the same instant, sliding feet, impossible contacts | the views agree with each other but break an invariant: bone length, gravity, no-slip |
| our model | wrong limits, wrong joint structure, wrong proportions | systematic across clips and sets; joints parked at a limit |

The measure is tracking error (model against each view, per frame and joint, in % of the leg's image length), with
each large residual attributed to one of these three by its signature, not a single pass/fail count.

### Two-view solver: Stages

Each stage: build, run on the test sets, cross-examine with Gemini Neon (`agy --mode plan --model gemini-4-neon-xhigh`,
read-only) on code and results, fix, rerun. After two rounds without progress, change the setup, not the parameters.

1. Solver with the invariants: per-video skeleton, per-set skeleton, consensus, literature prior, limits, smoothness,
   floor (`control/wbc/agility/chimp_mocap.py`). Exit: converges, tracking error per view reported per frame.
2. Ground truth: render a known skeleton motion from the same cameras, track it, solve it; the recovered error is what
   the pipeline itself costs. Exit: error per joint and view known.
3. Physics terms (gravity in flight, no-slip, contact forces) and residual attribution: tracker vs AI vs model.
4. More evidence per frame: silhouettes (SAM masks we already compute), CGI re-tracking with a chimp model.
5. More sources: several video sets per move in different scenes, a third raised view, real footage, world models.
6. Fusion: every source a likelihood weighted by its measured trust (stage 2), one estimate with a confidence per frame.

### Two-view solver: Results

### Solver on known motion (`chimp_mocap_check.py`, 2026-12-25)

Three scripted motions, tracker-like faults (about 2% of a leg noise, 5% missing, 5% left/right swaps), 72 frames.
Error of the recovered 3D points, % of the leg, median / 90th percentile:

| cameras | hops, arms raised sideways | knuckle-walk, .9 leg/s | chest beat |
|---|---|---|---|
| no perspective (as the solver assumed) | 3.3 / 5.3 | 3.4 / 6.2 | 2.8 / 4.6 |
| real perspective, 8 legs away | 6.6 / 23.3 | 22.2 / 56.8 (not converged) | 5.6 / 10.3 |

This is the solver's own cost, not the trackers' on chimp images. What the test and the reviews changed: tracking
error divided by the fitted camera scale let the skeleton shrink (Gemini); three-angle shoulders and hips lock in poses
the ape uses, now ball joints; one mislabelled frame could start a full spin; body and cameras could tilt together.

### Three split-screen sets (2026-12-25, one skeleton per set, no perspective yet)

Tracking error of the human-model points, % of the leg, median / 90th percentile: hops side 4.3 / 16.7, front 4.2 /
10.5; knuckle-walk 4.7 / 10.4 and 5.7 / 13.9; chest beat 4.3 / 9.8 and 4.6 / 11.5.

- **Generator artifact, proven without any skeleton:** in the hops set the wrists' height above the neck differs
  between the panels by 50-80% of a leg from about frame 35 to 85, in both trackers, and the images show it: hands above
  the head from the side, beside it from the front at the same instant. Split-screen views are not one motion for the
  arms there; section 11 of movement-set.md checked timing only and missed it.
- Knuckle-walk and chest beat have large but steady height gaps between panels: camera perspective and elevation, the
  next change.
- The earlier single-clip figure (3.9%) came from the version whose skeleton could shrink, and is void.

### Landmark places per tracker (2026-12-25)

The human model marks the hip 9-20% of a leg above the animal model's, the knee mostly 4-14%, with usually 2-5%
wobble: different spots, not guesses. Each tracker's shoulder, hip and knee now has its own fitted place along the
limb. Real clips improve a little (chest beat side view p90 9.7 to 8.4, knuckle-walk side animal 14.8 to 11.2) and false
"tracker" flags drop (hops left leg 80% to 1%). **Not yet sound:** where the legs hardly move the place slides along the
limb unseen; on known motion the chest beat got worse, 3D median 3.1% to 19.5% of the leg (hops 3.8 to 4.3, walk 12.6 to
14.7). It needs a constraint before the numbers above count as better.
