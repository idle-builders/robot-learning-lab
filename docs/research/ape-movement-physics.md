# Ape movements in 3D, and whether they are physically possible

Our own bodies and movements for apes, the measured values behind them and the check that rejects impossible ones. Code: `control/ape_movement/movements/`, the body in `control/ape_movement/shared/plain_ape.py`. The movements on the robot's body and its motors: [movement-set.md](movement-set.md).

## What works now, and how to run it

```sh
.venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --prove                    # 58 of 58 right, 45 s
.venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --move chimp:gallop        # one movement that nobody has painted
.venv-pose/bin/python control/ape_movement/shared/plain_ape.py --species chimp --move climb --out DIR --format ltx      # render it
.venv-pose/bin/python control/ape_movement/movements/page/from_moves.py ENTRIES                        # entries for the page from the old movements
.venv-pose/bin/python control/ape_movement/movements/page/export.py [ENTRIES OUT PHYSICS_DIR]          # the owner's page; holds back everything with a problem
.venv-control/bin/python -B control/ape_movement/movements/bone_check.py climb sit_eat                 # bone lengths, floor and jumps between pictures
.venv/bin/python control/ape_movement/movements/build_values.py                                       # writes primate_values.json; build_repertoire.py the other table
```

Three bodies (chimpanzee, bonobo, gorilla) and 21 movements exist. 22 of the 50 painted clips pass the physics check; 0 of the 32 species-and-movement pairs pass the page, because none has a real start picture.

### The rules of the physics check

Fixed by the builder before the owner's decisions were read, then changed after an independent review; the last rule was written after the decisions were known.

| rule | fails when | from |
|---|---|---|
| forces | more than 10 % of body weight unexplained in more than 10 % of the time; or one stretch whose missing force would carry the body 3 cm off course (100 % for .08 s, 30 % for .14 s, 10 % for .25 s) | ours |
| balance | standing under .15 m/s for .3 s, the point where the ground must push lies more than 10 % of the foot length outside the support (chimp 2.5, bonobo 2.2, gorilla 2.7 cm) | soft edge 1.5 cm, error 1 cm |
| cutting in | a hand or foot over 3 cm, another part over 5 cm, for .1 s | |
| slipping | a carrying hand or foot slides over 2 cm in one contact | skin on bone, assumed |
| jumps | a joint 1.5 cm off its path in 5 ms; a speed step of 3 m/s within 10 ms only together with a failing force | |
| thigh outward | past the measured mean + 2 standard deviations: chimp 79, gorilla 57 degrees | Hammond 2014, PMC4023689 |
| grip | hand holds 2 body weights, foot 1; twist by squeeze (1 and .5 body weights) and friction .8; a pole over 3 cm deep in a hand | assumed, no ape measured |
| resting on nothing | a hand or foot slower than .1 m/s for .5 s within 15 cm of the ground that touches nothing, or 2-6 cm off the pole | the owner's comments |

Touching = within 1.5 cm (fur), holding = within 2 cm. Weights: chimp 56 kg, bonobo 42.7, gorilla 169.5. The forces agree with MuJoCo to .27 %, and with an independent route (`trials/indep.py`: mass points, no smoothing) to .5-3 % of weight. Wrong knuckle walks on purpose (feet sliding .1-.6 m/s, stride or tempo x 1.5, trunk 15 cm forward or 10 cm sideways, 3 cm off the ground, hands 5 cm up) all fail; sliding at .05 m/s, 1 cm off the ground and a trunk bobbing 3 cm pass (`trials/wrong.py`).

**Against the owner's 42 decisions:** 16 of 18 movement rejections found (missed: two drinks, o09 and o14), 7 of 20 approved clips flagged (new after the resting rule: m12, o23), 3 of 4 rejected for the painting flagged. Before the review it was 14 and 5. The owner judged carry walk, arm hang, drink and climbing down both ways.

**What the reviewer found out about single movements** (`trials/{sens,arm,react,misc,why}.py`): the upright walk falls in 85-89 % of the time whatever the smoothing (30-200 ms), friction (.5-1.5) or limb weights (25 % either way); moving the trunk 4 cm sideways and 2 cm back (chimp), 2 cm (bonobo), 4 cm back and 3 cm sideways (gorilla) repairs it. The gallop falls in 82-91 %. Chest beat: a counter-turn of the trunk of 8 degrees cuts the missing twist from .49 to .12, and its stand is 7 cm too far forward. Arm hang fails while one hand holds, because the body stays 12 cm beside that hand.

### Our movements against published values

| | inside the published range | outside |
|---|---|---|
| gorilla knuckle walk | .66 m/s, 1.04 m, 1.58 s, foot share .65 (males .60-.71, 1.0, 1.46-1.67) | |
| chimp knuckle walk | .84 m/s (.84 +/- .19), foot share .66 (.65) | 1.07 s a stride, adults 1.35 (1.11-1.72) |
| upright walk | gorilla 1.40 s, .70 (1.39, .70 +/- .09); bonobo foot share .66 (.58-.75), trunk 70 | chimp stride .80 m = 1.42 legs, published 2.08 |
| gallop | | chimp 1.47 m at 2.8 m/s, fast chimps about 2.0-2.5 m |
| bonobo knuckle walk | | trunk 15 degrees, published 30 |
| climbing | | bonobo .58 m/s and .73 m, slower and shorter than nearly all; gorilla cycle 2.0 s, published 2.7 +/- .8, males 2.4 +/- .4 |
| bonobo jump | rise .67 m, air .74 s, push .45 s | hip 79 degrees at the deepest and 173 at most, measured 20 and 143; our force still grows at take-off (3.2 body weights), the real one peaks at 2.6 a tenth of a second before |
| chest beat | 13.7 beats a second | 1.5 s and 20 beats, typical .65 s and 8 beats (.17-2.82 s, 3-27) |

**Climbing order.** `moves.py` lets the foot land .46 (chimp) and .62 (gorilla) of a cycle after the hand of the same side; Neufuss 2018 defines it as the hand after the foot. Ours therefore gives .54 and .38. Repair: one minus the foot times. One reader's finding, to be checked in the source.

**Statements in our code and texts that do not hold:** chimp upright walk .72 s and .80 m are from 5.5-year-olds with .39 m legs, put on an adult with .56 m legs (adults 1.03 s). Trunk 30-35 degrees forward (Johnson 2021) is what humans were told to do. Bonobo .58-.75 and 70 degrees are in Alexander 2004, not D'Aout 2004. Bonobo climb 1.25 s, .65, .73 m "Isler 2003": that study used a rope. "3.1 shanks" has no source. Scholz's .72-.78 m are the best jumps, all are .53-.78 and the .74 s one was .67 m. "Nothing published on fast apes" is wrong: Alexander 2004, fig. 1, has stride against speed. Hunt's shares are of all observed time, not of locomotion. Gorillas climb in 36.3 % of tree locomotion (the text says 35 %); chimps' 56 % (King 2024) was not found in the paper; gorillas upright in 6 % is unconfirmed, King has 13.8 % of tree locomotion.

### Which movement is typical for whom

`primate_repertoire.json`: common = 10 % or more of locomotion or posture, or called normal by the source; occasional 1-10 %; rare under 1 %; shares have different bases, read `share_of`. Of our 32 pairs, by clip: typical 30 (all 18 knuckle walks; chimp arm hang, climb down, drink, sit down, swagger; bonobo sit down, eat, scratch, beg; gorilla chest beat, sit and eat); occasional 15 (chimp carry, gallop, swing along, upright walk; bonobo arm hang, carry, climb, drink, reach up, swagger, swing along; gorilla climb down, gallop, drink); not typical 2, both bonobo squat jumps (trained laboratory test); frequency not found 3 (bonobo forage, gorilla look around and reach up).

Gorillas and poles: wild lowland gorillas climb in 36 % of their tree movement (silverback 48 %), about 10 % of all movement; Virunga mountain gorillas under 1 %; 14 Bwindi gorillas slid down in 75 % of filmed descents with the feet on the trunk. Sources disagree on the somersault (absent in wild Wamba bonobos, seen in zoo juveniles), the siamang's hand-over-hand (38 or 77 %) and the chimp's (.6 or 5 %).

**No published number found:** gallop footfalls, ground share or air time of any ape; measured top speeds (32 km/h for the gorilla is a guess of 1983); arm-swinging speed of the great apes; climbing stride in metres of chimp, gorilla, orangutan; stride in metres of chimp and bonobo knuckle walk (Saunders 2017 prints 4 m, impossible); jumps of chimp, gorilla, orangutan, macaque, baboon, langur; drop heights; how long sitting down, reaching, begging, scratching, eating and drinking take. Papers behind a paywall that would close most: Pontzer 2014, Aerts 2000, Isler 2002, 2003 and 2005, Finestone 2018, Dunbar 2004, Vereecke 2006.

## Experiments

| when | what | result | script |
|---|---|---|---|
| 12-26 | knuckle walk solved from planted hands and feet | three species within 14 degrees of measured joint angles | `plain_ape.py` |
| 12-26 | against measured walking gorillas | 6.7 cm off, the two males differ by 6.4 | `gorilla_check.py` |
| 12-26, 27 | 20 more movements | drawn from tables, most timing assumed | `moves.py` |
| 12-28 | physics check, reviewed | usable as a gate | `moves_physics.py`, `trials/` |
| 12-28 | the owner's 3D page | gate works, nothing passes yet | `page/`, its proof `trials/prove_page_gate.py` |
| 12-28 | joints from marks in one real video | 5 of 12 inside the limits | `video_fit.py`, unfinished branch |

The parts below are the record, the state for the movement design first.

## Record, as written at the time

## State at the end of 2026-12-28, for the movement design

Start here for the next round. Order set by the owner: "Current focus start image, then movement generation / tuning , then video generation, then training and validation data split, the phases after are still open".

**The owner's decisions and rules in force**

- Of 50 painted clips the owner judged 42: 20 approved, 22 rejected, 18 of them for the movement. Joints follow the video well; many movements are not physically right or not right for the species, and the first pictures visibly come from an image program.
- Movements are designed anew from real videos, "one agent per movement which goes out to study real primate videos to get an understanding where it applies and which variations are necessary for which primate type".
- First pictures are real photographs or frames of real videos: "at least 50 start images probably more like 100-200 to be able to work off of 10 or so movements and get the correct orientation for from that move for that start image". Pose and direction of the picture have to fit the movement.
- The owner reviews the 3D animation together with its start picture, objects included, each movement once, and only when every check passes. Nothing is painted before that approval; afterwards every clip is approved too.
- Videos made by Cosmos are never training data. Typical values and the movements a species really does come from published research.

**What exists and works** (tools in `control/ape_movement/`, data in `artifacts/ape-movement/`, never in Git)

| what | where and how | state |
|---|---|---|
| physics check | `.venv-control/bin/python -B control/ape_movement/movements/moves_physics.py --prove`; `--move chimp:gallop` for one movement | 58 of 58 proofs right; of the 50 old clips 22 pass |
| page and its gate | `.venv-pose/bin/python control/ape_movement/movements/page/export.py [ENTRIES OUT PHYSICS_DIR]`, entry format in its header; `from_moves.py` writes entries for the old movements | shows 0 of the 32 old movements, as it should: none has a real start picture |
| typical values | `primate_values.json`, 248 entries: speed, stride, jumps, joint angles, body sizes | sources in every entry; some second-hand or read off graphs, said there |
| who does what | `primate_repertoire.json`, 249 entries: how often a species does a movement, where, who | shares have different bases: read `share_of` |
| closed-off look at downloads | `control/ape_movement/shared/locked.sh start_images/video_look.py sheets DIR` | used on three videos |
| old clips and decisions | `painted-clips/`, their plans and checks in `control/ape_movement/videos/sets/`, `decisions/`, physics reports in `physics/` | 50 clips with joints |
| real videos | `real-videos/`, makers and licences in `SOURCES.md` | two usable stretches: mountain gorilla climbing a trunk, pictures 432-575 at 25/s; lowland gorilla standing on three limbs and bringing a fig to its mouth, 224-314 at 30/s. No walk. The orangutan's fur hides its limbs |

**Unfinished**

- **Start images: the search is still running**, started again in the evening. Pictures in `artifacts/ape-clips/start-images/SPECIES/NNN/start.png`, lists beside them (`chimpanzee-bonobo.json`, `gorilla.json`, `orangutan-gibbon.json`, `monkeys.json`: movements each can start, direction, support, source and licence). Final counts follow; the owner has accepted none yet.
- **Hands that grip, a back that bends, bodies for orangutan, gibbon, siamang and baboon**: `plain_ape.py` on the local branch `ape-movements-unfinished` (5cd0914d7), unreviewed. The physics check and the page do not know them: `--prove` stops at the orangutan, which has no weight there. Many sizes of the new bodies are assumed; the comments say which.
- **3D joints from marks in one real video**: `video_fit.py` on the same branch. Its own proof fails. Limits set beforehand: middle joint error 8 % of trunk, elbow and knee 10 degrees. Four measured gorilla walks, three made-up cameras each, no animal's own lengths used:

  | walk to the line of sight | joints, % of trunk | elbow, degrees | knee, degrees | inside the limits |
  |---|---|---|---|---|
  | 90, from the side | 6.9-8.7 | 13.4-19.0 | 3.0-6.1 | 0 of 3 |
  | 60 | 6.4-7.3 | 6.5-6.8 | 3.1-4.7 | 3 of 3 |
  | 120 | 7.7-8.6 | 3.1-5.9 | 2.8-3.5 | 2 of 3 |
  | 45 | 10.4-13.2 | 5.3-10.2 | 5.9-7.2 | 0 of 3 |

  The first versions had 0 of 12; corrections to size, sideways posture and how fast swinging hands and feet may speed up brought 5. The last of these was taken from all 16 measured walks, the four tested ones too, so 5 of 12 is on the kind side. No real video has been fitted and no movement made from one.

**Known errors of the old movements** (one reading of the papers; check against the source before use)

- Climbing: hand and foot land in reversed order, elbows never straighten (85-88 degrees; wild chimps 126 going up, 160 down), climbing down is climbing up played backwards, the gorilla's cycle is short (2.0 against 2.7 s).
- Bonobo jump: starts too upright, leaves too straight, hips dip at the push; also a trained laboratory test, not typical behaviour. Bonobo knuckle walk: trunk 15 instead of about 30 degrees.
- Chimp: upright walk uses the numbers of five-year-olds on an adult; knuckle walk 1.07 s a stride, adults 1.35; gallop stride 1.47 m, fast chimps about 2.0-2.5.
- Upright walk and gallop fall in all three species; moving the trunk about 4 cm sideways and 2 cm back lets the chimp's upright walk pass. In arm hangs the branch runs through the hand. Seated hands rest on air.
- Chest beat lasts 1.5 s, typical .65 s; the trunk does not answer the arms.

**Known limits**

- The physics check found 16 of 18 movements the owner rejected and also flags 7 of 20 approved ones. One rule was written after those decisions were known, so new movements are its first real test. Grip strength and friction are assumed. It does not see whether a movement looks like the species.
- The page's limits for the fit to the start picture (5 % of trunk on average, worst joint 10 %, at least 10 marked joints) are not approved by the owner. Touch gestures on a real iPad are untested.
- Depth from one camera is unproven on real apes, and one camera cannot tell size.
- YouTube's terms forbid downloading, also for CC BY clips: only Wikimedia Commons and similar sources so far.
- No published numbers were found for ape gallop timing, arm-swing speed of the great apes, or how long sitting down, reaching and drinking take.

### Plain chimpanzee, bonobo and gorilla with their own knuckle walk (`plain_ape.py`, 2026-12-26)

**Body.** Smooth rounded cones around the skeleton. Segment lengths and widths: chimp and bonobo from Druelle 2018 (Table 2, widths read off
Fig. 2, about 3 mm); gorilla bones from bioRxiv 497636 (n = 22) scaled 7 % up to a male, limb thickness from Zihlman 2011 (segment masses at density
1). Shoulder-to-hip distance is read off CT skeletons (Visible Ape Project), one animal each, roughly. Assumed: head and neck shape, gorilla trunk width, coat 1.5 cm.

**Walk.** Knuckles and feet are planted and the rest is solved, then fitted to joint angles at touchdown, a third of the stride and liftoff:
chimp and gorilla from Ito 2026 (PMC13781622; the chimp curves are Pontzer 2014), bonobo legs from D'Aout 2001. Footfall timing: gorilla from Ito 2025
(PMC12575676); chimp and bonobo within published ranges. Degrees, walk / measured:

| | thigh | knee | upper arm | elbow |
|---|---|---|---|---|
| chimp | 28 12 5 / 31 15 13 | 13 43 60 / 14 29 63 | -2 -16 -28 / -3 -19 -26 | 30 26 21 / 31 24 23 |
| bonobo | 56 29 8 / 45 27 7 | 53 78 81 / 55 74 88 | 6 -15 -29 / none, chimp's used | 25 27 15 / none, chimp's used |
| gorilla | 25 1 -15 / 32 5 -15 | 15 32 38 / 13 27 38 | 20 2 -19 / 23 2 -20 | 8 5 10 / 8 0 4 |

Largest gaps: chimp knee 14 degrees at a third of the stride, bonobo thigh 11 at touchdown. Trunk sway, roll, yaw and bob, and the swing paths, are assumed: no
source gives them. The chimp's trunk is flatter (7 degrees) than measured (about 14).
Planted hands and feet move under 0.4 mm between frames; hand and foot of one side stay 8-14 cm apart.



### Our gorilla against real walking gorillas (`gorilla_check.py`, 2026-12-26)

Data: Ito & Ogihara, Zenodo 21784326 (CC BY 4.0, credit required): joint positions at 60 Hz, 3 adults, 16 walks of exactly one stride each, on a 15 cm wide
beam. Our gorilla is now built from the two males (GT, MT). Lengths as shares of thigh + shank:

| | real female / male / male | ours before | ours now |
|---|---|---|---|
| hip to shoulder | 1.24 / 1.10 / 1.06 | 0.90 | 1.08 |
| upper arm | 0.62 / 0.62 / 0.60 | 0.65 | 0.61 |
| wrist to knuckles | 0.28 / 0.27 / 0.27 | 0.21 | 0.27 |
| hip height | 1.02 / 1.11 / 1.14 | 1.07 | 1.10 |
| largest knee bend, degrees | 60 / 54 / 35 | 81 | 59 |
| largest elbow bend, degrees | 27 / 22 / 24 | 59 | 25 |

Side-view distance between our joints and the real males' over the stride, hips aligned and scaled to the same leg: 11.1 cm before, **6.7 cm now; the two real
males are 6.4 cm apart**. Trunk bob, sway, roll and yaw now come from the data too (sway perhaps affected by the beam). Still off: the knee
bends 31 degrees under load against 9-15, and the trunk rises 11 degrees against 13-16. Hand and foot track width stay assumed: the beam forced the animals to walk narrow.

So the painter's longer-trunked gorilla was right and our CT reading was wrong. **The chimp and bonobo trunks were read off CT the same way (0.89 and 0.87) and
are not corrected.** Their swing also folds too much: chimp knee 88 and elbow 71 degrees at most, against 71 and 35 in the published curves. (Both corrected the same day, below.)

### Chimp and bonobo corrected, and all three checked with an ape-trained pose model (2026-12-26)

**Bodies.** Trunk, acromion to greater trochanter: chimp 557 mm for a leg of 564 (Schoonaert 2007, Druelle 2018), joint centres 1.04 legs in Sellers' CT-based model, so 0.575 m
(was 0.50); bonobo 595 mm for 542, so 0.595 m (was 0.47). Swing lowered: chimp knee 72 degrees at most (published 71), elbow 47 (published 35). Bonobo knee 102, elbow 40.
Trunk movement of both is borrowed from the walking gorillas. Repaint: $0.65.

## Movements beyond the knuckle walk (2026-12-26, `control/ape_movement/movements/moves.py`)

**How often (wild chimps, waking time, Hunt 1991):** sitting 62 %, lying 12, arm-hanging 4.4, climbing 0.9, squatting 0.7, standing upright 0.3. In trees, gorillas climb up and down in 35 % of
their locomotion, chimps in 56 (King 2024). Upright walking is about 1 % of locomotion in chimps and bonobos, 6 in lowland gorillas.

| movement | who | measured | assumed |
|---|---|---|---|
| upright walk | all | chimp: 0.72 s, 0.80 m, duty 0.64, trunk 30-35 degrees forward, pelvis turning 41 degrees in all (Demes 2015, Thompson 2015, Johnson 2021); gorilla: 1.4 s, duty 0.70 (Saunders); bonobo: duty 0.58-0.75, trunk 70 degrees (D'Aout 2004) | bonobo cycle, gorilla stride and trunk, arm swing |
| chest beat | gorilla | 13.7 beats/s, 3-27 beats (Wright 2021) | rising and dropping |
| climb | all | cycle 1.6 / 1.25 / 1.3-2.7 s, duty 0.63 / 0.65 / 0.69-0.71, touchdown order of chimp and gorilla, trunk nearly parallel to a 6-10 cm pole (Neufuss 2017, 2018; Isler 2003) | bonobo order, distance to the pole |
| squat jump | bonobo | 0.72-0.78 m high, 0.74 s in the air, push of 0.45 s, arms overhead at take-off (Scholz 2006) | landing depth |
| look around, sit down, carry on three limbs | all | order and posture only (Kimura 1993, Hunt 1992, Watson 2009) | all timing |
| gallop | all | nothing: no footfall timing, duty or flight is published for any ape (searched 2026-12-26) | everything; order as in a transverse gallop |

Brachiation, somersaults, wrestling and getting up have no usable kinematics either. Not built yet: arm hanging, descending rump-first, sitting variants (the most frequent posture),
bipedal reaching.

## Plan since 2026-12-28: physically right ape movement on video, with fitting joints

Owner: "we need a model that creates physically realistic movement of primates. And movement is not an image but a video. And we want 3d joints that fit on that video." Worked out by two researchers separately (Claude, Codex gpt-6.3-astra),
then checked against each other. No rented GPUs for now, one Colab card (T4 or L4; larger cards were never granted).

**The bottleneck is the movement, not the reading of joints.** What rests on papers:

- Video models let things fall at 1.5-2.3 m/s2, small and large alike (2512.02016). A small adapter trained on 100 rendered clips brought Wan 5B from 1.8 to 6.4, balls only, still spread 1.2-16.6.
- Cosmos 3 Edge scores 33 on VideoPhy-2, Nano 60, Super 61 (2609.40358); on rigid bodies Edge 27, Wan2.2-5B 48 (2612.11319). No animal results for any.
- Video and joints made together gives the best motion (RoCoCo 2612.02450, two people; CoMoVi 2601.10632: motion error .35 against .82 when read from finished video), but with 11,000-80,000 clips and many GPUs. Nobody did it with
  tens of clips, on one GPU, or for apes.
- Generated clips read into motion, filtered and followed by a simulated robot dog: Uni-Mo 2606.28237 kept 68 % of clips. Known robot, 56 GPUs.
- Painting over a known movement (what we do) gives exact joints of the source; painting can still move limbs (15 of 25 kept in the third round).

**Our own numbers behind it.** The reader's 3D skeleton laid on real apes is 8.1 % of ape size off (its separate 2D output 6.9 %); depth on real apes is unmeasured. Steady bone lengths, left/right equality and smoothness do not tell good 3D from
bad on our painted clips (rank correlations -.8 to .4, sign changes with the training mix), so only a second camera can. The animated squat jump falls at 10.3 m/s2 (whole body, 9.3-12.6 momentarily). Our 19 movements are made by
hand: a model trained on them alone can only give them back.

| step | question | go on if | stop if | L4 hours (estimate) |
|---|---|---|---|---|
| 1 | Does a small untrained video model make usable ape movement? Edge, 8 clips, two with Super's words and first pictures (job `small-cosmos-videos`); then Wan2.2-5B on the same | 5 of 8 do what was asked, anatomy and camera steady enough to measure | 4 or fewer | .5-1.5 each |
| 2 | Is the reader's depth right on a real ape? MBW-Zoo: one knuckle-walking ape, two phones, 204 frames each (zenodo 7058567; download needs the owner's OK). Pose from camera 1 against the hand marks of camera 2 | a fifth less error than flat, mirrored-depth and average poses | no gain, or the two views too alike | .2 |
| 3 | Does generated movement give anything new after repair? 5 grounded movements we did not animate: read, fit fixed bones, planted feet and a path of the hips, reject what no floor force explains | 2 or more plausible, unexplained force under 10 % of weight in 90 % of frames | fewer than 2 | .5-1.5 |
| 4 | Can a small adapter correct falling? Wan2.2-5B, rank 32, 448 x 256, 49 frames, 32 renders of thrown apes; squat jumps held back; beside the untrained model and simple retiming; walking must keep its rhythm | a quarter less gravity error than both | otherwise | 1.5-4 |
| 5 | Do repaired movements survive painting? | 80 % keep contact times within a frame and joints within 8 % | otherwise fix the painting | .5-1.5 |

Physics is measured before repair, every rejected clip is counted, and repaired clips stay out of training. Codex's objections that changed the plan: the gravity adapter does not gate step 3; the animated gallop is in the air for 1.5 frames only,
useless for learning gravity; the reader drops the movement of the hips through space, which has to be recovered first. Not now: Super, joints generated beside the video (changed the same day, [ape-cosmos.md](ape-cosmos.md)), more reading of frozen Cosmos.
