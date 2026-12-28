# Cosmos, and models that make video and joints together

What NVIDIA's Cosmos 3 can do for ape movement, tried without training, as a reader of joints and as a maker of joints. Code: `control/ape_movement/cosmos/`. Kept for the later, unplanned phases: **videos made by Cosmos are never training data** (owner, 2026-12-28).

## What works now, and how to run it

**Cosmos 3 Super Image2Video in 4 steps (64B), untrained**, makes the most believable ape movement of all models tried: 46 clips for $4.69. Ask for 60 pictures a second; the hops then play nearly in real time. It gives no joints; the joint finder follows 5 of 10 of its movements.

| model | card and memory | time and price | result on apes |
|---|---|---|---|
| Super 64B, 100 passes, 720p, 189 frames | H200, 143 GB used | 11 min, about $1 a clip | walk convincing; hops stay up 1.8-2.6 times too long at 24 a second |
| **Super 4-step, 480p** | H200, 128 GB of weights | 40 s, $0.10 a clip | ten movements; roll melts, get-up swaps the legs |
| Nano 16B | 30 GB at full precision; prepared for an L4 with half the layers waiting in main memory | never ran, no card | public benchmark VideoPhy-2: 60, against 61 for Super |
| Edge 4B | T4 (192 x 320) or L4 (480 x 832) | training: 100 steps in 25 min on a T4 | untrained clips: fur and body hold, the legs do not |
| Wan 2.2 TI2V 5B | L4 | never ran, no card | |
| free public demos of Super 4-step, Nano, Wan 2.2 14B | none | free | one hop clip each from Super and Wan, nothing kept from Nano |

```sh
# Super 4-step on a rented H200: DATA holds baseline.py (the words) and a first picture for each movement
python3 -I control/ape_movement/shared/pod.py create --gpu "NVIDIA H200" --hours 1 --max-usd 6
python3 -I control/ape_movement/shared/pod.py run --script control/ape_movement/cosmos/super_fast.py --data DATA --args="--fps 60"
python3 -I control/ape_movement/shared/pod.py wait --out OUT          # copies as it goes, then deletes the pod
.venv-pose/bin/python control/ape_movement/cosmos/clock.py OUT/out/biped-hops-*.mp4 --leg-px SHARE --leg-m .30 .36     # true rate of a hop from gravity
# Omit --args for the original rate sweep. Files play at 24 fps regardless of the requested rate.
# jobs on Colab: cosmos-chimp-baseline (Edge and Nano), small-cosmos-videos, nano-cosmos-videos, small-wan-videos, ape-wam, cosmos-edge-chimp-trial
.venv-control/bin/python -B control/ape_movement/shared/launch.py --job nano-cosmos-videos data --work DIR
.venv-colab/bin/python -B control/ape_movement/shared/launch.py --job nano-cosmos-videos bundle --work DIR
.venv-colab/bin/python -B -u control/ape_movement/shared/wait_for_card.py --jobs nano-cosmos-videos=DIR --hours 24
```

**Training Cosmos** has not succeeded and has not really been tried: `ape_wam.py` (Edge learns our joints as its action stream) ran 100 steps before the owner stopped it. Its code runs on a T4: data and encoding work, a rehearsal of every step comes first, `checkpoint.pt` lets it go on. Owner: "We're only doing fine-tuning of the output layers or training of output layers, nothing else", and the base model has to make believable ape videos first. The Drive holds the 50 kept painted clips; to repeat the mixed run, take the archived job input named below, or make the plain videos and joint files again from the render scripts of the five sets, in a separate working copy.

## Cards and rentals

- **Colab** grants T4 and L4 when asked the slow way; A100, H100 and G4 were never granted (more than 40 requests). Its front answers 503 after 30 s although the card may come moments later. `wait_for_card.py` asks once, then only asks about that request for three minutes, stops at any refusal that looks like a block, runs one job and ends. **Loops that repeated the request every 2-10 minutes (four of them, 2026-12-25 to 28) got nothing and risk a block of the account; they were removed.** G4 and H100 reject the large-memory shape (HTTP 400), only the T4 asks for it. One job at a time.
- **RunPod** (`pod.py`): the owner approves each rental and its cap. The pod is deleted by RunPod at its end time and by a timer inside it; `wait` copies every minute. Weights are fetched anew each time; RunPod storage between runs is allowed by the owner and not set up.
- Free Hugging Face Spaces (`trials/space_*.py`) were used for individual examples. They upload a start frame from the restored `super-fast/data` directory to a public service. Keep private inputs out of these trials.

| rental | card | hours | paid |
|---|---|---|---|
| 12-25 21:54 | H200 | 0.99 | $5.25, Super 720p |
| 12-28 00:59 | RTX 6000 Ada | 1.86 | $2.02, frozen Edge against DINOv2 |
| 12-28 13:21 | H200 | 0.89 | $4.69, Super 4-step |
| the other 13 | A100, RTX PRO 6000 | | $40.69, painting: [ape-video-generation.md](ape-video-generation.md) |

## Experiments

| when | question | answer | script |
|---|---|---|---|
| 12-25 | train Edge on our chimp skeleton, one card | never ran: no A100 | `trial.py`; its data step needs the two-view solver's results |
| 12-25 | Super untrained on two moves | right body, wrong time in flight | `baseline.py`, `airtime.py` |
| 12-27 | plan: a small reader on frozen Super | not run | below |
| 12-28 | frozen Edge as a reader of joints | 21.0 against 6.7 %, refuted as tried | `trackers/reader.py` |
| 12-28 | small untrained Edge and Nano, Wan 5B on eight to ten clips | no card in time | `baseline.py`, `wan_video.py` |
| 12-28 | Edge makes video and joints | stopped by the owner after the untrained clips; two runs lost to a number format and to memory. Lesson: look at untrained videos before building a training | `ape_wam.py` |
| 12-28 | Super 4-step at 12, 24, 30 and 60 pictures a second | asked for 60 is nearest to real time | `super_fast.py`, `clock.py` |
| not run | an output layer on frozen Super reads the joints while the video is made | planned as T-rhj229, risky after Edge | none |

**Where the results are.** The 46 fast clips with their report and first pictures, the two 720p clips with tracks and log, and the joints of the ten scored clips are on the Drive: `.venv/bin/python -m infra.storage.blob_store restore artifacts/runs/ape0-ape-clips-20261228` (1 GB; folders `super-fast`, `super`, `read3`).
**Lost on 2026-12-28**, when the cache was cleared after the owner's go to another session: the four clips of untrained Edge and the logs of its runs, the two demo clips, and the answers, reports and trained input layer (`reader-cosmos.pt`) of frozen Edge as a reader. Their numbers are below. The inputs of the Edge training (298 MB, clips and their encoded form) are in the Drive's job folder `robot-learning-lab/v1/cove50-wbc-ape-wam/`.

The parts below are the record of each experiment and of the papers read.

## Record, as written at the time

**What Colab gives.** Its front gives up after 30 s with a 503 although the card may be granted moments later (googlecolab/google-colab-cli#398), and accounts have been blocked for fast retries (colabtools#6482). `wait_for_card.py` sends one
request, then asks about that request for three minutes. T4 and L4 are granted this way, larger cards never were.

### The fast Super on ten movements (2026-12-28, `super_fast.py`, rented H200, $4.69)

`Cosmos3-Super-Image2Video-4Step`, without further training: about 40 s for a clip of 189 frames at 480p. The hops prompt was tested at 12, 24, 30 and 60 frames a second. The pull in the hops (`clock.py`, ape size assumed, good to about 20 %) says at which rate a
clip would have to be played for gravity to be right: asked 12 gives 28-43, asked 24 gives 44-55, asked 30 gives 39-67, asked 60 gives 48-85. Asking for 60 comes nearest to real time in this sample. The fitted arcs alone cannot establish that timing is the only error. Measured
on hops and jumps only; walking, running and chest beating are not measured yet.

## A larger model as it is, joints read from its videos (since 2026-12-28)

No training of the video model. Nano (16B) first, Super (64B) after it if Nano is not enough; the DINOv2 reader ([ape-pose-trackers.md](ape-pose-trackers.md)) gives the 3D joints of the finished video, then the physics check of the plan of 2026-12-28, step 3 ([ape-movement-physics.md](ape-movement-physics.md)).

- **What to expect.** VideoPhy-2: Nano 60, Super 61, Edge 33 (2609.40358). Falling is too slow in small and large video models alike (2512.02016), and Super's own hops stayed up 1.8-2.6 times too long (above), so jumps will need their time
  corrected; movements on the ground are the better source.
- **Nano on Colab** (job `nano-cosmos-videos`): 30 GB at full precision, the only one NVIDIA tested. On an L4 about half the layers wait in main memory and come over for their turn. Ten clips of 5 s at 480 x 832; the first two use the words and
  first pictures of Super's clips.
- **Super does not fit a Colab card** at full precision: 128 GB against 40 or 80 GB (A100), 80 GB (H100). It needs a rented H200 (143 GB used, 11 min a clip at 720p). The Image2Video version made in 4 steps instead of 100 passes would cut that to well under
  a minute; untested on apes.

### Cosmos 3 Super (64B), untrained, 720p, 5 s (`control/ape_movement/cosmos/baseline.py`, RunPod H200, $5.25)

Two clips from a first frame of our generated clips (not real photos); the forward roll ran out of memory while decoding.

- Knuckle-walk: a convincing young chimpanzee, hands and feet planted in a believable order, no limb changes seen.
- Two-legged hops: body intact through crouch, take-off, flight and landing; about two hops in 5 s, not the five asked for.
- **Time is wrong in flight** (`control/ape_movement/cosmos/airtime.py`): both feet are off the ground for 18 frames in each
  hop, frames 39-57 and 84-102 read by eye, .75 s. The centre of mass (tracked joints weighed with Schoonaert's segment
  masses) rises .25 leg lengths in the first hop and .36-.40 in the second. A chimp-sized body thrown to that height
  in MuJoCo (gravity, air drag) is back at the landing height after .29-.41 s, for every size from a 1-year-old to an
  adult: the video takes 1.8-2.6 times as long. To stay up .75 s it would have to rise 65-71 cm; it rises 8-23 cm.
  The human tracker's 1.05 leg lengths for the first hop is a tracking error (209 px, with 106 px of room above the
  nose; following the trunk's pixels gives .06-.13, the dark silhouette .21). Google Flow's hops fall as slowly.
- Tracked limb lengths wander 4-28% between thirds of a clip, as in the Flow clips (up to 80%); foreshortening and tracker error are in that, so
  it proves no morphing.
- Untrained, the model has no chimp body among its action outputs: joints beside the video need training in any case.
- Cost: 11 minutes and about $1 per clip; Super needs 143 GB for this.

## World models that generate video and motion together (sources read 2026-12-25)

The 2026 pattern is one model that denoises video and "action" (any per-frame vector) together: World Action Models.

- **Cosmos 3** (NVIDIA, arXiv 2606.02800; code github.com/NVIDIA/cosmos-framework; OpenMDW-1.1, commercial use allowed):
  Edge 4B, Nano 16B, Super 64B, open weights. One model, three uses: text or image to video plus action, video to
  action, action to video. A new body gets its own slot and freshly trained input and output layers
  (`domain_utils.py`; an example converts 21-point hand skeletons to 57 numbers per frame; the padded vector is 64).
  Our 35 chimp states fit. Several views go in as one tiled canvas, like our split-screen clips. Edge: 256p or 480p, 50-150
  frames. Stated weaknesses: implausible dynamics, morphing, action drifting from video. Nothing on animals.
- Memory on one GPU, calculated from the weight files' layer sizes (Edge: 3,370M parameters, 1,423M of them the
  generation half; bfloat16, video encoder in full precision, layer checkpointing, one clip per step): adapters (LoRA
  rank 32) plus the chimp slot need 10.6 GB at 480p and 25 frames, 13.4 GB at 150 frames; the generation half in full
  29 GB plus up to 3.5 GB; the whole model 57 GB. Not included: the CUDA runtime and the video encoder's working
  memory (some GB). So adapters fit a 24 GB L4 and the generation half a 40 GB A100. Published runs use 4-8 GPUs or
  more, with much larger batches.
- DreamZero (Wan 14B, Apache-2.0 code): a new robot from 30 minutes of data; 4 GPUs by default. WE-Dream: a humanoid's
  whole body, 16B.
- AnimaX (arXiv 2506.19851): four views plus skeleton maps, triangulated to 3D, the closest idea; no code or weights released.
- SAM 3D Animal, ORMA: 3D animals from one camera, four-legged body models only, no apes.

## Direction since 2026-12-25: a world model, not our tracker

Owner: chimp motion comes from a world model (Cosmos 3) with real chimpanzee data; the skeleton fit above stops. The
joint tracker stays as a cross-check only. Order: what the model does untrained, the gap, how much data, then sources.

### Plan (owner, 2026-12-25): freeze the model, train only the joint output

- The video side stays as it is. Speed: 18 airborne frames are .30 s at 60 fps, inside MuJoCo's .29-.41 s, so film
  footage shot at about 48-60 fps and played at 24 explains the slow motion (not proven).
- Joints are read from finished video by a small trained part, so the video cannot change. Precedents: a four-layer
  probe on frozen video-model features reads 3D points, depth and cameras (arXiv 2512.19949); point tracks read from a
  frozen video transformer (2612.05472); 2D and 3D human joints learned from synthetic data only, but with the model
  itself trained too (THFM, 2603.25892).
- Training data: rendered ape models with exact joints, plus a small real sample. Warning sign: SynPanZ's trackers
  failed on synthetic data alone and gained when it was mixed with real frames (2611.18674).
- Rigged chimpanzees are sold with walk and run animations ($169-499 seen on TurboSquid and Free3D; a free low-detail one at vinish.dev);
  no downloadable ape motion capture found, joint-angle curves are printed in papers (gorilla knuckle-walking, PMC13781622).

## Learning test: can frozen Cosmos 3 Super teach a small reader ape joints? (planned 2026-12-27, not run)

Owner: Super, not a smaller Cosmos; hold back painted clips too, not only real ones.

**Questions.** (1) Does a small reader on frozen Super find joints in real videos from a forest it never saw? (2) Do painted clips make it better than real ones alone? (3) How good is its 3D on painted clips it
never saw? Answer 2 decides whether more painting is worth paying for.

**What others do (read 2026-12-27, after the owner asked).** The first draft had been set against two reading papers only, not against pose output stages.

| work | video model | where it is read | output |
|---|---|---|---|
| World2Motion (2609.37004) | Cosmos 3 Nano, retrained | motion tokens inside the model | SMPL turns of joints and path, denoised |
| SeeMo (2612.28024) | Cosmos 3 Edge, adapted first, then frozen | every fourth layer, 4 to 28 | 30 joints, places and turns, denoised; reads motion from first-person video |
| Parasitic co-denoising (2610.03047) | Wan 2.1 14B, frozen | 5 layers, weighed by noise level | human motion code, denoised; 19M trained weights. Five layers 0.57 / 0.96, one layer 0.46 / 0.72, the last alone 0.43 / 0.69 (text match / motion quality) |
| Joints, Camera, Action (2610.28632) | Wan 2.2 14B plus adapters | blocks across the whole depth | any skeleton: turns and places per joint, denoised; picture place as the attention-weighted mean of patch centres; then fitted to fixed bone lengths |
| **MoCapAnything V2** (2604.28130) | none: DINOv2-large, frozen | - | **any skeleton from ordinary video**: 3D places, then turns, answered directly. Code, training code and weights (464 MB) MIT |

Nobody found reads Cosmos 3 Super, and none reports apes. Taken over: several layers instead of one; the picture place from attention over patches; an existing decoder to start from. Kept: answering directly
instead of denoising. Denoising suits making up motion, where many answers are right; here the video fixes the answer and data are few (our judgement, not tested by anyone we read). Fitting fixed bone lengths at the end is what
JCA does too. Estimators that do not fit: SAM 3D Body (humans only), FMPose3D (lifts 2D joints of four-legged animals), ViTPose++ and OpenApePose (2D only). OpenApePose stays as a yardstick.
Mixing synthetic into real chimp frames helped a 2D tracker a little (PCK@0.2 49.7 -> 52.3), synthetic alone failed (30.6): SynPanZ, 2611.18674, low-detail apes.

**Super on one 96 GB card.** Its 64 layers each have a text half and a video half of 62 GB each (128 GB in all). In the code (diffusers 0.43, `Cosmos3AttnProcessor`) the text half never looks at the video. With an
empty text its output is always the same: computed once, layer by layer, and kept. Then only the video half is on the card. Not tried yet.

**Path of one sample.** 25 frames (1 s at 24 fps) cut out around one ape, 480 x 480 -> video encoder -> 7 x 15 x 15 = 1,575 tokens -> a fixed amount of noise, one pass, no generation -> the 5,120 numbers per token
after five layers spread over the depth -> each shrunk to 512 by a fixed projection fitted on training clips. Computed once per sample and stored.

**Reader (the only trained part).** The decoder of MoCapAnything V2 with its published weights, instead of an empty one of our own. It gets our ape's skeleton and one reference pose, and gives 3D places of the
joints around the hips, seen from the camera, and their turns. It expects DINOv2 features, so for Cosmos a new input layer mixes the five layers with learned weights; it starts as the linear map that best
imitates DINOv2 on the training clips. Added: a small head for the place in the picture (each joint looks at the patches, the weighted mean of their centres is its place) and a sureness per joint.
A flat camera ties the two together: per frame the scale and shift that best bring the 3D joints onto the picture places, solved directly. On our own clips, whose true camera can be recovered exactly from the stored
points, `trackers/trials/flat_camera.py` shows that a flat camera costs 2.1 % of the trunk in the median (95th percentile 6.4). At the end one skeleton of fixed bone lengths is fitted over the clip and gives joint angles over time.
Open until its code has run here: whether it copes with backgrounds (it was trained with the background removed) and with 25 instead of 48 frames.

**Loss.** Place: distance to the mark, weighed by the reader's own sureness, only where a mark exists. Depth: the same, painted clips only. Bones: the 3D length of each bone stays the same over the second and is the
same left and right, on real clips too. Marks of another habit: per real source and joint two learned numbers move our joint along the trunk and along its bone before comparing. Weights 1, 1, 0.5.
Batches of 16, painted and real half and half; AdamW 3e-4 falling to 0, 6,000 steps, stopped on 10 training clips set apart. Variation (cut, size, mirror with sides swapped, light) goes in before Cosmos, so two
versions of each real and eight of each painted sample are computed.

**Data.** Changed from the first draft: Kalinzu has only 245 usable apes, so the Budongo forest (Sonso and Waibira) is held back instead.

| | trains | held back |
|---|---|---|
| DeepWild | Bossou, Kalinzu, Wamba: 77 clips, 1,322 frames, 2,042 apes with 8 or more marks | Budongo: 30 clips, 750 frames, 826 apes |
| ChimpACT sample | 3 clips | 1 clip, 100 frames: zoo |
| painted | 36 clips | 14 clips. New movements: drink (o01, o09, o14), swing along (o02, o16), swagger (n03, o13), climb down (n17, o24). Known movements: knuckle walk (chimp06, bonobo05, gorilla02, w04), chest beat (n24) |

**Compared.** MoCapAnything V2 as published, untrained by us; then the same decoder trained by us, three times each with other random starts: on its own DINOv2 with real and painted clips; on Super with real only, real and
painted, painted only. Beside them the average pose and OpenApePose (2D).

**First the setting:** layers 12, 24, 36, 48, 60 of 64; three noise levels tried on part of the training clips. Precedents: arXiv 2512.19949 (four-layer reader, empty text, middle layers and little noise best, video models
above DINOv2) and 2612.05472 (the older Cosmos 2B read best at layer 26 of 28).

**Read as, fixed beforehand.** Painted clips help if the median error in Budongo falls by at least a tenth and 95 % of resamplings of whole clips agree on the sign. If not, they serve depth only and more painting waits.
If Super is no better than the same decoder on DINOv2, Cosmos is not needed for reading joints, only for making videos. If nothing clearly beats the average pose, the set-up is wrong, not the amount of data.

**Limits.** Held-back painted clips come from the same painter and ape model: their 3D score is the best case. No real ape video has true depth. The ape's box is given. Small differences cannot be shown.

**Steps and cost.** (A) MoCapAnything V2 as published on the held-back clips, then trained on ours: any Colab card, or at most 2 h of a rented 24 GB card (A5000 $0.27/h, L4 $0.69/h, looked up 2026-12-27), $1.38. It
sets the bar and builds the data loading and scoring that Super needs too. (B) Super: 30 minutes to load, one sample, memory, speed, and whether the split into halves gives the same numbers as the whole model on a few
layers; stop if not. Then activations and 9 trainings, 2-3 h in all (estimate). Colab first (G4 or H100 only), else RTX PRO 6000, $2.69/h, at most 3 h, $8.07. Downloads onto the GPU only: MoCapAnything V2 code and
464 MB weights (MIT, one person's repository: run isolated, weights loaded without executing code), DINOv2-large 1.2 GB (Apache 2.0), Super 128 GB transformer and 1.4 GB encoder (NVIDIA, OpenMDW 1.1).

### Small Cosmos against the picture model, same samples (2026-12-28, rented RTX 6000 Ada, $2.02; before it 2 h of a Colab L4 that ran out of time)

Cosmos 3 Edge (4B), frozen, instead of DINOv2 in front of the same decoder: 17 frames, little noise (.1), empty text, layers 5, 10, 16, 21 and 26 of 28, each shrunk to 256 numbers, the first layer set to imitate DINOv2.
2,000 steps, three random starts each, equally many real apes with and without painted clips. Means of three starts:

| | real forest: median off, % of ape's size | within 10 % | sides swapped | zoo: median | painted, 3D off, % of trunk: new movements / new clips |
|---|---|---|---|---|---|
| DINOv2, real and painted | **6.7** | 66 % | 15 % | 8.3 | **12.7 / 9.4** |
| Cosmos, real and painted | 21.0 | 21 % | 40 % | 17.1 | 23.0 / 17.6 |
| DINOv2, real only | **6.1** | 69 % | 14 % | 8.1 | 29 / 43 |
| Cosmos, real only | 20.2 | 22 % | 39 % | 18.5 | 64 / 59 |

- **Frozen small Cosmos reads joints far worse:** three times the error in the forest (resampling whole clips: 2.8-3.5 times), worse in 28 of 29 forest clips and in all 14 painted ones, in every random start.
- Not a mix-up of the data: on held-back painted clips Cosmos finds the joints in the picture 6.7 % off (DINOv2 3.4 %), and its forest answers fit their own ape better than another one (21 against 35 %). It learns the
  training pictures and does not carry over to real apes in a new place; forgiving swapped sides still leaves 18 %.
- Tried only one way of reading it: one noise level, one shrinking (keeps 55-77 % of the spread per layer), one round of varied samples. The published readers of Cosmos adapt it first. So this does not show that Super, or
  an adapted Cosmos, would fail; it does show that nothing comes for free.
- Painted clips, now with equal numbers of real apes: 2D in the forest 10 % worse (6.7 against 6.1), 3D less than half the error. They are needed for depth only.

Look: `reader_look.py DATA answers.npz OUT dino_both_0 cosmos_both_0`.

## Video and 3D joints from one model, version 0 (2026-12-28, `ape_wam.py`)

Owner's goal: "a model that can generate physically realistic looking ape movement videos alongside with 3d joint poses"; the joints go onto the next APE0, later perhaps motor commands. This makes joint generation the lead experiment and
replaces the "not now" of the plan in [ape-movement-physics.md](ape-movement-physics.md) (Codex round 3 agrees). Moving first and painting afterwards stays the fallback; video first and reading it afterwards stays a way to discover movements.

**Why it could work, and why not.** Cosmos 3 was built to give a robot's actions with every video frame; DreamZero (2602.15922) taught such a model a new robot with 55 recordings (30 minutes), although a similar one. We have 2.4 minutes and 19
movements made by hand. No paper shows that this is enough. Known failures: good videos with wrong actions (EVO-WAM 2609.38057), and actions that replay familiar trajectories (2607.08127).

**Design.** Cosmos 3 Edge (4B); adapters of rank 16 on the attention that makes the video; an own slot in the action stream with 57 numbers a frame: 18 joints from the hips' middle and the way of the hips, metres, right / up / towards the
camera. 49 frames at 24 a second, 192 x 320 on a T4, 480 x 832 on an L4. Three tasks: picture and words to video and joints (60 %), video to joints (25 %), joints to video (15 %). Noise, weights and learning rates as NVIDIA trains it.
Painted and plain clips drawn equally often. Held back, plain versions too: drink, swing along, swagger, climb down, and five clips of known movements.

**Marks set before the first run (Codex):**

| | passes when |
|---|---|
| joints read from held-back video | nearer than the DINOv2 reader: 12.7 % of trunk (new movements), 9.4 % (new clips) |
| joints made with a video | at most 8 % of ape size from what the reader sees in that video, and a quarter nearer than to other videos |
| not a copy | farther from the nearest training movement than two renders of one movement are from each other; two unseen movements succeed |
| movement | planted feet slip under 2 % of leg length, bones vary under 3 %, falling within 20 % of gravity |
| yield | half of all pairs usable; at 20 % or less, or no new movement, stop |

Early sign of copying: the loss on training windows falls while that on held-back windows stands still (`exam`, same noise every time).

**First run of version 0 (T4, 46 min): no training.** Two number formats met in the joints' slot, found only after 33 minutes of encoding. Now every step is rehearsed before the encoding, and the encoded clips are kept for the next job.

**Second and third run (T4): the training runs, then stopped by the owner (2026-12-28).** The untrained Edge made four knuckle walks (192 x 320, 2 s) from held-back first pictures: fur, body and place hold, the legs do not: the gorilla hardly steps,
one chimp stands while its foot stretches, two walk with legs that blur into each other. Judged by eye from stills. After 100 steps (25 min) the joint error during training had fallen from about 2 to 1.36; no video was made. Owner: "if cosmos small is not able to generate
naturally looking videos of ape movements it will not learn from our stuff [...] We need a model that understands physics. So cosmos super it is", then "first try the 16B version before super".
