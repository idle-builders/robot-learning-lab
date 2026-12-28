# Chimp motion capture

How we get a chimpanzee's 3D motion per move, with a confidence per frame, from which APE0's proportions and motor
needs follow. Owner's direction (2026-12-25): a realistic chimp skeleton model whose joint curves are physically
possible; tracking is an optimization of that model against the videos; reason about what cannot change in a real
skeleton, separate physics from AI artifacts and tracking errors; bring several sources together (generated multi-view
video, CGI-style re-tracking with a 3D chimp model, world models, real chimp footage) and fuse them by how far each can
be trusted; cross-examine each piece with Gemini Neon (`agy`) and iterate.

## 1. What cannot change (the invariants)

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

## 2. Where errors come from, and how each shows

| source | examples | signature in the fit |
|---|---|---|
| tracker | left/right swap, occluded joint guessed, jitter, human-model joint offsets on a chimp | one joint, one view, often low confidence, high frequency; the other view disagrees |
| AI video generator | slow or floating flight, a limb that stretches or morphs, views that do not show the same instant, sliding feet, impossible contacts | the views agree with each other but break an invariant: bone length, gravity, no-slip |
| our model | wrong limits, wrong joint structure, wrong proportions | systematic across clips and sets; joints parked at a limit |

The measure is tracking error (model against each view, per frame and joint, in % of the leg's image length), with
each large residual attributed to one of these three by its signature, not a single pass/fail count.

## 3. Sources and what each can be trusted for

| source | strong at | weak at |
|---|---|---|
| generated split-screen video (2-3 views) | any move on demand, views of one instant, 3D | AI artifacts, time (slow motion), physics |
| CGI re-tracking (3D chimp model rendered and compared, silhouettes as well as joints) | dense evidence (whole outline), self-occlusion handled | needs a rigged chimp model (download, ask first) and a renderer (Blender: not installed) |
| synthetic ground truth (our skeleton rendered with known motion) | measuring the tracker's and solver's own error | only as realistic as the render |
| world models that output video and body motion together (below) | any move on demand with its joint curves; one model also reads joints from video | learns our labels' errors; physics not guaranteed; no animal results published |
| real chimp footage and datasets (below) | real physics and timing; ape-trained trackers | one view, no camera calibration, 2D labels only |

Real-chimp datasets (pages read 2026-12-25; all 2D, none calibrated):

| dataset | what it is | use for us | terms and access |
|---|---|---|---|
| ChimpACT (arXiv 2310.16447) | 163 zoo clips of about 1,000 frames, 25 fps; 16 points, labelled every 10th frame (about 16,000 frames), behaviour labels | real timing: speeds, contact times, flight; measure our trackers on real chimps | CC BY-NC 4.0; request form; about 5 GB release, 12 GB processed |
| OpenApePose (eLife 86873) | 71,868 photos (18,010 chimpanzee), 16 points; a trained HRNet-w48 model in the archive | an ape-trained third tracker; ground truth for the 2D error of our two | MIT; 175 GB on Dryad (login) or Google Drive |
| DeepWild (Zenodo 7414432) | DeepLabCut model for wild Pan, 18 points | a fourth tracker | Zenodo "Other (Open)", GitHub MIT; 57 MB; some training frames not public |
| SynPanZ (arXiv 2611.18674) | 83 Blender clips from a self-made rigged chimp, 2D labels | the rig would serve the CGI route | no download, rig or 3D release found |

## 4. Stages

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

## 5. Results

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

## 6. World models that generate video and motion together (sources read 2026-12-25)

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

## 7. Direction since 2026-12-25: a world model, not our tracker

Owner: chimp motion comes from a world model (Cosmos 3) with real chimpanzee data; the skeleton fit above stops. The
joint tracker stays as a cross-check only. Order: what the model does untrained, the gap, how much data, then sources.

### Cosmos 3 Super (64B), untrained, 720p, 5 s (`control/wbc/worldmodel/baseline.py`, RunPod H200, $5.25)

Two clips from a first frame of our generated clips (not real photos); the forward roll ran out of memory while decoding.

- Knuckle-walk: a convincing young chimpanzee, hands and feet planted in a believable order, no limb changes seen.
- Two-legged hops: body intact through crouch, take-off, flight and landing; about two hops in 5 s, not the five asked for.
- **Time is wrong in flight** (`control/wbc/worldmodel/airtime.py`): both feet are off the ground for 18 frames in each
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

### Rigged apes to render (listings read 2026-12-25; nothing bought or downloaded)

Usable: Male Chimpanzee Hairless, Animal Animator (Sketchfab c53e8ca0, free, CC BY, 5 clips); Animated Realistic
Hairless Chimpanzee, Zerindo (Fab a3698cc4, CHF 43.17, .blend and FBX, face rig, AI use allowed); Gorilla_A1, Animated3D (Fab
b04c05d4, CHF 34.53, .blend and FBX, 38 clips at 60 fps including jump, somersault, roll, chest pat, get up, play; AI use
allowed); Pygmy Chimpanzee Bonobo, Nyi Nyi Tun (Fab 88714309, CHF 35.40, one clip, rig unclear, AI use allowed).
None has fur; Blender can grow it. Fab's binding licence text was not readable: check before buying.
Ruled out: Nestaeric's furry orangutans and VFX Grace's models (AI use: No); the "Western Chimpanzee" and "Animated
Chimpanzee Pack" sets (the same animals from different sellers, game-like clip names: origin doubtful).
Movement: 3D landmark paths of three real gorillas knuckle-walking, 16 trials at 60 Hz (Zenodo 21784326, CC BY 4.0).

### Realistic apes: the professional makers (2026-12-26)

Owner: training pictures must look like what Cosmos makes, or the reader learns the wrong features. By eye, against a
Cosmos 3 Super frame:

- VFX Grace "Chimpanzee Animated" (Blender, fur, rig, 2 clips; $216 on sale, $270): nearly indistinguishable. Its licence
  forbids "any machine learning and/or artificial intelligence purposes"; other uses need a custom licence from them.
- Adamec, CGTrader ($224, 3ds Max, Hairfarm): very real, "Royalty Free License (no AI)".
- Massimo Righi chimpanzee (Maya, XGen fur, FBX without it): sold with a Commercial AI Training License, $2,999; gorilla the same.
- MotionCow ($199.20, Blender and FBX, rigged, painted fur): good shape; its terms page is empty, so AI use is unanswered.
- Way round the look: Cosmos3-Nano-Sim-Transfer (16B, one GPU, 121 frames) makes video that follows a depth, edge,
  blur or segmentation video. A plain rigged chimp of the right shape gives the depth and the exact joints; Cosmos gives
  the picture. Untested for apes; whether the limbs stay where the depth puts them must be measured.
- Movement as ape films do it: actors on all fours with arm extensions; Creature Bionics gives a quadruped walk and a walk-and-run
  as free FBX (credit required, finished material to be sent to them).

### Repainting with another model, not Cosmos (owner, 2026-12-26)

Cosmos is kept for its physics; repainting needs none, and pictures from Cosmos would let the reader learn Cosmos's own
quirks. The painter must follow a given movement exactly, so it needs a depth or edge input, not only a text instruction:

- Open, with depth, edge and pose control: Wan 2.2 VACE-Fun 14B (Apache 2.0) and LTX-2.5 Union Control (32 GB card or more, its
  maker says). Using both varies the look.
- Veo: Flow now edits uploaded video with Omni Flash 1.2 only, by text; several reviews say uploads are not available in
  Switzerland, the EEA or the UK.
- Runway Aleph, Luma Modify, Kling: paid, and steered by the clip and text rather than by a depth video.
No source shows a 3D animal repainted with its limbs measured, so that was our first check.

**Test (2026-12-26): Wan 2.1 VACE 14B (Apache 2.0) on a walking chimp** (`ape_scene.py` renders the depth video and exact joints,
`repaint.py` paints, `drift.py` measures; rented A100, $4.38, 11.5 min per 5 s clip).

- **Limbs follow, the look does not.** With full depth guidance the clip looks like a computer game (owner): thin shiny coat, pole
  trees, lumpy rocks. With text only the same model paints a convincing wild chimp. So the model can do it, and the 3D input is the
  likely cause; the prompt also changed between the two clips, so its share is not separated yet.
- Knuckles: both clips walk on open hands, so text alone does not give the knuckle pose.
- Drift with full guidance, in % of body length. The tools' own error is measured on the unpainted render:

  | | painted | unpainted |
  |---|---|---|
  | outline, mean / 95th percentile | 1.6 / 4.5 | 0.2-0.3 (mean) |
  | overlap with the exact outline, mean / worst frame | 0.89 / 0.80 | 0.98-0.99 (mean) |
  | joints, median, human-trained RTMPose | 6.6 | 5.1 |
  | joints, median, animal-trained ViTPose | 15.8 | 14.4 |

  The joint finders are nearly as wrong on the unpainted render, so their numbers do not show the painter moving the joints.
- `flow_shift` must be the maker's 16; 3 burns the colours.
- **How much guidance (same prompt and seed, second rental $1.54):** the guide is dropped once the noise level falls below a limit
  (of 1000), so it places the limbs and the text paints the surface.

  | guide | dropped below | look (agent's reading of stills) | overlap | outline, mean % | joints, RTMPose median % |
  |---|---|---|---|---|---|
  | ape only | 900 | natural forest and light; thin rump, smeared hands | 0.64 | 7.2 | 13.9 |
  | ape and scene | 900 | pole trees, grass domes | 0.69 | 5.5 | 11.0 |
  | ape and scene | 750 | the same, thinner coat | 0.84 | 2.4 | 7.8 |
  | ape and scene | never (older prompt) | game | 0.89 | 1.6 | 6.6 |

  The simple rendered scenery causes much of the game look; leaving it out gives a natural forest. Dropping the guide at 900 is too
  early: drawn over the clip, the exact outline shows an arm in another place in some frames, so the 3D joints no longer label it.
  At 750 the limbs stay on the outline. Not tested: ape only at 750. The thin rump and bare back come from the 3D chimp's own shape.

- **Plain stand-in body (owner's blue-screen idea; third rental $1.47):** `ape_scene.py --stand-in` gives the chimp a smooth, thicker body
  with fists and no surface of its own; closer camera, no scenery (grey = paint freely), guide dropped below 750.

  | clip | look | overlap | outline, mean % | joints, RTMPose median % (unpainted: 6.5) |
  |---|---|---|---|---|
  | shape only | real fur and forest (owner: far more real), but silverback colours | 0.91 | 1.8 | 7.6 |
  | with a reference picture | clearly a chimp; grass over-sharpened | 0.89 | 2.3 | 8.5 |
  | with the ground near the ape | as shape only, ground more even and wet | 0.91 | 1.9 | 8.2 |

  So the look and the limbs now hold together. The reference picture decides the species. The painter takes the shape literally: a
  lump on the stand-in's rump became a white or pink pad in all three clips (owner saw it), so the shape must be free of lumps and corners.

Apes used, from Objaverse 1.0 on Hugging Face (CC BY, credit required): "Gorilla+motions" by Kapi777 (`b50cab27`, 24 movements),
"Chimp Rig" by lazybryan (`9fd4896d`; the same mesh is listed by another uploader, so its origin is uncertain), "Simio Monkey dancing" by
pepetrincado (`3ba199e0`). The gorilla's walk is put onto the other two skeletons. Candidate for a better body: the CT-scanned chimpanzee
of the Sellers lab, with skin, bones and joints (`github.com/wol101/Model-Zoo`, `tegotae_chimpanzee`, CC BY 4.0; not downloaded).

**Training set (owner, 2026-12-26): diverse, three streams, one after another:** rendered and repainted apes with exact joints; Google
Flow clips labelled by an ape-trained pose model; public primate videos that already have pose labels.

**One species per scene (owner, 2026-12-26):** body, coat and movement all come from the same species, because the frozen model
probably tells primates apart. The test clips so far are mixed: a chimp's body with a gorilla's walk, and in the latest one a
light saddle like a silverback's. Bodies are now to be built plain from each species' bone lengths, and movements designed from measured walking.

**Next (owner, 2026-12-26):** only the knuckle walk, for three primates (the knuckle-walkers: chimpanzee, bonobo, gorilla), until it looks
real. More movements, scenery and coats follow after that.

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

"Gorilla+motions" is listed as CC BY in Objaverse but now as CC BY-NC on Sketchfab, so it is no longer used.

**Second painter:** LTX-2.5 with the Layout-To-Render add-on takes a plain grey 3D animation, 24 fps, 960x544 then 1920x1088, 8k+1 frames, and a realistic first
picture. Free for a private hobby; a model trained on its output counts as a derivative under its licence. Needs the owner's acceptance of both model pages.

### Cosmos-like realism reached with LTX-2.5 (2026-12-26, owner's goal; one chimp, one knuckle walk)

**Recipe.** `plain_ape.py --format ltx --fit BOX` renders the plain chimp in rough true colours, with ground marks and a hedge fixed in the world and
the ape placed where the first frame's ape stands. `ltx.sh paint` (LTX-2.5 distilled + Layout-To-Render) takes that video and one realistic first
frame, here a mirrored frame of our Flow clip `knuckle-walk-bounce-b`. 97 frames, 24 fps, 1920x1088, 85 s per clip on an RTX PRO 6000 ($2.69/h, about 6 cents).
Best clip: seed 2. Prompt: "Real wildlife documentary footage, razor sharp, 600 mm telephoto lens following the animal, seen from the side. An adult chimpanzee with a coarse matte black coat, every strand visible, walks on its knuckles from right to left across a grass clearing, looking straight ahead. Bushes and pale tree trunks behind are softly out of focus. Soft hazy daylight, muted true-to-life colours."

| | detail | saturation | contrast | joints, RTMPose median % |
|---|---|---|---|---|
| Cosmos 3 Super (benchmark) | 103 | 78 | 46 | - |
| LTX, Flow photo first, seed 2 | 21 | 87 | 49 | 5.3 |
| LTX, first frame by Wan | 32 | 114 | 58 | 5.2 |
| the plain 3D ape itself | - | - | - | 2.8 |

Detail is the variance of the Laplacian at 1280x720. Realism itself was judged by eye (agent; owner's verdict open).

What mattered, in order:
1. **The first frame sets the look of the whole clip.** Blurred gives soft, over-sharpened gives painted, a photograph gives a photograph.
2. **World-fixed marks and hedge.** On a flat green screen the chimp walked on a treadmill.
3. **Colours help, against the agent's expectation (owner's green-screen idea).** With Wan the coloured parts gave the right face and closer joints (5.8 against
   8.4 % with depth). With LTX, true colours gave cleaner hands than grey.
4. LTX corrects a first frame that does not match: it turned a head that looked at the camera and changed a young chimp's proportions to ours. The first
   frames of such a clip therefore do not match the joints (overlap 0.39 at the worst) and must be cut from training data.
5. Wan adds a pale rump patch by itself, even with a round rump, a dark reference and a negative prompt. It is not the 3D shape, as thought before.
6. Wan stills: one frame alone comes out like an illustration; five frames of a frozen pose are sharp but look over-processed.

Open: fine detail is still a fifth of Cosmos's; the right elbow is 11 % off against 2 % on the plain ape; the look comes from a Flow picture, so a varied set needs varied first frames.
Rentals: $1.54, $1.47, $2.24 and $3.60 for the repaint rounds of this day, after $4.38 for the first.

### Gorilla and bonobo, and the hold on the first picture (2026-12-26, $3.70 rental)

First pictures come from LTX itself (`ltx.sh look`, 49 frames, then the frame whose outline fits our walk best; `plain_ape.py --start --fit` puts the 3D ape there).
Gorilla prompt: "An adult male western lowland gorilla, a silverback, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Massive arms and shoulders, high crested head with a rusty crown, black face, thick charcoal hair that turns silver-grey on the back and thighs. Wide full-body shot: the whole animal from head to feet is in the frame with plenty of space around it, hands and feet clearly visible on very short dry grass. Bushes and tree trunks in the background, softly out of focus. Soft hazy daylight, muted true-to-life colours. Real BBC wildlife documentary footage, 600 mm telephoto lens, the camera pans with the animal, tack sharp fur, fast shutter." For the bonobo the word "bonobo" gave a gorilla; this worked: "A pygmy chimpanzee, a slim long-legged relative of the common chimpanzee, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Slender chimpanzee body, narrow shoulders, long thin limbs, small round head with a black chimpanzee face, large ears half hidden by long black hair parted in the middle and tufts on the cheeks, pink lips. All its hair is jet black from head to foot." and the same ending. Naming an unwanted
thing ("no pale rump", "saddle") paints it.

| clip | hold on picture | overlap with our outline | joints, RTMPose median % (plain ape) |
|---|---|---|---|
| chimp | 1.0 | 0.84 | 5.3 (2.8) |
| chimp | 0.3 | 0.88 | 4.7 (2.8) |
| bonobo | 1.0 | 0.69 | 11.0 (3.9) |
| bonobo | 0.3 | 0.78 | 5.5 (3.9) |
| gorilla | 1.0 | 0.74 | not measurable |
| gorilla | 0.3 | 0.76 | not measurable |

- At 0.3 the look stays photographic and the animal takes our pose and proportions; 0.7 changes little; without a picture the plain 3D ape is copied as it is.
- The gorilla cannot be checked by joints: the human-trained finder fails on the silverback (73 % off). By outline it is the weakest of the three; the painter's
  gorilla has a longer trunk and shorter limbs than ours. Either is possible: the painter's habit, or our gorilla (trunk from one CT skeleton, widths assumed) is off.
- Sharpness: dropping the add-on in the second pass gives slightly crisper fur (detail 24 against 21; Cosmos 103), but keeps the shape less closely. The
  Refine-Details add-on does not help: no gain at full HD, smoother, more plastic skin at 4K, 13 min per clip.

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

**Pose model.** OpenApePose HRNet-W48 (72 000 photos of six ape species), run only through `ape_pose.sh`, which locks it in. Tested first on the plain apes, whose joints are
known: elbows and knees 3.5-5.6 % of the shoulder-to-hip distance off, hips 7-8; wrists and ankles 13-17, mostly because it marks hands and feet a little lower. It reads the silverback,
which the human-trained finder could not. It mixes up left and right.

Painted against plain, so that the finder's own error drops out (two seeds, % of shoulder-to-hip distance, up is +):

| | shoulder | hip | elbow | knee | wrist | ankle |
|---|---|---|---|---|---|---|
| chimp | 0, -2 | -5, +3 | -3, 0 | -5, -2 | -8, -7 | -7, -6 |
| bonobo | **+17, +14** | **+14, +14** | +4, +4 | +2, +2 | -1, -1 | -3, -3 |
| gorilla | **-16, -12** | -6, -7 | -4, -9 | -9, -9 | -5, -4 | -4, -4 |

So the painter keeps part of the trunk of the first picture (owner saw it in the overlay). The chimp's picture has nearly our body and the clip follows our joints;
the bonobo's trunk is painted too high and the gorilla's shoulders too low. **Only the chimp clips are fit to carry our joints as labels.** Outline overlap alone had hidden this.
Next: first pictures that already have our proportions, for example the picture bent so that its joints, as this model finds them, lie on ours.

### First pictures chosen by the ape model: all three apes follow our joints (2026-12-26, $1.96)

The owner ruled out bending the pictures. Instead `ltx.sh look` filmed 14 clips per species from prompts that describe *our* body, and `ape_pick.py` scored every frame:
the joints the ape model finds in it against those it finds on our plain ape, after moving and scaling only. Best scores: bonobo 5.0 and 5.5 % (picture used before: 7.6),
gorilla 4.9 % (before 6.3) and 6.0 % for the one that painted best. Prompts: "A pygmy chimpanzee, a slim long-legged relative of the common chimpanzee, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Lean body with a long thin trunk and a thin neck, belly tucked up, crouched low on bent legs, the back almost horizontal. Short sleek jet black hair, black face, pink lips." / "An adult male western lowland gorilla, a silverback, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Lean and long-limbed, much space between belly and ground, straight arms, straight knees, shoulders clearly the highest point of the back. Black face, short dark hair, silver-grey back."

Painted against plain, % of the shoulder-to-hip distance, up is +, two seeds:

| first picture | shoulder | hip | elbow | knee | wrist | ankle |
|---|---|---|---|---|---|---|
| bonobo before | +17, +14 | +14, +14 | +4, +4 | +2, +2 | -1, -1 | -3, -3 |
| bonobo bo12 | -2, -5 | 0, 0 | 0, -2 | 0, 0 | -3, -5 | -2, -2 |
| bonobo bo10 | +3, 0 | 0, 0 | 0, 0 | 0, 0 | -2, -2 | -3, -3 |
| gorilla before | -16, -12 | -6, -7 | -4, -9 | -9, -9 | -5, -4 | -4, -4 |
| gorilla go01 | -9, -10 | -2, -3 | 0, 0 | -8, -7 | -2, 0 | -2, -2 |
| gorilla go02 | 0, -2 | +7, +7 | +5, +5 | -3, 0 | 0, +2 | -3, -2 |

These are medians over a clip; single joints are still more than 25 % off in 7-13 % of the frames, partly because the finder puts left and right on the same limb.
The lowest picture score did not paint best for the gorilla, so judge a picture by its painted clip. Outlying: the bonobo's far hand sometimes stretches into a flat paddle (bo12).
Recipe for a new ape or movement: plain ape -> many clips from text -> `ape_pick.py` -> `plain_ape.py --start --fit` -> `ltx.sh paint` -> `ape_pose_check.py`; drop the first 8 frames.

## 8. Movements beyond the knuckle walk (2026-12-26, `control/wbc/worldmodel/moves.py`)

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

**Set rules (owner, 2026-12-26):** every clip differs in place, ape, fur, movement and camera; the camera is always a few degrees elsewhere; some places are zoo or indoor. `variety.py` deals
these out of separate shuffled decks. The ape model finds elbows and knees within 3-6 % on the plain apes from the side, low, front, rear and raised cameras, so it can check all of them.

### First varied set: the knuckle walk from five cameras (2026-12-26, $5.38)

24 clips painted from 30 planned, 20 finished before the GPU's limit, **15 kept**. Rule: no joint shifted by 12 % or more against the plain ape, elbows and knees within 15 %, fewer than 15 % more joints
lost; % of the shoulder-to-hip distance seen side-on (dividing by the distance in the picture had failed front views for being foreshortened: 11 kept).

| camera | kept |
|---|---|
| side | 3 of 4 |
| low | 5 of 5 |
| above | 3 of 3 |
| rear | 3 of 4 |
| front | 1 of 4 (hips or neck 14-20 % off) |

The joint scorer does not see species: four bonobo pictures had a tail or a string at the mouth, and six chimps looked like gorillas ("greying lower back", "shaggy"). So the run now stops for
a look at the pictures before painting.

With the fairer check described below, 14 of the 20 count (bonobo06 falls out, 15 % lost joints).

### First movement set (2026-12-27, $6.65)

37 planned, 32 with a usable picture, 31 painted before the GPU's limit (one walk and the four gorillas left from the first set are still missing), **10 kept**:

| movement | kept | why the others fell out |
|---|---|---|
| climb | 3 of 4 | ape cut off at the top |
| squat jump | 2 of 2 | (body out of the picture at the top of the jump, about 20 % of the frames) |
| gallop | 2 of 3 | hips 18 % off |
| knuckle walk (chimps again) | 2 of 5 | neck 15-29 % off |
| sit down | 1 of 6 | 2 cut off, 3 with hips or neck 13-31 % off |
| look around, chest beat | 0 of 6 | head and trunk leave the picture |
| upright walk | 0 of 2 | same; the picture model draws apes on all fours whatever the prompt says |
| carry on three limbs | 0 of 3 | the painter adds a third arm that walks, because the first picture had both hands on the ground |

- **Framing was our mistake (11 of the 21 lost clips):** the ape was fitted to the picture while on all fours and then rose out of it. `ape_pick.py --room` now demands the space a movement needs
  (0.6-0.7 ape heights above for rising, 1.4 for the jump) and the prompts ask for a small ape low in the picture. Not yet tried on new pictures.
- **The check judged the finder, not the painting:** on the plain ape itself it is 50-140 % off for hidden arms and cut-off heads. A joint now counts only where it is seen, in the picture and read
  within 25 % on the plain ape; head and trunk must be in the picture in 75 % of the frames. Limits unchanged.
- **The check is blind to extra limbs:** it passed all three third arms. Every kept clip of both sets was looked at with our skeleton drawn in; reasons found by eye stay in `eye.json`.

### Second movement round: 17 movements (2026-12-27, $5.31)

35 clips painted (30 new, 5 left from earlier rounds), **7 kept**: reach up (bonobo), hang by the arms (chimp, bonobo), look around (gorilla), chest beat (gorilla), knuckle walk (chimp, gorilla).
Starting smaller solved the framing: head and trunk stay in the picture in every frame of all 35. Two new faults replaced it.

| fault | clips | why |
|---|---|---|
| the big ape of the first picture stays, ours is added in front | 4 of 35: reach up, swagger, climb down (2) | our start box covers only part of a much larger painted ape; one of the four passed the check |
| sitting: shoulders, neck or legs 25-36 % off | all 5 sitting still, eating, begging or scratching | the painter keeps the legs and back of the first picture; our plain sitting pose is itself unproven |
| third arm | 2 of 2 carrying | first picture stands on both hands, as before |
| lying on the back, rolling over | 3 | the finder can judge 32-56 % of it; the somersault was painted as sitting up, the two rocking clips look right |
| misses only the 12 % limit (15-21 % at the worst joint), looks right by eye | 6: swing along, look around, drink, chest beat, sit down, gorilla walk | neck, hip, shoulder, knee or ankle; painted feet often reach lower than ours |
| other | 8 | upright walks: on all fours, on air over a lake (joints right, dropped by eye), head too low; foraging (2): longer legs than ours; drinking: knees; two gorilla walks |

- **Labels are wrong for up to a second after the start** when the first picture holds another pose: movement clips now count from frame 24 (walks from frame 8). Rechecked with that,
  the first movement set keeps 9 instead of 10 (one climb has 15.3 % lost joints, limit 15 %).
- **Total now: 30 clips** (14 + 9 + 7) with 9 movements: 18 knuckle walks, 2 climbs, 2 gallops, 2 squat jumps, 2 hangs, 1 each of sit down, reach up, look around, chest beat.
- The limit of 12 % was left alone. Clips that look right but miss it could return once per-source joint offsets are learned; that is not shown yet.
- The first picture is what fails, not the painting: a next round should start from a picture made on top of our own plain ape in its first pose, instead of picking a free one that comes close.
- `clip_look.py` draws the strips for judging by eye and the video of the kept clips.

### First pictures painted over our own ape (2026-12-27, $1.17, `first_picture.py`)

Instead of picking the closest of several free pictures, Z-Image-Turbo with its depth add-on (Apache 2.0) paints over the depth map of our plain ape in its first pose, so pose, size and place are ours.
Tried on eight clips of which **none** had passed; same movement, camera and text, new picture, and a corrected sitting pose. **5 of 8 now pass:**

| clip | before | now: largest shift, elbow, knee, % | |
|---|---|---|---|
| gorilla reaches up | second big ape | 8.6, 4.7, 2.9 | kept |
| chimp swagger | second big ape | 7.3, 5.9, 4.1 | kept |
| chimp climbs down | second big ape | 8.6, 8.8, 4.3 | kept; the ground turns to water below it |
| chimp carries fruit on three limbs | third arm | 8.2, 7.9, 3.4 | kept, first one with the right number of arms |
| bonobo forages | legs too long | 9.8, 4.0, 6.7 | kept |
| chimp sits and eats | legs and back wrong | 10.8, 4.2, 3.8 | too little to judge (58 % of joints readable, one joint group too rarely); looks right |
| bonobo sits and begs | legs and neck wrong | 42.2, 3.7, 43.2 | the knees; by eye the near leg lies on ours, so the finder is suspect |
| gorilla walks upright | on all fours | 18.0, 4.9, 2.4 | hips; looks right |

- **Our sitting apes knelt:** ankle 0.32 trunk lengths before the hips, knee 41 degrees. Eight usable sitting apes in DeepWild (three from one scene) have 0.55 and 78; ours now 0.55 and 76. So the gain on
  sitting clips comes from picture and pose together, not separable here.
- Strength 0.8 of the depth hold is best; with a raised camera and no horizon it paints the grey depth map itself, 0.7 mostly avoids that. "Pygmy chimpanzee" becomes a monkey with a tail; "bonobo (Pan paniscus), a great ape" works.
- 5 s per picture on the RTX PRO 6000. The finder is no judge of single pictures of climbing, begging or upright apes; those were chosen by eye.
- Colab was tried first (owner's rule): L4, G4, A100 and H100 gave no card (G4 and H100 were validly asked only once, see the next round). A T4 took the job three times and failed twice for memory and once for our own mistake, then it was full too;
  the version for 16 GB cards has never finished a picture.
- **Total now: 35 clips, 13 movements** (18 of them knuckle walks).

### Third movement round, all first pictures painted over our ape (2026-12-27, $2.56)

25 clips, 16 movements, set `over`; 95 pictures (three tries each, more for four clips), one chosen by eye per clip. **15 of 25 kept** (7 of 35 with free pictures).

| camera | kept |
|---|---|
| side, low, rear | 12 of 15 |
| from the front | 2 of 5 |
| raised | 1 of 5 |

- **Raised camera is the weak spot:** ape and ground are almost equally far away there, so the depth map hardly shows the ape; the picture model paints a pale ghost or a larger ape. In one clip that passed the
  check the first ape stayed behind ours (dropped by eye). To try: a depth map in which the ape stands out from the ground.
- Not kept: rocking on the back (2; the finder can judge about half, the bonobo looks right), upright walk raised and from the front (2), sitting (4: two with a larger ape than ours, two only 14-19 % off at hip or neck),
  gorilla foraging (neck 17.5 %, looks right), the look-around with two apes.
- Small faults left in kept clips: a thin tail-like strand on the chest-beating gorilla in some frames.
- The somersault was left out: our trunk does not bend, so the plain ape flips over like a plank.
- Colab: L4, G4, A100, H100 without capacity in a valid round; **some earlier H100 and G4 tries that day were invalid**, because the large-memory shape we asked for is rejected there (HTTP 400). Only the T4 asks for it now.
  The T4 again ran out of memory and needed up to two minutes for less than one of eight steps, so it is no option for this model.
- **Total now: 50 clips, 19 movements** (18 knuckle walks, 32 others). Without a clip: rocking on the back, somersault.

## 9. Real videos with joints (owner, 2026-12-27: before any training)

Searched 2026-12-27; no new real-ape video set with dense hand-marked joints was found.

| source | holds | joints | access, licence |
|---|---|---|---|
| **DeepWild 1.0** (Wiltshire 2023), have it | 110 clips of wild chimps (Bossou, Kalinzu, Sonso, Waibira) and bonobos (Wamba), mostly 960x540 and 1920x1080, 25-50 fps | 18, by hand, 2,147 frames | Drive, 5 GB without images; code MIT, no footage terms found |
| **ChimpACT sample**, have it | 4 clips of 40 s from Leipzig zoo, 720x576 and 1280x720, 1-4 apes in view, infants, climbing frames | 16, by hand, every 10th frame: 400 frames, 1,053 apes; hidden joints marked too | Drive, 345 MB, CC BY-NC 4.0; owner: enough to start, the full set (163 clips, form) is not needed |
| APTv2 | 2,749 YouTube clips of 30 species, some apes | 17, by hand, 15 frames a clip | OneDrive; footage rights not theirs |
| ChimpBehave | 1,362 pieces from Basel Zoo, 1920x1080 | none usable; 9 actions | Drive, 8.9 GB; owner: not yet |
| PanAf500 | 500 forest clips with chimps and gorillas, 720x404 | none; box and action per frame | Bristol, 1.45 GB, non-commercial; owner: not yet |

Pexels and Pixabay forbid collection for machine learning. `deepwild.py` fetches and cuts DeepWild; 107 of its clips (1.9 h) have their video here, three (wamba7-9) fell to the 5 GB stop.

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


## 10. Learning test: can frozen Cosmos 3 Super teach a small reader ape joints? (planned 2026-12-27, not run)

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
points, a flat camera costs 2.1 % of the trunk in the median (95th percentile 6.4). At the end one skeleton of fixed bone lengths is fitted over the clip and gives joint angles over time.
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

### Step A: MoCapAnything V2 on apes, as published and trained further (2026-12-27, Colab T4, 1.5 h, no rental)

`reader_data.py`/`.sh` cut the samples (2,728 DeepWild, 1,037 ChimpACT, 50 painted clips), `reader.py` trains and scores, `reader_look.py` shows. Used: the video-to-pose half only (3D places); its rotations are left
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

## 11. Plan since 2026-12-28: physically right ape movement on video, with fitting joints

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
useless for learning gravity; the reader drops the movement of the hips through space, which has to be recovered first. Not now: Super, joints generated beside the video (changed the same day, section 12), more reading of frozen Cosmos.

Real 3D joints of walking gorillas without video: Ito 2026, zenodo 21784326 (3 animals, 16 trials, 60 Hz, CC BY 4.0).

**Step 2, stopped before any GPU time (2026-12-28, `mbw.py`, `mbw.sh`).** The ape of MBW-Zoo is a young gorilla; 13 frames are marked by hand in both views, all 16 joints. The two phones stood almost side by side: the background puts them
about 2-7 degrees apart (rough, focal length unknown), and after matching size, turn and shift the marks of the two views differ by 4.3 % of ape size, sideways barely more than up and down (4.1 against 3.5 %). A second camera beside the first can move joints sideways
only, so about 2 % is depth and the rest marking error: right and wrong depth would score alike. Usable as a real 2D test on a gorilla (26 marked pictures), not for depth. No other open video of an ape from two cameras was found.
Owner, 2026-12-28: depth test skipped for now; every movement read from video carries that doubt.

## 12. Video and 3D joints from one model, version 0 (2026-12-28, `ape_wam.py`)

Owner's goal: "a model that can generate physically realistic looking ape movement videos alongside with 3d joint poses"; the joints go onto the next APE0, later perhaps motor commands. This makes joint generation the lead experiment and
replaces the "not now" of section 11 (Codex round 3 agrees). Moving first and painting afterwards stays the fallback; video first and reading it afterwards stays a way to discover movements.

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

**What Colab gives.** Its front gives up after 30 s with a 503 although the card may be granted moments later (googlecolab/google-colab-cli#398), and accounts have been blocked for fast retries (colabtools#6482). `wait_for_card.py` sends one
request, then asks about that request for three minutes. T4 and L4 are granted this way, larger cards never were.

**First job with it (T4, `read_video.py`).** The DINOv2 reader follows the ape in almost all of 27 generated clips (Google Flow, Cosmos Super), including hops, walking upright, climbing over a log and jumping from a crate. It fails on the back,
when rolling and when the ape leaves the picture. Bones vary 6-14 %, and the 3D skeleton lies 3-7 % from the reader's own 2D. Nothing here measures true depth.

**First run of version 0 (T4, 46 min): no training.** Two number formats met in the joints' slot, found only after 33 minutes of encoding. Now every step is rehearsed before the encoding, and the encoded clips are kept for the next job.

**Second and third run (T4): the training runs, then stopped by the owner (2026-12-28).** The untrained Edge made four knuckle walks (192 x 320, 2 s) from held-back first pictures: fur, body and place hold, the legs do not: the gorilla hardly steps,
one chimp stands while its foot stretches, two walk with legs that blur into each other. Judged by eye from stills. After 100 steps (25 min) the joint error during training had fallen from about 2 to 1.36; no video was made. Owner: "if cosmos small is not able to generate
naturally looking videos of ape movements it will not learn from our stuff [...] We need a model that understands physics. So cosmos super it is", then "first try the 16B version before super".

## 13. A larger model as it is, joints read from its videos (since 2026-12-28)

No training of the video model. Nano (16B) first, Super (64B) after it if Nano is not enough; the DINOv2 reader (section 10) gives the 3D joints of the finished video, then the physics check of section 11, step 3.

- **What to expect.** VideoPhy-2: Nano 60, Super 61, Edge 33 (2609.40358). Falling is too slow in small and large video models alike (2512.02016), and Super's own hops stayed up 1.8-2.6 times too long (section 7), so jumps will need their time
  corrected; movements on the ground are the better source.
- **Nano on Colab** (job `nano-cosmos-videos`): 30 GB at full precision, the only one NVIDIA tested. On an L4 about half the layers wait in main memory and come over for their turn. Ten clips of 5 s at 480 x 832; the first two use the words and
  first pictures of Super's clips.
- **Super does not fit a Colab card** at full precision: 128 GB against 40 or 80 GB (A100), 80 GB (H100). It needs a rented H200 (143 GB used, 11 min a clip at 720p). The Image2Video version made in 4 steps instead of 100 passes would cut that to well under
  a minute; untested on apes.

### The fast Super on ten movements (2026-12-28, `super_fast.py`, rented H200, $4.69)

`Cosmos3-Super-Image2Video-4Step`, without further training: about 40 s for a clip of 189 frames at 480p. The hops prompt was tested at 12, 24, 30 and 60 frames a second. The pull in the hops (`clock.py`, ape size assumed, good to about 20 %) says at which rate a
clip would have to be played for gravity to be right: asked 12 gives 28-43, asked 24 gives 44-55, asked 30 gives 39-67, asked 60 gives 48-85. Asking for 60 comes nearest to real time in this sample. The fitted arcs alone cannot establish that timing is the only error. Measured
on hops and jumps only; walking, running and chest beating are not measured yet.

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

## State at the end of 2026-12-28, for the movement design

Start here for the next round. Order set by the owner: "Current focus start image, then movement generation / tuning , then video generation, then training and validation data split, the phases after are still open".

**The owner's decisions and rules in force**

- Of 50 painted clips the owner judged 42: 20 approved, 22 rejected, 18 of them for the movement. Joints follow the video well; many movements are not physically right or not right for the species, and the first pictures visibly come from an image program.
- Movements are designed anew from real videos, "one agent per movement which goes out to study real primate videos to get an understanding where it applies and which variations are necessary for which primate type".
- First pictures are real photographs or frames of real videos: "at least 50 start images probably more like 100-200 to be able to work off of 10 or so movements and get the correct orientation for from that move for that start image". Pose and direction of the picture have to fit the movement.
- The owner reviews the 3D animation together with its start picture, objects included, each movement once, and only when every check passes. Nothing is painted before that approval; afterwards every clip is approved too.
- Videos made by Cosmos are never training data. Typical values and the movements a species really does come from published research.

**What exists and works** (tools in `control/wbc/worldmodel/`, data in the main folder's `artifacts/ape-clips/`, never in Git)

| what | where and how | state |
|---|---|---|
| physics check | `.venv-control/bin/python -B control/wbc/worldmodel/moves_physics.py --prove`; `--move chimp:gallop` for one movement | 58 of 58 proofs right; of the 50 old clips 22 pass |
| page and its gate | `.venv-pose/bin/python control/wbc/worldmodel/moves_page/export.py [ENTRIES OUT PHYSICS_DIR]`, entry format in its header; `from_moves.py` writes entries for the old movements | shows 0 of the 32 old movements, as it should: none has a real start picture |
| typical values | `primate_values.json`, 248 entries: speed, stride, jumps, joint angles, body sizes | sources in every entry; some second-hand or read off graphs, said there |
| who does what | `primate_repertoire.json`, 249 entries: how often a species does a movement, where, who | shares have different bases: read `share_of` |
| closed-off look at downloads | `SCRIPT=video_look.py control/wbc/worldmodel/reader_data.sh sheets DIR` | used on three videos |
| old clips and decisions | `repaint/`, `page/clips.json`, `page/decisions/`, physics reports in `moves_physics/` | 50 clips with joints |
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
