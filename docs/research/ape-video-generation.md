# Ape videos from a start image and a movement animation

How a picture of a real ape and our own 3D animation become a video whose joints we know exactly. Code: `control/ape_movement/videos/`. Movements: [ape-movement-physics.md](ape-movement-physics.md). Checking that the video follows the joints: [ape-pose-trackers.md](ape-pose-trackers.md).

## What works now, and how to run it

**LTX-2.5 with the Layout-To-Render add-on** paints a plain render of our 3D ape, starting from one picture. 50 clips with 19 movements were kept out of 119 checked ones. In the last round, with first pictures painted over our own ape, 15 of 25 were kept; with freely chosen pictures 7 of 35.

| setting | value |
|---|---|
| models | `ltx-2.5-22b-distilled` (bf16), `LTX-2.5-22b-IC-LoRA-Layout-To-Render` 1.0, LTX-2 code at commit c3a7efb1; about 70 GB; both Hugging Face pages have to be accepted (`pod.py create --hf-secret NAME`, `pod.py access MODEL`) |
| card | RTX PRO 6000 (96 GB), $2.69 an hour; 85 s and about 6 cents a clip; picture painting 5 s each. No Colab card has painted a clip |
| guide | `plain_ape.py --format ltx`: rough true colours, ground marks and hedge fixed in the world, 960 x 544, 24 pictures a second, 97 pictures |
| output | 1920 x 1088, 97 pictures, 24 a second |
| hold on the first picture | 0.3. At 1.0 the animal keeps its own body, 0.7 changes little, without a picture the plain 3D ape is copied as it is |
| add-on in the second pass | on (`--stage-2-ic-lora`); off gives slightly crisper fur, holds the shape less |
| seeds | clip i of a plan gets seed i + 1; two seeds of one picture differed by at most 5 points at any joint |
| left out at the start | the first 8 pictures of a knuckle walk, the first 24 of every other movement: the painter needs that long to turn the first picture's ape into ours |
| kept when | no joint shifted by 12 % or more of the shoulder-to-hip distance against the plain ape, elbows and knees within 15 %, fewer than 15 % more joints lost, body in the picture in 75 % of the pictures, and nothing wrong by eye |

```sh
# Historical free-picture experiment only. New clips require approved movements and real start pictures.
# 1. rent (the owner approves every rental and its cap), set up (70 GB of weights)
python3 -I control/ape_movement/shared/pod.py create --gpu "NVIDIA RTX PRO 6000 Blackwell Server Edition" --hours 2 --max-usd 5.38 --hf-secret huggingface_read
python3 control/ape_movement/shared/pod_files.py put control/ape_movement/videos/ltx.sh /root/ && python3 control/ape_movement/shared/pod_files.py 'cd /root; bash ltx.sh setup'
# 2. prepare the reference clips and start the text clips on the pod
.venv-pose/bin/python control/ape_movement/videos/variety.py plan new DIR
.venv-pose/bin/python control/ape_movement/videos/variety.py refs new DIR
mkdir -p OPENAPEPOSE_DIR/in
python3 control/ape_movement/shared/pod_files.py put DIR/looks.sh /root/
python3 control/ape_movement/shared/pod_files.py 'pip install --break-system-packages scipy imageio imageio-ffmpeg'
python3 control/ape_movement/shared/pod_files.py bg 'bash looks.sh' looks.log
# 3. at the pause inspect DIR/sheet.png and run variety.py choose new DIR in a second terminal
bash control/ape_movement/videos/variety.sh new DIR OPENAPEPOSE_DIR
# 4. look at every kept clip with the joints drawn in: the check cannot see a third arm, a second ape or missing ground
.venv-pose/bin/python control/ape_movement/videos/clip_look.py strips DIR
```

For the painted-picture experiments, use `first_picture.py inputs DIR/plan.json JOB/data`, then the `first-pictures` job, then `check` and `choose` as in the script header. The historical `sets/set4/` and `sets/set5/` setup scripts expect `first_picture.py`, `plain_ape.py`, `moves.py`, `ltx.sh`, `render.sh` and `data/` together under `/root`. The separate framing trial `trials/first_size.sh` compared two sizes at seed 5 for reach-up and chest-beat. Its original PNGs are outside the retained set. The old preparation script at `7f037daa1:control/ape_movement/loose/videos/t.py` used an earlier `roomy` signature.

For the hold trials, put `videos/ltx.sh` on the card. `trials/sharp.sh` creates ltx0 and ltx1, `strict.sh` creates ltx7 and `nopic.sh` creates ltxn and ltx3. The older `trials/ltx.sh` accepts a prompt file instead. The retired Wan Colab batch job and worker are at `d56334590^`. The current VACE rental script takes an explicit `rent` argument and the queue inputs named in its header.

One clip by hand: `ltx.sh paint NAME GUIDE.mp4 FIRST.png "PROMPT" --seed N` with `HOLD=0.3`.

**Words that worked, words that did not.** Every plan, prompt, seed, start time, camera and check result of the five sets is in `control/ape_movement/videos/sets/` (`plan.json` holds the text for the first picture as `look` and for the clip as `prompt`). Say only what should be seen: naming an unwanted thing paints it ("no pale rump", "saddle"). LTX turns "bonobo" into a gorilla, "pygmy chimpanzee, a slim long-legged relative of the common chimpanzee" works; Z-Image does the opposite, "bonobo (Pan paniscus), a great ape" works and "pygmy chimpanzee" becomes a monkey with a tail. "Greying lower back" and "shaggy" turn chimps into gorillas. Words that contradict the first picture change the scene.

**Rules of the owner for the next clips (2026-12-28):** nothing is painted before the owner has approved the movement; the first picture is a real photograph or a frame of a real video, never from an image program ("it is clearly visible that the input image was AI generated"); every clip is approved afterwards too; videos made by Cosmos are never training data. `first_picture.py` and `ltx.sh look` make pictures and are therefore out for the first picture, their depth and fitting parts stay useful.

**Not tried yet:** a real photograph as first picture for our own ape. Proposal: build our ape to that animal's proportions, pose and camera so that the first layout picture matches it (LTX documents that it must), and allow the joints to shift by at most 5 % of the trunk (up to 17 % before).

## Experiments

| when | what | result | lesson | script | rental |
|---|---|---|---|---|---|
| 12-26 | Wan 2.1 VACE 14B over a rendered rigged ape, full depth guide | limbs follow, looks like a game | 3D scenery and full guidance make the game look | `ape_scene.py`, `repaint.py`, `drift.py` | A100, $4.38 |
| 12-26 | how long the depth guide holds: 900, 750, never | 750 keeps the limbs, 900 loses them | let the guide go below noise 750 | `trials/wan_vace_runs.json` | A100, $1.54 |
| 12-26 | plain stand-in body instead of the rig | real fur, limbs stay (overlap .91) | the body must be free of lumps | `ape_scene.py --stand-in`, `guides.py` | A100, $1.47 |
| 12-26 | three plain apes, depth or coloured parts, Wan | coloured parts give a better face; Wan adds a pale rump | Wan was given up for LTX | `trials/vace_colab_or_rent.sh`, `repaint.py` | A100, $2.24 |
| 12-26 | LTX-2.5 with a photograph-like first picture | reaches the look of Cosmos in all but fine detail | the first picture sets the look of the whole clip | `ltx.sh`, `trials/sharp.sh`, `trials/setup.sh` | RTX PRO 6000, $3.60 |
| 12-26 | gorilla and bonobo; hold 1.0, 0.7, 0.3, none; Refine-Details; 4K | 0.3 is best; Refine-Details and 4K do not help (smoother, plastic skin, 13 min a clip) | | `trials/{batch_a,batch_b,paint3,strict,nopic,refine,upscale}.sh` | $3.70 |
| 12-26 | corrected chimp and bonobo bodies | chimp fits, the other two keep the trunk of the first picture | outline overlap hides a wrong trunk | `trials/{render4,paint4}.sh` | $0.65 |
| 12-26 | 14 text clips a species, first picture chosen by the ape model | bonobo and gorilla follow our joints | describe our body, not the species' usual one | `trials/{many,paint5}.sh`, `ape_pick.py` | $1.96 |
| 12-26 | set: knuckle walk from five cameras | 15 of 20 finished clips kept, 14 by the later check | front views are hard | `sets/set/` | $5.38 |
| 12-26 | set2: first movements | 10 of 31 kept, 9 by the later count | leave room above the ape | `sets/set2/` | $6.65 (record of the rental: 6.73) |
| 12-27 | set3: 17 movements | 7 of 35 kept | the first picture fails, not the painting | `sets/set3/` | $5.31 |
| 12-27 | set4: first pictures painted over our ape | 5 of 8 that had all failed | right pose, size and place from the start | `first_picture.py`, `sets/set4/` | $1.17 |
| 12-27 | set5: the same for 25 clips | 15 of 25 kept | raised cameras: the depth map hardly shows the ape | `sets/set5/` | $2.56 |
| 12-28 | the owner judged 42 of the 50 | 20 approved, 22 rejected, 18 for the movement | joints follow well; movement and first picture have to be real | `page/`, decisions on the Drive | |

Painting cost $40.69 in 13 rentals by the rental records; with the Cosmos and joint-finder rentals it was $52.65 in 16. **Colab for painting:** L4, G4, A100 and H100 were never granted for it, the T4 ran out of memory. How cards are asked for: [ape-cosmos.md](ape-cosmos.md).

**Wan 2.2 14B** answered once in a free public demo (`cosmos/trials/space_wan.py`): its hops play right at 34-37 pictures a second against 16 asked.

The parts below are the record of each experiment, newest settings last. "Removed" scripts are in Git history at the commit named.

## Record, as written at the time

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

**Training set (owner, 2026-12-26): diverse, three streams, one after another:** rendered and repainted apes with exact joints; Google
Flow clips labelled by an ape-trained pose model; public primate videos that already have pose labels.

**One species per scene (owner, 2026-12-26):** body, coat and movement all come from the same species, because the frozen model
probably tells primates apart. The test clips so far are mixed: a chimp's body with a gorilla's walk, and in the latest one a
light saddle like a silverback's. Bodies are now to be built plain from each species' bone lengths, and movements designed from measured walking.

**Next (owner, 2026-12-26):** only the knuckle walk, for three primates (the knuckle-walkers: chimpanzee, bonobo, gorilla), until it looks
real. More movements, scenery and coats follow after that.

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
