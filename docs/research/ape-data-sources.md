# Where ape pictures, videos and measured movement come from

Sources, licences and what each was good for. Nothing here lies in Git: our copies are on the private Drive when they cost work (`control/ape_movement/manifest.json` lists every file with its checksum), the rest is fetched again from its source.

## What we have and use now

| data | where | licence | fetched again with |
|---|---|---|---|
| start images, 126 ready and 103 with one weakness | `start-images/`, Drive | CC0, CC BY, CC BY-SA, read on each source page; per picture in the manifest | `start_images/search/`, `image_clean.py`, `check.py`; next section |
| two real gorilla videos | `real-videos/`, Drive | Bettina May, CC BY 3.0; TheLeftCoast, CC BY 4.0 (Wikimedia Commons) | links in the manifest |
| 50 painted clips with exact joints | `painted-clips/`, Drive | our own, LTX-2.5 (free for a private hobby; a model trained on its output counts as a derivative) | paid, about $36 |
| DeepWild 1.0, 110 clips, hand marks | not here, 5 GB | code and model MIT, no terms for the footage found: private use, credit | `training_data/deepwild.py` list, get, then `locked.sh training_data/deepwild.py cut DIR` |
| ChimpACT sample, 4 clips, hand marks | not here, 345 MB | CC BY-NC 4.0 | file id in `training_data/chimpact.py`, then `locked.sh training_data/chimpact.py cut DIR` |
| MBW-Zoo, one young gorilla from two phones | not here, 264 MB | CC BY 4.0, Zenodo 7058567 | `python3 control/ape_movement/shared/zip_member.py URL OUT data/Chimpanzee BYTES`, `trackers/mbw.sh` |
| measured gorilla walks, 16 CSV files | not here, 0.5 MB | CC BY 4.0, Ito & Ogihara, Zenodo 21784326 | Zenodo; used by `movements/gorilla_check.py` |
| published values and field studies | Git, `movements/primate_*.json` | each entry names its source | `movements/build_values.py`, `build_repertoire.py` |

Run `bash control/ape_movement/start_images/search/run.sh` for the Openverse queries. Lists, thumbnails and originals of a new search go to `.cache/work/ape-image-search/`; those of December 2026 are in `artifacts/ape-movement/image-search/` and `start-images-collected/`. Run `control/ape_movement/shared/locked.sh start_images/image_clean.py sheet .cache/work/ape-image-search/th/chi` to inspect chimp thumbnails. Then `python3 control/ape_movement/start_images/search/dl.py KEY` reads a key from the lists and writes the cleaned image under `sel/KEY/out/`. Keep the maker, source page and verified licence with each accepted image.

**Downloads are opened only inside the lock** (`shared/locked.sh SCRIPT WHAT DIR`): no network, no reading outside the folder, writing only to `DIR/out`; outside we use the pictures and videos written anew there. `shared/lock_check.py` proves the lock.

**What counts as a start image**: a real photograph or video frame, one animal, whole body with hands and feet, not hidden by fur or plants, at least 1000 pixels, a free licence read on the source page. Target of the owner: 100-200, at least 50, for about ten movements, in fitting directions.

**Shape of the data, proposed and not decided by the owner:** one ape, one uninterrupted movement of at least 3 s at real speed and 24 pictures a second; 18 joints in every picture, in metres and in the picture, visible or hidden; fixed bone lengths; label with species, movement, camera, place, maker, licence. Only the painted clips can fit it: the wild clips have one marked picture every 2.07 s (median; 1,865 marked pictures in 110 minutes) and no depth, the zoo clips every tenth picture.

## Start images (29 December 2026, not yet accepted by the owner)

**Found** by two agents on iNaturalist (every free photograph of a species, `search/inat_all.py`) and Wikimedia Commons (text search, `search/commons_text.py`, tidied afterwards and not run again since: Commons answered "too busy"), one request every 5 s, each original opened only in the lock. 255 kept by them, 186 rejected. Flickr forbids automatic search; the Internet Archive had nothing usable.

**Checked** by a third agent who had not collected them: every picture looked at; bar and verdicts are in `start_images/grades.txt`, the bar written before looking. A = ready. B = usable, the one weakness is named. C = out.

| | chimpanzee | bonobo | gorilla | orangutan | gibbon | monkey | all |
|---|---|---|---|---|---|---|---|
| A | 27 | 13 | 28 | 11 | 17 | 30 | 126 |
| B | 17 | 5 | 20 | 15 | 18 | 28 | 103 |
| C | 5 | 4 | 5 | 3 | 4 | 5 | 26 |

Why C: too many limbs, hands or feet hidden (12), cut off or touching the picture edge (4), small with a second fault (4), cage mesh across or close behind (3), others (3: hard edited, a soft video picture, the same leap in the same second as another).

**A start image shows the moment before a movement** (owner, 29 December 2026): "Start images don't need to be in action they need to be before, a good starting point to develop that action in a movie without having to bridge to much." So every pair of picture and movement has a `bridge` in `start-images.json`: *none* = the movement begins from this pose at once; *short* = after a natural shift of up to about half a second; *long* = it would have to get up, turn round or walk somewhere first, or room or support is missing (free ground ahead, a trunk going on upwards, a next hold, a place to land). Long does not count. Mid-air counts only with a place to land in the picture.

**Which movement each A picture can start**, bridge none or short; one picture can start several; directions as seen in the picture, `behind` = facing away:

| A only | chimpanzee | bonobo | gorilla | orangutan | gibbon | monkey | all | left / three-quarter left / front / three-quarter right / right / behind |
|---|---|---|---|---|---|---|---|---|
| walk on all fours | 11 | 2 | 13 | 3 | 0 | 15 | 44 (38 at once) | 12 / 7 / 5 / 9 / 10 / 1 |
| run or gallop | 6 | 1 | 6 | 0 | 0 | 10 | 23 (6 at once) | 5 / 2 / 2 / 7 / 6 / 1 |
| sit or feed | 23 | 10 | 20 | 6 | 9 | 18 | 86 (57 at once) | 12 / 14 / 32 / 14 / 13 / 1 |
| climb up | 4 | 3 | 2 | 6 | 7 | 2 | 24 (12 at once) | 4 / 5 / 8 / 4 / 2 / 1 |
| climb or slide down | 9 | 3 | 4 | 3 | 0 | 5 | 24 (6 at once) | 1 / 5 / 11 / 2 / 5 / 0 |
| hang by the arms | 2 | 2 | 1 | 3 | 11 | 3 | 22 (20 at once) | 1 / 3 / 10 / 6 / 2 / 0 |
| swing hand over hand | 1 | 0 | 0 | 2 | 9 | 3 | 15 (11 at once) | 0 / 2 / 7 / 4 / 2 / 0 |
| leap | 3 | 1 | 1 | 0 | 0 | 4 | 9 (1 at once) | 4 / 0 / 2 / 1 / 2 / 0 |
| play | 2 | 3 | 7 | 2 | 2 | 0 | 16 (15 at once) | 2 / 4 / 5 / 4 / 1 / 0 |
| stand or walk upright | 3 | 3 | 8 | 2 | 5 | 1 | 22 (12 at once) | 3 / 4 / 7 / 3 / 3 / 2 |
| chest beat | 0 | 0 | 5 | 0 | 0 | 0 | 5 (2 at once) | 1 / 2 / 1 / 0 / 1 / 0 |

Of the 229 pictures kept, 79 lost a movement their collector had listed (long bridge), 55 gained one. No direction had to be corrected. monkey-026 is ready by its quality but in mid-air with nothing to land on, so it starts nothing. Bridge and direction are one agent's judgement by eye.

**Real or made by a machine:** none suspected. 122 pictures came to iNaturalist in 2022 or later, where camera data is removed. All belong to dated observations by people with 108 to tens of thousands of observations. Thirteen of the least certain (one photograph only, or a newer account) were also looked at larger: hands, fur edges and backgrounds are right. This is strong evidence, not proof. bonobo-016 (Commons, 2023, no camera data) rests on the look and its date of 2021 alone.

**Licences:** all 255 compared with the source pages (186 observations, 56 Commons files): no difference.

**Gaps (A):** leap 9, none by orangutan or gibbon; chest beat 5; run none for gibbon and orangutan (orangutans are not known to run) and 1 for bonobo; hanging and swinging almost only gibbons; at most two pictures from behind for any movement, none for climbing down, hanging, swinging, leaping and playing; few orangutans, because the fur hides the joints. About 1,000 chimpanzee and 1,100 gorilla pictures on Commons that passed the title filter were never looked at.

## Real videos per species, found and not downloaded (2026-12-28)

Judged from preview frames only, speed not checked. **YouTube forbids downloading without its own permission, also for clips marked CC BY** (German terms, 5 January 2022); uploaders can be asked for the file. Wikimedia Commons, iNaturalist and Flickr allow it.

| species | clips |
|---|---|
| chimpanzee | walk youtu.be/-yve7MYrPaY (17 s, 4K); play youtu.be/rUXngg_yyOQ (26 s); ropes youtu.be/EGfJBfXF1TM at 12:00-13:20, youtu.be/HjYDqzwwMcA at 13:00-13:20; walk with an infant on the back there at 6:00-6:10 and 12:20-12:30 |
| bonobo | walk, stoop, pick food youtu.be/FrlYyZSisjs (31 s); walk in grass, sit youtu.be/oSvIs8wFI44 at 0:45-2:40; upright step in water youtu.be/SjhBkPHN7iA (9 s, 480p) |
| gorilla | young one walks, stands, rolls youtu.be/Y8BB0J-SORs (112 s, 4K); chest beat youtu.be/awhv8su7iY8 (14 s, beat not seen); the two Commons videos above |
| orangutan | walk on a road, sit youtu.be/j-qvDbfhV6k (59 s); climb and hang youtu.be/CUIKvWH3-3E at 0:50-2:25; rope youtu.be/l09N9ZP_ejg (123 s, 480p); Commons "Bornean orangutan (Pongo pygmaeus).webm", Mark Healey, CC BY-SA 2.0: looked at, unusable, the fur hides the limbs |
| gibbon, siamang | siamang play and hang youtu.be/tA66ky59RxM (77 s); swing youtu.be/6Ye_z588iE8 (55 s); on grass youtu.be/9RVzygMVuDQ (72 s); upright youtu.be/kfY1_phoQd0 (37 s) |
| monkeys | white-naped mangabey, one clip a movement: climb KzLKX8DnJeI, jump mpU6NJamw9I, hang liWxGTYCw_w, walk 7T325RA-6xE, run IOq6gt9UY2o, carry z5tEL98MfqY (not seen), drink 50KuEX6RkJQ, stairs kwCgO_Q0X7E; spider monkey okc5CUR_Q14 (309 s); crested macaques wrestling 53DY04xqjgo (155 s) |

**Gaps:** chimp climbing, running, upright, drinking; bonobo climbing, swinging, running; orangutan upright, drinking; gibbon full run or leap; gorilla running, drinking; any ape carrying things.

**Other sets looked at:** Dryad 0p2ngf21x is one table on hip steps, no video. BigMaQ: 700 GB of macaques from many cameras, on request. PanAf20K: Non-Commercial Government Licence (from a search summary). ChimpBehave: MIT on the repository, nothing separate on the footage. MammalNet: annotations only. Gibbon walking in 3D (PMC11861135): paper CC BY, data on request.

The parts below are the earlier searches.

## Record, as written at the time

## Real videos with joints (owner, 2026-12-27: before any training)

Searched 2026-12-27; no new real-ape video set with dense hand-marked joints was found.

| source | holds | joints | access, licence |
|---|---|---|---|
| **DeepWild 1.0** (Wiltshire 2023), have it | 110 clips of wild chimps (Bossou, Kalinzu, Sonso, Waibira) and bonobos (Wamba), mostly 960x540 and 1920x1080, 25-50 fps | 18, by hand, 2,147 frames | Drive, 5 GB without images; code MIT, no footage terms found |
| **ChimpACT sample**, have it | 4 clips of 40 s from Leipzig zoo, 720x576 and 1280x720, 1-4 apes in view, infants, climbing frames | 16, by hand, every 10th frame: 400 frames, 1,053 apes; hidden joints marked too | Drive, 345 MB, CC BY-NC 4.0; owner: enough to start, the full set (163 clips, form) is not needed |
| APTv2 | 2,749 YouTube clips of 30 species, some apes | 17, by hand, 15 frames a clip | OneDrive; footage rights not theirs |
| ChimpBehave | 1,362 pieces from Basel Zoo, 1920x1080 | none usable; 9 actions | Drive, 8.9 GB; owner: not yet |
| PanAf500 | 500 forest clips with chimps and gorillas, 720x404 | none; box and action per frame | Bristol, 1.45 GB, non-commercial; owner: not yet |

Pexels and Pixabay forbid collection for machine learning. `deepwild.py` fetches and cuts DeepWild; 107 of its clips (1.9 h) have their video here, three (wamba7-9) fell to the 5 GB stop.

## Sources and what each can be trusted for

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

Real 3D joints of walking gorillas without video: Ito 2026, zenodo 21784326 (3 animals, 16 trials, 60 Hz, CC BY 4.0).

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

Apes used, from Objaverse 1.0 on Hugging Face (CC BY, credit required): "Gorilla+motions" by Kapi777 (`b50cab27`, 24 movements),
"Chimp Rig" by lazybryan (`9fd4896d`; the same mesh is listed by another uploader, so its origin is uncertain), "Simio Monkey dancing" by
pepetrincado (`3ba199e0`). The gorilla's walk is put onto the other two skeletons. Candidate for a better body: the CT-scanned chimpanzee
of the Sellers lab, with skin, bones and joints (`github.com/wol101/Model-Zoo`, `tegotae_chimpanzee`, CC BY 4.0; not downloaded).

"Gorilla+motions" is listed as CC BY in Objaverse but now as CC BY-NC on Sketchfab, so it is no longer used.
