# Ape movement

Videos of apes that move as real apes do, with the 3D joints that belong to them: the way from a real start image and our own animation to a painted clip, and everything tried on that way. The joints go onto the robot later; what maps them onto a body and its motors is in `control/wbc/agility/` (`ape_*.py`, `robot/model/chimp/`).

## What lies where

| folder | for | how to run it, results, lessons | its data (`artifacts/ape-movement/`, same names on the private Drive) |
|---|---|---|---|
| `start_images/` | phase 1, start images: `image_clean.py` (a photograph written anew, locked in), `video_look.py` (pictures of a video, locked in), `search/` (iNaturalist, Openverse, Wikimedia Commons), `grades.txt` and `check.py` (the second look at every picture, the list, the overview) | [data sources](../../docs/research/ape-data-sources.md) | `start-images/`, `real-videos/` |
| `movements/` | phase 2, movements: `moves.py`, the physics check `moves_physics.py`, published values and who does what (`primate_*.json`, written by `build_*.py`), measured gorillas, the owner's 3D page `page/` | [movement and physics](../../docs/research/ape-movement-physics.md) | `movements/`, `physics/`, `page/` (all rebuilt), `decisions/` |
| `videos/` | phase 3, videos: LTX (`ltx.sh`, `variety.*`, `first_picture.py`, `ape_pick.py`), the texts, seeds and checks of all clips in `sets/`, the review page `page/`; before it Wan (`repaint.py`, `guides.py`, `drift.py`, `ape_scene.*`) | [video generation](../../docs/research/ape-video-generation.md) | `painted-clips/` |
| `training_data/` | phase 4, training and validation split: real marked apes (`deepwild.py`, `chimpact.py`), one joint layout, samples cut out | [data sources](../../docs/research/ape-data-sources.md) | the split, when there is one |
| `trackers/` | joints out of a video: OpenApePose, our joint finder, checks and viewers | [pose trackers](../../docs/research/ape-pose-trackers.md) | `joint-finder/` |
| `cosmos/` | later phases: Cosmos 3 Super, Nano, Edge and Wan 5B, joints made with the video, time from gravity | [Cosmos](../../docs/research/ape-cosmos.md) | in `artifacts/runs/ape0-ape-clips-20261228` |
| `shared/` | the plain 3D ape `plain_ape.py`; `locked.sh` for everything downloaded; `store.py` for the Drive; cards: `launch.py` and `wait_for_card.py` (Colab), `pod.py` and `pod_files.py` (rented) | each file's head | |

A start image shows the moment **before** a movement, not the movement (owner): it counts when the movement can begin from its pose at once or after a shift of up to about half a second, with the room and support it needs. `check.py` writes this per picture and movement as `bridge` (none, short, long).

`trials/` folders preserve historical experiments: their paths to working folders under `.cache/` have to be set again. Run local commands from the repository's root. Keep full Git history for older movements loaded with `git show`. For Colab, prepare `WORK/data` with `shared/launch.py --job J data --work WORK` for video baselines or the chimp trial. Other jobs use `cosmos/ape_wam.py data`, `videos/first_picture.py inputs`, `training_data/reader_data.py` or `trackers/read_video.py pack`. Environments: `.venv-pose` (torch, drawing), `.venv-control` (MuJoCo), `.venv-colab` (Colab), `.venv` (the rest); the GPU jobs bring their own (`shared/bootstrap.sh`).

## What belongs where

| place | what | why |
|---|---|---|
| Git | code, tables, texts and check results of the clips, documents, `manifest.json` (every file on the Drive: source, licence, size, checksum) | ours, small, the repository is public |
| private Drive, `robot-learning-lab/ape-movement/` | accepted start images, usable real videos, kept painted clips with joints, the owner's decisions, weights we trained | costs money or work, current |
| `artifacts/ape-movement/` | the same folders as working copies, and what the tools write: `movements/`, `physics/`, `page/` | not in Git, never cleaned |
| `.cache/` | downloads, samples, everything a job needs for a day | **deleted after 3 unused days**, so nothing may lie only there |

```sh
.venv/bin/python -B control/ape_movement/shared/store.py get          # a fresh computer: everything of the manifest, checked
.venv/bin/python -B control/ape_movement/shared/store.py add start-images && .venv/bin/python -B control/ape_movement/shared/store.py put start-images
.venv/bin/python -B control/ape_movement/shared/store.py check
```

`artifacts/ape-movement/` also holds what is worth keeping but not on the Drive as files of `store.py`:

| folder | GB | what |
|---|---|---|
| `start-images-collected/` | 1.8 | what `check.py` reads: the collectors' lists and sheets, the downloaded originals, the 186 rejected and 26 graded-out pictures |
| `painted-clips-not-kept/` | 1.1 | painted clips and first pictures of `set` to `set5` that were not kept, with plans and checks |
| `super-ten/` | 0.4 | the 48 clips of Super in 4 steps; also in the sealed run `ape0-ape-clips-20261228` |
| `review-page/` | 0.3 | the page of all clips the owner judged, small copies of every trial; also in that run |
| `real-videos/orangutan-walk-dublin/` | 0.1 | a third real video, not used: fur hides the limbs |
| `image-search/` | 0.02 | candidates, licences, sources and scripts of the picture searches; the pictures themselves are fetched again |
| `unfinished/` | 0.004 | `ape-movements-unfinished.bundle` (that local branch: `git fetch BUNDLE ape-movements-unfinished`), test scripts for the body and the animation |

Third-party pictures, videos, weights and the owner's comments never go into Git.

## Every experiment

State: **works** = use it; *superseded* = worked, something better replaced it; *failed* = a lesson; *stopped* = no verdict. Sections are in the document of that name in `docs/research/`.

| experiment | script | document, section | data | state |
|---|---|---|---|---|
| Two views in one generated video, merged into 3D | `control/wbc/agility/ape_multiview.py` | movement-set, 11 | `artifacts/ape-video/multiview` | failed: the halves differ |
| Own skeleton solver on two views | `control/wbc/agility/chimp_mocap.py`, `chimp_mocap_check.py` | ape-pose-trackers, two-view solver | `artifacts/chimp/multiview` | failed: 22 % off with perspective |
| 2D tracks of generated clips, copied onto the robot | `control/wbc/agility/ape_track.py`, `ape_retarget.py` | movement-set, 1-10 | `artifacts/ape-video`, `artifacts/chimp` | superseded by our own animation |
| Cosmos Edge trained on the chimp's skeleton | `cosmos/trial.py` | ape-cosmos, world models | none | stopped: no card |
| Cosmos Super, 720p, untrained | `cosmos/baseline.py`, `airtime.py` | ape-cosmos, Super | `ape0-ape-clips-20261228/super` | works, too slow in flight |
| Wan VACE over a rigged ape | `videos/ape_scene.py`, `repaint.py`, `drift.py`, `trials/wan_vace_runs.json`, `trials/drift_numbers.json` | ape-video-generation, repainting | none | superseded by LTX |
| Wan VACE over a plain stand-in | `videos/guides.py`, `trials/stand_in.sh`, `trials/cut_out_on_white.py` | the same | none | superseded by LTX |
| Plain apes from bone lengths | `shared/plain_ape.py`, `movements/gorilla_check.py` | ape-movement-physics, plain chimpanzee and our gorilla | none | **works** for three species |
| LTX paints the plain ape | `videos/ltx.sh`, `trials/{setup,sharp}.sh` | ape-video-generation, Cosmos-like realism | `painted-clips/` | **works** |
| Hold on the first picture, Refine-Details, 4K | `videos/trials/{paint3,strict,nopic,refine,upscale}.sh` | the same, hold | none | hold 0.3 **works**, the other two failed |
| OpenApePose as judge of painted clips | `trackers/ape_pose.*`, `ape_pose_check.py` | ape-pose-trackers | weights: Zenodo | **works**, blind to sides and extra limbs |
| First picture chosen by the ape model | `videos/ape_pick.py`, `trials/{many,paint5}.sh` | ape-video-generation, chosen | none | superseded |
| Sets of varied clips | `videos/variety.py`, `variety.sh`, `clip_look.py`, `sets/` | the same, sets and rounds | `painted-clips/` | **works** |
| First pictures painted over our ape | `videos/first_picture.py` | the same, painted over | `painted-clips/*/first` | works; the owner now wants real pictures |
| Movements beyond the walk | `movements/moves.py` | ape-movement-physics, movements | `movements/` | works, many not right for the species |
| Hand-marked real apes | `training_data/{deepwild,chimpact,layout,reader_data}.py` | ape-data-sources; ape-pose-trackers, layout | fetched anew | **works** |
| Joint finder | `trackers/reader.py`, `reader_look.py`, `trials/reader_dry_run.py`, `trials/rent_reader.sh` | ape-pose-trackers, step A | `joint-finder/` | **works** in 2D; depth unproven |
| Frozen Cosmos Edge as reader | `trackers/reader.py`, `trials/compare_cosmos_dino.py` | ape-cosmos, small Cosmos | lost, see there | failed as tried |
| Small Cosmos, Nano, Wan 5B, untrained | `cosmos/baseline.py`, `wan_video.py`, `trials/space_*.py` | ape-cosmos, a larger model | first pictures in `super-fast/data` | stopped before the planned comparison. Edge did make four untrained walks in ape-wam and public demos made two hops |
| Joints of whole videos | `trackers/read_video.py` | ape-pose-trackers, first job | `joint-finder/` | **works** |
| Video and joints from one model | `cosmos/ape_wam.py` | ape-cosmos, version 0 | Drive, job folder `cove50-wbc-ape-wam` | stopped after 100 steps |
| Super in 4 steps, time from gravity | `cosmos/super_fast.py`, `clock.py` | ape-cosmos, fast Super | `ape0-ape-clips-20261228/super-fast` | works; never training data |
| 3D joints on those clips, counted | `trackers/joints_look.py`, `trials/count_*.py`, `trials/joints_outside_picture.py` | ape-pose-trackers, those ten | `ape0-ape-clips-20261228/read3` | failed: 5 of 10 |
| Depth from two phones | `trackers/mbw.py`, `mbw.sh`, `shared/zip_member.py` | ape-pose-trackers, step 2 | Zenodo | failed: cameras side by side |
| Page of all clips for the owner | `videos/page/` | ape-video-generation | `decisions/` | **works** |
| Physics check | `movements/moves_physics.py`, `trials/` | ape-movement-physics, rules | `physics/` | **works** |
| Published values, who does what | `movements/build_values.py`, `build_repertoire.py`, `trials/search_*.py`, `trials/sellers_lengths.py` | ape-movement-physics | Git | **works** |
| 3D page of movements with its gate | `movements/page/`, `trials/prove_page_gate.py` | ape-movement-physics | `page/` | **works**, shows none yet |
| Real videos looked at, photographs cleaned | `start_images/` | ape-data-sources | `real-videos/`, `start-images/` | **works** |
| 255 real pictures collected, 229 kept | `start_images/check.py`, `grades.txt`, `search/{inat_all,commons_text,polite}.py` | ape-data-sources, start images | `start-images/` | **works**; the owner has not accepted them yet |
| Gripping hands, bending back, four more species; joints from marks in a real video | local branch `ape-movements-unfinished` | ape-movement-physics, unfinished | none | stopped, not reviewed |
| Asking Colab again and again | removed, last in 7f037daa1 | ape-cosmos, cards and rentals | none | failed, risks a block |

The first CT measurements and their source IDs are in `movements/trials/ct_{bones,points}.py`. The later comparison with a measured gorilla walk uses `gorilla_overlay.py`. Use `sitting.py` for seated proportions and `walk_check.py DIR` for foot slip on the plain renders. The old rig inspection used `videos/trials/inspect_rigs.py` in Blender. Keep downloaded models inside the sandbox.

Scripts that only drew one sheet or were early copies of files here were removed; commit 7f037daa1 has them all under `control/ape_movement/loose/`. Code before 2026-12-28 lies at `control/wbc/worldmodel/` in the history, the one document it had, `docs/research/chimp-motion-capture.md`, last at fbeead098.
