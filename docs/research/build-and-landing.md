# Body builds and landing work in main

Why rebuilding the body takes so long, and what to change in the builders, the build tooling and the Git workflow so
agents can iterate on their part and get it into main quickly. Measured 2026-12-19 from the generator cache
(`.cache/work/gen-cache/entries`, every run since 2026-12-13 that gc had kept; replay script below).

## What a "rebuild" is today

- `robot/body/bom/make.py [TARGET]`: restores or runs the generators TARGET needs (none = all 34 managed generators, in
  input/output order). Each generator is one builder script that writes one section's parts (both sides) plus its manifest.
  Cached by content of every file the run read (`gencache.py`); reused from any checkout.
- `robot/body/bom/rebuild_chain.py setup && run && compare`: the same chain in an isolated copy under
  `.cache/work/body-rebuild/`, to prove the body is reproducible from scripts. This is the "rebuild all".
- `robot/body/checks/run.py`: the design checks, already separate, scoped (`--parts/--section/--changed-since`) and cached
  per part.
- `worktree.py land`: a local `git merge` into main. It builds nothing since 2026-11-24.

## Replay of the history (2026-12-19)

`robot/body/bom/replay_history.py` replays the 578 generator runs kept in the cache since 2026-12-13 (59 h) under other
build rules. Under a rule a run is avoided when an earlier run (finished, or still running) of the same generator has the
same key; the avoided run's real outputs must then equal that earlier run's outputs (JSON compared without timing and
provenance-hash fields), otherwise it counts as a wrong reuse. Python file versions come from Git and the checkouts
(12,713 of 12,790 reads resolved). It builds nothing.

### Cache-key rules (validated against outputs)

| Rule | Saved | Wrong reuses |
|---|---|---|
| Today's key | 0.1 h | 0 |
| 1. One build service that merges identical requests across checkouts | 0.2 h | 1 (head-unit, below) |
| 2c. Plain folder listings not counted (`robot/body` is on the import path; any new folder under it invalidated builders) | 5.7 h | 4 |
| + 2a. comments and docstrings not counted | 6.3 h | 4 |
| + 2b. tooling imports not counted (`infra/`, `bom/definitions.py`, `bom_config.py`, `schema.json`, `ezdxf.ini`) | 7.9 h | 6 |
| + 2d. timing fields in JSON inputs not counted | 8.3 h (14 %) | 6 |
| + function-level code dependencies | 9.3 h | 6 |
| + per-part view of whole-body manifests, inferred from the files a run opened | 9.1 h | **34** |

The combined exploratory rules produced six mismatches. Three are `head-unit` producing a different mesh from
identical recorded inputs (a non-deterministic builder or an unrecorded input, already visible with concurrent runs), one is stray
files `shoulder-shells` leaves in `leg/roll-flip/parts/moved/`, 2 are `torso-screws` provenance text citing a
`*.bom.yaml` list index whose content the recorder did not see. The per-part manifest view is unsafe as inferred: builders
use more of the 761-part manifest than the parts they open (neighbour bounds), so interfaces would have to be declared in
code before their benefit can be measured.

### Keys implemented after review

The updated replay on 602 retained runs (63.1 h) estimated **50 avoided runs and 4.5 h saved (7.1%)** using finished
runs, the `robot/body` import-candidate listing and Python hashes that ignore comments and docstrings. The baseline
and reviewed keys each show the same `neck-core` mismatch: one run deleted
`neck_yaw_mount_case_bottom_M2x5_0.npz` and the other recorded no deletion. The replay now compares deletions as well as
written outputs. `head-unit` keeps the original keys because the narrower keys exposed two additional mesh mismatches
with finished runs.

The 7.9 h figure above includes hypothetical in-flight reuse and dropping entire tooling dependencies. The production
key still checks executable changes to tooling and changes to configuration files. For example, the storage path map can
redirect a geometry read, and a schema edit can change which definitions are accepted. Comments and docstrings in imported
Python tooling use the same normalized hash as builder code.

Existing entries can gain the optional metadata with `.venv/bin/python -B robot/body/bom/make.py upgrade-keys`.
The dry run matched all 590 recorded `robot/body` listings against live checkouts. Source versions and listings with
no match keep their original checks. Older make versions continue to read the original file hashes and folder listings.

Contention: a run beside 0, 1, 2-3 and 4-5 others took 1.10, 1.16, about 1.27 and about 1.35 times its fastest time. A
global cap on concurrent builds would gain little.

### Every hour attributed once

| Class | Hours | What would avoid it |
|---|---|---|
| keys | 8.3 | combined exploratory cache rules (above) |
| catch-up | 9.2 | worktree runs that read nothing their branch changed: rebuilding other agents' landed work. Focus mode: take those outputs from main's build |
| downstream, not the last | 5.1 | worktree reruns downstream of the agent's own change; only the last per generator kept. Full chain built once after landing |
| downstream, last (kept) | 5.1 | |
| shared | 11.3 | the branch changed a shared module or data file the generator reads (`build_upper_hip_connectors.py`, `bodylib.py`, `thigh_shell.py`, `schema.json`); outputs changed in 6.1 h of it |
| own | 13.6 | the generator's own script changed: only a faster or smaller builder helps |
| main checkout | 5.9 | |
| **avoidable** | **22.6 (38 %)** | keys + catch-up + downstream |

Per worktree (hours of generator runs, today -> with the three): leg-coupler 3.8 -> 1.1, leg-hw-set 3.7 -> 1.1,
leg-shin 2.7 -> 1.1, leg-warn 5.5 -> 2.9, ah-frame 2.8 -> 1.3, checks-asm 1.1 -> 0; but leg-edges 7.8 -> 6.8,
rs05-rebuild 6.7 -> 6.0, neck-head 4.0 -> 3.9. Small changes stop paying for the whole chain; long design iterations on a
heavy builder are dominated by that builder's own run time (rs05-body 16 runs of 13 min, foot-screws 55 min per run on the
leg-edges branch against 70 s elsewhere, shoulder-clevis-cad 27 min with stage 4 at 13 min).

### Live example

`make.py status body` in main on 2026-12-19: a knee/torso screw change rewrote
`ape-proportions/shell-pass/assembly-parts-roll-flip.json`, so 9 generators would rerun, including the arm
(`shoulder-clevis-cad` 27 min, `shoulder-shells` 14 min, `arm-shell`). `shoulder_clevis.py` also writes
`source_manifest_sha256` of that whole manifest into its output, so its output changes whenever any body part changes and
early cutoff never stops the ripple below it.

## What to do, by measured effect

1. **Narrower cache keys** (4.5 h in the updated replay): keep the import candidates under `robot/body` and hash `.py`
   without comments and docstrings. Before extending the rules, resolve head-unit determinism and the unrecorded
   `*.bom.yaml` read, and measure which tooling dependencies and JSON fields can be narrowed safely.
2. **Focus mode plus building main after landing** (14.3 h, 24 %): a worktree builds only what reads its own change and
   takes everything else from main's newest build; the full chain runs once in main after each landing (or batch of
   landings) instead of in every worktree. This is the post-submit pattern (Google TAP); landing itself can stay a
   local fast-forward/merge, with no pre-merge build.
3. **Builder speed and decoupling** (the remaining 36 h): stage-level caching inside the heavy builders, no builder
   importing another builder's script, provenance hashes out of geometry outputs, and declared section interfaces
   instead of the whole-body manifest. Not replayable from history; measure per builder when it is touched.

Not worth doing on this evidence: a central service whose job is merging identical requests (0.2 h), a global
concurrency cap (runs beside others were 10-35 % slower), function-level code dependencies (+1.0 h in the original replay),
or replacing Git branches with jj/GitButler for build time (the cost is in builds, not in merges).

## A different paradigm: components on a skeleton, the body assembled when viewed (2026-12-19)

Owner's question: should worktrees and branches exist at all? Goal: a change to one component rebuilds that component in
seconds to a minute, agents work on their parts, and the body is assembled on the fly one layer up; the dashboard shows
one body and lets you swap a part's version.

### Why branches and worktrees exist here today

Not for code review or releases. Two reasons only: builders write generated files to fixed paths under `artifacts/`
(two agents building in one folder would overwrite each other), and builders read each other's outputs through
whole-body manifests (`assembly-parts*.json`, 761 parts), so a builder in main would read half-finished work. Remove
both and a branch per task has no job left.

### How others do it (sources in the subagent surveys, checked 2026-12-19)

- **Game studios** keep content on one trunk: path-pattern exclusive locks (Perforce `+l` typemaps), one file per
  actor so people do not collide in a level, and a per-asset derived-data cache (Unreal DDC/Zen, Unity Accelerator):
  one asset change regenerates only that asset's data, shared by everyone.
- **Top-down CAD** couples parts through a **skeleton** (Creo skeleton model: interface locations and space claims in
  one place, regenerated first, every part references it) and **mate connectors** (Onshape: named frames on a part).
  Parts never read each other.
- **Pinned immutable versions, pins kept apart from the assembly**: Onshape links point at an immutable version with an
  "update available" badge; USD studio pipelines reference stable asset IDs and keep a small pin file that a resolver
  reads to pick the version (`latest`, `approved` or explicit).
- **Compose at view time**: USD references/variant sets and MuJoCo `MjSpec.attach` assemble a scene or robot from
  per-part assets in about a second; nothing upstream is rebuilt.
- **Form-fit-function rule** (PLM): a change that keeps a part interchangeable is a new version; a change of its
  interface is a breaking version and flags the parts that use it.
- **Fast part builds**: one multi-tool boolean instead of a loop of cuts, OCCT parallel/fuzzy/glue options, stage results
  cached by content, fillets once at the end, a mesh draft path (Manifold, which trimesh already uses when installed) for
  previews and point-cloud measurements, whole parts in parallel processes rather than threads.
- **Agents in one tree**: no established tool runs ~10 agents committing to trunk from one checkout; the closest tooled
  pieces are advisory path leases with a pre-commit guard (MCP Agent Mail) and Claude Code agent teams (task claims, no
  file locks, "give each teammate its own files").

### Measured here

- Per part, most builders are 1-30 s (rs05-body 2 s/part, motor-refit 3, torso-screws 3, neck-core 5, thigh-shell 10);
  the heavy ones 30-85 s/part (shell-pass 28, shoulder-clevis-cad 32, roll-flip-cad 51, shoulder-shells 69, pelvis-core
  85). L parts mirror R.
- The heavy builders are dominated by cosmetic rounding and measurements: roll-flip-cad spends about 800 s of its ~15 min
  in 377 edge-rounding calls with fallback radii; shoulder-shells measures a 181k-point enclosure; shoulder-clevis-cad
  stage 4 (13 min) and the wrist block (5 min) are built and rounded in one process with everything else.
- Coupling is through whole-body manifests, not through interfaces (live example above: a knee screw change reruns the
  arm).

### The proposal

1. **Skeleton.** One small source file (`robot/body/skeleton.yaml` or similar), owned by the body lead: link frames,
   joint axes and ranges, motor poses, mate frames (named, like Onshape mate connectors) and space claims (envelopes)
   per component. Today's equivalent is spread over `ape-proportions`, `shell-pass` and the manifests' `joints`.
2. **Component.** A folder with one build script that reads only the skeleton entries it names and its own parameters,
   and writes one part (R; L mirrored) into a content-addressed store `.cache/parts/<component>/<hash>/`
   (STEP, display mesh, mass record, mate frames), never to a shared fixed path. Two levels: **draft** (no fillets,
   mesh booleans where possible, target under a minute) on every change, **final** (exact B-rep, fillets, STEP for print
   and FEM) in the background or on request.
3. **Version.** Every successful build is an immutable version: hash, short id, source commit or working-copy hash,
   note, checks. No branches: an experiment is just another version.
4. **Body = pin file.** `robot/body/body.pins.yaml`: component -> version (or `latest`). The assembly is composed when
   viewed: place each pinned version's mesh on its skeleton frames (milliseconds); MuJoCo/MJCF composed the same way
   with `attach`. The dashboard shows one body and offers a version picker per part with "newer available" badges;
   promoting a version is a one-line pin change committed to main.
5. **Checks by layer.** Part checks (print, mass, FEM) on the version; pair checks (clearance, fit, collision sweeps)
   on (version A, version B) pairs of skeleton neighbours, cached by the pair; body checks on the pin file. A version
   swap reruns only the pairs it touches.
6. **Interfaces break explicitly.** A part that changes a mate frame or leaves its space claim produces a breaking
   version; the skeleton (or the neighbour's pin) must change with it, and the dashboard flags the neighbours, like
   Onshape's "update available". Everything else never ripples.
7. **Agents in one checkout.** Each agent leases its component folders (an Idle task claim plus a lease file; a
   pre-commit hook refuses staged paths leased to someone else), builds from its working copy into the store, and
   commits small changes straight to main under a commit lock. Shared libraries and the skeleton have one owner each.
   Worktrees stay possible for rare cross-cutting refactors.

### What it would cost and what is unproven

- The skeleton is the real work: today's builders read neighbours' geometry and the whole manifest (the per-part
  manifest replay above gave 34 wrong reuses because builders use more than they appear to). Each component has to be
  rewritten to read only skeleton entries.
- Seconds-to-a-minute holds for most parts (1-30 s/part measured) but not for the heavy shells and carriers until their
  rounding moves to the final level and their measurements move to checks. Unmeasured: draft-level times.
- Pair checks need neighbour lists in the skeleton; today's checks find neighbours geometrically over the pose set.

Suggested pilot (one section, measured before and after): the arm (shoulder clevis, shoulder shells, arm shell, hand),
coupled today to the leg through the roll-flip manifest. Done when an edit to one arm part shows in the dashboard body in
under a minute at draft level, a version can be swapped in the dashboard, and a leg change no longer rebuilds the arm.

### Pilot on the arm (2026-12-19, measured)

Built in the components-pilot worktree: `robot/body/skeleton/arm.json` (30 servo frames, 17 registered roll-case and
horn holes, 2 cover mounts, extracted once from today's body by `robot/body/components/arm.py extract`), five components
(one per stage of today's shoulder-clevis builder, R built, L mirrored), the part store
`robot/body/components/parts.py` (versions under `<main>/.cache/work/parts/`, keyed by every file the build read), the pin
file `robot/body/pins.yaml`, and the dashboard page `/body-parts.html` (body GLB with the pinned versions swapped in by
node name, a version picker per component, polling every 2 s). The builder itself is unchanged. `arm.install` supplies
the skeleton in place of the three manifest readers. The build also checks the recorded inputs for a manifest read.

| Measure | Today | Pilot (draft level) |
|---|---|---|
| Whole arm (5 stages) | 26.5 min (shoulder-clevis-cad median 1592 s) | 27 s wall, 3 parallel processes |
| One stage | stage 4: 809 s, wrist: 284 s | 6-27 s per component (forearm 6 s) |
| Nothing changed | make status + restore | 0.1 s, reused |
| Edit `HUB_R` in stage4_y.py -> visible in the dashboard | rebuild of the builder and the chain after it | 6.4 s build + 1.4 s to appear = about 8 s |
| Swap a version in the dashboard | not possible | prototype measured 13 ms for the swap after pinning; the reviewed picker applies pins on its next poll |
| Placement vs today's parts | | bounds within 0.6 mm (0.0 for stage 4 and wrist; the difference is the missing fillets) |
| Inputs from other sections | whole-body manifest, leg and torso parts | Zero leg or torso geometry files in the reviewed traces. The connector kit imports `robot/body/leg/common.py`, which reads the leg/hip configuration at import time. A change to that config can still invalidate the arm cache. |

`latest` follows builds whose recorded inputs match the current checkout. Pre-review builds lack configuration
fingerprints and remain selectable by explicit version ID. Rebuild to make a version eligible for `latest`.

Draft geometry skips 3D fillets and edge rounding; stage 4 is then not a valid solid (the page flags it).

### Finishing the arm (2026-12-19)

- **Leg settings no longer reach the arm.** The design kit's connector module imported `robot/body/leg/common.py` for
  five pure 2D/extrusion helpers, and that module reads the leg/hip configuration when imported. The arm components now
  take those helpers from `robot/body/design_kit/shape_helpers.py` (a copy; the chain builders that read connector.py or
  leg/common.py were not rebuilt for it). No arm version reads anything under `robot/body/leg/`; geometry unchanged.
- **Arm shell as a component** (`arm.shell`): `arm_shell.py` builds the five covers with Manifold mesh booleans; its body
  inputs (shoulder roll axis, elbow-case screw mounts, medial access holes, forearm nut mounts, hard cover mount design)
  are now in `robot/body/skeleton/arm-shell.json` (`arm.py extract-shell`). The original draft took 7.3 s, with all 20
  parts matching today's recorded volume and bounds. Whole arm (6 components): 28 s at draft.
- **Shoulder shells are not a component**: of everything `shoulder-shells` builds (median 14 min, 26 runs, 6.5 h in the
  replay window) only the four cover-mount M3 nut placements reach today's body; its upper-arm cover is replaced by
  arm-shell's halves and its torso shells are not in the body. A finding for its owner, not changed here.
- **Final level in the background**: a draft build starts `parts.py build ... --level final` as one detached process (two
  components at a time, one per component by a lock, log in `<store>/.final-logs/`); successful drafts still queue finals if another draft in the batch fails.
  `latest` pins prefer the current final
  version when it lands, so the page shows the draft within seconds and the rounded part minutes later.
- **Not watertight today**: the L arm covers (mirrors of R) and several stored R cover meshes are not watertight in today's
  body. The component mirrors the closed R meshes while preserving their topology and reversing face winding.

Still not done: pair checks against neighbours (today's measurements inside the builders), leases for agents in one
checkout, and the skeleton as the source today's body is built from (it is extracted from it).

### Foot components (2026-12-19, measured)

`robot/body/components/foot.py` wraps four generators unchanged: `foot.roll-servo` (foot_roll_servo.py: the ST3215
vendor-STEP members on the skeleton's transforms), `foot.plate` (foot_screws.py), `foot.coupler` (ankle_coupler_screws.py)
and `foot.shell` (foot_shell.py, Manifold meshes). Their skeletons are `robot/body/skeleton/foot-<component>.json`
(`foot.py extract <component>`). Those files hold the defined holes after snap_iface, the source rows, boot sites, and the
wheel faces, flange backs, disc radii and hub section. They also hold the shin bore radius, heel taper nodes, pad floors,
FSR sites, bond film mesh and plate slide strip. The neighbours of the rf_round_part edge jobs are kept as the classifier's
own sample cloud, cut to points within 0.85 mm of the part's non-bed edges. That cloud is 1.7 MB for the coupler and
0.6 MB for the plate. An edge that a builder edit moves farther than that finds no neighbour and is rounded.
Times: draft 15 / 15 / 37 / 16 s (servo / plate / coupler / shell), 53 s for all four in two processes; final 19 s / 5555 s /
4288 s / 18 s on a busy laptop. The foot-screws chain run took 2616 s, so parts.py now takes a section's
`FINAL_TIMEOUT_S` (foot 7200 s; it was 3600). Against the selected body (pelvis-core), all 48 final parts (8 servo, 16
plate, 10 coupler, 14 shell) are within 0.04 % of volume. The worst is the coupler washers at -0.04 %; the coupler is
-0.014 / -0.027 % (R / L, exact STEP volume against the manifest row) and the plate is 0.000 %. Bounds are within 0.007 mm.
Drafts: plate +0.033 %, coupler -0.6 % (pocket-floor and ear fillets skipped), bounds 0.006 mm. The servo case and shaft
are not valid solids in the vendor STEP either. No version reads another section's outputs or a manifest. Remaining reads
under `artifacts/` are the vendor ST3215 STEP and the base STEPs the builders edit: the TopOpt foot of ape-proportions,
its sleeves of section-build-combined and the refit coupler of motor-refit. The final rounds import
`robot/body/leg/build_upper_hip_connectors.py`, which brings in `leg/common.py`, `occ_solids.py` and the
build-upper-hip-connectors and package-complete-leg-hip configuration. A change there marks plate and coupler finals out of
date, but drafts are unaffected. Isolation: an edit to foot_screws.py, ankle_coupler_screws.py or foot_shell.py marks only
its own component out of date. An edit to foot_roll_servo.py marks the servo, plate and coupler out of date (the plate
clips its ears on the servo solids, and the coupler imports the module).

### Leg components (2026-12-19)

Six components in `robot/body/components/leg.py`, one module and one skeleton file per builder (`_leg_<builder>.py`,
`robot/body/skeleton/leg*.json`): `leg.thigh` and `leg.pitch-roll` (roll-flip Stage 4 / 5), `leg.hip-yaw`,
`leg.shin-frame` (knee-shin-screws plus the shin cover's insert holes and front lips), `leg.thigh-shell` and
`leg.shin-cover` (mesh). Geometry time, draft / final: thigh 61 / 1162 s, pitch-roll 14 / 296 s, hip-yaw 5 / 67 s,
shin-frame 79 / 2034 s, thigh-shell 27 / 59 s, shin-cover 84 / 139 s (the generators: roll-flip-cad about 1050 s,
knee-shin-screws 620-1340 s, thigh-shell 195 s, shin-cover 114 s). Memguard waits on the shared laptop added up to
45 min of wall time to a draft. The 26 component parts match today's body: final B-rep volumes equal the manifest STEPs within
0.02 %, the mesh parts equal in volume and bounds, bounds within 0.006 mm; drafts within 0.14 % and 0.007 mm (most
edges here are rounded in 2D). Skeleton values: the STS3250 transforms and defined holes, the knee case and hip-pitch
output as the vendor ST3025 STEP placed by a recovered rigid transform (1e-11 mm), the hip piece's mount values (hip
section), the arm slot floors, the shin cover's cut plane, mount sites and the ankle coupler's vertices near the side
walls, and the tracked neighbour triangles within 2.5 mm of the shin frame for its final edge jobs
(`leg-shin-neighbours.npz`, 0.6 MB). No component reads another section's geometry or `robot/body/hip-shell/`
(thigh_shell.py's hip-shell kit and leg-motion imports get stand-ins). The shin frame edits the leg's two motor-refit
STEPs and uses three motor-refit meshes (frame, knee case and knee wheel) with the skeleton's placement offset.
The thigh shell uses the leg's roll-flip thigh bracket. The shin cover uses the knee-shin-screws frame before the
cover pilots and the skeleton's front-screw bounds. The reviewed drafts took 50 s for shin-frame geometry and 66 s for
shin-cover geometry. All four cover meshes match the manifest bounds, with volume differences below 0.000001 %.
Isolation: an edit to hip_yaw_screws.py or knee_shin_screws.py marks
only its component; thigh_shell.py or leg_shell.py marks the shells and the shin frame (its holes come from there);
build_upper_hip_connectors.py marks all but hip-yaw (thigh_shell.py imports it). Left out as checks or bought hardware:
the placed STS3250 members, screws, nuts, washers, and the shell's hip, rim and containment measurements.

### Torso components (2026-12-19, measured)

`robot/body/components/torso.py`, skeleton `robot/body/skeleton/torso.json`: the pelvis core's post sites (was a read of
the hip section's `core/mounts.json`), the neck anchor pad and its insert thread (were reads of `neck-head/*.json`) and the
neck's 25 pocket cutters (boxes and cylinders recorded from `neck_core_parts.chassis_cutters`). The skeleton also records
the eight rear board holes measured on the two supplier STEPs. The component build can therefore skip the archived
electronics assembly manifest used to locate those STEPs. Five components wrap
`torso_screws.build` / `pelvis_cradle.build` with their file saves kept in memory: `torso.chassis` (with the neck pocket
cut, which today happens in neck-core), `torso.front-carrier`, `torso.rear-carrier`, `torso.cradle`, `torso.hardware`
(64 screws, washers, spacers and inserts, from the hardware sites alone). Draft / final per component: chassis 46 / 193 s,
front carrier 20 / 25 s, rear carrier 21 / 22 s, cradle 6 / 12 s, hardware 20 / 21 s; all 5 in 67 s at draft and 193 s at
final, 2 at a time (today: torso-screws 316 s plus neck-core's chassis cut, pelvis-cradle 53 s). All 72 final parts equal today's: volume within 0.01 % of the native STEP,
bounds within 0.005 mm of the manifest mesh (the chassis 0.33 mm off the manifest's coarse gmsh mesh; against today's
STEP its bounds are identical). The 14 bought parts torso-screws moves 1.5 mm back (dorsal cells, fins, insulators, IMU,
ADC) are not made parts and stay in the manifest. The chassis and legacy neck generator share the pocket cut and its
edge rounding in `design_kit/chassis_pocket.py`. Isolation: an edit to `pelvis_cradle.py` marks only `torso.cradle`, to
`torso_screws.py` the
other four; `spine_chassis.py` and `torso_carriers.py` mark all five, torso `common.py` all but the cradle.

### Neck and head components (2026-12-19, measured)

`robot/body/components/neck.py`. The neck core reads nothing of the rest of the body (skeleton `neck.json` says so); its
seven components each build part functions of `neck_core_parts.py` on the core's own geometry (`neck.servos`, `.post`,
`.lifter`, `.collar`, `.arms`, `.head-link`, `.mounts`). The head carrier's 16 measurements of supplier boards, spacers
and nuts on the shell-pass manifest (`head_holes` / `defined_holes`, call by call) are replayed from `neck-head.json`;
the 20 shell-pass rows `held_parts.py` reads are in `neck-held.json`. Draft / final: servos 23 / 27 s, post 18 / 18 s,
lifter 20 / 23 s, collar 21 / 24 s, arms 19 / 21 s, head-link 18 / 36 s, mounts 24 / 45 s, head-carrier 65 / 58 s,
heatsink-guard 5 / 9 s, head-skin 31 / 28 s, held-parts 6 / 9 s; all 11 at final in 154 s wall, 2 at a time (today:
neck-core 260 s, head-unit 104 s, held-parts 6 s). All 95 final parts equal today's within 0.075 % (the version's
0.1 mm3 rounding) and 0.012 mm. The ST3215 members are the supplier STEP's solids and are not valid solids. Left:
`neck.head-skin` reads motor-refit's head skin mesh (an npz output of another generator; npz files are not kept in Git, so
it has no skeleton place yet). The held-parts builder takes its OCC helpers from `design_kit/occ_ops.py`. The neck-collar
generator is gone (neck-core dropped `head_neck_collar`). The design kit's 2D helpers come from `shape_helpers.py` plus
a copy of `extrude_xy_to_x` for the core, and from neck-head's `common.py` for the head (as today); a stand-in
`checks.core` keeps the leg's and hip's modules out. Isolation: `held_parts.py` marks only held-parts; `head_unit.py`,
neck-head `common.py` and `head_holes.py` the three head components; `neck_core.py` the seven core components;
`neck_core_parts.py` those, the carrier and the guard.

Head-unit's differing meshes: across 18 recorded head-unit runs the carrier's STEP is byte-identical while its npz mesh
takes 4 values, with identical recorded inputs. The mesh is a function of the in-memory B-rep, not of the meshing: the
same carrier meshed in memory, from its STEP and from a BRep round trip gives 179907, 180090 and 179937 vertices, each
repeatable (parallel or serial OCC meshing, repeated processes). The head_holes measurements are identical with and
without the shared fit cache, and two fresh carrier builds here gave the same mesh. So the runs differed in the
in-memory B-rep below the STEP's printed precision, from no recorded input; not reproduced here. Meshing the STEP read
back (as the components do for their versions) would make the stored mesh reproducible.

### Hip components (2026-12-19)

`robot/body/components/hip.py`: `hip.pieces` (generator hip-pieces: R/L hip cheek shells, their screws, nuts and sleeve
sets, 12 parts) and `hip.core` (generator pelvis-core: front and back core halves, chest accent, screws, nuts, sleeve sets,
21 parts). The builder `pelvis_form.py` runs unchanged with its output folder in the build's scratch. It reads no manifest
and no other generator's output; its one input from another section, the battery cells' place from the motor-refit config
(`_cells`), is now in `robot/body/skeleton/hip.json` (also patched in the spawned process that meshes each core half);
`hip-pieces.json` holds nothing but the manifest it must not read. pelvis-core-body is not a component: it only composes
the body manifest, which the dashboard composition replaces. The core's `mounts.json` (input of the torso's chassis posts)
is not a part and is not in the store.

| Component | Draft | Final | Today (gen-cache) |
|---|---|---|---|
| hip.pieces | 55 s | 207 s | 93 s |
| hip.core | 446 s | 1745 s | 1241 s |

Geometry seconds, on a shared laptop at load 5-15 (other agents' checks); memguard waits not counted (one draft waited
64 min for memory). The shells are signed distance fields meshed by marching cubes, so there is no fillet pass to skip:
draft doubles the grid spacing (0.6 / 0.7 mm) and pools the field evaluation from 20 000 points (the builder pools from
300 000, so on the coarse grid the vertex projection ran in one process: 300 of a core half's 390 s; with the pool the
draft went from 782 to 446 s). That was still 7.4 min against the one-minute goal (grid sampling alone 172 s), so the
draft grid went to 4x the spacing (1.2 / 1.4 mm): core draft 85 s, pieces 32 s at load 10; walls come out thinner (volume
-4.0 % cheeks, -4.4 to -4.8 % core halves, -6.9 % chest accent), bounds within 0.09 mm, all watertight. At final, field evaluation took 440–570 s on the grid and about 350 s for projection per
half (peak 8.1 GB). All 33 final vertex and face arrays match the selected body's meshes exactly. At the 2x grid the draft meshes differed by up to 0.185 % (cheeks), 0.111 % (core halves) and 1.411 % (chest
accent) in volume and 0.051 mm in bounds.
Reads: pelvis_form.py, its config values, the shared fastening / hardware kit and data, the skeleton; nothing under
`artifacts/`, no motor-refit values. Isolation: an edit to pelvis_form.py marks both hip components out of date (one
builder file makes both) and nothing else.

### Sensing components (2026-12-19)

`robot/body/components/sensing.py`: `sensing.sensors` (fsr_sensors.py, 6 FSR 402 placed), `sensing.backings`
(fsr_backings.py, 6 backing discs and 6 bond layers), `sensing.pucks` (fsr_pucks.py, 6 silicone pucks). All three builders
read the contact coupon. The sensors also use the pinned manufacturer STEP. The pucks read sheet thickness and top
height from `fsr_pucks.bom.yaml`, so changes to the shared BOM schema also invalidate their stored versions.
The builders work in their study's STEP frame. The body places each STEP by its `native_step_offset_mm`
(+-8 mm in x, -12.45 mm in y at the toes), which is now in
`robot/body/skeleton/sensing.json`. Each component loads only its own builder; no fillets, so draft = final (final adds
the STEPs). Build: sensors 3.4 / 3.7 s, backings 2.2 / 2.4 s, pucks 3.3 / 3.4 s geometry (draft / final), about 10 s for
all three. Final parts equal today's: exact volume 0.000 % against `native_volume_mm3`, bounds within 0.006 mm of the
body's tessellated meshes (`ape-proportions/parts/moved`), all valid solids. Isolation: an edit to fsr_backings.py marks
only `sensing.backings` out of date.

### Round by design: the foot plate (2026-12-19, measured, T-fd4zkt)

The four slowest finals were legacy STEPs edited with boolean cuts and then rounded by `rf_round`'s greedy search (about
1,000 single fillet calls; the time goes into checking each accepted step with a 0.03 mm mesh and a STEP round trip). The
foot plate is now a new part, `robot/body/leg/foot_plate.py`: the sole slab on the old plan outline, a U round the
ankle-roll case (two flat 4 mm walls from the case faces to the tubes' ends, a block across its -x end with the cable
bore), the two boot bosses. Every profile is rounded in 2D; the fused body gets one fillet call for its concave edges and
one for its convex edges; every cutter is a solid of revolution whose mouth flares in its own profile. No search.
What made the two calls succeed: no profile corner may meet another feature within about a fillet radius (the +y wall's
step under the case panel ended 0.4 mm from the outer sleeve's rim and the clearance circle; the end block's corner landed
on the outline's corner arc; a pocket's flare reached a wall's root round). Each was removed by moving the construction,
not by smaller radii.

| R plate | today (edited TopOpt) | round by design |
|---|---|---|
| final component build | 5555 s | 19 s (geometry 12 s); draft 8.5 s |
| volume | 30 798 mm3 | 29 905 mm3 |
| edges: free sharp edges / corners (R + L) | 594 / 40 | 0 / 0 |
| check warnings, candidate set (R + L) | 722 | 23 |
| geometry: micro-edges, hub steps | 40, 8 | 0, 0 |
| walls: thinnest wall; gaps under one line | 0.087 mm; 29.7 mm2 | 0.848 mm (rim by the idler, as before); 0 |
| holes: thinnest boss wall | 0.747 mm | 0.746 mm (same rim) |
| small features under 2 lines | 5 (0.92 mm) | 4 (0.93 mm) |
| screws: engagement shortfall | 4 (case tap depth) | 4 (same stacks) |
| clearance: coupler / horn / idler | 0.084 / 0.94 / 0.94 mm | 0.092 / 0.94 / 0.94 mm |
| fit (library poses) | pass | pass |
| FEM heavy 6 kg 1.5 g, PAHT-CF: peak / p99 / p99 strength ratio / max displacement | 31.6 / 3.43 MPa / 25.7 / 0.59 mm | 19.6 / 3.07 MPa / 28.7 / 0.36 mm |

Interfaces kept: the four case sleeves, washers and screws (stacks from the same plan code), the boot bosses, inserts and
their sites, the plan outline (the TopOpt spline steps and fins made lines; the heel's rear edge runs straight to x 45.5 so
the heel boss's face stays flat over its insert, up to 0.7 mm more plate there), the slab top and bed. Changed: the walls
bear on the case faces over their whole length below the case's raised panels (+y wall top z 11.7, -y wall dips round its
panel); the -y heads sit on their washers outside the wall instead of in pockets; the medial cable bore is dia 5.4 at z 9.9
(was dia 6.0 at z 8.3) so its flared mouths clear the block's root and top rounds; the TopOpt webs and gussets are gone.
The plate skeleton is now 5 kB (holes, the old sleeve row that sets the stacks, boss sites): the rounding neighbours' cloud
is no longer needed, and the plate no longer imports `build_upper_hip_connectors.py`.

Where `rf_round`'s time goes, measured on `leg.pitch-roll` (final 369 s, 2026-12-20, two instrumented runs): 279 fillet calls in
forked children took 19 s in total (the slowest 0.25 CPU s); the 100 checks of accepted steps took 288 s, of which the STEP
round trip 192 s and the closed-mesh check at 0.03 mm 91 s. A speculative parallel search gave identical results and no
speed-up, because each accepted step chains onto the last.

## Round by design: the ankle coupler (2026-12-20, measured, T-wvyztw)

The ankle coupler is now a new part, `robot/body/motor-refit/ankle_coupler.py`, on the same recipe as the foot plate
(`robot/body/design_kit/rounding.py`): a plate from the roll horn's face to its head seat (a bar between the cheeks, an
arm to the hub, and on the horn side the whole field from the hub to the bar out to the bed face), two cheeks with 2 mm
ears round the wheel axis, the idler foot wrapping the wheel, and a web forward of the plate from x 66 into the horn
cheek. The horn ear is two layers cut from one rounded outline (round the screws; the head pockets). One concave and one
convex fillet call, then the sleeve bores. `ankle_coupler_screws.py` measures the interfaces and places the hardware as
before; it no longer reads the coupler STEP.

| R coupler | today (refit + rf_round) | round by design |
|---|---|---|
| final component build | 4288 s | 10.4 s (geometry 6.3 s); draft 5.2 s |
| volume | 9209 mm3 | 9190 mm3 |
| edges: free sharp edges (R + L) | 430 | 0 |
| check warnings, candidate set (R + L) | 536 | 42 |
| walls: thinnest wall | 0.188 mm | 0.651 mm |
| holes: thinnest boss wall | 0.644 mm | 0.447 mm at the mouth of the lower horn sleeve (0.64 from 0.4 mm in) |
| press: worst spacer support | 74.2 % | 68.3 % |
| bridge span | 37.0 mm | 38.4 mm (limit 40) |
| bed contact | 453 mm2 | 589 mm2 |
| clearance: foot plate / shin / roll case | 0.04 / 0.40 / 0.75 mm | 0.35 / 0.50 / 0.67 mm |
| fit (library poses) | pass | pass |
| assembly: slide-on along +z (p036), R and L | no contact, 0 mm3 | no contact, 0 mm3 |
| FEM p99 von Mises, PAHT-CF, h 1.2: stall / heavy / recovery / light / stance | 50.5 / 32.1 / 21.4 / 16.0 / 14.0 MPa | 52.0 / 29.5 / 19.7 / 14.8 / 13.4 MPa (stall strength ratio 1.74 -> 1.69) |

Owner approved the renders on 2026-12-20. What the construction taught:
- The first candidate ended the plate 3 mm short of the horn cheek and dropped the old web; FEM failed (stall p99 126 MPa).
  The old part carries stall torque from the horn cheek into the plate through that web (x 66-74, y 3-20, z 34-45).
  Filling the plate out to the bed face and adding the web gave 67 MPa. Sloping the cheek's bottom 7 mm down to the
  plate gave 52 MPa. A 10 mm slope gave 45 MPa but touched the roll servo's case.
- The hub slot on the flange face is one tangent chain with the ear's rim (through the slot's rounded exits). OCC rounds
  the whole chain even when the slot's own edges are kept, hence the 0.45 mm reading at one sleeve mouth.
- OCC failed one convex edge at a taper of exactly 8.0 mm and passed 6-7.5 and 8.5-9. A build can fail at one value of a
  parameter: build with the measured interfaces (not rounded ones) before running checks.
- Ears at r 10.55 (for more press support) left edges OCC could not round; they stay at r 10.5.

## Round by design: thigh, pitch-roll and shin frame (2026-12-21, measured, T-p7jf7p, T-eme73g, T-nk2bmr)

Profiled first (cProfile, final level, busy laptop): rounding was most of each build. Shin frame 1823 of 1941 s geometry,
thigh (`rf_round`) 720 of 854 s, pitch-roll 362 of 426 s. All three keep their builders; the greedy search is replaced by
`rf_round_once` (`robot/body/leg/build_upper_hip_connectors.py`): one forked fillet call for every edge the classifier
names (concave then convex where one call fails), radii from design boxes (`radii`), forced rounds where a kept mating face
would otherwise keep an edge with no job (`round_boxes`), one validation at the end. It raises when OCC fails or an edge is
left that does not bound a round, so every failure is fixed in the construction. The shin frame is new construction,
`robot/body/motor-refit/shin_frame.py` on `design_kit/rounding.py` (2D-rounded plates, pads, web, bars and lips, fused);
`knee_shin_screws.py` measures the interfaces and places the hardware on it as before.

| R part | final build, before -> after | free sharp edges | thinnest wall | worst-case FEM p99 (strength ratio) | volume |
|---|---|---|---|---|---|
| shin frame | 2034 -> 72 s (geometry 65 s) | 392 -> 0 | 0.05 -> 0.65 mm | servo stall 7.16 -> 6.41 MPa (12.3 -> 13.7) | 16 496 -> 17 182 mm3 |
| thigh | 1162 -> 98 s (draft 61 s) | 11 -> 8 (0.48 mm run-outs, T-hnzdar) | 1.20 -> 1.20 mm | heavy 8.16 -> 8.09 MPa (final ratio 10.88) | 13 990 -> 14 073 mm3 |
| pitch-roll | 296 -> 46 s (draft 15 s) | 6 -> 0 | 0.05 -> 1.05 mm | roll stall 26.10 -> 27.87 MPa (3.37 -> 3.16) | 10 780 -> 10 685 mm3 |

Candidate checks used the pose library on all three parts, alongside fit and FEM checks. The right thigh had zero
overlap across 19 exact fit pairs. Both thighs measured 1.20 mm minimum wall thickness. Each had eight free edges that
remain in the count even where they bound a round: each is 0.48 mm where the plates' lower-edge round (z 153.4) runs out
against the front key pocket's walls, which key the case's ear boss and stay sharp as mating faces (T-hnzdar asks whether
the edges check should count an edge that bounds a fillet). The thigh final's build process (cProfile, 2026-12-21, load 14)
took 49 s: 20 s even surface sampling for the classifier's neighbour cloud (`sample_surface_even`, 26 calls), 6 s loading
the definitions, 5 s volume properties; the fillets run in forked children. The owner approved landing the thigh at 98 s
with the eight run-outs (2026-12-21). The `knee-shin-screws` generator went from 671 to 57 s.
The owner approved the renders and trades on 2026-12-21. Pitch-roll p99 rose 6.8 % at the same front arm neck hot spot
(60.5, -15.9, 202.7). Neck sections changed by less than 1 % and total volume fell 0.9 %. A thinner recess flare did
not move the p99. The cause of the increase remains uncertain. The shin gained 4.2 % volume and lost the unused back
lugs. It has narrower ankle windows, a
lateral ankle pad y -9.5 .. 9.5 (was -6.5 .. 14.5), knee centre hole r 1.9, lateral knee face 0.7 mm lower on the idler
screws' head seat (the back cover's cap boss now stands off the cap sleeve's end, `thigh_shell.py cap_mount`). Bridge span
of the shin's worst flat ceiling 37.2 -> 38.0 mm (limit 40); the roll case's rear stub clears the pitch-roll slot by 0.296 mm as before.

The pitch-roll exact fit check used the assembled body before the last cut deepened the slot by 0.15 mm. The roll case
cleared by 0.15 mm across 151 poses. The R battery cradle pair timed out after 120 poses with 4.589 mm minimum clearance.
The final cut only removed material. The 0.296 mm above comes from the final pose-library clearance sweep on the
intermediate roll-flip assembly. Its 23.8 mm³ standing overlap on the right was with the obsolete thigh back hard cover,
which `thigh_shell.py` replaces in the assembled body. Both final connectors had zero free sharp edges. The left part's
highest p99 was 27.93 MPa under the heavy load.

On each shin, all 13 sleeve entry paths have 0 mm³ of press-tool obstruction. The standard 20 × 40 mm anvil
intersects the frame at 8 sites, including both front lips. Counter-face support on the 10 mm disc ranges from
78.1% to 100% on the right. Allow for local backing during pressing.

What broke the one-call fillets, each fixed by moving the construction:
- Coincident or near-coincident outlines (0.15 to 0.73 mm offsets): the shin pads' sweep r 11.4 against the plates' 11.0, a
  ring 0.3 mm inside the plate, web and bars overlapping by 0.5 mm, the thigh's insert-post block 0.73 mm from the plate end.
  The pads now share the plates' outline, the bars sit flush.
- Cusps where circles overlap: the pitch-roll stub slot and the rear centre hole (now one stadium whose end is the hole),
  the shin's pockets and centre hole (r 1.9), the thigh's windows at the post clearance (rounded windows).
- Mixed radii or mixed concave/convex corners on one tangent chain: the thigh plate rims (one convex radius 0.25 everywhere),
  its medial end (0.4; 0.35 to 0.5 all build), a chamfer crossing near the gusset round's tangent (lowered 1.2 mm).
- A sloped reflex corner (thigh slope and wall): a filling strip with its own round.
- `design_kit.shape_helpers.fillet_2d_face` rounds only a face's outer wire and silently skips line-arc corners where its
  fillet throws: windows are rounded before they are cut (`shin_frame._hole`), the foot corners cut explicitly.
- Kept edges that had no job: a mating face within the classifier's 0.3 mm kept the shin saddle's top and the pitch-roll
  slot exit sharp (`round_boxes`); a lateral knee face 0.7 mm above the idler pockets made them near-mate (the face now is
  the head seat).
- OCC segfaults inside a fillet: the call runs in a forked child.
The shin's lateral pad shows the print side of the same rule: a full-width pad spanned 54 mm, a free-standing narrow one
floated, one flush with the web and 18 mm deep bridges 38 mm.

## Faster without a redesign: hip core, hip pieces, torso chassis (2026-12-20, measured, T-ycyhm9, T-58z2mw)

Profiled before changing anything. None of the three spends its time on edge rounding, so none is redesigned and
no shape changes.

- `hip.core` and `hip.pieces` are signed distance fields meshed by marching cubes (0.35 / 0.3 mm grid: 51 M points per
  core half). About 90 % of a field evaluation was `sd_skin`, and most of that was its KD-tree query: 6 nearest of 3.4 M
  skin points. Those points form a regular (u, v) grid, and on it scipy's default median splits made each query 10-15x
  slower than sliding-midpoint splits (`balanced_tree=False, compact_nodes=False`). The nearest points and distances are
  the same. The core half's field also computed `sd_skin` three times on the same points (core_field, core_solid,
  keel_wall_sd); now once. The skin's gradient reuses the table lookups of the x and y steps (3 lookups instead of 7),
  and `print_up` reads each part's definition once per process. In one process over 120 000 grid and random points,
  field evaluation took 44 -> 11 us per point for a core half (4.0x) and 24 -> 5.5 for a cheek (4.4x). The cheek's
  first evaluation spent 18 s once on its leg-cavity raster (binary closing and opening with a 61 x 61 pixel disk); a
  disk erosion is a threshold on the exact squared distance transform, the same pixels in 0.35 s instead of 9 s per zone.
- `torso.chassis` is already rounded by construction (one fillet call per piece). The time went into two cuts made one
  tool at a time: the chassis bores, pockets and slots (84 tools, 53 s) and the neck pocket (25 tools, 14 s; it removes
  0 mm3 today). One boolean with all the tools (`design_kit.connector.cut_all`) gives the same solid in 1.0 / 0.4 s. And
  `connector.sharp_edges` now applies its position filter before measuring face normals (same edges; 33 -> 16 s over
  the chassis' 39 calls).

| Component | Final before | Final now | Draft before | Draft now |
|---|---|---|---|---|
| hip.core | 1745 s (26-29 min) | 352 s | 85 s | 31 s |
| hip.pieces | 207 s | 41 s | 32 s | 7.3 s |
| torso.chassis | 193 s (224 s in the timing run) | 96 s | 46 s | 23 s |

Wall seconds on the shared laptop at load 7-15 (hip) and 10-21 (chassis), other agents' checks running, memguard
waits not counted: 5.0x / 2.7x (hip.core final / draft), 5.0x / 4.4x (hip.pieces), 2.0x / 2.0x (chassis against the
193 s / 46 s baseline). All 33 hip meshes, final and draft, equal the stored versions vertex for vertex and face for face.
The sleeve set is unchanged. The old and new chassis solids have the same volume, area and bounds, each with 1553 faces,
3582 edges and 340 sharp edges. Both boolean differences have zero volume.
The hip.core final is still about 6 min: field evaluation over the fine grid and the projection of its vertices onto
the exact level, about 100 s each per half (measured before the raster change). Sampling only near the surface would cut the
grid cost further. The fields jump by up to 50 mm across one grid step far from the surface, so a coarse pass using
grid spacing alone could miss zero crossings. We kept the full grid to preserve mesh identity. The connector
change marks the 25 components that read `connector.py` out of date; their outputs do not change.
Store versions built from main after landing (`parts.py build`, the three at once, so hip.core's 8-worker pool took the
CPU from the other two): drafts hip.pieces 16 s, chassis 44 s, hip.core 44 s; finals hip.pieces 91 s, chassis 218 s,
hip.core 498 s. The chassis final alone afterwards: 106 s at load 15-22. All their meshes equal the previous versions.

## Build speed, round 2 (2026-12-21, measured, T-ayd6ke)

Old (main) and new (worktree) builds run alternately under memguard, CPU seconds (user + sys) because the laptop ran at
load 17-95 from other sessions' jobs:

| Build | old CPU s | new CPU s | old / new wall s (load) |
|---|---|---|---|
| hip.core draft (2 runs) | 101, 100 | 95, 95 | 39 / 36 (42 / 34), 41 / 55 (33 / 45) |
| hip.pieces final (2 runs) | 169, 166 | 133, 131 | 48 / 45, 62 / 47 |
| torso.chassis final (2 runs) | 115, 116 | 99, 98 | 141 / 92, 147 / 93 |
| hip.core final | 1817 | 1718 | 380 (22) / 464 (33) |

- `connector.sharp_edges` loads the solid into one `BRepClass3d_SolidClassifier` and `Perform`s each probe (it
  constructed one per edge). Same edges and convexity on eight stored parts; one whole-solid call 92 -> 5.2 s on the
  chassis, 72 -> 3.4 s shin frame, 29 -> 4.1 s forearm, 17 -> 1.4 s head carrier, 4.5 -> 0.7 s ankle coupler.
- `pelvis_form.mesh_field`: the projection's value and six steps in one pooled evaluation per Newton step;
  `_skin_dims` looks up each distinct height once when a chunk repeats heights. hip.core final per half: grid 92-99 s,
  marching cubes and projection 80-135 s (wall, varies with load).
- `design_kit/raster.py`: the distance-transform disk morphology, now kit code; `pelvis_form` imports it. Same pixels
  as `scipy.ndimage` closing, opening, erosion and dilation for both border values, 2D and 3D.
- All hip meshes (draft and final, 33 + 33) equal the stored versions vertex for vertex after each change; the chassis
  rows equal the stored final.
- Not fixed, measured: the neck core components each import and tessellate the ST3215 STEP (`servo_meshes`, 11 s of a
  14-17 s draft: STEP import 4.8 s); `definitions.load` deep-copies the definitions on each of about 124 reads in a torso
  build (22 ms each, 2-3 s; cProfile overstates it 8x), not worth an edit that puts every generator out of date.

## hip.core final in a minute (2026-12-21, measured, T-rfktmt)

Profile of the final on main (454 s wall, geometry 446 s, `parts.py build`): each core half 212-216 s, of it the
0.35 mm grid 78-91 s (51 M nodes) and the vertex projection about 120 s (0.92 M vertices, 3 Newton steps of 7 field
evaluations, plus one for the residual); the halves ran one after the other. Per point (one process, 300 k points):
12.6 µs on grid nodes, 28.5 µs on the shell's surface, where `outer_floor` alone was 52 % (12 `core_solid` evaluations
for its gradient on every band point; its weight is 0 on 80 % of them), the skin distance's KD-tree and `np.interp`
lookups most of the rest, the shoulder-case pocket's 68 planes 12 %.

| Change (in order) | hip.core final wall s (geometry s) | note |
|---|---|---|
| main | 454 (446) | load ~20 |
| `outer_floor` only where its weight is not 0; case pocket planes only where the box lets the pocket reach F; sorted `np.interp`; grid in full only near the level (`grid_field`); Newton steps only on vertices off the level by more than `PROJ_TOL` 1e-4 mm | 93 (85) | grid 20-25 s, projection 8-11 s per half |
| both halves at once | 62 (55) | load 11; memguard peak 9.8 GB (5.3 GB in sequence) |
| every evaluation over 64 points in the workers, `ProcessPoolExecutor` | 60 (52.5) | load 6-9 |
| each half's pool with half the cores (5 workers, not 8) | 57.8 (50.2) | load 19; peak 7.5 GB (the 454 s build: 7.3 GB) |

Drafts afterwards: hip.core 12.4-14.5 s (31 s before), hip.pieces 6.3 s; hip.pieces final 15.6 s (41 s on 2026-12-20).
The `pelvis-core` generator under `make.py` took 54 s (7.5 GB), `hip-pieces` 12 s.

Candidate checks (`--checks candidate --poses library`) on the five hip shells give the same verdicts for the previous
builder's outputs and the new ones: the cheek shells and the accent pass; both core halves fail bed (centre of mass
outside the contact hull) and overhang (floating ceilings), as before the change (pre-existing, not from this work).
Measured values agree to mesh noise (bridge span 21.76 -> 23.09 mm of a 40 mm limit, narrowest gap 0.499 -> 0.493 mm,
closest approaches within 0.004 mm). FEM passes (core halves p99 3.96 / 4.11 MPa at a 5x body-weight fall); fit has no
pairs in this scope.

- Shape against the stored versions (`cmp`: volume, bounds, two-way distance of 20 k surface samples each way): core
  halves within 0.0016 mm (p99 0.0005), volume +0.0014 / +0.0016 %; cheek shells within 0.0022 mm, +0.0004 %; drafts
  within 0.0005 mm; bounds unchanged to 0.0001 mm; every screw, nut and sleeve identical. Owner 2026-12-21: bit for bit
  does not matter, the resulting CAD does. The field values themselves are bit-identical after the `outer_floor`, pocket
  and lookup changes (checked on 1.2 M points); the band grid gave the same marching-cubes residuals (max 0.5310 /
  1.8755 mm before and after), and the differences come from the projection tolerance through decimation.
- Not taken: a direct-index lookup replacing `np.interp` is 10x faster but differs in the last bit on 477 of 28 M values,
  because numpy's C loop fuses the multiply and add; sorting the heights gave 4x with the same values. KD-tree leaf
  sizes 4-64 were all slower than 16 or equal.
- The draft hang (item 27 in the design kit): at draft the coarse pass has a few thousand nodes, evaluated in the parent,
  where a matrix product started Accelerate's threads; all workers of the next forked pool segfaulted in `cblas_dgemv`
  and `multiprocessing.Pool` waited for ever (hip.core and hip.pieces drafts killed at memguard's 1800 s).

## Round by design: the arm (2026-12-21, measured, T-d55sfd)

Where the arm's final builds spend their time (a timer around each OCC operation kind, geometry seconds on the shared laptop;
the draft skips every 3D round):

| Component | Final | Draft | Edge classification | Exact volume checks | Fillet builds |
|---|---|---|---|---|---|
| arm.forearm | 1135 s | 5 s | 974 s (225 passes) | 130 s | 71 s (506 calls) |
| arm.wrist | 329 s | 7 s | 235 s (181 passes) | 32 s | 65 s (432 calls) |
| arm.upper-arm | 105 s | 24 s | 49 s (70 passes) | 36 s | 13 s (116 calls) |
| arm.green-u | 93 s | 26 s | 17 s (47 passes) | 60 s | 18 s (44 calls) |

All four are mostly rounding. The forearm and wrist time is `_round_each`'s edge-by-edge fallback: every retry
classifies every edge of the solid again. The green U's time is mostly the fillet sanity check's exact volume (0.45 s
each, recomputed for the same input). An adaptive volume to 1e-3 (2 ppm off, 7x faster) with the input remembered,
and the edge filter applied before the face normals, took the green U from 93 to 62 s and did not speed up the
upper arm. That prototype is not landed: the parts are redesigned instead.

### The wrist block (T-4j8xsp)

`robot/body/arm/wrist_block.py` builds the block's body on `design_kit/rounding.py`; `stage4_y.py build_wrist_block` keeps
its interfaces and hardware and cuts the holes afterwards. The members are the palm foot, a ruled loft to the slab's plan,
the slab, the two stepped cover pads and four legs. One fillet call rounds every edge but the bed outline
(`round_body` now takes radii as functions of the edge's midpoint, an additive change).

| R block | today (members + `_round_each`) | round by design |
|---|---|---|
| final component build | 314-428 s (geometry 310-423 s) | 14.5 s (geometry 10.4 s); draft 5.2 s |
| volume | 7190 mm3 | 7198 mm3 (bounds identical) |
| edges: free sharp edges / corners | 94 / 5 | 0 / 0 |
| walls: thinnest wall; floor | 0.99 mm; 0.41 mm | 0.80 mm reading at an unchanged spot (0.69 mm under the back 187 nut pocket in both); 0.45 mm |
| holes: boss walls round the leg sleeves (lateral back / front) | 1.16 / 1.16 mm | 0.98 / 1.11 mm (owner approved) |
| press: worst spacer support | 47.8 % | 47.8 % |
| bed contact; elephant foot | 498 mm2; none | 537 mm2; 1.5 mm of the back pad's bed corner on the palm pocket wall unchamfered (owner approved) |
| gaps: forearm covers | 0 (touching) | 0.04 mm |
| fit (library poses), worst overlap across 17 pairs per side | 0 mm³ | 0 mm³ |
| FEM p99 von Mises, PAHT-CF: recovery / support / manipulation | 8.26 / 6.44 / 2.43 MPa | 7.78 / 5.95 / 2.23 MPa |

Owner approved the renders and both trades on 2026-12-21. What the construction taught:
- A flare whose junction edge with the foot turns from concave to convex round its loop is an edge OCC cannot round:
  the foot's front face (y -16, the palm pocket) now runs straight up to the slab's front face.
- A member flush with another and its end face crossing the other's edge rounds in one call; a member standing less than
  its fillet radii proud of a face does not. The back pad stands 0.65 mm proud of the slab's back face, so its x ends
  take 0.3 mm rounds along their whole length (a radius that changes partway along one root chain failed).
- Three tangencies in one point (a leg's side tangent to its arc, the slab's face, the slab's corner arc) failed; legs
  are built 0.5 mm past the slab's faces and cut back to them, so their outer sides end in an ordinary sharp edge.
- A 2D corner round smaller than the 3D convex round that follows it self-intersects; the slab's back corner below r 0.6
  failed for the same reason.
- The edges check's nut-pocket job takes an edge inside one nut's box; the twin wrist-nut slots span two nuts, so they
  are declared as `sharp_ok_boxes` (why: nut pocket) in `ape-proportions/build.bom.yaml`.
- Not run: `make.py` for shoulder-clevis-cad. Its upstream chain was already out of date from other sections' landings
  (8 generators), so the checks ran on a scratch copy of the body manifest with the new STEPs swapped in.

### The forearm, stage 4 (T-nskj2e)

`robot/body/arm/forearm.py` builds stage 4's body; `stage4_y.py build_stage4` keeps the interfaces and cuts the hardware
holes. Today's members fused unrounded do not round in one call, even member by member. The construction that does, in
fixed calls with no search:
- fork (cheeks and bar), then each frame, then beam and lug, each rounded alone;
- fuse and round the joins;
- cut pin A and round its mouth;
- cut the recesses and centre holes, and round their edges convex first.

On merged main (the faster `connector.sharp_edges`) today's final took 407 s with three builds running at once.

| R forearm | today (members + `_round` / `_round_each`) | round by design |
|---|---|---|
| final component build | 880-1060 s (407 s on main after the sharp-edge speedup, 3 builds at once) | 33.0 s (geometry 23.4 s) at load 7-10; draft 7.5 s |
| volume | 9749 mm3 | 9958 mm3 |
| edges: free sharp edges / corners | 127 / 8 | 0 / 0 |
| walls: thinnest wall | 0.83 mm | 0.80 mm (idler recess lobe at its rim, rounds 0.2 there) |
| holes: thinnest boss wall | 1.022 mm | 1.026 mm |
| press, minimum counter-face support / flat spacer support | 40.0 % / 38.6 % | 46.7 % / 45.8 % |
| bridge spans, idler ledge / medial frame / lateral frame | 46.37 / 19.33 / 20.65 mm | 50.82 / 48.03 / 47.97 mm (all printed on support, owner approved) |
| gap to the back / front forearm cover (horn cheek rim, sampled) | 1.56 / 1.73 mm | 0.64 / 1.54 mm (no rim bevel, no back chamfer: owner approved) |
| fit (library poses), maximum overlap | no baseline fit report in this comparison | 0 mm³ across 15 pairs per side (0.05 mm to the hand case, 0.004 mm to the elbow horn / idler) |
| FEM p99 von Mises, PAHT-CF: recovery / support / manipulation | 63.4 / 46.3 / 17.4 MPa | 59.5 / 43.4 / 16.3 MPa (with 1.2 mm cheek-bar roots instead of 2.0 / 1.5: 61.3 / 45.0 / 16.9) |

Owner approved the renders and both trades on 2026-12-21. What the construction taught:
- `unify` on the fused body left an invalid solid (+622 mm3); the members are fused without it.
- The cheeks' 4 mm 2D waist round (fan to hub) met the bar's root round; 2 mm rounds. The bar is the cheek's fan less the
  inner circle, so cheek and bar share their outline.
- The frames' profile had 0.3 mm ledges (window side 0.3 outside the disc clearance) and a pad cut 0.11 deep by the
  disc clearance; the window sides are tangent to the disc, the pads r 3.35 (3.5 touched the hand case's bulge), the back
  tine's edge tangent to its pad, the front one running down tangent into it. The frame top rose 200 -> 201.5: at 200 it
  passed 0.5 mm from the cheeks' front fan corner.
- The recesses and centre holes failed in the fork's call at any radii and in the joins' call; cut afterwards, their edges
  round convex first, then concave (`round_body(convex_first=True)`, additive). A flared cutter for a 2D outline
  (`rounding.flared_prism`, additive) did not fit the 0.49 mm idler recess; it shapes pin B's mouths.
- Both pins retain the 2.96 mm press diameter and their original axes. Pin B's teardrop roof now ends 1.7 mm above its axis, with 0.3 mm flares at both mouths.
- Pin A's bore runs 0.53 mm into the lateral front tine under the beam: its mouth is rounded in a call of its own.
- Extending the lateral frame into the idler cheek (it spans 0.32 into the cheek's x span) put the tine in pin A's line;
  not needed: there the frame lies inside the bar.
- Candidate, fit and FEM checks used a scratch body manifest with the replacement geometry. The full `make.py` chain was not run.
- `round_body` now treats an OCC exception (no parameter on edge) as a call it could not build.

### The green U, stage 2 (T-qgkfs4)

`build_stage2` keeps its construction. Its rounds are now fixed `round_body` calls (`_rbd`, skipped at draft): the body,
the rear boss, the front pad's root, and all cutter mouths in one call. Before, the mouths went through a fillet per
chain of edges, then edge by edge, twice. Two changes made the single mouth call build:
- The +y arm's head groove cutter ended 0.3 mm past the arm's inner face, so the face clipped its 0.5 mm end-corner
  rounds. It now runs 1.0 mm past (`G_GROOVE_PAST`).
- The 0.05 mm floor ring between a yaw tube bore (r 1.75) and its counterbore's floor round (r 2.1 - 0.3) takes no
  mouth round. The four tube head-end circles stay sharp: the modeled tube end at n = 19.595 mm stands
  0.040 mm above the floor at n = 19.555 mm, including the 0.020 mm gap at the case.

| Green U (R unless stated) | today | round by design |
|---|---|---|
| final component build | 93-103 s (exact volumes 60 s) | 31.9 s (geometry 24.7 s) at load 3; draft 20.6 s (was 25 s) |
| volume, bounds | 10183.6 mm3 | 10181.5 mm3, bounds identical |
| edges: free sharp edges (both sides) | 0 | 0 (8 intended: the tube ends, read as sleeve press lands; 22 soft kinks, context) |
| press support, thinnest wall, thinnest boss wall, bed contact | 91.4 %, 0.775 mm, 1.653 mm, 1178 mm2 | identical (boss wall 1.656 mm) |
| holes (both sides) | 0 slot or breakout readings | L only: the 4.2 mm head groove (sleeve OD 3.5 mm) reads as a sleeve bore wrapping 202.7 deg (slot or breakout); R reads the same mirrored groove as a head recess, and today's L read it as a sleeve bore too (273.5 deg, closed by other faces): a check misread, follow-up for the checks |
| FEM p99 von Mises, PAHT-CF, R / L: recovery / support / manipulation | 9.66 / 7.86 / 3.23 MPa; 10.07 / 7.74 / 3.22 MPa | 9.73 / 7.87 / 3.24 MPa; 10.05 / 7.77 / 3.21 MPa |
| fit (R / L) | standing gap to roll case 0.034 / 0.033 mm | 0 overlap across 18 moving pairs at 27 poses and 6 same-link pairs at standing. Gaps to roll case 0.035 / 0.034 mm and yaw case 0.125 / 0.124 mm |

Owner approved the groove change from renders on 2026-12-21. Candidate, fit and FEM ran on a scratch body manifest with
the new STEPs swapped in (as for the forearm).


### The upper arm, stage 3 (T-gjdf2a)

No fixed grouping of rounding calls rounded the old construction (plate, cheek and arm as separate members, joined
after). `build_stage3` now builds the plate, lateral cheek and medial arm as one U: an (x, z) section along y, with
roots rounded in 2D, cut to (y, z) side outlines per region (arm, plate, cheek). Above z 254.5 a plan bounds the -y
side. Every round is one fixed call (`_rbd`), and `_round_each` is gone. Three changes to the shape:
- The column leans out about 28 deg on -y and crossed the plate's -y face 2 mm up. The U's -y edge now runs 1.9 mm
  outside the column's outline at the plate top: a 0.75 mm crease at 62 deg needs 1.25 mm, plus the 0.4 mm edge.
- The medial arm's top is the plate top. The slope down under the plate left a 37 deg knife edge and the +y rim end
  0.95 mm proud of the column. Only its outer +y top corner is cut (`S3_ARM_FACET`, lower cover 1.75 mm off).
- The lateral +y pad is cut flat at z 252.3 under the plate. Above the plate underside it was a lump whose join OCC
  could not round. Keeping it whole with the outline seam at the root failed too.

Also kept from the unlanded `upper-arm-wip`: the cheek facet's top point moved to x 149.5, and the medial bosses are 2D
D-profiles inside the arm's outline (the -y one r 4.6, the +y one r 4.85). The medial pads are cut flat 1 mm past the
arm's sides, as before: whole, the -y pad ran 1.6 mm into the lower cover. Two build fixes:
- `sts_case_mesh` reads OCC's triangulation into numpy: 14 s to 1.9 s per build, the same case gaps to 1e-6 mm. The
  green U's output is identical.
- 2D offsets are refit as splines or converted to NURBS. As OCC offset curves, the part's STEP read back as an open
  shell.

| Upper arm (R and L unless stated) | today | round by design |
|---|---|---|
| component build, final / draft | 83-94 s / 24-26 s | 24-35 s / 11-15 s (geometry 18-26 / 10-13 s; load 4-14) |
| stage 3 geometry, final, one process | 67.5 s | 15.5-18.7 s |
| volume, mass (R) | 10147 mm3, 10.76 g | 10925 mm3, 11.58 g (+0.82 g) |
| edges: free sharp edges / corners | 22 / 2 | 0 / 0 (154 intended across both arms, including 144 on sleeve press lands, 8 on first layers and 2 on mating faces) |
| FEM p99 von Mises, PAHT-CF, R / L: recovery / support / manipulation | 13.63 / 11.72 / 4.71; 13.79 / 11.63 / 4.67 MPa | 11.92 / 10.16 / 4.06; 11.93 / 10.13 / 4.03 MPa |
| fit, library poses | 0 overlap | 0 overlap; L part vs its own sleeves timed out (exact overlap measured 0.000 mm3 directly) |
| standing gaps to elbow case (R / L) and lower cover (both) | 0.050 / 0.048 mm and 0.008 mm | 0.017 / 0.018 mm and 0.013 mm |
| press counter support: lateral -y / +y, medial -y / +y | 78.9 / 99.4 / 95.8 / 96.4 % | 78.6 / 87.8 / 90.3 / 89.7 % (owner approved) |
| boss walls under 2 lines (1.24 mm), both arms combined | 6 | 8 (lateral +y wall at the capped pad went from 1.325 to 0.963 mm on each arm, with 360° bore walls) |
| bed contact per arm | 313 mm2 | 312 mm2 |
| overhang: floating ceilings | 0 | 4: the medial bosses' case faces, which were also unsupported before (0.4 % of an edge read as support); printed on support (M-gvmyp5) |
| gaps: L part vs its sleeves | mesh 0.325 mm3, exact 0 | mesh 0.31 mm3, exact not measured by the check (counted as an overlap); 0.000 mm3 measured directly |

The owner approved the renders and the trades on 2026-12-21: +0.8 g per arm, the lateral +y press support of 87.8 %, and
the 0.96 mm wall over the lateral +y sleeve.
Candidate, fit and FEM ran on a scratch copy of the body manifest with the new STEPs swapped in, as for the green U.

## Build speed, last round (2026-12-22, measured, T-znanaq, T-j5fwzv)

The last five components over the design-kit limits (draft 30 s, final 60 s), profiled before editing with a wall-clock
stack sampler (cProfile garbled these builds), fixed without changing the parts: every changed component's STEPs read
back text for text the same as the stored versions (boolean differences 0), mesh parts with the same volume, bounds and
surface (0.0000 mm). Causes and fixes are design kit section 6, items 30-35.

For the five target components, the last stored versions before this round and the latest builds at review had
identical part records at both levels. All 12 final STEP files and all six NPZ files at each level (four shin covers and two head-seat screws) were
byte-identical. This preserves the geometry inputs to candidate, fit and FEM checks. A candidate run on a scratch copy
of the body manifest with these parts swapped in did not give usable scores: the legacy manifest's neighbour meshes
(cove50-strength carriers) are missing locally, so clearance, edges and fastener_motion failed on them, and
static_audit ran into the 1 h memguard limit. The one part whose mesh changed, `head_skin_back` (13 crown vertices,
deterministic), was checked against the stored one directly: fem_setup fills on the first rung in 5 s (26 087 against
26 076 nodes; at load 30 every rung had timed out, a remembered failure that was cleared), the same patch areas, and FEM
p99 von Mises 0.552 MPa back, 0.524 / 0.471 MPa front, the same for both; fit does not apply to mesh parts.

| component | before (draft / final, s) | alone after (draft / final, s) | what it was |
|---|---|---|---|
| leg.thigh | 64 / 114 (98 alone) | 24.8 / 47.5 | ear-boss sections cut from the whole STS3250 case 3x (44 s), tessellate, cloud |
| torso.chassis | 20.7 / 90 | 16.5 / 51.7 | exact volumes in `largest` (21 s), tessellate (14 s) |
| leg.shin-frame | 17.6 / 81 (72 alone) | 11.4 / 37.2 | tessellate (37 of 70 s), cloud |
| leg.shin-cover | 67 / 65 | 26.9 / 27.0 | six distance transforms (33 s), matplotlib point-in-polygon (7.6 s) |
| neck.head-carrier | 34 / 35 | 15.9 / 23.7 | `_junction` normals and distances on every edge (18 s), optimal boxes |
| leg.pitch-roll (same code) | - / 66 (3-job) | - / 35.2 | tessellate, cloud |

The head skin (`neck.head-skin`) now makes its skin from parameters (`neck-head/head_skin_profile.py`, a copy of the
assembler's generator without its collar): the motor-refit npz it read was that shell with a 4.6 mm3 range notch lying
wholly inside the neck opening head_unit cuts first. Both halves retain their recorded volume and bounds. The front npz
is byte-identical and the back has 105,506 triangles (previously 105,528). Neither draft nor final reads `artifacts/`.

Before the hand conversion below, all 37 registered components rebuilt with 3 jobs (`parts.py build arm foot hip leg neck sensing torso --jobs 3 --force`;
laptop load 9-16 from other work during the draft, 7-11 during the final). The 340 distinct part names in the stored
finals include none of the 22 printed parts in `robot/body/hand/hand.bom.yaml`. At that point the dashboard took the palms,
fingers, thumbs, bars and spools from the base body. The hand builder read the wrist block STL for its pocket, and
`arm.shell` read the hand generator's ST3215 case mesh. The table measures no hand rebuild. Seconds total (geometry):

| component | draft | final | over |
|---|---|---|---|
| arm.blue-u | 5.3 (4.1) | 14.6 (7.6) |  |
| arm.forearm | 6.3 (4.8) | 25.8 (15.4) |  |
| arm.green-u | 9.5 (7.9) | 20.9 (13.1) |  |
| arm.shell | 10.5 (7.1) | 8.4 (5.5) |  |
| arm.upper-arm | 12.5 (11.0) | 27.0 (20.5) |  |
| arm.wrist | 6.4 (4.5) | 11.5 (7.0) |  |
| foot.coupler | 7.6 (6.2) | 10.6 (6.0) |  |
| foot.plate | 9.7 (6.2) | 11.5 (5.9) |  |
| foot.roll-servo | 17.9 (13.5) | 17.6 (11.8) |  |
| foot.shell | 17.1 (15.3) | 16.8 (14.9) |  |
| hip.core | 14.7 (13.6) | 69.6 (61.9) | final over |
| hip.pieces | 6.4 (5.5) | 20.9 (15.7) |  |
| leg.hip-yaw | 6.3 (4.8) | 38.1 (31.0) |  |
| leg.pitch-roll | 16.6 (14.1) | 47.8 (41.6) |  |
| leg.shin-cover | 30.0 (26.2) | 26.8 (23.5) |  |
| leg.shin-frame | 13.6 (11.5) | 38.1 (30.2) |  |
| leg.thigh | 30.1 (27.9) | 64.3 (58.7) | draft over, final over |
| leg.thigh-shell | 23.9 (21.5) | 20.6 (18.6) |  |
| neck.arms | 6.3 (5.4) | 8.4 (5.7) |  |
| neck.collar | 7.4 (5.9) | 10.4 (7.7) |  |
| neck.head-carrier | 15.6 (13.7) | 23.7 (18.0) |  |
| neck.head-link | 6.3 (5.0) | 17.6 (14.1) |  |
| neck.head-skin | 20.7 (18.8) | 20.7 (18.7) |  |
| neck.heatsink-guard | 5.3 (3.7) | 7.3 (5.5) |  |
| neck.held-parts | 5.3 (4.2) | 6.3 (4.3) |  |
| neck.lifter | 6.3 (5.5) | 8.4 (6.3) |  |
| neck.mounts | 8.4 (6.8) | 23.8 (18.2) |  |
| neck.post | 7.4 (5.6) | 6.3 (5.0) |  |
| neck.servos | 11.5 (8.4) | 12.4 (7.5) |  |
| sensing.backings | 4.3 (2.5) | 4.2 (2.4) |  |
| sensing.pucks | 4.3 (3.3) | 4.2 (3.2) |  |
| sensing.sensors | 7.4 (4.1) | 9.5 (4.1) |  |
| torso.chassis | 18.7 (16.8) | 51.5 (40.2) |  |
| torso.cradle | 6.5 (4.8) | 9.4 (5.1) |  |
| torso.front-carrier | 10.4 (9.1) | 14.6 (9.9) |  |
| torso.hardware | 10.4 (8.6) | 11.4 (8.9) |  |
| torso.rear-carrier | 11.7 (10.3) | 11.4 (9.2) |  |

Still over in the 3-job rebuild: `leg.thigh` (draft 30.1 s, final 64.3 s; 24.8 / 47.5 s alone) and `hip.core` (final
69.6 s; 58 s alone, its two 5-worker pools take the cores the thigh and pitch-roll run beside it). What is left of the
thigh (final alone 46 s, sampled): 31 OCC `common` cuts of the STS3250 housing for the key pockets, 0.26 s each, the cost
being the boolean's setup on the whole housing (an empty section costs the same; a pre-trimmed band only took it to
0.16 s, OCC's parallel and OBB modes nothing); the edge classifier's 4 M point cloud (about 10 s, item 20: changing the
cloud changes the classification); the STS3250 STEP import (5 s); the one fillet call and its checks (5 s). `arm.blue-u`
once gave a different part record for the same version (parts.py "conflicting build"); a rebuild matched the stored
one, so its output varies from run to run (open).

## Hand components (2026-12-23, measured, T-2ptjtc)

`robot/body/components/hand.py` makes the hand a section like the others, on `robot/body/skeleton/hand.json`. Its six
components group today's 98 hand parts (R built, L the x mirror, as `hand.py build`): `hand.palm` (palms, their steel
sleeves, MCP pins, paw screws and nuts, the digit lines across the palm), `hand.fingers` (phalanges, PIP pins, four
springs), `hand.thumb`, `hand.bars` (whiffletree bars, bar pin, line pins A and B), `hand.spool` (spool and its
hardware) and `hand.servo` (the ST3215 members as the meshes hand.py makes of the supplier STEP, and the case screws).
The builder module is loaded as `hand_builder`, because the section module is `hand` to parts.py. The hand is Manifold
mesh booleans with no fillets, so draft and final build the same meshes.

Cross-section reads removed: the hand read stage 4's wrist block STL for its pocket. `hand.py stage4_outline` now holds
that read alone; `extract` writes its outline (one polygon, 3314 points) into the hand skeleton, and `install` makes
reading the wrist block mesh raise. `arm.shell` read the hand's ST3215 case mesh for its hand-case pocket: the case's
convex hull (1322 points) is now `hand_case_hull` in the arm-shell skeleton (`arm_shell._hand_case_hull`). The hand
components' `version.json` reads list only `robot/body/hand/`, their skeleton, the design kit, the hardware set and, for
the servo, the pinned supplier ST3215 STEP; `arm.shell` no longer reads the hand.

The servo members took 16 s per build: hand.py tessellated the supplier STEP vertex by vertex (design kit item 28).
`design_kit.mesh.tessellate` gives byte-identical meshes in about 3 s. As STEP solids the servo was not the part (case
volume +2.9 %, deviation 1.0 mm: the vendor's exterior solids overlap), so the component keeps the meshes and the
members' native STEPs stay with `hand.py build`.

Build, seconds total (geometry), each component alone; all six with 3 jobs take 6.8 s draft and 6.9 s final:

| component | draft | final |
|---|---|---|
| hand.palm | 4.2 | 4.3 (3.2) |
| hand.fingers | 1.2 | 1.1 |
| hand.thumb | 1.2 | 1.4 |
| hand.bars | 1.3 | 1.2 |
| hand.spool | 1.2 | 1.2 |
| hand.servo | 4.2 | 4.2 (3.3) |

At both levels, the main checkout's body manifest and the components have byte-identical vertices and faces for all
98 hand parts and 15 of 20 `arm.shell` parts. The five left covers use different vertex indexing, with 35 to 113 more
vertices per component mesh. Every triangle coordinate matches exactly (maximum difference 0 mm), so volume and
bounds are unchanged. The components make exactly the 98 manifest
parts that carry `hand` (none missing, none extra). `components/arm.py` changed, so every arm component rebuilt; each
version's part records, STEP text and npz equal its previous version.

Checks (22 printed hand parts, on that identical geometry): candidate with library poses, 5 parts fail on findings the
hand already had: `R/L_hand_bar1` a wall under one line, `R/L_palm_lower` two sleeves the press tool cannot reach, and
FEM setup on the two left palms, a failure remembered from 2026-12-16 ("did not fill within 300 s" on every rung). FEM:
19 parts pass; the three palm failures were all that remembered failure. With it cleared, all three mesh on the first rung and pass:
p99 von Mises at recovery_4kg_1p5g 1.38 MPa on both lower palms and 1.97 MPa on `L_palm_paw`, so all 22 pass FEM. Fit does not apply to mesh parts.

Isolation: all six components read the one builder `hand.py`, so any edit there marks the whole hand out of date. The
dashboard's body assembly (`/api/parts`, `body-parts.html`) lists the six hand components at final and swaps their parts
into the body. The 43 pinned components now cover 438 distinct part names across eight sections.
The dashboard compares version IDs for "newer available" so reloading the same record leaves the badge off.

## Background figures

- 45 of the 59 h ran on 2026-12-16/17; up to 7 generators ran at once; 20 checkouts ran them.
- A first look counted 20 h of reruns with byte-identical outputs and read 8.7 h of it as duplicate concurrent runs. The
  replay shows that was wrong: those runs differed in the `robot/body` folder listing (rule 2c), and only 0.2 h were
  true duplicates. Timing fields in report JSONs made more runs look different than were.
- About 25 shared files are read by 25-32 of the 34 generators (`definitions.py`, `bom_config.py`, `schema.json`,
  `materials.json`, `hardware.json`, `bodylib.py`, `relations.py`, `infra/storage/*`, `leg/common.py`, `arm/common.py`,
  `motor-refit/*`); editing one makes 2.5-3 h of serial generator time out of date. `assembly` has 27 generators
  downstream, `motor-refit` 26, `ape-proportions` 23.
- Some builders measure inside the build (the `shoulder-shells` 181k-point enclosure measurement); that belongs in
  `checks/run.py`.
