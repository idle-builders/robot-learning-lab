# Working rules

Operating procedures for agents in this repository. They follow the current tools and layout and change with them. The owner's intent and decision rules are in `AGENTS.md`; the procedures for one kind of work are in its skill (below).

Use Idle tasks for work planning and the active goal for the objective. The 50 cm ape-shaped robot, APE0 (formerly Cove-50), is the target; new study IDs, run IDs, schema tags and model files use `ape0`, while existing `cove50` IDs, paths and sealed model files keep their names as provenance; earlier 35 cm work is historical evidence. Microduck, Microban and Berkeley are references. Work locally in this folder; Google Colab is compute only.

The body has two leg sets, both on `main`: `st3025`, the default, and `rs05` (RobStride RS05 at hip pitch, knee and ankle pitch, with a 10S power set). `body.legs` in `robot/body/complete_body.bom.yaml` sets the default; `APE0_LEGS=rs05` before a command builds, checks or shows the other (owner, 2026-12-30; the branch `parallel/rs05` is retired). A change to a part both use (arms, hands, hip core, neck, chassis, cradle, sensing) is built and checked with both.

## Skills

The skills live in `.agents/skills/` (the Agent Skills layout Codex reads; `.claude/skills` links to it for Claude). Load the one that fits the work:

- `ape-cad`: body parts, shells, connectors, hardware, body definitions and BOM, the design checks, parts.py, CAD worktrees, the 3D Builds pages of the body.
- `ape-control`: training, replaying and evaluating policies, reward design, and how a body change reaches the controller.
- `ape-experiments`: choosing and planning the next experiment, and designing its evaluation.
- `ape-inspector`: publishing and inspecting results in the learning dashboard.

## Code, Git and records

This is a disposable learning POC. Running the workflow is the test; do not add broad test coverage. Delete abandoned experiments when useful.

Git holds versions; file names never do. Edit a file and commit instead of creating `_v2`, `-r3`, `final` or dated copies, and name files by content. Process records (reviews, authorizations, verifications, receipts, handoffs, locks, logs, input snapshots) go to the Git-ignored `.bookkeeping/` folder, not `data/`. Research is one document per topic in `docs/research/`, updated in place with results; never a note per run. See `docs/operations/git-and-bookkeeping.md`; `.githooks/pre-commit` enforces the names (`git config core.hooksPath .githooks`).

## Closing a task after one Codex review round

Every Idle task ends the same way (owner, 2026-12-04).

1. Finish the work and set aside unrelated uncommitted changes. The review scope includes staged, unstaged and untracked files.
2. From the checkout or worktree that holds the change, run `python3 infra/tools/codex_review.py TASK_ID [--note "what to look at first"]`. The command fetches the Idle brief and launches `codex exec` in the foreground. On `main` it reviews changes since `HEAD`. On another branch it reviews changes since the merge-base with `main`. Use `--base REV` to include task commits already on `main` or select a different starting point. If Idle CLI access is unavailable, pass the task brief already retrieved from Idle with `--brief-file PATH`.
3. Codex applies in-scope fixes in the working tree and commits nothing. The command saves the Fixed, Left and Checked report in the main checkout at `.bookkeeping/reviews/TASK_ID-codex.md`. The report ends with Codex's verdict on the task: `Verdict: done` or `Verdict: not done`. Read the report and inspect the edits, then keep, adjust or revert each fix. Commit and land the worktree if there is one. Move the Idle task to `submitted`, and Idle takes it to `verified`.
4. Closing: an independently reviewed task whose verdict is done is closed by Codex or by the owner (owner, 2026-12-04). With `Verdict: done`, run `python3 infra/tools/codex_review.py TASK_ID --close --outcome "what Codex fixed, what you kept or reverted, what was left"`, which closes it as `reviewer/codex`. With `Verdict: not done`, `--close` refuses: leave the task verified, add the reason as feedback, and tell the owner, who closes or reopens it. A finding that needs the owner goes into a question or a follow-up task and does not by itself make the verdict not done.

Run this command once per task, including tasks done by a Codex session. It launches a fresh Codex session and replaces the read-only `idle-reviewer`/`review` step of the Idle skills in this repository.

Idle's `review: true` refuses a close from whoever did the work, so the agent that did the task never closes it as itself. `--close` closes it as `reviewer/codex` only when a report exists with `Verdict: done`. Do not close a task under another actor's name any other way.

## Storage

The private Google Drive archive (`robot-learning-lab-archive` via `infra/storage/drive_store.py`), the local blob store, and the dashboard hold source of truth only: code and CAD sources in Git, external inputs that cannot be fetched again, and the current state the dashboard shows (the newest version of each skill with its clip) (owner, 2026-11-17). Everything else is recreated by running its script or its training when someone needs it, and is deleted at the end of the task from local disk and remote storage. Never upload derived outputs as backups. When a piece of work depends on something that cannot be recreated from a script, that is a defect: refactor it into a script plus its inputs while working on it.

Keep a lean local checkout: code, compact records and actual in-progress inputs. About 10 GB is a rough expectation, not an exact cap; preserve necessary working inputs and runtimes. Put temporary working materializations in `.cache/` or a temporary directory and evict them when the work ends. Remove unused reproducible tool installations and environments while keeping their pinned setup instructions. Do not retain historical run or design folders, locally or in object storage.

New producers must separate cheap derived output in `LAB_WORK_DIR` (`.cache/work/<run-id>/`) from retained native evidence in `LAB_EVIDENCE_DIR` (`artifacts/runs/<run-id>/`). Run them with `infra/lab storage run NAME -- COMMAND`, using `{work}` and `{evidence}` arguments or those environment variables. The wrapper records the exact command, seals completed evidence, hash-verifies private storage and evicts unchanged bulk automatically; successful scratch is disposable. Keep required inputs and compact configurations/reports outside scratch. Existing producers close one explicitly completed run with `infra/lab storage finish artifacts/EXACT_RUN` or `results_hub.py publish RECORD.json --close-run artifacts/EXACT_RUN`. Never close a run that still supplies active native inputs. `infra/lab storage sync` retries queued offloads; `clean` removes only declared completed scratch. Everything in `.cache/` is rebuildable by definition, and what nobody used for 3 days is deleted daily (`infra/storage/cleanup.py`; owner, 2026-12-28). See `docs/operations/storage-lifecycle.md`.

## Where things run

No simulation, training, evaluation rollouts or smoke tests run on the local CPU. Because Google Colab GPUs (`T4`, `L4`, `G4`, `A100`, `H100`) are included usage under the Google AI Ultra Compute Unit allowance (2,000 CUs/month), agents do not need paid-pod ceremony before running GPU smoke checks, replays, pilots, or evaluations: launch them via `.venv-colab/bin/python` (`infra/compute/colab_infra.py` / `control/**/compute/launch*.py`) whenever useful, keep `infra/storage/spend_guard.py` as a lightweight reflection on the question and target, and rely on `hard_deadline_s` plus automatic `/unassign` so no runtime stays assigned. Local work is code, reading, and analysis or renders of traces that already exist. Historical notes that describe "local CPU" checks are provenance, not a procedure to repeat. CAD verification (static FEM and kinematic collision sweeps) is the exception: it runs locally under `infra/tools/memguard.py` (see `ape-cad`).

Never create, install or relaunch background Colab watchdogs or provider-polling services (launchd, cron, systemd, detached polling loops, persistent retry timers). Use provider-side/runner deadline expiry (`hard_deadline_s`) with VM self-unassignment and bounded foreground checks for status. On HTTP 429 / `rate_limited`, stop and honor `Retry-After` or the stated reset window; never change networks, credentials, accounts or routes to evade a limit. Stop querying a job once it is terminal, run one monitor per resource, and check `launchctl list` and live processes during cleanup.

## Dashboard and body pages

The robot learning dashboard is `http://127.0.0.1:8805/` for policy training, learning, perception, motion control and planning, on the evidence database `data/results.sqlite`. The robot body is shown on private Claude 3D Builds pages, one per section, reached from the [APE0 body map](https://claude.ai/artifact/7DJtkWthZi1qK9f8woB4F2) (owner, 2026-12-24: the design dashboard is retired); whoever changes the body updates them as part of that change, before landing: `robot/body/bom/pages_3d.py update`, publish, `done` (owner, 2026-12-24; `ape-cad`, step 7). The dashboard prioritizes human readability: concise findings, labeled native-unit measurements, inspection controls and expandable technical detail. New evaluators may write native reports, traces and selected media, but never a presentation HTML page or per-run gallery; extend the shared widget in `infra/dashboard/ui/` when a display pattern recurs. Do not open a browser tab or Codex panel automatically for each run; give a stable dashboard link when a person asks to inspect, both the local link and its tailnet twin on `https://tgs-macbook-pro.tailbe79cc.ts.net` (same path; the owner opens it from the iPad). Details are in the `ape-inspector` skill and `docs/operations/results-hub.md`.
