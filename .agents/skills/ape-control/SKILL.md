---
name: ape-control
description: Train, replay and evaluate APE0 control policies in robot-learning-lab — the whole-body controller (WBC), MJLab PPO and BeyondMimic tracking, Robomimic BC, reward design, GPU training runs, parallel-rollout evaluation, and how a body change (geometry, joints, mass, actuators, contacts) reaches the physics model and the controller. Use for any control, training or sim-to-real question.
---

# APE0 control learning

## Status: the training system predates the BOM body

The physics model (`robot/model/current-model.json`, the R3 body) and the policies in `control/` were built before the printed body, the motor refit and the BOM body definitions. The model is generated from the Oct-26 electronics scene, not from the body manifest, and its joint ranges and actuators are not the body's (Idle `T-6s22d8`: generate the model and controller inputs from the BOM body). A rework of how APE0 is trained is planned around the WBC and the BOM-generated model (Idle `T-s92j9q`). Until then:

- treat the R3 model and its policies as an experimental training body, not as APE0;
- never take joint ranges, masses or actuators from `robot/model/` as body constraints; the body definitions (`robot/**/<builder>.bom.yaml`, `joints:`) are the source;
- a checkpoint name or a successful old replay shows nothing about the BOM body.

## Where things are

- **WBC**: `control/wbc/` ([README](../../../control/wbc/README.md), `PLAN.md`, Idle root `T-xjjwrs`). MJLab BeyondMimic tracking (`tracking.py`), the motion library and tapes (`agility/`), the obstacle world (`parcour.py`), Google Colab GPU launch (`compute/`, via `.venv-colab/bin/python` and `infra/compute/colab_infra.py`) with Google Drive archive/transport (`infra/storage/drive_store.py`), `registry.json`.
- **Older per-skill policies**: `control/skills/registry.json`, `profiles.json` (R3, 2026-10-26 to 10-30).
- **Native evaluators and audits**: `control/common/mjlab_ape/` (`evaluate*.py`, `audit_self_contacts.py`).
- **Targets and limits**: `infra/config/targets.json` (approved targets, scoring, held-out motions), `infra/config/spend-limits.json`; `infra/storage/spend_guard.py` records a lightweight reflection before each Colab GPU job.
- **Ape movement videos with 3D joints** (Idle root `T-ngbvs4`): `control/ape_movement/` ([README](../../../control/ape_movement/README.md): phases, how to run each, every experiment).
- **Findings so far**: [low-level control research](../../../docs/research/low-level-control.md).

## Reward design is a design loop

Most APE0 WBC setbacks so far were reward failures: wide widths that make the remaining error free, joint means that hide one straight knee, no joint-velocity or foot term, and terminations that make flight risky. When a policy survives but avoids what its reference asks for, suspect the reward before the body, actuators, simulator or GPU budget. Do not recommend hardware changes until a reward that asks for the behaviour shows the hardware is the limit.

Before launching a full training fit:
- read each term's logged fraction of its weight (above about 0.9 means no gradient);
- push degraded copies of the reference through the reward (straighter knees, lower feet, half speed, no flight);
- check each width against the current error;
- check that every quality of the reference has a term that sees it;
- price regularisers and terminations against the dynamics wanted.

Then iterate one change per run, logging per-term values, adaptive widths and native-unit motion measurements. Keep the change only when the motion moves toward the reference. Details: [reward design](references/reward-design.md).

## Run the smallest discriminating lesson

1. Check the actual post-reset physical state and compare the policy with a zero-action or teacher baseline. Define the observed outcome before optimizing: displacement, swing and contact, support, effort, recovery.
2. Change the one variable being investigated, with the existing native trainer. Record body, task, data and checkpoint hashes, command and reset distributions, physics and control timesteps, seed and resolved config.
3. In a fresh process, reload the checkpoint and run the native closed-loop evaluator on reserved starts and held-out motions. A training reward, finite loss, exported ONNX or pose-only replay is not improved control.
4. Keep compact native reports, traces and decisive failure clips; keep the strongest replayable checkpoint per body and interface with its baseline; drop inferior checkpoints' bulk after review. Publish through `ape-inspector`.

Before a GPU job, pin the installed package closure (Torch, Triton, Warp, MJLab) and construct, reset and step the exact CUDA task once; for video, attest EGL (`MUJOCO_GL=egl`) and decode a real MP4 from the task. Because Google Colab GPUs are included usage under the Google AI Ultra allowance, feel free to run quick GPU smoke checks, closed-loop replays, and short pilots early whenever they help answer a question faster. Keep changes one variable per run, and after two uninformative cycles on one hypothesis, get an independent diagnosis and read primary papers or upstream code instead of repeating the same variant. Prefer upstream mechanisms that fit: MJLab with RSL-RL PPO for velocity and posture, MJLab BeyondMimic tracking for references, Robomimic BC for narrow acquire / place lessons. Authored trajectories are labelled teachers or baselines, never learned policies.

More: [native workflows](references/native-workflows.md), [learning methods and failure diagnosis](references/learning-methods-and-failure-diagnosis.md), [training environment and loop](references/low-level-training-environment.md), [interfaces and skill composition](references/interfaces-and-gates.md).

## Evaluate across all motions

The lead agent coordinates the skill tracks and assigns individual training and independent challenges to agents through Idle. Evaluate progress qualitatively from observed motion, adaptation and recovery, including how and where behaviour degrades. Judge every run, reward change and design change by agility across all motions, as `targets.json` scores it: distributions over every evaluated motion plus motions the controller has not trained on. Keep distance, timing, contact and motor measurements as evidence, not binary training scores or promotion thresholds; preserve historical frozen scores as provenance.

Across parallel simulation, aggregate native-unit measurements into distributions and command-error accuracy curves by condition, paired with requested-horizon coverage so early falls do not disappear. Count world slots, episodes, independent start families, simulator transitions, optimizer updates and distinct policies separately. Keep early terminations and unrecovered events in view, and describe representative and severe trajectories in words.

## When the body changes

1. Identify which layer changed: visual mesh, collision shape, joint frame or axis, mass and inertia, transmission, actuator law, sensing or control timing. A visual mesh alone changes no contacts or inertia (it can still change camera observations).
2. Reconcile joint names, limits, neutral offsets, observation layout and actuator order with the saved policy. Never drop a tensor column and assume a transferred controller; map surviving joints explicitly and report new or missing channels.
3. Compare the same saved actor on the old and new body under matched conditions, then a bounded continuation only when the comparison raises a useful learning question. Change one consequential factor at a time.
4. Feed an observed limitation back to CAD as one measured question (via `ape-cad`), not a polish of the whole body.

Keep catalogue rated / stall / no-load points apart from identified torque-speed, impedance and thermal duty; the DC-motor approximation and rail sweeps are sensitivity models, not measurements. Choose randomization ranges from measured uncertainty, narrow around identified models. Details: [body contract](references/body-contract.md), [dynamics and identification](references/dynamics-and-identification.md), [current model](references/selected-model.md).
