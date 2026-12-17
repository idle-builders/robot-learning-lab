---
name: ape-experiments
description: Plan and assess robotics experiments in robot-learning-lab toward APE0 — choosing the next experiment, turning a question into a discriminating comparison, interpreting a result, or turning a learning material or paper into work in Idle. Route training execution to ape-control, body and CAD work to ape-cad, publishing to ape-inspector.
---

# APE0 experiments

Read the active goal and the relevant Idle tree before choosing work; search existing tasks and decisions before adding any, and update unfinished goals instead of multiplying task lists. New exploration ideas outside accepted scope start `proposed`. A planning request does not by itself authorize running experiments or provisioning compute.

Historical 35 cm policies and G1 / Berkeley / Microduck / Microban results are references. G1 / Berkeley Arena / GR00T reference work was dropped ([landscape and references](../../../docs/research/landscape-and-references.md)). Perception and high-level behaviour work is paused; results are in [perception and sensing](../../../docs/research/perception-and-sensing.md) and [high-level behaviour](../../../docs/research/high-level-behaviour.md). Keep control learning ahead of CAD and electronics, and derive mechanical questions from a task failure or a capability need.

## Turn a question into a discriminating experiment

State the capability being improved, the current failure evidence and one hypothesis. Choose the clearest comparison that can change a decision, for example the unchanged policy on the old and new body, or synchronous against delayed actions with the same policy. Because Google Colab GPU hours are included usage under the Google AI Ultra allowance (2,000 CUs/month), running short GPU smoke tests, closed-loop replays, pilots, or multi-seed checks is low-friction and encouraged whenever it answers a question faster than offline analysis. Still avoid building a new framework when existing upstream trainers and repository probes cover the question, keep comparisons one-variable-at-a-time, and inspect the reward first when a learned policy survives but avoids what its task asks for (see `ape-control`).

Before running, write into the Idle task's plan:

- baseline and changed factor, with the exact body, checkpoint, controller and data identities;
- what the actor observes and emits: frames, units, timing, normalization, history, privileged training inputs against deployable inputs;
- training cases against held-out motions and starts; the physical outcome measured, failure measures and a negative control where it discriminates;
- a bounded run and the evidence that would lead you to continue, change direction or keep the baseline (a judgement, not an automatic cutoff); the reference values and where each comes from; the regression size you would consider meaningful, declared before the comparison;
- teacher provenance, reward terms with physical meaning and shortcut checks, randomization intervals with their source, and the bounded runtime hours.

Organize each skill into short smoke, pilot and fresh replay cycles; smoke tests are short GPU jobs on Colab. After two uninformative cycles on the same setup, get a fresh adversarial diagnosis and check primary papers or upstream code instead of repeating the same variant, and record the changed hypothesis in Idle. Keep individual jobs bounded so no runtime stays assigned when done.

For simulation-world decisions, compare the world with a working upstream humanoid recipe and trace motor and contact credibility, perturbation recovery and useful sustained experience per GPU hour. Photorealism, raw transitions per second or thousands of parallel worlds are not improved control by themselves.

## Classify results before recording them

Distinguish a proposal, static or source inspection, offline replay, fresh closed-loop simulation and physical measurement. Label scripted references, BC / imitation and reward-trained RL accurately. A saved checkpoint, plausible video, scalar reward or low loss is not the task outcome. Grade each relevant dimension (motion quality, contact and support, motor duty, robustness across conditions, recovery, interface completeness) on the 0-5 distance-to-viable scale of the [evaluation principles](../../../docs/design/evaluation-principles.md), without averaging. When a result falls short of a reference value, ask whether the solution or the requirement is wrong, record both, and put a requirement change to the owner. If a required check cannot run, report it as not run with its missing prerequisite. Findings go into the matching topic document in `docs/research/`, updated in place. More: [evidence and evaluation](references/evidence-and-evaluation.md).

## Incorporate a learning material

The HTML files in `docs/learning materials/` (Git-ignored, local only) are preparation notes with much of their text inside JavaScript arrays: extract the visible and structured text without executing embedded code, and keep each claim's source and section. Turn a relevant principle into a concrete APE0 question; verify original papers or pinned official code before relying on model capabilities, vendor specifications or rates. Do not raise company claims or fleet-scale architecture to requirements for this project.
