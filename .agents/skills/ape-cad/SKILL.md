---
name: ape-cad
description: Design, change, check and publish APE0 body parts in robot-learning-lab — section builders, printed shells and connectors, screws and hardware, the body definitions (<builder>.bom.yaml), the BOM and assembly order, the design checks (robot/body/checks/run.py, FEM, fit, sweeps), make.py, CAD worktrees, the joint bank and the design dashboard. Use for any mechanical, CAD or hardware work on the body.
---

# APE0 CAD and body work

The robot is the sum of the parts its body definitions declare (`robot/**/<builder>.bom.yaml`). The body manifest and the study that shows it are declared once, in `body:` of `robot/body/complete_body.bom.yaml`, and every tool reads them through `robot/body/bom/bom_config.py` `body()` / `body_manifest()`. A design change is a change of the definitions and their generators, recorded in Git and Idle; there is no separate selection file. Being in the body does not imply physical or learned-control qualification.

## The design loop

1. **Find the work.** Read the section's Idle task. If the owner points at dashboard feedback, list it with `.venv/bin/python infra/dashboard/results_hub.py design-feedback --open` ([design feedback](references/design-feedback.md)).
2. **Work in a worktree.** `python3 infra/tools/worktree.py add NAME`; main stays for small doc edits. Build what you need with `.venv/bin/python -B robot/body/bom/make.py TARGET` after `make.py status TARGET`; never copy artifacts between checkouts or run chain steps by hand ([worktrees and make](references/worktrees-and-make.md)).
3. **Design from the kit.** Shells and connectors follow the [design kit](../../../docs/design/design-kit.md) (calm closed parametric shells on the arm-shell recipe; two-sided U / H / I / Y connectors with rounded corners), built on `robot/body/design_kit/`. Show where a candidate departs from it, and add newly approved or rejected patterns to it.
4. **Declare it.** Every part, screw, builder step, assembly step and per-part check setting lives in the builder's own `.bom.yaml`; never edit files under `robot/body/bom/` for a design change. Then rerun `robot/body/bom/build.py`, the assembly check and the bom check, and work down the findings that name your file ([body definitions](references/body-definitions.md)).
5. **Check it, scoped to what changed.** Every heavy job runs under memguard with a timeout, in the background:
   `python3 infra/tools/memguard.py --timeout-s 900 -- .venv/bin/python -B robot/body/checks/run.py --parts NAME --checks light`
   Iterate on `light` (15-20 s warm); before showing a candidate run `--checks candidate --poses library`; run `fit` and `fem` once on the candidate you intend to show; the whole body runs once before release to print ([checks](references/checks.md)). Several jobs may run in parallel; memguard schedules them within the laptop's memory.
   Build the changed component at draft and final (`robot/body/components/parts.py build COMPONENT --level final`) and note its seconds. A final over about a minute or a draft over about 30 s is a design defect: profile it, find the cause in the kit's [build time](../../../docs/design/design-kit.md#6-build-time) list and fix it, and add any new cause to that list.
6. **Show the owner** a candidate only together with its findings (measurements in native units, worst cases, counts of bad events, draft and final build seconds) and renders of any notable look trade-off.
7. **Publish** from the main checkout: `robot/body/bom/publish_body.py [--study ID] --publish`, from the definition's `study` block (sections come from the parts' `section`). Before landing, show a worktree's study with `publish_body.py --study ID --preview` in the worktree (its own dashboard on a free port, local and tailnet links printed). Never hand-edit a publisher. See [design dashboard](../../../docs/operations/design-dashboard.md).
8. **Land.** Commit, then `python3 infra/tools/worktree.py land` from the worktree. Set any feedback item you addressed to `Status: addressed: <commit>`.

Use a fresh agent for each CAD step instead of resuming a long one.

## Claude 3D Builds

`robot/body/bom/build_3d_page.py` turns any section into a private 3D Builds page the owner can turn, measure and comment on, with a quick joint sweep: [review pages and concepts](references/claude-3d-builds.md). The definitions stay the source and the design checks decide.

## Hardware

All hardware (parts, screws, prints, purchases, assembly) starts from the generated BOM and assembly order: [robot/body/bom/README.md](../../../robot/body/bom/README.md) (`BOM.md`, `ASSEMBLY.md`, `findings.json` in `.cache/work/bom/`). Supplier and part numbers come from a repository source or stay `unknown`, never guessed. Drafting aids that never edit a definition: `robot/body/checks/assembly_seed.py propose` (assembly steps) and `robot/body/standard-hardware/propose_specs.py` (hardware specs).

## Joint bank

`robot/actuators/joint-bank/records/*.json` holds actuator and joint options from earlier studies, as reading material (the `bank.py` tool, its guide and the finished studies are in Git history, commit `427b0e980`, `studies/cove50-joint-bank/`). A record's `source_only` means no banked CAD. Carry an option's measured failures and unknowns forward; it becomes part of the body only through a builder and its definition.

## Frame and units

Manifest frame: +X is the R_ joint side, −Y the face side, +Z up; millimetres. Joint ranges come from the definitions' `joints:` (`robot/body/bom/bom_config.py`), never from the training model under `robot/model/`, which predates the BOM body.
