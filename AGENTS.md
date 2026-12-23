# APE0 robot lab

## What this is

A private hobby project, paid for out of the owner's pocket. The goal is APE0, a 50 cm ape robot that moves in an agile, playful way, like a little monkey or a baby ape. Technical approaches serve that goal and may change; the goal stays. Being a hobby, it is also about the fun of exploring and learning: trying an idea, understanding why something works, and picking up a new technique are worth doing in their own right, as long as the cost stays in proportion.

What the robot has to do is set by the owner-approved targets in `infra/config/targets.json`. Work toward those. Harder versions you come up with yourself are stress tests: they show limits, they don't become requirements or drive cost.

## Resources

- **Laptop** (32 GB, 10 cores): code, reading, analysis, renders and CAD checks. Physics simulation and learning go to the GPU; `docs/operations/working-rules.md` has the details.
- **GPU** (Google Colab): GPU hours are included usage via the Google AI Ultra Compute Unit allowance (2,000 CUs/month). Use Colab GPUs freely and early whenever simulation, training, replay, evaluation, or a quick smoke check helps answer a question or move APE0 forward, while keeping individual jobs bounded (`infra/config/spend-limits.json`) and recording a lightweight reflection (`infra/storage/spend_guard.py`).
- **Money for parts**: never buy, pay or top up anything yourself.

## How to decide

- Make the decisions yourself, in line with this intent. Ask the owner only when the intent does not settle a question, for a new or changed target, for spending beyond the limits, or before a step that is hard to undo. Ask through the agent's questionnaire tool (Claude: `AskUserQuestion`), one decision per question, with concrete options and real numbers.
- Think realistically: check ambitions against physics, budget and what a hobby robot can do.
- Prefer simple, one-variable-at-a-time comparisons and run quick Colab GPU smoke checks or short pilots whenever they give faster or clearer feedback than offline analysis; after two uninformative cycles, rethink the setup instead of repeating the same loop.
- Prefer work the owner would care about; drop a line of work that neither moves APE0 forward nor teaches something worth knowing. When the owner rejects a direction, stop it.
- When results disappoint, question your own setup (objectives, references, measurements) before asking for stronger hardware.
- Remove your worktree once its work has landed or been dropped (`python3 infra/tools/worktree.py remove NAME`).
- Leave nothing running or unassigned when the work ends. Mention GPU hours or Compute Units only when a GPU job ran.
- Finish every Idle task with one Codex review round that fixes findings directly. The agent doing the work has the final say on the fixes. A task whose independent review gives the verdict done is closed, by Codex or by the owner. Carry findings that need the owner forward as questions or new tasks.

## Taste

- Propose only options that had the same full evaluation as the ones they compete with. A quick screen ranks options internally; it is not a proposal.
- Prefer cheap, simple parts and few kinds of them. Add power or complexity only where it measurably adds to the goal.
- Body changes are welcome when they add agility and keep the ape look. Avoid changes that cascade into bigger, heavier or costlier parts. Show notable look trade-offs to the owner as renders.
- Keep control learning ahead of CAD and electronics.
- Start from the best existing work, not from scratch.

## Operations

Procedures for the current tools and layout (body definitions, generated files, CAD checks, storage, publishing, dashboards, Idle) are in `docs/operations/working-rules.md`. They change with the architecture; the intent above does not.
