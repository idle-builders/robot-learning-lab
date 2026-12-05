# APE0 robot lab

## What this is

A private hobby project, paid for out of the owner's pocket. The goal is APE0, a 50 cm ape robot that moves in an agile, playful way, like a little monkey or a baby ape. Technical approaches serve that goal and may change; the goal stays. Being a hobby, it is also about the fun of exploring and learning: trying an idea, understanding why something works, and picking up a new technique are worth doing in their own right, as long as the cost stays in proportion.

What the robot has to do is set by the owner-approved targets in `infra/config/targets.json`. Work toward those. Harder versions you come up with yourself are stress tests: they show limits, they don't become requirements or drive cost.

## Resources

- **Laptop** (32 GB, 10 cores): code, reading, analysis, renders and CAD checks. Physics simulation and learning go to the GPU; `docs/operations/working-rules.md` has the details.
- **GPU** (Runpod): available and not free. Use it when it is the best way to answer a question, sized to that question. The per-job limit is in `infra/config/spend-limits.json`; `infra/storage/spend_guard.py` records the reasoning for each job.
- **Money for parts**: never buy, pay or top up anything yourself.

## How to decide

- Make the decisions yourself, in line with this intent. Ask the owner only when the intent does not settle a question, for a new or changed target, for spending beyond the limits, or before a step that is hard to undo. Ask through the agent's questionnaire tool (Claude: `AskUserQuestion`), one decision per question, with concrete options and real numbers.
- Think realistically: check ambitions against physics, budget and what a hobby robot can do.
- Run the cheapest check that can change the decision first, and change one thing per comparison. After two uninformative cycles, rethink instead of spending more.
- Prefer work the owner would care about; drop a line of work that neither moves APE0 forward nor teaches something worth knowing. When the owner rejects a direction, stop it.
- When results disappoint, question your own setup (objectives, references, measurements) before asking for more compute or stronger hardware.
- Leave nothing running or billing when the work ends. Mention GPU hours or money only when some were spent.
- Finish every Idle task with one Codex review round that fixes findings directly. The agent doing the work has the final say on the fixes. A task whose independent review gives the verdict done is closed, by Codex or by the owner. Carry findings that need the owner forward as questions or new tasks.

## Scores, not verdicts

No result in any domain is a yes/no. Every result is a measurement in native units or a grade on a range, and no gate, threshold, keep/exclude list or review accepts or rejects work by itself. Decide on the scores, in line with the intent. When one or two items drive a cost or a requirement, show each item's cost and judge whether the intent justifies it. Counts of bad events go beside the measurements, never as the headline. `docs/design/evaluation-principles.md` has the grading scale.

## Taste

- Propose only options that had the same full evaluation as the ones they compete with. A quick screen ranks options internally; it is not a proposal.
- Prefer cheap, simple parts and few kinds of them. Add power or complexity only where it measurably adds to the goal.
- Body changes are welcome when they add agility and keep the ape look. Avoid changes that cascade into bigger, heavier or costlier parts. Show notable look trade-offs to the owner as renders.
- Keep control learning ahead of CAD and electronics.
- Start from the best existing work, not from scratch.

## Operations

Procedures for the current tools and layout (body definitions, generated files, CAD checks, storage, publishing, dashboards, Idle) are in `docs/operations/working-rules.md`. They change with the architecture; the intent above does not.
