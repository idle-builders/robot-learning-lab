# APE0 agent skills

One folder per skill, in the [Agent Skills](https://agentskills.io) layout (`SKILL.md` with `name` / `description` frontmatter, optional `references/`). Codex reads `.agents/skills/` directly; `.claude/skills` is a symlink to it for Claude Code. Edit skills here only.

| Skill | For |
|---|---|
| [ape-cad](ape-cad/SKILL.md) | body parts, shells, connectors, hardware, body definitions and BOM, design checks, make.py, CAD worktrees, design dashboard |
| [ape-control](ape-control/SKILL.md) | training, replaying and evaluating policies (WBC, PPO, BC), reward design, body changes reaching the controller |
| [ape-experiments](ape-experiments/SKILL.md) | choosing and planning experiments, evaluation design, learning materials |
| [ape-inspector](ape-inspector/SKILL.md) | publishing and inspecting results in the learning and design dashboards |

A skill holds the procedure for one kind of work. The owner's intent is in `AGENTS.md` and the general rules in `docs/operations/working-rules.md`, which every agent already reads: do not repeat them here. Run history and findings belong in `docs/research/`, not in a skill.
