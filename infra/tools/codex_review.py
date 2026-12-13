#!/usr/bin/env python3
"""One Codex review round for a finished task: Codex reviews the change and fixes what it finds, in place
(owner 2026-12-04: every task is reviewed by Codex, Codex fixes directly, one round, then the task's own session has
the final say and closes it).

  python3 infra/tools/codex_review.py TASK_ID [--base REV] [--note TEXT] [--model M] [--brief-file PATH]
  python3 infra/tools/codex_review.py TASK_ID --close --outcome TEXT   # after the final say: verified -> done

Run by the session that did the task, from the checkout or worktree that holds the change, once the work is done
and before closing the Idle task. The change under review is everything since BASE (default: the merge-base with
main; in main itself, HEAD) plus uncommitted edits. Commit or stash anything unrelated first: Codex reviews the
whole working tree diff.

Codex gets the task brief (`idle show TASK_ID --brief` or a previously retrieved brief), the diff scope and the
repository rules. It edits files to fix what it finds and commits nothing. The launcher saves the review report
to .bookkeeping/reviews/<TASK_ID>-codex.md in the main checkout and prints the report and the resulting Git
status, so the session can keep, adjust or revert each fix, commit and close the task.

--close: Idle's `review: true` lets only someone who did not do the work close a verified task. Owner 2026-12-04:
a task reviewed independently with the verdict done is closed by Codex or by the owner. So after the session's
final say, commit and `submitted` (Idle moves it to verified), this closes the task as reviewer/codex with the
session's outcome, but only when the report's last verdict line is "Verdict: done". Otherwise the task stays
verified for the owner.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROMPT = """You are the reviewer for Idle task {task} in the APE0 robot lab repository ({root}).
The task's session finished its work and calls you for the one review round before it closes the task.

Your job: review the change against the task's goal and the repository rules, and FIX what you find directly in
the working tree. Do not just report findings: edit the files. Keep fixes inside the task's scope; anything
outside it, or a fix that needs a decision from the owner, spending, GPU, simulation or training, goes in the
report as "left" with the reason instead.

Rules:
- Read AGENTS.md and docs/operations/working-rules.md first, and any applicable skill under .agents/skills/.
- Scores, not verdicts: describe findings as measurements and consequences, not pass/fail.
- Commit nothing, do not switch branches, do not push, do not change Idle task status. The task's session decides
  what to keep and closes the task.
- Nothing on the local CPU that the rules send to the GPU (no simulation, training or rollouts). CAD checks under
  infra/tools/memguard.py are allowed when a finding needs one to confirm a fix.
- Small, surgical edits. Do not reformat or rewrite what is fine.
- Weigh relevance (owner 2026-12-07): spend the round on what would stop the goal, such as a part that cannot be
  built, assembled, mounted or carry its load, a wrong measurement or claim, or a break with an owner decision. A
  small reading the study already states as a limitation, or one only a print can settle, is a line in Checked,
  not a finding, and does not make the verdict "not done".

The change under review: commits {base}..HEAD on branch {branch}, plus uncommitted edits.
  git log --oneline {base}..HEAD
  git diff {base} --
  git status --short --untracked-files=all
Read the untracked files in the task's scope directly, since git diff omits them.
{note}
Task brief:
---
{brief}
---

Return the Markdown report as your final message with three sections. The launcher saves it in the main checkout.
1. Fixed: each finding, its consequence, and the files/lines you changed.
2. Left: each finding you did not fix and why.
3. Checked: what you looked at and found fine, in one or two lines.
End with exactly one last line, your verdict on the task as a whole after your fixes:
  Verdict: done        (the task's goal is reached; anything left is outside its scope or a question for the owner)
  Verdict: not done    (followed by what keeps the goal from being reached)
"""


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def report_path(cwd: Path, task: str) -> Path:
    """The main checkout's .bookkeeping, also from a worktree."""
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd)).parent
    return common / ".bookkeeping" / "reviews" / f"{task}-codex.md"


def verdict_of(report: Path) -> str:
    found = re.findall(r"^\W*Verdict:\W*(not done|done)\b", report.read_text(encoding="utf-8"), re.I | re.M)
    return found[-1].lower() if found else "missing"


def close(task: str, outcome: str | None, ap: argparse.ArgumentParser) -> int:
    if not outcome:
        ap.error("--close needs --outcome")
    report = report_path(Path.cwd(), task)
    if not report.is_file():
        sys.exit(f"no Codex review report at {report}: run the review round first")
    verdict = verdict_of(report)
    if verdict != "done":
        sys.exit(f"Codex's verdict is {verdict!r}, not 'done': the task stays verified for the owner to close or reopen")
    result = subprocess.run(["idle", "task", "--id", task, "--status", "done", "--by", "reviewer/codex",
                             "--outcome", f"{outcome} (Codex review: {report.name})"], capture_output=True, text=True)
    print((result.stdout or result.stderr).strip())
    return result.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", help="Idle task id, e.g. T-abc123")
    ap.add_argument("--base", help="review commits after this revision (default: merge-base with main, or HEAD in main)")
    ap.add_argument("--note", default="", help="what the reviewer should know or look at first")
    ap.add_argument("--model", help="Codex model (default: the one in ~/.codex/config.toml)")
    ap.add_argument("--brief-file", type=Path, help="read a task brief previously retrieved from Idle")
    ap.add_argument("--close", action="store_true", help="close the verified task as reviewer/codex (after the final say)")
    ap.add_argument("--outcome", help="with --close: what Codex fixed, what was kept, what was left")
    args = ap.parse_args()
    if not re.fullmatch(r"T-[a-z0-9]+", args.task):
        ap.error("expected an Idle task id such as T-abc123")
    if args.close:
        return close(args.task, args.outcome, ap)

    root = Path(git("rev-parse", "--show-toplevel", cwd=Path.cwd()))
    branch = git("rev-parse", "--abbrev-ref", "HEAD", cwd=root)
    revision = args.base or ("HEAD" if branch == "main" else git("merge-base", "main", "HEAD", cwd=root))
    base = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}", cwd=root)
    if not git("diff", base, "--stat", "--", cwd=root) and not git("status", "--porcelain", cwd=root):
        sys.exit(f"nothing to review: no change since {base}")

    if args.brief_file:
        brief = args.brief_file.read_text(encoding="utf-8").strip()
    else:
        if not shutil.which("idle"):
            sys.exit("idle CLI not found. Supply the task brief with --brief-file PATH.")
        result = subprocess.run(["idle", "show", args.task, "--brief", "--by", "reviewer/codex"],
                                cwd=root, capture_output=True, text=True)
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            sys.exit(f"Could not read the Idle brief for {args.task}. Supply it with --brief-file PATH.\n{detail}")
        brief = result.stdout.strip()
    if not brief:
        sys.exit(f"The Idle task brief for {args.task} is empty.")

    report = report_path(root, args.task)
    report.parent.mkdir(parents=True, exist_ok=True)

    prompt = PROMPT.format(task=args.task, root=root, base=base, branch=branch, brief=brief,
                           note=f"\nFrom the task's session: {args.note}\n" if args.note else "")
    cmd = ["codex", "exec", "-C", str(root), "--sandbox", "workspace-write"]
    if args.model:
        cmd += ["-m", args.model]
    print(f"Reviewing {args.task} on {branch} from {base[:12]}. Report path: {report}", flush=True)
    with tempfile.TemporaryDirectory(dir=report.parent) as directory:
        output = Path(directory) / "report.md"
        result = subprocess.run(cmd + ["-o", str(output), "-"], input=prompt, text=True, cwd=root)
        if result.returncode:
            print(f"Codex exited with status {result.returncode}. Inspect the working tree for partial edits.",
                  file=sys.stderr)
            return result.returncode if result.returncode > 0 else 128 - result.returncode
        if not output.is_file() or not output.read_text(encoding="utf-8").strip():
            sys.exit("Codex produced no report. Inspect the working tree for partial edits.")
        output.replace(report)

    print("\n=== Codex report ===\n" + report.read_text(encoding="utf-8"))
    print(f"=== Codex verdict: {verdict_of(report)} ===")
    print("=== Working tree after review ===")
    print(git("status", "--short", "--untracked-files=all", cwd=root) or "(clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
