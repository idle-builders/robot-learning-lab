"""Keep the body's 3D Builds pages (pages_3d.json) equal to the body on `main` (owner 2026-12-24: "every new update also lands on the
3d build dashboard automatically"). A page can be published only by a Claude session in the desktop app, so the app's scheduled task
`ape0-3d-pages` runs this: a few times a day, and at once when a session lands body work.

  python3 robot/body/bom/pages_3d.py update         # nothing new on main: says so in a second. Else builds main's body and every page, and
                                                    # writes each publish call of a changed page to .cache/work/3d-pages/<run>/<page>/calls/N.json
  python3 robot/body/bom/pages_3d.py done PAGE@RUN  # use the exact name printed after PUBLISH, after all its calls went through: records what the page holds now
  python3 robot/body/bom/pages_3d.py status

The body is built in a checkout of its own (../robot-learning-lab.worktrees/3d-pages, always at main; made when missing), so it never
touches the main folder, whatever branch that is on. Generators another checkout ran for the same sources are reused from the cache.
When a generator or a page fails, the pages stay as they are and the next run tries again.
State: .bookkeeping/3d-pages.json (the source each page was made from and the SHA-256 of its files). Only changed files are sent."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "infra/tools"))
import worktree as WT  # noqa: E402

MAIN = WT.MAIN
CHECKOUT = WT.WT_DIR / "3d-pages"
OUT = MAIN / ".cache/work/3d-pages"
STATE = MAIN / ".bookkeeping/3d-pages.json"
ENGINE = MAIN / ".tools/3d-builds/cad"          # the checksum-pinned wrapper (references/claude-3d-builds.md, "Make a page")
CALL_FILES = 250                                # a publish call takes 255 files


def git(*a, cwd=MAIN):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip()


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"pages": {}}


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    tmp.replace(STATE)


def source(ref="refs/heads/main"):
    """What the pages are made from: the robot tree of main (the builders, definitions and the page generator are all in it)."""
    return git("rev-parse", ref + ":robot")


def pages(root):
    return json.loads((root / "robot/body/bom/pages_3d.json").read_text())["pages"]


def shas(folder):
    """{file: identity} of a built page: the file's SHA-256, but for a limb's STEP file what it was made of (stamps.json), and for the
    engine's picture meshes, which follow from the rest, the identity of the rest."""
    stamps = folder / "stamps.json"
    stamps = json.loads(stamps.read_text()) if stamps.exists() else {}
    out = {}
    for f in sorted((folder / "project").iterdir()):
        stem, kind = f.name.split(".", 1)
        out[f"project/{f.name}"] = stamps[stem] if kind.startswith("step") and stem in stamps else hashlib.sha256(f.read_bytes()).hexdigest()
    meshes = [k for k in out if k.endswith((".mesh.txt",))]
    rest = hashlib.sha256(json.dumps([v for v in out.items() if v[0] not in meshes]).encode()).hexdigest()
    return {**out, **dict.fromkeys(meshes, rest)}


def run(what, cmd, log):
    t0 = time.time()
    print(f"{what} ...", flush=True)
    with log.open("a") as fh:
        rc = subprocess.run(cmd, cwd=CHECKOUT, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"{what}: {'ok' if rc == 0 else f'FAILED (code {rc})'}, {time.time() - t0:.0f} s", flush=True)
    if rc:
        print("\n".join("  " + x[:300] for x in log.read_text(errors="replace").splitlines()[-15:]))
    return rc


def checkout(commit):
    if not CHECKOUT.exists():
        git("worktree", "add", "--detach", str(CHECKOUT), commit)
    # Never run checkout in a plain directory, another session's branch or a link to main.
    if (CHECKOUT.is_symlink() or (CHECKOUT, "") not in WT.worktrees()
            or Path(git("rev-parse", "--show-toplevel", cwd=CHECKOUT)) != CHECKOUT):
        sys.exit(f"expected a detached worktree at {CHECKOUT}")
    git("checkout", "-q", "--force", "--detach", commit, cwd=CHECKOUT)      # nobody works here: drop what a builder rewrote in a tracked file
    for n in WT.LINKS:
        if (MAIN / n).exists() and not (CHECKOUT / n).exists():
            (CHECKOUT / n).symlink_to(MAIN / n)
    if not (CHECKOUT / "artifacts").exists():
        WT.clone_tree(MAIN / "artifacts", CHECKOUT / "artifacts")


def calls(page, state, root, commit, pending):
    """Stage calls and remember every path that may change before the app acknowledges the page."""
    name = page["name"]
    folder = root / name
    new = shas(folder)
    entry = state["pages"].get(name, {})
    old = entry["files"] if entry.get("url") == page["url"] else {}
    main = "project/main.asm.txt"
    send = [p for p in new if new[p] != old.get(p) and p != main]
    gone = [p for p in old if p not in new]
    if not send and not gone and new[main] == old.get(main):
        return 0
    # Every call needs a primary file, even a batch consisting entirely of deletions.
    # Keep the assembly last and respect both tool limits.
    chunks, chunk, size = [], {}, 0
    for path in [*gone, *send, main]:
        weight = (folder / path).stat().st_size if path in new else 0
        if weight > 64_000_000:
            raise ValueError(f"{path} exceeds 64 MB")
        if len(chunk) == CALL_FILES or size + weight > 64_000_000:
            chunks.append(chunk)
            chunk, size = {}, 0
        chunk[path] = path if path in new else None
        size += weight
    chunks.append(chunk)
    (folder / "calls").mkdir()
    for n, files in enumerate(chunks, 1):
        first = next((p for p in reversed(files) if files[p]), main)
        files.pop(first, None)
        (folder / "calls" / f"{n}.json").write_text(json.dumps(dict(
            action="publish", url=page["url"], root=str(folder), file_path=str(folder / first), files=files,
            overwrite_unread=[p for p in (*files, first) if p in old or n > 1 and p == main], label=f"main {commit}"), indent=0) + "\n")
    pending[name] = new
    # Any prefix might reach the page. Even a revert must repair those paths.
    state["pages"][name] = {"url": page["url"], "files": {**old, **dict.fromkeys([*gone, *send, main])}}
    return len(chunks)


def update(force):
    state = load()
    revision = git("rev-parse", "refs/heads/main")
    src, commit = source(revision), git("rev-parse", "--short", revision)
    previous = state.get("building", {})
    if previous.get("pending") and time.time() < previous["until"]:
        print("Another session is publishing. Unfinished pages will retry on the next scheduled run.")
        return 0
    if not previous and state.get("source") == src and not force:
        print("NOTHING TO DO: the pages show the body on main")
        return 0
    if force and "source" in state:
        state.pop("source")
        save(state)
    if not ENGINE.exists():
        sys.exit(f"no 3D Builds command at {ENGINE}: .agents/skills/ape-cad/references/claude-3d-builds.md, Make a page, step 1")
    # Retire expired publish paths before rebuilding. A delayed caller cannot read a newer run's files.
    if previous:
        state.pop("building", None)
        state.pop("source", None)
        save(state)
    checkout(revision)
    for path in OUT.glob("run-" + "[0-9a-f]" * 16):
        shutil.rmtree(path)
    token = secrets.token_hex(8)
    root = OUT / f"run-{token}"
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "update.log"
    log.write_text("")
    py = ".venv/bin/python"
    if run("body (main, reusing what is cached)", [py, "-B", "robot/body/bom/make.py", "--wait", "body"], log):
        return 1
    failed, todo, pending = [], [], {}
    for p in pages(CHECKOUT):
        if run(p["title"], ["python3", "infra/tools/memguard.py", "--timeout-s", "1800", "--", py, "-B", "robot/body/bom/build_3d_page.py", *p["args"],
                            "--title", p["title"], "--cad", str(ENGINE), "--out", str(root)], log):
            failed.append(p["name"])
            continue
        try:
            if (n := calls(p, state, root, commit, pending)):
                todo.append((p, n))
        except (OSError, ValueError, KeyError) as error:
            print(f"{p['name']}: {error}")
            failed.append(p["name"])
    state.pop("source", None)
    state["building"] = {"source": src, "commit": commit, "run": token, "until": time.time() + 3600,
                         "pending": pending, "failed": failed}
    settle(state)
    if todo:
        print("After all calls for a page succeed, run done with the full PAGE@RUN printed below.")
    for p, n in todo:
        print(f"PUBLISH {p['name']}@{token}: {n} call(s): {', '.join(str(root / p['name'] / 'calls' / f'{i}.json') for i in range(1, n + 1))}")
    if source() != src:
        print(f"main moved during the build of {commit}. The next update will pick it up.")
    if failed:
        print(f"FAILED, pages left as they are: {', '.join(failed)}; log {log}")
    elif not todo:
        print("NOTHING TO DO: main changed, the pages did not")
    return 1 if failed else 0


def settle(state):
    b = state.get("building")
    if not b["pending"] and not b["failed"]:
        state.update(source=b["source"], commit=b["commit"])
        del state["building"]
    save(state)


def done(names):
    state = load()
    b = state.get("building") or sys.exit("no update is open; run `update` first")
    for name in names:
        n, _, token = name.rpartition("@")
        if token != b.get("run") or n not in b["pending"]:
            sys.exit(f"{name} is not waiting to be published; use the PAGE@RUN from PUBLISH")
        files = b["pending"].pop(n)
        if shas(OUT / f"run-{token}" / n) != files:
            sys.exit(f"{name} changed since update; retry on the next run")
        state["pages"][n].update(commit=b["commit"], files=files)
    settle(state)
    remaining = [*b["pending"], *b["failed"]]
    print(f"recorded {', '.join(names)} at {b['commit']}; still open: {remaining}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("update", "done", "status"))
    ap.add_argument("page", nargs="*")
    ap.add_argument("--force", action="store_true", help="update: build and compare the pages even when main has not changed")
    a = ap.parse_args()
    if a.action == "status":
        s = load()
        print(f"pages: main {s.get('commit', 'unknown')}; {'up to date' if not s.get('building') and s.get('source') == source() else 'main is newer'}"
              + (f"; open: {', '.join([*s['building'].get('pending', {}), *s['building'].get('failed', [])])}" if s.get("building") else ""))
        return 0
    (MAIN / ".cache").mkdir(exist_ok=True)
    with open(MAIN / ".cache/3d-pages.lock", "a+") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if a.action == "done":
                sys.exit("another update is running; acknowledgement not recorded")
            print("NOTHING TO DO: another update is running")
            return 0
        return done(a.page) if a.action == "done" else update(a.force)


if __name__ == "__main__":
    sys.exit(main())
