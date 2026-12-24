"""Keep the body's 3D Builds pages (pages_3d.json) equal to the body on `main` (owner 2026-12-24: "every new update also lands on the
3d build dashboard automatically"). A page can be published only by a Claude session in the desktop app, so the app's scheduled task
`ape0-3d-pages` runs this: a few times a day, and at once when a session lands body work.

  python3 robot/body/bom/pages_3d.py update         # nothing new on main: says so in a second. Else builds main's body and every page, and
                                                    # writes each publish call of a changed page to .cache/work/3d-pages/<page>/calls/N.json
  python3 robot/body/bom/pages_3d.py done PAGE      # after all its calls went through: records what the page holds now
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


def source():
    """What the pages are made from: the robot tree of main (the builders, definitions and the page generator are all in it)."""
    return git("rev-parse", "main:robot")


def pages(root):
    return json.loads((root / "robot/body/bom/pages_3d.json").read_text())["pages"]


def shas(page):
    """{file: identity} of a built page: the file's SHA-256, but for a limb's STEP file what it was made of (stamps.json), and for the
    engine's picture meshes, which follow from the rest, the identity of the rest."""
    stamps = OUT / page / "stamps.json"
    stamps = json.loads(stamps.read_text()) if stamps.exists() else {}
    out = {}
    for f in sorted((OUT / page / "project").iterdir()):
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


def checkout():
    if not CHECKOUT.exists():
        git("worktree", "prune")
        WT.add(CHECKOUT.name, "main")
    git("checkout", "-q", "--detach", "main", cwd=CHECKOUT)
    if subprocess.run(["git", "show-ref", "-q", "refs/heads/" + CHECKOUT.name], cwd=MAIN).returncode == 0:
        git("branch", "-D", CHECKOUT.name)      # made by worktree add; it never holds a commit of its own


def calls(page, state):
    """Write the publish calls that bring the page from what it holds to the built folder; returns how many."""
    name, new, old = page["name"], shas(page["name"]), state["pages"].get(page["name"], {}).get("files", {})
    send = [p for p in new if new[p] != old.get(p) and p != "project/main.asm.txt"]
    gone = [p for p in old if p not in new]
    folder = OUT / name / "calls"
    folder.mkdir(exist_ok=True)
    if not send and not gone and new["project/main.asm.txt"] == old.get("project/main.asm.txt"):
        return 0
    todo = [(p, None) for p in gone] + [(p, p) for p in send]            # removals first: a page holds at most 512 files
    chunks = [todo[i:i + CALL_FILES] for i in range(0, len(todo), CALL_FILES)] or [[]]
    for n, c in enumerate(chunks, 1):
        first = "project/main.asm.txt" if n == len(chunks) else next(p for p, q in reversed(c) if q)
        files = {p: q for p, q in c if p != first}
        (folder / f"{n}.json").write_text(json.dumps(dict(
            action="publish", url=page["url"], root=str(OUT / name), file_path=str(OUT / name / first), files=files,
            overwrite_unread=[p for p in (*files, first) if p in old], label=f"main {git('rev-parse', '--short', 'main')}"), indent=0) + "\n")
    return len(chunks)


def update(force):
    state, src = load(), source()
    if state.get("source") == src and not force:
        print("NOTHING TO DO: the pages show the body on main")
        return 0
    if not ENGINE.exists():
        sys.exit(f"no 3D Builds command at {ENGINE}: .agents/skills/ape-cad/references/claude-3d-builds.md, Make a page, step 1")
    checkout()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "update.log"
    log.write_text("")
    py = ".venv/bin/python"
    if run("body (main, reusing what is cached)", [py, "-B", "robot/body/bom/make.py", "--wait", "body"], log):
        return 1
    failed, todo = [], []
    for p in pages(CHECKOUT):
        if run(p["title"], ["python3", "infra/tools/memguard.py", "--timeout-s", "1800", "--", py, "-B", "robot/body/bom/build_3d_page.py", *p["args"],
                            "--title", p["title"], "--cad", str(ENGINE), "--out", str(OUT)], log):
            failed.append(p["name"])
        elif (n := calls(p, state)):
            todo.append((p, n))
    state = load()
    state["building"] = {"source": src, "commit": git("rev-parse", "--short", "main"), "open": [p["name"] for p, _ in todo] + failed}
    save(state)
    settle(state)
    for p, n in todo:
        print(f"PUBLISH {p['name']}: {n} call(s): {', '.join(str(OUT / p['name'] / 'calls' / f'{i}.json') for i in range(1, n + 1))}")
    if failed:
        print(f"FAILED, pages left as they are: {', '.join(failed)}; log {log}")
    elif not todo:
        print("NOTHING TO DO: main changed, the pages did not")
    return 1 if failed else 0


def settle(state):
    b = state.get("building")
    if b and not b["open"]:
        state.update(source=b["source"], commit=b["commit"])
        del state["building"]
        save(state)


def done(names):
    state = load()
    b = state.get("building") or sys.exit("no update is open; run `update` first")
    for n in names:
        if n not in b["open"]:
            sys.exit(f"{n} is not waiting to be published; open: {b['open']}")
        state["pages"][n] = {"commit": b["commit"], "files": shas(n)}
        b["open"].remove(n)
    save(state)
    settle(state)
    print(f"recorded {', '.join(names)}; " + (f"still open: {', '.join(b['open'])}" if b["open"] else "every page shows main"))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("update", "done", "status"))
    ap.add_argument("page", nargs="*")
    ap.add_argument("--force", action="store_true", help="update: build and compare the pages even when main has not changed")
    a = ap.parse_args()
    if a.action == "status":
        s = load()
        print(f"pages: main {s.get('commit', 'unknown')}; {'up to date' if s.get('source') == source() else 'main is newer'}"
              + (f"; open: {', '.join(s['building']['open'])}" if s.get("building") else ""))
        return 0
    (MAIN / ".cache").mkdir(exist_ok=True)
    with open(MAIN / ".cache/3d-pages.lock", "a+") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("NOTHING TO DO: another update is running")
            return 0
        return done(a.page) if a.action == "done" else update(a.force)


if __name__ == "__main__":
    sys.exit(main())
