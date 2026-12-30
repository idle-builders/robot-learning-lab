"""Update the owner's 3D Builds pages (pages_3d.json) from the body built in this checkout. Whoever changes the body does this as part of the
change, before landing (owner 2026-12-24): the pages always show the current design, nobody updates them afterwards.

  .venv/bin/python -B robot/body/bom/pages_3d.py update [--out DIR] [--page NAME ...]
        finds the pages with a part that changed, builds them, and writes the publish calls of the changed files to DIR/<page>/calls/N.json.
        DIR (default .cache/work/3d-pages) must lie in the Claude session's working directory or scratchpad: the Artifact tool reads only there.
  .venv/bin/python -B robot/body/bom/pages_3d.py done NAME ... [--out DIR]
        after all calls of a page went through: records what the page holds now

It refuses a checkout without main's latest work, or with a body that is out of date: the pages would go back to older parts.
State, shared by every checkout: .bookkeeping/3d-pages.json in the main checkout (per page: what it was made of, its files)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "infra/tools"), str(HERE)]
import build_3d_page as PAGE  # noqa: E402
import definitions as DEF  # noqa: E402
import worktree as WT  # noqa: E402

STATE = WT.MAIN / ".bookkeeping/3d-pages.json"
ENGINE = WT.MAIN / ".tools/3d-builds/cad"       # the checksum-pinned command (references/claude-3d-builds.md, "Make a page")
CALL_FILES, CALL_BYTES = 250, 64_000_000        # limits of one publish call (it takes 255 files)
MAIN_FILE = "project/main.asm.txt"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(name, entry):
    """Write one page's entry; the others may be another session's."""
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE.with_suffix(".lock"), "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        state = {**load(), name: entry}
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        tmp.replace(STATE)


def made_of(page, man, code):
    """Hash of everything a page shows: its parts with their files, the joints, and the page generator."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default=""), ap.add_argument("--side"), ap.add_argument("--overview", action="store_true")
    a = ap.parse_args(page["args"])
    keep, claims = PAGE.select(man, [x.strip() for x in a.section.split(",") if x.strip()], a.side, [])
    rows = [[p, claims.get(p["name"], {}).get("contains"), [sha(f.read_bytes()) for k in ("mesh", "native_step") if p.get(k) and (f := PAGE.BL.src(p[k])).exists()]]
            for p in keep]
    return sha(json.dumps([page["args"], page["title"], rows, man["joints"], code], default=str).encode())


def files_of(folder):
    """{file: identity} of a built page: its SHA-256, but for a limb's STEP file what it was made of (stamps.json), and for the engine's picture
    meshes, which follow from the rest, the identity of the rest."""
    stamps = json.loads((folder / "stamps.json").read_text()) if (folder / "stamps.json").exists() else {}
    out = {}
    for f in sorted((folder / "project").iterdir()):
        stem, kind = f.name.split(".", 1)
        out[f"project/{f.name}"] = stamps[stem] if kind.startswith("step") and stem in stamps else sha(f.read_bytes())
    meshes = [k for k in out if k.endswith(".mesh.txt")]
    return {**out, **dict.fromkeys(meshes, sha(json.dumps([v for v in out.items() if v[0] not in meshes]).encode()))}


def calls(page, folder, old, new):
    """Write the publish calls that turn the files `old` of the page into `new`; returns their paths."""
    send = [p for p in new if new[p] != old.get(p) and p != MAIN_FILE]
    gone = [p for p in old if p not in new]
    if not send and not gone and new[MAIN_FILE] == old.get(MAIN_FILE):
        return []
    chunks, size = [{}], 0
    for p in [*gone, *send, MAIN_FILE]:          # removals first (a page holds at most 512 files), the assembly last
        weight = (folder / p).stat().st_size if p in new else 0
        if len(chunks[-1]) == CALL_FILES or size + weight > CALL_BYTES:
            chunks.append({})
            size = 0
        chunks[-1][p] = p if p in new else None
        size += weight
    (folder / "calls").mkdir()
    paths = []
    for n, files in enumerate(chunks, 1):
        first = next((p for p in reversed(files) if files[p]), MAIN_FILE)      # a call needs one file that is no removal
        files.pop(first, None)
        paths.append(folder / "calls" / f"{n}.json")
        paths[-1].write_text(json.dumps(dict(action="publish", url=page["url"], root=str(folder), file_path=str(folder / first), files=files,
                                             overwrite_unread=[p for p in (*files, first) if p in old or n > 1 and p == MAIN_FILE]), indent=0) + "\n")
    return paths


def update(out, only, cad):
    if subprocess.run(["git", "merge-base", "--is-ancestor", "main", "HEAD"], cwd=ROOT).returncode:
        sys.exit("main has work this checkout lacks: `git merge main` first, or the pages would lose it")
    if (old := PAGE.stale()):
        sys.exit(f"the body here is not current ({old} out of date): build it (robot/body/components/README.md, The whole body)")
    if not cad.exists():
        sys.exit(f"no 3D Builds command at {cad}: .agents/skills/ape-cad/references/claude-3d-builds.md, Make a page, step 1")
    default = yaml.safe_load(DEF.BODY_FILE.read_text())["body"]["legs"]
    listed = [p for p in json.loads((HERE / "pages_3d.json").read_text())["pages"] if p.get("legs", default) == DEF.legs()]     # of the leg set built here
    if (bad := set(only) - {p["name"] for p in listed}):
        sys.exit(f"no page {sorted(bad)}; pages: {[p['name'] for p in listed]}")
    man = json.loads(PAGE.BL.src(Path(PAGE.bom_config.body_manifest())).read_text())
    code = sha((HERE / "build_3d_page.py").read_bytes())
    todo, failed = [], []
    for p in listed:
        was, now = load().get(p["name"], {}), made_of(p, man, code)
        if only and p["name"] not in only or not only and was.get("made_of") == now:
            continue
        print(f"building {p['title']} ...", flush=True)
        r = subprocess.run(["python3", "infra/tools/memguard.py", "--timeout-s", "1800", "--", ".venv/bin/python", "-B", "robot/body/bom/build_3d_page.py",
                            *p["args"], "--title", p["title"], "--cad", str(cad), "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            print("\n".join("  " + x[:300] for x in (r.stdout + r.stderr).splitlines()[-8:]))
            failed.append(p["name"])
            continue
        folder, held = out / p["name"], was.get("files", {})
        new = files_of(folder)
        if (paths := calls(p, folder, held, new)):
            # until `done`, any of these files may or may not have reached the page: the next update sends them again
            changed = [q for q in {**held, **new} if held.get(q) != new.get(q)]
            save(p["name"], {"files": {**held, **dict.fromkeys(changed)}, "waiting": {"folder": str(folder), "made_of": now, "files": new}})
            todo.append((p, paths))
        else:
            save(p["name"], {"made_of": now, "files": new})
    for p, paths in todo:
        print(f"PUBLISH {p['name']}: {', '.join(map(str, paths))}")
    print(f"FAILED: {', '.join(failed)}" if failed else "publish these, then `pages_3d.py done NAME`" if todo else "every page is current")
    return 1 if failed else 0


def done(names, out):
    for n in names:
        w = load().get(n, {}).get("waiting")
        if not w or w["folder"] != str(out / n):
            sys.exit(f"{n}: no update from {out} is waiting (another session may have made a newer one)")
        save(n, {"made_of": w["made_of"], "files": w["files"]})
        print(f"{n}: recorded")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("update", "done"))
    ap.add_argument("name", nargs="*", help="done: the pages whose calls all went through")
    ap.add_argument("--page", nargs="+", default=[], help="update: build these even when no part of them changed")
    ap.add_argument("--out", type=Path, default=ROOT / ".cache/work/3d-pages")
    ap.add_argument("--cad", type=Path, default=ENGINE)
    a = ap.parse_args()
    return done(a.name, a.out.resolve()) if a.action == "done" else update(a.out.resolve(), a.page, a.cad)


if __name__ == "__main__":
    sys.exit(main())
