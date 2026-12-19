"""Versioned body components (pilot, docs/research/build-and-landing.md "A different paradigm").

A component is built on its own from the skeleton and its own code into the part store, never into a fixed path:
<main checkout>/.cache/work/parts/<component>/<version>/ (one GLB per part in metres, STEPs at final, build.json), shared
by every checkout. A version is immutable; its id is a hash of the component, the level and every file the build read
(Python files by their code, comments and docstrings not counted). Building again when nothing it read changed reuses
the version in a fraction of a second. The body is a pin file (robot/body/pins.yaml: component -> version or latest);
the dashboard composes the pinned versions onto the body when it is viewed.

  .venv/bin/python -B robot/body/components/parts.py build arm.forearm [--level draft|final] [--note TEXT]
  .venv/bin/python -B robot/body/components/parts.py build arm            # every arm component, in parallel processes
  .venv/bin/python -B robot/body/components/parts.py status               # per component: pinned, newest, out of date and why
  .venv/bin/python -B robot/body/components/parts.py pin arm.forearm VERSION|latest
  .venv/bin/python -B robot/body/components/parts.py resolve              # the pinned body's component parts (JSON, for the dashboard)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(HERE))
import gencache as GC  # noqa: E402
import arm  # noqa: E402

PINS = ROOT / "robot/body/pins.yaml"
GENSITE = ROOT / "robot/body/bom/gensite"
COMPONENTS = dict(arm.COMPONENTS)
SECTIONS = {"arm": list(arm.COMPONENTS)}


def store() -> Path:
    return GC.cachefs.work() / "parts"


# ------------------------------------------------------------------------------------------------ versions
def index(comp: str) -> list[dict]:
    """Versions of a component, newest first."""
    d = store() / comp
    out = []
    for f in d.glob("*/version.json"):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda v: v["at"], reverse=True)


def state(rel: str) -> str:
    """What counts of a file read: a .py by its code (comments and docstrings not counted), anything else by content."""
    if rel.endswith(".py") and hasattr(GC, "code_state"):
        c = GC.code_state(ROOT, rel)
        if c:
            return c
    return GC.file_state(ROOT, rel)


PROCESS_READS = ("infra/tools/memguard.py", "data/private-archive.json", "data/regenerable-artifacts.json", "data/blob-store")


def counts(rel: str) -> bool:
    """A file read that is an input (make.py IGNORE_READS: the wrapper and the blob-store indexes are not)."""
    return not rel.startswith(PROCESS_READS + (".cache/",))


def why_stale(v: dict) -> str | None:
    """None when every file the version read still has the same state here, else the first that changed."""
    for r, h in v["reads"].items():
        if state(r) != h:
            return f"changed: {r}"
    return None


def current(comp: str, level: str):
    for v in index(comp):
        if v["level"] == level and why_stale(v) is None:
            return v
    return None


def _run(comp: str, level: str):
    """Build in a child process (memguard, read recorder) into a fresh folder; thread-safe (no index access)."""
    t0 = time.time()
    store().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{comp}-", dir=store()))
    rec = tmp / "_reads"; rec.mkdir()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "GENCACHE_LOG": str(rec), "GENCACHE_ROOT": str(ROOT),
           "PYTHONPATH": str(GENSITE) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    cmd = ["python3", str(ROOT / "infra/tools/memguard.py"), "--limit-gb", "4", "--timeout-s", "1800", "--",
           str(ROOT / ".venv/bin/python"), "-B", str(HERE / "run.py"), comp, level, str(tmp)]
    with open(tmp / "build.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc, tmp, time.time() - t0


def _finish(comp: str, level: str, note: str, rc: int, tmp: Path, secs: float) -> dict:
    if rc != 0:
        tail = "\n".join((tmp / "build.log").read_text(errors="replace").splitlines()[-15:])
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"  FAILED {comp} {level} after {secs:.0f} s:\n{tail}")
    rec = tmp / "_reads"
    reads = set()
    for f in rec.glob("*.json"):
        d = json.loads(f.read_text())
        reads |= set(d.get("reads", [])) | set(d.get("modules", []))
    shutil.rmtree(rec)
    reads = {r: state(r) for r in sorted(reads) if counts(r) and (ROOT / r).is_file()}
    digest = hashlib.sha256(json.dumps([comp, level, sorted(reads.items())]).encode()).hexdigest()[:10]
    b = json.loads((tmp / "build.json").read_text())
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "robot/body/arm", "robot/body/components",
                                 "robot/body/skeleton", "robot/body/design_kit"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    v = dict(component=comp, version=digest, level=level, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(secs, 1),
             geometry_s=b["geometry_s"], parts=b["parts"], valid=all(p["valid"] for p in b["parts"].values()),
             source=dict(commit=head, uncommitted_edits=dirty, checkout=ROOT.name), note=note, reads=reads,
             skeleton=state("robot/body/skeleton/arm.json"))
    (tmp / "version.json").write_text(json.dumps(v, indent=1))
    dst = store() / comp / digest
    if dst.exists():
        shutil.rmtree(tmp)                    # the same inputs built before (forced rebuild): keep the first
        v = json.loads((dst / "version.json").read_text())
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, dst)
    flag = "" if v["valid"] else "  (not a valid solid at this level)"
    print(f"  built  {comp:16s} {level:5s} {v['version']}  {secs:.1f} s (geometry {b['geometry_s']} s){flag}")
    return v


def build_many(comps, level="draft", note="", force=False, jobs=3) -> list:
    """Reuse what is current, build the rest in parallel child processes."""
    out, todo = [], []
    for c in comps:
        v = None if force else current(c, level)
        if v:
            print(f"  reused {c:16s} {level:5s} {v['version']}  (built {v['at'][:16]} in {v['seconds']:.0f} s)")
            out.append(v)
        else:
            todo.append(c)
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(_run, c, level): c for c in todo}
        for f in cf.as_completed(futs):
            out.append(_finish(futs[f], level, note, *f.result()))
    return out


def build(comp: str, level: str = "draft", note: str = "", force: bool = False) -> dict:
    return build_many([comp], level, note, force, 1)[0]


# ------------------------------------------------------------------------------------------------ pins
def load_pins() -> dict:
    import yaml
    if not PINS.exists():
        return {}
    return (yaml.safe_load(PINS.read_text()) or {}).get("pins", {})


def save_pins(pins: dict):
    import yaml
    head = ("# The body as built from components (pilot, docs/research/build-and-landing.md): component -> version id in the\n"
            "# part store, or latest (the newest version whose inputs are unchanged here). Parts not listed come from the\n"
            "# body manifest. Change with robot/body/components/parts.py pin or the design dashboard's version picker.\n")
    PINS.write_text(head + yaml.safe_dump({"pins": dict(sorted(pins.items()))}, sort_keys=False))


def resolve(pins: dict | None = None) -> dict:
    """{component: {pinned, version record (without reads), newest, newer_available, files: {part: path}}}."""
    pins = load_pins() if pins is None else pins
    out = {}
    for comp in COMPONENTS:
        vs = index(comp)
        want = pins.get(comp)
        if not want:
            continue
        if want == "latest":
            v = next((x for x in vs if why_stale(x) is None), vs[0] if vs else None)
        else:
            v = next((x for x in vs if x["version"] == want), None)
        newest = vs[0] if vs else None
        files = {p: str((store() / comp / v["version"] / f"{p}.glb").relative_to(store())) for p in v["parts"]} if v else {}
        out[comp] = dict(pinned=want, version={k: x for k, x in (v or {}).items() if k != "reads"} or None,
                         newest=newest and newest["version"], newer_available=bool(v and newest and newest["at"] > v["at"]),
                         versions=[{k: x[k] for k in ("version", "level", "at", "seconds", "valid", "note", "source")} for x in vs],
                         files=files)
    return out


def status():
    pins = load_pins()
    for comp in COMPONENTS:
        vs = index(comp)
        cur = {lv: current(comp, lv) for lv in ("draft", "final")}
        newest = vs[0] if vs else None
        stale = why_stale(newest) if newest else "never built"
        print(f"  {comp:16s} pinned {pins.get(comp, '-'):10s} newest {newest['version'] if newest else '-':10s} "
              f"{'up to date' if newest and not stale else 'OUT OF DATE (' + str(stale) + ')'}"
              f"  draft {cur['draft']['version'] if cur['draft'] else '-'}  final {cur['final']['version'] if cur['final'] else '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "status", "pin", "resolve"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--level", default="draft", choices=["draft", "final"])
    ap.add_argument("--note", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.action == "build":
        comps = [c for w in a.args for c in (SECTIONS.get(w) or [w])]
        bad = [c for c in comps if c not in COMPONENTS]
        if bad or not comps:
            sys.exit(f"parts.py: unknown component(s) {bad or '(none given)'}; known: {', '.join(COMPONENTS)}")
        t0 = time.time()
        build_many(comps, a.level, a.note, a.force, a.jobs)
        print(f"parts: {len(comps)} component(s) at {a.level} in {time.time() - t0:.1f} s")
    elif a.action == "status":
        status()
    elif a.action == "pin":
        comp, ver = a.args
        if comp not in COMPONENTS:
            sys.exit(f"parts.py: unknown component {comp}")
        if ver != "latest" and not any(v["version"] == ver for v in index(comp)):
            sys.exit(f"parts.py: {comp} has no version {ver}")
        pins = load_pins(); pins[comp] = ver; save_pins(pins)
        print(f"pinned {comp} -> {ver}")
    else:
        print(json.dumps(resolve(), indent=1))


if __name__ == "__main__":
    main()
