"""Versioned body components (pilot, docs/research/build-and-landing.md "A different paradigm").

A component is built on its own from the skeleton and its own code into the part store, never into a fixed path:
<main checkout>/.cache/work/parts/<component>/<version>/ (one GLB per part in metres, STEPs at final, build.json), shared
by every checkout; a version nobody used for 3 days is deleted (infra/storage/cleanup.py). A version is immutable; its id
is a hash of the component, the level and every file the build read (Python files by their code, comments and docstrings not counted). Building again when nothing it read changed reuses
the version in a fraction of a second. The body is a pin file (robot/body/pins.yaml: component -> version or latest);
`resolve` lists the pinned versions' parts.

  .venv/bin/python -B robot/body/components/parts.py build arm.forearm [--level draft|final] [--note TEXT]
  .venv/bin/python -B robot/body/components/parts.py build arm            # every arm component, in parallel processes
  (a draft build then starts the final level in the background, --no-final to skip; latest pins switch to it when done)
  .venv/bin/python -B robot/body/components/parts.py status               # per component: pinned, newest, out of date and why
  .venv/bin/python -B robot/body/components/parts.py pin arm.forearm VERSION|latest
  .venv/bin/python -B robot/body/components/parts.py resolve              # the pinned body's component parts (JSON)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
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
import definitions as DEF  # noqa: E402
import inputs as GC  # noqa: E402

PINS = ROOT / "robot/body/pins.yaml"
READHOOK = ROOT / "robot/body/components/readhook"
FRAMEWORK = {"parts", "run", "__init__"}


def section_modules() -> dict:
    """{section: module} for every robot/body/components/<section>.py. The contract a section module keeps:
    COMPONENTS {"<section>.<name>": stage}, skeleton_of(component) -> Path (the skeleton file the component reads, and
    whose `source_manifest` it must never read), build(component, level) -> {part name: [build123d solids] | trimesh},
    SOURCES (repository folders of its builders, for the uncommitted-edits flag)."""
    import importlib
    out = {}
    for f in sorted(HERE.glob("*.py")):
        if f.stem in FRAMEWORK or f.stem.startswith("_"):
            continue
        m = importlib.import_module(f.stem)
        if hasattr(m, "COMPONENTS") and hasattr(m, "build") and hasattr(m, "skeleton_of"):
            out[f.stem] = m
    return out


LEGS = DEF.legs()                                                          # a section that names another leg set (LEGS) stays out
MODULES = {k: m for k, m in section_modules().items() if getattr(m, "LEGS", LEGS) == LEGS}
# a section may stand in for others' components (REPLACES: name prefixes); those stay out of the body
_OUT = tuple(p for m in MODULES.values() for p in getattr(m, "REPLACES", ()))
COMPONENTS = {c: s for m in MODULES.values() for c, s in m.COMPONENTS.items() if not c.startswith(_OUT)}
SECTIONS = {sec: [c for c in m.COMPONENTS if c in COMPONENTS] for sec, m in MODULES.items()}


def module_of(comp: str):
    return MODULES[comp.split(".", 1)[0]]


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
    return sorted(out, key=lambda v: datetime.fromisoformat(v["at"]), reverse=True)


@lru_cache(maxsize=512)
def _content(path: Path, identity: tuple[int, ...]) -> str:
    if path.suffix == ".py":
        code = GC.py_sha(path.read_bytes())
        if code:
            return code
    return GC.content_sha(path)


def state(rel: str) -> str:
    """Use the repository's content hashes without sharing a SQLite connection across HTTP threads."""
    p = ROOT / rel
    try:
        if p.is_file():
            st = p.stat()
            return _content(p, (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        return "missing"
    except OSError:
        return "missing"


PROCESS_READS = ("infra/tools/memguard.py", "data/private-archive.json", "data/regenerable-artifacts.json", "data/blob-store")


def counts(rel: str) -> bool:
    """A file read that is an input (the wrapper and the blob-store indexes are not)."""
    return not rel.startswith(PROCESS_READS + (".cache/",))


def why_stale(v: dict) -> str | None:
    """None when every file the version read still has the same state here, else the first that changed."""
    if "dirs" not in v:
        return "build predates configuration tracking"
    for r, h in v["reads"].items():
        if state(r) != h:
            return f"changed: {r}"
    for r, h in v["dirs"].items():
        if GC.dir_state(ROOT, r) != h:
            return f"changed: {r}"
    for f in outputs(v):
        if not f.is_file():
            return f"missing output: {f.name}"
    return None


def outputs(v: dict) -> list[Path]:
    """The part files of a version."""
    suffixes = (".glb", ".step") if v["level"] == "final" else (".glb",)
    folder = store() / v["component"] / v["version"]
    return [folder / f for part, row in v["parts"].items()
            for f in row.get("files") or [part + s for s in suffixes]]     # versions record their files; older ones by level


def used(v: dict) -> bool:
    """Keep the whole version folder for another 3 days; False when a file of it is gone."""
    folder = store() / v["component"] / v["version"]
    with GC.cachefs.entry_lock(folder.parent):
        return all(f.is_file() for f in outputs(v)) and GC.cachefs.used(folder / "version.json")


def current(comp: str, level: str, versions=None):
    for v in index(comp) if versions is None else versions:
        if v["level"] == level and why_stale(v) is None and used(v):
            return v
    return None


def _run(comp: str, level: str, tmp: Path):
    """Build in a child process (memguard, read recorder) into a fresh folder; thread-safe (no index access)."""
    started_ns = time.time_ns()
    rec = tmp / "_reads"; rec.mkdir()
    env = {**os.environ, DEF.LEGS_ENV: LEGS, "PYTHONUNBUFFERED": "1", "BUILD_READS_LOG": str(rec), "BUILD_READS_ROOT": str(ROOT),
           "PYTHONPATH": str(READHOOK) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    # Final keeps every fillet. Sections with longer builds can set FINAL_TIMEOUT_S.
    timeout = str(getattr(module_of(comp), "FINAL_TIMEOUT_S", 3600)) if level == "final" else "1800"
    cmd = ["python3", str(ROOT / "infra/tools/memguard.py"), "--limit-gb", "4", "--timeout-s", timeout, "--",
           str(ROOT / ".venv/bin/python"), "-B", str(HERE / "run.py"), comp, level, str(tmp)]
    with open(tmp / "build.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc, tmp, started_ns, (time.time_ns() - started_ns) / 1e9


def _finish(comp: str, level: str, note: str, rc: int, tmp: Path, started_ns: int, secs: float) -> dict:
    if rc != 0:
        tail = "\n".join((tmp / "build.log").read_text(errors="replace").splitlines()[-15:])
        raise SystemExit(f"  FAILED {comp} {level} after {secs:.0f} s:\n{tail}")
    rec = tmp / "_reads"
    reads, dirs = set(), set()
    for f in rec.glob("*.json"):
        d = json.loads(f.read_text())
        reads |= set(d.get("reads", [])) | set(d.get("modules", []))
        dirs.update(r for r in d.get("dirs", []) if r.startswith("values:"))
    shutil.rmtree(rec)
    skeleton = module_of(comp).skeleton_of(comp).relative_to(ROOT).as_posix()
    if not {skeleton, "robot/body/components/run.py"} <= reads:
        raise SystemExit(f"{comp}: incomplete input recording")
    manifest = json.loads((ROOT / skeleton).read_text())["source_manifest"]
    manifests = {manifest} & reads
    # Components must also avoid other assembly snapshots, including the coupler's separate source-row manifest.
    manifests.update(r for r in reads if r.startswith("artifacts/") and Path(r).match("assembly-parts*.json"))
    if manifests:
        raise SystemExit(f"{comp}: build read a body manifest: {', '.join(sorted(manifests))}")
    reads = {r: state(r) for r in sorted(reads) if counts(r)}
    dirs = {r: GC.dir_state(ROOT, r) for r in sorted(dirs)}
    sources = [ROOT / r for r in reads]
    if dirs:
        sources.extend(ROOT.glob("robot/**/*.bom.yaml"))
    # A post-build hash could otherwise describe an edit made while the child was reading inputs.
    for p in sources:
        try:
            st = p.stat()
        except FileNotFoundError:
            if reads.get(p.relative_to(ROOT).as_posix()) == "missing":
                continue
            raise SystemExit(f"{comp}: {p.relative_to(ROOT)} disappeared during build")
        if max(st.st_mtime_ns, st.st_ctime_ns) >= started_ns:
            raise SystemExit(f"{comp}: {p.relative_to(ROOT)} changed during build; retry")
    digest = hashlib.sha256(json.dumps([comp, level, reads, dirs], sort_keys=True).encode()).hexdigest()[:20]
    b = json.loads((tmp / "build.json").read_text())
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", *getattr(module_of(comp), "SOURCES", []),
                                 "robot/body/components", "robot/body/skeleton", "robot/body/design_kit"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip())
    v = dict(component=comp, version=digest, level=level, at=datetime.now(timezone.utc).isoformat(), seconds=round(secs, 1),
             geometry_s=b["geometry_s"], parts=b["parts"], valid=all(p["valid"] for p in b["parts"].values()),
             source=dict(commit=head, uncommitted_edits=dirty, checkout=ROOT.name), note=note, reads=reads,
             skeleton=reads[skeleton], dirs=dirs)
    (tmp / "version.json").write_text(json.dumps(v, indent=1))
    dst = store() / comp / digest
    dst.parent.mkdir(parents=True, exist_ok=True)
    with GC.cachefs.entry_lock(dst.parent, exclusive=True):
        if dst.is_dir() and not (dst / "version.json").is_file():      # partly deleted: not a version any more
            shutil.rmtree(dst, ignore_errors=True)
        try:
            os.replace(tmp, dst)
        except OSError:
            if not (dst / "version.json").is_file():
                raise
            previous = json.loads((dst / "version.json").read_text())
            if any(previous.get(k) != v[k] for k in ("component", "level", "reads", "dirs", "parts")):
                raise SystemExit(f"{comp}: conflicting build at version {digest}")
            for p in tmp.iterdir():
                if not (dst / p.name).exists():
                    os.replace(p, dst / p.name)
            v = previous
            GC.cachefs.used(dst / "version.json")
    flag = "" if v["valid"] else "  (not a valid solid at this level)"
    print(f"  built  {comp:16s} {level:5s} {v['version']}  {secs:.1f} s (geometry {b['geometry_s']} s){flag}")
    return v


def _input_key(comp: str) -> str:
    """The lock name for a final build here: the state, in this checkout, of the files the component's newest version
    read. Builds of the same inputs (another checkout or a second request) wait for each other and then reuse the result;
    a build of other inputs (an edited builder in a worktree, the next design) does not wait behind them."""
    versions = index(comp)
    if not versions:
        return "first"
    v = versions[0]
    key = [(r, state(r)) for r in sorted(v["reads"])] + [(r, GC.dir_state(ROOT, r)) for r in sorted(v.get("dirs", {}))]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def _build_one(comp: str, level: str, note: str, force: bool) -> dict:
    if level == "final":
        lock = store() / comp / f".final-{_input_key(comp)}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            # A different checkout can share the lock but need a different final.
            if not force and (v := current(comp, level)):
                return v
            return _build_in_tmp(comp, level, note)
    return _build_in_tmp(comp, level, note)


def _build_in_tmp(comp: str, level: str, note: str) -> dict:
    store().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{comp}-{os.getpid()}-", dir=store()))
    try:
        return _finish(comp, level, note, *_run(comp, level, tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def spawn_final(comps) -> None:
    """Start the final level of these components in the background: one detached process that builds them (two at a
    time) and ends; its log goes to <store>/.final-logs/. Components whose final is current are left out."""
    todo = [c for c in comps if current(c, "final") is None]
    if not todo:
        return
    logs = store() / ".final-logs"
    logs.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / ".venv/bin/python"), "-B", str(Path(__file__).resolve()), "build", *todo, "--level", "final", "--jobs", "2"]
    with tempfile.NamedTemporaryFile(mode="w", prefix=f"{'+'.join(todo)}-", suffix=".log",
                                     dir=logs, delete=False) as fh:
        log = Path(fh.name)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  final  {', '.join(todo)}: building in the background (pid {proc.pid}, log {log.relative_to(store().parent)});"
          f" latest pins switch to it when it is done")


def sweep_tmp(max_age_s=3 * 3600):
    """Remove build folders left by interrupted builds (.<component>-* in the store, old enough and with no live owner)."""
    for d in store().glob(".*.*-*"):
        try:
            if not d.is_dir() or time.time() - d.stat().st_mtime <= max_age_s:
                continue
            fields = d.name.rsplit("-", 2)
            if len(fields) == 3 and fields[-2].isdigit():
                try:
                    os.kill(int(fields[-2]), 0)
                except ProcessLookupError:
                    pass
                else:
                    continue
            shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def build_many(comps, level="draft", note="", force=False, jobs=3, auto_final=False) -> list:
    """Reuse what is current, build the rest in parallel child processes."""
    sweep_tmp()
    out, todo = [], []
    for c in comps:
        v = None if force else current(c, level)
        if v:
            print(f"  reused {c:16s} {level:5s} {v['version']}  (built {v['at'][:16]} in {v['seconds']:.0f} s)")
            out.append(v)
        else:
            todo.append(c)
    failures = []
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_build_one, c, level, note, force) for c in todo]
        for f in cf.as_completed(futs):
            try:
                out.append(f.result())
            except SystemExit as exc:
                failures.append(str(exc))
    if auto_final and level == "draft":
        spawn_final([v["component"] for v in out])
    if failures:
        raise SystemExit("\n".join(failures))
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
            "# part store, or latest (current final if available, otherwise current draft). Parts not listed come from the\n"
            "# body manifest. Change with robot/body/components/parts.py pin.\n")
    GC.cachefs.write_text(PINS, head + yaml.safe_dump({"pins": dict(sorted(pins.items()))}, sort_keys=False))


def pin(comp: str, ver: str):
    if comp not in COMPONENTS or (ver != "latest" and not any(v["version"] == ver for v in index(comp))):
        raise ValueError("Unknown component or version")
    lock = ROOT / ".cache/work/component-pins.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        pins = load_pins()
        pins[comp] = ver
        save_pins(pins)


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
            v = current(comp, "final", vs) or current(comp, "draft", vs)
        else:
            v = next((x for x in vs if x["version"] == want and used(x)), None)
        newest = vs[0] if vs else None
        files = {p: str((store() / comp / v["version"] / f"{p}.glb").relative_to(store())) for p in v["parts"]} if v else {}
        out[comp] = dict(pinned=want, version={k: x for k, x in (v or {}).items() if k not in {"reads", "dirs"}} or None,
                         newest=newest and newest["version"], newer_available=bool(v and v["version"] != newest["version"]),
                         versions=[{k: x[k] for k in ("version", "level", "at", "seconds", "valid", "note", "source")} for x in vs],
                         files=files)
    return out


def status():
    pins = load_pins()
    for comp in COMPONENTS:
        vs = index(comp)
        cur = {lv: current(comp, lv, vs) for lv in ("draft", "final")}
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
    ap.add_argument("--no-final", action="store_true", help="draft: do not start the final level in the background")
    a = ap.parse_args()
    if a.action == "build":
        comps = list(dict.fromkeys(c for w in a.args for c in (SECTIONS.get(w) or [w])))
        bad = [c for c in comps if c not in COMPONENTS]
        if bad or not comps:
            sys.exit(f"parts.py: unknown component(s) {bad or '(none given)'}; known: {', '.join(COMPONENTS)}")
        t0 = time.time()
        build_many(comps, a.level, a.note, a.force, a.jobs, auto_final=not a.no_final)
        print(f"parts: {len(comps)} component(s) at {a.level} in {time.time() - t0:.1f} s")
    elif a.action == "status":
        status()
    elif a.action == "pin":
        comp, ver = a.args
        try:
            pin(comp, ver)
        except ValueError as exc:
            sys.exit(f"parts.py: {exc}")
        print(f"pinned {comp} -> {ver}")
    else:
        print(json.dumps(resolve(), indent=1))


if __name__ == "__main__":
    main()
