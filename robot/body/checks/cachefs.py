"""Where the content-addressed check caches and the part store live, and writing them safely while several processes use them.

Every cache under it is keyed by the sha256 of the file it was made from (STEP tessellations, FEM meshes, closed screening
solids, standard-part registrations), so one store can serve the main checkout and all its Git worktrees: a worktree
session no longer starts cold (the standard-part registrations alone cost 177 s on one part, measured 2026-11-22) or
copies 300-500 MB of cache by hand. LAB_SHARED_CACHE=0 keeps a checkout's caches to itself; LAB_SHARED_CACHE=<dir> uses
<dir> as the .cache/work of the caches (an empty one measures a cold start).
What nobody used for 3 days is deleted every day (infra/storage/cleanup.py; owner 2026-12-28). Reading a file does not renew
its access time on APFS, so every cache hit does (used()). Any file can be gone at any time and is then rebuilt.
Writers go through a temporary file and an atomic rename, so a reader in another process never opens half a file; readers
treat an unreadable entry as missing and rebuild it."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _main_checkout() -> Path:
    """The main checkout of this repository (ROOT itself unless ROOT is a linked worktree)."""
    try:
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ROOT
    if not common:
        return ROOT
    main = (ROOT / common).resolve().parent
    return main if (main / ".git").is_dir() else ROOT


_WORK = None


def work() -> Path:
    """.cache/work of the main checkout (shared with the worktrees), or of this checkout with LAB_SHARED_CACHE=0."""
    global _WORK
    if _WORK is None:
        v = os.environ.get("LAB_SHARED_CACHE", "1")
        _WORK = (ROOT / ".cache/work") if v == "0" else Path(v) if v not in ("", "1") else _main_checkout() / ".cache/work"
    return _WORK


@contextmanager
def entry_lock(parent: Path, *, exclusive=False):
    """Coordinate hits and publication with cleanup's exclusive lock on the containing directory."""
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def used(*files) -> bool:
    """Renew the access time of store files a caller is about to use, so the 3 days count from their last use; the
    modification time stays (the caches sort by it). False when one of them is gone."""
    now = time.time_ns()
    for f in files:
        try:
            st = os.stat(f)
            os.utime(f, ns=(now, st.st_mtime_ns))
        except FileNotFoundError:
            return False
        except OSError:                     # e.g. a read-only sandbox: the file is there, only not renewed
            pass
    return True


def hit(f: Path):
    if Path(f).is_relative_to(work()):
        try:
            with entry_lock(Path(f).parent):
                used(f)
        except FileNotFoundError:
            pass


def _tmp(f: Path) -> Path:
    return f.with_name(f".{f.name}.{os.getpid()}.tmp")


def savez(path: Path, /, **arrays):
    """np.savez_compressed to path atomically (positional-only: the caches name an array `f`)."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(path)
    with open(t, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    with entry_lock(path.parent):
        os.replace(t, path)


def load_npz(f: Path):
    """{name: array} of a cache entry, or None when it is missing or unreadable (written by an old non-atomic writer)."""
    import numpy as np
    hit(f)
    try:
        with np.load(f) as d:
            return {k: d[k] for k in d.files}
    except (OSError, ValueError, EOFError, KeyError):
        return None


def write_text(f: Path, text: str):
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(f)
    t.write_text(text)
    with entry_lock(f.parent):
        os.replace(t, f)


def read_json(f: Path, default=None, *, renew=True):
    if renew:
        hit(f)
    try:
        return json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return default


def update_json(f: Path, updates: dict) -> dict:
    """Merge updates into the JSON object in f under an exclusive lock (other processes' entries are kept); returns it."""
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f.with_name(f".{f.name}.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = read_json(f, {}) or {}
        d.update(updates)
        write_text(f, json.dumps(d))
    return d
