#!/usr/bin/env python3
"""Daily cleanup of .cache/ in the main checkout and every worktree: what nobody used for 3 days is deleted.

Everything in .cache/ can be rebuilt by definition (owner 2026-12-28), so age is the only rule and there is no keep list. Something
that must stay does not belong there: designs are scripts in Git, training weights live on the private archive.

  python3 infra/storage/cleanup.py               # dry run: what would go, and how much
  python3 infra/storage/cleanup.py --apply       # delete it
  python3 infra/storage/cleanup.py --install     # macOS: run --apply once a day (launchd, ch.robot-learning-lab.cleanup)

Used = written, or read through the shared stores: reading a file does not renew its access time on APFS, so cachefs.used()
does on every cache hit. A file of the shared stores (STORES) goes on its own, a part version as a whole folder. Anything else goes as a
whole folder, at most two levels below .cache/work, so a tool or a run in use is never left half deleted. Files a process has open,
lock files and SQLite databases stay."""
from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DAYS = 3
STORES = ("cad-speed/cache", "cad-speed/results", "mount-check/canon", "roll-flip/solids")     # below .cache/work: one entry per file
STATE = (".lock", ".sqlite", ".sqlite3", ".sqlite-wal", ".sqlite-shm", ".sqlite3-wal", ".sqlite3-shm")
LABEL = "ch.robot-learning-lab.cleanup"


def checkouts() -> list[Path]:
    out = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for line in out.splitlines() if line.startswith("worktree ") and (p := Path(line[9:])).is_dir()]


def open_files() -> set[str]:
    r = subprocess.run(["lsof", "-nP", "-w", "-Fn"], capture_output=True, text=True, errors="replace")
    files = {line[1:] for line in r.stdout.splitlines() if line.startswith("n/")}
    if not files:
        raise SystemExit("lsof listed no open files; nothing deleted")
    return files


def subfolders(p: Path) -> list[Path]:
    return [x for x in p.iterdir() if x.is_dir() and not x.is_symlink()] if p.is_dir() and not p.is_symlink() else []


def units(cache: Path) -> list[Path]:
    """What is deleted or kept as one: files of the stores, part versions, and otherwise folders."""
    work = cache / "work"
    out = [p for p in cache.iterdir() if p.name != "work"] if cache.is_dir() else []
    if work.is_symlink() or not work.is_dir():
        return out
    stores = [work / s for s in STORES]
    for s in stores:
        out += [Path(d) / f for d, _, fs in os.walk(s) for f in fs]
    for top in work.iterdir():
        if top.name == "parts":
            out += [v for c in subfolders(top) for v in c.iterdir()]
        elif top.is_dir() and not top.is_symlink():
            out += [sub for sub in top.iterdir() if sub not in stores]
        else:
            out.append(top)
    return out


def last_used(p: Path) -> tuple[float, int]:
    """(newest write or marked use, bytes on disk) of a file or a whole folder."""
    newest = size = 0
    todo = [p]
    while todo:
        q = todo.pop()
        st = q.lstat()
        if q.is_dir() and not q.is_symlink():
            todo += list(q.iterdir())
            if q != p or not any(q.iterdir()):
                continue
        newest = max(newest, st.st_mtime, *(() if q.is_dir() else (st.st_atime, st.st_ctime)))    # ctime: unpacked or copied with old dates
        size += st.st_blocks * 512
    return newest, size


def stale(cache: Path, days: float, opened: set[str]):
    limit = time.time() - days * 86400
    in_use = {o for o in opened if o.startswith(str(cache) + os.sep)}
    for u in units(cache):
        if u.name.endswith(STATE):
            continue
        try:
            used, size = last_used(u)
        except FileNotFoundError:                        # its owner removed it meanwhile
            continue
        if used < limit and not any(o == str(u) or o.startswith(str(u) + os.sep) for o in in_use):
            yield u, size


def delete(u: Path, days: float):
    try:
        if last_used(u)[0] >= time.time() - days * 86400:       # used since the listing
            return False
        shutil.rmtree(u) if u.is_dir() and not u.is_symlink() else u.unlink()
        return True
    except FileNotFoundError:
        return False


def prune_empty(cache: Path):
    for d, _, _ in os.walk(cache / "work", topdown=False):
        if Path(d) != cache / "work":
            try:
                if time.time() - os.stat(d).st_mtime > 3600:
                    os.rmdir(d)
            except OSError:                              # not empty, or just gone
                pass


def clean(apply: bool, days: float = DAYS) -> int:
    opened, total = open_files(), 0
    for co in checkouts():
        cache = co / ".cache"
        if cache.is_symlink() or not cache.is_dir():
            continue
        groups: dict = {}
        for u, size in list(stale(cache.resolve(), days, opened)):
            if apply and not delete(u, days):
                continue
            rel = u.relative_to(cache.resolve()).parts
            k = "/".join(rel[:3] if rel[:2] == ("work", "cad-speed") else rel[:2] if rel[0] == "work" else rel[:1])
            n, b = groups.get(k, (0, 0))
            groups[k] = (n + 1, b + size); total += size
        if apply:
            prune_empty(cache)
        for k, (n, b) in sorted(groups.items(), key=lambda x: -x[1][1]):
            if b > 1e6:
                print(f"  {b / 1e9:7.2f} GB {n:6d}  {co.name}/.cache/{k}")
    print(f"{time.strftime('%Y-%m-%d %H:%M')} {'deleted' if apply else 'would delete'} {total / 1e9:.1f} GB unused for {days:g} days")
    return 0


def install():
    """Once a day at 12:47, or at the next wake; replaces the hourly storage retry (ch.robot-learning-lab.storage)."""
    if sys.platform != "darwin":
        raise SystemExit("--install supports macOS only")
    main = checkouts()[0]
    log = str(main / ".cache/cleanup.log")
    agents, domain = Path.home() / "Library/LaunchAgents", f"gui/{os.getuid()}"
    old = agents / "ch.robot-learning-lab.storage.plist"
    if old.exists():
        subprocess.run(["launchctl", "bootout", domain, str(old)], capture_output=True)
        old.unlink()
    path = agents / f"{LABEL}.plist"
    path.write_bytes(plistlib.dumps(dict(
        Label=LABEL, ProgramArguments=["/usr/bin/python3", "-B", str(main / "infra/storage/cleanup.py"), "--apply"],
        WorkingDirectory=str(main), StartCalendarInterval=dict(Hour=12, Minute=47), ProcessType="Background",
        StandardOutPath=log, StandardErrorPath=log)))
    subprocess.run(["launchctl", "bootout", domain, str(path)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--days", type=float, default=DAYS)
    a = ap.parse_args()
    raise SystemExit(install() if a.install else clean(a.apply, a.days))
