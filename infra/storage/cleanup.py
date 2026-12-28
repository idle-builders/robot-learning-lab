#!/usr/bin/env python3
"""Daily cleanup of .cache/ in the main checkout and every worktree: what nobody used for 3 days is deleted.

Everything in .cache/ can be rebuilt by definition (owner 2026-12-28), so age is the only rule and there is no keep list. Something
that must stay does not belong there: designs are scripts in Git, training weights live on the private archive.

  python3 infra/storage/cleanup.py               # dry run: what would go, and how much
  python3 infra/storage/cleanup.py --apply       # delete it
  python3 infra/storage/cleanup.py --install     # macOS: run --apply once a day (launchd, ch.robot-learning-lab.cleanup)

Used = written, or read through the shared stores: reading a file does not renew its access time on APFS, so cachefs.used()
does on every cache hit. Store files expire independently. Part versions, labelled checks and ordinary runs expire as
whole directories. Skipped: anything with an open file, a held lock or an environment file in it, and lock files and
databases that stand on their own. A lock or database merely lying in an unused folder does not keep the folder."""
from __future__ import annotations

import argparse
import errno
import fcntl
import os
import plistlib
import stat
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DAYS = 3
STORES = ("cad-speed/cache", "cad-speed/results", "mount-check/canon", "roll-flip/solids")     # below .cache/work: one entry per file
STATE = (".lock",) + tuple(ext + suffix for ext in (".db", ".sqlite", ".sqlite3")
                          for suffix in ("", "-shm", "-wal", "-journal"))
LABEL = "ch.robot-learning-lab.cleanup"


def checkouts() -> list[Path]:
    out = subprocess.run(["git", "worktree", "list", "--porcelain", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for line in out.split("\0") if line.startswith("worktree ") and ((p := Path(line[9:])) / ".git").exists()]


def open_files() -> set[str]:
    r = subprocess.run(["lsof", "-nP", "-w", "-Fn"], capture_output=True, text=True, errors="replace")
    files = {line[1:] for line in r.stdout.splitlines() if line.startswith("n/")}
    if not files:
        raise SystemExit("lsof listed no open files; nothing deleted")
    return files


def directory(p: Path) -> bool:
    return not p.is_symlink() and p.is_dir()


def children(folder: Path) -> list[Path]:
    try:
        return list(folder.iterdir()) if directory(folder) else []
    except (FileNotFoundError, NotADirectoryError):
        return []  # concurrent build or worktree removal


def units(cache: Path) -> list[Path]:
    """Keep ordinary runs whole. Descend only into layouts with independent entries."""
    out = []
    for top in children(cache):
        if top.name != "work":
            out.append(top)
            continue
        for group in children(top):
            if not directory(group):
                out.append(group)
            elif group.name == "parts":
                for comp in children(group):
                    if directory(comp) and (not comp.name.startswith(".") or comp.name == ".final-logs"):
                        out.extend(children(comp))
                    else:  # interrupted build scratch is one unit
                        out.append(comp)
            elif any(s.startswith(group.name + "/") for s in STORES):
                for sub in children(group):
                    if directory(sub) and sub.relative_to(top).as_posix() in STORES:
                        out.extend(Path(d) / f for d, _, fs in os.walk(sub) for f in fs)
                    elif directory(sub) and sub.relative_to(top).as_posix() == "cad-speed/checks":
                        out.extend(children(sub))
                    else:
                        out.append(sub)
            elif group.name == "gen-cache":
                out.extend(children(group))
            else:
                out.append(group)
    return out


def last_used(p: Path) -> tuple[float, int]:
    """Newest write or marked use and bytes on disk; never stale (inf) when it is state or holds an environment file."""
    newest = size = 0
    todo = [p]
    while todo:
        q = todo.pop()
        if q == p and q.name.lower().endswith(STATE) or q.name == ".env" or q.name.startswith(".env."):
            return float("inf"), 0
        st = q.lstat()
        if stat.S_ISDIR(st.st_mode):
            todo.extend(q.iterdir())
            newest = max(newest, st.st_mtime)
        else:
            newest = max(newest, st.st_mtime, st.st_atime, st.st_ctime)
        size += st.st_blocks * 512
    return newest, size


def stale(cache: Path, days: float, opened: set[str]):
    limit = time.time() - days * 86400
    in_use = {o for o in opened if o.startswith(str(cache) + os.sep)}
    for u in units(cache):
        if u.parent == cache / "work" and str(cache / "storage-locks" / (u.name + ".lock")) in in_use:
            continue
        try:
            used, size = last_used(u)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if used < limit and not any(o == str(u) or o.startswith(str(u) + os.sep) for o in in_use):
            yield u, size


def delete(cache: Path, u: Path, days: float):
    """Pin each ancestor without following links, even if a writer changed one since discovery."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        with ExitStack() as stack:
            root = parent = os.open(cache, flags)
            stack.callback(os.close, root)
            for name in u.parent.relative_to(cache).parts:
                parent = os.open(name, flags, dir_fd=parent)
                stack.callback(os.close, parent)
            # Part hits and publishers take the same component lock through their last use mark.
            fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st = os.stat(u.name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISDIR(st.st_mode):                 # a lock some process holds in there: in use
                for _, _, files, fd in os.fwalk(u.name, dir_fd=parent):
                    for name in files:
                        if name.endswith(".lock"):
                            lock = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                            stack.callback(os.close, lock)
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(st, u.lstat()) or last_used(u)[0] >= time.time() - days * 86400:
                return False
            if not stat.S_ISDIR(st.st_mode):
                os.unlink(u.name, dir_fd=parent)
                return True
            # Withdraw the whole unit first. An interruption leaves only disposable scratch.
            trash = ".deleting-" + uuid.uuid4().hex
            os.rename(u.name, trash, src_dir_fd=parent, dst_dir_fd=root)
            for _, dirs, files, fd in os.fwalk(trash, topdown=False, dir_fd=root):
                for name in files:
                    os.unlink(name, dir_fd=fd)
                for name in dirs:
                    if stat.S_ISLNK(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                        os.unlink(name, dir_fd=fd)
                    else:
                        os.rmdir(name, dir_fd=fd)
            os.rmdir(trash, dir_fd=root)
            return True
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EAGAIN):
            return False
        raise


def clean(apply: bool, days: float = DAYS) -> int:
    opened, total = open_files(), 0
    for co in checkouts():
        cache = co.resolve() / ".cache"
        if cache.is_symlink() or not cache.is_dir():
            continue
        groups: dict = {}
        for u, size in list(stale(cache, days, opened)):
            if apply and not delete(cache, u, days):
                continue
            rel = u.relative_to(cache).parts
            k = "/".join(rel[:3] if rel[:2] == ("work", "cad-speed") else rel[:2] if rel[0] == "work" else rel[:1])
            n, b = groups.get(k, (0, 0))
            groups[k] = (n + 1, b + size); total += size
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
    agents.mkdir(parents=True, exist_ok=True)
    Path(log).parent.mkdir(exist_ok=True)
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
