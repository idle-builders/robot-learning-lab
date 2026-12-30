"""What a component build read, as content hashes: parts.py compares them to tell whether a version is still current.

A file counts by what it says (content_sha: a STEP without its header, an npz by its arrays; py_sha: code without comments and
docstrings), a folder by its names, and the body definitions by the values a builder asked for (dir_state)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body"))
from checks import cachefs  # noqa: E402,F401  (parts.py uses it)


def py_sha(b: bytes) -> str | None:
    """sha256 of a Python module's code without comments and docstrings ("p" prefix), None if it does not parse."""
    import ast
    try:
        tree = ast.parse(b)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            b0 = node.body[0]
            if isinstance(b0, ast.Expr) and isinstance(getattr(b0, "value", None), ast.Constant) and isinstance(b0.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return "p" + hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()[1:]


def raw_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def content_sha(p: Path) -> str:
    """sha256 of what a file says, not of the bytes a writer stamps on it: a STEP without its HEADER (OpenCascade writes the
    time into it), an npz by its arrays (zip members carry their write time), a binary STL without its 80-byte header.
    Without this every rerun of a builder reads as a change and nothing downstream is ever reused. Prefixed so a content
    hash never equals a raw one."""
    suf = p.suffix.lower()
    if suf in (".step", ".stp"):
        b = re.sub(rb"HEADER;.*?ENDSEC;", b"", p.read_bytes(), count=1, flags=re.S)
        return "c" + hashlib.sha256(b).hexdigest()[1:]
    if suf == ".npz":
        try:
            import numpy as np
            h = hashlib.sha256()
            with np.load(p, allow_pickle=False) as z:
                for k in sorted(z.files):
                    a = z[k]; h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
            return "c" + h.hexdigest()[1:]
        except Exception:  # noqa: BLE001  unreadable: fall back to the bytes
            pass
    if suf == ".stl":
        b = p.read_bytes()
        if not b[:5].lower() == b"solid":
            return "c" + hashlib.sha256(b[80:]).hexdigest()[1:]
    return raw_sha(p)


GLOB_SKIP = {"__pycache__", ".git", "node_modules"}     # as definitions.SKIP_DIRS
_VALUES_CACHE: dict = {}


def values_state(root: Path, rel: str) -> str:
    """State of a "values:joints" / "values:config:<definition>" / "values:body" key (readhook, robot/body/bom/bom_config.py): sha256 of the
    declared joint ranges / the definition's config block, read from the definitions under root."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_defs_{len(_VALUES_CACHE)}", root / "robot/body/bom/definitions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.discover(root)
    key = (os.environ.get("APE0_LEGS"),) + tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    if key not in _VALUES_CACHE:
        _VALUES_CACHE[key] = mod.Definitions(files)
    D = _VALUES_CACHE[key]
    what = rel[len("values:"):]
    if what == "joints":
        v = {n: d["range_deg"] for n, d in sorted(D.joints.items())}
    elif what.startswith("config:"):
        v = {k: x.get("value") for k, x in sorted(D.config.get(what[len("config:"):], {}).items())}
    elif what == "body":                                # the declared robot body (bom_config.body)
        v = {k: x for k, x in (D.body or {}).items() if k != "file"}
    elif what.startswith("part:"):                      # the claiming entry's declared values (bom_config.part_entry)
        import fnmatch
        n = what[len("part:"):]
        e = next((e for e in D.entries if any(fnmatch.fnmatchcase(n, p) for p in mod.names_of(e["match"]))), None)
        v = {k: x for k, x in (e or {}).items() if k not in ("file", "index")} if e else None
    else:
        return "unknown-values-key"
    return hashlib.sha256(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest()[:16]


def dir_state(root: Path, rel: str) -> str:
    """A folder's listing (names), or for a "glob:TOP/**/*SUFFIX" key (readhook: the body definitions' search) the sorted
    repository paths below TOP whose name ends in SUFFIX: only the files the search can return, not every folder it walks."""
    if rel.startswith("values:"):
        return values_state(root, rel)
    if rel.startswith("glob:"):
        top, _, pat = rel[5:].partition("/**/*")
        hits = []
        for d, dirs, files in os.walk(root / top):
            dirs[:] = sorted(x for x in dirs if x not in GLOB_SKIP)
            hits += [os.path.relpath(os.path.join(d, f), root) for f in sorted(files) if f.endswith(pat)]
        return hashlib.sha256("\n".join(sorted(hits)).encode()).hexdigest()[:16]
    p = root / rel
    try:
        names = sorted(os.listdir(p))
    except OSError:
        return "missing"
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]
