"""Replay the generator cache history under other build rules and report what each would have saved
(docs/research/build-and-landing.md). Reads the entries in the shared gen-cache and recovers source versions from Git
and live checkouts. Builds nothing.

  .venv/bin/python -B robot/body/bom/replay_history.py [--since 2026-12-13] [--json OUT]

A rule is a key function over a recorded run. Under a rule a run is avoided when an earlier run (finished, or still
running when this one started) of the same generator had the same key; the run's real outputs must then equal that
earlier run's outputs, or the rule would have handed out a wrong body: those are counted as wrong reuses."""
from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import glob
import hashlib
import io
import json
import os
import subprocess
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body"))


# ------------------------------------------------------------------------------------------------ history
def load_runs(since: str):
    import gencache as GC
    S = GC.store() / "entries"
    runs = []
    for g in sorted(os.listdir(S)):
        for f in glob.glob(f"{S}/{g}/*.json"):
            e = json.load(open(f))
            end = dt.datetime.strptime(e["at"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
            if e["at"][:10] < since:
                continue
            secs = float(e.get("seconds") or 0)
            runs.append(dict(gen=g, start=end - secs, end=end, secs=secs, checkout=Path(e["checkout"]).name,
                             reads=e["reads"], dirs=e.get("dirs", {}), outputs=e["outputs"], command=e["command"],
                             dirs_import=e.get("dirs_import", {}), deleted=e.get("deleted", []),
                             peak=e.get("peak_gb")))
    runs.sort(key=lambda r: r["start"])
    return runs


def feedback_sets(runs):
    """Per generator, the reads that are feedback (its own outputs, or files a later generator writes), as make treats them."""
    import make
    plan, _ = make.generators()
    order = [g["id"] for g, _ in plan]
    pos = {g: i for i, g in enumerate(order)}
    writes = collections.defaultdict(set)
    for r in runs:
        writes[r["gen"]] |= set(r["outputs"])
    fb = {}
    for g in writes:
        p = pos.get(g, len(order))
        earlier = set().union(*(writes[h] for h in writes if pos.get(h, len(order)) < p))
        later = set().union(*(writes[h] for h in writes if pos.get(h, len(order)) > p))
        fb[g] = (earlier, later)
    return fb


def is_feedback(r, path, fb):
    earlier, later = fb[r["gen"]]
    return path not in earlier and (path in r["outputs"] or path in later)


# ------------------------------------------------------------------------------------------------ normalized code
SOURCES = {}                                         # raw sha256 -> source text (for the function-level rule)


def py_versions(paths):
    """{raw sha256: normalized hash} for every version of these .py files in Git (all refs) and on disk in every checkout."""
    import gencache as GC
    checkouts = GC.live_checkouts()
    out = {}
    def add(b: bytes):
        raw = hashlib.sha256(b).hexdigest()
        SOURCES.setdefault(raw, b)
        if raw not in out:
            out[raw] = GC.py_sha(b) or raw
    for p in paths:
        revs = subprocess.run(["git", "log", "--all", "--format=%H", "--", p], cwd=ROOT, capture_output=True, text=True).stdout.split()
        for rev in revs:
            b = subprocess.run(["git", "show", f"{rev}:{p}"], cwd=ROOT, capture_output=True).stdout
            if b:
                add(b)
        for co in checkouts:
            f = co / p
            if f.is_file():
                add(f.read_bytes())
    return out


_FV = {}


def function_view(raw: str, used: frozenset) -> str:
    """Function-level rule: a module counts through its module-level statements (imports, constants) and the top-level
    functions / classes whose names the run's other code mentions, closed over the names those use. Comments and
    docstrings never count. raw unknown (version not in Git or on disk): raw."""
    b = SOURCES.get(raw)
    if b is None:
        return raw
    k = (raw, used)
    if k in _FV:
        return _FV[k]
    try:
        tree = ast.parse(b)
    except SyntaxError:
        _FV[k] = raw
        return raw
    defs, other = {}, []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[n.name] = n
        elif not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)):
            other.append(n)
    names = lambda node: {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} | {x.attr for x in ast.walk(node) if isinstance(x, ast.Attribute)}
    need = {d for d in defs if d in used}
    for n in other:
        need |= names(n) & set(defs)
    todo = list(need)
    while todo:
        for x in names(defs[todo.pop()]) & set(defs):
            if x not in need:
                need.add(x); todo.append(x)
    def dump(n):
        for x in ast.walk(n):
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and x.body:
                b0 = x.body[0]
                if isinstance(b0, ast.Expr) and isinstance(getattr(b0, "value", None), ast.Constant) and isinstance(b0.value.value, str):
                    x.body = x.body[1:] or [ast.Pass()]
        return ast.dump(n, include_attributes=False)
    out = "f" + hashlib.sha256("\n".join([dump(n) for n in other] + [dump(defs[d]) for d in sorted(need)]).encode()).hexdigest()
    _FV[k] = out
    return out


_USED = {}


def used_names(r) -> frozenset:
    """Every identifier in the run's own script and the .py files it read (their versions as read), per module path."""
    key = id(r)
    if key in _USED:
        return _USED[key]
    toks = set()
    for p, h in r["reads"].items():
        if p.endswith(".py") and h in SOURCES:
            try:
                for t in tokenize.tokenize(io.BytesIO(SOURCES[h]).readline):
                    if t.type == tokenize.NAME:
                        toks.add((p, t.string))
            except (tokenize.TokenError, SyntaxError, IndentationError):
                pass
    _USED[key] = toks
    return toks


# ------------------------------------------------------------------------------------------------ rules
TOOLING = ("infra/", "robot/body/bom/definitions.py", "robot/body/bom/bom_config.py", "robot/body/bom/schema.json",
           "robot/body/bom/compose.py", "robot/body/bom/files.py", "ezdxf.ini", "__editable__", "data/",
           "robot/body/checks/cachefs.py")


def make_rule(fb, norm=None, drop=(), dirs="all", jnorm=False, iface=False, funcs=False, import_versions=None):
    """dirs: "all" folder listings count (today), "data" only glob:/values: keys (not plain folder listings such as the
    import system's listing of robot/body), "none" no listings."""
    from gencache import IMPORT_DIR, STRICT_KEYS

    def key(r):
        strict = import_versions is not None and r["gen"] in STRICT_KEYS
        items = []
        for p, h in r["reads"].items():
            if is_feedback(r, p, fb) or p.startswith(drop):
                continue
            if funcs and p.endswith(".py") and p != (r["command"][2] if len(r["command"]) > 2 else ""):
                toks = used_names(r)
                h = function_view(h, frozenset(n for q, n in toks if q != p))
            elif not strict and norm is not None and p.endswith(".py"):
                h = norm.get(h, h)
            if iface and p.endswith(".json") and p.startswith("artifacts/"):
                h2 = manifest_view(h, r["reads"])
                if h2 != h:
                    items.append((p, h2)); continue
            if jnorm and p.endswith(".json") and p.startswith("artifacts/"):
                h = json_norm(h)
            items.append((p, h))
        dl = {"all": r["dirs"], "none": {}, "data": {k: v for k, v in r["dirs"].items() if k.startswith(("glob:", "values:"))},
              "values": {k: v for k, v in r["dirs"].items() if k.startswith("values:")}}[dirs]
        if import_versions is not None and not strict and IMPORT_DIR in dl:
            raw = dl[IMPORT_DIR]
            imports = r["dirs_import"].get(IMPORT_DIR) or import_versions.get(raw)
            if imports:
                dl = {**dl, IMPORT_DIR: "imports:" + imports}
        return (r["gen"], json.dumps(r["command"]), tuple(sorted(items)), tuple(sorted(dl.items())))
    return key


TIMING = ("seconds", "wall_time", "elapsed", "timestamp", "made_at", "generated_at")
_JN = {}


def json_norm(sha: str) -> str:
    """A JSON output or input by content without timing fields (builders write their own run time into reports, so two
    runs of the same build never match byte for byte). Needs the blob; without it the raw sha."""
    if sha in _JN:
        return _JN[sha]
    import gencache as GC
    b = GC.blob(sha)
    out = sha
    if b.exists():
        try:
            def strip(o):
                if isinstance(o, dict):
                    return {k: strip(v) for k, v in o.items() if not any(t in k.lower() for t in TIMING + PROVENANCE)}
                if isinstance(o, list):
                    return [strip(v) for v in o]
                return o
            out = "j" + hashlib.sha256(json.dumps(strip(json.load(open(b))), sort_keys=True).encode()).hexdigest()
        except Exception:  # noqa: BLE001
            pass
    _JN[sha] = out
    return out


NORM_JSON = [False]
PROVENANCE = ("sha256", "source_manifest", "manifest_sha")   # outputs that cite an input's hash: provenance, not geometry
_MV = {}


def manifest_view(sha: str, reads: dict) -> str:
    """Interface rule: a body manifest (JSON with a parts list) counts only through the part entries whose mesh / STEP
    file this run opened, plus everything that is not a part (joints, controls, frames). None if not a manifest."""
    import gencache as GC
    b = GC.blob(sha)
    if not b.exists():
        return sha
    k = (sha, frozenset(p for p in reads if not p.endswith(".json")))
    if k in _MV:
        return _MV[k]
    out = sha
    try:
        m = json.load(open(b))
        if isinstance(m, dict) and isinstance(m.get("parts"), list):
            used = [pt for pt in m["parts"] if any(isinstance(pt.get(f), str) and pt.get(f) in reads for f in ("mesh", "native_step", "step"))]
            rest = {kk: v for kk, v in m.items() if kk not in ("parts", "result_id", "version")}
            out = "m" + hashlib.sha256(json.dumps([rest, used], sort_keys=True).encode()).hexdigest()
    except Exception:  # noqa: BLE001
        pass
    _MV[k] = out
    return out


def out_key(r):
    if NORM_JSON[0]:
        outputs = tuple(sorted((p, json_norm(h) if p.endswith(".json") else h) for p, h in r["outputs"].items()))
    else:
        outputs = tuple(sorted(r["outputs"].items()))
    return outputs, tuple(sorted(r["deleted"]))


def replay(runs, key, inflight=True):
    """Returns per run: None (runs) or (how, earlier run): 'cached' if that run had finished, 'inflight' if still running."""
    by = collections.defaultdict(list)                # key -> runs that really executed under this rule
    res = []
    for r in runs:                                    # runs sorted by start
        k = key(r)
        prior = [s for s in by[k] if inflight or s["end"] <= r["start"]]
        hit = None
        if prior:
            s = min(prior, key=lambda s: s["end"])    # the one that finishes first serves this request
            hit = ("cached" if s["end"] <= r["start"] else "inflight", s)
        else:
            by[k].append(r)
        res.append(hit)
    return res


def summarize(name, runs, res):
    saved = collections.Counter(); n = collections.Counter(); wrong = []; wait_saved = 0.0
    for r, h in zip(runs, res):
        if h is None:
            continue
        how, s = h
        if out_key(r) != out_key(s):
            wrong.append((r["gen"], r["checkout"], s["checkout"]))
            continue
        n[how] += 1; saved[how] += r["secs"]
        wait_saved += r["secs"] - (max(0.0, s["end"] - r["start"]) if how == "inflight" else 0.0)
    total = sum(r["secs"] for r in runs)
    return dict(rule=name, runs=len(runs), total_h=round(total / 3600, 1),
                avoided_runs=sum(n.values()), saved_h=round(sum(saved.values()) / 3600, 1),
                saved_pct=round(100 * sum(saved.values()) / total, 1),
                by_how={k: dict(runs=n[k], h=round(saved[k] / 3600, 1)) for k in n},
                agent_wait_saved_h=round(wait_saved / 3600, 1),
                wrong_reuses=len(wrong), wrong_examples=wrong[:5])


# ------------------------------------------------------------------------------------------------ contention
def concurrency(runs):
    """For each run, the time-averaged number of other generator runs going on during it."""
    ev = sorted([(r["start"], 1) for r in runs] + [(r["end"], -1) for r in runs])
    import bisect
    times = [t for t, _ in ev]; level = []; cur = 0
    for _, d in ev:
        cur += d; level.append(cur)
    out = []
    for r in runs:
        i = bisect.bisect_right(times, r["start"]); j = bisect.bisect_left(times, r["end"])
        if r["secs"] <= 0:
            out.append(0.0); continue
        acc, t = 0.0, r["start"]; lv = level[i - 1] if i else 0
        for k in range(i, j):
            acc += (times[k] - t) * lv; t = times[k]; lv = level[k]
        acc += (r["end"] - t) * lv
        out.append(max(0.0, acc / r["secs"] - 1))
    return out


def contention_model(runs):
    """Slowdown of a generator as a function of how many others ran beside it: seconds / that generator's fastest run with
    0-1 others, binned by concurrency. Only generators with >= 5 runs and identical outputs groups are not required."""
    conc = concurrency(runs)
    best = {}
    for r, c in zip(runs, conc):
        if c < 1.0 and r["secs"] > 30:
            best[r["gen"]] = min(best.get(r["gen"], 1e9), r["secs"])
    bins = collections.defaultdict(list)
    for r, c in zip(runs, conc):
        if r["gen"] in best and r["secs"] > 30:
            bins[min(int(round(c)), 6)].append(r["secs"] / best[r["gen"]])
    import statistics
    return {k: dict(n=len(v), median_slowdown=round(statistics.median(v), 2)) for k, v in sorted(bins.items())}


# ------------------------------------------------------------------------------------------------ workflow attribution
def branch_changes():
    """{worktree / branch name: source files its branch changed} from main's "Merge NAME" commits and live worktrees."""
    import re
    ch = collections.defaultdict(set)
    log = subprocess.run(["git", "log", "main", "--merges", "--since=2026-12-01", "--format=%H %s"], cwd=ROOT,
                         capture_output=True, text=True).stdout.splitlines()
    for l in log:
        h, subj = l.split(" ", 1)
        m = re.match(r"Merge (?:branch ')?([\w.-]+)", subj)
        if m:
            ch[m.group(1)] |= set(subprocess.run(["git", "diff", "--name-only", f"{h}^1...{h}^2"], cwd=ROOT,
                                                 capture_output=True, text=True).stdout.split())
    for blk in subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n\n"):
        m = re.search(r"branch refs/heads/(.*)", blk)
        if m and m.group(1) != "main":
            ch[m.group(1)] |= set(subprocess.run(["git", "diff", "--name-only", "main..." + m.group(1)], cwd=ROOT,
                                                 capture_output=True, text=True).stdout.split())
    return {k: {f for f in v if not f.startswith("docs/")} for k, v in ch.items()}


def attribute(runs, safe_key):
    """Each run once, to the first change that would have avoided it:
    keys       a narrower cache key finds an earlier run with the same outputs (validated: outputs equal)
    catch-up   a worktree run that reads nothing its branch changed, directly or through its own earlier runs: it rebuilt
               other agents' changes (focus mode: take those outputs from main's build)
    downstream a worktree run downstream of the branch's own change, beyond the last one per generator: with builds of the
               full chain after landing, a worktree needs only what the agent looks at (kept: the last run)
    shared     own change, but the generator's own script is unchanged: a shared module or data file the branch edited
    own        the generator's own script changed: only faster or smaller builders help
    main       runs in the main checkout not avoided by keys"""
    ch = branch_changes()
    res = replay(runs, safe_key)
    taint = collections.defaultdict(dict)
    last_down = {}
    cls = []
    for r, h in zip(runs, res):
        co = r["checkout"]
        script = r["command"][2] if len(r["command"]) > 2 else ""
        if h is not None and out_key(r) == out_key(h[1]):
            c = "keys"
        elif co == ROOT.name:
            c = "main"
        elif co not in ch:
            c = "unknown branch"
        elif script in ch[co]:
            c = "own"
        elif any(p in ch[co] for p in r["reads"]):
            c = "shared"
        elif any(taint[co].get(p) == x for p, x in r["reads"].items()):
            c = "downstream"
        else:
            c = "catch-up"
        if c in ("own", "shared", "downstream") or (c == "keys" and co in ch and any(taint[co].get(p) == x for p, x in r["reads"].items())):
            taint[co].update(r["outputs"])
        if c == "downstream":
            last_down[(co, r["gen"])] = len(cls)
        cls.append(c)
    for i, c in enumerate(cls):                       # the last downstream run per worktree and generator is still needed
        if c == "downstream" and last_down.get((runs[i]["checkout"], runs[i]["gen"])) == i:
            cls[i] = "downstream (last, kept)"
    tot = collections.Counter(); n = collections.Counter(); per = collections.defaultdict(collections.Counter)
    for r, c in zip(runs, cls):
        tot[c] += r["secs"]; n[c] += 1; per[r["checkout"]][c] += r["secs"]
    avoid = ("keys", "catch-up", "downstream")
    checkouts = {co: dict(before_h=round(sum(c.values()) / 3600, 1),
                          after_h=round(sum(v for k, v in c.items() if k not in avoid) / 3600, 1))
                 for co, c in sorted(per.items(), key=lambda x: -sum(x[1].values()))}
    return {c: dict(runs=n[c], h=round(tot[c] / 3600, 1)) for c in tot}, checkouts


def main():
    import gencache as GC
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-13")
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = load_runs(a.since)
    fb = feedback_sets(runs)
    pys = sorted({p for r in runs for p in r["reads"] if p.endswith(".py")})
    norm = py_versions(pys)
    known = sum(1 for r in runs for p, h in r["reads"].items() if p.endswith(".py") and h in norm)
    allpy = sum(1 for r in runs for p in r["reads"] if p.endswith(".py"))
    print(f"{len(runs)} runs since {a.since}, {sum(r['secs'] for r in runs) / 3600:.1f} h; "
          f".py reads whose version is known from Git or disk: {known}/{allpy}")
    rules = [
        ("today: same inputs, finished runs only", make_rule(fb), False),
        ("shipped keys: import candidates and normalized Python, finished runs only",
         make_rule(fb, norm, import_versions=GC.import_listing_versions(GC.live_checkouts())), False),
        ("1 shared build service: same inputs, also while running", make_rule(fb), True),
        ("2a + code without comments and docstrings", make_rule(fb, norm), True),
        ("2b + tooling imports not counted", make_rule(fb, norm, TOOLING), True),
        ("2c only: plain folder listings not counted", make_rule(fb, dirs="data"), True),
        ("2c + 2a: listings and comments/docstrings", make_rule(fb, norm, dirs="data"), True),
        ("2c + 2a + 2b", make_rule(fb, norm, TOOLING, dirs="data"), True),
        ("2c' + 2a + 2b: the set of definition files not counted either", make_rule(fb, norm, TOOLING, dirs="values"), True),
        ("2d: + timing fields in JSON not counted", make_rule(fb, norm, TOOLING, dirs="values", jnorm=True), True),
        ("2d alone (with 2c): timing fields + plain listings", make_rule(fb, dirs="data", jnorm=True), True),
        ("2 safe set: 2a + 2b + 2c + 2d", make_rule(fb, norm, TOOLING, dirs="data", jnorm=True), True),
        ("3 + per-part interfaces instead of whole-body manifests", make_rule(fb, norm, TOOLING, dirs="data", jnorm=True, iface=True), True),
        ("4 safe set + function-level code dependencies", make_rule(fb, norm, TOOLING, dirs="data", jnorm=True, funcs=True), True),
    ]
    out = []
    for name, key, inflight in rules:
        NORM_JSON[0] = True                           # a reuse is right when outputs match apart from timing fields
        res = replay(runs, key, inflight=inflight)
        s = summarize(name, runs, res); out.append(s)
        print(json.dumps(s))
    att, per = attribute(runs, make_rule(fb, norm, TOOLING, dirs="data", jnorm=True))
    print("attribution (keys = 2a+2b+2c+2d):", json.dumps(att))
    print("per checkout, hours of generator runs today -> with keys, focus mode and builds after landing:")
    for co, v in per.items():
        print(f"  {co:24s} {v['before_h']:5.1f} -> {v['after_h']:5.1f}")
    cm = contention_model(runs)
    print("slowdown by concurrent runs:", json.dumps(cm))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(rules=out, attribution=att, per_checkout=per, contention=cm), indent=1))


if __name__ == "__main__":
    main()
