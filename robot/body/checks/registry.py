"""A check is one module in modules/ that registers a function run(ctx) -> result under a name.
Result shape (every check, no pass/fail):
  per_part      {part: {...measurements in native units...}}
  worst_cases   [{part, mating_part, pose, location_mm, value, unit, what}]   worst first
  bad_events    {name: count}   findings only: a part ready to print reads 0 on every key
  context       {name: count}   counts that are no finding (totals, by-design cases, what was left out); kept in report and summary
  evidence      [repo-relative paths]
  notes         free text (method, resolution)
"""
import fnmatch
import importlib
import pkgutil

CHECKS = {}


def register(name, applies=None, context=()):
    """applies(ctx) -> bool: does the check apply to the scoped parts (default: always). context: the bad_events keys (fnmatch
    patterns) that are counts without a finding; split() moves them to the result's `context`, so bad_events holds findings only
    and a correct part can read zero (owner 2026-11-30: "the goal is zero")."""
    def deco(fn):
        CHECKS[name] = dict(run=fn, applies=applies or (lambda ctx: True), doc=(fn.__doc__ or "").strip(), context=tuple(context))
        return fn
    return deco


def split(name, res):
    """Move the counts check `name` declares as context from res["bad_events"] to res["context"] (idempotent; in place)."""
    pats = (CHECKS.get(name) or {}).get("context") or ()
    be = res.get("bad_events") if isinstance(res, dict) else None
    if not pats or not isinstance(be, dict):
        return res
    ctxd = res.setdefault("context", {})
    for k in [k for k in be if k != "parts_failed" and any(fnmatch.fnmatchcase(k, p) for p in pats)]:
        ctxd[k] = be.pop(k)
    return res


def load_all():
    import checks.modules as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"checks.modules.{m.name}")
    return CHECKS
