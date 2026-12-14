"""A check is one module in modules/ that registers a function run(ctx) -> result under a name.
Result shape (every check):
  per_part          {part: {...measurements in native units...}}
  worst_cases       [{part, mating_part, pose, location_mm, value, unit, what}]   worst first
  bad_events        {name: count}   findings only: a part ready to print reads 0 on every key
  findings_by_part  {part: {name: count}}   the same findings by the part each belongs to (a pair's finding to its scoped part);
                    summed over parts it equals bad_events on every key. A finding no part can be named for goes under a key in
                    parentheses ("(scope)", "(joint NAME)", "(step ID)", "(definition FILE)"); reconcile() puts any count a check
                    did not attribute under "(scope)", so no finding is dropped
  context           {name: count}   counts that are no finding (totals, by-design cases, what was left out); kept in report and summary
  A finding is an error or a warning, as the check declares at registration (warnings=; every other finding, parts_failed
  always, is an error). The split per key is the owner's (2026-12-14: "only 0 errors is fine. Some rules are maybe more warnings").
  evidence          [repo-relative paths]
  notes             free text (method, resolution)
Design verification is pass / fail (owner 2026-12-14: a part that fails a check cannot be produced): a check FAILs when any error
count is above 0 or the check did not run to the end; a part FAILs when one of its own errors is above 0 or a check failed on it.
Warnings are counted and listed beside the verdict and never fail it (verdict(), part_verdicts(), verdicts())."""
import fnmatch
import importlib
import pkgutil

CHECKS = {}
SCOPE = "(scope)"         # findings no part is named for


def register(name, applies=None, context=(), warnings=()):
    """applies(ctx) -> bool: does the check apply to the scoped parts (default: always). context: the bad_events keys (fnmatch
    patterns) that are counts without a finding; split() moves them to the result's `context`, so bad_events holds findings only
    and a correct part can read zero (owner 2026-11-30: "the goal is zero"). warnings: the finding keys (fnmatch patterns) that are
    warnings, listed beside the verdict and never failing it; every other finding is an error, so a new key fails until declared
    (owner 2026-12-14, the split per key in .bookkeeping/check-levels-proposal.md)."""
    def deco(fn):
        CHECKS[name] = dict(run=fn, applies=applies or (lambda ctx: True), doc=(fn.__doc__ or "").strip(), context=tuple(context),
                            warnings=tuple(warnings))
        return fn
    return deco


RANGE_KEYS = ("joints_range_differs_from_manifest", "joints_range_manifest_only", "joints_without_range", "joints_not_swept_without_range")


def warning_patterns(checks=None):
    """{check: [warning patterns]} of the registered checks (run.py's plan child writes them into the report: its parent and
    publish_body.py judge without importing the check modules)."""
    return {n: list(c.get("warnings") or ()) for n, c in (CHECKS if checks is None else checks).items()}


def is_warning(key, pats):
    return key != "parts_failed" and any(fnmatch.fnmatchcase(key, p) for p in pats or ())


def levels(counts, pats):
    """(errors, warnings) of {finding: count}: the counts above 0 by the check's warning patterns."""
    err, warn = {}, {}
    for k, v in (counts or {}).items():
        if _num(v) and v > 0:
            (warn if is_warning(k, pats) else err)[k] = v
    return err, warn


def split(name, res):
    """Move the counts check `name` declares as context from res["bad_events"] to res["context"], and out of
    res["findings_by_part"] (idempotent; in place)."""
    pats = (CHECKS.get(name) or {}).get("context") or ()
    be = res.get("bad_events") if isinstance(res, dict) else None
    if not pats or not isinstance(be, dict):
        return res
    ctxd = res.setdefault("context", {})
    is_ctx = lambda k: k != "parts_failed" and any(fnmatch.fnmatchcase(k, p) for p in pats)  # noqa: E731
    for k in [k for k in be if is_ctx(k)]:
        ctxd[k] = be.pop(k)
    fbp = res.get("findings_by_part") or {}
    for p, d in list(fbp.items()):
        for k in [k for k in d if is_ctx(k)]:
            d.pop(k)
        if not d:
            fbp.pop(p)
    return res


# ---------------------------------------------------------------- attributing findings to parts

class Findings:
    """findings_by_part of a check. In a loop over parts, part(n) at the top of each pass attributes to n what the pass added
    to the counter dict `ev` (a pass that ends in `continue` included); add() attributes counts directly. done() -> the dict."""

    def __init__(self, ev=None):
        self.ev, self.by_part, self._cur, self._snap = ev, {}, None, None

    def part(self, n):
        self._close()
        self._cur, self._snap = n, dict(self.ev)

    def _close(self):
        if self._cur is not None:
            for k, v in self.ev.items():
                if isinstance(v, (int, float)):
                    self.add(self._cur, k, v - self._snap.get(k, 0))
            self._cur = None

    def add(self, part, key, n=1):
        n = int(n) if isinstance(n, bool) else n
        if n:
            d = self.by_part.setdefault(part if part is not None else SCOPE, {})
            d[key] = d.get(key, 0) + n

    def count(self, key, parts):
        """One count of `key` for each part in `parts` (a part listed twice counts twice)."""
        for p in parts:
            self.add(p, key)

    def done(self):
        self._close()
        return self.by_part


def owner(scope, *candidates):
    """The part a finding is attributed to: the first candidate in the scope, else the first candidate given, else "(scope)".
    A pair's finding goes to its scoped part (the first named when both are scoped)."""
    sc = set(scope)
    cands = [c for c in candidates if c]
    return next((c for c in cands if c in sc), cands[0] if cands else SCOPE)


def joint_key(j):
    return f"(joint {j})"


def range_findings_by_part(fbp, rfind):
    """Attribute core.range_report's joint counts to "(joint NAME)" keys: they belong to a joint's declared range, not to a part."""
    for d in rfind.get("declared_differs_from_manifest") or []:
        fbp.add(joint_key(d["joint"] if isinstance(d, dict) else d), "joints_range_differs_from_manifest")
    for j in rfind.get("manifest_only") or []:
        fbp.add(joint_key(j), "joints_range_manifest_only")
    for j in rfind.get("without_range") or []:
        fbp.add(joint_key(j), "joints_without_range")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def reconcile(res):
    """After split(): findings_by_part summed over parts against bad_events, per finding key. A count no part carries goes to
    "(scope)" (never dropped; res["unattributed"] names the keys); parts carrying more than bad_events, or a key bad_events does
    not hold, is noted in res["attribution_over"] (a check slip to fix). In place; returns res."""
    be = res.get("bad_events") if isinstance(res, dict) else None
    if not isinstance(be, dict):
        return res
    fbp = res.get("findings_by_part")
    if not isinstance(fbp, dict):
        fbp = res["findings_by_part"] = {}
    for p in res.get("failed_parts") or {}:        # run.py counts each part a check failed on in parts_failed
        fbp.setdefault(p, {})["parts_failed"] = 1
    unattr, over = {}, {}
    for k, v in be.items():
        if not _num(v) or v <= 0:
            continue
        got = sum((d or {}).get(k, 0) for d in fbp.values())
        if got < v:
            fbp.setdefault(SCOPE, {})[k] = fbp.get(SCOPE, {}).get(k, 0) + (v - got)
            unattr[k] = v - got
        elif got > v:
            over[k] = dict(by_parts=got, bad_events=v)
    for d in list(fbp.values()):
        for k, v in d.items():
            if v and not (be.get(k) or 0) > 0 and k not in over:
                over[k] = dict(by_parts=sum((x or {}).get(k, 0) for x in fbp.values()), bad_events=be.get(k))
    for k in ("unattributed", "attribution_over"):
        res.pop(k, None)
    if unattr:
        res["unattributed"] = unattr
    if over:
        res["attribution_over"] = over
    return res


# ---------------------------------------------------------------- verdicts (pass / fail)

def verdict(res, pats=()):
    """(PASS | FAIL, why) of one check result: FAIL when the check failed (on the scope or on any part) or any error is above 0;
    pats: the check's warning patterns (warnings never fail it)."""
    if not isinstance(res, dict):
        return "FAIL", "no result"
    if res.get("failed"):
        return "FAIL", f"check failed: {str(res['failed'])[:200]}"
    why = []
    if res.get("failed_parts"):
        why.append(f"failed on {len(res['failed_parts'])} part(s)")
    err = {k: v for k, v in levels(res.get("bad_events"), pats)[0].items() if k != "parts_failed"}
    if err:
        why.append(", ".join(f"{k} {v:g}" for k, v in err.items()))
    return ("FAIL", "; ".join(why)) if why else ("PASS", "")


def part_findings(res, part, pats=()):
    """(errors, warnings) {key: count > 0} of `part` in a check result; parts_failed (an error) when the check failed on it."""
    err, warn = levels((res.get("findings_by_part") or {}).get(part), pats)
    if part in (res.get("failed_parts") or {}):
        err["parts_failed"] = 1
    return err, warn


def part_verdicts(checks, parts, complete=True, pats=None):
    """{part: dict(verdict, errors {check: {key: n} | "check failed: ..."}, warnings {check: {key: n}})} over the scoped parts.
    A part FAILs on an error only. A check that failed as a whole fails every part (nothing was verified); a run that did not
    finish passes no part. pats: {check: warning patterns}."""
    out = {}
    for n in parts:
        errs, warns = {}, {}
        for c, r in checks.items():
            if not isinstance(r, dict):
                continue
            if r.get("failed"):
                errs[c] = f"check failed: {str(r['failed'])[:160]}"
                continue
            e, w = part_findings(r, n, (pats or {}).get(c))
            if e:
                errs[c] = e
            if w:
                warns[c] = w
        out[n] = dict(verdict="FAIL" if errs or not complete else "PASS", errors=errs, warnings=warns,
                      **({} if complete else dict(why="the run did not finish")))
    return out


def outside_scope(checks, parts, pats=None):
    """dict(errors, warnings), each {check: {key: {name: n}}}: findings attributed to no scoped part (other parts of a whole-body
    check, "(scope)", joints, steps)."""
    sc, out = set(parts), dict(errors={}, warnings={})
    for c, r in checks.items():
        if not isinstance(r, dict):
            continue
        for p, d in (r.get("findings_by_part") or {}).items():
            if p in sc:
                continue
            for lv, got in zip(("errors", "warnings"), levels(d, (pats or {}).get(c))):
                for k, v in got.items():
                    out[lv].setdefault(c, {}).setdefault(k, {})[p] = v
    return out


def verdicts(rep):
    """Verdicts of a run report (run.py): (check_verdicts {check: dict(verdict, why, errors, warnings)}, part_verdicts, overall
    dict(verdict, why, ...)), by the warning patterns the report carries (warning_patterns; none = every finding an error).
    The overall verdict FAILs when the run did not finish, any check fails or no check ran; warnings are counted beside it."""
    checks = rep.get("checks") or {}
    parts = (rep.get("scope") or {}).get("parts") or []
    pats = rep.get("warning_patterns") or {}
    complete = bool(rep.get("complete")) and not rep.get("incomplete_running") and not rep.get("stopped")
    cv = {}
    for c, r in checks.items():
        v, why = verdict(r, pats.get(c))
        e, w = levels(r.get("bad_events") if isinstance(r, dict) else None, pats.get(c))
        cv[c] = dict(verdict=v, why=why, errors=e, warnings=w)
    pv = part_verdicts(checks, parts, complete, pats)
    failing_checks = [c for c, x in cv.items() if x["verdict"] == "FAIL"]
    failing_parts = [n for n, x in pv.items() if x["verdict"] == "FAIL"]
    n_err = sum(v for x in cv.values() for k, v in x["errors"].items() if k != "parts_failed")
    n_warn = sum(v for x in cv.values() for v in x["warnings"].values())
    why = []
    if not complete:
        why.append("RUN DID NOT FINISH" + (f" ({rep['stopped']})" if rep.get("stopped") else ""))
    if failing_checks:
        why.append(f"{len(failing_checks)} of {len(checks)} checks fail ({', '.join(failing_checks)})")
    if failing_parts:
        why.append(f"{len(failing_parts)} of {len(parts)} parts fail")
    if not checks:
        why.append("no check ran")
    overall = dict(verdict="FAIL" if why else "PASS", why="; ".join(why) or f"{len(checks)} checks, {len(parts)} parts, no error",
                   checks_failing=len(failing_checks), checks=len(checks), parts_failing=len(failing_parts), parts=len(parts),
                   errors=n_err, warnings=n_warn)
    return cv, pv, overall


def load_all():
    import checks.modules as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"checks.modules.{m.name}")
    return CHECKS
