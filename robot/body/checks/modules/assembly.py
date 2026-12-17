"""assembly: walk the declared assembly order (the `assembly` sections of the body definitions) and measure, step by step, whether each part can be inserted
along its direction and each screw reached by its driver, given only what is already assembled at that step.

Order: the `assembly` sections of the body definitions (robot/**/<builder>.bom.yaml, robot/body/bom/definitions.py), as
`assemblies` -> {name: {after: [assemblies built before this one; all their parts are present at its start],
base: [parts present at the start], steps: [...]}}, listed in build order. A step names a `part` (name, glob or list; several
parts move together as one rigid group, e.g. a part with the steel sleeves pressed into it) or a `screw` (name, glob or list),
optionally `with` (hardware and mesh-less parts that go in with the step and are not measured: the nuts, washers and spacers on
those screws, threaded sleeves pressed into the part, parts without geometry), a `direction` (manifest-frame vector, the
direction the part travels while it goes in; the part comes from final position minus t x direction; or "screw axis" = head
toward tip of each screw), and either `seeded` (drafted by checks/assembly_seed.py, not confirmed) or `confirmed` (what
supports it: the check measurement or the designer) with `derived` (how it was drafted).
Frame: the manifest frame (every joint at 0, manifest_T): the parts as drawn, on the bench; the steps' directions are declared in it.

Part step: the group is translated back along -direction in 1 mm samples (0 < t <= its own travel: until its box clears every
assembled part's box, capped at PATH_CAP_MM) and its overlap volume
(exact boolean of the coarse screening solids, checks/screwlib.screen, as connectivity: an unscoped run would otherwise
tessellate every supplier STEP at 0.03 mm, T-c4sy9d) is measured against every part assembled before it; a sample is only
booleaned against parts whose box it reaches. Reported: first_contact_mm (the largest sampled t with overlap, refined by
bisection to 0.01 mm: where the part first touches coming in from outside), the maximum overlap along the path (mm3) with the
part that has it, and the overlap at the final position (seat, t = 0: interference by design, not a path finding); apart from
the seat: path_first_contact_mm (first touch of a part that does not overlap at the seat) and seat_parts_released_at_mm (where
the seat-overlapping parts let go; = max_mm when they never do). Thin
obstacles thinner than the sample step can be stepped over. Seat overlaps and the first path contact apart from the seat are
confirmed by the exact OCC common of the two STEPs where both parts have one (confirm_exact; coarse values kept beside it).
A subassembly whose parts all enter another assembly in one step (a bench unit, units()) is built before that assembly.
Screw step: driver path (driver_access.measure_screw: tool blade cylinder from the head outward, data/tools.json) against the
parts assembled at that step only (Walker.screw_at_step, the same measurement driver_access reports per screw; a body shell
already on at the step is in the way like any part, listed in `shells_present_at_step`); `closed_in_by` lists parts named later (this assembly's later steps and every later
assembly) that would block the same path within the driver's reach (data/tools.json path min_length_mm from the head: the blade
and the hand behind it, as driver_access's first-length obstruction), with their distance from the head (`closed_in_from_mm`);
later parts further out on the path are listed apart with their distance (`closed_in_beyond_reach`); body shells going on later
over it are listed apart, `covered_later_by`: covering screws is what a cover does). Also per screw the parts it touches that are not assembled yet at its step.
Screws are the parts a definition declares as hardware with spec kind screw. Coverage, whole body (every manifest part, the raw manifest including parts without a
mesh): parts (non-hardware solids, sleeves included), screws, and other hardware (nuts, washers, spacers, inserts) that no
assembly names; per assembly the same on its own links. Measurements and counts only."""
from __future__ import annotations

import fnmatch
import json
import sys
import time
from pathlib import Path

import numpy as np

from checks import bodylib as BL
from checks import screwlib as SL
from checks.core import DATA, ROOT, step_turn_T, tick
from checks.registry import Findings, owner, register

EPS_MM3 = 1e-3
COVER_ROLE = "body_shell"
EXACT_MIN_MM3 = 0.01     # an exact OCC common at or below this is contact, not overlap
PATH_CAP_MM = 300.0      # the longest insertion path measured (mm): a part travels until its box clears every assembled part's box, at most this


def definitions():
    sys.path.insert(0, str(ROOT / "robot/body/bom"))
    import definitions as DEF
    return DEF


def load_order(names, defs=None):
    """The declared assembly order (the `assembly` sections of the body definitions, robot/body/bom/definitions.py) resolved
    against the manifest part names, plus the definition findings about it."""
    D = defs or definitions().load()
    order = D.order(list(names))
    order["definition_findings"] = [f for f in D.findings if f["kind"].startswith(("step_", "subassembly_"))]
    order["entered_as_unit"] = units(order, list(names))
    return order


def units(order, names):
    """Subassemblies built apart (a bench) that enter another assembly as one step: B enters A at step s when every part B
    names (base and part steps) is in s's part / with lists, and neither is built before the other through `after`. From the
    declared data only (no schema field says it). Returns {B: [{into: A, step: id}]}."""
    asm, out = order["assemblies"], {}
    for b, B in asm.items():
        pb = set(resolve(names, B.get("base", [])))
        for st in B.get("steps", []):
            pb |= set(resolve(names, st.get("part")))
        if not pb:
            continue
        for a, A in asm.items():
            if a == b or b in prerequisites(order, a) or a in prerequisites(order, b):
                continue
            for st in A.get("steps", []):
                if "part" in st and pb <= set(resolve(names, st.get("part"))) | set(resolve(names, st.get("with"))):
                    out.setdefault(b, []).append(dict(into=a, step=st.get("id")))
                    break
    return out


def names_of(spec):
    if spec is None:
        return []
    return [spec] if isinstance(spec, str) else list(spec)


def resolve(parts, spec):
    """Part names in `parts` (names in manifest order) matching a name / glob / list of them."""
    pats = names_of(spec)
    return [n for n in parts if any(fnmatch.fnmatchcase(n, p) for p in pats)]


def build_order(order):
    """Assembly names in build order: file order, moved after the assemblies each names in `after` and after the bench
    subassemblies that enter it as one step (units)."""
    asm = order["assemblies"]
    out, seen = [], set()
    before = {}
    for b, into in order.get("entered_as_unit", {}).items():
        for e in into:
            before.setdefault(e["into"], []).append(b)

    def visit(n, stack=()):
        if n in seen or n not in asm:
            return
        if n in stack:
            raise ValueError(f"assembly order: cycle in `after` through {n}")
        for m in asm[n].get("after", []) + before.get(n, []):
            visit(m, stack + (n,))
        seen.add(n); out.append(n)
    for n in asm:
        visit(n)
    return out


def prerequisites(order, name):
    """Every assembly that must be built before `name` (transitive `after`)."""
    asm, out, todo = order["assemblies"], [], list(order["assemblies"][name].get("after", []))
    while todo:
        m = todo.pop(0)
        if m in out or m not in asm:
            continue
        out.append(m); todo += asm[m].get("after", [])
    return out


def named_in(parts, a):
    """{part name: [step ids]} that assembly `a` names: base, part / screw steps and their `with` lists."""
    out = {}
    for n in resolve(parts, a.get("base", [])):
        out.setdefault(n, []).append("base")
    for st in a.get("steps", []):
        for key in ("part", "screw", "with"):
            for n in resolve(parts, st.get(key)):
                out.setdefault(n, []).append(st.get("id"))
    return out


_CLAIMS = {}


def use_claims(names, defs=None):
    """Resolve the definitions' part entries once for these manifest names (hardware_kind reads them)."""
    D = defs or definitions().load()
    _CLAIMS.clear(); _CLAIMS.update(D.claims(list(names)))
    return D


def hardware_kind(p):
    """The kind a part's definition declares: its spec kind (screw / nut / washer / spacer / ...) for hardware, else None."""
    e = _CLAIMS.get(p["name"])
    if not e or e["kind"] != "hardware":
        return None
    return (e.get("spec") or {}).get("kind") or "other_hardware"


def coverage_class(p, node_names):
    """'part' (a non-hardware solid the walk measures, sleeves included), 'screw', or 'hardware' (everything else that goes in)."""
    if p["name"] in node_names:
        return "part"
    k = hardware_kind(p)
    if k == "screw":
        return "screw"
    if k is None and not BL.is_fastener(p["name"], p) and p.get("mesh"):
        return "part"
    return "hardware"


# ------------------------------------------------------------------------------------------------ pure measurement
def _aabb(m):
    b = np.asarray(m.bounding_box() if hasattr(m, "bounding_box") else m.bounds(), float).reshape(-1)
    return b[:3], b[3:]


def _moved(m, d, t):
    return m.translate([float(x) for x in (-t * np.asarray(d))])


def box_clear_mm(lo, hi, d, olo, ohi):
    """Largest t >= 0 at which the box [lo, hi] moved by -t x d (unit) still meets the box [olo, ohi]; 0 when it never does for t > 0."""
    t0, t1 = 0.0, np.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if lo[i] > ohi[i] or hi[i] < olo[i]:
                return 0.0
            continue
        a, b = (lo[i] - ohi[i]) / d[i], (hi[i] - olo[i]) / d[i]      # lo - t d <= ohi and hi - t d >= olo
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return float(t1) if t1 >= t0 and t1 > 0 else 0.0


def sweep_insertion(moving, direction, obstacles, max_mm=PATH_CAP_MM, step_mm=1.0, refine_mm=0.01):
    """Straight insertion of `moving` (manifold, final position) along `direction` against `obstacles` {name: manifold}, same frame.
    The part sits at final position - t x direction for t = 0 .. L, L = its own travel: where its box clears the box of every
    obstacle (path_needed_mm), at most max_mm (path_capped). Returns dict(seat_overlap_mm3 (t = 0), max_overlap_mm3,
    max_overlap_at_mm, max_overlap_part, first_contact_mm (None = free path), first_part, blocked_samples, samples, by_part, path_mm)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    lo, hi = _aabb(moving)
    need = max([box_clear_mm(lo, hi, d, *_aabb(o)) for o in obstacles.values()], default=0.0)
    cap = max_mm
    max_mm = min(cap, float(np.ceil(need / step_mm) * step_mm) + step_mm) if need > 0 else step_mm
    obs, boxes = {}, {}
    for n, o in obstacles.items():
        olo, ohi = _aabb(o)
        # swept box of the mover over 0..max_mm
        s0, s1 = lo - max_mm * np.maximum(d, 0), hi - max_mm * np.minimum(d, 0)
        if np.all(olo <= s1) and np.all(ohi >= s0):
            obs[n], boxes[n] = o, (olo, ohi)

    def overlap(t, only=None):
        sh = -t * d
        mlo, mhi = lo + sh, hi + sh
        mv = None
        out = {}
        for n, o in (only or obs).items():
            olo, ohi = boxes[n]
            if np.any(olo > mhi + 1e-6) or np.any(ohi < mlo - 1e-6):
                continue                                  # boxes apart at this sample: no boolean needed
            mv = mv if mv is not None else _moved(moving, d, t)
            try:
                v = float((mv ^ o).volume())
            except Exception:  # noqa: BLE001
                continue
            if v > EPS_MM3:
                out[n] = v
        return out
    seat = overlap(0.0)
    ts = np.arange(step_mm, max_mm + 1e-9, step_mm)
    hits, by_part, best = [], {}, (0.0, None, None)
    for t in ts:
        ov = overlap(float(t))
        tot = sum(ov.values())
        if tot > 0:
            hits.append((float(t), ov))
            for n, v in ov.items():
                if v > by_part.get(n, (0, 0))[0]:
                    by_part[n] = (v, float(t))
            if tot > best[0]:
                best = (tot, float(t), max(ov, key=ov.get))
    first_t, first_part = None, None
    if hits:
        t_hit, ov = hits[-1]                      # largest sampled t that overlaps
        first_part = max(ov, key=ov.get)
        lo_t, hi_t = t_hit, t_hit + step_mm        # hi_t does not overlap (or is past max_mm)
        while t_hit < max_mm - 1e-9 and hi_t - lo_t > refine_mm:
            mid = 0.5 * (lo_t + hi_t)
            if overlap(mid, {n: obs[n] for n in ov}):
                lo_t = mid
            else:
                hi_t = mid
        first_t = round(0.5 * (lo_t + hi_t), 2) if t_hit < max_mm - 1e-9 else float(max_mm)   # still overlapping at max_mm: the path is not clear within the range
    # the path apart from the seat: parts already overlapping at t = 0 (interference by design, a CAD finding of gaps /
    # static_audit) are judged by where they let go; every other part by where it is first touched
    path_hits = [(t, {n: v for n, v in ov.items() if n not in seat}) for t, ov in hits]
    path_hits = [(t, ov) for t, ov in path_hits if ov]
    path_first = None
    if path_hits:
        t_p, ov_p = path_hits[-1]
        path_first = (dict(mm=float(max_mm) if t_p >= max_mm - 1e-9 else round(t_p + 0.5 * step_mm, 2), part=max(ov_p, key=ov_p.get)))
    seat_hits = [t for t, ov in hits if set(ov) & set(seat)]
    seat_release = (max(seat_hits) + step_mm if seat_hits else 0.0) if seat else None
    return dict(seat_overlap_mm3=round(sum(seat.values()), 3), seat_overlap_by_part={k: round(v, 3) for k, v in seat.items()},
                path_first_contact_mm=path_first["mm"] if path_first else None, path_first_part=path_first["part"] if path_first else None,
                seat_parts_released_at_mm=None if seat_release is None else min(float(max_mm), seat_release),
                max_overlap_mm3=round(best[0], 3), max_overlap_at_mm=best[1], max_overlap_part=best[2], overlap_at_max_mm3=round(sum(hits[-1][1].values()), 3) if hits and hits[-1][0] >= max_mm - 1e-9 else 0.0,
                first_contact_mm=first_t, first_part=first_part, blocked_samples=len(hits), samples=len(ts),
                path_mm=float(max_mm), path_needed_mm=round(need, 2), path_capped=bool(need >= max_mm),
                by_part=sorted(({"part": n, "max_mm3": round(v, 3), "at_mm": a} for n, (v, a) in by_part.items()), key=lambda r: -r["max_mm3"]))


# ------------------------------------------------------------------------------------------------ exact confirmation
def manifest_T(ctx):
    """{link: 4x4} at zero joint angles: the manifest frame, where the parts are drawn and the steps' directions are declared, and the
    bench the parts are put together on. Before 2026-12-02 the walk used the standing pose and called it the manifest frame; standing
    turns the hip and ankle roll joints by -/+2.68 deg, so a declared path ran 1 mm off over 21.5 mm (T-qcem3q items 2, 4: the H-cage
    p013 read 58.8 mm3 against the roll case at 21.5 mm, 0.0 in the manifest frame)."""
    return {lk: ctx.body.link_T(lk, {}) for lk in {p["owning_link"] for p in ctx.body.parts.values()}}


def step_frame(ctx, n):
    """(STEP path, 4x4 manifest-frame placement of its solids) of part n as screen_solid places it (native_step_offset_mm, the
    roll-flip turn), or (None, why) when the part has no usable STEP."""
    from checks.core import R
    p = ctx.body.parts[n]
    st = p.get("native_step")
    if not st or not BL.src(st).exists():
        return None, "no STEP"
    if p.get("placement_offset_mm"):
        return None, "STEP placed by placement_offset_mm (not reproduced here)"
    M = np.eye(4)
    M[:3, 3] = np.asarray(p.get("native_step_offset_mm") or (0, 0, 0), float)
    turn = step_turn_T(p)                           # the roll-flip case (core.step_turn_T: declared in config)
    if turn is not None:
        M = np.asarray(turn, float) @ M
    return str(BL.src(st)), M


EXACT_QUERY_S = 30.0     # seconds of OCC work one exact common may take (the STEP import of a 44 MB board takes about 9 s); over it: timed out


EXACT_VERSION = "v1"


def _exact_key(q):
    """Content key of an exact query: both STEPs' sha256 (header-free, core.sha) and their placements (rounded to 1e-6)."""
    import hashlib
    from checks.core import sha
    parts = [EXACT_VERSION] + [f"{sha(Path(st))}:{np.round(np.asarray(M, float), 6).tolist()}" for st, M in (q["a"], q["b"])]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def exact_commons(queries, per_query_s=EXACT_QUERY_S):
    """exact_commons_uncached through a content-addressed cache (core.CACHE/exact-common, shared with the worktrees): a value
    is reused only for the same STEP contents and placements; errors and timeouts are not stored."""
    from checks import cachefs
    from checks.core import CACHE
    f = CACHE / "exact-common" / "values.json"
    known = cachefs.read_json(f, {}) or {}
    keys = [_exact_key(q) for q in queries]
    todo = [i for i, k in enumerate(keys) if k not in known]
    got = exact_commons_uncached([queries[i] for i in todo], per_query_s)
    secs = getattr(exact_commons_uncached, "seconds", [])
    out, s_out = [known.get(k) for k in keys], [0.0] * len(keys)
    new = {}
    for j, i in enumerate(todo):
        out[i], s_out[i] = got[j], secs[j] if j < len(secs) else None
        if isinstance(got[j], float):
            new[keys[i]] = got[j]
    if new:
        cachefs.update_json(f, new)
    exact_commons.seconds, exact_commons.cached = s_out, len(keys) - len(todo)
    return out


def exact_commons_uncached(queries, per_query_s=EXACT_QUERY_S):
    """Exact OCC common volumes (mm3, checks/brep.common_volume_mm3 of the STEP solids) for [{a: [step, 4x4], b: [step, 4x4]}],
    in a child process so the STEP imports (supplier boards up to 44 MB, about 1 GB) leave the walk's memory. Each query has
    its own budget_s or the default per_query_s (including STEP imports). A query that exceeds its budget is reported as
    timed out and killed with its child. A new child takes the remaining queries. A failed query returns its error text."""
    import os
    import select
    import subprocess
    out, secs, i = [], [], 0
    code = "import sys; sys.path.insert(0, %r); from checks.modules import assembly as A; A._exact_child()" % str(ROOT / "robot/body")
    while i < len(queries):
        cp = subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        cp.stdin.write(json.dumps(queries[i:]).encode()); cp.stdin.close()
        fd, buf, alive = cp.stdout.fileno(), b"", True
        while alive and i < len(queries):
            budget = float(queries[i].get("budget_s") or per_query_s)     # a query may carry its own budget (big STEPs)
            deadline = time.time() + budget
            while b"\n" not in buf:
                left = deadline - time.time()
                ready = select.select([fd], [], [], max(0.0, left))[0] if left > 0 else []
                chunk = os.read(fd, 65536) if ready else b""
                if not chunk:
                    cp.kill(); cp.wait()
                    out.append(f"timed out after {budget:g} s" if not ready else "exact child ended without a result"); secs.append(None)
                    i += 1; alive = False
                    break
                buf += chunk
            while alive and b"\n" in buf and i < len(queries):
                line, buf = buf.split(b"\n", 1)
                out.append(json.loads(line)[0]); secs.append(json.loads(line)[1]); i += 1
        if alive:
            cp.wait()
    exact_commons_uncached.seconds = secs
    return out


def _exact_child():
    """Reads [{a: [step, 4x4], b: [step, 4x4]}] on stdin, prints [mm3 or error text, seconds] per query. Only the solids whose
    (fast, non-optimal) box reaches the other part's box go to brep.common_volume_mm3: a supplier board holds hundreds of
    solids and their optimal boxes alone cost 48 s (ROCK4D, 624 solids)."""
    from build123d import Compound, Location, import_step
    from OCP.gp import gp_Trsf
    from checks import brep as L
    qs = json.loads(sys.stdin.read())
    cache = {}

    def solids(path):
        if path not in cache:
            if len(cache) >= 3:
                cache.pop(next(iter(cache)))
            ss = import_step(path).solids()
            boxes = []
            for x in ss:
                bb = x.bounding_box(optimal=False)
                boxes.append(np.array([[bb.min.X, bb.min.Y, bb.min.Z], [bb.max.X, bb.max.Y, bb.max.Z]]))
            cache[path] = (ss, boxes)
        return cache[path]

    def world_box(b, M):
        c = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ M[:3, :3].T + M[:3, 3]
        return np.array([c.min(0), c.max(0)])

    def near(path, M, other):
        ss, boxes = solids(path)
        if not ss:
            raise ValueError(f"{path}: the STEP holds no solid")
        tr = gp_Trsf(); tr.SetValues(*[float(x) for x in M[:3, :4].ravel()])
        keep = [x.moved(Location(tr)) for x, b in zip(ss, boxes) if other is None or L.aabb_gap(world_box(b, M), other) <= 0.1]
        return keep, (np.array([np.min([world_box(b, M)[0] for b in boxes], 0), np.max([world_box(b, M)[1] for b in boxes], 0)]))
    for q in qs:
        t0 = time.time()
        try:
            Ma, Mb = np.asarray(q["a"][1], float), np.asarray(q["b"][1], float)
            _, box_a = near(q["a"][0], Ma, np.array([[-1e9] * 3, [1e9] * 3]))
            sb, box_b = near(q["b"][0], Mb, box_a)
            sa, _ = near(q["a"][0], Ma, box_b)
            v = round(float(L.common_volume_mm3(Compound(children=sa), Compound(children=sb))), 4) if sa and sb else 0.0
        except Exception as e:  # noqa: BLE001
            v = f"{type(e).__name__}: {e}"
        print(json.dumps([v, round(time.time() - t0, 1)]), flush=True)


def _closed(ctx, n):
    """The finest usable closed solid in manifest placement, from the STEP or the full manifest mesh."""
    from checks.core import StepMeshError, full_closed_mesh, kit, step_mesh
    p = ctx.body.parts[n]
    if p.get("native_step") and BL.src(p["native_step"]).exists() and not p.get("placement_offset_mm") and step_turn_T(p) is None:
        try:
            m = kit.mf(step_mesh(BL.src(p["native_step"]), offset=p.get("native_step_offset_mm"), tol=0.03))
        except StepMeshError:
            m = None
        if m is not None and m.status().name == "NoError" and not m.is_empty():
            return m
    m = full_closed_mesh(ctx.body, n)
    return None if m is None else kit.mf(m)


def mesh_common(ctx, n, o, Tn, To):
    """Overlap volume (mm3) of n placed by Tn and o placed by To on their finest closed solids (_closed); a string why not."""
    try:
        a, b = _closed(ctx, n), _closed(ctx, o)
        if a is None or b is None:
            return "no closed print mesh"
        common = a.transform(np.asarray(Tn, float)[:3, :4]) ^ b.transform(np.asarray(To, float)[:3, :4])
        if common.status().name != "NoError":
            return f"closed mesh common failed ({common.status().name})"
        return float(common.volume())
    except Exception as e:  # noqa: BLE001
        return f"no closed solid ({type(e).__name__})"


def confirm_exact(ctx, T, rows):
    """Confirm the coarse overlaps of part steps with the exact OCC common of the STEPs where both parts have one: every seat
    overlap (t = 0) and the first path contact apart from the seat (at the sample of its largest overlap); where a part has no STEP, on
    the full closed meshes instead (mesh_common: a mesh-only part's print mesh is the part, M-kfjnn7), named in confirmed_on_meshes. Adds per step
    seat_overlap_exact_by_part / seat_overlap_exact_mm3 (None when a part has no STEP: the coarse value stands) and
    path_first_exact_mm3; the coarse values stay as they are."""
    from checks.core import FINE_STEP_MAX_MB, _mb
    from checks.modules.gaps import EXACT_BIG_STEP_S
    qs, where = [], []
    frames, via = {}, {}

    def fr(n):
        if n not in frames:
            frames[n] = step_frame(ctx, n)
        return frames[n]
    for row in rows:
        if row.get("kind") != "part" or "members" not in row:
            continue
        d = np.asarray(row["direction"], float); d = d / np.linalg.norm(d)
        for n, r in row["members"].items():
            pairs = [("seat", o, 0.0) for o in r["seat_overlap_by_part"]]
            if r.get("path_first_part"):
                at = next((b["at_mm"] for b in r["by_part"] if b["part"] == r["path_first_part"]), None)
                if at is not None:
                    pairs.append(("path", r["path_first_part"], float(at)))
            for what, o, t in pairs:
                (sa, Ma), (sb, Mb) = fr(n), fr(o)
                sh = np.eye(4); sh[:3, 3] = -t * d
                Ta, Tb = T[ctx.body.parts[n]["owning_link"]], T[ctx.body.parts[o]["owning_link"]]
                if sa is None or sb is None:      # a mesh-only part: its full closed print mesh is the part (M-kfjnn7), against the other's
                    v = mesh_common(ctx, n, o, sh @ Ta, Tb)    # finest closed solid; else the coarse value stands
                    if isinstance(v, float):
                        via[(id(row), n, what, o)] = "full closed meshes (a mesh-only part's print mesh; a STEP tessellated at 0.03 mm)"
                    where.append((row, n, what, o, v if isinstance(v, float) else f"not confirmed: {Ma if sa is None else Mb} ({n if sa is None else o}); {v}"))
                    continue
                q = dict(a=[sa, (sh @ Ta @ Ma).tolist()], b=[sb, (Tb @ Mb).tolist()])
                if any(_mb(x) > FINE_STEP_MAX_MB for x in (sa, sb)):     # a supplier board's import alone takes most of 30 s (ROCK4D x
                    q["budget_s"] = EXACT_BIG_STEP_S                     # carrier timed out, T-6gptaj): the budget gaps gives big STEPs
                qs.append(q)
                where.append((row, n, what, o, len(qs) - 1))
    t0 = time.time()
    res = exact_commons(qs)
    secs = getattr(exact_commons, "seconds", [])
    for row, n, what, o, i in where:
        v = res[i] if isinstance(i, int) else i
        if (id(row), n, what, o) in via:
            row.setdefault("confirmed_on_meshes", {})[f"{n} x {o}"] = via[(id(row), n, what, o)]
        if what == "seat":
            row.setdefault("seat_overlap_exact_by_part", {})[f"{n} x {o}"] = v
        else:
            row.setdefault("path_first_exact_mm3", {})[f"{n} x {o}"] = v
    for row in rows:
        ex = row.get("seat_overlap_exact_by_part")
        if ex is not None:
            row["seat_overlap_exact_mm3"] = round(sum(v for v in ex.values() if isinstance(v, float)), 3) if all(isinstance(v, float) for v in ex.values()) else None
    slow = sorted(((secs[i] or 1e9, f"{n} x {o} ({what})") for row, n, what, o, i in where if isinstance(i, int) and i < len(secs)), reverse=True)[:5]
    return dict(queries=len(qs), cached=getattr(exact_commons, "cached", 0), seconds=round(time.time() - t0, 1), timed_out=sum(1 for v in res if isinstance(v, str) and v.startswith("timed out")),
                slowest=[dict(pair=p, seconds=None if s_ >= 1e9 else s_) for s_, p in slow])


# ------------------------------------------------------------------------------------------------ the walk
class Coarse:
    """ctx as driver_access.measure_screw reads it, but every solid is the coarse screening solid (SL.screen)."""

    def __init__(self, ctx):
        self._ctx, self.mf = ctx, {}

    def __getattr__(self, k):
        return getattr(self._ctx, k)

    def solid(self, n):
        m, how, f = SL.screen(self._ctx, n)
        self.mf[n] = f
        return (m, how)


class World:
    """Coarse screening manifolds placed by the walk's link transforms (manifest frame), built once per part."""

    def __init__(self, ctx, T):
        self.ctx, self.T, self.c = ctx, T, {}

    def __call__(self, n):
        if n not in self.c:
            f = SL.screen(self.ctx, n)[2]
            self.c[n] = f.transform(self.T[self.ctx.body.parts[n]["owning_link"]][:3, :4])
        return self.c[n]


def _summed(dicts):
    out = {}
    for dd in dicts:
        for k, v in dd.items():
            out[k] = round(out.get(k, 0.0) + v, 3)
    return out


def _screw_info(ctx, T, k, node_names, WB):
    """geometry, world transform and the parts (of node_names) a screw touches (ring points inside their solids, as screws_of_scope)."""
    MC = SL.mount_check()
    p = ctx.body.parts[k]
    g = MC.screw_geometry(BL.load_mesh(p["mesh"]))
    Ts = T[p["owning_link"]]
    pw = SL.ring_points(g, SL.NEAR_MM) @ Ts[:3, :3].T + Ts[:3, 3]
    lo, hi = pw.min(0) - 0.5, pw.max(0) + 0.5
    touched = []
    for n in node_names:
        if np.any(WB[n][0] > hi) or np.any(WB[n][1] < lo):
            continue
        Tn = T[ctx.body.parts[n]["owning_link"]]
        try:
            inside = SL.screen(ctx, n)[0].contains((pw - Tn[:3, 3]) @ Tn[:3, :3])   # a selection: coarse solid (T-c4sy9d)
        except Exception:  # noqa: BLE001
            continue
        if inside.sum() >= 2:
            touched.append(n)
    return dict(geometry=g, touched=touched, world=Ts)


class Walker:
    """Shared state for walking several assemblies of one manifest."""

    def __init__(self, ctx, order):
        self.ctx, self.order = ctx, order
        self.parts = ctx.body.parts
        self.T = manifest_T(ctx)
        self.nodes = SL.solid_nodes(ctx)
        self.node_set = set(self.nodes)
        self.WB = {n: SL.world_bounds(ctx, self.T, n) for n in self.nodes}
        allb = np.array(list(self.WB.values()))
        self.box = (allb[:, 0].min(0), allb[:, 1].max(0))
        self.tdata = SL.tools()
        self.world = World(ctx, self.T)
        self.coarse = Coarse(ctx)
        self.screw_names = {n for n, p in self.parts.items() if hardware_kind(p) == "screw"}
        self.seq = build_order(order)

    def resolved(self, a):
        """[(kind, measured names, with names)] per step; part names limited to solids, screw names to screws with a mesh."""
        out = []
        for st in a["steps"]:
            w = resolve(self.parts, st.get("with"))
            if "part" in st:
                out.append(("part", [n for n in resolve(self.parts, st["part"]) if n in self.node_set], w))
            else:
                out.append(("screw", [n for n in resolve(self.parts, st["screw"]) if n in self.screw_names], w))
        return out

    def parts_of(self, name):
        a = self.order["assemblies"][name]
        return [n for n in named_in(self.parts, a) if n in self.node_set]

    def states(self, name):
        """The state before each step of assembly `name`, in order: dicts (index, step, kind, names, with_parts, assembled = the
        solids present before the step (every assembly in its `after`, its base, its earlier part steps), later = the solids
        named after it (its later part steps and every later assembly in build order)). The one bookkeeping the walk and
        driver_access both read."""
        order, parts = self.order, self.parts
        asm = order["assemblies"][name]
        res = self.resolved(asm)
        assembled = []
        for m in prerequisites(order, name):
            assembled += [n for n in self.parts_of(m) if n not in assembled]
        assembled += [n for n in resolve(parts, asm.get("base", [])) if n in self.node_set and n not in assembled]
        later_asm = self.seq[self.seq.index(name) + 1:] if name in self.seq else []
        later_other = [n for m in later_asm for n in self.parts_of(m)]
        named_parts = [n for k, ns, _ in res if k == "part" for n in ns]
        for i, (st, (kind, ns, w)) in enumerate(zip(asm["steps"], res)):
            later = [n for n in named_parts if n not in assembled] + [n for n in later_other if n not in assembled]
            yield dict(index=i, step=st, kind=kind, names=ns, with_parts=w, assembled=list(assembled), later=list(dict.fromkeys(later)))
            if kind == "part":
                assembled += [n for n in ns if n not in assembled]

    def screw_steps(self):
        """{screw: [state]} for every screw the declared order drives: a screw step names it (via `screw`), or a part step carries
        it in `with` (via `with`: driven once that step's parts are placed, so they count as present). Screws named only in an
        assembly's base are in no step (base_only). State: assembly, step number / id / file, assembled, later, via."""
        out = {}
        for name in self.seq:
            for s in self.states(name):
                st = s["step"]
                common = dict(assembly=name, step=s["index"] + 1, id=st.get("id"), file=st.get("file"), seeded=bool(st.get("seeded")))
                if s["kind"] == "screw":
                    for k in s["names"]:
                        out.setdefault(k, []).append(dict(common, via="screw", assembled=s["assembled"], later=s["later"]))
                else:
                    for k in s["with_parts"]:
                        if k in self.screw_names:
                            pres = s["assembled"] + [n for n in s["names"] if n not in s["assembled"]]
                            out.setdefault(k, []).append(dict(common, via="with", assembled=pres, later=[n for n in s["later"] if n not in pres]))
        return out

    def base_screws(self):
        """Screws named only in an assembly's base (present from its start: no step drives them)."""
        return sorted({n for a in self.order["assemblies"].values() for n in resolve(self.parts, a.get("base", [])) if n in self.screw_names})

    def screw_at_step(self, k, assembled, later, info=None, tilt=True):
        """Driver path of screw k at its step: against the solids present (`assembled`; body shells already on count like any
        part), with the ball-end tilt sweep where blocked; and the parts named later that would block the same path (closed_in_by
        within the driver's reach, closed_in_beyond_reach further out, covered_later_by = later body shells), and the parts it
        touches that are not present yet. Returns (row, info)."""
        from checks.modules import driver_access as DA
        info = info or _screw_info(self.ctx, self.T, k, self.nodes, self.WB)
        r = DA.measure_screw(self.coarse, k, info, self.T, assembled, self.WB, self.box, self.tdata, tilt=tilt, shells_apart=False)
        r["touches_not_yet_assembled"] = [n for n in info["touched"] if n not in assembled]
        if "error" in r:
            return r, info
        rl = DA.measure_screw(self.coarse, k, info, self.T, assembled + later, self.WB, self.box, self.tdata, tilt=False)
        present = set(assembled)
        new = {b["part"] for b in rl.get("by_part", [])} - present
        # a cover going on over its screws is the order working; measure_screw reports body shells apart (shell_by_part)
        cover = ({b["part"] for b in rl.get("shell_by_part", [])} - present) | {n for n in new if self.parts[n].get("role") == COVER_ROLE}
        dist = {b["part"]: b["from_mm"] for b in rl.get("by_part", []) if b["part"] in new - cover}
        reach = self.tdata["path"]["min_length_mm"]                       # a part further out is passed by tilting the driver
        r["closed_in_by"] = sorted(n for n, d in dist.items() if d <= reach)
        r["closed_in_from_mm"] = {n: dist[n] for n in r["closed_in_by"]}
        r["closed_in_beyond_reach"] = {n: d for n, d in sorted(dist.items(), key=lambda t: t[1]) if d > reach}
        r["covered_later_by"] = sorted(cover)
        r["closed_in_mm3"] = round(sum(b["mm3"] for b in rl.get("by_part", []) if b["part"] in r["closed_in_by"]), 3)
        r["shells_present_at_step"] = sorted(b["part"] for b in r.get("by_part", []) if self.ctx.rel.is_shell(b["part"]))
        return r, info

    def walk(self, name, max_mm=None, step_mm=None):
        """Measure every step of assembly `name`; returns dict(steps [...], coverage {...}, seconds)."""
        t_start = time.time()
        order, parts = self.order, self.parts
        asm = order["assemblies"][name]
        dflt = order.get("defaults", {})
        max_mm = max_mm or PATH_CAP_MM            # a cap: each part travels until it clears what is assembled (the definitions' 60 mm default was too short)
        step_mm = step_mm or dflt.get("step_mm", 1.0)
        pre = prerequisites(order, name)
        start, named_parts = None, []
        out = []
        for s in self.states(name):
            st, kind, ns, w, assembled, later = s["step"], s["kind"], s["names"], s["with_parts"], s["assembled"], s["later"]
            i = s["index"]
            if start is None:
                start = len(assembled)
            if kind == "part":
                named_parts += ns
            t0 = time.time()
            row = dict(step=i + 1, id=st.get("id"), file=st.get("file"), kind=kind, names=ns, with_parts=w, direction=st.get("direction"),
                       seeded=bool(st.get("seeded")), confirmed=st.get("confirmed"), derived=st.get("derived"), assembled_before=len(assembled))
            if not ns:
                row["error"] = "step names nothing measurable in this manifest" + (f" (carries {len(w)} part(s) without geometry or hardware)" if w else "")
                out.append(row); continue
            if kind == "part":
                d = np.asarray(st["direction"], float)
                # As in motion sweeps, omit non-rigid collision geometry on both sides of the query.
                omitted = [n for n in ns if self.ctx.rel.in_class(n, "no_collision")]
                if omitted:
                    row["no_collision_members"] = omitted
                if len(omitted) == len(ns):
                    row.update(members={}, seconds=round(time.time() - t0, 2))
                    out.append(row)
                    continue
                obst = {n: self.world(n) for n in assembled if not self.ctx.rel.in_class(n, "no_collision")}
                per = {n: sweep_insertion(self.world(n), d, obst, max_mm, step_mm) for n in ns if n not in omitted}
                # a group moves as one: report the worst member (largest first-contact distance, then overlap)
                worst = max(per.values(), key=lambda r: (r["first_contact_mm"] or 0.0, r["max_overlap_mm3"]))
                row.update(members=per, first_contact_mm=worst["first_contact_mm"], first_part=worst["first_part"],
                           max_overlap_mm3=max(r["max_overlap_mm3"] for r in per.values()), overlap_at_max_mm3=max(r["overlap_at_max_mm3"] for r in per.values()),
                           seat_overlap_mm3=round(sum(r["seat_overlap_mm3"] for r in per.values()), 3),
                           seat_overlap_by_part=_summed(r["seat_overlap_by_part"] for r in per.values()),
                           path_first_contact_mm=max((r["path_first_contact_mm"] for r in per.values() if r["path_first_contact_mm"] is not None), default=None),
                           path_first_part=next((r["path_first_part"] for r in sorted(per.values(), key=lambda r: -(r["path_first_contact_mm"] or 0)) if r["path_first_part"]), None),
                           seat_parts_released_at_mm=max((r["seat_parts_released_at_mm"] for r in per.values() if r["seat_parts_released_at_mm"] is not None), default=None),
                           blocked_samples=max(r["blocked_samples"] for r in per.values()), path_mm=max(r["path_mm"] for r in per.values()),
                           path_needed_mm=max(r["path_needed_mm"] for r in per.values()), path_capped=any(r["path_capped"] for r in per.values()))
            else:
                screws = {}
                for k in ns:
                    try:
                        screws[k] = self.screw_at_step(k, assembled, later)[0]      # with the ball-end tilt where blocked
                    except Exception as e:  # noqa: BLE001
                        screws[k] = dict(error=f"screw geometry: {e}", touches_not_yet_assembled=[])
                ok = [r for r in screws.values() if "error" not in r]
                row.update(screws=screws, obstruction_mm3=max([r["obstruction_mm3"] for r in ok], default=0.0),
                           first_distance_mm=min([r["first_distance_mm"] for r in ok if r["first_distance_mm"] is not None], default=None),
                           first_part=next((r["first_part"] for r in ok if r["first_part"]), None),
                           obstruction_within_min_length_mm3=max([r["obstruction_within_min_length_mm3"] for r in ok], default=0.0),
                           closed_in_by=sorted({p for r in ok for p in r.get("closed_in_by", [])}),
                           closed_in_beyond_reach=sorted({p for r in ok for p in r.get("closed_in_beyond_reach", {})}),
                           covered_later_by=sorted({p for r in ok for p in r.get("covered_later_by", [])}),
                           touches_not_yet_assembled=sorted({p for r in screws.values() for p in r["touches_not_yet_assembled"]}),
                           screw_errors={k: r["error"] for k, r in screws.items() if "error" in r})
            if kind == "part" and st.get("snap"):
                row["snap"] = measure_snap(self.ctx, self.T, st, row)
            row["seconds"] = round(time.time() - t0, 2)
            out.append(row)
        links = sorted({parts[n]["owning_link"] for n in named_parts})
        exact = confirm_exact(self.ctx, self.T, out)
        return dict(steps=out, after=pre, assembled_at_start=start or 0, links=links, seconds=round(time.time() - t_start, 1), exact_confirmation=exact,
                    seeded_steps=sum(1 for r in out if r["seeded"]), confirmed_steps=sum(1 for r in out if r["confirmed"]))


def coverage(ctx, order):
    """Whole body: every manifest part (raw manifest, so parts without a mesh too) against what the assemblies name.
    Returns dict(total {class: n}, not_named {class: [names]}, named_twice [...], per_assembly {name: {class: n}},
    matching_nothing [step ids whose spec matches no part])."""
    from checks.modules import connectivity as CN
    raw = [p for p in CN.json_manifest(ctx)["parts"]]
    names = [p["name"] for p in raw]
    nodes = set(SL.solid_nodes(ctx))
    cls = {p["name"]: coverage_class(p, nodes) for p in raw}
    where, per, nothing = {}, {}, []
    for an, a in order["assemblies"].items():
        hit = named_in(names, a)
        for n, ids in hit.items():
            where.setdefault(n, []).append(an)
        c = per.setdefault(an, dict(parts=0, screws=0, hardware=0, steps=len(a.get("steps", [])),
                                    seeded=sum(1 for s in a.get("steps", []) if s.get("seeded")),
                                    confirmed=sum(1 for s in a.get("steps", []) if s.get("confirmed"))))
        for n in hit:
            c[{"part": "parts", "screw": "screws", "hardware": "hardware"}[cls[n]]] += 1
        for st in a.get("steps", []):
            for key in ("part", "screw", "with"):
                for pat in names_of(st.get(key)):
                    if not any(fnmatch.fnmatchcase(n, pat) for n in names):
                        nothing.append(f"{an}:{st.get('id')}:{pat}")
    total, missing = {}, {}
    for n, c in cls.items():
        total[c] = total.get(c, 0) + 1
        if n not in where:
            missing.setdefault(c, []).append(n)
    # a part of a bench subassembly is named again where the bench enters as one step: that is the unit, not a second home
    into = {b: {e["into"] for e in v} for b, v in order.get("entered_as_unit", {}).items()}

    def receivers(b, seen=()):
        r = set(into.get(b, ()))
        for a in list(r):
            if a not in seen:
                r |= receivers(a, seen + (b,))
        return r
    twice, as_unit = [], {}
    for n, w in where.items():
        w = set(w)
        if len(w) < 2:
            continue
        home = {b for b in w if not any(b in receivers(o) for o in w if o != b)}
        if len(home) == 1 and w - home <= receivers(next(iter(home))):
            as_unit[n] = sorted(w)
        else:
            twice.append(n)
    return dict(total=total, not_named={k: sorted(missing.get(k, [])) for k in ("part", "screw", "hardware")},
                named_in_two_assemblies=sorted(twice), named_again_where_its_bench_enters_as_unit=as_unit,
                per_assembly=per, matching_nothing=nothing)


def _selected(ctx, order, scope):
    parts = ctx.body.parts
    sel = []
    for name in build_order(order):
        if set(named_in(parts, order["assemblies"][name])) & set(scope):
            sel.append(name)
    return sel


SNAP_TOL_MM = 0.05       # the sampled depth of a snap may exceed its declared deflection by this (surface sampling)


def measure_snap(ctx, T, st, row):
    """A step's declared snap (owner 2026-11-30: designed snap-fits are valid; definitions step `snap`: part, max_deflection_mm, reason)
    measured: the deepest interpenetration (fits.penetration) of the step's parts with the snap part, at every sample of the path where
    they overlap. `ok` when it stays within the declared deflection; a step whose parts never meet the snap part says so."""
    from checks import screwlib as SL_
    from checks.core import kit
    from checks.modules.fits import penetration
    sp = st["snap"]
    out = dict(sp, depth_mm=0.0, at_mm=None, ok=False)
    if sp["part"] not in ctx.body.parts:
        return dict(out, note="the declared snap part is not in the manifest")
    place = lambda n: SL_.screen(ctx, n)[2].transform(np.asarray(T[ctx.body.parts[n]["owning_link"]], float)[:3, :4])  # noqa: E731
    bends = [sp["part"], *ctx.rel.sleeve_sets_of(sp["part"])]        # the sleeves pressed into the snap part bend with it
    out["with_sleeves"] = bends[1:]
    obst = place(bends[0])
    for x in bends[1:]:
        obst = obst + place(x)
    d = np.asarray(st["direction"], float); d = d / np.linalg.norm(d)
    for n, r in row["members"].items():
        if not any(b["part"] in bends for b in r["by_part"]):
            continue
        mover = place(n)
        for t in np.arange(0.5, r["path_needed_mm"] + 0.5, 0.5):
            m = _moved(mover, d, float(t))
            if (m ^ obst).volume() > EPS_MM3:
                dep = penetration(kit.tm(m), kit.tm(obst), n=1500)
                if dep > out["depth_mm"]:
                    out.update(depth_mm=round(dep, 3), at_mm=float(t))
    out["ok"] = out["at_mm"] is not None and out["depth_mm"] <= sp["max_deflection_mm"] + SNAP_TOL_MM
    if out["at_mm"] is None:
        out["note"] = "the step's parts do not meet the declared snap part on their path (stale declaration)"
    return out


def snap_rest(ctx, r):
    """Parts other than the snap part (and one bought servo's own) that step r touches on its path apart from the seat."""
    from checks.modules.range_sweep import one_servo
    return sorted({b["part"] for n, m in (r.get("members") or {}).items() for b in m["by_part"] if b["part"] not in (r["snap"]["part"], *r["snap"].get("with_sleeves", []))
                   and b["part"] not in m["seat_overlap_by_part"] and not one_servo(ctx.body, n, b["part"])})


def design_pairs(ctx, values):
    """{"n x o": value} of a confirmation without the pairs inside one bought servo (range_sweep.one_servo: its case, horn and idler come
    as one unit; gaps, static_audit and fit_class report them apart too, T-qcem3q items 3 / 17)."""
    from checks.modules.range_sweep import one_servo
    return {k: v for k, v in (values or {}).items() if not one_servo(ctx.body, *k.split(" x "))}


def seat_finding(ctx, r):
    """Does part step r keep a seat overlap once confirmed, between parts that are not one bought servo? An unconfirmed pair counts."""
    if not r.get("seat_overlap_mm3", 0) > 0:
        return False
    if not r.get("seat_overlap_exact_by_part"):
        return True
    vals = design_pairs(ctx, r["seat_overlap_exact_by_part"])
    return any(not isinstance(v, float) for v in vals.values()) or sum(vals.values()) > EXACT_MIN_MM3


def path_finding(ctx, r):
    """The same for the first path contact apart from the seat."""
    if not r.get("path_first_contact_mm"):
        return False
    if (r.get("snap") or {}).get("ok") and not snap_rest(ctx, r):
        return False                                    # only the declared snap, within its declared deflection
    if not r.get("path_first_exact_mm3"):
        return True
    return any(not isinstance(v, float) or v > EXACT_MIN_MM3 for v in design_pairs(ctx, r["path_first_exact_mm3"]).values())


def servo_only(ctx, r):
    """Is every confirmed seat / path pair of part step r inside one bought servo?"""
    vals = {**(r.get("seat_overlap_exact_by_part") or {}), **(r.get("path_first_exact_mm3") or {})}
    return bool(vals) and not design_pairs(ctx, vals)


def blocked_screws(r):
    """Screws in this step still obstructed by the straight driver or, where available, the best ball-end key tilt."""
    return {k: v for k, v in (r.get("screws") or {}).items()
            if v.get("obstruction_mm3", 0) > 0
            and ((v.get("tilt_sweep") or {}).get("best") or {}).get("obstruction_mm3", v["obstruction_mm3"]) > 0}


def screw_blocked(r):
    return bool(blocked_screws(r))


def ball_end_reached(r):
    return r.get("obstruction_mm3", 0) > 0 and not screw_blocked(r)


# counts that are no finding: totals, drafts, what the exact / ball-end counts supersede, and covers going on over screws (their job)
@register("assembly", lambda ctx: bool(ctx.body.parts),
          context=("assemblies", "steps", "seeded_steps", "confirmed_steps", "subassemblies_entered_as_unit", "screw_steps_covered_later_by_shell",
                   "part_steps_with_contact_on_path", "part_steps_with_seat_overlap", "part_steps_touching_a_part_not_in_the_seat",
                   "part_steps_inside_one_servo_only", "part_steps_snap_within_declared", "screw_steps_with_straight_obstruction", "screw_steps_reached_by_ball_end_key",
                   "screw_steps_closed_in_by_later_part"),
          warnings=("parts_named_in_two_assemblies", "part_steps_path_capped", "steps_naming_nothing_measurable", "parts_not_named", "screws_not_named", "hardware_not_named", "specs_matching_nothing", "definition_findings", "scoped_parts_in_no_assembly"))   # owner 2026-12-02: reachable at its own step is fine; later parts closing it in = context
def run(ctx):
    """Assembly order walk (the definitions' `assembly` sections): per step the insertion path of a part (first contact mm, overlap mm3 vs what is assembled) or the driver path of a screw at that step, plus whole-body coverage (parts, screws, hardware no step names)."""
    t0 = time.time()
    from checks.modules import connectivity as CN
    names = [p["name"] for p in CN.json_manifest(ctx)["parts"]]
    D = use_claims(names)
    order = load_order(names, D)
    sel = _selected(ctx, order, ctx.scope)
    W = Walker(ctx, order)
    per, cases, evidence_rows = {n: dict(steps=[]) for n in ctx.scope}, [], {}
    for name in sel:
        w = W.walk(name)
        evidence_rows[name] = w
        for r in w["steps"]:
            touched = set(r["names"]) | {p for s in r.get("screws", {}).values() for p in s.get("touches", [])}
            for n in ctx.scope:
                if n in touched:
                    per[n]["steps"].append(dict(assembly=name, **{k: v for k, v in r.items() if k not in ("members", "screws")}))
            if r.get("first_contact_mm") and not servo_only(ctx, r):
                cases.append(dict(part=(r["names"] or [None])[0], mating_part=r["first_part"], pose="manifest frame (bench)", location_mm=None,
                                  value=r["max_overlap_mm3"], unit="mm3 max overlap along the insertion path",
                                  what=f"{name} step {r['step']} ({r['id']}, {r.get('file')}): first contact {r['first_contact_mm']} mm from the final position along {r['direction']}"))
            elif r.get("obstruction_mm3", 0) > 0:
                cases.append(dict(part=(r["names"] or [None])[0], mating_part=r["first_part"], pose="manifest frame (bench)", location_mm=None,
                                  value=r["obstruction_within_min_length_mm3"], unit="mm3 in the first driver-path length",
                                  what=f"{name} step {r['step']} ({r['id']}, {r.get('file')}): driver path blocked {r['obstruction_mm3']} mm3, first {r['first_distance_mm']} mm from the head; closed in later by {r['closed_in_by']}"))
    cases.sort(key=lambda c: -c["value"])
    steps = [r for w in evidence_rows.values() for r in w["steps"]]
    cov = coverage(ctx, order)
    in_any = {n for name in order["assemblies"] for n in named_in(ctx.body.parts, order["assemblies"][name])}
    for n in ctx.scope:
        per[n]["named_in_assembly"] = n in in_any
    per_asm = {name: dict(cov["per_assembly"].get(name, {}), seconds=w["seconds"],
                          part_steps_with_contact_on_path=sum(1 for r in w["steps"] if r.get("first_contact_mm")),
                          part_steps_touching_a_part_not_in_the_seat=sum(1 for r in w["steps"] if r.get("path_first_contact_mm")),
                          screw_steps_with_obstruction=sum(1 for r in w["steps"] if screw_blocked(r)),
                          screw_steps_reached_by_ball_end_key=sum(1 for r in w["steps"] if ball_end_reached(r)))
               for name, w in evidence_rows.items()}
    # each step's finding to its scoped part (a part it inserts, else a part its screws touch), else its first part, else the step;
    # whole-body coverage to the part / screw / hardware it names, else the step or definition
    fbp = Findings()
    for name, w in evidence_rows.items():
        for r in w["steps"]:
            k = owner(ctx.scope, *(r.get("names") or []), *[p for s in (r.get("screws") or {}).values() for p in s.get("touches", [])],
                      f"(step {r.get('id') or name})")
            fbp.add(k, "part_steps_seat_not_released_within_path", (r.get("seat_parts_released_at_mm") or 0) >= (r.get("path_mm") or 60) - 1e-9)
            fbp.add(k, "part_steps_with_seat_overlap_after_exact", seat_finding(ctx, r))
            fbp.add(k, "part_steps_touching_a_part_not_in_the_seat_after_exact", path_finding(ctx, r))
            fbp.add(k, "part_steps_snap_not_as_declared", bool(r.get("snap") and not r["snap"]["ok"]))
            fbp.add(k, "part_steps_path_capped", bool(r.get("path_capped")))
            blocked = blocked_screws(r)
            if blocked:
                touched = [p for s in blocked.values() for p in s.get("touches", [])]
                fbp.add(owner(ctx.scope, *blocked, *touched), "screw_steps_with_obstruction")
            fbp.add(k, "steps_naming_nothing_measurable", bool(r.get("error")))
    fbp.count("parts_named_in_two_assemblies", cov["named_in_two_assemblies"])
    fbp.count("parts_not_named", cov["not_named"]["part"])
    fbp.count("screws_not_named", cov["not_named"]["screw"])
    fbp.count("hardware_not_named", cov["not_named"]["hardware"])
    fbp.count("specs_matching_nothing", [f"(step {x})" for x in cov["matching_nothing"]])
    fbp.count("definition_findings", [f.get("part") or f"(definition {f.get('file')})" for f in order["definition_findings"]])
    fbp.count("scoped_parts_in_no_assembly", [n for n in ctx.scope if not per[n]["named_in_assembly"]])
    tick("assembly", t0)
    return dict(per_part=per, worst_cases=cases[:30], findings_by_part=fbp.done(),
                bad_events=dict(assemblies=len(sel), steps=len(steps), part_steps_with_contact_on_path=sum(1 for r in steps if r.get("first_contact_mm")),
                                part_steps_touching_a_part_not_in_the_seat=sum(1 for r in steps if r.get("path_first_contact_mm")),
                                part_steps_seat_not_released_within_path=sum(1 for r in steps if (r.get("seat_parts_released_at_mm") or 0) >= (r.get("path_mm") or 60) - 1e-9),
                                part_steps_with_seat_overlap=sum(1 for r in steps if r.get("seat_overlap_mm3", 0) > 0),
                                part_steps_with_seat_overlap_after_exact=sum(seat_finding(ctx, r) for r in steps),
                                part_steps_touching_a_part_not_in_the_seat_after_exact=sum(path_finding(ctx, r) for r in steps),
                                part_steps_snap_within_declared=sum(1 for r in steps if (r.get("snap") or {}).get("ok")),
                                part_steps_snap_not_as_declared=sum(1 for r in steps if r.get("snap") and not r["snap"]["ok"]),
                                part_steps_inside_one_servo_only=sum(servo_only(ctx, r) for r in steps),
                                subassemblies_entered_as_unit=len(order.get("entered_as_unit", {})),
                                part_steps_path_capped=sum(1 for r in steps if r.get("path_capped")),
                                parts_named_in_two_assemblies=len(cov["named_in_two_assemblies"]),
                                screw_steps_with_obstruction=sum(1 for r in steps if screw_blocked(r)),
                                screw_steps_with_straight_obstruction=sum(1 for r in steps if r.get("obstruction_mm3", 0) > 0),
                                screw_steps_reached_by_ball_end_key=sum(1 for r in steps if ball_end_reached(r)),
                                screw_steps_closed_in_by_later_part=sum(1 for r in steps if r.get("closed_in_by")),
                                screw_steps_covered_later_by_shell=sum(1 for r in steps if r.get("covered_later_by")),
                                steps_naming_nothing_measurable=sum(1 for r in steps if r.get("error")),
                                seeded_steps=sum(1 for r in steps if r.get("seeded")), confirmed_steps=sum(1 for r in steps if r.get("confirmed")),
                                parts_not_named=len(cov["not_named"]["part"]), screws_not_named=len(cov["not_named"]["screw"]),
                                hardware_not_named=len(cov["not_named"]["hardware"]), specs_matching_nothing=len(cov["matching_nothing"]),
                                definition_findings=len(order["definition_findings"]),
                                scoped_parts_in_no_assembly=sum(1 for n in ctx.scope if not per[n]["named_in_assembly"])),
                evidence=[], assemblies=evidence_rows, per_assembly=per_asm, coverage=cov, definition_findings=order["definition_findings"],
                entered_as_unit=order.get("entered_as_unit", {}), build_order=W.seq,
                notes=f"straight insertion along each step's direction in 1 mm samples until the part's box clears every assembled part's box (capped at {PATH_CAP_MM:g} mm: path_capped), exact booleans of the coarse screening solids "
                      "against the parts assembled earlier (this assembly's base and steps, plus every assembly in its `after`); screw steps = driver_access path against the "
                      "assembled parts only (with a ball-end key tilt sweep where blocked, driver_access tilt_sweep); manifest frame (every joint at 0: the bench); coverage over every manifest part; seeded steps are drafts, confirmed steps name what supports them; "
                      "seat overlaps and the first path contact apart from the seat confirmed by the exact OCC common of the STEPs where both parts have one (seat_overlap_exact_mm3, path_first_exact_mm3; the coarse values kept); "
                      "a subassembly whose parts all enter another assembly in one step is a bench unit: built before it (build_order), its parts not counted as named twice (entered_as_unit)")
