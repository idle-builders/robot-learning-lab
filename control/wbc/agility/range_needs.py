"""How much joint range each target and held-out move asks for, against the body's stops (kinematics only).

Every move of the target (library.py catalogues, the motions target_tapes.py builds) is built on the selected body
(APE0_MODEL_DIR, as library.py) with every joint's IK bound widened to WIDE_DEG, once per stance in
library.fit_candidates (R3's stance first; on all fours the best few poses by stop excess). Per stance it records each
joint's angle span over the move; the ankles count only frames their foot touches the floor (a swinging foot tilts
where an ankle stop binds, as library.Body.legs allows), and the span with swing frames is kept for information. A move is reachable under a set of ranges when one of its stances stays inside
them, so any scenario's count comes from the record without rebuilding.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-rs05 .venv-control/bin/python -B control/wbc/agility/range_needs.py \
      --target playful-ape-t1 --out DIR

Writes DIR/needs.json (per move and stance: joint spans in degrees, left and right merged; the body's stops) and
DIR/unlock.json (ranges -> moves reachable, target and held out: per joint, a grid of widenings, its Pareto front
and the named TIERS); `--from DIR` redoes unlock.json from an existing needs.json. With `--bounds today` or a TIERS
name the IK is held to that range set instead, and unlock.json also counts the moves built inside it on every frame:
the check of the span prediction (moves authored in joint angles, chest beats and deep squats, ignore IK bounds). Retained R3 rollouts are measured as recorded.
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import library

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOINTS = ['hip_yaw', 'hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll',
          'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow']
# IK bounds while measuring: needs.json flags spans reaching a bound (including alternate knuckle-rock poses). Knee and elbow do not hyperextend.
WIDE_DEG = dict(hip_yaw=(-70, 70), hip_pitch=(-140, 70), hip_roll=(-70, 50), knee=(0, 160), ankle_pitch=(-70, 70),
                ankle_roll=(-50, 50), shoulder_pitch=(-100, 200), shoulder_roll=(-50, 140), shoulder_yaw=(-130, 130),
                elbow=(0, 160))
KNUCKLE_POSES = 6  # all-fours stances built per move: R3's plus the best poses by stop excess
TOL_DEG = .05  # IK round-off allowed at a stop
STRAIGHT_TOL_DEG = 2.  # retained R3 rollouts overextend a straight knee or elbow by up to 1.6 deg: counted as straight


def joint_index(B):
    """{joint type: [qpos address of the right and left joint]}."""
    return {j: [B.m.jnt_qposadr[B.m.joint(f'{s}_{j}').id] for s in library.SIDES] for j in JOINTS}


def spans(q, index, flat=None):
    """Each joint's [min, max] in degrees over the move, both sides. flat: [T, 2] (right, left) foot on the floor (any
    sole corner, heel lift included); given, the ankle joints count only those frames: a lifted foot's orientation is
    only a preference of the IK, which tilts it where the ankle stops require (library.Body.legs)."""
    out = {}
    for j, ads in index.items():
        vals = []
        for side, a in enumerate(ads):
            rows = q[:, a] if flat is None or not j.startswith('ankle') else q[flat[:, side], a]
            vals.append(rows)
        v = np.degrees(np.concatenate(vals))
        if not v.size:  # neither ankle has a stance constraint
            out[j] = [0., 0.]
            continue
        out[j] = [round(float(v.min()), 2), round(float(v.max()), 2)]
    return out


def excess(span, stops):
    """Largest angle beyond a stop, degrees, per joint (0 inside)."""
    return {j: round(max(0., stops[j][0] - lo, hi - stops[j][1]), 2) for j, (lo, hi) in span.items()}


def pose_excess(B, K, index, stops):
    q = library._knuckle_pose(B, K)
    if q is None:
        return None
    return max(excess(spans(q[None], index), stops).values())


def measure(B, make, index, stops):
    """[(stance change, joint spans)] for one move, R3's stance first; raises if no stance builds."""
    kind = library.move_kind(make)
    defaults = dict(sit_back=0., gait_z=library.GAIT_Z, gait_lean=library.GAIT_LEAN, knuckle=dict(library.KNUCKLE),
                    knuckle_walk_hip_x=-.055)
    cands = library.fit_candidates(kind)
    if kind == 'knuckle':
        ranked = sorted(((pose_excess(B, c['knuckle'], index, stops), i) for i, c in enumerate(cands[1:], 1)),
                        key=lambda t: (np.inf if t[0] is None else t[0], t[1]))
        cands = [cands[0]] + [cands[i] for e, i in ranked[:KNUCKLE_POSES - 1] if e is not None]
    out, first = [], None
    for i, change in enumerate(cands):
        B.set_fit(**dict(defaults, **change))
        B.ik_miss = B.swing_tilt = 0.
        try:
            motion = make()
        except ValueError as e:
            first = first or e
            continue
        label = {} if i == 0 else {k: (dict(pitch_deg=round(float(np.degrees(v['pitch'])), 1),
                                             **{x: v[x] for x in ('hip_z', 'hip_x', 'ahead')})
                                        if k == 'knuckle' else round(float(np.degrees(v)), 1) if k == 'gait_lean'
                                        else v) for k, v in change.items()}
        flat = None if motion.get('corners') is None else np.asarray(motion['corners']).any(2)
        out.append(dict(stance=label, name=motion['name'], span=spans(motion['qpos'], index, flat),
                        span_with_swing=spans(motion['qpos'], index), swing_foot_max_tilt_rad=motion['swing_foot_max_tilt_rad'],
                        ik_max_miss_m=float(motion.get('ik_max_miss_m') or 0.)))
        if kind is None:
            break
    B.set_fit(**defaults)
    if not out:
        raise first
    return out


def reachable(move, ranges):
    """The first stance of the move inside ranges, or None."""
    for s in move['stances']:
        if all(ranges[j][0] - TOL_DEG <= lo and hi <= ranges[j][1] + TOL_DEG for j, (lo, hi) in s['span'].items()):
            return s
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--target', default='playful-ape-t1')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bounds', default='wide', choices=['wide', 'today', *TIERS], help="IK bounds: 'wide' (WIDE_DEG, measures the need), 'today' "
                    "(the body's stops) or a TIERS name (stops widened by it): checks the span prediction by building")
    ap.add_argument('--from', dest='source', type=Path, help='recompute unlock.json from DIR/needs.json, no rebuild')
    a = ap.parse_args()
    if a.source:
        record = json.loads((a.source / 'needs.json').read_text())
        (a.out / 'unlock.json').write_text(json.dumps(unlock(record), indent=1) + '\n')
        print(json.dumps(unlock(record)['summary'], indent=1))
        return
    target = next(t for t in json.loads((ROOT / 'infra/config/targets.json').read_text())['targets'] if t['id'] == a.target)
    family = {m: f for f, ms in target['families'].items() for m in ms}
    B = library.Body()
    index = joint_index(B)
    stops = {j: [round(float(np.degrees(B.lo[i[0]])), 2), round(float(np.degrees(B.hi[i[0]])), 2)] for j, i in index.items()}
    bounds = {j: WIDE_DEG[j] for j in JOINTS}
    if a.bounds != 'wide':  # the IK held to a range set: what library.fitted would build on a body with those ranges
        widen = TIERS.get(a.bounds, {})
        bounds = tier_bounds(stops, widen)
    for j, ads in index.items():
        assert all(np.isclose(B.lo[ads[0]], B.lo[x]) and np.isclose(B.hi[ads[0]], B.hi[x]) for x in ads), j
        for x in ads:
            B.lo[x], B.hi[x] = np.radians(bounds[j])
    sets = [('target', library.catalogue(B) + library.ape_catalogue(B) + library.knuckle_catalogue(B), target['motions']),
            ('held_out', library.validation_catalogue(B), target['held_out'])]
    moves, failed = {}, {}
    for which, makers, names in sets:
        for make in makers:
            t0 = time.time()
            try:
                stances = measure(B, make, index, stops)
            except (ValueError, FileNotFoundError) as e:
                failed[f"{which}: {'/'.join(n for n in make.__code__.co_names if n != 'B')} {make.__defaults__ or ''}"] = str(e)
                continue
            name = stances[0]['name']
            if name not in names or name in moves:
                continue
            moves[name] = dict(set=which, family=family.get(name, 'held out'), kind=library.move_kind(make),
                               stances=[{k: v for k, v in s.items() if k != 'name'} for s in stances])
            print(f'{name}: {len(stances)} stances, {time.time() - t0:.1f} s', flush=True)
    wide_hits = {n: [j for s in m['stances'] for j, (lo, hi) in s['span'].items()  # a bound of 0 is the joint's own
                     if (bounds[j][0] and lo <= bounds[j][0] + TOL_DEG) or hi >= bounds[j][1] - TOL_DEG]
                 for n, m in moves.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    record = dict(schema='ape0.range-needs.v1', target=a.target,
                  body=os.environ.get('APE0_MODEL_DIR') or 'artifacts/robot/model/timestep (R3)', stops_deg=stops,
                  ik_bounds=a.bounds, ik_bounds_deg=bounds, missing=dict(target=sorted(set(target['motions']) - set(moves)),
                                                  held_out=sorted(set(target['held_out']) - set(moves))),
                  failed=failed, presses_ik_bound={n: sorted(set(v)) for n, v in wide_hits.items() if v}, moves=moves)
    (a.out / 'needs.json').write_text(json.dumps(record, indent=1) + '\n')
    (a.out / 'unlock.json').write_text(json.dumps(unlock(record), indent=1) + '\n')
    print(json.dumps(unlock(record)['summary'], indent=1))


STEPS_DEG = (0, 5, 10, 15, 20, 30, 45, 60)  # widening of a stop, in the direction the moves ask for
# Named range sets for the owner's decision, graded by the CAD work each widening needs (docs/research/mechanical-design.md
# section 3, 'Joint ranges against the target'):
# cheap = parameter change and shell/cover re-fits; medium = connector or housing reshapes. Degrees beyond today's stop.
TIERS = dict(cheap=dict(ankle_pitch=10, knee=10, shoulder_yaw=5),
             medium=dict(ankle_pitch=15, knee=10, shoulder_yaw=5, hip_pitch=20),
             full=dict(ankle_pitch=15, knee=10, shoulder_yaw=5, hip_pitch=30, elbow=30))


def tier_bounds(stops, widen):
    """Named sets widen pitch toward flexion only, knee and elbow upward, and shoulder yaw both ways."""
    return {j: (lo - (widen.get(j, 0) if j in ('hip_pitch', 'ankle_pitch', 'shoulder_yaw') else 0),
                hi + (widen.get(j, 0) if j in ('knee', 'elbow', 'shoulder_yaw') else 0))
            for j, (lo, hi) in stops.items()}


def unlock(record):
    """Which moves each set of ranges reaches. A move's stance is reachable when every joint's span lies inside the
    ranges; the move is reachable when one of its stances is. Ranges are today's stops widened per joint by STEPS_DEG
    on the side the moves ask for. Reports: per joint, moves unlocked by widening that joint alone and with every other
    joint free; every grid combination's counts on its Pareto front (fewest total degrees per count); the TIERS."""
    stops, moves = record['stops_deg'], record['moves']
    names = list(moves)
    joint = JOINTS
    # per stance arrays: lo, hi [stances, joints]; owner move index
    lo = np.array([[s['span'][j][0] for j in joint] for n in names for s in moves[n]['stances']])
    hi = np.array([[s['span'][j][1] for j in joint] for n in names for s in moves[n]['stances']])
    owner = np.array([k for k, n in enumerate(names) for _ in moves[n]['stances']])
    is_target = np.array([moves[n]['set'] == 'target' for n in names])
    s_lo, s_hi = np.array([stops[j][0] for j in joint]), np.array([stops[j][1] for j in joint])
    straight = (s_lo == 0) & (lo >= -STRAIGHT_TOL_DEG)
    lo = np.where(straight, np.maximum(lo, 0.), lo)
    below = (lo < s_lo - TOL_DEG).any(0)  # the moves ask past the lower / upper stop on this joint
    above = (hi > s_hi + TOL_DEG).any(0)

    def reached(widen):
        return inside_ranges(s_lo - widen * below, s_hi + widen * above)

    def inside_ranges(r_lo, r_hi):
        ok = ((lo >= r_lo - TOL_DEG) & (hi <= r_hi + TOL_DEG)).all(1)
        out = np.zeros(len(names), bool)
        np.logical_or.at(out, owner, ok)
        return out

    def counts(r):
        return dict(target=int((r & is_target).sum()), held_out=int((r & ~is_target).sum()))

    def ranges(widen):
        return {j: [round(float(s_lo[k] - widen[k] * below[k]), 1), round(float(s_hi[k] + widen[k] * above[k]), 1)]
                for k, j in enumerate(joint) if widen[k]}

    today = reached(np.zeros(len(joint)))
    free = reached(np.full(len(joint), 1e6))
    limiting = [j for k, j in enumerate(joint) if below[k] or above[k]]
    per_joint = {}
    for j in limiting:
        k = joint.index(j)
        alone, rest_free = [], []
        for d in STEPS_DEG:
            w = np.zeros(len(joint)); w[k] = d
            alone.append(dict(widen_deg=d, **counts(reached(w))))
            w = np.full(len(joint), 1e6); w[k] = d
            rest_free.append(dict(widen_deg=d, **counts(reached(w))))
        per_joint[j] = dict(stop=stops[j], asked_below=bool(below[k]), asked_above=bool(above[k]),
                            alone=alone, others_free=rest_free)
    ks = [joint.index(j) for j in limiting]
    front = {}
    for combo in itertools.product(STEPS_DEG, repeat=len(ks)):
        w = np.zeros(len(joint)); w[ks] = combo
        c = counts(reached(w))
        cost = sum(combo)
        key = c['target']
        if key not in front or cost < front[key]['total_widen_deg']:
            front[key] = dict(total_widen_deg=cost, widen_deg={j: d for j, d in zip(limiting, combo) if d}, **c)
    pareto, best = [], 1e9
    for t in sorted(front, reverse=True):  # keep a count only if it needs fewer degrees than every larger count
        if front[t]['total_widen_deg'] < best:
            best = front[t]['total_widen_deg']
            pareto.append(dict(front[t], ranges=ranges(np.array([front[t]['widen_deg'].get(j, 0) for j in joint]))))
    tiers = {}
    for name, widen in TIERS.items():
        bounds = tier_bounds(stops, widen)
        r = inside_ranges(*np.array([bounds[j] for j in joint]).T)
        tiers[name] = dict(widen_deg=widen, ranges={j: bounds[j] for j in widen}, **counts(r),
                           reached=sorted(n for n, x in zip(names, r) if x))
    built = None
    if record['ik_bounds'] != 'wide':  # a build check: moves built with the IK held to these ranges whose every frame,
        b = record['ik_bounds_deg']    # swing ankles and joint-space arm or squat poses included, stays inside them
        def inside(s):
            return all((b[j][0] == 0 and l >= -STRAIGHT_TOL_DEG or l >= b[j][0] - TOL_DEG) and h <= b[j][1] + TOL_DEG
                       for j, (l, h) in s['span_with_swing'].items())
        r = np.array([any(inside(s) for s in moves[n]['stances']) for n in names])
        built = dict(**counts(r), moves=sorted(n for n, x in zip(names, r) if x))
    excess = np.maximum(0, np.maximum(s_lo - lo, hi - s_hi))  # per stance and joint, degrees beyond the stop
    per_move = {}
    for k, n in enumerate(names):  # the stance with the fewest total degrees beyond the stops
        rows = np.flatnonzero(owner == k)
        b = rows[np.argmin(excess[rows].sum(1))]
        per_move[n] = dict(set=moves[n]['set'], family=moves[n]['family'],
                           beyond_stop_deg={j: round(float(excess[b, i]), 1) for i, j in enumerate(joint) if excess[b, i] > TOL_DEG},
                           stance=moves[n]['stances'][b - rows[0]]['stance'])
    return dict(schema='ape0.range-unlock.v1', stops_deg=stops, limiting=limiting, steps_deg=STEPS_DEG,
                summary=dict(today=counts(today), all_free=counts(free),
                             moves=dict(target=int(is_target.sum()), held_out=int((~is_target).sum())),
                             **({} if built is None else dict(built_inside_ik_bounds={k: v for k, v in built.items()
                                                                                      if k != 'moves'}))),
                built_inside_ik_bounds=built and built['moves'],
                reached_today=sorted(n for n, x in zip(names, today) if x),
                never=sorted(n for n, x in zip(names, free) if not x),
                tiers=tiers, per_joint=per_joint, per_move=per_move, pareto=sorted(pareto, key=lambda p: p['target']))


if __name__ == '__main__':
    sys.exit(main())
