"""The target's measures (infra/config/targets.json how_well) from a WBC evaluation's native traces, per segment, and a
side-by-side comparison of runs as distributions over all evaluated motions.

    APE0_MODEL_DIR=... .venv-control/bin/python -B control/wbc/agility/run_measures.py measure \
        --evaluate artifacts/runs/RUN/evidence/evaluate-native --allocation ALLOCATION --out RUN.json
    python3 control/wbc/agility/run_measures.py compare LABEL=RUN.json LABEL=RUN.json [--out COMPARE.json]

Per nominal teacher segment (median over its worlds): leg and arm joint RMS error against the reference (rad), knee lag (ms, as
agility_metrics), foot contact agreement with the reference (agility_metrics), worlds that met a native fall condition,
final travel error (m), peak torque (N m), and each joint's mean squared current (for heat). Run with the body the run
used (APE0_MODEL_DIR for a generated model; R3 with APE0_ARM_SCALE / APE0_FEET_SCALE / APE0_FIST as its training):
foot heights come from that body's kinematics. Heat is each joint's RMS current over its servo's rated current over
all target segments together, the target's 'heat' measure; the hottest joint is reported. Segments are classed by
targets.json: target, held out, or chained window. Scores, not verdicts.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEG = ('hip_yaw', 'hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll')
ARM = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow')


def rated_currents(allocation):
    """{joint: rated current A} for the 20 servo joints of a plant allocation (control/common/plant/dynamics.py)."""
    sys.path.insert(0, str(ROOT / 'control/common/plant'))
    import dynamics
    models = json.loads((ROOT / 'robot/model/dynamics/actuator-dynamics.json').read_text())['models']
    groups = dynamics.ALLOCATIONS[allocation]
    return {f'{s}_{g}': models[m]['rated_current_A'] for g, m in groups.items() for s in 'RL'}


def measure(a):
    sys.path.insert(0, str(HERE))
    import agility_metrics as am  # its model is the body APE0_MODEL_DIR (or R3) names
    report = json.loads((a.evaluate / 'report.json').read_text())
    rated = rated_currents(a.allocation)
    J = am.J
    legs = [J.index(f'{s}_{j}') for s in 'RL' for j in LEG]
    arms = [J.index(f'{s}_{j}') for s in 'RL' for j in ARM]
    rows = []
    for r in report['rows']:
        if r['condition'] != 'nominal' or r['mode'] != 'teacher':
            continue
        t = dict(np.load(a.evaluate / r['trace']))
        n = len(t['qpos']) - 1
        err = t['qpos'][:n, :, 7:] - t['ref_joint_pos'][:n]
        rms = lambda ids: float(np.median(np.sqrt((err[:, :, ids] ** 2).mean((0, 2)))))
        cur = t['current'][:n]  # [T, worlds, 22] in actuator order
        rows.append(dict(segment=r['segment'], frames=n, legs_rms_rad=rms(legs), arms_rms_rad=rms(arms),
            falls=r['native_termination_condition']['worlds_flagged'], worlds=r['worlds'],
            final_xy_error_m=r['final_root_xy_error_m']['50'], reference_travel_m=r['reference_travel_m']['50'],
            peak_torque_Nm=r['peak_abs_torque_Nm'], current_ms=(cur ** 2).mean((0, 1)).tolist(),
            **{k: v for k, v in am.segment(t, worlds=range(0, t['qpos'].shape[1], 2)).items()
               if k in ('knee_lag_ms', 'contact_match')}))
        print(f"{r['segment']:42s} legs {rows[-1]['legs_rms_rad']:.4f} arms {rows[-1]['arms_rms_rad']:.4f} "
              f"falls {rows[-1]['falls']}", flush=True)
    names = [x['joint'] for x in json.loads((am.XML.parent / 'actuators.json').read_text())['actuators']]
    out = dict(schema='ape0.run-measures.v1', evaluate=str(a.evaluate), allocation=a.allocation, model=str(am.XML),
               actuator_order=names, rated_current_A=rated, segments=rows)
    a.out.write_text(json.dumps(out, indent=1) + '\n')


def stats(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None
    return dict(n=len(v), p10=round(float(np.percentile(v, 10)), 4), median=round(float(np.median(v)), 4),
                p90=round(float(np.percentile(v, 90)), 4))


def summarize(run, target):
    cls = lambda s: 'window' if s.startswith('window-') else 'target' if s in target['motions'] else \
        'held_out' if s in target['held_out'] else 'other'
    out = {}
    for c in ('target', 'held_out', 'window'):
        rows = [r for r in run['segments'] if cls(r['segment']) == c]
        if not rows:
            continue
        out[c] = dict(motions=len(rows), legs_rms_rad=stats([r['legs_rms_rad'] for r in rows]),
            arms_rms_rad=stats([r['arms_rms_rad'] for r in rows]), knee_lag_ms=stats([r['knee_lag_ms'] for r in rows]),
            contact_disagreement=stats([None if r['contact_match'] is None else 1 - r['contact_match'] for r in rows]),
            falls=f"{sum(r['falls'] for r in rows)} of {sum(r['worlds'] for r in rows)} episodes",
            peak_torque_Nm=stats([r['peak_torque_Nm'] for r in rows]))
    # heat: RMS current over rated per joint over all target segments, frame-weighted
    rows = [r for r in run['segments'] if cls(r['segment']) == 'target']
    w = np.array([r['frames'] for r in rows], float)
    ms = np.array([r['current_ms'] for r in rows])
    rms = np.sqrt((ms * w[:, None]).sum(0) / w.sum())
    over = {j: round(float(rms[i] / run['rated_current_A'][j]), 3) for i, j in enumerate(run['actuator_order'])
            if j in run['rated_current_A']}
    hot = max(over, key=over.get)
    out['heat'] = dict(hottest_joint=hot, rms_over_rated=over[hot], per_joint=over)
    return out


def compare(a):
    target = next(t for t in json.loads((ROOT / 'infra/config/targets.json').read_text())['targets']
                  if t['id'] == 'playful-ape-t1')
    runs = {}
    segments = None
    for spec in a.runs:
        label, path = spec.split('=', 1)
        run = json.loads(Path(path).read_text())
        names = [r['segment'] for r in run['segments']]
        if not names or len(names) != len(set(names)) or (segments is not None and segments != set(names)):
            raise ValueError(f'{label}: expected the same nonempty set of unique segments in each run')
        segments = set(names)
        runs[label] = summarize(run, target)
    for c in ('target', 'held_out', 'window'):
        print(f'\n{c}')
        for label, s in runs.items():
            if c not in s:
                continue
            x = s[c]
            f = lambda m: '-' if not x[m] else f"{x[m]['median']:.4g} ({x[m]['p10']:.4g}-{x[m]['p90']:.4g})"
            print(f"  {label:10s} n={x['motions']:3d}  legs {f('legs_rms_rad')}  arms {f('arms_rms_rad')}  knee lag ms "
                  f"{f('knee_lag_ms')}  contact miss {f('contact_disagreement')}  falls {x['falls']}  peak N m {f('peak_torque_Nm')}")
    print('\nheat (RMS current over rated, target segments)')
    for label, s in runs.items():
        print(f"  {label:10s} hottest {s['heat']['hottest_joint']} {s['heat']['rms_over_rated']}")
    if a.out:
        a.out.write_text(json.dumps(dict(schema='ape0.run-compare.v1', runs=runs), indent=1) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--evaluate', type=Path, required=True)
    m.add_argument('--allocation', required=True)
    m.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('runs', nargs='+')
    c.add_argument('--out', type=Path)
    a = ap.parse_args()
    measure(a) if a.cmd == 'measure' else compare(a)


if __name__ == '__main__':
    main()
