"""Baseline foot against a sole variant, with the baseline's repeat as the noise floor (foot_measure.py output).

    .venv/bin/python -B control/wbc/agility/foot_compare.py MEASURE.json OUT.json

For each measure: the distribution over motions per arm (median, p10, p90), the per-motion paired change of the sole
and of the repeat against the baseline (median and p10-p90), and on how many motions the sole's change is larger than
the repeat's in size. The stress tape has no repeat; its rows are read against the main tape's noise. Counts (falls,
edge events) are summed beside the measurements. Older FSR summaries that included unconverged fits are omitted.
"""
import json
import sys
from pathlib import Path

import numpy as np

MEASURES = {  # name: (extractor, unit, lower is better)
    'slip speed p95': (lambda r: r['slip_speed_p95_mm_s'], 'mm/s', True),
    'slide per planted interval, median world': (lambda r: r['slide_per_interval_mm']['median_world'], 'mm', True),
    'slide per planted interval, worst world': (lambda r: r['slide_per_interval_mm']['worst_world'], 'mm', True),
    'planted-foot lift, median world': (lambda r: r['planted_lift_mm']['median_world'], 'mm', True),
    'planted-foot lift, worst world': (lambda r: r['planted_lift_mm']['worst_world'], 'mm', True),
    'CoP margin min': (lambda r: r['cop_margin_mm']['min'], 'mm', False),
    'CoP margin p5': (lambda r: r['cop_margin_mm']['p5'], 'mm', False),
    'CoP margin p50': (lambda r: r['cop_margin_mm']['p50'], 'mm', False),
    'CoP on the edge, share of supporting frames': (lambda r: r['edge_share'], '', True),
    'friction use p95': (lambda r: r['friction_use']['p95'], 'Ft/Fn', True),
    'friction use max': (lambda r: r['friction_use']['max'], 'Ft/Fn', True),
    'peak force one foot, median world': (lambda r: r['peak_force_n']['one_foot_median_world'], 'N', True),
    'peak force one foot, max': (lambda r: r['peak_force_n']['one_foot_max'], 'N', True),
    'peak force both feet, max': (lambda r: r['peak_force_n']['both_feet_max'], 'N', True),
    'FSR toe-lateral p95 (model)': (lambda r: r['fsr_model_n'].get('toe_lateral', {}).get('p95'), 'N', None),
    'FSR heel-lateral p95 (model)': (lambda r: r['fsr_model_n'].get('heel_lateral', {}).get('p95'), 'N', None),
    'FSR mid-medial p95 (model)': (lambda r: r['fsr_model_n'].get('mid_medial', {}).get('p95'), 'N', None),
    'FSR toe-lateral unloaded share (model)': (lambda r: r['fsr_model_n'].get('toe_lateral', {}).get('unloaded_share'), '', None),
    'FSR heel-lateral unloaded share (model)': (lambda r: r['fsr_model_n'].get('heel_lateral', {}).get('unloaded_share'), '', None),
    'FSR mid-medial unloaded share (model)': (lambda r: r['fsr_model_n'].get('mid_medial', {}).get('unloaded_share'), '', None),
    'FSR pressure fit share': (lambda r: 1 - r['fsr_model_unconverged_frames'] / r['fsr_model_support_frames']
        if r['fsr_model_support_frames'] else None, '', None),
    'leg joint RMS error': (lambda r: r['leg_rms_err_rad'], 'rad', True),
    'arm joint RMS error': (lambda r: r['arm_rms_err_rad'], 'rad', True),
}
COUNTS = ('falls', 'edge_events')


def dist(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    return None if not len(v) else dict(median=round(float(np.median(v)), 4), p10=round(float(np.percentile(v, 10)), 4),
        p90=round(float(np.percentile(v, 90)), 4), motions=int(len(v)))


def value(row, key, fn):
    if key.startswith('FSR') and 'fsr_model_support_frames' not in row:
        return None
    return fn(row)


def compare(res, base, sole, repeat=None):
    A = res['arms']
    arms = (base, sole, repeat) if repeat else (base, sole)
    names = list(A[base]['rows'])
    for arm in arms[1:]:
        missing = sorted(set(names) - A[arm]['rows'].keys())
        extra = sorted(A[arm]['rows'].keys() - set(names))
        if missing or extra:
            raise ValueError(f'{arm}: missing motions {missing}; extra motions {extra}')
    out = dict(base=base, sole=sole, repeat=repeat, motions=len(names), measures={}, counts={}, worst={})
    for key, (fn, unit, lower) in MEASURES.items():
        get = lambda arm: [value(A[arm]['rows'][n], key, fn) for n in names]
        b, s = get(base), get(sole)
        ds = [None if x is None or y is None else y - x for x, y in zip(b, s)]
        row = dict(unit=unit, lower_is_better=lower, baseline=dist(b), sole=dist(s), sole_minus_baseline=dist(ds))
        if repeat:
            r = get(repeat)
            dn = [None if x is None or y is None else y - x for x, y in zip(b, r)]
            row.update(repeat=dist(r), repeat_minus_baseline=dist(dn),
                motions_sole_change_beyond_repeat=int(sum(1 for a, c in zip(ds, dn) if a is not None and c is not None and abs(a) > abs(c))),
                motions_sole_better_beyond_repeat=None if lower is None else int(sum(1 for a, c in zip(ds, dn)
                    if a is not None and c is not None and abs(a) > abs(c) and ((a < 0) == lower))))
        out['measures'][key] = row
    for c in COUNTS:
        out['counts'][c] = {arm: int(sum(A[arm]['rows'][n][c] for n in names)) for arm in arms}
    for arm in (base, sole):  # the motions where each arm holds worst, by slip and by margin
        rows = A[arm]['rows']
        out['worst'][arm] = dict(
            slip_speed_p95=sorted(((n, round(rows[n]['slip_speed_p95_mm_s'] or 0, 1)) for n in names), key=lambda x: -x[1])[:5],
            cop_margin_min=sorted(((n, round(rows[n]['cop_margin_mm']['min'], 1)) for n in names if rows[n]['cop_margin_mm']['min'] is not None),
                key=lambda x: x[1])[:5],
            planted_lift_worst=sorted(((n, round(rows[n]['planted_lift_mm']['worst_world'], 1)) for n in names), key=lambda x: -x[1])[:5],
            falls=[(n, rows[n]['falls'], rows[n]['first_fall_s'][:3]) for n in names if rows[n]['falls']])
    out['per_motion'] = {n: {arm: {k: value(A[arm]['rows'][n], k, fn) for k, (fn, _, _) in MEASURES.items()} | {c: A[arm]['rows'][n][c] for c in COUNTS}
        for arm in arms} for n in names}
    return out


if __name__ == '__main__':
    res = json.loads(Path(sys.argv[1]).read_text())
    out = dict(main=compare(res, 'baseline', 'sole', 'baseline-repeat'))
    if 'baseline-stress' in res['arms'] or 'sole-stress' in res['arms']:
        out['stress'] = compare(res, 'baseline-stress', 'sole-stress')
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n')
    for name, c in out.items():
        print(f'== {name}: {c["motions"]} motions; counts {c["counts"]}')
        for k, r in c['measures'].items():
            f = lambda d: '-' if not d else f"{d['median']:.3g} ({d['p10']:.3g}..{d['p90']:.3g})"
            extra = f"  noise {f(r.get('repeat_minus_baseline'))}  beyond noise {r.get('motions_sole_change_beyond_repeat')}" if 'repeat' in r else ''
            print(f"  {k:44s} base {f(r['baseline'])}  sole {f(r['sole'])}  d {f(r['sole_minus_baseline'])}{extra}")
