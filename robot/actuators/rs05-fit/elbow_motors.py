"""Elbow motor comparison: today's STS3250 against the RS05 and the two narrower round motors (DM-J3507, AKE40-6), each
on the elbow alone and together with the four RS05 joints, on the target motions, the stress tempos and the faster
all-fours set (control/wbc/agility/allocation.py reports, per_joint.py measures and grades).

    python3 robot/actuators/rs05-fit/elbow_motors.py --runs .cache/work/rs05-alloc --out robot/actuators/rs05-fit/elbow-motors.json

Lower bound for a perfect controller on the rigid model; scores, not verdicts.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from per_joint import BASE, GROUPS, fastest, group_measures, load, summary  # noqa: E402

MOTORS = ('sts3250', 'rs05', 'dm-j3507', 'ake40-6', 'gim4305-10')


def alloc(motor, with_four):
    if motor == 'sts3250':
        return 'tier3-rs05-legs-shoulder' if with_four else BASE
    if motor == 'rs05':
        return 'tier3-rs05-legs-shoulder-elbow' if with_four else 'tier3-rs05-elbow'
    return f'tier3-rs05-legs-shoulder-elbow-{motor}' if with_four else f'tier3-{motor}-elbow'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = {}
    for four in (False, True):
        for mo in MOTORS:
            al = alloc(mo, four)
            t, s, k = (load(a.runs, kind, al) for kind in ('target', 'stress', 'knuckle'))
            if t is None:
                continue
            el = summary(group_measures(t, 'elbow'), group_measures(s, 'elbow') if s else None)
            row = dict(allocation=al, elbow=el, robot_mass_kg=t['rows'][0]['robot_mass_kg'],
                       joint_grades={g: summary(group_measures(t, g), None)['grades']['joint'] for g in GROUPS})
            if k:
                per = {g: group_measures(k, g)['per_motion'] for g in GROUPS}
                walk = {m: {g: round(per[g][m]['beyond_share'], 3) for g in GROUPS} for m in per['elbow'] if 'walk' in m}
                row['knuckle_walk_beyond_share'] = walk
                row['knuckle_fastest_within'] = {
                    'elbow': fastest({m: v for m, v in per['elbow'].items()}),
                    'worst_joint': fastest({m: dict(beyond_share=max(per[g][m]['beyond_share'] for g in GROUPS)) for m in per['elbow']})}
            out[f"{'four+' if four else ''}{mo}"] = row
    Path(a.out).write_text(json.dumps(dict(schema='ape0.elbow-motors.v1', method=__doc__.strip(), runs=a.runs, rows=out), indent=1))
    print(f"{'set':18s} {'mass':>5s} {'elbow grade':>11s} {'tape past %':>11s} {'heat xR':>7s} {'worst motion xR':>16s}  knuckle walk past line % (elbow / worst joint)")
    for n, r in out.items():
        e = r['elbow']
        kw = r.get('knuckle_walk_beyond_share', {})
        kws = '  '.join(f"{m.split('-')[-1]} {100 * v['elbow']:.1f}/{100 * max(v.values()):.1f}" for m, v in sorted(kw.items()))
        print(f"{n:18s} {r['robot_mass_kg']:5.2f} {e['grades']['joint']:11.2f} {100 * e['tape_beyond_share']:11.2f} "
              f"{e['tape_rms_over_rated']:7.2f} {e['worst_motion_rms_over_rated']:6.2f} {e['worst_motion'][:9]:9s}  {kws}")


if __name__ == '__main__':
    main()
