"""Per-joint validation of the RobStride RS05: each joint group swapped to the RS05 on its own, against the locked
three-tier set, on the target motions and the stress tempos (inverse dynamics, control/wbc/agility/allocation.py).

Input: one allocation report per allocation and motion set (allocation.py --allocation NAME, one process each):
  DIR/target/<allocation>/report.json   the 59 playful-ape-t1 motions on the long-arm body
  DIR/stress/<allocation>/report.json   the agility catalogue: faster tempos and hops (stress tests, never targets)

Per joint group g (R and L pooled, frame-weighted; the worse side for the worst motion), for the locked set and for
`tier3-rs05-<g>` (only g changed: its actuator law, rotor inertia, friction and mass):
  motor line   share of frames past the actuator's torque-speed line (exact per frame), over the target tape and per
               motion; motions past 2 % of their frames
  heat         RMS torque over rated over the whole target tape (a 402 s play session)
  overload     the hardest single motion's RMS over rated
  stress       the fastest tempo of each stress family whose frames stay within 2 % past the line
Each is graded 0-5 with infra.storage.score_guard.grade (2.5 at the reference: 2 %, 0.7 x rated, 1.6 x rated, as the tier
pick). The joint's grade is the lowest of the three. The swap's cost to the rest of the body (the heavier RS05 changes
the other joints' loads) is reported as the change of every other group's motor-line share and heat.

    python3 robot/actuators/rs05-fit/per_joint.py --runs .cache/work/rs05-alloc --out robot/actuators/rs05-fit/per-joint.json

Lower bound for a perfect controller on the rigid model; scores, not verdicts.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from infra.storage.score_guard import grade  # noqa: E402

BASE = 'tier3-st3025-sts3250-c047'
GROUPS = ('hip_pitch', 'knee', 'ankle_pitch', 'hip_roll', 'hip_yaw', 'ankle_roll', 'shoulder_pitch', 'shoulder_roll',
          'shoulder_yaw', 'elbow')
COMBOS = ('tier3-rs05-hip-knee', 'tier3-rs05-legs', 'tier3-rs05-legs-shoulder')
BEYOND_REF, HEAT_REF, OVER_REF = 0.02, 0.7, 1.6
RS05_G, MASS_G = 191, dict(st3025=124, sts3250=74.5, c047=55)


def load(runs, kind, alloc):
    f = Path(runs) / kind / alloc / 'report.json'
    return json.loads(f.read_text()) if f.exists() else None


def group_measures(rep, g):
    """Frame-weighted motor-line share and RMS over rated of group g over all motions; per-motion worst side."""
    frames = beyond = sq = 0.0
    per = {}
    for row in rep['rows']:
        js = [v for j, v in row['joints'].items() if j[2:] == g]
        n = row['frames']
        b = max(v['beyond_share'] for v in js)
        r = max(v['rms_over_rated'] for v in js)
        per[row['motion']] = dict(beyond_share=b, rms_over_rated=r, use_max=max(v['use']['max'] for v in js),
                                  speed_max=max(v['speed_rad_s']['max'] for v in js), servo=js[0]['servo'])
        frames += n * len(js)
        beyond += sum(v['beyond_share'] for v in js) * n
        sq += sum(v['rms_over_rated'] ** 2 for v in js) * n
    return dict(beyond_share=beyond / frames, rms_over_rated=math.sqrt(sq / frames), per_motion=per,
                robot_mass_kg=rep['rows'][0]['robot_mass_kg'])


def family_tempo(name):
    for pat, f in ((r'(.+?)-x([\d.]+)$', float), (r'(.+?)-([\d.]+)hz$', float), (r'(.+?)-([\d.]+)s$', lambda s: 1 / float(s)),
                   (r'(hop)-([\d.]+)cm$', float), (r'(turn)-(\d+)dps$', float)):
        m = re.match(pat, name)
        if m:
            return m.group(1), f(m.group(2))
    return name, 1.0


def fastest(per):
    fams = {}
    for m, v in per.items():
        f, t = family_tempo(m)
        fams.setdefault(f, []).append((t, v['beyond_share'] <= BEYOND_REF, m))
    out = {}
    for f, lst in fams.items():
        if len(lst) < 2:
            continue
        ok = [t for t, good, _ in sorted(lst) if good]
        out[f] = dict(tempos=sorted(t for t, _, _ in lst), fastest_within=max(ok) if ok else None)
    return out


def summary(t, s):
    worst = max(t['per_motion'].items(), key=lambda kv: kv[1]['rms_over_rated'])
    over = sorted(((m, round(v['beyond_share'], 3)) for m, v in t['per_motion'].items() if v['beyond_share'] > BEYOND_REF),
                  key=lambda x: -x[1])
    stress_over = sorted(((m, round(v['beyond_share'], 3)) for m, v in s['per_motion'].items() if v['beyond_share'] > BEYOND_REF),
                         key=lambda x: -x[1]) if s else []
    g_line, g_heat, g_over = grade(t['beyond_share'], BEYOND_REF), grade(t['rms_over_rated'], HEAT_REF), grade(worst[1]['rms_over_rated'], OVER_REF)
    return dict(tape_beyond_share=round(t['beyond_share'], 4), tape_rms_over_rated=round(t['rms_over_rated'], 3),
                worst_motion=worst[0], worst_motion_rms_over_rated=round(worst[1]['rms_over_rated'], 3),
                target_motions_past_line=over, stress_motions_past_line=stress_over,
                stress_fastest_within=fastest(s['per_motion']) if s else {},
                peak_speed_rad_s=round(max(v['speed_max'] for v in list(t['per_motion'].values()) + (list(s['per_motion'].values()) if s else [])), 2),
                grades=dict(motor_line=g_line, heat=g_heat, overload=g_over, joint=min(g_line, g_heat, g_over)),
                robot_mass_kg=t['robot_mass_kg'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    bt, bs = load(a.runs, 'target', BASE), load(a.runs, 'stress', BASE)
    base = {g: summary(group_measures(bt, g), group_measures(bs, g)) for g in GROUPS}
    swaps = {}
    for g in GROUPS:
        al = f'tier3-rs05-{g}'
        rt, rs = load(a.runs, 'target', al), load(a.runs, 'stress', al)
        own = summary(group_measures(rt, g), group_measures(rs, g))
        others = {}
        for h in GROUPS:
            if h == g:
                continue
            o = group_measures(rt, h)
            others[h] = dict(d_beyond_share=round(o['beyond_share'] - group_measures(bt, h)['beyond_share'], 4),
                             d_rms_over_rated=round(o['rms_over_rated'] - group_measures(bt, h)['rms_over_rated'], 3))
        worst_other = max(others.items(), key=lambda kv: kv[1]['d_rms_over_rated'])
        swaps[g] = dict(allocation=al, rs05=own, locked=base[g],
                        gain=dict(grade=round(own['grades']['joint'] - base[g]['grades']['joint'], 2),
                                  target_motions_freed=len(base[g]['target_motions_past_line']) - len(own['target_motions_past_line']),
                                  stress_motions_freed=len(base[g]['stress_motions_past_line']) - len(own['stress_motions_past_line'])),
                        cost=dict(mass_g_per_side=round(RS05_G - MASS_G[base[g]['worst_motion'] and bt['rows'][0]['joints'][f'R_{g}']['servo']], 1),
                                  robot_mass_kg=own['robot_mass_kg'], worst_other_joint=worst_other[0],
                                  worst_other_d_rms_over_rated=worst_other[1]['d_rms_over_rated']),
                        others=others)
    combos = {}
    for c in COMBOS:
        rt, rs = load(a.runs, 'target', c), load(a.runs, 'stress', c)
        if rt:
            combos[c] = {g: summary(group_measures(rt, g), group_measures(rs, g) if rs else None) for g in GROUPS}
    out = dict(schema='ape0.rs05-per-joint.v1', method=__doc__.strip(), runs=a.runs, base=BASE, locked=base, swaps=swaps,
               combos=combos)
    Path(a.out).write_text(json.dumps(out, indent=1))

    print(f"{'joint':15s} {'locked':8s} {'grade L->R':>11s} {'tape past line %':>17s} {'heat xR':>12s} {'target>2%':>10s} {'stress>2%':>10s}  +g  other joint hit")
    for g in GROUPS:
        s = swaps[g]; L, R = s['locked'], s['rs05']
        servo = bt['rows'][0]['joints'][f'R_{g}']['servo']
        print(f"{g:15s} {servo:8s} {L['grades']['joint']:4.2f}->{R['grades']['joint']:4.2f} "
              f"{100 * L['tape_beyond_share']:7.2f}->{100 * R['tape_beyond_share']:5.2f} "
              f"{L['tape_rms_over_rated']:5.2f}->{R['tape_rms_over_rated']:4.2f} "
              f"{len(L['target_motions_past_line']):4d}->{len(R['target_motions_past_line']):<3d} "
              f"{len(L['stress_motions_past_line']):4d}->{len(R['stress_motions_past_line']):<3d} "
              f"{s['cost']['mass_g_per_side']:5.0f}  {s['cost']['worst_other_joint']} {s['cost']['worst_other_d_rms_over_rated']:+.3f}")
    for c, v in combos.items():
        print(c, {g: v[g]['grades']['joint'] for g in GROUPS}, 'mass', v['knee']['robot_mass_kg'])


if __name__ == '__main__':
    main()
