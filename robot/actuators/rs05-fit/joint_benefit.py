"""Which APE0 joints gain agility from a RobStride RS05, read from existing inverse-dynamics traces.

Input: an allocation report from control/wbc/agility/allocation.py that holds both the locked brick set
(`st3025-pitch-roll-sts3250`, servo rotor inertia included) and a small-QDD set (`qdd-damiao-gim`, 5.5 kg body,
rotor inertia close to the RS05's), over the target motions plus faster tempos and hops (stress tests).

For each joint group (R and L pooled, the worse side counts) and motion, the envelope corner (peak speed, peak torque)
is placed against each actuator's torque-speed line. The corner pairs two peaks that may not coincide, so it reads
high (conservative) for every actuator alike. The two allocations differ mainly in reflected rotor inertia at each
joint, so an actuator's peak torque is interpolated linearly in its reflected inertia J between the two traced values:
tau(J) = tau_qdd + (J - J_qdd) / (J_brick - J_qdd) * (tau_brick - tau_qdd). The QDD set's 5.5 kg body (2.8 kg of
actuators) is close to an RS05 leg body, so leg masses are about right for the RS05 and high for the bricks.

RS05 line: tau(w) = min(5.5, 0.163 * (w0(V) - w)), w0 = 50 rad/s * V / 48. This is the steady-state back-EMF + I.R
model of docs/research/actuators-power-and-electronics.md (RS05 detail table), with its no-load speed derated 15 % to
the maker's 50 rad/s at 48 V. Brick lines: 12 V catalogue stall and no-load, both x 0.925 (3S rail), as the tier pick.

    python3 robot/actuators/rs05-fit/joint_benefit.py --report artifacts/runs/cove50-agility-allocation-feet-.../report.json \
        --out robot/actuators/rs05-fit/joint-benefit.json

Scores, not verdicts: the output is per-joint corner use (1.0 = on the line) and the fastest tempo of each motion
family that stays inside each line.
"""
import argparse
import json
import re
from pathlib import Path

RAIL = 0.925
BRICK = {  # 12 V catalogue (robot/model/motor-map/motor-map.json); J = reflected rotor inertia at the output, kg m^2
    'st3025': dict(stall=3.9227, w0=8.901, rated=1.324, g=124, J=0.0046),
    'sts3250': dict(stall=4.9, w0=7.873, rated=1.6333, g=74.5, J=0.024),
    'c047': dict(stall=2.941995, w0=4.717, rated=0.980665, g=55, J=0.024),
}
# Reflected inertia of the two traced allocations (report `servos` armature nominal)
J_TRACED = {'st3025': 0.0046, 'sts3250': 0.024, 'dm-j3507': 0.0006, 'dm-j4310': 0.0018, 'gim3505-8': 0.00032}
LOCKED = {'hip_pitch': 'st3025', 'knee': 'st3025', 'ankle_pitch': 'st3025', 'hip_roll': 'sts3250', 'hip_yaw': 'c047',
          'ankle_roll': 'c047', 'shoulder_pitch': 'sts3250', 'shoulder_roll': 'sts3250', 'shoulder_yaw': 'sts3250',
          'elbow': 'sts3250'}
RS05 = dict(peak=5.5, k=0.163, w0_48=50.0, rated=1.6, g=191, J=200e-7 * 7.75 ** 2)  # rotor 200 g cm^2 (categories.py)
RAILS_V = (22.2, 36.0, 48.0)


def brick_line(name, w):
    s = BRICK[name]
    return max(0.0, s['stall'] * RAIL * (1 - abs(w) / (s['w0'] * RAIL)))


def rs05_line(v, w):
    return max(0.0, min(RS05['peak'], RS05['k'] * (RS05['w0_48'] * v / 48 - abs(w))))


def group_of(joint):
    return re.sub(r'^[RL]_', '', joint)


def family_tempo(name):
    """Split a motion name into a family and a tempo value where higher means faster."""
    m = re.match(r'(.+?)-x([\d.]+)$', name)
    if m:
        return m.group(1), float(m.group(2))
    m = re.match(r'(.+?)-([\d.]+)hz$', name)
    if m:
        return m.group(1), float(m.group(2))
    m = re.match(r'(.+?)-([\d.]+)s$', name)
    if m:
        return m.group(1), 1 / float(m.group(2))
    m = re.match(r'(hop)-([\d.]+)cm$', name)
    if m:
        return 'hop', float(m.group(2))
    m = re.match(r'(turn)-(\d+)dps$', name)
    if m:
        return 'turn', float(m.group(2))
    return name, 1.0


def interp(tb, tq, jb, jq, j):
    return tq + (j - jq) / (jb - jq) * (tb - tq)


def envelopes(report, allocation):
    out = {}
    for row in report['rows']:
        if row['allocation'] != allocation:
            continue
        for j, v in row['joints'].items():
            g = group_of(j)
            e = out.setdefault(row['motion'], {}).setdefault(g, dict(w=0, t=0, rms=0))
            e['w'] = max(e['w'], v['speed_rad_s']['max'])
            e['t'] = max(e['t'], v['torque_Nm']['max'])
            e['rms'] = max(e['rms'], v['rms_torque_Nm'])
        out[row['motion']]['_mass'] = row['robot_mass_kg']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text())
    brick = envelopes(rep, 'st3025-pitch-roll-sts3250')
    qdd = envelopes(rep, 'qdd-damiao-gim')
    groups = list(LOCKED)
    motions = [m['name'] for m in rep['motions']]

    per = {}
    for g in groups:
        rows = []
        jb = J_TRACED[rep['allocations']['st3025-pitch-roll-sts3250'][g]]
        jq = J_TRACED[rep['allocations']['qdd-damiao-gim'][g]]
        for m in motions:
            b, q = brick[m][g], qdd[m][g]
            w = max(b['w'], q['w'])
            t_lock = interp(b['t'], q['t'], jb, jq, BRICK[LOCKED[g]]['J'])
            t_rs = interp(b['t'], q['t'], jb, jq, RS05['J'])
            lk = brick_line(LOCKED[g], w)
            row = dict(motion=m, speed_peak=round(w, 2), torque_peak_locked=round(t_lock, 3), torque_peak_rs05=round(t_rs, 3),
                       rms_locked=round(interp(b['rms'], q['rms'], jb, jq, BRICK[LOCKED[g]]['J']), 3),
                       rms_rs05=round(interp(b['rms'], q['rms'], jb, jq, RS05['J']), 3),
                       use_locked=round(t_lock / lk, 3) if lk > 0 else 99.0)
            for v in RAILS_V:
                ln = rs05_line(v, w)
                row[f'use_rs05_{v:g}V'] = round(t_rs / ln, 3) if ln > 0 else 99.0
            rows.append(row)
        # fastest tempo per family inside each line (use <= 1 at the corner)
        fams = {}
        for r in rows:
            f, t = family_tempo(r['motion'])
            fams.setdefault(f, []).append((t, r))
        fastest = {}
        for f, lst in fams.items():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda x: x[0])
            def best(key):
                ok = [t for t, r in lst if r[key] <= 1.0]
                return max(ok) if ok else None
            fastest[f] = dict(tempos=[t for t, _ in lst], locked=best('use_locked'),
                              **{f'rs05_{v:g}V': best(f'use_rs05_{v:g}V') for v in RAILS_V})
        tape_speed = max(r['speed_peak'] for r in rows)
        per[g] = dict(locked=LOCKED[g], peak_speed_all=tape_speed,
                      worst_locked=sorted(rows, key=lambda r: -r['use_locked'])[:6],
                      motions_over_locked=sum(r['use_locked'] > 1 for r in rows),
                      motions_over_rs05_36V=sum(r['use_rs05_36V'] > 1 for r in rows),
                      motions_over_rs05_22V=sum(r['use_rs05_22.2V'] > 1 for r in rows),
                      tape_rms_over_rated_locked=round(max(r['rms_locked'] for r in rows) / BRICK[LOCKED[g]]['rated'], 2),
                      tape_rms_over_rated_rs05=round(max(r['rms_rs05'] for r in rows) / RS05['rated'], 2),
                      fastest_tempo=fastest, rows=rows)
    out = dict(schema='ape0.rs05-joint-benefit.v1', report=a.report,
               method=__doc__.split('\n\n')[1] + ' ' + __doc__.split('\n\n')[2], rs05=RS05, bricks=BRICK, per_group=per)
    Path(a.out).write_text(json.dumps(out, indent=1))

    # console summary
    print(f"{len(motions)} motions. Corner use > 1 = past the line.")
    print(f"{'group':15s} {'locked':8s} {'peak w':>7s} {'#>line locked':>14s} {'#>RS05 22V':>11s} {'#>RS05 36V':>11s}  worst locked use (motion)")
    for g in groups:
        p = per[g]
        w = p['worst_locked'][0]
        print(f"{g:15s} {p['locked']:8s} {p['peak_speed_all']:7.1f} {p['motions_over_locked']:14d} {p['motions_over_rs05_22V']:11d} {p['motions_over_rs05_36V']:11d}  "
              f"{w['use_locked']:.2f} ({w['motion']})")
    print('\nFastest tempo inside the line, per family (locked -> RS05 22/36/48 V):')
    for g in groups:
        items = []
        for f, v in per[g]['fastest_tempo'].items():
            if v['locked'] != v['rs05_36V']:
                fmt = lambda x: '-' if x is None else f'{x:.3g}'
                items.append(f"{f}: {fmt(v['locked'])} -> {fmt(v['rs05_22.2V'])}/{fmt(v['rs05_36V'])}/{fmt(v['rs05_48V'])} (max {fmt(v['tempos'][-1])})")
        print(f"  {g}: " + ('; '.join(items) if items else 'no family changes'))


if __name__ == '__main__':
    main()
