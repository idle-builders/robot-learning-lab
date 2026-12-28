"""What ape_moves_needs.py found, as tables for docs/research/motor-selection.md, as sets to check with their full weight, and as data for the interactive page (motor-explorer/).

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR           Markdown tables to the terminal, cheapest sets to DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --web OUT  data files of the page

A motor manages a movement at a speed when on every joint of that half of the body it has the torque asked for, at the speed asked for, in roughly 99% of frames (see judge), for every ape that does the movement.
Every movement is judged at every speed from 10 to 130%. How many frames the ground or the branch cannot hold the body in is shown beside it, it takes nothing out.
"""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import ape_moves_needs as N
from ape_moves_needs import HALVES, LOWER, TODAY, UPPER

KS = [round(k / 10, 1) for k in range(1, 14)]
GROUPS = LOWER + UPPER
BEND = ('hip_pitch', 'knee', 'shoulder_pitch', 'ankle_pitch', 'elbow')  # the joints that fold a limb; the others turn or tilt it
SHORT = {'c047': 'ST3215', 'st3215-hs': 'ST3215-HS', 'sts3250': 'STS3250', 'st3025': 'ST3025', 'edulite-05-48v': 'EduLite 05', 'gim4305-10-24v': 'GIM4305-10', 'RobStride RS05 (48 V)': 'RS05', 'makiina-38': 'Makiina 38:1',
         'feetech-st3025-c001': 'ST3025BL (fast)', 'cybergear': 'CyberGear', 'axion-r1': 'Axion R1'}
SLACK = 1.1
DOUBTED = ('hiwonder-htd-35h', 'hiwonder-htd-45h')  # not picked for sets: 45 kg cm at the current and speed of the 35 kg cm type, price of one AliExpress offer (category-round/catalogue.json, conflicts)


def label(m):
    if m in SHORT:
        return SHORT[m]
    for a in ('RobStride ', 'feetech-', 'waveshare-', 'hiwonder-', 'fashionstar-', 'ocservo-', 'robotis-', 'kondo-', 'lynxmotion-', '-c001', '-ics'):
        m = m.replace(a, '')
    return m.upper()


class Report:
    """need[motor][move] = array speeds x joint groups x (torque margin, margin without the loss of torque with speed, heat, margin over balanced frames only), worst ape."""
    def __init__(self, d, file='moves-needs.json'):
        self.d = json.loads((d / file).read_text())
        now = N.motors()
        self.mot = {m: dict(v, price_usd=now[m]['price_usd'] if m in now else v['price_usd']) for m, v in self.d['motors'].items()}
        self.moves = sorted({r['move'] for r in self.d['sweep']}, key=lambda m: (m != 'knuckle_walk', m))
        self.need = {}
        for r in self.d['sweep']:
            a = self.need.setdefault(r['motor'] or r['half'], {}).setdefault(r['move'], np.stack([np.full((13, 10), 99.), np.full((13, 10), 99.), np.zeros((13, 10)), np.full((13, 10), 99.)], -1))
            i = KS.index(r['k'])
            for g, (m, s, h, b) in r['joints'].items():
                j = GROUPS.index(g)
                a[i, j] = min(a[i, j, 0], m), min(a[i, j, 1], s), max(a[i, j, 2], h), min(a[i, j, 3], m if b is None else b)
        self.held = {mv: [min(r['explained'] for r in self.d['asks'] if r['move'] == mv and r['k'] == k) for k in KS] for mv in self.moves}

    @lru_cache(None)
    def fastest(self, m, mv, groups, heat=False, reserve=1., col=0):
        """Largest share of true speed the motor manages, in %; 0 = none."""
        a = self.need[m][mv][:, [GROUPS.index(g) for g in groups]]
        ok = a[..., col].min(1) >= reserve
        if heat:
            ok &= a[..., 2].max(1) <= 1
        return max((round(100 * k) for k, o in zip(KS, ok) if o), default=0)

    def count(self, m, half, k, **kw):
        g = HALVES.get(half, half)
        return sum(self.fastest(m, mv, g, **kw) >= round(100 * k) for mv in self.moves)

    def counts(self, m, half, **kw):
        return [self.count(m, half, k, **kw) for k in KS]

    def size(self, m):
        return self.mot[m]['mass_kg'], self.mot[m]['price_usd'] or 1e3

    def best(self, half, heat=False):
        """Motors no other one beats: at least as many movements at every speed for at most SLACK x weight and price."""
        ms = [m for m in N.RELEVANT if m in self.need]
        n = {m: self.counts(m, half, heat=heat) for m in ms}
        out = []
        for m in ms:
            kg, usd = self.size(m)
            if self.mot[m]['price_usd'] and not any(o != m and self.size(o)[0] <= SLACK * kg and self.size(o)[1] <= SLACK * usd and all(x >= y for x, y in zip(n[o], n[m]))
                                                     and (n[o] != n[m] or np.prod(self.size(o)) < kg * usd) for o in ms):
                out.append(m)
        return sorted(out, key=lambda m: self.mot[m]['price_usd'])

    def why(self, m, mv, half, k):
        """(joint that stops it, what it lacks)."""
        a = self.need[m][mv][KS.index(k)]
        j = min((GROUPS.index(g) for g in HALVES[half]), key=lambda j: a[j, 0])
        return GROUPS[j], 'speed' if a[j, 1] >= 1 else 'torque', a[j, 0]


def cost(R, s, groups=GROUPS):
    return round(sum(2 * (R.mot[s[g]]['price_usd'] or np.nan) for g in groups))


def grams(R, s, groups=GROUPS):
    return round(sum(2e3 * R.mot[s[g]]['mass_kg'] for g in groups))


def cheapest(R, k, skip=(), kinds=2, spare=1.):
    """Per half the cheapest choice of at most `kinds` motors that manages every movement but `skip` at share k.
    spare: times the torque needed, for the weight of the stronger motors on the other joints, which this choice does not see."""
    out = {}
    for half, groups in HALVES.items():
        ms = [m for m in N.RELEVANT if m not in DOUBTED and R.mot[m]['price_usd'] and N.RELEVANT[m] <= 60]
        good = {m: frozenset(g for g in groups if all(R.fastest(m, mv, (g,), reserve=spare) >= round(100 * k) for mv in R.moves if mv not in skip)) for m in ms}
        # of motors that cover the same joints only the cheapest can win
        ms = [m for m in ms if good[m] and not any(good[o] >= good[m] and (R.mot[o]['price_usd'], o) < (R.mot[m]['price_usd'], m) for o in ms)]
        best = None
        for n in range(1, kinds + 1):
            for c in itertools.combinations(ms, n):
                s = {g: min((m for m in c if g in good[m]), key=lambda m: R.mot[m]['price_usd'], default=None) for g in groups}
                if all(s.values()) and (best is None or cost(R, s, groups) < cost(R, best, groups)):
                    best = s
        out.update(best or {g: None for g in groups})
    return out


HOLDS = ('arm_hang', 'swing_along', 'climb', 'climb_down')
FAST = ('gallop', 'upright_walk', 'carry_walk', 'squat_jump', 'chest_beat')


def sets(R):
    out = {}
    for name, k, skip in (('everything at 50%', .5, ()), ('all but gallop and jump at 80%', .8, ('gallop', 'squat_jump')), ('calm on the ground at 50%', .5, HOLDS + FAST), ('calm on the ground at 100%', 1., HOLDS + FAST)):
        for spare in (1.3, 1.):
            s = cheapest(R, k, skip, 3, spare)
            if all(s.values()):
                out[f'Cheapest for {name}'] = s
                print(name, 'with', spare, 'times the torque')
                break
        else:
            print('no set:', name, s)
    edu, rs, mak, sts, st, hs = 'edulite-05-48v', 'RobStride RS00', 'makiina-38', 'sts3250', 'c047', 'st3215-hs'
    twist = lambda big, small, arms, turn: dict(hip_yaw=small, hip_pitch=big, hip_roll=small, knee=big, ankle_pitch=big, ankle_roll=small, shoulder_pitch=arms, shoulder_roll=turn, shoulder_yaw=turn, elbow=arms)  # noqa: E731
    out['EduLite 05 everywhere'] = {g: edu for g in GROUPS}
    out['RS00 everywhere'] = {g: rs for g in GROUPS}
    out['EduLite 05 on pitch joints, knee and elbow, ST3215 on the rest'] = twist(edu, st, edu, st)
    out['EduLite 05 on pitch joints, knee and elbow, STS3250 on the rest'] = twist(edu, sts, edu, sts)
    out['EduLite 05 on pitch joints, knee and elbow, Makiina shoulder roll, STS3250 on the rest'] = dict(twist(edu, sts, edu, sts), shoulder_roll=mak)
    out['RS00 leg pitch joints and knee, EduLite 05 shoulder pitch and elbow, STS3250 on the rest'] = twist(rs, sts, edu, sts)
    out['Bus servos only: ST3215-HS and STS3250'] = twist(sts, st, hs, st)
    # joint groups by task (motor-selection.md, "Which joints belong together"): benders and turners, each split by load
    two = {g: rs if g in BEND else mak for g in GROUPS}
    out['2 groups: RS00 benders, Makiina turners'] = two
    out['2 groups: GIM4315-8 benders, Makiina turners'] = {g: 'gim4315-8' if g in BEND else mak for g in GROUPS}
    out['3 groups: RS00 benders, Makiina loaded turners, HX8-U45H-M light turners'] = dict(two, hip_roll='fashionstar-hx8-u45h-m', ankle_roll='fashionstar-hx8-u45h-m')
    out['4 groups: RS00 loaded benders, EduLite 05 light benders, Makiina loaded turners, HX8-U45H-M light turners'] = dict(two, hip_roll='fashionstar-hx8-u45h-m', ankle_roll='fashionstar-hx8-u45h-m', ankle_pitch=edu, elbow=edu)
    out['By body half: RS00 legs, EduLite 05 arms'] = {g: rs if g in LOWER else edu for g in GROUPS}
    return out


def together(R, k):
    """Of all motor and movement cases in which one of two joints fails at share k, the share in which both fail: 1 = the two joints need the same motors."""
    bad = np.array([[R.need[m][mv][KS.index(k), :, 0] < 1 for mv in R.moves] for m in N.RELEVANT]).reshape(-1, len(GROUPS))
    return np.array([[(a & b).sum() / max((a | b).sum(), 1) for b in bad.T] for a in bad.T])


def table(head, rows):
    print('\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for r in rows:
        print('| ' + ' | '.join(str(c) for c in r) + ' |')


def price(R, m):
    return f"${R.mot[m]['price_usd']:.0f}" if R.mot[m]['price_usd'] else 'none found'


def figures(R, m):
    q = R.mot[m]
    return [label(m), f"{1e3 * q['mass_kg']:.0f} g", price(R, m), f"{q['peak']:.1f} N m", f"{q['w0']:.0f} rad/s", f"{q['volts']:g} V"]


def show(R):
    pct = [f'{100 * k:.0f}%' for k in KS]
    for half in HALVES:
        best = R.best(half)
        print(f'\n## {half}: motors nobody beats at their weight and price')
        table(['motor', 'weight', 'price', 'torque', 'speed', 'supply', *pct], [figures(R, m) + R.counts(m, half) for m in best])
        print(f'\n## {half}: fastest speed per movement')
        table(['movement', *map(label, best)], [[mv.replace('_', ' ')] + [R.fastest(m, mv, HALVES[half]) or 'no' for m in best] for mv in R.moves])
        print(f'\n## {half}: every motor')
        table(['motor', 'weight', 'price', 'torque', 'speed', 'supply', *pct, 'at 100% stopped by'], [figures(R, m) + R.counts(m, half) + [stops(R, m, half)] for m in sorted(N.RELEVANT, key=lambda m: (-sum(R.counts(m, half)), R.size(m)))])
    print('\n## joints that need the same motors, at 50%')
    order = [*BEND, *(g for g in GROUPS if g not in BEND)]
    P = together(R, .5)
    table(['', *(g.replace('_', ' ') for g in order)], [[g.replace('_', ' ')] + [f'{P[GROUPS.index(g), GROUPS.index(o)]:.2f}' for o in order] for g in order])
    print('\n## held')
    table(['movement', *pct], [[mv.replace('_', ' ')] + [f'{100 * v:.0f}' for v in R.held[mv]] for mv in R.moves])
    print('\n## left out')
    for i, w in N.survey()[1].items():
        print(f'- {i}: {w}')


def stops(R, m, half, k=1.):
    n = {}
    for mv in R.moves:
        if R.fastest(m, mv, HALVES[half]) < round(100 * k):
            g, what, _ = R.why(m, mv, half, k)
            n[g.replace('_', ' '), what] = n.get((g.replace('_', ' '), what), 0) + 1
    return ', '.join(f'{g} {w} {c}' for (g, w), c in sorted(n.items(), key=lambda t: -t[1])[:3])


def web(R, S, chosen, out):
    """motors.json, margins.json (per motor and movement: speeds x joints, torque margin and heat in %), asks.json (what each joint asks for), sets.json; one record per line."""
    out.mkdir(parents=True, exist_ok=True)
    lines = lambda rows: '[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n]\n'  # noqa: E731
    fast = {h: R.best(h) for h in HALVES}
    (out / 'motors.json').write_text(lines([dict(id=m, name=R.mot[m]['name'], label=label(m), g=round(1e3 * R.mot[m]['mass_kg']), usd=R.mot[m]['price_usd'], nm=round(R.mot[m]['peak'], 2), rated=round(R.mot[m]['rated'], 2), w0=round(R.mot[m]['w0'], 1),
                                                 volts=R.mot[m]['volts'], mm=N.RELEVANT[m], drive=m not in N.survey()[0] and m not in ('c047', 'st3215-hs', 'sts3250', 'st3025'), best=[h for h in HALVES if m in fast[h]]) for m in N.RELEVANT]))
    pack = lambda x, cap: [[int(min(cap, np.floor(100 * v + 1e-6))) for v in row] for row in x]  # noqa: E731
    up = lambda x, cap: [[int(min(cap, np.ceil(100 * v - 1e-6))) for v in row] for row in x]  # noqa: E731
    def margins(m, mv, a):
        return [m, mv, pack(a[..., 0], 999), [''.join('s' if s >= 1 else 't' for s in row) for row in a[..., 1]], up(a[..., 2], 999), pack(a[..., 3], 999)]

    (out / 'margins.json').write_text(lines([margins(m, mv, R.need[m][mv]) for m in N.RELEVANT for mv in R.moves]))
    asks = []
    for mv in R.moves:
        for k in KS:
            rs = [r for r in R.d['asks'] if r['move'] == mv and r['k'] == k]
            asks.append([mv, k, {g: [r['curves'][g] for r in rs] for g in GROUPS}])
    (out / 'asks.json').write_text(lines(asks))
    (out / 'moves.json').write_text(lines([dict(id=mv, name=mv.replace('_', ' '), apes=sorted({r['ape'] for r in R.d['asks'] if r['move'] == mv}), held=[round(100 * v) for v in R.held[mv]]) for mv in R.moves]))
    if S:
        (out / 'sets.json').write_text(lines([dict(name=n, motors=s, usd=cost(R, s), kg=round(next(r['kg'] for r in S.d['sweep'] if r['half'] == n), 1), margins=[margins(n, mv, S.need[n][mv]) for mv in R.moves]) for n, s in chosen.items()]))


def show_sets(R, S, chosen):
    rows = []
    for n, s in chosen.items():
        kg = next(r['kg'] for r in S.d['sweep'] if r['half'] == n)
        rows.append([n, f'{kg:.1f} kg', f'${cost(R, s, LOWER)} + {cost(R, s, UPPER)}', *(' / '.join(str(S.count(n, h, k)) for k in (.3, .5, .8, 1., 1.3)) for h in (*HALVES, GROUPS))])
    table(['set', 'body', 'legs + arms', 'legs 30/50/80/100/130%', 'arms', 'legs and arms'], rows)
    for n, s in chosen.items():
        print(f'- {n}: ' + ', '.join(f"{g.replace('_', ' ')} {label(m)}" for g, m in s.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('dir', type=Path)
    ap.add_argument('--web', type=Path, metavar='OUT')
    a = ap.parse_args()
    R = Report(a.dir)
    done = a.dir / 'moves-sets.json'
    if not a.web and not done.exists():
        show(R)
        (a.dir / 'sets.json').write_text(json.dumps(sets(R), indent=1) + '\n')
        return
    chosen = dict(today=TODAY, **json.loads((a.dir / 'sets.json').read_text()))
    S = Report(a.dir, 'moves-sets.json')
    if a.web:
        web(R, S, chosen, a.web)
    else:
        show(R)
        show_sets(R, S, chosen)


if __name__ == '__main__':
    main()
