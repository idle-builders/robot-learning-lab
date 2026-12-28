"""What ape_moves_needs.py found, as tables for docs/research/motor-selection.md, as sets to check with their full weight, and as data for the interactive page (motor-explorer/).

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR           Markdown tables to the terminal, cheapest sets to DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --web OUT  data files of the page

A motor manages a movement at a speed when on every joint of its group (N.TASKS) it has the torque asked for, at the speed asked for, in roughly 99% of frames (see judge), for every ape that does the movement.
Every movement is judged at every speed from 10 to 130%. How many frames the ground or the branch cannot hold the body in is shown beside it, it takes nothing out.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import ape_moves_needs as N
from ape_moves_needs import LOWER, TASKS, TODAY, UPPER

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
            a = self.need.setdefault(r['motor'] or r['part'], {}).setdefault(r['move'], np.stack([np.full((13, 10), 99.), np.full((13, 10), 99.), np.zeros((13, 10)), np.full((13, 10), 99.)], -1))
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

    def ok(self, m, mv, groups, k, reserve=1., col=0, heat=False):
        """Managed at exactly share k?"""
        a = self.need[m][mv][KS.index(k)][[GROUPS.index(g) for g in groups]]
        return bool(a[:, col].min() >= reserve and (not heat or a[:, 2].max() <= 1))

    def count(self, m, groups, k, **kw):
        return sum(self.ok(m, mv, groups, k, **kw) for mv in self.moves)

    def counts(self, m, groups, **kw):
        return [self.count(m, groups, k, **kw) for k in KS]

    def size(self, m):
        return self.mot[m]['mass_kg'], self.mot[m]['price_usd'] or 1e3

    def steps(self, groups, k):
        """The cheapest motor for every number of movements at share k: each one manages more than all cheaper ones."""
        out, top = [], 0
        for m in sorted((m for m in N.RELEVANT if self.mot[m]['price_usd'] and m not in DOUBTED), key=lambda m: (self.mot[m]['price_usd'], -self.count(m, groups, k))):
            n = self.count(m, groups, k)
            if n > top:
                top = n
                out.append(m)
        return out

    def why(self, m, mv, groups, k):
        """(joint that stops it, what it lacks)."""
        a = self.need[m][mv][KS.index(k)]
        j = min((GROUPS.index(g) for g in groups), key=lambda j: a[j, 0])
        return GROUPS[j], 'speed' if a[j, 1] >= 1 else 'torque', a[j, 0]


def cost(R, s, groups=GROUPS):
    return round(sum(2 * (R.mot[s[g]]['price_usd'] or np.nan) for g in groups))


def grams(R, s, groups=GROUPS):
    return round(sum(2e3 * R.mot[s[g]]['mass_kg'] for g in groups))


def cheapest(R, k, skip=(), spare=1.):
    """The cheapest motor for each joint group that manages every movement but `skip` at share k. spare: times the torque needed, because the other groups' motors may weigh more than N.REST."""
    out = {}
    for groups in TASKS.values():
        ms = [m for m in N.RELEVANT if m not in DOUBTED and R.mot[m]['price_usd'] and N.RELEVANT[m] <= 60 and all(R.ok(m, mv, groups, k, spare) for mv in R.moves if mv not in skip)]
        out.update({g: min(ms, key=lambda m: (R.mot[m]['price_usd'], R.mot[m]['mass_kg']), default=None) for g in groups})
    return {g: out[g] for g in GROUPS}


HOLDS = ('arm_hang', 'swing_along', 'climb', 'climb_down')
FAST = ('gallop', 'upright_walk', 'carry_walk', 'squat_jump', 'chest_beat')


def sets(R):
    out = {}
    for name, k, skip in (('everything at 50%', .5, ()), ('all but gallop and jump at 80%', .8, ('gallop', 'squat_jump')), ('calm on the ground at 50%', .5, HOLDS + FAST), ('calm on the ground at 100%', 1., HOLDS + FAST)):
        for spare in (1.3, 1.):
            s = cheapest(R, k, skip, spare)
            if all(s.values()):
                out[f'Cheapest for {name}'] = s
                print(name, 'with', spare, 'times the torque')
                break
        else:
            print('no set:', name, s)
    edu, rs, mak, sts, st, hs, hx = 'edulite-05-48v', 'RobStride RS00', 'makiina-38', 'sts3250', 'c047', 'st3215-hs', 'fashionstar-hx8-u45h-m'
    out['EduLite 05 everywhere'] = {g: edu for g in GROUPS}
    out['RS00 everywhere'] = {g: rs for g in GROUPS}
    # joint groups by task (motor-selection.md, "Which joints belong together"): benders and turners, each split by load
    two = {g: rs if g in BEND else mak for g in GROUPS}
    out['2 groups: RS00 benders, Makiina turners'] = two
    out['2 groups: GIM4315-8 benders, Makiina turners'] = {g: 'gim4315-8' if g in BEND else mak for g in GROUPS}
    out['3 groups: RS00 benders, Makiina loaded turners, HX8-U45H-M light turners'] = dict(two, hip_roll=hx, ankle_roll=hx)
    four = dict(two, hip_roll=hx, ankle_roll=hx, ankle_pitch=edu, elbow=edu)
    out['4 groups: RS00 loaded benders, EduLite 05 light benders, Makiina loaded turners, HX8-U45H-M light turners'] = four
    out['4 groups, STS3250 at the light turners'] = dict(four, hip_roll=sts, ankle_roll=sts)
    out['4 groups, ST3215 at the light turners'] = dict(four, hip_roll=st, ankle_roll=st)
    out['4 groups, STS3250 at all turners'] = {g: m if g in BEND else sts for g, m in four.items()}
    out['By body half: RS00 legs, EduLite 05 arms'] = {g: rs if g in LOWER else edu for g in GROUPS}
    out['Bus servos only: ST3215-HS light benders, STS3250 loaded joints, ST3215 light turners'] = dict(four, **{g: sts for g in (*TASKS['loaded_benders'], *TASKS['loaded_turners'])}, ankle_pitch=hs, elbow=hs, hip_roll=st, ankle_roll=st)
    names = list(out)
    return {n: out[n] for i, n in enumerate(names) if out[n] not in [out[o] for o in names[i + 1:]]}  # of equal ones the last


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


KNOWN = ('c047', 'sts3250', 'st3025', 'edulite-05-48v', 'makiina-38', 'RobStride RS00', 'gim4315-8')  # today's motors and those of the sets


def columns(R):
    """Motors of the matrix in the report: KNOWN and, for each group, the cheapest ones step by step at half and at full speed."""
    return sorted({*KNOWN, *(m for groups in TASKS.values() for k in (.5, 1.) for m in R.steps(groups, k))}, key=lambda m: (R.mot[m]['price_usd'], m))


def name(t):
    return t.replace('_', ' ')


def show(R):
    pct = [f'{100 * k:.0f}%' for k in KS]
    ms = columns(R)
    for t, groups in TASKS.items():
        print(f'\n## {name(t)}: movements managed at exactly that speed')
        table(['motor', 'weight', 'price', 'torque', 'speed', *pct], [figures(R, m)[:5] + R.counts(m, groups) for m in ms])
    print('\n## fastest speed per movement and joint group')
    table(['movement', 'joint group', *(f'{label(m)} {price(R, m)}' for m in ms)],
          [[f"**{name(mv)}**" if i == 0 else '', name(t), *(f'{f}%' if (f := R.fastest(m, mv, groups)) else 'no' for m in ms)] for mv in R.moves for i, (t, groups) in enumerate(TASKS.items())])
    print('\n## every motor')
    few = (.1, .5, 1., 1.3)
    table(['motor', 'weight', 'price', 'torque', 'speed', 'supply', *map(name, TASKS)], [figures(R, m) + [' / '.join(str(R.count(m, groups, k)) for k in few) for groups in TASKS.values()]
          for m in sorted(N.RELEVANT, key=lambda m: (-sum(R.count(m, groups, k) for groups in TASKS.values() for k in few), R.size(m)))])
    print('\n## joints that need the same motors, at 50%')
    order = [*BEND, *(g for g in GROUPS if g not in BEND)]
    P = together(R, .5)
    table(['', *(g.replace('_', ' ') for g in order)], [[g.replace('_', ' ')] + [f'{P[GROUPS.index(g), GROUPS.index(o)]:.2f}' for o in order] for g in order])
    print('\n## held')
    table(['movement', *pct], [[mv.replace('_', ' ')] + [f'{100 * v:.0f}' for v in R.held[mv]] for mv in R.moves])
    print('\n## left out')
    for i, w in N.survey()[1].items():
        print(f'- {i}: {w}')


def web(R, S, chosen, out):
    """motors.json, margins.json (per motor and movement: speeds x joints, torque margin and heat in %), asks.json (what each joint asks for), sets.json; one record per line."""
    out.mkdir(parents=True, exist_ok=True)
    lines = lambda rows: '[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n]\n'  # noqa: E731
    (out / 'motors.json').write_text(lines([dict(id=m, name=R.mot[m]['name'], label=label(m), g=round(1e3 * R.mot[m]['mass_kg']), usd=R.mot[m]['price_usd'], nm=round(R.mot[m]['peak'], 2), rated=round(R.mot[m]['rated'], 2), w0=round(R.mot[m]['w0'], 1),
                                                 volts=R.mot[m]['volts'], mm=N.RELEVANT[m], drive=m not in N.survey()[0] and m not in ('c047', 'st3215-hs', 'sts3250', 'st3025')) for m in N.RELEVANT]))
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
    (out / 'groups.json').write_text(lines([dict(id=t, name=name(t), joints=g) for t, g in TASKS.items()]))
    if S:
        (out / 'sets.json').write_text(lines([dict(name=n, motors=s, usd=cost(R, s), kg=round(next(r['kg'] for r in S.d['sweep'] if r['part'] == n), 1), margins=[margins(n, mv, S.need[n][mv]) for mv in R.moves]) for n, s in chosen.items()]))


def show_sets(R, S, chosen):
    rows = []
    for n, s in chosen.items():
        kg = next(r['kg'] for r in S.d['sweep'] if r['part'] == n)
        rows.append([n, f'${cost(R, s)}', f'{kg:.1f} kg', *(S.count(n, GROUPS, k) for k in (.1, .3, .5, .7, 1.)), *(S.count(n, GROUPS, .5, reserve=x) for x in (1.1, 1.2)), S.count(n, GROUPS, .5, heat=True), S.count(n, GROUPS, 1., col=3)])
    table(['set', 'price', 'body', '10%', '30%', '50%', '70%', '100%', '50%, 10% torque to spare', '50%, 20% to spare', '50% within rated torque', '100% without the moments the body would tip'], rows)
    for n, s in chosen.items():
        print(f'- {n}: ' + '; '.join(f"{name(t)} {', '.join(sorted({label(s[g]) for g in groups}))}" for t, groups in TASKS.items()))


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
