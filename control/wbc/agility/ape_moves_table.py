"""What ape_moves_needs.py found over all motors, as tables for docs/research/motor-selection.md. Superseded with that document; ape_space.py uses label() and name().

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR           Markdown tables to the terminal; the first time the options to DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --web OUT  data.json of the page

A motor manages a movement at a speed when on every joint of its group (N.TASKS) it has the torque asked for, at the speed asked for, in roughly 99% of frames (see judge), for every ape that does the movement.
Every motor is judged at every movement and every speed from 10 to 130%, none is left out or put first. The options at the end follow fixed rules (options).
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
DOUBTED = ('hiwonder-htd-35h', 'hiwonder-htd-45h')  # not picked as options: 45 kg cm at the current and speed of the 35 kg cm type, price of one AliExpress offer (category-round/catalogue.json, conflicts)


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

    @property
    def turn(self):
        """turn[move] = speeds x joints: how fast the joint turns, rad/s, fastest ape."""
        if not hasattr(self, '_turn'):
            self._turn = {mv: np.array([[max(r['speed'][g] for r in self.d['asks'] if r['move'] == mv and r['k'] == k) for g in GROUPS] for k in KS]) for mv in self.moves}
        return self._turn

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

    def limits(self, m, mv, groups):
        """Fastest share of true speed in %, 0 = not even 10%: (what the motor manages, how far its standstill torque alone would reach, how far its no-load speed alone would reach)."""
        js, a = [GROUPS.index(g) for g in groups], self.need[m][mv]
        top = lambda ok: max((round(100 * k) for k, o in zip(KS, ok) if o), default=0)  # noqa: E731
        return self.fastest(m, mv, groups), top(a[:, js, 1].min(1) >= 1), top((self.turn[mv][:, js] <= self.mot[m]['w0']).all(1))

    def shares(self, groups, k):
        """Shares of all motor and movement cases at share k with enough torque standing still, with enough speed, and managed (both at the same moment)."""
        i, js = KS.index(k), [GROUPS.index(g) for g in groups]
        a = np.array([[(self.need[m][mv][i, js, 1].min() >= 1, (self.turn[mv][i, js] <= self.mot[m]['w0']).all(), self.need[m][mv][i, js, 0].min() >= 1) for mv in self.moves] for m in N.RELEVANT])
        return a.mean((0, 1))

    def able(self, mv, groups, k):
        """How many motors manage the movement at exactly share k."""
        return sum(self.ok(m, mv, groups, k) for m in N.RELEVANT)


def cost(R, s, groups=GROUPS):
    return round(sum(2 * (R.mot[s[g]]['price_usd'] or np.nan) for g in groups))


def grams(R, s, groups=GROUPS):
    return round(sum(2e3 * R.mot[s[g]]['mass_kg'] for g in groups))


RULES = {
    'Most movements': 'most movements managed, added up over all 13 speeds',
    'Cheapest': 'lowest price of those that manage all 19 at 50%',
    'Lightest': 'lowest weight of those that manage all 19 at 50%',
    'All-round': 'best sum of three ranks (price, weight, movements over all speeds) of those that manage all 19 at 50%',
    'Coolest': 'most movements at 50% within the rated torque, then the lowest price',
    'Most reserve': 'most movements at 50% with 30% torque to spare, then the lowest price',
    'At most $100 a motor': 'most movements at 50%, then over all speeds',
    'At most $50 a motor': 'most movements at 50%, then over all speeds',
    'Two kinds of motor': 'one motor for both bender groups, one for both turner groups: lowest price of those that manage all 19 at 50%',
    'One kind of motor': 'the same motor everywhere: most movements at 50% added up over the four groups, then the lowest price',
}


def options(R):
    """name -> {joint: motor}, by RULES, for each group on its own. Only motors with a price."""
    ms = [m for m in N.RELEVANT if R.mot[m]['price_usd'] and m not in DOUBTED]
    usd, kg = (lambda m: R.mot[m]['price_usd']), (lambda m: R.mot[m]['mass_kg'])
    out = {n: {} for n in RULES}
    half = {(m, t): R.count(m, g, .5) for m in ms for t, g in TASKS.items()}
    total = {(m, t): sum(R.counts(m, g)) for m in ms for t, g in TASKS.items()}
    for t, groups in TASKS.items():
        full = [m for m in ms if half[m, t] == len(R.moves)]
        rank = lambda f: {m: sum(f(o) < f(m) for o in full) for m in full}  # noqa: E731
        ranks = rank(usd), rank(kg), rank(lambda m: -total[m, t])
        pick = {'Most movements': max(ms, key=lambda m: (total[m, t], -usd(m))), 'Cheapest': min(full, key=lambda m: (usd(m), kg(m))), 'Lightest': min(full, key=lambda m: (kg(m), usd(m))),
                'All-round': min(full, key=lambda m: (sum(q[m] for q in ranks), usd(m))), 'Coolest': max(ms, key=lambda m: (R.count(m, groups, .5, heat=True), -usd(m))),
                'Most reserve': max(ms, key=lambda m: (R.count(m, groups, .5, reserve=1.3), -usd(m)))}
        for top in (100, 50):
            pick[f'At most ${top} a motor'] = max((m for m in ms if usd(m) <= top), key=lambda m: (half[m, t], total[m, t], -usd(m)))
        for pair in (('loaded_benders', 'light_benders'), ('loaded_turners', 'light_turners')):
            if t in pair:
                pick['Two kinds of motor'] = min((m for m in ms if all(half[m, x] == len(R.moves) for x in pair)), key=usd)
        pick['One kind of motor'] = max(ms, key=lambda m: (sum(half[m, x] for x in TASKS), -usd(m)))
        for n, m in pick.items():
            out[n].update({g: m for g in groups})
    return {n: {g: s[g] for g in GROUPS} for n, s in out.items()}


def servo(m):
    return m in N.survey()[0] or m in ('c047', 'st3215-hs', 'sts3250', 'st3025')


BANDS = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200))


def bands(R):
    """(name, motors by price)"""
    ms = sorted(N.RELEVANT, key=lambda m: (R.mot[m]['price_usd'] or 1e3, R.mot[m]['mass_kg'], m))
    return [(f'${a} to {b}' if a else f'Up to ${b}', [m for m in ms if R.mot[m]['price_usd'] and a < R.mot[m]['price_usd'] <= b]) for a, b in BANDS] + [('No price found', [m for m in ms if not R.mot[m]['price_usd']])]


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


def name(t):
    return t.replace('_', ' ')


def kinds(R):
    return (('bus servos', [m for m in N.RELEVANT if servo(m)]), ('gear motors', [m for m in N.RELEVANT if not servo(m)]), ('all', list(N.RELEVANT)))


def population(R):
    q = lambda ms, f: '{:.3g} / {:.3g} / {:.3g}'.format(*np.percentile([f(R.mot[m]) for m in ms], (0, 50, 100)))  # noqa: E731
    return ['', 'motors', 'with a price', 'price, $', 'weight, g', 'torque standing still, N m', 'speed without load, rad/s', 'most power, W'], [
        [n, len(ms), sum(bool(R.mot[m]['price_usd']) for m in ms), q([m for m in ms if R.mot[m]['price_usd']], lambda x: x['price_usd']), q(ms, lambda x: 1e3 * x['mass_kg']), q(ms, lambda x: x['peak']), q(ms, lambda x: x['w0']), q(ms, lambda x: x['peak'] * x['w0'] / 4)] for n, ms in kinds(R)]


def asked(R):
    rows = []
    for t, groups in TASKS.items():
        for k in (.1, .5, 1.):
            c = {}
            for r in R.d['asks']:
                if r['k'] == k:
                    for g in groups:
                        a, o = np.array(r['curves'][g]), c.setdefault(r['move'], [0, 0, 0])
                        c[r['move']] = [max(o[0], a[0, 1]), max(o[1], a[-1, 0]), max(o[2], (a[:, 0] * a[:, 1]).max())]
            rows.append([name(t), f'{100 * k:.0f}%', *(f'{np.median(x):.1f} / {x.max():.1f}' for x in np.array(list(c.values())).T)])
    return ['joint group', 'movement speed', 'torque, N m', 'joint speed, rad/s', 'power, W'], rows


def show(R):
    pct = [f'{100 * k:.0f}%' for k in KS]
    print('\n## the motors')
    table(*population(R))
    print('\n## asked')
    table(*asked(R))
    print('\n## outcome')
    table(['joint group', 'speed', 'enough torque', 'enough speed', 'managed: both at once', 'motors that manage all 19', 'median motor manages'], [[name(t), f'{100 * k:.0f}%', *(f'{100 * v:.0f}%' for v in R.shares(groups, k)), sum(R.count(m, groups, k) == len(R.moves) for m in N.RELEVANT),
          f'{np.median([R.count(m, groups, k) for m in N.RELEVANT]):.0f} of 19'] for t, groups in TASKS.items() for k in (.1, .3, .5, .7, 1., 1.3)])
    print('\n## by kind and price')
    parts = [*kinds(R)[:2], *bands(R)]
    table(['motors', 'number', *map(name, TASKS)], [[n, len(ms), *('{:.0f} / {:.0f} / {:.0f}'.format(*np.percentile([R.count(m, groups, .5) for m in ms], (0, 50, 100))) for groups in TASKS.values())] for n, ms in parts])
    print('\n## single joints')
    table(['joint', 'motors that manage all 19 at 50%', 'median motor manages'], [[name(g), sum(R.count(m, (g,), .5) == len(R.moves) for m in N.RELEVANT), f'{np.median([R.count(m, (g,), .5) for m in N.RELEVANT]):.0f} of 19'] for g in [x for gs in TASKS.values() for x in gs]])
    for t, groups in TASKS.items():
        print(f'\n## able: {name(t)}')
        table(['movement', *pct], [[name(mv), *(R.able(mv, groups, k) for k in KS)] for mv in R.moves])
    for n, ms in bands(R):
        print(f'\n## matrix: {n}')
        table(['movement', 'joint group', *(label(m) for m in ms)], [['', 'price', *(price(R, m) for m in ms)]] + [[f'**{name(mv)}**' if i == 0 else '', name(t), *('**{}** T{} S{}'.format(*R.limits(m, mv, groups)) for m in ms)] for mv in R.moves for i, (t, groups) in enumerate(TASKS.items())])
    print('\n## every motor')
    few = (.1, .5, 1., 1.3)
    table(['motor', 'kind', 'weight', 'price', 'torque', 'speed', 'supply', *map(name, TASKS)], [[figures(R, m)[0], 'servo' if servo(m) else 'gear motor', *figures(R, m)[1:]] + [' / '.join(str(R.count(m, groups, k)) for k in few) for groups in TASKS.values()] for _, ms in bands(R) for m in ms])
    print('\n## joints that need the same motors, at 50%')
    order = [*BEND, *(g for g in GROUPS if g not in BEND)]
    P = together(R, .5)
    table(['', *(g.replace('_', ' ') for g in order)], [[g.replace('_', ' ')] + [f'{P[GROUPS.index(g), GROUPS.index(o)]:.2f}' for o in order] for g in order])
    print('\n## held')
    table(['movement', *pct], [[mv.replace('_', ' ')] + [f'{100 * v:.0f}' for v in R.held[mv]] for mv in R.moves])
    print('\n## left out')
    for i, w in N.survey()[1].items():
        print(f'- {i}: {w}')


def body(R, S, chosen):
    """One record per option: what it costs, weighs and manages with every motor's own weight in its place."""
    out = []
    for n, s in chosen.items():
        c = lambda k, **kw: S.count(n, GROUPS, k, **kw)  # noqa: E731
        out.append(dict(name=n, rule=RULES.get(n, "the robot's present motors"), motors=[' + '.join(sorted({label(s[g]) for g in groups})) for groups in TASKS.values()], usd=cost(R, s), kg=round(next(r['kg'] for r in S.d['sweep'] if r['part'] == n), 1),
                        mm=max(N.RELEVANT[m] for m in s.values()), volts=sorted({R.mot[m]['volts'] for m in s.values()}), at=[c(k) for k in KS], heat=c(.5, heat=True), spare=c(.5, reserve=1.3), held=c(1., col=3)))
    return out


def web(R, S, chosen, out):
    out.mkdir(parents=True, exist_ok=True)
    data = dict(groups=[dict(name=name(t), joints=list(map(name, g))) for t, g in TASKS.items()], moves=[name(mv) for mv in R.moves],
                motors=[dict(label=label(m), g=round(1e3 * R.mot[m]['mass_kg']), usd=R.mot[m]['price_usd'], nm=round(R.mot[m]['peak'], 1), w0=round(R.mot[m]['w0'], 1), servo=servo(m), n50=[R.count(m, g, .5) for g in TASKS.values()], n100=[R.count(m, g, 1.) for g in TASKS.values()],
                             cells=[[R.limits(m, mv, g) for g in TASKS.values()] for mv in R.moves]) for _, ms in bands(R) for m in ms],
                able=[[[R.able(mv, g, k) for k in KS] for mv in R.moves] for g in TASKS.values()], shares=[[[round(100 * float(v)) for v in R.shares(g, k)] for k in KS] for g in TASKS.values()], options=body(R, S, chosen), population=population(R), asked=asked(R))
    (out / 'data.json').write_text(json.dumps(data, separators=(',', ':')) + '\n')


def show_sets(R, S, chosen):
    B = body(R, S, chosen)
    print('\n## options')
    table(['option', *map(name, TASKS), 'price', 'body', 'widest motor', 'supplies'], [[b['name'], *b['motors'], f"${b['usd']:,}", f"{b['kg']:.1f} kg", f"{b['mm']:g} mm", ', '.join(f'{v:g}' for v in b['volts']) + ' V'] for b in B])
    print('\n## options managed')
    table(['option', *(f'{100 * k:.0f}%' for k in KS), '50% within rated torque', '50% with 30% to spare', '100% without the moments the body would tip'], [[b['name'], *b['at'], b['heat'], b['spare'], b['held']] for b in B])
    print('\n## rules')
    for b in B:
        print(f"- {b['name']}: {b['rule']}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('dir', type=Path)
    ap.add_argument('--web', type=Path, metavar='OUT')
    a = ap.parse_args()
    R = Report(a.dir)
    done = a.dir / 'moves-sets.json'
    if not a.web and not done.exists():
        show(R)
        (a.dir / 'sets.json').write_text(json.dumps(options(R), indent=1) + '\n')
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
