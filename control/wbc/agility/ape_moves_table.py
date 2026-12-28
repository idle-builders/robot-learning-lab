"""Tables and picture from ape_moves_needs.py: movement by motor, share of true speed, lower and upper body.

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR            pick the cheapest sets -> DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --draw PNG  Markdown tables to the terminal, picture to PNG

A step of the speed sweep is judged only when at least JUDGED of its frames can be explained by the floor, pole or branch. A motor that manages the fastest step
that can be judged gets a '+' where that is below the fastest one swept (130%). A motor of the picture and of the sets is SUITABLE: price known and at most 170 USD, at most 420 g.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ape_moves_needs import COVER, HALVES, LOWER, TODAY, UPPER

JUDGED = 2 / 3
MEASURED = ('knuckle_walk', 'upright_walk', 'climb', 'squat_jump', 'chest_beat')  # moves.MOVES 'timing': timing from published numbers
SHORT = {'c047': 'ST3215-C047', 'sts3250': 'STS3250', 'st3025': 'ST3025', 'st3215-hs': 'ST3215-HS', 'rsbl85-12': 'RSBL85-12', 'ak45-10': 'AK45-10', 'ak60-6': 'AK60-6', 'ake40-6': 'AKE40-6*',
         'edulite-05': 'EduLite 05 (24 V)', 'edulite-05-48v': 'EduLite 05 (48 V)', 'gim3505-8': 'GIM3505-8', 'gim4305-10': 'GIM4305 (36 V)', 'gim4305-10-24v': 'GIM4305-10', 'dm-j3507': 'DM-J3507', 'dm-j4310': 'DM-J4310', 'rs05': 'RS05 (36 V)', 'ak40-10': 'AK40-10'}


SAME = ('gim4305-10', 'RobStride RS05 (48 V)')  # rows of the motor list with the same result at a higher voltage: left out of tables and picture


SUITABLE = dict(price_usd=170., mass_kg=.42)
SPEEDS = (.6, .8, 1., 1.3)  # of the counts in the picture; the animations' own pace is .51-.56


def suitable(m):
    return m['price_usd'] is not None and all(m[k] <= v for k, v in SUITABLE.items())


def label(mid):
    return SHORT.get(mid, mid.replace('RobStride ', ''))


def reach(rows, groups, heat=False):
    """(largest judged share of true speed in % the motor manages, largest judged share in %)."""
    judged = [r for r in rows if r['explained'] >= JUDGED]
    good = [r['k'] for r in judged if min(r['cover'][g] for g in groups) >= COVER and not (heat and max(r['heat'][g] for g in groups) > 1)]
    return round(100 * max(good, default=0)), round(100 * max((r['k'] for r in judged), default=0))


def tally(cells, tops, k):
    return sum(c[0] >= round(100 * k) for c in cells), sum(t >= round(100 * k) for t in tops)


class Report:
    def __init__(self, d):
        self.d = json.loads((d / 'moves-needs.json').read_text())
        self.mot = self.d['motors']
        self.by = {}
        for r in self.d['sweep']:
            self.by.setdefault((r['move'], r['half'], r['motor']), []).append(r['rows'])
        self.moves = sorted({r['move'] for r in self.d['sweep']}, key=lambda m: (m != 'knuckle_walk', -self.top(m), m))

    def cell(self, move, half, motor, groups=None, heat=False):
        """Worst ape of the movement."""
        return min((reach(rows, groups or HALVES[half], heat) for rows in self.by[move, half, motor]), key=lambda x: (x[0], x[1]))

    def count(self, half, motor, k, heat=False):
        """(movements the motor manages at share k or faster, movements that can be judged there). Or faster: one frame more or less decides at single steps of the sweep."""
        return tally([self.cell(mv, half, motor, heat=heat) for mv in self.moves], [self.top(mv) for mv in self.moves], k)

    def top(self, move):
        return min(reach(rows, LOWER)[1] for rows in self.by[move, 'lower', 'st3025'])


def full(cell, want=100):
    """Whether the motor manages the movement at `want` % or as far as it can be judged."""
    return cell[1] > 0 and cell[0] >= min(cell[1], want)


HOLDS = ('climb', 'climb_down', 'arm_hang', 'swing_along')
HARD = ('carry_walk', 'upright_walk', 'gallop', 'squat_jump', 'chest_beat')
AIMS = {'floor, calm': (HOLDS + HARD, 100), 'floor, all': (HOLDS, 90), 'everything': ((), 90), 'everything, half speed': ((), 50)}  # aim -> movements left out, % of true speed


def pick(R):
    """Per aim and half the cheapest set of at most two kinds of 24-48 V motor that manages its movements, peaks only."""
    out = {}
    mots = [m for m in R.mot if m not in SAME and suitable(R.mot[m]) and R.mot[m]['volts'] >= 24]
    for name, (skip, want) in AIMS.items():
        s = {}
        for half, groups in HALVES.items():
            good = {(m, g): all(full(R.cell(mv, half, m, (g,)), want) for mv in R.moves if R.top(mv) and mv not in skip) for m in mots for g in groups}
            best = None
            for a, b in itertools.combinations_with_replacement(mots, 2):
                pair = sorted((a, b), key=lambda m: R.mot[m]['price_usd'])
                got = {g: next((m for m in pair if good[m, g]), None) for g in groups}
                if all(got.values()) and (best is None or cost(R, got, groups) < cost(R, best, groups)):
                    best = got
            s.update(best or {g: None for g in groups})
        out[name] = s
        print(name, {g: label(m) if m else None for g, m in s.items()}, 'USD lower', cost(R, s, LOWER), 'upper', cost(R, s, UPPER))
    # sets of few kinds chosen by hand from the tables, to be checked with their whole mass on the body
    gim, edu, rs00, rs02 = 'gim4305-10-24v', 'edulite-05-48v', 'RobStride RS00', 'RobStride RS02'
    for name, low, up in (('EduLite 05 (24 V) hip pitch, GIM4305 rest', dict({g: gim for g in LOWER}, hip_pitch='edulite-05'), gim), ('EduLite 05 (48 V) legs, GIM4305 arms', edu, gim), ('EduLite 05 (48 V) everywhere', edu, edu),
                          ('RS05 everywhere', 'rs05', 'rs05'), ('RS00 legs, GIM4305 arms', rs00, gim), ('RS00 legs, EduLite 05 (48 V) arms', rs00, edu), ('RS00 everywhere', rs00, rs00), ('RS02 everywhere', rs02, rs02)):
        out[name] = {**(low if isinstance(low, dict) else {g: low for g in LOWER}), **{g: up for g in UPPER}}
    return out


def cost(R, s, groups):
    return round(sum(2 * R.mot[s[g]]['price_usd'] for g in groups)) if all(s[g] for g in groups) else None


def text(c, h):
    a = f"{c[0]}{'+' if c[0] == c[1] < 130 and c[0] else ''}" if c[1] else 'n/j'
    return a if h[0] >= c[0] else f'{a} ({h[0]})'


def columns(R):
    price = lambda m: R.mot[m]['price_usd'] or 1e3  # noqa: E731
    return sorted((m for m in R.mot if m not in SAME), key=lambda m: (price(m), R.mot[m]['mass_kg']))


def markdown(R):
    print('\n| movement | clips | not explained at 100% / 50% / 10% | judged up to | hip pitch | knee | ankle pitch | shoulder pitch | shoulder roll | elbow |\n|---|---|---|---|---|---|---|---|---|---|')
    for mv in R.moves:
        A = [(k, v) for k, v in R.d['motions'].items() if k.split('/')[0] == mv]
        n = sum(len(v['clips']) for _, v in A)
        gap = [max(100 * (1 - next(r for r in rows if r['k'] == k)['explained']) for rows in R.by[mv, 'lower', 'st3025']) for k in (1., .5, .1)]
        g = lambda j: ' / '.join(f"{max(v['groups'][j][q][1] for _, v in A if v['groups']):.{p}f}" for q, p in (('torque_Nm', 1), ('speed_rad_s', 0), ('power_W', 0)))  # noqa: E731,B023
        print(f"| {mv.replace('_', ' ')} | {n} | {gap[0]:.0f} / {gap[1]:.0f} / {gap[2]:.0f}% | {R.top(mv)}% | " + ' | '.join(g(j) for j in ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'shoulder_roll', 'elbow')) + ' |')
    for half in HALVES:
        cols = columns(R)
        ks = sorted({r['k'] for rr in R.by.values() for r in rr[0]})
        print(f'\n**{half} body, how many movements** (in brackets: without a pause)\n\n| motor | g | USD | ' + ' | '.join(f'{100 * k:.0f}%' for k in ks) + ' |\n|---|---|---|' + '---|' * len(ks))
        print('| can be judged | | | ' + ' | '.join(str(R.count(half, cols[0], k)[1]) for k in ks) + ' |')
        for m in cols:
            print(f"| {label(m)} | {1e3 * R.mot[m]['mass_kg']:.0f} | {R.mot[m]['price_usd'] or 0:.0f} | " + ' | '.join('{} ({})'.format(R.count(half, m, k)[0], R.count(half, m, k, True)[0]) for k in ks) + ' |')
        print(f'\n**{half} body**\n\n| movement | ' + ' | '.join(label(m) for m in cols) + ' |\n|---|' + '---|' * len(cols))
        for mv in R.moves:
            print(f"| {mv.replace('_', ' ')} | " + ' | '.join(text(R.cell(mv, half, m), R.cell(mv, half, m, heat=True)) for m in cols) + ' |')


def draw(R, png):
    """Two tables one above the other, narrow enough for a phone: movement by motor, highest speed, and the counts under them."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, paper, hot = '#1c1c1a', '#6b6a65', '#fcfcfb', '#c2410c'
    ramp = LinearSegmentedColormap.from_list('b', ['#eef5fd', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac'])
    cols = [m for m in columns(R) if suitable(R.mot[m])]
    plt.rcParams['font.family'] = 'Helvetica Neue'
    n, rows = len(cols), len(R.moves)
    fig, axes = plt.subplots(2, 1, figsize=(13, 25), facecolor=paper)
    for ax, half in zip(axes, HALVES):
        ax.set_facecolor(paper)
        for y, mv in enumerate(R.moves):
            for x, m in enumerate(cols):
                c, h = R.cell(mv, half, m), R.cell(mv, half, m, heat=True)
                if not c[1]:
                    ax.text(x + .5, y + .5, '–', ha='center', va='center', color=soft, fontsize=13)
                    continue
                v = c[0] / 130
                ax.add_patch(plt.Rectangle((x + .03, y + .04), .94, .92, color=ramp(v), lw=0))
                ax.text(x + .5, y + .5, f"{c[0]}{'+' if c[0] == c[1] < 130 and c[0] else ''}" if c[0] else 'no', ha='center', va='center', color='white' if v > .55 else ink if c[0] else soft, fontsize=15)
                if h[0] < c[0]:
                    ax.add_patch(plt.Polygon([(x + .97, y + .04), (x + .97, y + .34), (x + .75, y + .04)], color=hot, lw=0))
        for i, k in enumerate(SPEEDS):
            y = rows + .5 + i
            for x, m in enumerate(cols):
                ax.text(x + .5, y + .5, str(R.count(half, m, k)[0]), ha='center', va='center', color=ink, fontsize=17, fontweight='bold')
            ax.text(-.12, y + .5, f'manages at {100 * k:.0f}%, of {R.count(half, cols[0], k)[1]}', ha='right', va='center', color=ink, fontsize=13, fontweight='bold')
        ax.plot([-4, n], [rows + .25] * 2, color=soft, lw=.8, clip_on=False)
        ax.set_xlim(0, n)
        ax.set_ylim(rows + .6 + len(SPEEDS), 0)
        for x, m in enumerate(cols):
            ax.text(x + .35, -.15, f"{label(m)}", rotation=55, ha='left', va='bottom', fontsize=13, color=ink, rotation_mode='anchor')
            ax.text(x + .5, rows + .9 + len(SPEEDS), f"{R.mot[m]['mass_kg'] * 1e3:.0f} g\n${R.mot[m]['price_usd']:.0f}", ha='center', va='top', fontsize=12, color=soft)
        ax.set_xticks([])
        ax.set_yticks(np.arange(rows) + .5, [f"{mv.replace('_', ' ')}{'' if R.top(mv) >= 130 else f' (to {R.top(mv)}%)'}" for mv in R.moves], fontsize=14, color=ink)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-3.6, -3.1, 'LEGS: this motor on all 12 hip, knee and ankle joints' if half == 'lower' else 'ARMS: this motor on all 8 shoulder and elbow joints', fontsize=18, color=ink, fontweight='bold')
    fig.text(.02, .988, 'How fast can each motor do our ape movements?', fontsize=25, color=ink, fontweight='bold', va='top')
    lines = ('Number = fastest speed the motor manages, in %, tried from 10 to 130. 100 = the ape\'s movement scaled',
             'to the 50 cm robot; the animation as it plays is about 55. "no" = not even at 10.',
             '"+" = manages the fastest speed that can be judged ("to ..%"): beyond it the movement itself has no',
             'possible floor forces. Orange corner = overheats when repeated without a pause at that speed.',
             'Calculated for a perfect controller: no margin for pushes or errors.')
    fig.text(.02, .970, '\n'.join(lines), fontsize=13.5, color=soft, va='top', linespacing=1.4)
    fig.subplots_adjust(left=.265, right=.985, top=.845, bottom=.03, hspace=.27)
    fig.savefig(png, dpi=100, facecolor=paper)


def sets_cell(sets, name, move, half, heat=False):
    rows = [r['rows'] for r in sets['sweep'] if r['move'] == move and r['half'] == name]
    return min((reach(x, HALVES[half], heat) for x in rows), key=lambda x: (x[0], x[1]))


def show_sets(R, sets, chosen):
    names = list(dict.fromkeys(r['half'] for r in sets['sweep']))
    for n in names:
        s = TODAY if n == 'today' else chosen[n]
        kg = next(r for r in sets['sweep'] if r['half'] == n)['rows'][0]['kg']
        print(f"\n{n}: {kg:.2f} kg, USD {cost(R, s, LOWER)} + {cost(R, s, UPPER)}; " + ', '.join(f'{g} {label(m)}' for g, m in s.items()))
        for half in HALVES:
            c = [(k, *tally([sets_cell(sets, n, mv, half, h) for mv in R.moves], [R.top(mv) for mv in R.moves], k)) for h in (False, True) for k in SPEEDS]
            print(f'  {half}: manages ' + ', '.join(f'{x} of {y} at {100 * k:.0f}%' for k, x, y in c[:len(SPEEDS)]) + '; without a pause ' + ', '.join(str(x) for _, x, _ in c[len(SPEEDS):]))
            print(f'  {half}: ' + ', '.join(f"{mv} {text(sets_cell(sets, n, mv, half), sets_cell(sets, n, mv, half, True))}" for mv in R.moves))


def rules(R, others):
    """How much the counts hang on the rule: 97% instead of 99% of the frames; every slower step managed too; and other runs (ape_moves_needs.py --margin, --smooth)."""
    def strict(rows, half, cover):
        top = 0
        for r in sorted(rows, key=lambda r: r['k']):
            if r['explained'] >= JUDGED:
                if min(r['cover'][g] for g in HALVES[half]) < cover:
                    break
                top = round(100 * r['k'])
        return top

    def loose(rows, half, cover):
        return round(100 * max((r['k'] for r in rows if r['explained'] >= JUDGED and min(r['cover'][g] for g in HALVES[half]) >= cover), default=0))
    ways = dict(rule=(R, loose, COVER), **{'97% of the frames': (R, loose, .97), 'every slower step too': (R, strict, COVER)}, **{n: (O, loose, COVER) for n, O in others.items()})
    for half in HALVES:
        print(f'\n**{half} body**, movements managed at ' + ' / '.join(f'{100 * k:.0f}%' for k in SPEEDS) + '\n\n| motor | ' + ' | '.join(ways) + ' |\n|---|' + '---|' * len(ways))
        for m in (m for m in columns(R) if suitable(R.mot[m])):
            print(f'| {label(m)} | ' + ' | '.join(' / '.join(str(sum(min(f(rows, half, c) for rows in Q.by[mv, half, m]) >= round(100 * k) for mv in Q.moves)) for k in SPEEDS) for Q, f, c in ways.values()) + ' |')


def against(R, O):
    """How much another smoothing (ape_moves_needs.py --smooth) changes the reachable shares and the needs."""
    d = np.array([R.cell(mv, h, m)[0] - O.cell(mv, h, m)[0] for mv in O.moves for h in HALVES for m in O.mot if m in R.mot])
    print(f'{len(d)} cells: {np.mean(d == 0):.0%} the same, {np.mean(np.abs(d) <= 10):.0%} within one step of 10%, mean change {d.mean():+.1f}, largest {d[np.abs(d).argmax()]:+d}')
    for q, i in (('torque_Nm', 1), ('speed_rad_s', 1)):
        x = np.array([[M['motions'][k]['groups'][g][q][i] for M in (R.d, O.d)] for k in O.d['motions'] for g in ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'elbow')])
        e = x[:, 1] / x[:, 0]
        print(f'{q} p99, pitch joints: median ratio {np.median(e):.2f}, 10th-90th percentile {np.percentile(e, 10):.2f}-{np.percentile(e, 90):.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('dir', type=Path)
    ap.add_argument('--draw', type=Path, metavar='PNG')
    ap.add_argument('--against', type=Path, help='another run of ape_moves_needs.py, e.g. with other smoothing')
    ap.add_argument('--rules', type=Path, nargs='*', metavar='DIR', help='counts under other rules, and of other runs')
    a = ap.parse_args()
    R = Report(a.dir)
    if a.rules is not None:
        return rules(R, {d.name: Report(d) for d in a.rules})
    if a.against:
        return against(R, Report(a.against))
    if not a.draw:
        (a.dir / 'sets.json').write_text(json.dumps({n: s for n, s in pick(R).items() if all(s.values())}, indent=1) + '\n')
        return
    sets, chosen = json.loads((a.dir / 'moves-sets.json').read_text()), json.loads((a.dir / 'sets.json').read_text())
    markdown(R)
    show_sets(R, sets, chosen)
    draw(R, a.draw)


if __name__ == '__main__':
    main()
