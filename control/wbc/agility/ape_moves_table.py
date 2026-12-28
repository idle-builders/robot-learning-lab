"""Tables and picture from ape_moves_needs.py: movement by motor, share of true speed, lower and upper body.

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR            pick the cheapest sets -> DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --draw PNG  Markdown tables to the terminal, picture to PNG

A step of the speed sweep is judged only when at least JUDGED of its frames can be explained by the floor, pole or branch. A motor that manages the fastest step
that can be judged gets a '+' where that is below the fastest one swept (130%). The motors are ape_moves_needs.RELEVANT; the picture shows those that fit legs or arms (beaten()).
"""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ape_moves_needs import COVER, HALVES, LOWER, RELEVANT, STEPS, TODAY, UPPER

JUDGED = 2 / 3
MEASURED = ('knuckle_walk', 'upright_walk', 'climb', 'squat_jump', 'chest_beat')  # moves.MOVES 'timing': timing from published numbers
SHORT = {'c047': 'ST3215-C047', 'sts3250': 'STS3250', 'st3025': 'ST3025', 'edulite-05': 'EduLite 05 (24 V)', 'edulite-05-48v': 'EduLite 05', 'gim4305-10-24v': 'GIM4305-10', 'rs05': 'RS05'}
SPEEDS = (.6, .8, 1., 1.3)  # of the counts in the picture; the animations' own pace is .51-.56


# a motor fits a half of the body when it is at most WIDEST mm wide (the thigh is 87 mm long), manages at least MOST of the movements at 80% speed, repeated without a pause, and no other one does as many or more
# at every speed at no more than SLACK times its weight and its price
WIDEST, MOST, SLACK = 60, 2 / 3, 1.1


def label(mid):
    return SHORT.get(mid, mid.replace('RobStride ', '').upper())


def common_rows(series):
    """Combine apes at the same speed before finding a maximum. Coverage can have gaps."""
    by_speed = {}
    for rows in series:
        for r in rows:
            by_speed.setdefault(r['k'], []).append(r)
    for k, rows in by_speed.items():
        if len(rows) == len(series):
            yield dict(k=k, explained=min(r['explained'] for r in rows),
                       cover={g: min(r['cover'][g] for r in rows) for g in rows[0]['cover']},
                       heat={g: max(r['heat'][g] for r in rows) for g in rows[0]['heat']})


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

    @lru_cache(None)
    def cell(self, move, half, motor, groups=None, heat=False):
        """Worst ape of the movement."""
        return reach(common_rows(self.by[move, half, motor]), groups or HALVES[half], heat)

    def count(self, half, motor, k, heat=False):
        """(movements the motor manages at share k or faster, movements that can be judged there). Or faster: one frame more or less decides at single steps of the sweep."""
        return tally([self.cell(mv, half, motor, heat=heat) for mv in self.moves], [self.top(mv) for mv in self.moves], k)

    @lru_cache(None)
    def top(self, move):
        return self.cell(move, 'lower', 'st3025')[1]


def full(cell, want=100):
    """Whether the motor manages the movement at `want` % or as far as it can be judged."""
    return cell[1] > 0 and cell[0] >= min(cell[1], want)


HOLDS = ('climb', 'climb_down', 'arm_hang', 'swing_along')
HARD = ('carry_walk', 'upright_walk', 'gallop', 'squat_jump', 'chest_beat')
AIMS = {'floor, calm': (HOLDS + HARD, 100), 'floor, all': (HOLDS, 90), 'everything': ((), 90), 'everything, half speed': ((), 50)}  # aim -> movements left out, % of true speed


def pick(R):
    """Per aim and half the cheapest set of at most two kinds of 24-48 V motor that manages its movements, peaks only."""
    out = {}
    lost = [beaten(R, h) for h in HALVES]
    mots = [m for m in RELEVANT if any(m not in excluded for excluded in lost)]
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
    gim, rs05, edu, rs00, j43 = 'gim4305-10-24v', 'rs05', 'edulite-05-48v', 'RobStride RS00', 'dm-j4310p'
    for low, up in ((edu, edu), (edu, rs05), (edu, gim), (rs05, rs05), (rs00, edu), (rs00, rs05), (rs00, gim), (rs00, rs00), (rs00, j43), (j43, j43)):
        name = f'{label(low)} legs, {label(up)} arms'
        out[name] = {**{g: low for g in LOWER}, **{g: up for g in UPPER}}
    return out


def cost(R, s, groups):
    return round(sum(2 * R.mot[s[g]]['price_usd'] for g in groups)) if all(s[g] for g in groups) else None


def text(c, h):
    a = f"{c[0]}{'+' if c[0] == c[1] < 130 and c[0] else ''}" if c[1] else 'n/j'
    return a if h[0] >= c[0] else f'{a} ({h[0]})'


def columns(R):
    return sorted(RELEVANT, key=lambda m: (R.mot[m]['mass_kg'], R.mot[m]['price_usd']))


def beaten(R, half):
    """motor -> why it does not fit that half; what is not in here fits. Counted when movements are repeated without a pause."""
    n = {m: [R.count(half, m, k, True)[0] for k in STEPS] for m in RELEVANT}
    at80 = list(STEPS).index(.8)
    size = lambda m: R.mot[m]['mass_kg'] * R.mot[m]['price_usd']  # noqa: E731
    out = {}
    for m in columns(R):
        if RELEVANT[m] > WIDEST:
            out[m] = f'{RELEVANT[m]:g} mm wide'
        elif n[m][at80] < MOST * R.count(half, m, .8)[1]:
            out[m] = f'{n[m][at80]} at 80%'
    for m in columns(R):
        by = [o for o in columns(R) if o not in out and o != m and all(R.mot[o][q] <= SLACK * R.mot[m][q] for q in ('mass_kg', 'price_usd'))
              and all(x >= y for x, y in zip(n[o], n[m])) and (n[o] != n[m] or size(o) < size(m))]
        if m not in out and by:
            out[m] = f'{label(max(by, key=lambda o: sum(n[o])))} does more'
    return out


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
        print(f'\n**{half} body, how many movements** (in brackets: without a pause)\n\n| motor | g | USD | mm wide | N m peak / rated | rad/s | left out because | ' + ' | '.join(f'{100 * k:.0f}%' for k in ks) + ' |\n|---|---|---|---|---|---|---|' + '---|' * len(ks))
        lost = beaten(R, half)
        print('| can be judged | | | | | | | ' + ' | '.join(str(R.count(half, cols[0], k)[1]) for k in ks) + ' |')
        for m in cols:
            print(f"| {label(m)} | {1e3 * R.mot[m]['mass_kg']:.0f} | {R.mot[m]['price_usd']:.0f} | {RELEVANT[m]:g} | {R.mot[m]['peak']:.1f} / {R.mot[m]['rated']:.1f} | {R.mot[m]['w0']:.0f} | {lost.get(m, '**fits**')} | " + ' | '.join('{} ({})'.format(R.count(half, m, k)[0], R.count(half, m, k, True)[0]) for k in ks) + ' |')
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
    plt.rcParams['font.family'] = 'Helvetica Neue'
    rows = len(R.moves)
    lost = {h: beaten(R, h) for h in HALVES}
    cols = [m for m in columns(R) if any(m not in v for v in lost.values())]
    n = len(cols)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 25), facecolor=paper)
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
            ax.text(-.12, y + .5, f'manages {100 * k:.0f}% or more, of {R.count(half, cols[0], k)[1]}', ha='right', va='center', color=ink, fontsize=13, fontweight='bold')
        ax.plot([-n * .36, n], [rows + .25] * 2, color=soft, lw=.8, clip_on=False)
        ax.set_xlim(0, n)
        ax.set_ylim(rows + .6 + len(SPEEDS), 0)
        for x, m in enumerate(cols):
            q = R.mot[m]
            ax.text(x + .5, -1.45, f"{q['mass_kg'] * 1e3:.0f} g\n${q['price_usd']:.0f}", ha='center', va='bottom', fontsize=15, color=ink, fontweight='bold')
            ax.text(x + .5, -.15, f"{q['peak']:.1f} N m\n{q['w0']:.0f} rad/s", ha='center', va='bottom', fontsize=12, color=ink)
            ax.text(x + .5, -2.75, label(m), ha='center', va='bottom', fontsize=9, color=soft)
        ax.set_xticks([])
        ax.set_yticks(np.arange(rows) + .5, [f"{mv.replace('_', ' ')}{'' if R.top(mv) >= 130 else f' (to {R.top(mv)}%)'}" for mv in R.moves], fontsize=14, color=ink)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-.36, 1.0 + 3.9 / (rows + .6 + len(SPEEDS)), 'LEGS: this motor on all 12 hip, knee and ankle joints' if half == 'lower' else 'ARMS: this motor on all 8 shoulder and elbow joints', fontsize=19, color=ink, fontweight='bold', transform=ax.transAxes)
    fig.text(.02, .988, 'How fast can each motor do our ape movements?', fontsize=25, color=ink, fontweight='bold', va='top')
    lines = ('Motors of our research list that fit legs or arms by strength, speed, weight, price and size.',
             'Number = fastest speed it manages in %, tried from 10 to 130. 100 = the ape\'s movement scaled',
             'to the 50 cm robot; the animation as it plays is about 55. "no" = not even at 10.',
             '"+" = manages the fastest speed that can be judged; faster is not possible to judge.',
             'Orange corner = above its continuous rating at that speed: overheats if repeated without a pause.',
             'Calculated for a perfect controller: no margin for pushes or errors.')
    fig.text(.02, .970, '\n'.join(lines), fontsize=13.5, color=soft, va='top', linespacing=1.3)
    fig.subplots_adjust(left=.28, right=.985, top=.822, bottom=.012, hspace=.235)
    fig.savefig(png, dpi=100, facecolor=paper)


def sets_cell(sets, name, move, half, heat=False):
    rows = [r['rows'] for r in sets['sweep'] if r['move'] == move and r['half'] == name]
    return reach(common_rows(rows), HALVES[half], heat)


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
        for m in columns(R):
            print(f'| {label(m)} | ' + ' | '.join(' / '.join(str(sum(f(common_rows(Q.by[mv, half, m]), half, c) >= round(100 * k) for mv in Q.moves)) for k in SPEEDS) for Q, f, c in ways.values()) + ' |')


def against(R, O):
    """How much another smoothing (ape_moves_needs.py --smooth) changes the reachable shares and the needs."""
    d = np.array([R.cell(mv, h, m)[0] - O.cell(mv, h, m)[0] for mv in O.moves for h in HALVES for m in O.mot if (mv, h, m) in O.by and (mv, h, m) in R.by])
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
