"""Tables and picture from ape_moves_needs.py: movement by motor, share of true speed, lower and upper body.

    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR            pick the cheapest sets -> DIR/sets.json (then ape_moves_needs.py --sets)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py DIR --draw PNG  Markdown tables to the terminal, picture to PNG

A step of the speed sweep is judged only when at least JUDGED of its frames can be explained by the floor, pole or branch. A motor that manages every judged
step of a movement that cannot be judged up to 100% gets a '+'.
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
         'edulite-05': 'EduLite 05', 'gim3505-8': 'GIM3505-8', 'gim4305-10': 'GIM4305 (36 V)', 'gim4305-10-24v': 'GIM4305-10', 'dm-j3507': 'DM-J3507', 'dm-j4310': 'DM-J4310', 'rs05': 'RS05 (36 V)', 'ak40-10': 'AK40-10'}


SAME = ('gim4305-10', 'RobStride RS05 (48 V)')  # rows of the motor list with the same result at a higher voltage: left out of tables and picture


def label(mid):
    return SHORT.get(mid, mid.replace('RobStride ', ''))


def reach(rows, groups, heat=False):
    """(largest judged share of true speed in % the motor manages, largest judged share in %)."""
    judged = [r for r in rows if r['explained'] >= JUDGED]
    good = [r['k'] for r in judged if min(r['cover'][g] for g in groups) >= COVER and not (heat and max(r['heat'][g] for g in groups) > 1)]
    return round(100 * max(good, default=0)), round(100 * max((r['k'] for r in judged), default=0))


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
    mots = [m for m in R.mot if R.mot[m]['price_usd'] and R.mot[m]['volts'] >= 24]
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
    gim, rs00, rs02 = 'gim4305-10-24v', 'RobStride RS00', 'RobStride RS02'
    for name, low, up in (('EduLite 05 hip pitch, GIM4305 rest', dict({g: gim for g in LOWER}, hip_pitch='edulite-05'), gim), ('EduLite 05 legs, GIM4305 arms', 'edulite-05', gim),
                          ('RS00 legs, GIM4305 arms', rs00, gim), ('RS05 everywhere', 'rs05', 'rs05'), ('RS00 everywhere', rs00, rs00), ('RS00 legs, RS02 arms', rs00, rs02), ('RS02 everywhere', rs02, rs02)):
        out[name] = {**(low if isinstance(low, dict) else {g: low for g in LOWER}), **{g: up for g in UPPER}}
    return out


def cost(R, s, groups):
    return round(sum(2 * R.mot[s[g]]['price_usd'] for g in groups)) if all(s[g] for g in groups) else None


def text(c, h):
    a = f"{c[0]}{'+' if c[0] == c[1] < 100 and c[0] else ''}" if c[1] else 'n/j'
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
        print(f'\n**{half} body**\n\n| movement | ' + ' | '.join(label(m) for m in cols) + ' |\n|---|' + '---|' * len(cols))
        for mv in R.moves:
            print(f"| {mv.replace('_', ' ')} | " + ' | '.join(text(R.cell(mv, half, m), R.cell(mv, half, m, heat=True)) for m in cols) + ' |')


def draw(R, png, sets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, paper = '#1c1c1a', '#6b6a65', '#fcfcfb'
    ramp = LinearSegmentedColormap.from_list('b', ['#eef5fd', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac'])
    cols = columns(R)
    plt.rcParams['font.family'] = 'Helvetica Neue'
    fig, axes = plt.subplots(2, 1, figsize=(19, 22), facecolor=paper)
    for ax, half in zip(axes, HALVES):
        ax.set_facecolor(paper)
        table = [('today', None)] + [(None, m) for m in cols]
        for y, mv in enumerate(R.moves):
            for x, (s, m) in enumerate(table):
                x0 = x + (.35 if x else 0)
                if s:
                    c, h = sets_cell(sets, s, mv, half), sets_cell(sets, s, mv, half, True)
                else:
                    c, h = R.cell(mv, half, m), R.cell(mv, half, m, heat=True)
                if not c[1]:
                    ax.text(x0 + .5, y + .5, '–', ha='center', va='center', color=soft, fontsize=11)
                    continue
                v = c[0] / 100
                ax.add_patch(plt.Rectangle((x0 + .03, y + .04), .94, .92, color=ramp(v), lw=0))
                col = 'white' if v > .55 else ink
                a = f"{c[0]}{'+' if c[0] == c[1] < 100 and c[0] else ''}"
                hot = h[0] < c[0]
                ax.text(x0 + .5, y + (.38 if hot else .5), a if c[0] else 'no', ha='center', va='center', color=col if c[0] else soft, fontsize=13, fontweight='medium')
                if hot:
                    ax.text(x0 + .5, y + .77, f'hot >{h[0]}' if h[0] else 'hot', ha='center', va='center', color=col, fontsize=8.5)
        n = len(table) + .35
        ax.set_xlim(0, n)
        ax.set_ylim(len(R.moves), 0)
        heads = ["today's\nset"] + [f"{label(m).replace(' (', chr(10) + '(').replace('EduLite ', 'EduLite' + chr(10)).replace('-', '-' + chr(10), 1)}\n{R.mot[m]['mass_kg'] * 1e3:.0f} g\n" + (f"${R.mot[m]['price_usd']:.0f}" if R.mot[m]['price_usd'] else 'no price') for m in cols]
        ax.set_xticks([x + (.35 if x else 0) + .5 for x in range(len(table))], heads, fontsize=9.5, color=ink)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(R.moves)) + .5, [f"{mv.replace('_', ' ')}{'' if mv in MEASURED else ' °'}  ({R.top(mv)}%)" for mv in R.moves], fontsize=12, color=ink)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        what = 'Lower body: this motor on all 12 hip, knee and ankle joints' if half == 'lower' else 'Upper body: this motor on all 8 shoulder and elbow joints'
        ax.set_title(what, loc='left', fontsize=16, color=ink, pad=14, fontweight='bold')
    fig.text(.012, .985, 'Which motor manages which ape movement on the 50 cm robot, in % of true speed', fontsize=21, color=ink, fontweight='bold', va='top')
    lines = ('100% = the ape\'s motion at robot size, 1.8x the pace of the clips (gorilla 2x); the clips\' own pace is 51–56%.  Large number: fastest pace with the short peaks inside the motor; "no": not even at 10%.',
             '"hot >30": repeated without pause it overheats above 30%; "hot": at any pace.   In brackets: fastest pace at which the movement itself can be judged; "+": the motor still manages that.',
             '° timing of the movement assumed, not measured.   Calculated for a perfect controller, without margin for pushes or errors: passing is necessary, not sufficient.   * AKE40-6 comes without driver.')
    fig.text(.012, .967, '\n'.join(lines), fontsize=12, color=soft, va='top', linespacing=1.5)
    fig.subplots_adjust(left=.125, right=.99, top=.862, bottom=.01, hspace=.19)
    fig.savefig(png, dpi=110, facecolor=paper)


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
            print(f'  {half}: ' + ', '.join(f"{mv} {text(sets_cell(sets, n, mv, half), sets_cell(sets, n, mv, half, True))}" for mv in R.moves))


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
    a = ap.parse_args()
    R = Report(a.dir)
    if a.against:
        return against(R, Report(a.against))
    if not a.draw:
        (a.dir / 'sets.json').write_text(json.dumps({n: s for n, s in pick(R).items() if all(s.values())}, indent=1) + '\n')
        return
    sets, chosen = json.loads((a.dir / 'moves-sets.json').read_text()), json.loads((a.dir / 'sets.json').read_text())
    markdown(R)
    show_sets(R, sets, chosen)
    draw(R, a.draw, sets)


if __name__ == '__main__':
    main()
