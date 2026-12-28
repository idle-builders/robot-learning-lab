"""Entries for export.py from the painted clips: one per movement and species, calculated again by moves.py and plain_ape.py and compared with the joints stored when the clip was painted.

    .venv-pose/bin/python control/ape_movement/movements/page/from_moves.py ENTRIES [PAINTED_CLIPS_DIR]

Of several clips of one movement the first is taken: they differ only in camera, place and start time. moves.py has changed since the first sets: a clip that today's file does not give back is computed
with the older files from Git. Their first pictures were made by an image program, so the entries say `real: false` and export.py holds them back.
"""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, SETS = HERE.parents[3], HERE.parents[1] / 'videos/sets'
OLDER = '1b6837737', '2b9ca43fa', '2e0a27af8'  # every commit that changed moves.py, newest first, from when it lay in control/wbc/worldmodel/
FPS = 24
SPECIES = dict(chimp='chimpanzee', bonobo='bonobo', gorilla='gorilla')
LIMB = dict(lhand='left hand', rhand='right hand', lfoot='left foot', rfoot='right foot')
TITLE = dict(squat_jump='Jump from a squat', arm_hang='Hang by the arms', carry_walk='Walk carrying something', upright_walk='Walk upright', climb='Climb up', sit_beg='Sit and beg', sit_eat='Sit and eat', sit_scratch='Sit and scratch')
NEEDS = dict(carry_walk=['the thing it carries'], sit_eat=['food'], forage=['food'], drink=['water'], reach_up=['food or a branch overhead'], sit_beg=['the one it begs from'])


def load(rev, tmp):
    """plain_ape and moves of today (rev None) or of a commit."""
    at = [HERE.parents[1] / 'shared/plain_ape.py', HERE.parent / 'moves.py']
    if rev:
        d = Path(tmp) / rev
        d.mkdir()
        for f in ('plain_ape.py', 'moves.py'):
            (d / f).write_text(  # where both files lay at that commit
                subprocess.run(['git', 'show', f'{rev}:control/wbc/worldmodel/{f}'], cwd=ROOT, check=True, capture_output=True, text=True).stdout)
        at = [d / 'plain_ape.py', d / 'moves.py']
    out = []
    for n, f in zip(('plain_ape', 'moves'), at):  # moves.py imports plain_ape by name
        spec = importlib.util.spec_from_file_location(n, f)
        sys.modules[n] = m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        out.append(m)
    A, M = out
    return A, M, {k: A.fit(s)[0] for k, s in A.SPECIES.items()}


def plan(M, s, q, name, move, t):
    """What the movement's own clock says at time t: {limb: (what it should touch, whether it bears weight)}, rump on the ground, and how to read the balance ('still', 'moves', 'air', 'holds')."""
    P, feet = {}, {k: ('ground', True) for k in ('lfoot', 'rfoot')}
    both = {k: ('ground', True) for k in ('lhand', 'rhand')}
    on = lambda c, at, duty: (c - at) % 1 < duty
    if move in ('knuckle_walk', 'carry_walk'):  # plain_ape.skeleton and limbs
        c, (df, dh) = t * s['speed'] / q[2], s['duty']
        for side, off in (('l', 0.), ('r', .5)):
            if on(c, off, dh):
                P[side + 'foot'] = 'ground', True
            if on(c, off + s['lag'], df) and not (move == 'carry_walk' and side == 'l'):
                P[side + 'hand'] = 'ground', True
        return P, False, 'moves'
    if move == 'upright_walk':
        T, _, duty, *_ = M.UPRIGHT[name]
        return {k: ('ground', True) for k, off in (('lfoot', 0.), ('rfoot', .5)) if on(t / T, off, duty)}, False, 'moves'
    if move == 'gallop':
        return {k: ('ground', True) for k, off in (('rfoot', 0.), ('lfoot', .11), ('rhand', .46), ('lhand', .58)) if on(t / M.GALLOP[name][0], off, .30)}, False, 'moves'
    if move in ('climb', 'climb_down'):
        T, duty, land, *_ = M.CLIMB[name]
        return {k: ('pole', True) for k, at in zip(('rhand', 'rfoot', 'lhand', 'lfoot'), land) if on((t if move == 'climb' else 5.5 - t) / T, at, duty)}, False, 'holds'
    if move == 'arm_hang':
        return {'rhand': ('branch', True), **({} if 1.1 < t < 3.2 else {'lhand': ('branch', True)})}, False, 'holds'
    if move == 'swing_along':
        T = np.pi * np.sqrt((s['arm'] + s['fore'] + s['grip'] * s['hand'] + .55 * s['trunk']) / 9.81)
        n = np.floor(t / T + .5)
        holds, other = ('lhand', 'rhand') if n % 2 == 0 else ('rhand', 'lhand')
        return {holds: ('branch', True), **({} if .1 < t / T - n + .5 < .9 else {other: ('branch', True)})}, False, 'holds'
    if move == 'squat_jump':
        return ({}, False, 'air') if 1.75 < t < 1.75 + .74 else (feet, False, 'still')
    if move in ('chest_beat', 'look_around', 'swagger', 'reach_up'):  # moves.rise: hands leave .05 s before the trunk starts and are back .05 s after it is down
        return {**feet, **({} if .25 < t < (3.95 if move == 'reach_up' else 3.85) else both)}, False, 'still'
    if move == 'sit_down':
        return {**feet, **({} if .75 < t < 3.55 else both), **({k: ('own shin', False) for k in ('lhand', 'rhand')} if 1.5 <= t <= 3. else {})}, 1.5 <= t <= 3., 'still'
    if move in ('sit_eat', 'sit_scratch', 'sit_beg'):
        P = {**feet, 'rhand': ('own shin', False)}
        c = t % 2.2
        if move == 'sit_eat' and (c <= .45 or c >= 2.15):
            P['lhand'] = 'ground', False
        if move == 'sit_scratch':
            P.update({'lhand': ('own shin', False)} if t <= .3 or t >= 3.8 else {'lhand': ('own side', False)} if .9 <= t <= 3.2 else {})
        if move == 'sit_beg' and (t <= .4 or t >= 3.7):
            P['lhand'] = 'own shin', False
        return P, True, 'still'
    if move == 'forage':
        c = t % 2.4
        return {**feet, 'rhand': ('ground', True), **({'lhand': ('ground', False)} if c <= .75 or c >= 2.3 else {})}, False, 'still'
    if move == 'drink':
        return {**feet, **both}, False, 'still'
    raise SystemExit(f'{move}: say in plan() when its hands and feet should touch')


def spells(on):
    """[value, first picture, last picture] for every stretch of equal values."""
    i, out = 0, []
    for v, g in groupby(on):
        n = len(list(g))
        out.append((v, i, i + n - 1))
        i += n
    return out


def entry(c, versions, repaint, tmp, out):
    d, n = c['id'].split('-', 1)
    n = n.replace('-', '_')
    line = next(x for x in (SETS / d / 'render.sh').read_text().splitlines() if f'--out l_{n} ' in x)
    arg = lambda k, z: float(m[1]) if (m := re.search(rf'--{k}[= ](\S+)', line)) else z
    name, move = re.search('chimp|bonobo|gorilla', n)[0], c['move']
    z = np.load(repaint / d / f'painted/{n}.npz')
    t, JN = arg('start', 0.) + np.arange(len(z['xyz'])) / FPS, [str(j) for j in z['joints']]
    for rev in (None, *OLDER):
        if rev not in versions:
            versions[rev] = load(rev, tmp)
        A, M, Q = versions[rev]
        s, q = A.SPECIES[name], Q[name]
        try:
            sks = [M.skeleton(name, move, s, q, x) for x in t]
        except KeyError:
            continue
        X = np.array([[sk[0][j] for j in JN] for sk in sks])
        off = float(np.linalg.norm(X - z['xyz'], axis=2).max())
        if off < 1e-4:
            break
    else:
        raise SystemExit(f'{c["id"]}: no version of moves.py gives its stored joints back')
    old = rev == OLDER[-1]
    pole = M.pole(name, move) if old else M.pole(name, move, s)
    pole = ('z', *pole) if pole and len(pole) == 3 else pole
    P = [A.body(s, *sk) for sk in sks]
    # the camera of plain_ape.main at the first picture; zoom and shift come back from the stored places in the picture
    lows = [0.] * len(sks) if move == 'knuckle_walk' else M.floor(sks, move)
    size = q[0] + s['trunk'] * np.sin(q[1]) + .25
    tall = max(size, 1.02 * (max(max(sk[0]['head'][2] + .12 * s['head']['size'], *(sk[0][j][2] + .04 for j in ('l_hand', 'r_hand', 'l_toe', 'r_toe'))) - low for sk, low in zip(sks, lows)))) if move != 'knuckle_walk' else size
    x0 = s['speed'] * t[0] + .30 * s['trunk'] + .1 if move == 'knuckle_walk' else M.centre(sks[0], *([] if old else [move]))[0] + .05
    eye, R = A.watch(sks[0], x0, tall, -90 + arg('yaw', 20.), arg('up', .35), lows[0])
    v = (X[0] - eye) @ R
    u = np.r_[v[:, 0] / -v[:, 2], v[:, 1] / v[:, 2]]
    k, *_ = np.linalg.lstsq(np.c_[u, np.repeat(np.eye(2), len(v), 0)], z['px'][0].T.ravel(), rcond=None)
    miss = np.abs(np.c_[u, np.repeat(np.eye(2), len(v), 0)] @ k - z['px'][0].T.ravel()).max()
    plans = [plan(M, s, q, name, move, x) for x in t]
    contacts = [dict(limb=LIMB[l], touches=v[0], weight=v[1], pictures=[a, b]) for l in LIMB for v, a, b in spells([p[0].get(l) for p in plans]) if v]
    contacts += [dict(limb='rump', touches='ground', weight=True, pictures=[a, b]) for v, a, b in spells([p[1] for p in plans]) if v]
    objects = []
    if pole:
        X_ = X[..., 0]
        ends = [[pole[1], pole[2], -.1], [pole[1], pole[2], X[..., 2].max() + .8]] if pole[0] == 'z' else [[X_.min() - 1.2, *pole[1:3]], [X_.max() + 1.2, *pole[1:3]]]
        objects.append(dict(name='pole' if pole[0] == 'z' else 'branch', points=np.round(ends, 4).tolist(), radius=pole[3]))
    id_ = f'{SPECIES[name]}-{move}'.replace('_', '-')
    np.savez_compressed(out / f'{id_}.npz', joints=JN, xyz=X, cones=np.array([[np.r_[p[0], p[1], p[4]] for p in Pi] for Pi in P]), radii=[[p[i] for i in (2, 3, 5, 6)] for p in P[0]], parts=[p[8] for p in P[0]])
    e = dict(id=id_, species=SPECIES[name], move=move, title=TITLE.get(move, move.replace('_', ' ').capitalize()), fps=FPS, motion=f'{id_}.npz', made_with=dict(clip=c['id'], code=rev or 'today', start=round(float(t[0]), 3), differs_mm=round(1000 * off, 4)),
             contacts=contacts, balance=[dict(how=v, pictures=[a, b]) for v, a, b in spells([p[2] for p in plans])], objects=objects, needs=NEEDS.get(move, []), physics=str(ROOT / f'artifacts/ape-movement/physics/{c["id"]}.json'),
             start_picture=str((repaint / d / f'first/{n}.png').resolve()), camera=dict(position=eye.tolist(), right=R[:, 0].tolist(), up=R[:, 1].tolist(), back=R[:, 2].tolist(), focal=float(k[0]), centre=k[1:].tolist(), size=[960, 544]),
             picture_source=dict(url=None, maker='an image program', licence=None, kind='photo', real=False))
    (out / f'{id_}.json').write_text(json.dumps(e, indent=1))
    print(f'{id_:28} from {c["id"]:17} {rev or "today":9} differs {1000 * off:.4f} mm, camera misses {miss:.3f} pixels')


def main():
    out = Path(sys.argv[1]).resolve()
    repaint = Path(sys.argv[2]) if sys.argv[2:] else ROOT / 'artifacts/ape-movement/painted-clips'
    out.mkdir(parents=True, exist_ok=True)
    versions, seen = {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for c in json.loads((SETS / 'clips.json').read_text()):
            if c['source'] == 'painted' and (c['move'], c['ape']) not in seen:
                seen.add((c['move'], c['ape']))
                entry(c, versions, repaint, tmp, out)
    print(len(seen), 'movements')


if __name__ == '__main__':
    main()
