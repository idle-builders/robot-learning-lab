"""The animations behind the painted clips, as numbers for the owner's page (index.html beside this file): the ape's rounded cones, joints, pole or branch, balance point and contacts in every picture.

    .venv-pose/bin/python control/wbc/worldmodel/moves_page/export.py OUT [PAGE_DIR REPAINT_DIR PHYSICS_DIR]      OUT/moves.json, OUT/moves/NAME.json and index.html beside them

Every clip is computed again by plain_ape.py and moves.py from its own start time (REPAINT_DIR/SET/render.sh) and compared with the joints stored when it was painted. moves.py has changed since the
first sets: a clip that today's file does not give back is computed with the older files from Git. A clip that no version gives back stops the export.
PHYSICS_DIR/NAME.json, where there is one, adds its `findings` to the clip: [{text, start, end}], seconds from the first picture shown.
"""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from base64 import b64encode
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OLDER = '1b6837737', '2b9ca43fa', '2e0a27af8'  # every commit that changed moves.py, newest first
FPS, UNIT = 24, 4e-4  # pictures a second; metres per step of the stored whole numbers
COAT = .015  # m; plain_ape.py's radii hold about 1.5 cm of coat, so contact is good to within that much either way
# share of body weight, chimpanzee: Schoonaert 2007 Table 2 as quoted in docs/research/chimp-motion-capture.md section 1; used for all three apes. Not ape_demand.MASS: those are the robot's motors.
MASS = dict(trunk=.558, head=.066, thigh=.063, arm=.035, shank=.029, fore=.027, foot=.018, hand=.016)
# the objects a movement needs and the code does not have
MISSING = dict(carry_walk='The thing it carries. The left hand is held at the chest, empty.', sit_eat='The food it picks up and puts in its mouth.', forage='The food it picks up and eats.',
               drink='The water. It drinks from bare ground.', reach_up='The food or branch overhead. The hand closes on empty air.', sit_beg='Whoever it begs from. It holds its hand out to nobody.')
LIMBS = 'lhand rhand lfoot rfoot'.split()


def load(rev, tmp):
    """plain_ape and moves of today (rev None) or of a commit."""
    d = HERE.parent
    if rev:
        d = Path(tmp) / rev
        d.mkdir()
        for f in ('plain_ape.py', 'moves.py'):
            (d / f).write_text(subprocess.run(['git', 'show', f'{rev}:control/wbc/worldmodel/{f}'], cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    out = []
    for n in ('plain_ape', 'moves'):  # moves.py imports plain_ape by name
        spec = importlib.util.spec_from_file_location(n, d / f'{n}.py')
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


# points all over a rounded cone: direction (along, across, deep) and the end it belongs to
_a, _e = np.meshgrid(np.linspace(0, 2 * np.pi, 28, endpoint=False), np.r_[np.linspace(-np.pi / 2, 0, 7), np.linspace(0, np.pi / 2, 7)])
DIR = np.stack([np.sin(_e), np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a)], -1).reshape(-1, 3)
END = np.repeat(np.r_[np.zeros(7), np.ones(7)], 28)
_h = np.linspace(0, 1, 9)[1:-1]  # rings between the ends
DIR = np.r_[DIR, np.tile(DIR[6 * 28:7 * 28], (7, 1))]
END = np.r_[END, np.repeat(_h, 28)]


class Cones:
    """plain_ape.body()'s cones with their exact surfaces."""
    def __init__(self, P):
        self.a, self.b, lat = (np.array([p[i] for p in P]) for i in (0, 1, 4))
        self.ra, self.rb, self.wa, self.wb = (np.array([p[i] for p in P], float) for i in (2, 3, 5, 6))
        self.part = [p[8] for p in P]
        self.L = np.maximum(np.linalg.norm(self.b - self.a, axis=1), 1e-5)
        self.ax = (self.b - self.a) / self.L[:, None]
        lat = lat - self.ax * (lat * self.ax).sum(1, keepdims=True)
        self.lat = lat / np.linalg.norm(lat, axis=1, keepdims=True)
        self.dep = np.cross(self.ax, self.lat)

    def skin(self, i):
        r, w = (x[i, None] + (y[i, None] - x[i, None]) * END for x, y in ((self.ra, self.rb), (self.wa, self.wb)))
        F = np.stack([self.ax[i], self.lat[i], self.dep[i]], 1)
        d = DIR[None] * np.stack([r, r * w, r], -1)
        return self.a[i][:, None] + (self.b[i] - self.a[i])[:, None] * END[None, :, None] + np.einsum('nkj,nji->nki', d, F)

    def inside(self, i, p, by=0.):
        """Which points lie inside any of the cones i, deeper than `by`."""
        v = p[:, None] - self.a[i]
        x = (v * self.ax[i]).sum(-1)
        h = np.clip(x / self.L[i], 0, 1)
        w = self.wa[i] + (self.wb - self.wa)[i] * h
        d = np.sqrt((x - h * self.L[i])**2 + ((v * self.lat[i]).sum(-1) / w)**2 + (v * self.dep[i]).sum(-1)**2) - (self.ra[i] + (self.rb - self.ra)[i] * h)
        return (d < -by).any(1)

    def outer(self, i):
        """The visible surface of cones i: points of one inside another are left out."""
        p = self.skin(i).reshape(-1, 3)
        return p[~self.inside(i, p, .001)]

    def mass(self):
        """Volume and middle of every cone (overlaps counted twice, which hardly moves the middle of a limb)."""
        h = np.linspace(0, 1, 41)
        area = np.pi * (self.ra[:, None] + (self.rb - self.ra)[:, None] * h)**2 * (self.wa[:, None] + (self.wb - self.wa)[:, None] * h)
        side = area.mean(1) * self.L
        ends = [2 / 3 * np.pi * r**3 * w for r, w in ((self.ra, self.wa), (self.rb, self.wb))]
        at = [self.a + self.ax * ((area * h).sum(1) / area.sum(1) * self.L)[:, None], self.a - self.ax * (.375 * self.ra)[:, None], self.b + self.ax * (.375 * self.rb)[:, None]]
        V = side + ends[0] + ends[1]
        return V, (at[0] * side[:, None] + at[1] * ends[0][:, None] + at[2] * ends[1][:, None]) / V[:, None]


def segments(P):
    """Body segment of every cone of plain_ape.body(), in the order it builds them."""
    out, n = [], {'l': 0, 'r': 0}
    for p in P:
        k = p[8]
        if k in ('trunk', 'head', 'face'):
            out.append('trunk' if k == 'trunk' else 'head')
        elif k[1:] in ('hand', 'foot'):
            out.append(k[1:])
        else:  # arm: shoulder-elbow, then two of the forearm; leg: hip-knee, two of the shank, heel
            i = n.setdefault(k, 0)
            n[k] += 1
            out.append((('arm', 'fore', 'fore') if k[1:] == 'arm' else ('thigh', 'shank', 'shank', 'foot'))[i])
    return out, [p[8][0] if p[8] not in ('trunk', 'head', 'face') else '' for p in P]


def balance(C, seg):
    """Middle of the body's weight: published shares per segment, each at the middle of the drawn segment; and the same with weight spread evenly over the drawn body."""
    V, at = C.mass()
    names, sides = seg
    c = 0
    for s, share in MASS.items():
        for side in ('',) if s in ('trunk', 'head') else 'lr':
            i = [k for k, (n, d) in enumerate(zip(names, sides)) if n == s and d == side]
            c = c + share * (V[i] @ at[i]) / V[i].sum()
    return c, V @ at / V.sum()


def outline(p):
    """Corners of the area around the touching points, seen from above."""
    p = p[:, :2]
    if len(p) < 3:
        return p
    try:
        return p[ConvexHull(p).vertices]
    except QhullError:
        return p[:2]


def beyond(c, H):
    """How far point c lies outside outline H (0 = inside) and the way there from its nearest edge."""
    if len(H) < 3:
        n = H[np.linalg.norm(H - c, axis=1).argmin()]
        return np.linalg.norm(c - n), c - n
    E = np.roll(H, -1, 0) - H
    if (E[:, 0] * (c - H)[:, 1] - E[:, 1] * (c - H)[:, 0] >= 0).all():
        return 0., np.zeros(2)
    k = np.clip(((c - H) * E).sum(1) / (E**2).sum(1), 0, 1)
    d = c - (H + E * k[:, None])
    i = np.linalg.norm(d, axis=1).argmin()
    return np.linalg.norm(d[i]), d[i]


def to_line(p, pole):
    ax = [0, 1] if pole[0] == 'z' else [1, 2]
    return np.linalg.norm(p[:, ax] - pole[1:3], axis=1)


def from_pole(C, i, pole):
    """Distance of the cones' surface from the pole's (minus = the pole cuts in this deep) and whether the pole's middle line is inside them."""
    skin = C.outer(i)
    near = to_line(skin, pole)
    along = 2 if pole[0] == 'z' else 0
    s = np.arange(skin[:, along].min(), skin[:, along].max(), .004)
    line = np.zeros((len(s), 3))
    line[:, [0, 1] if pole[0] == 'z' else [1, 2]] = pole[1:3]
    line[:, along] = s
    line = line[C.inside(i, line)]
    if not len(line):
        return near.min() - pole[3], False
    return -pole[3] - max(np.linalg.norm(skin - x, axis=1).min() for x in line), True


def ints(x):
    x = np.round(np.asarray(x))
    assert abs(x).max() < 2**15, 'the ape goes too far for UNIT'
    return b64encode(x.astype('<i2').tobytes()).decode()


def one(c, versions, repaint, tmp):
    d, n = c['id'].split('-', 1)
    n = n.replace('-', '_')
    line = next(x for x in (repaint / d / 'render.sh').read_text().splitlines() if f'--out l_{n} ' in x)
    arg = lambda k, z: float(m[1]) if (m := re.search(rf'--{k}[= ](\S+)', line)) else z
    name, move = re.search('chimp|bonobo|gorilla', n)[0], c['move']
    z = np.load(repaint / d / f'painted/{n}.npz')
    first = next(r for r in json.loads((repaint / d / 'check.json').read_text()) if r['clip'] == n).get('first_frame', 8)
    times, JN = arg('start', 0.) + np.arange(len(z['xyz'])) / FPS, [str(j) for j in z['joints']]
    for rev in (None, *OLDER):
        if rev not in versions:
            versions[rev] = load(rev, tmp)
        A, M, Q = versions[rev]
        s, q = A.SPECIES[name], Q[name]
        try:
            sks = [M.skeleton(name, move, s, q, t) for t in times]
        except KeyError:
            continue
        off = float(np.linalg.norm(np.array([[sk[0][j] for j in JN] for sk in sks]) - z['xyz'], axis=2).max())
        if off < 1e-4:
            break
    else:
        raise SystemExit(f'{c["id"]}: no version of moves.py gives its stored joints back')
    pole = M.pole(name, move) if rev == OLDER[-1] else M.pole(name, move, s)
    pole = ('z', *pole) if pole and len(pole) == 3 else pole
    lows = [0.] * len(sks) if move == 'knuckle_walk' else M.floor(sks, move)
    size = q[0] + s['trunk'] * np.sin(q[1]) + .25  # the camera of plain_ape.main
    tall = max(size, 1.02 * (max(max(sk[0]['head'][2] + .12 * s['head']['size'], *(sk[0][j][2] + .04 for j in ('l_hand', 'r_hand', 'l_toe', 'r_toe'))) - low for sk, low in zip(sks, lows))))
    xs = [s['speed'] * t + .30 * s['trunk'] + .1 if move == 'knuckle_walk' else M.centre(sk, *([] if rev == OLDER[-1] else [move]))[0] + .05 for t, sk in zip(times, sks)]
    keep = range(first, len(sks))
    rows, cones, joints = [], [], []
    for i in keep:
        P = A.body(s, *sks[i])
        C, seg = Cones(P), segments(P)
        part = np.array(C.part)
        cones.append(np.concatenate([C.a / UNIT, C.b / UNIT, C.lat * 32000], 1))
        joints.append(np.array([sks[i][0][j] for j in JN]) / UNIT)
        com, even = balance(C, seg)
        want, rump, mode = plan(M, s, q, name, move, times[i])
        r = dict(com=com, even=even, mode=mode, gap=[], point=[], target=[], through=[], base=[], height=[])
        for k in LIMBS:
            I = np.flatnonzero(part == k)
            skin = C.outer(I)
            to, bears = want.get(k, (None, False))
            gap, thr, at = None, False, skin[skin[:, 2].argmin()]
            if to == 'ground':
                gap = at[2]
            elif to in ('pole', 'branch'):
                gap, thr = from_pole(C, I, pole)
                at = skin[to_line(skin, pole).argmin()]
            elif to:
                own = np.flatnonzero(np.array([n in ('shank', 'thigh') and d == k[0] for n, d in zip(*seg)]) if to == 'own shin' else part == 'trunk')
                skin2 = C.outer(own)
                D = np.linalg.norm(skin[:, None] - skin2[None], axis=2)
                at = skin[D.min(1).argmin()]
                deep = C.inside(own, skin)
                gap = -max(np.linalg.norm(skin2 - x, axis=1).min() for x in skin[deep]) if deep.any() else D.min()
            r['gap'].append(gap)
            r['point'].append(at)
            r['height'].append(skin[:, 2].min())
            r['target'].append(to)
            r['through'].append(thr)
            if bears and to == 'ground' and gap <= COAT:
                r['base'].append(skin[skin[:, 2] < max(COAT, gap + .002)])
        rest = np.flatnonzero(~np.isin(part, LIMBS))
        body = C.skin(rest)
        if rump:
            p = body[[k for k, j in enumerate(rest) if part[j] == 'trunk']].reshape(-1, 3)
            r['base'].append(p[p[:, 2] < COAT])
        low = body[..., 2].min(1)
        r['sunk'] = float(low.min()), seg[0][rest[low.argmin()]]
        if pole:
            G = [(from_pole(C, np.array([j]), pole)[0], seg[0][j], seg[1][j]) for j in rest]
            r['cut'] = min(G)
        r['lowest'] = min(float(sk_) for sk_ in (low.min(), *(C.skin(np.flatnonzero(part == k))[..., 2].min() for k in LIMBS)))
        H = outline(np.concatenate(r['base'])) if r['base'] else np.zeros((0, 2))
        r['hull'] = H
        if len(H):
            r['out'], r['way'] = beyond(com[:2], H)
            r['out_even'] = beyond(even[:2], H)[0]
        rows.append(r)
    mm = lambda x: None if x is None else round(float(x), 4)
    A0 = Cones(A.body(s, *sks[first]))
    out = dict(cones=ints(cones), joints=ints(joints), n=len(rows), parts=A0.part, size=np.stack([A0.ra, A0.rb, A0.wa, A0.wb], 1).round(5).tolist(),
               com=[[mm(v) for v in r['com']] for r in rows], mode=[r['mode'] for r in rows], hull=[[[mm(v) for v in p] for p in r['hull']] for r in rows],
               out=[mm(r.get('out')) for r in rows], way=[[mm(v) for v in r['way']] if 'way' in r else None for r in rows], gap=[[mm(g) for g in r['gap']] for r in rows],
               point=[[[mm(v) for v in p] for p in r['point']] for r in rows], height=[[mm(h) for h in r['height']] for r in rows], target=[r['target'] for r in rows], through=[r['through'] for r in rows],
               sunk=[[mm(r['sunk'][0]), r['sunk'][1]] for r in rows], cut=[[mm(r['cut'][0]), *r['cut'][1:]] for r in rows] if pole else None, lowest=[mm(r['lowest']) for r in rows],
               follow=[[mm(xs[i]), mm(lows[i])] for i in keep], tall=mm(tall), yaw=arg('yaw', 20.), up=arg('up', .35), pole=pole)
    info = dict(id=c['id'], move=move, ape=c['ape'], view=c['view'], pictures=len(rows), object=None if pole is None else 'pole' if pole[0] == 'z' else 'branch', missing=MISSING.get(move),
                difference_mm=round(off * 1000, 4), code=rev, start=round(float(times[first]), 3))
    if move == 'squat_jump':
        air = [r for r in rows if r['mode'] == 'air']
        info['jump'] = dict(top=mm(max(r['com'][2] for r in rows)), leave=mm(rows[[r['mode'] for r in rows].index('air') - 1]['com'][2]), feet=mm(max(r['lowest'] for r in air)), seconds=round(len(air) / FPS, 2))
    even = [abs(r['out_even'] - r['out']) for r in rows if 'out' in r]
    return out, info, rows, max(even, default=0)


def findings(f, seconds):
    """Sentences of the physics check, in order of time; one without a time stays, but cannot be jumped to."""
    if not f.exists():
        return []
    out = []
    for x in json.loads(f.read_text()).get('findings', []):
        x = dict(text=x) if isinstance(x, str) else x
        t = [x.get(k) for k in ('start', 'end')]
        if any(v is not None and not -1e-6 <= v <= seconds + 1 / FPS for v in t):
            raise SystemExit(f'{f}: {t} is outside the {seconds:.2f} seconds shown')
        out.append(dict(text=x['text'], start=t[0], end=t[1]))
    return sorted(out, key=lambda x: (x['start'] is None, x['start'] or 0))


def main():
    out = Path(sys.argv[1])
    work = ROOT / '.cache/work/worldmodel'
    page, repaint, physics = (Path(p) for p in (sys.argv[2:] or (work / 'page', work / 'repaint', work / 'moves_physics')))
    (out / 'moves').mkdir(parents=True, exist_ok=True)
    clips = [c for c in json.loads((page / 'clips/clips.json').read_text()) if c['source'] == 'painted']
    index, versions, count = [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for c in clips:
            data, info, rows, even = one(c, versions, repaint, tmp)
            count[c['move']] = info['number'] = count.get(c['move'], 0) + 1
            info['findings'] = findings(physics / f'{c["id"]}.json', info['pictures'] / FPS)
            f = page / f'decisions/reviews/{c["id"]}.json'
            info['painted'] = {k: v for k, v in json.loads(f.read_text()).items() if k in ('verdict', 'comment')} if f.exists() else None
            (out / f'moves/{c["id"]}.json').write_text(json.dumps(data, separators=(',', ':')))
            index.append(info)
            worst = max((r.get('out', 0) for r in rows if r['mode'] == 'still'), default=0)
            G = {k: [r['gap'][i] for r in rows if r['gap'][i] is not None] for i, k in enumerate(LIMBS)}
            print(f'{c["id"]:17} {c["move"]:13} {info["code"] or "today":9} differs {info["difference_mm"]:.4f} mm  balance outside {100 * worst:5.1f} cm (even weight: up to {100 * even:.1f} cm other)  ' +
                  '  '.join(f'{k} {100 * min(g):.1f}..{100 * max(g):.1f}' for k, g in G.items() if g), flush=True)
    (out / 'moves.json').write_text('[' + ',\n'.join(json.dumps(i) for i in index) + ']')
    shutil.copy(HERE / 'index.html', out / 'index.html') if (HERE / 'index.html').exists() else None
    print(len(index), 'animations,', round(sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6, 1), 'MB, largest difference', max(i['difference_mm'] for i in index), 'mm')


if __name__ == '__main__':
    main()
