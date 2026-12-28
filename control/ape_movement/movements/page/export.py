"""The owner's page (index.html beside this file): only movements that pass every check here and lie on a real start picture. One entry is one movement of one species.

    .venv-pose/bin/python control/ape_movement/movements/page/export.py [ENTRIES OUT PHYSICS_DIR]       OUT/{index.html, moves.json, moves/ID.json, pictures/ID.jpg} = all that is published
    .venv-pose/bin/python control/ape_movement/movements/page/export.py --test ENTRIES OUT PHYSICS_DIR   lets everything through, to try the page; never publish that

What was held back and why goes to OUT-held-back.md beside OUT, never into it. ENTRIES/ID.json, one per movement; from_moves.py writes them for moves.py, anything else can too (files relative to ENTRIES):

    id, species (chimpanzee, bonobo, gorilla), move, title, fps
    motion          npz: joints (the 18 names of plain_ape.JOINTS) and xyz (pictures, 18, 3) in metres: x forward, y to the ape's left, z up, ground at 0. Picture 0 is time zero. Optional: cones
                    (pictures, K, 9: ends a, b and wide direction), radii (K, 4: at a, at b, widths) and parts (K names of plain_ape.PARTS); without them the body of plain_ape.py is put around the joints
    contacts        [{limb: left hand ... rump, touches: ground, own shin, own side or the name of an object, weight: whether it carries, pictures: [first, last]}]
    balance         [{how: still, moves, air or holds, pictures: [first, last]}]
    objects         [{name, radius, points: [[x, y, z], ...]}]: one point is a ball, two a rod, more a rope; `path` instead of points names an array of the npz (pictures, points, 3) for one that moves
    needs           names of the objects without which the movement makes no sense
    start_picture   file; marks: file {size: [w, h], joints: {name: [x, y]}} with the joints a person marked on it
    camera          position, right, up, back (unit vectors), focal and centre in pixels of a picture of `size`, at time zero
    picture_source  {url, maker, licence, kind: video or photo, real: true only for a photograph or film of a living ape}
    physics         optional: file of moves_physics.py, else PHYSICS_DIR/ID.json
"""
import json
import re
import shutil
import sys
from base64 import b64encode
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, QhullError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / 'shared'))
import plain_ape as A  # noqa: E402

UNIT = 4e-4  # metres per step of the stored whole numbers
COAT = .015  # m; plain_ape.py's radii hold about 1.5 cm of coat, so contact is good to within that much either way
AROUND = .02  # m of air between a palm and the pole that still counts as lying on it, as in moves_physics.py
LEAN = .01, .3  # m and s: the balance point of an ape that stands still may be this far outside for this long; a body that starts to tip is falling after 0.3 s
FIT = .05, .10, 10  # joints at time zero against the marked ones, in trunk lengths: on average, the worst one; and the fewest marks
# share of body weight, chimpanzee: Schoonaert 2007 Table 2 as quoted in docs/research/chimp-motion-capture.md section 1; used for all three apes. Not ape_demand.MASS: those are the robot's motors.
MASS = dict(trunk=.558, head=.066, thigh=.063, arm=.035, shank=.029, fore=.027, foot=.018, hand=.016)
LIMBS = {'left hand': 'lhand', 'right hand': 'rhand', 'left foot': 'lfoot', 'right foot': 'rfoot'}
TABLE = dict(chimpanzee='chimp', bonobo='bonobo', gorilla='gorilla')
# notes of moves_physics.py that hold a movement back all the same (coordinator, 2026-12-28)
NOTES = r'runs .* through the|stays in the air|without holding'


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


def dress(name, J):
    """plain_ape.body() around joints that came without a body: trunk, soles and fists turned as moves.pose() turns them, thickness scaled with the trunk."""
    unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
    s = json.loads(json.dumps(A.SPECIES[name]))
    mid, top = ((J['l_' + k] + J['r_' + k]) / 2 for k in ('hip', 'shoulder'))
    k = np.linalg.norm(top - mid) / s['trunk']
    for n in ('trunk', 'hand', 'foot', 'shoulders', 'hips'):
        s[n] *= k
    s['r'], s['head']['size'], s['head']['ear'] = {n: [k * v for v in r] if isinstance(r, list) else k * r for n, r in s['r'].items()}, k * s['head']['size'], k * s['head']['ear']
    x = unit(top - mid)
    y = J['l_hip'] - J['r_hip'] + J['l_shoulder'] - J['r_shoulder']
    y = unit(y - x * (y @ x))
    B = np.stack([x, y, np.cross(x, y)], 1)
    front = unit(np.cross(y, [0, 0, 1.]))
    level = np.stack([front, np.cross([0, 0, 1.], front), [0, 0, 1.]], 1)
    extra, rise = {}, s.get('ankle', .30)
    for side in 'lr':
        ball, kn = J[side + '_toe'], J[side + '_hand']
        v, z = J[side + '_ankle'] - ball, unit(J[side + '_wrist'] - kn)
        h = unit(np.r_[-v[:2], 0])
        h = -h if h @ front < 0 else h
        turn = np.stack([h, np.cross([0, 0, 1.], h), [0, 0, 1.]], 1) if np.linalg.norm(v[:2]) > .15 * s['foot'] else level
        heel = np.arctan2(v[2], -v @ turn[:, 0]) - np.arctan2(rise, .55)
        x = front - z * (front @ z)
        x = unit(x) if np.linalg.norm(x) > .05 else np.cross(level[:, 1], z)
        sole = turn @ A.rot('y', heel)
        extra[side] = dict(heel=heel, fist=np.stack([x, np.cross(z, x), z], 1) if kn[2] > .02 else level, sole=sole, toes=sole if ball[2] > .03 else turn)
    return A.body(s, J, extra, B, mid, top)


def to_chain(p, Q):
    """Distance of points p from an object's middle line Q (one point, or several joined up)."""
    if len(Q) == 1:
        return np.linalg.norm(p - Q[0], axis=1)
    E = np.diff(Q, axis=0)
    k = np.clip(((p[:, None] - Q[:-1]) * E).sum(2) / (E**2).sum(1), 0, 1)
    return np.linalg.norm(p[:, None] - Q[:-1] - k[..., None] * E, axis=2).min(1)


def beads(Q, step=.004):
    return Q if len(Q) == 1 else np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None] for a, b in zip(Q, Q[1:])])


def from_object(C, i, Q, r):
    """Distance of the cones' surface from the object's; minus = the object is this deep inside."""
    skin = C.outer(i)
    line = beads(Q)
    line = line[(np.abs(line - skin.mean(0)) < np.ptp(skin, 0) + .05).all(1)]
    line = line[C.inside(i, line)] if len(line) else line
    return to_chain(skin, Q).min() - r if not len(line) else -r - max(np.linalg.norm(skin - x, axis=1).min() for x in line)


def around(C, i, Q, r):
    """Degrees of a pole's, branch's or rope's girth that the surface of a hand or foot lies against. Above 180 it cannot be pulled off sideways: it closes around it."""
    p = C.outer(i)
    d = to_chain(p, Q)
    p = p[np.abs(d - r) < AROUND]
    if not len(p):
        return 0.
    near = [to_chain(p, Q[k:k + 2]).min() for k in range(len(Q) - 1)]
    a, b = Q[int(np.argmin(near)):][:2]
    ax = (b - a) / np.linalg.norm(b - a)
    u = np.cross(ax, [0, 0, 1.] if abs(ax[2]) < .9 else [1., 0, 0])
    u /= np.linalg.norm(u)
    w = np.sort(np.degrees(np.arctan2((p - a) @ np.cross(ax, u), (p - a) @ u)))
    return 360 - max(np.diff(np.r_[w, w[0] + 360]).max(), 0) if len(w) > 1 else 0.


def ints(x):
    x = np.round(np.asarray(x))
    assert abs(x).max() < 2**15, 'the ape goes too far for UNIT'
    return b64encode(x.astype('<i2').tobytes()).decode()


def spread(rows, n, key):
    """Value of every picture from [{..., pictures: [first, last]}]."""
    out = [None] * n
    for r in rows:
        for i in range(r['pictures'][0], min(r['pictures'][1] + 1, n)):
            out[i] = r[key]
    return out


class Why(dict):
    """Reasons to hold a movement back: {kind: [sentences]}."""
    def add(self, kind, text):
        self.setdefault(kind, []).append(text)


def motion(e, where, why):
    """Body, contacts and balance in every picture."""
    z, fps = np.load(where / e['motion']), e['fps']
    JN, X = [str(j) for j in z['joints']], z['xyz']
    assert JN == A.JOINTS, f'{e["id"]}: joints are not the 18 of plain_ape.JOINTS in their order'
    n = len(X)
    if 'cones' in z:
        P = [[(*np.split(c, 3)[:2], r[0], r[1], c[6:], r[2], r[3], '', p) for c, r, p in zip(Ci, z['radii'], map(str, z['parts']))] for Ci in z['cones']]
    else:
        P = [dress(TABLE[e['species']], dict(zip(JN, x))) for x in X]
    O = [dict(name=o['name'], radius=o['radius'], at=z[o['path']] if 'path' in o else np.repeat(np.array(o['points'], float)[None], n, 0)) for o in e.get('objects', [])]
    by = {o['name']: o for o in O}
    for w in e.get('needs', []):
        if w not in by:
            why.add('object missing', w)
    how = spread(e['balance'], n, 'how')
    touch = {k: spread([c for c in e['contacts'] if c['limb'] == k], n, 'touches') for k in (*LIMBS, 'rump')}
    bears = {k: spread([c for c in e['contacts'] if c['limb'] == k], n, 'weight') for k in (*LIMBS, 'rump')}
    if None in how or not e['contacts']:
        why.add('not described', 'contacts or balance are not given for every picture')
    unknown = {t for v in touch.values() for t in v} - {None, 'ground', 'own shin', 'own side', *by}
    if unknown:
        why.add('object missing', f'touches {", ".join(sorted(unknown))}, which is not there')
    seg, part = segments(P[0]), np.array([p[8] for p in P[0]])
    rest = np.flatnonzero(~np.isin(part, list(LIMBS.values())))
    com, hull, out, cones, seen = [], [], [], [], {}
    see = lambda kind, what, i, v=0.: seen.setdefault((kind, what), []).append((i, v))
    for i in range(n):
        C = Cones(P[i])
        cones.append(np.concatenate([C.a / UNIT, C.b / UNIT, C.lat * 32000], 1))
        c, base = balance(C, seg)[0], []
        for k, g in LIMBS.items():
            to, I = touch[k][i], np.flatnonzero(part == g)
            if to is None or to in unknown:
                continue
            skin = C.outer(I)
            if to == 'ground':
                gap = skin[:, 2].min()
                if bears[k][i] and gap <= COAT:
                    base.append(skin[skin[:, 2] < max(COAT, gap + .002)])
            elif to in by:
                o = by[to]
                gap = from_object(C, I, o['at'][i], o['radius'])
                if o['at'].shape[1] > 1 and gap < -COAT:
                    see('no grip', f'the {to} runs through the {k} instead of lying in it', i)
                elif o['at'].shape[1] > 1 and (girth := around(C, I, o['at'][i], o['radius'])) <= 180:
                    see('no grip', f'{k} does not close around the {to}, it lies against {{:.0f}} degrees of it', i, girth)
            else:
                own = np.flatnonzero(np.array([m in ('shank', 'thigh') and d == g[0] for m, d in zip(*seg)]) if to == 'own shin' else part == 'trunk')
                skin2, deep = C.outer(own), C.inside(own, skin)
                gap = -max(np.linalg.norm(skin2 - x, axis=1).min() for x in skin[deep]) if deep.any() else np.sqrt(((skin[:, None] - skin2[None])**2).sum(2).min())
            if abs(gap) > COAT:
                see('contact', f'{k} {{:.1f}} cm {"away from" if gap > 0 else "inside"} the {to}', i, 100 * abs(gap))
        body = C.skin(rest)
        if touch['rump'][i]:
            p = body[[m for m, j in enumerate(rest) if part[j] == 'trunk']].reshape(-1, 3)
            if p[:, 2].min() > COAT:
                see('contact', 'rump {:.1f} cm away from the ground', i, 100 * p[:, 2].min())
            base.append(p[p[:, 2] < COAT])
        low = body[..., 2].min(1)
        if low.min() < -COAT:
            see('body in an object', f'{seg[0][rest[low.argmin()]]} {{:.1f}} cm in the ground', i, -100 * low.min())
        for o in O:
            g, w = min((from_object(C, np.array([j]), o['at'][i], o['radius']), seg[0][j]) for j in rest)
            if g < -COAT:
                see('body in an object', f'{w} {{:.1f}} cm in the {o["name"]}', i, -100 * g)
        H = outline(np.concatenate(base)) if base and sum(map(len, base)) else np.zeros((0, 2))
        com.append(c), hull.append(H), out.append(beyond(c[:2], H)[0] if len(H) else np.inf)
    s = -1
    for i in range(n + 1):  # an ape that stands still
        bad = i < n and how[i] == 'still' and out[i] > LEAN[0]
        s = i if bad and s < 0 else s
        if not bad and s >= 0:
            if (i - s) / fps > LEAN[1]:
                w = np.array(out[s:i])
                why.add('balance', f'{"stands on nothing" if np.isinf(w).any() else f"balance point up to {100 * w.max():.0f} cm outside what it stands on"}, {s / fps:.1f} to {i / fps:.1f} s')
            s = -1
    for (kind, text), v in seen.items():
        worst = min(v, key=lambda x: x[1]) if kind == 'no grip' else max(v, key=lambda x: x[1])
        why.add(kind, f'{text.format(worst[1])}, {len(v)} of {n} pictures')
    t, hs, one = np.arange(n) / fps, X[:, [JN.index(j) for j in ('l_hip', 'r_hip', 'l_shoulder', 'r_shoulder')]].mean(1), P[0]
    path = np.stack([np.polyval(np.polyfit(t, hs[:, k], min(3, n - 1)), t) for k in (0, 1)], 1)  # what the camera follows: the way, not the swing
    up = np.polyval(np.polyfit(t, hs[:, 2], 1), t)
    up = up - up[0] if abs(up[-1] - up[0]) > .5 else 0 * up
    flat = lambda x: np.round(x, 4).tolist()
    return X, dict(n=n, fps=fps, cones=ints(cones), joints=ints(X / UNIT), parts=part.tolist(), size=[[round(p[k], 5) for k in (2, 3, 5, 6)] for p in one], com=flat(np.array(com)), hull=[flat(h) for h in hull], holds=[h == 'holds' for h in how],
                   follow=flat(np.c_[path, up]), objects=[dict(name=o['name'], radius=o['radius'], at=flat(o['at'] if 'path' in e['objects'][k] else o['at'][:1])) for k, o in enumerate(O)])


def physics(f, n, com, why):
    """Verdict of moves_physics.py; returns what it measured against published numbers."""
    if not f.exists():
        return why.add('no physics check', f'{f.name} does not exist')
    d = json.loads(f.read_text())
    words = [x if isinstance(x, str) else x['text'] for x in d.get('findings', [])]
    bad = [w for w in words if not (w.startswith('note:') and not re.search(NOTES, w)) and w != 'nothing impossible found' and 'a true flight' not in w]
    fails = d.get('summary', {}).get('fails', [])
    if 'summary' not in d or 'findings' not in d:
        why.add('no physics check', f'{f.name} has no verdict')
    if fails or not d.get('summary', {}).get('possible', False):
        why.add('physics', 'fails: ' + (', '.join(fails) or 'not possible'))
    for w in bad:
        why.add('physics', w)
    at = d.get('series', {}).get('balance_point') or []
    if len(at) != n:
        why.add('physics check of other pictures', f'{len(at)} pictures checked, the movement has {n}')
    elif np.linalg.norm(np.array(at, float) - com, axis=1).max() > .08:  # its weights are per species, ours the chimpanzee's
        why.add('physics check of other pictures', 'its balance point is somewhere else')
    return d


WORDS = dict(speed='Speed', stride_time='Time for a stride', stride_length='Length of a stride', ground_share_foot='Share of the stride a foot is on the ground', ground_share_hand='Share of the stride a hand is on the ground', air_time='Time in the air',
             jump_rise='Height of the jump', beats_per_second_both_hands='Beats a second')
UNITS = {'m/s': ' metres a second', 's': ' seconds', 'm': ' metres', 'share of stride': '', '1/s': ''}


def published(d):
    """Plain sentences from the physics file's `against_published`."""
    out = []
    for x in d.get('against_published', []):
        m = re.match(r'(.+?) ([\d.]+) (.+?), published ([\d.]+)-([\d.]+) (.+?) \((.+)\)(: \w+)?$', x)
        k = m and m[1].replace(' ', '_')
        if k in WORDS and m[3] in UNITS and m[3] == m[6]:
            out.append(f'{WORDS[k]}: {m[2]}{UNITS[m[3]]}. Measured on real animals: ' + (m[4] if m[4] == m[5] else f'{m[4]} to {m[5]}') + f' ({m[7]}).')
    return out


def project(cam, p):
    v = (p - np.array(cam['position'])) @ np.stack([cam[k] for k in ('right', 'up', 'back')], 1)
    return np.stack([cam['centre'][0] - cam['focal'] * v[..., 0] / v[..., 2], cam['centre'][1] + cam['focal'] * v[..., 1] / v[..., 2]], -1), -v[..., 2]


def picture(e, where, X, why):
    """Start picture, its camera and marked joints at the picture's size, and how far the joints lie from the marks."""
    src, f = e.get('picture_source') or {}, e.get('start_picture')
    im = cv2.imread(str(where / f)) if f else None
    if im is None:
        return why.add('no real start picture', 'no picture'), None, None
    if src.get('real') is not True:
        why.add('no real start picture', f'made by {src.get("maker") or "nobody knows whom"}, not a photograph or film of a living ape')
    elif not all(src.get(k) for k in ('url', 'maker', 'licence', 'kind')):
        why.add('no real start picture', 'page, maker or licence of the picture is not given')
    if not e.get('camera'):
        return why.add('start picture not fitted', 'no camera'), None, None
    k = min(1, 1600 / max(im.shape[:2]))
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
    h, w = im.shape[:2]
    c, sc = dict(e['camera']), w / e['camera']['size'][0]
    if abs(h - sc * c['size'][1]) > 2:
        why.add('start picture not fitted', 'camera belongs to a picture of another shape')
    c.update(focal=c['focal'] * sc, centre=[v * sc for v in c['centre']], size=[w, h])
    px, depth = project(c, X[0])
    fit, marks = None, {}
    if e.get('marks') and (where / e['marks']).exists():
        m = json.loads((where / e['marks']).read_text())
        marks = {j: np.array(v, float) * w / m['size'][0] for j, v in m['joints'].items() if v}
    if len(marks) < FIT[2]:
        why.add('start picture not fitted', f'{len(marks)} joints marked on it, at least {FIT[2]} needed')
    else:
        J = dict(zip(A.JOINTS, X[0]))
        trunk = c['focal'] * np.linalg.norm(J['l_hip'] + J['r_hip'] - J['l_shoulder'] - J['r_shoulder']) / 2 / np.mean([depth[A.JOINTS.index(j)] for j in ('l_hip', 'r_hip', 'l_shoulder', 'r_shoulder')])
        d = {j: float(np.linalg.norm(px[A.JOINTS.index(j)] - v) / trunk) for j, v in marks.items()}
        fit = dict(mean=round(float(np.mean(list(d.values()))), 4), worst=round(max(d.values()), 4), joint=max(d, key=d.get), marks=len(d))
        if fit['mean'] > FIT[0] or fit['worst'] > FIT[1]:
            why.add('start picture not fitted', f'joints {100 * fit["mean"]:.1f} % of the trunk length off on average, {fit["joint"]} {100 * fit["worst"]:.1f} %')
    return im, dict(**c, marks=[v.round(1).tolist() for v in marks.values()]), fit


def main():
    a = [x for x in sys.argv[1:] if x != '--test']
    test, work = '--test' in sys.argv, ROOT / 'artifacts/ape-movement'
    real = work / 'movements', work / 'page', work / 'physics'
    where, out, phys = map(Path, a or real)
    if test and (not a or out.resolve() == real[1].resolve()):
        raise SystemExit('--test needs its own ENTRIES, OUT and PHYSICS_DIR')
    if out.exists() and not (out / 'moves.json').exists() and any(out.iterdir()):
        raise SystemExit(f'{out} holds other files')
    index, held, seen, new = [], [], {}, {'index.html', 'moves.json'}
    files = {}
    for f in sorted(where.glob('*.json')):
        e, why = json.loads(f.read_text()), Why()
        if 'motion' not in e:
            continue  # a marks file
        assert e['id'] == f.stem and re.fullmatch(r'[a-z0-9-]+', e['id']), f'{f}: id and file name differ'
        X, data = motion(e, where, why)
        d = physics(Path(e['physics']) if e.get('physics') else phys / f'{e["id"]}.json', len(X), np.array(data['com']), why) or {}
        im, cam, fit = picture(e, where, X, why)
        key = e['species'], e['move']
        if key in seen and not why:
            why.add('twice', f'the same movement as {seen[key]}')
        print(f'{e["id"]:28}', 'ready' if not why else 'held back: ' + ', '.join(why), flush=True)
        if why:
            held.append((e, why))
        if why and not test or im is None or cam is None:
            continue
        seen[key] = e['id']
        src = e['picture_source']
        files[f'moves/{e["id"]}.json'] = json.dumps(dict(**data, camera=cam), separators=(',', ':')).encode()
        files[f'pictures/{e["id"]}.jpg'] = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()
        passed = 'Test build. Nothing here has passed.' if test else (f'Checked and passed: balance, every hand and foot on what it touches, {"grip, " if any(data["holds"]) else ""}nothing cutting into the body, forces, and the start picture. '
                                                                      f'Its joints lie {100 * fit["mean"]:.0f} % of the trunk\'s length from the marked ones on average.')
        index.append(dict(id=e['id'], title=e['title'], species=e['species'], pictures=len(X), fps=e['fps'], passed=passed, published=published(d), fit=fit, source={k: src.get(k) for k in ('url', 'maker', 'licence', 'kind')}, test=test))
    files['moves.json'] = ('[' + ',\n'.join(json.dumps(i) for i in index) + ']').encode()
    files['index.html'] = (HERE / 'index.html').read_bytes()
    for g in out.rglob('*'):  # what an earlier export left here must not be published with this one
        if g.is_file() and g.relative_to(out).as_posix() not in files:
            if g.relative_to(out).parts[0] not in ('moves', 'pictures'):
                raise SystemExit(f'{g} is not from this export')
            g.unlink()
    for n, b in files.items():
        (out / n).parent.mkdir(parents=True, exist_ok=True)
        (out / n).write_bytes(b)
    kinds = Counter(k for _, why in held for k in why)
    T = [f'{len(index)} on the page, {len(held)} held back.', '', '| reason | movements |', '|---|---|', *(f'| {k} | {v} |' for k, v in kinds.most_common()), '', '| movement | reason | what |', '|---|---|---|',
         *(f'| {e["id"]} | {k} | {"; ".join(v)} |' for e, why in held for k, v in why.items())]
    log = out.with_name(out.name + '-held-back.md')
    log.write_text('\n'.join(T) + '\n')
    print('\n'.join(T[:4 + len(kinds)]), f'\nwhat exactly: {log}\npublish: {out}, {len(files)} files, {sum(map(len, files.values())) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
