"""A landscape of whole apes: size, joints, a class of motor in every place, a frame that grows with its load; what each weighs, costs and can do. Rough on purpose.

No ape is the starting point. The torque of a joint is a sum over places: weight there (kg) x what a kg there costs this joint in this moment of this movement (loads()).
Size: everything scales in proportion and the movement is played at equal Froude number, so torque per kg grows with length, joint speed falls with its square root.
Frame (frame()): cover ~ length^2, load-bearing parts ~ length x (load / today's load)^(2/3) (constant stress in bending), battery ~ weight x speed, electronics nearly fixed.
Today's body (ape0-chimp, 2.78 kg without the 20 motors; robot/body/assembly bom.json: 0.47 kg load-bearing parts, 9 cells of 21700) sets the constants; the split of the rest is an estimate.

PARKED (owner, 2026-12-29; Idle T-zwyeyv, guide: "How to continue" in docs/research/ape-space.md): the calculation is kept, the movements fed into it so far are outdated. To go on, write proper movements to DIR/motions.pkl and run the four steps below; nothing in here names a
movement. motions.pkl is a pickled dict (movement, performer, speed) -> movement on the body, for every speed in KS:
    q, v, a   frames x positions / speeds / accelerations of ape0-rigid.xml (floating base first), in the performer's own time
    touch     per frame {'l_toe', 'r_toe', 'l_hand', 'r_hand', 'seat'} -> 'floor', '' (free), for hands also 'grip', for toes also 'pole'
    rt        time scale: at speed k the robot plays the movement k / rt times as fast
    off       frames x 3, how far the body was moved for balance (zeros if not at all)

DIR is artifacts/design-space/map unless --work says otherwise (not in Git); the body is artifacts/robot/model/ape0-chimp unless --model does.

    .venv-control/bin/python -B robot/design_space/robot_map.py loads [--moves NAME ...]     DIR/motions.pkl -> DIR/loads.pkl
    .venv-control/bin/python -B robot/design_space/robot_map.py apes [--tries N] [--resume]  -> DIR/apes.pkl
    .venv-control/bin/python -B robot/design_space/robot_map.py check                        random apes calculated in full against the sum over places -> DIR/check.json
    .venv-control/bin/python -B robot/design_space/robot_map.py web                          -> DIR/page/{index.html, data.json}, all that is published
"""
import argparse
import json
import pickle
import shutil
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

import torques as N

DATA = N.B.ROOT / 'artifacts/design-space/map'
MODEL = N.B.ROOT / 'artifacts/robot/model/ape0-chimp'

OUTDATED = True  # the movements; the page says so on top. False once proper ones are in motions.pkl
KS = (.3, .5, .7, 1., 1.3)
G = N.LOWER + N.UPPER
IDX = [[N.JOINTS.index(f'{S}_{g}') for S in 'RL'] for g in G]
PLACES = ('trunk', 'limbs', *G)  # trunk = torso, neck, head without motors; limbs = arms and legs without motors; then a pair of motors at each joint
SIZES = (30, 35, 40, 45, 50, 55, 60, 65, 70)  # cm standing
# joints a simpler ape leaves out (left and right)
WITHOUT = ((), ('ankle_roll',), ('hip_yaw',), ('shoulder_yaw',), ('ankle_roll', 'hip_yaw'), ('ankle_roll', 'shoulder_yaw'), ('hip_yaw', 'shoulder_yaw'), ('ankle_roll', 'hip_yaw', 'shoulder_yaw'),
           ('ankle_roll', 'hip_yaw', 'hip_roll'), ('ankle_roll', 'hip_yaw', 'hip_roll', 'shoulder_yaw'))
BEND_FREE = 25.  # deg: a movement that turns a joint through more than this cannot do without it
KG0, MOTORS0 = 4.486, 1.709
BEAR, CELLS, ELECTRONICS = .47, .63, .60  # kg today: load-bearing parts, battery, electronics with neck motors and cameras
WIDTHS = (45., 60., 75., 90.)  # mm in a 50 cm ape, in proportion to size: how wide a motor may be. Nobody has checked what fits, so it is a dimension of the map; nothing above the last is tried
WIDE = WIDTHS[-1]
PACK = 2.5  # times today's weight per volume (4.49 kg at 50 cm); nothing denser is tried
N.MIN_NM, N.MAX_USD, N.MAX_G = .3, 300., 700.  # wider than the motor study: small apes can use weaker motors, big ones heavier


def motors():
    wide, _ = N.survey()
    out = {k: m for k, m in N.motors().items() if k in N.RELEVANT}
    out.update({k: m for k, m in wide.items() if k not in out})
    return {k: dict(m, width=N.RELEVANT.get(k) or m['width']) for k, m in out.items() if m['price_usd'] and k not in ('hiwonder-htd-35h', 'hiwonder-htd-45h')}


# classes by a typical member; each class takes the middle value of its members in torque, speed, weight, price and width, so no single data sheet decides
CLASSES = {'feetech-hl2909-c001': 'Tiny cheap servo', 'robotis-xc330-m288-t': 'Tiny brand servo', 'hiwonder-hts-21h': 'Small weak servo', 'c047': 'Small cheap servo', 'robotis-xc430-w240': 'Small brand servo', 'sts3250': 'Medium servo',
           'ocservo-ocs-851bla': 'Strong light servo', 'feetech-st3025-c001': 'Fast light servo', 'ak40-10': 'Small fast gear motor', 'hiwonder-htd-85h': 'Heavy slow servo', 'makiina-38': 'Very strong slow motor', 'ak45-10': 'Medium gear motor', 'RobStride RS00': 'Large fast gear motor'}


def classes(mot):
    """Motors grouped by torque, speed and weight, price and width counting less (Ward clusters of the logarithms): name -> (middle values, members)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    ids = list(mot)
    keys = ('peak', 'w0', 'mass_kg', 'price_usd', 'width')
    X = np.log([[mot[i][k] for k in keys] for i in ids]) * (1, 1, 1, .6, .6)
    c = fcluster(linkage(X, 'ward'), len(CLASSES), 'maxclust')
    out = {}
    for i, n in CLASSES.items():
        ms = [m for m, q in zip(ids, c) if q == c[ids.index(i)]]
        assert n not in out and not any(set(ms) & set(v[1]) for v in out.values()), f'{i}: the clusters changed, name them again'
        parts = {n: ms}
        if max(mot[m]['width'] for m in ms) > 72. and n.startswith('Large'):  # half of them fit a 50 cm ape, half do not
            parts = {n + ', slim': [m for m in ms if mot[m]['width'] <= 60.], n + ', wide': [m for m in ms if mot[m]['width'] > 60.]}
        for name, q in parts.items():
            out[name] = {k: float(np.median([mot[m][k] for m in q])) for k in (*keys, 'inertia', 'friction')}, q
    return dict(sorted(out.items(), key=lambda t: t[1][0]['mass_kg']))


# ---------------------------------------------------------------- loads

def bodies(D):
    """Frame mass of every link: the model's mass without today's motors."""
    mot, m = N.motors(), D.m
    f = {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)}
    for j in N.JOINTS:
        g, jid = j[2:], m.joint(j).id
        b = m.jnt_bodyid[jid] if g in N.CASE_IN_CHILD else m.body_parentid[m.jnt_bodyid[jid]]
        f[m.body(b).name] -= mot[N.TODAY[g]]['mass_kg']
    return f


def split(D):
    f = bodies(D)
    trunk = sum(v for k, v in f.items() if k[1] != '_')
    return trunk, sum(f.values()) - trunk


def dyn(xml, mass):
    """The 50 cm body with these masses (kg per place)."""
    D = N.Dyn(xml)
    f, base = bodies(D), dict(zip(('trunk', 'limbs'), split(D)))
    for i in range(1, D.m.nbody):
        n = D.m.body(i).name
        k = f[n] / D.m.body_mass[i] * (mass[0] / base['trunk'] if n[1] != '_' else mass[1] / base['limbs'])
        k = max(k, 1e-3)
        D.m.body_mass[i] *= k
        D.m.body_inertia[i] *= k
    for j in N.JOINTS:
        D.add(j, mass[2 + G.index(j[2:])] / 2, j[2:] in N.CASE_IN_CHILD)
    mujoco.mj_setConst(D.m, D.d)
    mujoco.mj_forward(D.m, D.d)
    D.mg = float(D.m.body_subtreemass[1]) * N.G
    return D


_S = {}


def _start(xml, mos):
    f = split(N.Dyn(xml))
    mid = np.array([*f, *([.2] * 10)])
    _S.update(xml=xml, mos=mos, mid=mid, D=[dyn(xml, mid + s * d) for d in np.diag(.15 * mid) for s in (1, -1)])


def _load(key):
    x = [N.solve(D, _S['mos'][key], key[2]) for D in _S['D']]
    cost = np.stack([(a['tau'] - b['tau']) / (.3 * m) for a, b, m in zip(x[::2], x[1::2], _S['mid'])], -1)  # frames x joints x places, N m per kg at 50 cm
    return key, dict(cost=cost.astype(np.float32), w=x[0]['w'].astype(np.float32), acc=x[0]['acc'].astype(np.float32))


def motions(work, names):
    mos = {k: v for k, v in pickle.loads((work / 'motions.pkl').read_bytes()).items() if (not names or k[0] in names) and k[2] in KS}
    for mv in names or {k[0] for k in mos}:
        lacks = set(KS) - {k[2] for k in mos if k[0] == mv}
        if lacks:
            raise SystemExit(f'motions.pkl: {mv} is missing at speed {sorted(lacks)}')
    return mos


def loads(a):
    xml = str(a.model / 'ape0-rigid.xml')
    mos = motions(a.work, a.moves)
    names = a.moves or list(dict.fromkeys(k[0] for k in mos))
    turn = {}
    D = N.Dyn(xml)
    for (mv, _, k), mo in mos.items():
        if k == 1.:
            q = np.degrees(mo['q'][:, 7:][:, D.dof - 6])
            r = np.percentile(q, 97, 0) - np.percentile(q, 3, 0)
            turn[mv] = np.maximum(turn.get(mv, 0), [r[i].max() for i in IDX])
    with Pool(a.jobs, _start, (xml, mos)) as pool:
        out = dict(pool.imap_unordered(_load, sorted(mos)))
    (a.work / 'loads.pkl').write_bytes(pickle.dumps(dict(moves=names, loads=out, turn=turn, frame=split(D))))
    for mv in names:
        print(mv, dict(zip(G, turn[mv].round())))


# ---------------------------------------------------------------- an ape

class Space:
    def __init__(self, work):
        d = pickle.loads((work / 'loads.pkl').read_bytes())
        self.moves, self.turn, self.frame0 = d['moves'], d['turn'], d['frame']
        real = motors()
        self.classes = classes(real)
        self.ids = [*self.classes, *dict.fromkeys(N.TODAY.values())]  # today's own motors only for today's ape
        self.mot = {**{n: v for n, (v, _) in self.classes.items()}, **real}
        c = lambda k: np.array([self.mot[m][k] for m in self.ids], float)  # noqa: E731
        self.peak, self.w0, self.kg, self.usd, self.J, self.fr, self.wide = map(c, ('peak', 'w0', 'mass_kg', 'price_usd', 'inertia', 'friction', 'width'))
        self.peak0 = np.array([N.motors()[N.TODAY[g]]['peak'] for g in G])
        # per movement and speed: all frames of all apes that do it, both sides one after the other; cuts = where each track starts
        self.track = {}
        for mv in self.moves:
            for k in KS:
                x = [v for key, v in d['loads'].items() if key[0] == mv and key[2] == k]
                for j, i in enumerate(IDX):
                    cost = np.concatenate([v['cost'][:, s] for v in x for s in i])
                    w, acc = (np.concatenate([v[n][:, s] for v in x for s in i]) for n in ('w', 'acc'))
                    n = [len(v['w']) for v in x for _ in i]
                    self.track[mv, k, j] = cost, w, acc, np.r_[0, np.cumsum(n)[:-1]], np.ceil((1 - N.COVER) * (np.array(n) - 1))

    def able(self, mv, k, j, mass, L, ms):
        """Which of the motors ms (numbers) manage joint j."""
        cost, w, acc, cuts, miss = self.track[mv, k, j]
        w, tau = w / np.sqrt(L), L * (cost @ mass)
        t = tau + np.outer(self.J[ms], acc / L) + np.outer(self.fr[ms], np.tanh(w / .05))
        a = np.abs(w)
        have = np.where(t * w > 0, self.peak[ms, None] * (1 - a / self.w0[ms, None]), self.peak[ms, None])
        bad = (np.abs(t) > have) | (a > self.w0[ms, None])
        return (np.add.reduceat(bad, cuts, axis=1) <= miss).all(1)

    def weigh(self, L, pick, heavy=1.):
        """Weight per place (kg) and total, solved for the body's own weight. pick: motor numbers, -1 = no joint. heavy: factor on everything that is not a motor."""
        on = pick >= 0
        kg = np.where(on, self.kg[pick], 0.)
        peak = np.where(on, self.peak[pick], 0.)
        cover = sum(self.frame0) - BEAR - CELLS - ELECTRONICS
        limb = self.frame0[1] / (cover + BEAR)  # share of cover and load-bearing parts that sits in arms and legs
        M = KG0 * L**2
        for _ in range(60):
            bear = BEAR * L * np.mean(np.maximum(peak / self.peak0, M * L / KG0)**(2 / 3))
            trunk = (.4 + .6 * L) * ELECTRONICS + CELLS * M / KG0 * np.sqrt(L) + (1 - limb) * (cover * L**2 + bear)
            limbs = limb * (cover * L**2 + bear)
            new = heavy * (trunk + limbs) + 2 * kg.sum()
            if abs(new - M) < 1e-4:
                break
            M = new
        return np.r_[heavy * trunk, heavy * limbs, 2 * kg], new

    def can(self, mv, without):
        return all(self.turn[mv][G.index(g)] <= BEND_FREE for g in without)

    def abilities(self, L, pick, without, heavy=1.):
        """Fastest speed of each movement in %, 0 = not at 30%, -1 = needs a joint it does not have."""
        mass, M = self.weigh(L, pick, heavy)
        js = [j for j in range(10) if pick[j] >= 0]
        out = []
        for mv in self.moves:
            if not self.can(mv, without):
                out.append(-1)
                continue
            out.append(max((round(100 * k) for k in KS if all(self.able(mv, k, j, mass, L, pick[j:j + 1])[0] for j in js)), default=0))
        return out, mass, M

    def design(self, L, without, want, pool, per_kg):
        """Cheapest motors (price + per_kg x weight) from the pool that do what is wanted: {movement: speed}. The body gets heavier with them, so repeat until it holds. None if nothing does."""
        pool = pool[self.wide[pool] <= WIDE * L]
        if not len(pool) or any(not self.can(mv, without) for mv in want):
            return None
        value = self.usd[pool] + per_kg * self.kg[pool]
        pool = pool[np.argsort(value, kind='stable')]
        js = [j for j, g in enumerate(G) if g not in without]
        pick = np.full(10, -1)
        pick[js] = pool[0]
        at = np.zeros(10, int)
        for _ in range(40):
            mass, M = self.weigh(L, pick)
            if M > 25:
                return None
            moved = False
            for j in js:
                left = np.arange(at[j], len(pool))
                for mv, k in want.items():
                    left = left[self.able(mv, k, j, mass, L, pool[left])] if len(left) else left
                if not len(left):
                    return None
                if left[0] != at[j]:
                    at[j], moved = left[0], True
                    pick[j] = pool[at[j]]
            if not moved:
                return pick
        return None


# ---------------------------------------------------------------- many apes

def _init(work):
    _S['space'] = Space(work)


def _try(seed):
    """One random wish: a size, a set of joints, some movements at some speeds, a choice of motor classes on the shelf, what a kilogram is worth in dollars."""
    S, r = _S['space'], np.random.default_rng(seed)
    L, without = SIZES[r.integers(len(SIZES))] / 50, WITHOUT[r.integers(len(WITHOUT))]
    moves = [mv for mv in S.moves if S.can(mv, without)]
    share = r.uniform(.1, 1)
    top = r.integers(1, len(KS) + 1)
    want = {mv: KS[r.integers(top)] for mv in moves if r.random() < share}
    n = len(S.classes)
    pool = np.arange(n) if r.random() < .4 else r.choice(n, r.integers(1, n), replace=False)
    pool = pool[S.wide[pool] <= r.choice(WIDTHS) * L]
    pick = S.design(L, without, want, pool, r.choice([0, 100, 300, 1000, 5000]))
    if pick is None:
        return L, without, None
    does, mass, M = S.abilities(L, pick, without)
    if M > PACK * KG0 * L**3:
        return L, without, None
    return L, without, (tuple(int(p) for p in pick), tuple(does), tuple(S.abilities(L, pick, without, 1.3)[0]), round(M, 3), round(float(mass[2:].sum()), 3))


def _vary(job):
    """A found ape with one or two motors, the size or the set of joints changed."""
    S, r = _S['space'], np.random.default_rng(job[0])
    H, without, pick = job[1]
    pick, n = np.array(pick), len(S.classes)
    what = r.random()
    if what < .15:
        H = SIZES[np.clip(SIZES.index(H) + r.choice((-1, 1)), 0, len(SIZES) - 1)]
    elif what < .25:
        without = WITHOUT[r.integers(len(WITHOUT))]
    else:
        js = [j for j in range(10) if pick[j] >= 0]
        for j in r.choice(js, r.integers(1, 4), replace=False):
            pick[j] = r.integers(n)
        if r.random() < .3:  # fewer classes: one takes over another's places
            x, y = r.choice(np.unique(pick[pick >= 0]), 2)
            pick[pick == x] = y
    for j, g in enumerate(G):
        pick[j] = -1 if g in without else pick[j] if pick[j] >= 0 else r.integers(n)
    L = H / 50
    if (S.wide[pick[pick >= 0]] > WIDE * L).any():
        return L, without, None
    does, mass, M = S.abilities(L, pick, without)
    if M > PACK * KG0 * L**3 or max(does) <= 0:
        return L, without, None
    return L, without, (tuple(int(p) for p in pick), tuple(does), tuple(S.abilities(L, pick, without, 1.3)[0]), round(M, 3), round(float(mass[2:].sum()), 3))


def row(S, H, w, pick, does, heavy, M, motor_kg):
    on = [p for p in pick if p >= 0]
    return H, WITHOUT.index(w), pick, round(sum(2 * S.usd[p] for p in on)), M, len(set(on)), int(np.searchsorted(WIDTHS, max(S.wide[p] for p in on) / H * 50 - 1e-6)), int(all(h > 0 for x, h in zip(does, heavy) if x > 0)), does


def apes(a, rounds=12):
    S, got, tried, fail, first = Space(a.work), {}, 0, 0, 0
    if a.resume:
        d = pickle.loads((a.work / 'apes.pkl').read_bytes())
        got, tried, fail, first = d['apes'], d['tries'], d['fail'], 1
    with Pool(a.jobs, _init, (a.work,)) as pool:
        for n in range(first, rounds + 1):
            if n:
                best = thin([row(S, *k, *v) for k, v in got.items() if any(x > 0 for x in v[0]) and v[2] <= PACK * KG0 * (k[0] / 50)**3])
                r = np.random.default_rng(tried)
                jobs = [(tried + i, (b[0], WITHOUT[b[1]], b[2])) for i, b in enumerate(best[q] for q in r.integers(len(best), size=a.tries))]
            for L, w, x in pool.imap_unordered(_vary, jobs, chunksize=50) if n else pool.imap_unordered(_try, range(a.tries), chunksize=20):
                tried += 1
                if x is None:
                    fail += not n
                else:
                    got[round(50 * L), w, x[0]] = x[1:]
            print(n, len(got), len(best) if n else '', flush=True)
            (a.work / 'apes.pkl').write_bytes(pickle.dumps(dict(apes=got, tries=tried, wishes=a.tries, fail=fail)))


def _full(job):
    """The same abilities with the whole body calculated in full."""
    S, xml, mos = _S['space'], _S['xml'], _S['mos']
    H, without, pick = job
    L, pick = H / 50, np.array(pick)
    does, mass, M = S.abilities(L, pick, without)
    D, out = dyn(xml, np.maximum(mass, 1e-3)), []
    for m, mv in enumerate(S.moves):
        if does[m] < 0:
            out.append(-1)
            continue
        best = 0
        for k in KS:
            fine = True
            for key, mo in mos.items():
                if key[0] != mv or key[2] != k or not fine:
                    continue
                x = N.solve(D, mo, k)
                w, tau, acc = x['w'] / np.sqrt(L), x['tau'] * L, x['acc'] / L
                for j, i in enumerate(IDX):
                    if pick[j] >= 0:
                        p = pick[j]
                        for s in i:
                            t = tau[:, s] + S.J[p] * acc[:, s] + S.fr[p] * np.tanh(w[:, s] / .05)
                            a = np.abs(w[:, s])
                            have = np.where(a > S.w0[p], 0, np.where(t * w[:, s] > 0, S.peak[p] * (1 - a / S.w0[p]), S.peak[p]))
                            fine &= (np.abs(t) > have).sum() <= np.ceil((1 - N.COVER) * (len(t) - 1))
            if fine:
                best = round(100 * k)
        out.append(best)
    return job, does, out, M


def _start_full(work, xml, mos):
    _S.update(space=Space(work), xml=xml, mos=mos)


def check(a, n=120):
    got = pickle.loads((a.work / 'apes.pkl').read_bytes())['apes']
    keys = list(got)
    pick = [keys[i] for i in np.random.default_rng(1).choice(len(keys), n, replace=False)]
    names = pickle.loads((a.work / 'loads.pkl').read_bytes())['moves']
    mos = motions(a.work, names)
    with Pool(a.jobs, _start_full, (a.work, str(a.model / 'ape0-rigid.xml'), mos)) as pool:
        rows = list(pool.imap_unordered(_full, pick))
    A, B = (np.array([r[i] for r in rows]) for i in (1, 2))
    step = {v: i for i, v in enumerate((-1, 0, 30, 50, 70, 100, 130))}
    d = np.vectorize(step.get)(A) - np.vectorize(step.get)(B)
    has = A >= 0
    rep = dict(apes=n, same=float((d[has] == 0).mean()), one_step=float((np.abs(d[has]) == 1).mean()), more=float((np.abs(d[has]) > 1).mean()), too_kind=float((d[has] > 0).mean()), too_strict=float((d[has] < 0).mean()),
               by_move={mv: [float((d[has[:, i], i] == 0).mean()), int(np.abs(d[has[:, i], i]).max())] for i, mv in enumerate(names)})
    (a.work / 'check.json').write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps(rep, indent=1))


def thin(rows):
    """Leave out apes that another one of the same size and joints equals or beats in everything (price, weight, classes of motor, width of the widest motor, frame reserve, every movement), price to 4% and weight to 3%: best values are that exact."""
    keep = []
    group = {}
    near = np.r_[1.04, 1.03, np.ones(3 + len(rows[0][8]))]
    for r in rows:
        group.setdefault((r[0], r[1]), []).append(r)
    for rs in group.values():
        X = np.array([[r[3], r[4], r[5], r[6], -r[7], *(-x for x in r[8])] for r in rs], float)
        order = np.lexsort((X[:, 1], X[:, 0]))
        X = X[order]
        kept = np.zeros((0, X.shape[1]))
        for i, x in zip(order, X):
            if not (kept <= x * near).all(1).any():
                kept = np.vstack([kept, x])
                keep.append(rs[i])
    return keep


def web(a):
    """data.json: one list per column over all apes kept, plus today's ape, the motors and how good the rough sum is."""
    import motor_tables as T
    S = Space(a.work)
    d = pickle.loads((a.work / 'apes.pkl').read_bytes())
    rows = [row(S, *k, *v) for k, v in d['apes'].items()]
    rows = thin([r for r in rows if any(x > 0 for x in r[8]) and r[4] <= PACK * KG0 * (r[0] / 50)**3])
    pick = np.array([S.ids.index(N.TODAY[g]) for g in G])
    does, mass, M = S.abilities(1., pick, ())
    now = row(S, 50, (), tuple(int(p) for p in pick), tuple(does), tuple(S.abilities(1., pick, (), 1.3)[0]), round(float(M), 2), 0)
    used = sorted({p for r in [*rows, now] for p in r[2] if p >= 0})
    at = {p: i for i, p in enumerate(used)}
    at[-1] = -1
    cols = lambda rs: dict(size=[r[0] for r in rs], without=[r[1] for r in rs], motors=[[at[p] for p in r[2]] for r in rs], usd=[r[3] for r in rs], kg=[round(float(r[4]), 2) for r in rs], kinds=[r[5] for r in rs], wide=[r[6] for r in rs], safe=[r[7] for r in rs], does=[list(r[8]) for r in rs])  # noqa: E731
    out = dict(apes=cols(rows), today=cols([now]), outdated=OUTDATED, moves=[T.name(m) for m in S.moves], joints=[T.name(g) for g in G], sizes=SIZES, widths=WIDTHS, kg0=KG0, without=[[T.name(g) for g in w] for w in WITHOUT],
               motors=[dict(label=S.ids[p] if S.ids[p] in S.classes else T.label(S.ids[p]), usd=round(float(S.usd[p])), g=round(float(1e3 * S.kg[p])), nm=round(float(S.peak[p]), 1), w0=round(float(S.w0[p]), 1), mm=round(float(S.wide[p]))) for p in used],
               classes=[dict(label=n, n=len(ms), usd=v['price_usd'], g=round(1e3 * v['mass_kg']), nm=round(v['peak'], 1), w0=round(v['w0'], 1), mm=round(v['width']), w=round(v['peak'] * v['w0'] / 4),
                             span=[[round(min(S.mot[m][k] for m in ms), 3), round(max(S.mot[m][k] for m in ms), 3)] for k in ('peak', 'w0', 'mass_kg', 'price_usd')], members=[T.label(m) for m in sorted(ms, key=lambda m: S.mot[m]['price_usd'])]) for n, (v, ms) in S.classes.items()],
               count=dict(tries=d['tries'], wishes=d['wishes'], fail=d['fail'], different=len(d['apes']), shown=len(rows), motors=len(motors()), classes=len(S.classes)), check=json.loads((a.work / 'check.json').read_text()))
    a.out = a.out or a.work / 'page'
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parent / 'page/index.html', a.out)
    (a.out / 'data.json').write_text(json.dumps(out, separators=(',', ':'), default=int) + '\n')
    print(out['count'], (a.out / 'data.json').stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('what', choices=('loads', 'apes', 'check', 'web'))
    ap.add_argument('--model', type=Path, default=MODEL)
    ap.add_argument('--work', type=Path, default=DATA, help='where motions.pkl lies and everything is written')
    ap.add_argument('--out', type=Path, help='web: folder of the finished page, else WORK/page')
    ap.add_argument('--moves', nargs='+', help='loads: only these movements of motions.pkl, in this order; all if left out')
    ap.add_argument('--tries', type=int, default=60000)
    ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--resume', action='store_true', help='go on with DIR/apes.pkl')
    a = ap.parse_args()
    if OUTDATED:
        print('PARKED: the movements in use are outdated, see the top of this file')
    dict(loads=loads, apes=apes, check=check, web=web)[a.what](a)


if __name__ == '__main__':
    main()
