def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def chord(s, bend=(0, 0)):
    """Distance from hips to shoulders of a back bent by so many degrees; its length along the curve is s['trunk']."""
    a = max(R(math.hypot(bend[0], bend[1])) / 2, 1e-6)
    return s['trunk'] * math.sin(a) / a


def spine(B, mid, top, bend):
    """Point of the back and trunk frame at share x of its length (0 = hips, 1 = shoulders): an arc from hips to shoulders, turned evenly along it."""
    fwd, side, twist = (R(v) for v in bend)
    a, L = math.hypot(fwd, side), np.linalg.norm(top - mid)
    out = B @ (np.array([0, -side, fwd]) / a) if a > 1e-6 else B[:, 2]  # the hollow side lies opposite
    x = unit(top - mid)

    def at(h):
        k = min(max(h, 0), 1)
        p = mid + x * L * k
        t = x
        if a > 1e-6:
            r, g = L / 2 / math.sin(a / 2), a * (k - .5)
            p = (mid + top) / 2 + x * r * math.sin(g) + out * r * (math.cos(g) - math.cos(a / 2))
            t = x * math.cos(g) - out * math.sin(g)
        p = p + t * (h - k) * L
        y = B[:, 1] - t * (B[:, 1] @ t)
        y = unit(y)
        g = twist * (k - .5)
        y = y * math.cos(g) + np.cross(t, y) * math.sin(g)
        return p, np.stack([t, y, np.cross(t, y)], 1)
    return at


def twist_of(J, B):
    """Degrees the line of the shoulders is turned to the left against the line of the hips, about the trunk."""
    f = lambda j: J['l_' + j] - J['r_' + j]
    a, b = ((v @ B[:, 1], v @ B[:, 2]) for v in (f('hip'), f('shoulder')))
    d = math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
    return (d + 180) % 360 - 180


# ---- hands and feet: a palm with four fingers and a thumb, or a sole with four toes and a big toe ----
OPEN, SHUT = np.radians([[4, 18, 26], [82, 180, 238]])  # fingers' direction from straight (0) towards the palm, summed along the finger


def paw_size(s, kind):
    """Lengths and radii of a hand or foot, metres."""
    (mc2, mc1, p1, d1, p2, i2, d2), wide, toe, big = DIGITS[s['name']]
    ray = np.array([1, 1.06, 1.02, .82])
    if kind == 'hand':
        L = s['hand']
        k = .88 * L / 1.06 / (mc2 + p2 + i2 + d2)
        half = wide * L / 2
        r = half / 4 * .98
        return dict(palm=.12 * L + mc2 * k * 1.03, half=half, thick=max(.052 * L, r * 1.12), fingers=np.outer(ray, [p2, i2, d2]) * k, r=np.outer([1., 1.04, 1., .88], [1.06, .98, .86, .68]) * r, thumb=np.array([mc1, p1, d1]) * k,
                    tr=np.array([1.75, 1.18, 1.04, .78]) * r, root=(.12 * L - (.12 * L + mc2 * k * 1.03), .62 * half), arc=np.array([-.012, .012, 0, -.035]) * L)
    L = s['foot']
    half = .135 * L * (wide / .36)**.5
    r = half / 4 * .92
    return dict(palm=.62 * L, half=half, thick=.062 * L, fingers=np.outer(ray / 1.06, np.array([.44, .30, .26]) * toe * L), r=np.outer([1.05, 1.05, 1., .9], [1.08, 1., .88, .70]) * r, thumb=np.array([.44, .31, .25]) * big * L,
                tr=np.array([1.7, 1.45, 1.3, .92]) * r, root=(-.30 * L, .55 * half), arc=np.array([.01, .012, -.012, -.05]) * L)


def curl(p, turn, length, r0, r1, start, stop, blocks, step=R(1.5)):
    """Turn segments that begin at p (n, 3) from angle start (n) towards stop until they touch one of the blocks; turn(angle) gives directions. Returns the angle of each."""
    k = np.arange(0, 1 + 1e-9, 1 / 80)
    ang = start[:, None] + (stop - start)[:, None] * k
    h = np.array([.25, .5, .75, 1.])
    x = p[:, None, None] + turn(ang)[:, :, None] * (length[:, None] * h)[:, None, :, None]
    r = (r0[:, None] + (r1 - r0)[:, None] * h)[:, None]
    gap = np.min([b(x) - r for b in blocks], 0).min(-1)
    free = gap > 0
    first = np.where(free.any(1), free.argmax(1), gap.argmax(1))  # already inside at the start: goes on until it is out
    hit = ~free & (np.arange(len(k)) > first[:, None])
    i = np.where(hit.any(1), hit.argmax(1), len(k) - 1)
    n = np.arange(len(p))
    g0, g1 = gap[n, i - 1], gap[n, i]
    w = np.where(hit.any(1), np.clip(g0 / np.maximum(g0 - g1, 1e-9), 0, 1), 1.)
    out = ang[n, i - 1] + (ang[n, i] - ang[n, i - 1]) * w
    return np.where(free.any(1), out, ang[n, first])


def hand_frame(W, M, palm):
    d = unit(M - W)
    n = palm - d * (palm @ d)
    if np.linalg.norm(n) < 1e-3:
        n = np.cross(d, [0, 1., 0])
    return d, unit(n)


def paw_pose(s, side, kind, J, B, how, sole=None):
    """Where palm, fingers and thumb are: dict(W, M, d, n) = wrist or heel side, knuckles' middle, direction, palm's facing; th (4, 3) and ph (3) directions of the finger and thumb bones, sp (3) the thumb's swing outwards."""
    z, sg, hand = paw_size(s, kind), 1 if side == 'l' else -1, kind == 'hand'
    way = how['how']
    if way == 'blend':
        a, b = (paw_pose(s, side, kind, J, B, how[k], sole) for k in 'ab')
        w = float(how['w'])
        o = {k: a[k] * (1 - w) + b[k] * w for k in a}
        d = unit(o['d'])
        return {**o, 'd': d, 'n': unit(o['n'] - d * (o['n'] @ d))}
    ahead = B[:, 0] - [0, 0, B[2, 0]]  # where the ape looks, level; upright its chest shows it
    ahead = unit(ahead if np.linalg.norm(ahead) > .5 else ahead - B[:, 2] * [1, 1, 0])
    g = unit(np.asarray(how.get('normal', (0, 0, 1.)), float))
    if hand:
        W, K = J[side + '_wrist'], J[side + '_hand']
        M = W + unit(K - W) * z['palm']
    else:
        K, F = J[side + '_toe'], sole
        A_ = J[side + '_ankle']
        if way in ('hold', 'press', 'hook'):  # the foot rolls about the line from ankle to ball until its sole looks at what it holds
            v = unit(A_ - K)
            a = unit(np.asarray(how['along'], float))
            c = np.asarray(how['at'], float)
            c = c + a * ((K - c) @ a)
            e = c - K
            e = e - v * (e @ v)
            if np.linalg.norm(e) > .2 * how['radius']:
                e, k = -unit(e), math.atan2(s.get('ankle', .30), .55)
                x = -(v * math.cos(k) - e * math.sin(k))
                zf = e * math.cos(k) + v * math.sin(k)
                F = np.stack([x, np.cross(zf, x), zf], 1)
        W, M = K + F @ [-.62 * s['foot'], 0, z['thick']], K + F @ [0, 0, z['thick']]
    th, ph, sp = OPEN + (SHUT - OPEN) * .25 + np.zeros((4, 1)), R(np.array([22., 8, 0])), R(np.array([34., 14, 6]) if hand else np.array([38., 30, 24]))
    ray = np.array([1, .35, -.32, -1]) * (z['half'] - z['r'][:, 0])
    if way in ('hold', 'press', 'hook', 'pinch'):
        c, R_ = np.asarray(how['at'], float), float(how['radius'])
        a = None if way == 'pinch' else unit(np.asarray(how['along'], float))
        near = c if a is None else c + a * ((M - c) @ a)
        d, n = hand_frame(W, M, near - (M + W) / 2) if hand else (F[:, 0], -F[:, 2])
        t = np.cross(d, n) * -sg

        def block(x):
            v = x - c
            if a is not None:
                v = v - a * (v @ a)[..., None]
            return np.linalg.norm(v, axis=-1) - R_
        palm = lambda x: np.where(((x - M) @ d < 0) & ((x - M) @ d > -z['palm']), (x - M) @ n - z['thick'] * .8, 1.)  # fingers do not go into the palm
        turn = lambda q: np.cos(q)[..., None] * d + np.sin(q)[..., None] * n
        p = M + ray[:, None] * t + z['arc'][:, None] * d
        ang, most = np.zeros((4, 3)), R(np.array([95, 112, 82]))
        last = np.full(4, R(-38.))
        for j in range(3):
            ang[:, j] = curl(p, turn, z['fingers'][:, j], z['r'][:, j], z['r'][:, j + 1], last, last + most[j] + (R(38) if j == 0 else 0), [block] if j == 0 else [block, palm])
            p, last = p + turn(ang[:, j]) * z['fingers'][:, [j]], ang[:, j]
        q0 = M + d * z['root'][0] + t * z['root'][1]
        th, sp = ang, R(np.array([26., 4, -4]) if hand else np.array([22., 0, -8]))
        ph = R(np.array([20., 8, 0]))
        if way != 'hook':
            last, k = np.array([R(112.)]), 0
            q = q0[None]
            for j, most_ in enumerate((92., 62, 80)):  # the thumb closes the other way round, from the wrist's side over the thing towards the fingers
                turn_ = lambda x, j=j: math.cos(sp[j]) * (np.cos(x)[..., None] * d + np.sin(x)[..., None] * n) + math.sin(sp[j]) * t
                x = curl(q, turn_, z['thumb'][[j]], z['tr'][[j]] * (.62 if j == 0 else 1), z['tr'][[j + 1]], last, last - R(most_), [block])
                ph[j], last, q = x[0], x, q + turn_(x) * z['thumb'][j]
        k = float(how.get('closed', 1))
        th, ph = OPEN * .4 * (1 - k) + th * k, R(np.array([70., 60, 55])) * (1 - k) + ph * k
        return dict(W=W, M=M, d=d, n=n, th=th, ph=ph, sp=sp)
    if way == 'open':
        k = float(how.get('closed', .25))
        th = OPEN + (SHUT - OPEN) * k * np.array([[.85], [.95], [1.05], [1.15]])
        ph = ph + k * R(np.array([30., 50, 70]))
        d, n = hand_frame(W, M, np.asarray(how.get('palm', B @ [-.1, -sg, -.25]), float)) if hand else (F[:, 0], -F[:, 2])
        return dict(W=W, M=M, d=d, n=n, th=th, ph=ph, sp=sp)
    face = np.asarray(how.get('facing', ahead), float)
    face = unit(face - g * (face @ g))
    if not hand:  # toes lie on the ground also when the heel is up
        d, n = F[:, 0], -F[:, 2]
        f = d - g * (d @ g)
        f = unit(f) if np.linalg.norm(f) > .2 else face
        flat = math.atan2(f @ n, f @ d)
        th = np.full((4, 3), flat) + (R(np.array([-2, 3, 5])) if way == 'flat' else R(np.array([60, 150, 200])))
        return dict(W=W, M=M, d=d, n=n, th=th, ph=R(np.array([2., 2, 4])) + flat * np.array([0, .8, 1]), sp=sp)
    r = z['r'].mean(0)
    if way == 'flat':
        f = (K - W) - g * ((K - W) @ g)
        f = unit(f) if np.linalg.norm(f) > .35 * np.linalg.norm(K - W) else face
        M = K + g * z['thick']
        M = W + unit(M - W) * np.linalg.norm(M - W)
        d, n = hand_frame(W, M, -g - f * 1e-2)
        tip = K + g * r[1]
        th = np.full((4, 3), math.atan2(f @ n, f @ d))
        th[:, 0] += np.arcsin(np.clip((z['thick'] - r[1]) / z['fingers'][:, 0], 0, .7))  # from the thicker palm down to the surface
        flat = th[0, 1]
        return dict(W=W, M=M, d=d, n=n, th=th, ph=R(np.array([6., 0, 0])) + np.array([.35, .8, 1.]) * flat, sp=sp)
    if way == 'fist':
        M = K + g * r[0] * 1.1
        d, n = hand_frame(W, M, -face)
        a = math.atan2(-face @ n, -face @ d)
        return dict(W=W, M=M, d=d, n=n, th=np.array([[0, R(108), R(178)]] * 4) + a, ph=R(np.array([18., 30, 60])), sp=R(np.array([20., 0, -20])))
    if way != 'knuckles':
        raise ValueError(f'{way}: not a way to use a hand or foot')
    # knuckles: the middle finger bones lie with their backs on the surface, the bones before them slope up and back to the palm
    l1, l2 = z['fingers'][1, 0], z['fingers'][1, 1]
    P = K + g * r[1] + face * l2 / 2
    v = P - W
    v = v - np.cross(g, face) * (v @ np.cross(g, face))
    D = np.linalg.norm(v)
    lp = max(z['palm'], D - l1 * .98)
    lp = min(lp, D + l1 * .98)
    k = (lp * lp + D * D - l1 * l1) / (2 * D)
    e = unit(np.cross(np.cross(v, -face), v))
    M = W + unit(P - W) * k + e * math.sqrt(max(lp * lp - k * k, 0))
    d, n = hand_frame(W, M, -face)
    up = (M - K) @ g - r[1]
    slope = np.arcsin(np.clip(up / z['fingers'][:, 0], -1, 1))
    th = np.zeros((4, 3))
    ang = lambda x: math.atan2(x @ n, x @ d)
    for i in range(4):
        th[i] = ang(face * math.cos(slope[i]) - g * math.sin(slope[i])), 0, 0
    back = ang(-face)
    th[:, 1], th[:, 2] = back, back + R(62)
    return dict(W=W, M=M, d=d, n=n, th=th, ph=R(np.array([6., 14, 20])), sp=R(np.array([14., 4, 0])))


def paw_cones(s, side, kind, p, wrist):
    """Cones (a, b, ra, rb, lat, wa, wb) of a hand or foot: always the same number and thickness."""
    z, sg = paw_size(s, kind), 1 if side == 'l' else -1
    W, M, d, n = (p[k] for k in 'W M d n'.split())
    t = np.cross(d, n) * -sg  # towards the thumb
    half, r, out = z['half'], z['r'], []
    ray = np.array([1, .35, -.32, -1]) * (half - r[:, 0])
    root = M + ray[:, None] * t + z['arc'][:, None] * d
    turn = lambda q, o=0.: math.cos(o) * (math.cos(q) * d + math.sin(q) * n) + math.sin(o) * t
    thick, length = z['thick'], np.linalg.norm(M - W)
    wr = wrist * .9
    if kind == 'hand':  # palm: a flat block that widens towards the knuckles, a ball under the thumb and one on the outer edge
        out.append((W, W + d * length * .45, wr, thick * 1.12, t, 1.15, half * .80 / thick / 1.12))
        out.append((W + d * length * .45, M - d * thick * .35, thick * 1.12, thick * .98, t, half * .80 / thick / 1.12, half / thick / .98))
        out.append((W + d * length * .28 - t * half * .55 + n * thick * .25, M - d * length * .25 - t * half * .62 + n * thick * .1, thick * .85, thick * .80, t, 1., 1.))
    else:
        out.append((W + d * .02 * s['foot'], W + d * length * .55 - n * thick * .25, .100 * s['foot'], thick * 1.30, t, 1.05, half * .78 / thick / 1.30))
        out.append((W + d * length * .55 - n * thick * .25, M - d * thick * .4, thick * 1.30, thick, t, half * .78 / thick / 1.30, half / thick))
        out.append((W + d * length * .2 - t * half * .4, M - d * length * .2 - t * half * .6, thick * .9, thick * .85, t, 1., 1.))
    for i in range(4):
        q = root[i]
        for j in range(3):
            e = q + turn(p['th'][i, j]) * z['fingers'][i, j]
            out.append((q, e, r[i, j], r[i, j + 1], t, 1.04, 1.))
            q = e
    q = M + d * z['root'][0] + t * z['root'][1]
    for j in range(3):
        e = q + turn(p['ph'][j], p['sp'][j]) * z['thumb'][j]
        out.append((q, e, z['tr'][j], z['tr'][j + 1], np.cross(e - q, n) + 1e-6, 1., 1.))
        q = e
    return out


def paw_how(s, side, kind, J, extra):
    """What a limb does: as the movement says, else standing on the ground or loose."""
    how = extra['grip'].get(side + kind)
    if how is None or how['how'] == 'auto':
        up = J[f'{side}_{"hand" if kind == "hand" else "toe"}'][2]
        stand = dict(how=s.get('on', 'knuckles') if kind == 'hand' else 'flat')
        w = float(smooth(np.array((up - .015) / .06)))
        how = stand if w == 0 else dict(how='open') if w == 1 else dict(how='blend', a=stand, b=dict(how='open'), w=w)
    return how


def grip_hand(s, at, along, radius, palm, fingers, how='hold'):
    """Knuckles and wrist of a hand whose palm lies on a pole: `palm` points from the middle line to the palm, `fingers` roughly along the hand."""
    z, a = paw_size(s, 'hand'), unit(np.asarray(along, float))
    e = np.asarray(palm, float)
    e = unit(e - a * (e @ a))
    d = np.asarray(fingers, float)
    d = unit(d - e * (d @ e))
    # a hold lies across the palm just below the knuckles; a hook hangs in the roots of the fingers
    back = min(radius * .9 + .3 * z['r'][1, 0], z['palm'] * .55) if how != 'hook' else -.15 * radius
    M = np.asarray(at, float) + e * (radius + z['thick'] * (1.04 if how != 'hook' else 1.02)) + d * back
    W = M - d * z['palm']
    return W + d * s['grip'] * s['hand'], W


def grip_foot(s, at, along, radius, sole, toes):
    """Ball of the foot and ankle of a foot whose sole lies on a pole, big toe on the other side of it."""
    a = unit(np.asarray(along, float))
    e = np.asarray(sole, float)
    e = unit(e - a * (e @ a))
    d = np.asarray(toes, float)
    d = unit(d - e * (d @ e))
    back = min(radius * .8, .16 * s['foot'])
    ball = np.asarray(at, float) + e * radius * 1.01 + d * back
    return ball, ball + (-.55 * d + s.get('ankle', .30) * e) * s['foot']


def held_at(s, side, knuckles, wrist, radius, palm):
    """Middle of a small round thing that lies in the fingers of a placed hand, against the root of the index and middle finger."""
    z, W = paw_size(s, 'hand'), np.asarray(wrist, float)
    d = unit(np.asarray(knuckles, float) - W)
    M = W + d * z['palm']
    d, n = hand_frame(W, M, np.asarray(palm, float))
    t = np.cross(d, n) * (-1 if side == 'l' else 1)
    return M + d * min(.35 * z['fingers'][1, 0], radius * .5) + n * (radius + z['thick'] * .98) + t * .35 * z['half']


def tail(s, B, mid):
    """Points of the tail: up and back for the first quarter, then hanging (olive baboon)."""
    L, x, p = s['tail'], -unit(B[:, 0] * [1, 1, .35]), mid + B @ [-.12 * s['trunk'], 0, .55 * s['r']['pelvis'][1]]
    out = [p]
    for k, a in enumerate((38, 25, -35, -68, -80, -84)):
        out.append(out[-1] + (x * math.cos(R(a)) + np.array([0, 0, math.sin(R(a))])) * L * (.13, .12, .15, .2, .2, .2)[k])
    return out


def body(s, J, extra, B, mid, top):
    """Rounded cones (a, b, ra, rb, lateral direction, width factors at a and b, group, part, segment). A group is one continuous surface; groups blend, except hands and feet (group paw...)."""
    P = []
    r, tr = s['r'], s['trunk']
    Y = B @ [0, 1, 0]

    def cone(a, b, ra, rb, lat=Y, wide=1., group=None, part='trunk', seg=None):
        w = wide if isinstance(wide, tuple) else (wide, wide)
        P.append((np.asarray(a, float), np.asarray(b, float), ra, rb, np.asarray(lat, float), w[0], w[1], group or f'part{len(P)}', part, seg or ('head' if part == 'face' else part)))
    grips, bend = 'grip' in extra, extra.get('bend')
    Bh = Bs = B  # frames at hips and shoulders
    at = lambda x, z: mid + B @ [x * tr, 0, z * tr]
    if bend is not None:
        bend = [*bend, twist_of(J, B)] if len(bend) == 2 else bend
        back = spine(B, mid, top, bend)
        Bh, Bs = back(0.)[1], back(1.)[1]
        at = lambda x, z: back(x)[0] + back(x)[1] @ [0, 0, z * tr]
    w = lambda k: r[k][0] / r[k][1]
    rump, waist, ribs, top_ = r['pelvis'][1], r['belly'][1], r['chest'][1], r['chest'][1] * .84
    for i, (x0, z0, x1, z1, r0, r1, w0, w1) in enumerate(((-.02, .0, .16, -.01, rump * .94, rump, w('pelvis'), w('pelvis')), (.16, -.01, .42, -.06, rump, waist, w('pelvis'), w('belly')),
                                                          (.42, -.06, .66, -.05, waist, ribs, w('belly'), w('chest')), (.66, -.05, .95, .0, ribs, top_, w('chest'), w('chest') * .9))):
        seg = 'rump' if i < 2 else 'trunk'
        if bend is None:
            cone(at(x0, z0), at(x1, z1), r0, r1, wide=(w0, w1), group='trunk', seg=seg)
        else:
            m = lambda a, b, h: a + (b - a) * h
            for h0, h1 in ((0, .5), (.5, 1)):
                cone(at(m(x0, x1, h0), m(z0, z1, h0)), at(m(x0, x1, h1), m(z0, z1, h1)), m(r0, r1, h0), m(r0, r1, h1), lat=back(m(x0, x1, (h0 + h1) / 2))[1][:, 1], wide=(m(w0, w1, h0), m(w0, w1, h1)), group='trunk', seg=seg)
    head, neck = J['head'], J['neck']
    cone(top + Bs @ [-.16 * tr, 0, .02 * tr], head + [-.03, 0, -.015], r['neck'] * 1.25, r['neck'] * .92)
    H = s['head']
    hs, F = H['size'], extra.get('head', rot('z', math.atan2(*(head - neck)[[1, 0]]) * .5))  # moves.py turns the head of a rolling ape
    at = lambda x, y, z: head + F @ (np.array([x, y, z]) * hs)
    fy, mz = F @ [0, 1, 0], H.get('muzzle', 1.)
    cone(at(-.035, 0, .015), at(.03, 0, .02), .080 * hs, .074 * hs, fy, .98, part='head')
    cone(at(.075, 0, .022), at(.078, 0, .022), .030 * hs * H.get('brow', 1.), .030 * hs * H.get('brow', 1.), fy, 1.75, part='face')  # brow
    if H.get('snout'):  # long square muzzle of a baboon
        cone(at(.05, 0, -.022), at(.175, 0, -.060), .048 * hs, .034 * hs, fy, 1.12, part='face')
        cone(at(-.02, 0, -.03), at(.09, 0, -.065), .052 * hs, .030 * hs, fy, 1.05, part='head')
    else:
        cone(at(.055, 0, -.03), at(.055 + .05 * mz, 0, -.03 - .025 * mz), .056 * hs * min(mz, 1), .040 * hs * mz, fy, 1.12, part='face')  # muzzle
    if H.get('flange'):  # cheek pads of a grown male orangutan, as wide as 370-380 mm across, and the hanging throat
        for sg in (1, -1):
            cone(at(.035, sg * .085, .045), at(.030, sg * .098, -.045), .040 * hs, .046 * hs, F @ [.25, sg, 0], .95, part='face')
        cone(at(.02, 0, -.075), at(-.01, 0, -.135), .060 * hs, .072 * hs, fy, 1.35, part='head')
        cone(at(-.03, 0, .06), at(.0, 0, .068), .056 * hs, .050 * hs, fy, 1.1, part='head')
    if H.get('ring'):  # fluffy hood of a gibbon around a small dark face
        cone(at(-.03, 0, .012), at(.022, 0, .004), .092 * hs, .088 * hs, fy, 1.03, part='head')
    if H.get('sac'):
        cone(at(.03, 0, -.075), at(.02, 0, -.10), .045 * hs, .050 * hs, fy, 1.2, part='face')
        cone(at(-.03, 0, .012), at(.015, 0, .004), .090 * hs, .084 * hs, fy, 1.03, part='head')
    if H['crest']:
        cone(at(-.05, 0, .075), at(-.01, 0, .085), .045 * hs, .040 * hs, fy, .9, part='head')
        cone(top + Bs @ [-.10 * tr, 0, .16 * tr], at(-.07, 0, .045), r['neck'] * .8, .060 * hs)
    e = H['ear']
    for sg in (1, -1):
        c = at(-.012, sg * .086, .008)
        cone(c, c + F @ [0, 0, .014 * e], .017 * e, .019 * e, F @ [.35, sg, 0] / np.hypot(1, .35), .42, part='face')
    if 'tail' in s:
        Q = extra.get('tail') or tail(s, Bh, mid)
        R_ = r['pelvis'][1] * np.linspace(.26, .15, len(Q))
        for i, (a, b) in enumerate(zip(Q, Q[1:])):
            cone(a, b, R_[i], R_[i + 1], group='tail', seg='tail')
    for side, sg in (('l', 1), ('r', -1)):
        j = lambda n: J[f'{side}_{n}']
        cone(top + Bs @ [-.10 * tr, sg * .25 * s['shoulders'], 0], j('shoulder'), r['chest'][1] * .62, r['arm'][0] * 1.02)
        cone(j('shoulder'), j('elbow'), r['arm'][0], r['arm'][1], group=side + 'arm', part=side + 'arm', seg='arm')
        m = j('elbow') + .3 * (j('wrist') - j('elbow'))
        cone(j('elbow'), m, r['arm'][1], r['fore'][0], group=side + 'arm', part=side + 'arm', seg='fore')
        cone(m, j('wrist'), r['fore'][0], r['fore'][1], group=side + 'arm', part=side + 'arm', seg='fore')
        hl = s['hand']
        kn = j('hand')
        if grips:
            for c in paw_cones(s, side, 'hand', paw_pose(s, side, 'hand', J, B, paw_how(s, side, 'hand', J, extra)), r['fore'][1]):
                cone(*c[:5], wide=c[5:], group=f'paw{side}hand', part=side + 'hand', seg='hand')
        else:
            cone(j('wrist'), j('wrist') + .62 * (kn - j('wrist')), r['fore'][1] * .92, .135 * hl, [0, 1, 0], 1.25, part=side + 'hand', seg='hand')
            F = extra[side].get('fist', np.eye(3))  # moves.py turns raised hands and feet
            cone(kn + F @ [-.10 * hl, 0, .125 * hl], kn + F @ [.07 * hl, 0, .125 * hl], .125 * hl, .105 * hl, F[:, 1], 1.45, part=side + 'hand', seg='hand')  # fist
        cone(mid + Bh @ [.02 * tr, sg * .3 * s['hips'], -.02 * tr], j('hip'), r['pelvis'][1] * .8, r['thigh'][0] * 1.05, seg='rump')
        cone(j('hip'), j('knee'), r['thigh'][0] * 1.05, r['thigh'][1], group=side + 'leg', part=side + 'leg', seg='thigh')
        m = j('knee') + .3 * (j('ankle') - j('knee'))
        cone(j('knee'), m, r['thigh'][1], r['shank'][0], group=side + 'leg', part=side + 'leg', seg='shank')
        cone(m, j('ankle'), r['shank'][0], r['shank'][1], group=side + 'leg', part=side + 'leg', seg='shank')
        fl, ball, hl_ = s['foot'], j('toe'), extra[side]['heel']
        back_ = extra[side].get('sole', rot('y', hl_))  # heel up turns the foot about the ball
        if grips:
            p = paw_pose(s, side, 'foot', J, B, paw_how(s, side, 'foot', J, extra), back_)
            cone(p['W'] + p['n'] * -.02 * fl, j('ankle'), .100 * fl, r['shank'][1] * .95, part=side + 'leg', seg='foot')
            for c in paw_cones(s, side, 'foot', p, 0.):
                cone(*c[:5], wide=c[5:], group=f'paw{side}foot', part=side + 'foot', seg='foot')
            continue
        flat = extra[side].get('toes', np.eye(3))
        at_ = lambda x, y, z: ball + back_ @ (np.array([x, sg * y, z]) * fl)
        cone(at_(-.62, 0, .13), j('ankle'), .125 * fl, r['shank'][1] * .95, part=side + 'leg', seg='foot')
        cone(at_(-.60, 0, .125), at_(0, 0, .095), .12 * fl, .095 * fl, back_[:, 1], 1.45, part=side + 'foot', seg='foot')
        cone(ball + flat @ [0, 0, .09 * fl], ball + flat @ np.array([.26, .03 * sg, .06]) * fl, .09 * fl, .055 * fl, flat[:, 1], 1.7, part=side + 'foot', seg='foot')  # toes stay flat
        cone(at_(-.22, -.08, .09), ball + flat @ np.array([.04, -.25 * sg, .06]) * fl, .075 * fl, .055 * fl, flat[:, 1], 1.1, part=side + 'foot', seg='foot')  # big toe
    return P


def dress(name, J, grip=None, bend=None):
    """(s, J, extra, B, mid, top) for body() around joints that came without a body: trunk, soles and fists turned as moves.pose() turns them, thickness scaled with the trunk."""
    s = copy.deepcopy(SPECIES[name])
    mid, top = ((J['l_' + k] + J['r_' + k]) / 2 for k in ('hip', 'shoulder'))
    k = np.linalg.norm(top - mid) / (chord(s, bend) if bend is not None else s['trunk'])
    for n in ('trunk', 'hand', 'foot', 'shoulders', 'hips'):
        s[n] *= k
    s['r'], s['head']['size'], s['head']['ear'] = {n: [k * v for v in r] if isinstance(r, (list, tuple)) else k * r for n, r in s['r'].items()}, k * s['head']['size'], k * s['head']['ear']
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
        sole = turn @ rot('y', heel)
        extra[side] = dict(heel=heel, fist=np.stack([x, np.cross(z, x), z], 1) if kn[2] > .02 else level, sole=sole, toes=sole if ball[2] > .03 else turn)
    if grip is not None:
        extra['grip'] = grip
    if bend is not None:
        extra['bend'] = tuple(bend)
    return s, J, extra, B, mid, top


LIMB = {'left hand': 'lhand', 'right hand': 'rhand', 'left foot': 'lfoot', 'right foot': 'rfoot'}


def nearest(X, Q):
    """Nearest point of a chain of points Q to X, and the chain's direction there."""
    if len(Q) == 1:
        return Q[0], np.zeros(3)
    E = np.diff(Q, axis=0)
    k = np.clip(((X - Q[:-1]) * E).sum(1) / (E**2).sum(1), 0, 1)
    c = Q[:-1] + E * k[:, None]
    i = np.linalg.norm(X - c, axis=1).argmin()
    return c[i], unit(E[i])


def told_grips(e, t, J, at):
    """What each limb does at picture t (may lie between two) of an entry file: its `grips` as dictionaries for extra['grip']. at: {object: (its points now, radius)}."""
    out = {}
    for k, limb in LIMB.items():
        now = dict(how='auto')
        for g in sorted((g for g in e['grips'] if g['limb'] == k), key=lambda g: g['pictures'][0]):
            (a, b), ease = g['pictures'], max(g.get('ease', 3), 1e-6)
            w = float(smooth(np.array(min((t - a) / ease + 1, (b - t) / ease + 1))))
            if w <= 0:
                continue
            how = {n: v for n, v in g.items() if n in ('how', 'closed', 'palm', 'facing', 'normal')}
            if 'object' in g:
                Q, rad = at[g['object']]
                side = limb[0]
                c, d = nearest(J[f'{side}_{"hand" if limb[1:] == "hand" else "toe"}'], Q)
                how.update(at=c, along=d, radius=rad)
            now = how if w >= 1 else dict(how='blend', a=now, b=how, w=w)
        out[limb] = now
    return out
