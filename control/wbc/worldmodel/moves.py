"""Movements of the plain apes besides the knuckle walk: where trunk, hands and feet are at every moment, as skeletons for plain_ape.py.

Each movement is a function of species table, fitted knuckle walk and time that returns plain_ape.body()'s input. Hands and feet stay where they are planted; knees and
elbows follow. MOVES says who does what, and how much of it is measured: `timing` = from published numbers, `posture` = only the order and shape are described,
timing assumed. Sources: docs/research/chimp-motion-capture.md.
"""
import math

import numpy as np

import plain_ape as A

R = A.R


def ease(x, x0, x1):
    """0 before x0, 1 after x1, smooth between."""
    return float(A.smooth((x - x0) / (x1 - x0)))


def track(t, *keys):
    """Smooth value through (time, value) keys, at rest at every key."""
    keys = [(k, np.asarray(v, float)) for k, v in keys]
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            return a + (b - a) * ease(t, t0, t1)
    return keys[-1][1]


def two(p, e, l1, l2, way):
    """Root p and middle joint of a limb that ends at e and bends towards `way`; the root gives way when e is out of reach."""
    p, e = np.asarray(p, float), np.asarray(e, float)
    v = e - p
    d = np.linalg.norm(v)
    if d > .998 * (l1 + l2):
        p = e - v / d * .998 * (l1 + l2)
        d = .998 * (l1 + l2)
        v = e - p
    u = v / d
    c = (l1 * l1 + d * d - l2 * l2) / (2 * d)
    n = np.asarray(way, float)
    n = n - u * (n @ u)
    return p, p + u * c + n / np.linalg.norm(n) * math.sqrt(max(l1 * l1 - c * c, 0))


def frame(yaw, pitch, roll):
    """Trunk frame: x from hips to shoulders, y left, z out of the back; pitch above horizontal, radians."""
    return A.rot('z', yaw) @ A.rot('y', -pitch) @ A.rot('x', roll)


def pose(s, mid, pitch, feet, hands, yaw=0., roll=0., twist=0., lean=0., head=(0., 0.), knees=.22, elbows=.25):
    """Skeleton from the hips' middle, trunk angles, feet {side: (ball, heel angle[, yaw])} and hands {side: (knuckles, wrist)}.

    twist and lean turn the shoulders further than the hips (yaw and roll). head: yaw and pitch away from looking ahead.
    """
    tr, J, extra = s['trunk'], {}, {}
    mid = np.asarray(mid, float)
    Bh, Bs = frame(yaw, pitch, roll), frame(yaw + twist, pitch, roll + lean)
    B = frame(yaw + twist / 2, pitch, roll + lean / 2)
    top = mid + B[:, 0] * tr
    ahead = A.rot('z', yaw)
    for side, sg in (('l', 1), ('r', -1)):
        ball, heel, *turn = feet[side]
        F = A.rot('z', yaw + (turn[0] if turn else 0.)) @ A.rot('y', heel)
        ankle = np.asarray(ball, float) + F @ [-.55 * s['foot'], 0, s.get('ankle', .30) * s['foot']]
        hip, knee = two(mid + Bh @ [0, sg * s['hips'] / 2, 0], ankle, s['thigh'], s['shank'], ahead @ [1, sg * knees, .15])
        knuckle, wrist = (np.asarray(x, float) for x in hands[side])
        back = -math.cos(pitch) * ahead[:, 0] - math.sin(pitch) * np.array([0, 0, 1.]) * .9  # elbows point back on all fours and down when upright
        sh, elbow = two(top + Bs @ [0, sg * s['shoulders'] / 2, 0], wrist, s['arm'], s['fore'], back + ahead[:, 1] * sg * elbows - ahead[:, 0] * .25)
        J.update({f'{side}_hip': hip, f'{side}_knee': knee, f'{side}_ankle': ankle, f'{side}_toe': np.asarray(ball, float), f'{side}_shoulder': sh, f'{side}_elbow': elbow,
                  f'{side}_wrist': wrist, f'{side}_hand': knuckle})
        d = knuckle - wrist
        z = -d / max(np.linalg.norm(d), 1e-6)  # the fist's own up
        x = ahead[:, 0] - z * (ahead[:, 0] @ z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > .05 else np.cross(ahead[:, 1], z)
        extra[side] = dict(heel=heel, tilt=0., fist=np.stack([x, np.cross(z, x), z], 1) if knuckle[2] > .02 else ahead, sole=F, toes=F if ball[2] > .03 else A.rot('z', yaw + (turn[0] if turn else 0.)))
    hs = s['head']['size']
    hx, hz = s['head'].get('at', (.125, .055))
    J['neck'] = top + B @ [.05 * tr, 0, .10 * tr * math.cos(pitch)]
    up = max(0., pitch - R(15)) * .75
    J['head'] = J['neck'] + A.rot('z', yaw + twist + head[0]) @ A.rot('y', -up - head[1]) @ np.array([hx, 0, hz]) * hs
    return J, extra, B, mid, top


def hang(s, sh, side, swing=0., bend=.6, out=.10, yaw=0.):
    """Knuckles and wrist of an arm that hangs from shoulder point sh: swing forward and elbow bend in radians."""
    sg = 1 if side == 'l' else -1
    a, f = swing, swing + bend
    v = np.array([s['arm'] * math.sin(a) + s['fore'] * math.sin(f), sg * out * (s['arm'] + s['fore']), -s['arm'] * math.cos(a) - s['fore'] * math.cos(f)])
    w = sh + A.rot('z', yaw) @ v
    return w + A.rot('z', yaw) @ np.array([math.sin(f + .2), 0, -math.cos(f + .2)]) * s['grip'] * s['hand'], w


def walk(s, q, t):
    return A.skeleton(s, q, t)


def reach(s, q):
    leg = s['thigh'] + s['shank']
    return leg, leg + s.get('ankle', .30) * s['foot']


def step(s, ph, duty, stride, ahead, lift, rise=R(50)):
    """Ball of the foot relative to the hips (forward, up) and the heel angle at phase ph of a walk (0 = lands)."""
    if ph < duty:
        u = ph / duty
        return ahead + duty * stride * (.5 - u), 0., rise * float(A.smooth((u - .5) / .7))
    u = (ph - duty) / (1 - duty)
    x = float(A.swing(np.array(u), ahead - duty * stride / 2, ahead + duty * stride / 2, (1 - duty) * stride))
    return x, lift * math.sin(math.pi * u)**2, rise * float(A.smooth(np.array(.5 / .7))) * (1 - ease(u, .1, .8))


# stride time s, stride m, duty, trunk above horizontal, half step width m: chimp Demes 2015 / Thompson 2015 / O'Neill 2015 via Johnson 2021; gorilla cycle and duty Saunders,
# bonobo duty and trunk D'Aout 2004; gorilla stride and trunk, bonobo stride and time assumed
UPRIGHT = dict(chimp=(.72, .80, .64, 58, .13), bonobo=(.80, .78, .66, 70, .10), gorilla=(1.40, .98, .70, 58, .17))


def upright(s, q, t, name):
    """Bipedal walk: bent hips and knees, trunk leaning forward, the pelvis turning with the legs and the shoulders less."""
    T, stride, duty, pitch, wide = UPRIGHT[name]
    leg, full = reach(s, q)
    c, x0 = t / T, stride / T * t
    turn = R(18) * math.cos(2 * math.pi * c)  # left side forward when the left foot lands: 41 degrees in all (chimp)
    mid = np.array([x0, .03 * leg * math.sin(2 * math.pi * (c - .07)), .83 * full + .02 * leg * math.cos(4 * math.pi * (c - .32))])
    feet = {}
    for side, sg, off in (('l', 1, 0.), ('r', -1, .5)):
        x, z, heel = step(s, (c - off) % 1, duty, stride, .22 * leg, .16 * s['foot'] + .05)
        feet[side] = (np.array([x0 + x, sg * wide, z]), heel, sg * R(12))
    p = R(pitch)
    top = mid + frame(0, p, 0)[:, 0] * s['trunk']
    hands = {side: hang(s, top + [0, sg * s['shoulders'] / 2, 0], side, -R(6) - sg * R(16) * math.cos(2 * math.pi * c), R(28)) for side, sg in (('l', 1), ('r', -1))}
    return pose(s, mid, p, feet, hands, yaw=-turn, twist=turn * .4, roll=R(5) * math.sin(2 * math.pi * (c - .05)), lean=-R(3) * math.sin(2 * math.pi * (c - .05)), head=(turn * .6, 0))


def stand4(s, q):
    """Standing still on all fours: trunk, feet a little staggered, knuckles under the shoulders."""
    leg, full = reach(s, q)
    h, p = .965 * q[0], q[1]
    x = s['trunk'] * math.cos(p)
    feet = dict(l=(np.array([.16 * leg, s['track'][1] * 1.2, 0]), 0.), r=(np.array([-.02 * leg, -s['track'][1] * 1.2, 0]), 0.))
    k = s['grip'] * s['hand']
    hands = {side: (np.array([x + d, sg * s['track'][0], 0]), np.array([x + d - .1 * k, sg * s['track'][0], k])) for side, sg, d in (('l', 1, .02), ('r', -1, .14))}
    return h, p, feet, hands


def risen(s, q, pitch, high):
    """Hips above the planted feet, upright."""
    leg, full = reach(s, q)
    return np.array([.02 * leg, 0, high * full]), R(pitch)


def rise(s, q, t, name, busy=None, up=(.3, 1.2), down=(3.0, 3.8), pitch=66, high=.86):
    """All fours, up on two legs, `busy` hands, and back onto the knuckles; the feet never move (order: Kimura 1993; times assumed)."""
    h, p, feet, ground = stand4(s, q)
    m1, p1 = risen(s, q, pitch, high)
    k = ease(t, *up) - ease(t, *down)
    trunk = ease(t, up[0], up[1]) - ease(t, down[0] - .05, down[1])
    mid = np.array([0, 0, h]) * (1 - trunk) + m1 * trunk + [0, .02 * math.sin(2 * math.pi * t / 2.3) * trunk, 0]
    pt = p + (p1 - p) * trunk
    top = mid + frame(0, pt, 0)[:, 0] * s['trunk']
    hands, look = {}, (0., 0.)
    for side, sg in (('l', 1), ('r', -1)):
        free = hang(s, top + [0, sg * s['shoulders'] / 2, 0], side, -R(4), R(30))
        if busy:
            b, w, look = busy(s, t, side, sg, top, pt)
            free = [np.asarray(f) * (1 - w) + np.asarray(x) * w for f, x in zip(free, b)]
        off = ease(t, up[0] + .1, up[1] - .15) - ease(t, down[0] + .05, down[1] - .05)
        arc = np.array([.05, sg * .05, 0]) * math.sin(math.pi * min(max(off, 0), 1))
        hands[side] = tuple(np.asarray(g) * (1 - off) + np.asarray(f) * off + arc for g, f in zip(ground[side], free))
    return pose(s, mid, pt, feet, hands, head=(look[0] * k, look[1] * k))


def beat(s, t, side, sg, top, pt):
    """Cupped hands drum on the chest in turn: 13.7 beats a second, both hands together (Wright 2021, wild mountain gorilla males)."""
    c = 13.7 / 2 * t + (0 if sg > 0 else .5)
    d = .5 - .5 * math.cos(2 * math.pi * c)  # 0 = on the chest
    B = frame(0, pt, 0)
    front = s['r']['chest'][1]
    knuckle = top + B @ [-.16 * s['trunk'], sg * .13 * s['shoulders'] / .41, -front * 1.02 - .17 * d]
    wrist = knuckle + B @ [-.02, sg * .13, -.05 - .05 * d]
    return (knuckle, wrist), ease(t, 1.15, 1.4) - ease(t, 2.8, 3.0), (0., 0.)


def look(s, t, side, sg, top, pt):
    return hang(s, top + [0, sg * s['shoulders'] / 2, 0], side, -R(4), R(30)), 1., (R(38) * float(track(t, (1.2, 0), (1.6, 1), (2.1, 1), (2.7, -.8), (3.0, 0))), 0.)


def chest_beat(s, q, t, name):
    return rise(s, q, t, name, beat)


def look_around(s, q, t, name):
    return rise(s, q, t, name, look)


def carry(s, q, t, name):
    """Knuckle walk on three limbs, the right hand holding something against the chest; trunk a little steeper (Watson 2009, D'Aout 2004: described, not measured)."""
    J, extra, B, mid, top = A.skeleton(s, q, t)
    k = top + B @ [-.10 * s['trunk'], -.05, -s['r']['chest'][1] * 1.15]
    w = k + np.array([-.03, -.10, -.06])
    sh, elbow = two(J['r_shoulder'], w, s['arm'], s['fore'], (-.6, -.5, -.6))
    J.update(r_shoulder=sh, r_elbow=elbow, r_wrist=w, r_hand=k)
    z = (w - k) / np.linalg.norm(w - k)
    x = np.cross([0, 1., 0], z)
    x /= np.linalg.norm(x)
    extra['r']['fist'] = np.stack([x, np.cross(z, x), z], 1)
    return J, extra, B, mid, top


def sit(s, q, t, name, down=(.4, 1.5), up=(3.0, 3.9)):
    """From all fours down on the rump, a moment upright with the hands on the knees, and up again (posture; times assumed)."""
    h, p, feet, ground = stand4(s, q)
    leg, full = reach(s, q)
    k = ease(t, *down) - ease(t, *up)
    floor = s['r']['pelvis'][1] * .95
    m1 = np.array([-.42 * leg, 0, floor])
    mid = np.array([0, 0, h]) * (1 - k) + m1 * k
    pt = p + (R(72) - p) * k
    B = frame(0, pt, 0)
    top = mid + B[:, 0] * s['trunk']
    hands = {}
    for side, sg in (('l', 1), ('r', -1)):
        # hands rest in front of the shins, knuckles up, when sitting
        w = np.array([feet[side][0][0] + .10 * leg, sg * (s['track'][1] * 1.2 + .10), .40 * leg])
        rest = (w + [.13 * leg, -sg * .02, -.09], w)
        off = ease(t, down[0] + .35, down[1]) - ease(t, up[0], up[1] - .35)
        hands[side] = tuple(np.asarray(g) * (1 - off) + r * off for g, r in zip(ground[side], rest))
    return pose(s, mid, pt, feet, hands, knees=.45, head=(R(25) * float(track(t, (1.6, 0), (2.0, 1), (2.5, 1), (2.9, 0))), 0))


# stride time s, stride in legs; nobody has published an ape's gallop timing (searched 2026-12-26): order as defined for a transverse gallop, numbers assumed
GALLOP = dict(chimp=(.52, 2.6), bonobo=(.52, 2.5), gorilla=(.62, 2.2))


def gallop(s, q, t, name):
    """Hind foot, hind foot, hand, hand; the trunk rocks, the back stretches as the hands reach, and all four are off the ground once a stride."""
    T, legs = GALLOP[name]
    leg, full = reach(s, q)
    stride = legs * leg
    c, x0 = t / T, stride / T * t
    p = q[1] + R(4) + R(10) * math.cos(2 * math.pi * (c - .98))  # shoulders high while the hands reach
    mid = np.array([x0, 0, .90 * q[0] + .055 * leg * math.cos(2 * math.pi * (c - .42))])
    B = frame(R(7), p, 0)
    top = mid + B[:, 0] * s['trunk']
    feet, hands = {}, {}
    for side, sg, off in (('r', -1, .0), ('l', 1, .11)):
        x, z, heel = step(s, (c - off) % 1, .30, stride, .30 * leg, .30 * leg, R(60))
        feet[side] = (np.array([x0 + x, sg * s['track'][1], z]), heel)
    k = s['grip'] * s['hand']
    for side, sg, off in (('r', -1, .46), ('l', 1, .58)):
        x, z, _ = step(s, (c - off) % 1, .30, stride, .04 * leg, .26 * leg)
        a = R(24) * math.cos(2 * math.pi * (((c - off) % 1) + .02))  # the back of the hand leans forward at landing and back at the end
        kn = np.array([x0 + s['trunk'] * math.cos(p) + x, sg * s['track'][0], z])
        hands[side] = (kn, kn + [-k * math.sin(a), 0, k * math.cos(a)])
    return pose(s, mid, p, feet, hands, yaw=R(7), head=(-R(7), R(4)))


# climbing up a pole: cycle s, duty of hands and feet, touchdowns of right hand, right foot, left hand, left foot in shares of the cycle (chimp and gorilla: Neufuss 2018, bonobo
# cycle and duty: Isler 2003; its order is taken from the chimp); step per cycle m (bonobo 0.73, the others 3.1 shanks); pole radius m, 6-12 cm poles measured
CLIMB = dict(chimp=(1.6, .63, (0., .46, .50, .96), .80, .05), bonobo=(1.25, .65, (0., .46, .50, .96), .73, .06), gorilla=(2.0, .70, (0., .62, .50, .12), .85, .07))


def climb(s, q, t, name):
    """Up a vertical pole: hands above, feet pressing against it, trunk nearly parallel (Neufuss 2017); the body goes up at constant speed."""
    T, duty, land, gain, rad = CLIMB[name]
    leg, full = reach(s, q)
    c, z0 = t / T, .9 * leg + gain / T * t
    lie = R(82)  # trunk against the horizontal
    away = s['r']['belly'][1] + rad + .16 * leg
    mid = np.array([-away - .10 * leg, .03 * leg * math.sin(2 * math.pi * c), z0])
    B = frame(0, lie, 0)
    top = mid + B[:, 0] * s['trunk']
    out = {}
    for key, at, base, amp in (('rh', land[0], s['trunk'] + .30 * (s['arm'] + s['fore']), .07), ('rf', land[1], -.42 * leg, .08), ('lh', land[2], s['trunk'] + .30 * (s['arm'] + s['fore']), .07),
                               ('lf', land[3], -.42 * leg, .08)):
        ph = (c - at) % 1
        sg = 1 if key[0] == 'l' else -1
        if ph < duty:
            z, off = base + gain * duty * (.5 - ph / duty), 0.
        else:
            u = (ph - duty) / (1 - duty)
            z, off = float(A.swing(np.array(u), base - gain * duty / 2, base + gain * duty / 2, (1 - duty) * gain)), math.sin(math.pi * u)**2
        out[key] = np.array([0, 0, z0 + z]), off * amp, sg
    hands, feet = {}, {}
    k = s['grip'] * s['hand']
    for key, side in (('rh', 'r'), ('lh', 'l')):
        p, off, sg = out[key]
        kn = p + [rad * .3 - off, sg * (rad + .035 + off * .5), 0]  # fingers round the back of the pole
        hands[side] = kn, kn + [-.80 * k, sg * .30 * k, -.45 * k]
    for key, side in (('rf', 'r'), ('lf', 'l')):
        p, off, sg = out[key]
        feet[side] = p + [-rad * .75 - .03 - off, sg * (rad * .7 + .02 + off * .4), 0], -R(38), sg * -R(20)  # sole against the pole, toes up
    J, extra, B, mid, top = pose(s, mid, lie, feet, hands, roll=R(5) * math.sin(2 * math.pi * c), knees=.9, elbows=.9, head=(0, -R(35)))
    for side in 'lr':
        extra[side]['toes'] = extra[side]['sole']
    return J, extra, B, mid, top


def squat_jump(s, q, t, name):
    """Bonobo: deep squat, both arms thrown up, 0.74 s in the air, landing on bent legs (Scholz 2006: 0.72-0.78 m, take-off 0.45 s after the push starts)."""
    leg, full = reach(s, q)
    off, air = 1.75, .74
    low, tip, soft = .42 * full, 1.02 * full, .70 * full
    rise_ = track(t, (.0, .72 * full), (.9, low), (1.25, low)) if t < 1.3 else None
    if t < 1.3:
        h = float(rise_)
    elif t < off:
        u = (t - 1.3) / (off - 1.3)
        v = 9.81 * air / 2
        a = tip - low  # leaves the floor at the speed the flight needs
        h = low + a * (3 * u**2 - 2 * u**3) + v * (off - 1.3) * (u**3 - u**2)
    elif t < off + air:
        x = t - off
        h = tip + 9.81 / 2 * x * (air - x)
    else:
        x = t - off - air
        h = tip - (tip - .55 * full) * float(track(x, (0, 0), (.28, 1))) + (.78 * full - .55 * full) * float(track(x, (.30, 0), (.9, 1)))
    pitch = R(float(track(t, (0, 60), (.9, 42), (1.3, 44), (1.72, 84), (off + air, 78), (off + air + .3, 48), (off + air + 1., 62))))
    mid = np.array([-.10 * leg * (1 - ease(t, 1.3, 1.7)) - .10 * leg * ease(t, off + air, off + air + .3), 0, h])
    lift = max(0., h - tip) if off < t < off + air else 0.
    dangle = math.sin(math.pi * min(max((t - off) / air, 0), 1)) if off < t < off + air else 0.
    feet = {side: (np.array([.05 * leg, sg * s['track'][1] * 1.4, lift + .10 * leg * dangle]), R(38) * (ease(t, 1.55, off) - ease(t, off + air * .7, off + air))) for side, sg in (('l', 1), ('r', -1))}
    top = mid + frame(0, pitch, 0)[:, 0] * s['trunk']
    arm = float(track(t, (0, 5), (.9, -25), (1.5, -30), (1.72, 165), (off + .4, 160), (off + air + .2, 45), (off + air + .9, 5)))
    hands = {side: hang(s, top + [0, sg * s['shoulders'] / 2, 0], side, R(arm), R(18)) for side, sg in (('l', 1), ('r', -1))}
    return pose(s, mid, pitch, feet, hands, knees=.5)


MOVES = dict(  # function, who, what of it is measured
    knuckle_walk=(None, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    upright_walk=(upright, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    chest_beat=(chest_beat, ('gorilla',), 'timing'),
    look_around=(look_around, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    carry_walk=(carry, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    sit_down=(sit, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    gallop=(gallop, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    climb=(climb, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    squat_jump=(squat_jump, ('bonobo',), 'timing'))


def skeleton(name, move, s, q, t):
    f = MOVES[move][0]
    return A.skeleton(s, q, t) if f is None else f(s, q, t, name)


def pole(name, move):
    """x, y and radius of the pole the ape climbs, or None."""
    return (0., 0., CLIMB[name][4]) if move == 'climb' else None


def floor(sks, move):
    """Height the camera rides at: it goes up with a climbing ape and stays on the ground otherwise."""
    return [sk[3][2] - .55 * np.linalg.norm(sk[4] - sk[3]) - .25 if move == 'climb' else 0. for sk in sks]


def centre(sk):
    """Point the camera follows, on the ground: smooth, because it comes from hips and shoulders."""
    return (sk[3] + sk[4]) / 2 * [1, 1, 0]
