"""Movements of the plain apes besides the knuckle walk: where trunk, hands and feet are at every moment, as skeletons for plain_ape.py.

Each movement is a function of species table, fitted knuckle walk and time that returns plain_ape.body()'s input. Hands and feet stay where they are planted; knees and
elbows follow. MOVES says who does what, and how much of it is measured: `timing` = from published numbers, `posture` = only the order and shape are described,
timing assumed. Sources: docs/research/ape-movement-physics.md.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))  # on a rented GPU both files lie in one folder
import plain_ape as A  # noqa: E402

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
        wrist = knuckle + (wrist - knuckle) / max(np.linalg.norm(wrist - knuckle), 1e-6) * s['grip'] * s['hand']  # a hand between two poses keeps its length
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
        off = ease(t, up[0] - .05, up[1] - .30) - ease(t, down[0] + .25, down[1] + .05)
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
    """Knuckle walk on three limbs, the left hand (the camera's side: a hidden one gets painted twice) holding something against the chest; trunk a little steeper (Watson 2009, D'Aout 2004: described, not measured)."""
    J, extra, B, mid, top = A.skeleton(s, q, t)
    k = top + B @ [-.10 * s['trunk'], .05, -s['r']['chest'][1] * 1.15]
    w = k + np.array([-.03, .10, -.06])
    sh, elbow = two(J['l_shoulder'], w, s['arm'], s['fore'], (-.6, .5, -.6))
    J.update(l_shoulder=sh, l_elbow=elbow, l_wrist=w, l_hand=k)
    z = (w - k) / np.linalg.norm(w - k)
    x = np.cross([0, 1., 0], z)
    x /= np.linalg.norm(x)
    extra['l']['fist'] = np.stack([x, np.cross(z, x), z], 1)
    return J, extra, B, mid, top


# hips behind the feet when sitting, in leg lengths: puts the ankle 0.55 trunks ahead and the knee near 80 degrees as in 8 sitting apes of DeepWild, few and partly from one scene (0.42 before: they knelt)
SEAT = .68


def sit(s, q, t, name, down=(.4, 1.5), up=(3.0, 3.9)):
    """From all fours down on the rump, a moment upright with the hands on the knees, and up again (posture; times assumed)."""
    h, p, feet, ground = stand4(s, q)
    leg, full = reach(s, q)
    k = ease(t, *down) - ease(t, *up)
    floor = s['r']['pelvis'][1] * .95
    m1 = np.array([-SEAT * leg, 0, floor])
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


def grip(s, k, way):
    """Knuckles at k, the wrist one hand's length behind them against `way`."""
    way = np.asarray(way, float)
    return np.asarray(k, float), np.asarray(k, float) - way / np.linalg.norm(way) * s['grip'] * s['hand']


def blend(a, b, k):
    return tuple(np.asarray(x) * (1 - k) + np.asarray(y) * k for x, y in zip(a, b))


def mouth(s, J):
    return J['head'] + np.array([.115, 0, -.085]) * s['head']['size']


def seated(s, q, lean=72):
    """Sitting on the rump, feet flat in front: hips' middle, trunk angle, feet and hands resting on the shins."""
    leg, _ = reach(s, q)
    _, _, feet, _ = stand4(s, q)
    rest = {}
    for side, sg in (('l', 1), ('r', -1)):
        w = np.array([feet[side][0][0] + .10 * leg, sg * (s['track'][1] * 1.2 + .10), .40 * leg])
        rest[side] = grip(s, w + [.13 * leg, -sg * .02, -.09], (.13 * leg, -sg * .02, -.09))
    return np.array([-SEAT * leg, 0, s['r']['pelvis'][1] * .95]), R(lean), feet, rest


def sitting(s, q, t, act):
    """Stays seated, breathing and swaying a little, while act(rest pose, near hand at rest) moves the near (left) hand and the head. Sitting is 62 % of a wild chimp's day (Hunt 1991)."""
    mid, p, feet, hands = seated(s, q)
    p += R(2.5) * math.sin(2 * math.pi * t / 3.1)
    hands['l'], turn = act(pose(s, mid, p, feet, hands, knees=.45), hands['l'])
    return pose(s, mid, p, feet, hands, knees=.45, elbows=.45, head=turn)


def sit_eat(s, q, t, name):
    """Takes something from the ground beside the feet and puts it in the mouth, again and again (posture; times assumed)."""
    def act(sk, rest):
        J = sk[0]
        c = t % 2.2
        low = grip(s, [J['l_toe'][0] + .10, J['l_toe'][1] + .16, .05], (.5, 0, -.9))
        lip = grip(s, mouth(s, J) + [.01, .015, -.01], (-.35, -.45, .8))
        k = ease(c, .45, 1.0) - ease(c, 1.6, 2.15)
        h = blend(low, lip, k)
        out = np.array([.10, .06, 0]) * math.sin(math.pi * k)
        return (h[0] + out, h[1] + out), (0., -R(18) * (1 - k))
    return sitting(s, q, t, act)


def sit_scratch(s, q, t, name):
    """Long strokes over its own side, the rough scratching of chimpanzees (described; times assumed)."""
    def act(sk, rest):
        J, _, B, mid, top = sk
        stroke = math.sin(2 * math.pi * 1.5 * t)
        side = grip(s, mid + B @ [(.55 + .16 * stroke) * s['trunk'], .02, -s['r']['chest'][1] * 1.12], (-.35, -.8, .1))
        k = ease(t, .3, .9) - ease(t, 3.2, 3.8)
        return blend(rest, side, k), (R(16) * k, -R(14) * k)
    return sitting(s, q, t, act)


def sit_beg(s, q, t, name):
    """Holds the open hand out in front, waits and takes it back: the begging gesture of chimpanzees and bonobos (described; times assumed)."""
    def act(sk, rest):
        sh = sk[0]['l_shoulder']
        far = sh + np.array([.93 * (s['arm'] + s['fore']), .06, -.10 + .02 * math.sin(2 * math.pi * t / 1.1)])
        k = ease(t, .4, 1.2) - ease(t, 2.9, 3.7)
        return blend(rest, grip(s, far, (1, 0, .1)), k), (0., R(6) * k)
    return sitting(s, q, t, act)


def forage(s, q, t, name):
    """Stands on three limbs, picks something from the ground with the near hand and eats it (posture; times assumed)."""
    h, p, feet, hands = stand4(s, q)
    c = t % 2.4
    k = ease(c, .75, 1.3) - ease(c, 1.75, 2.3)
    mid = np.array([0, 0, h])
    J = pose(s, mid, p, feet, hands)[0]
    low = grip(s, hands['l'][0] + [.16, .05, .05], (.45, 0, -.9))
    lip = grip(s, mouth(s, J) + [.01, .015, -.01], (.2, -.45, .85))
    hand = blend(low, lip, k)
    out = np.array([.10, .07, 0]) * math.sin(math.pi * k)
    return pose(s, mid, p, feet, dict(hands, l=(hand[0] + out, hand[1] + out)), head=(0., -R(30) * (1 - k)))


def drink(s, q, t, name):
    """Lowers chest and mouth to the ground on bent arms and legs and comes up again (posture; times assumed)."""
    h, p, feet, hands = stand4(s, q)
    k = ease(t, .4, 1.4) - ease(t, 3.0, 3.9)
    sip = .012 * math.sin(2 * math.pi * 1.6 * t) * k
    low = .66 * h
    p1 = math.asin(max(-.6, (.27 * s['head']['size'] - low) / s['trunk']))
    return pose(s, np.array([-.06 * k, 0, h + (low - h) * k]), p + (p1 - p) * k + sip, feet, hands, elbows=.25 + .5 * k, knees=.22 + .3 * k, head=(0., -R(48) * k))


def pluck(s, t, side, sg, top, pt):
    """The near hand goes far up, takes hold and comes down to the mouth; the other hangs."""
    sh = top + [0, sg * s['shoulders'] / 2, 0]
    free = hang(s, sh, side, -R(4), R(30))
    if sg < 0:
        return free, 1., (0., 0.)
    high = grip(s, sh + np.array([.26, .02, .92]) * (s['arm'] + s['fore']), (.15, 0, 1))
    front = grip(s, top + np.array([.30, .03, .10]), (-.3, -.3, .8))
    k, m = ease(t, .9, 1.7), ease(t, 2.0, 2.8)
    return blend(blend(free, high, k), front, m), 1., (0., R(24) * float(track(t, (1.0, 0), (1.5, 1), (2.1, 1), (2.7, 0))))


def reach_up(s, q, t, name):
    """Up on two legs to reach for food overhead, the most common reason apes stand upright (Hunt 1992: described; times assumed)."""
    return rise(s, q, t, name, pluck, down=(3.1, 3.9), pitch=78, high=.90)


def flail(s, t, side, sg, top, pt):
    """Both arms up and out, waved in turn."""
    sh = top + [0, sg * s['shoulders'] / 2, 0]
    u = math.sin(2 * math.pi * .9 * t + (0 if sg > 0 else math.pi))
    a, l = R(20 + 45 * u), .90 * (s['arm'] + s['fore'])
    k = sh + np.array([.62 * l * math.cos(a), sg * .50 * l, .75 * l * math.sin(a) + .15 * l])
    return grip(s, k, (.5, sg * .3, .6)), ease(t, .8, 1.4) - ease(t, 2.6, 3.1), (0., 0.)


def swagger(s, q, t, name):
    """Upright display with both arms waved (chimpanzee bipedal swagger: described; times assumed)."""
    return rise(s, q, t, name, flail, pitch=74, high=.86)


def climb_down(s, q, t, name):
    """The climb backwards: apes come down rump first, hands above (King 2024: described; the timing is taken from the way up)."""
    return climb(s, q, 5.5 - t, name)  # from high enough that it is still off the ground after four seconds


def bar(s):
    """Height and radius of the branch an ape hangs from: the feet stay off the ground."""
    return .45 + s['thigh'] + s['shank'] + s['trunk'] + s['arm'] + s['fore'], .035


def dangling(s, sh, axis, k=1.):
    """Feet below a hanging trunk with bent knees; axis points from the hips to the shoulders."""
    leg = s['thigh'] + s['shank']
    hips = sh - axis * s['trunk']
    ahead = np.array([axis[2], 0, -axis[0]])
    return {side: (hips - axis * .74 * leg + ahead * (.24 + .10 * sg * k) * leg + [0, sg * .10, 0], R(28)) for side, sg in (('l', 1), ('r', -1))}


def on_bar(s, x, y=0.):
    high, rad = bar(s)
    return grip(s, (x, y, high + rad * .6), (.25, 0, 1))


def arm_hang(s, q, t, name):
    """Hangs from a branch by both hands and swings, lets go with the near hand and takes hold again (4.4 % of a wild chimp's day, Hunt 1991). Swings at the speed of a free pendulum."""
    high, rad = bar(s)
    arm = s['arm'] + s['fore'] + s['grip'] * s['hand']
    T = 2 * math.pi * math.sqrt((arm + .55 * s['trunk']) / 9.81)
    a = R(13) * math.cos(2 * math.pi * t / T)
    one = ease(t, 1.1, 1.6) - ease(t, 2.6, 3.2)
    top = np.array([math.sin(a), 0, -math.cos(a)]) * (.90 + .05 * one) * arm + [0, 0, high]
    b = a * 1.25 + R(4) * math.sin(2 * math.pi * t / T)
    axis = np.array([-math.sin(b), 0, math.cos(b)])
    mid = top - axis * s['trunk']
    hands = dict(l=on_bar(s, .13), r=on_bar(s, -.13))
    loose = hang(s, top + [0, s['shoulders'] / 2, 0], 'l', a + R(6), R(35))
    dip = np.array([.10, .10, 0]) * math.sin(math.pi * one)
    hands['l'] = tuple(x + dip for x in blend(hands['l'], loose, one))
    return pose(s, mid, R(90) + b, dangling(s, top, axis), hands, roll=0., knees=.35, elbows=.6, twist=-R(14) * one, head=(R(10) * one, -R(38)))


def swing_along(s, q, t, name):
    """Hand over hand along a branch, one hand always holding on; a step takes half a pendulum swing (no ape's timing is published in usable form)."""
    high, rad = bar(s)
    arm = s['arm'] + s['fore'] + s['grip'] * s['hand']
    T = math.pi * math.sqrt((arm + .55 * s['trunk']) / 9.81)
    d = 1.05 * (s['arm'] + s['fore'])
    n = math.floor(t / T + .5)
    u = t / T - n  # -.5 .. .5 around the moment under the holding hand
    x = d * (u + .05 * math.sin(2 * math.pi * u))
    turn = R(24) * math.sin(math.pi * u) * (1 if n % 2 == 0 else -1)  # left hand holds on even steps
    top = np.array([n * d + x, 0, high - math.sqrt((.90 * arm)**2 - x * x)])
    b = R(17) * math.sin(math.pi * u) * math.cos(math.pi * u) * 2 * .8
    axis = np.array([-math.sin(b), 0, math.cos(b)])
    hands = {}
    for side, odd in (('l', 0), ('r', 1)):
        if n % 2 == odd:
            hands[side] = on_bar(s, n * d)
        else:
            w = min(max((u + .5 - .10) / .80, 0), 1)
            g = float(A.smooth(np.array(w)))
            k, wr = on_bar(s, (n - 1 + 2 * g) * d)
            low = np.array([0, (.20 if side == 'l' else -.20), -.50 * arm]) * math.sin(math.pi * g)**2
            hands[side] = k + low, wr + low
    return pose(s, top - axis * s['trunk'], R(90) + b, dangling(s, top, axis, math.sin(math.pi * u)), hands, twist=turn, yaw=-turn * .3, knees=.35, elbows=.6, head=(-turn * .7, -R(38)))


def tumble(s, sk, angle, x=0.):
    """A whole pose turned head-backwards by `angle` and laid on the ground again, moved ahead by x."""
    J, extra, B, mid, top = sk
    M = A.rot('y', -angle)
    J = {k: M @ (v - mid) for k, v in J.items()}
    top, B = M @ (top - mid), M @ B
    hs = s['head']['size']
    low = min([-s['r']['pelvis'][1] * .95, top[2] - s['r']['chest'][1] * .9, J['head'][2] - .10 * hs, (M @ (sk[0]['neck'] - mid))[2] - s['r']['neck']] +
              [J[f'{a}_{b}'][2] - r for a in 'lr' for b, r in (('toe', 0.), ('ankle', .04), ('knee', .05), ('elbow', .04), ('wrist', .03), ('hand', 0.))])
    v = np.array([mid[0] + x, 0, -low])
    look = {k: {n: (M @ m if n in ('fist', 'sole', 'toes') else m) for n, m in e.items()} for k, e in extra.items()}
    d = sk[0]['head'] - sk[0]['neck']
    look['head'] = M @ A.rot('z', math.atan2(d[1], d[0]) * .5)
    return {k: p + v for k, p in J.items()}, look, B, v, top + v


def rock_back(s, q, t, name):
    """From sitting back onto the back, rocking there with the feet in its hands, and up again: play (described; times assumed)."""
    mid, p, feet, rest = seated(s, q)
    leg, _ = reach(s, q)
    k = ease(t, .4, 1.3) - ease(t, 3.0, 3.9)
    feet = {side: (b + np.array([-.05 * leg, sg * .04, .42 * leg]) * k, R(-10) * k) for (side, (b, _)), sg in zip(feet.items(), (1, -1))}
    hold = {side: grip(s, feet[side][0] + [.02, sg * .05, .05], (.7, -sg * .5, -.1)) for side, sg in (('l', 1), ('r', -1))}
    hands = {side: blend(rest[side], hold[side], k) for side in 'lr'}
    a = (R(108) + R(13) * math.sin(2 * math.pi * .75 * (t - 1.3))) * k
    return tumble(s, pose(s, mid, p - R(12) * k, feet, hands, knees=.6, elbows=.45 + 3 * k, head=(0., -R(20) * k)), a, -.16 * a)


def somersault(s, q, t, name):
    """Crouch, forward roll over the back, crouch: play (described; times assumed)."""
    h, p, feet, ground = stand4(s, q)
    leg, _ = reach(s, q)
    k = ease(t, .3, 1.0) - ease(t, 2.6, 3.4)
    a = 2 * math.pi * float(A.smooth(np.array((t - .8) / 1.9)))
    low = np.array([0, 0, .40 * leg])
    mid = np.array([0, 0, h]) * (1 - k) + (low + [-.10 * leg, 0, 0]) * k
    tuck = {side: grip(s, feet[side][0] + [.16 * leg, sg * .06, .10], (.3, -sg * .3, -.9)) for side, sg in (('l', 1), ('r', -1))}
    hands = {side: blend(ground[side], tuck[side], k) for side in 'lr'}
    sk = pose(s, mid, p + (R(8) - p) * k, feet, hands, knees=.5, elbows=.5 + 2.5 * k, head=(0., -R(55) * k))
    if a <= 0 or a >= 2 * math.pi:
        J, extra, B, m, top = sk
        v = np.array([.30 * a, 0, 0])
        return {n: x + v for n, x in J.items()}, extra, B, m + v, top + v
    return tumble(s, sk, -a, .30 * a)


MOVES = dict(  # function, who, what of it is measured
    knuckle_walk=(None, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    upright_walk=(upright, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    chest_beat=(chest_beat, ('gorilla',), 'timing'),
    look_around=(look_around, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    carry_walk=(carry, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    sit_down=(sit, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    gallop=(gallop, ('chimp', 'bonobo', 'gorilla'), 'posture'),
    climb=(climb, ('chimp', 'bonobo', 'gorilla'), 'timing'),
    squat_jump=(squat_jump, ('bonobo',), 'timing'),
    **{f.__name__: (f, ('chimp', 'bonobo', 'gorilla'), 'posture') for f in (sit_eat, sit_scratch, sit_beg, forage, drink, reach_up, swagger, climb_down, arm_hang, swing_along, rock_back, somersault)})


def skeleton(name, move, s, q, t):
    f = MOVES[move][0]
    return A.skeleton(s, q, t) if f is None else f(s, q, t, name)


def pole(name, move, s=None):
    """The pole the ape climbs ('z', x, y, radius) or the branch it hangs from ('x', y, z, radius), or None."""
    if move in ('climb', 'climb_down'):
        return 'z', 0., 0., CLIMB[name][4]
    return ('x', 0., *bar(s)) if move in ('arm_hang', 'swing_along') else None


def floor(sks, move):
    """Height the camera rides at: it goes up and down with a climbing ape, waits below a hanging one and stays on the ground otherwise."""
    if move in ('arm_hang', 'swing_along'):
        return [min(sk[0][f'{side}_toe'][2] for sk in sks for side in 'lr') - .25] * len(sks)
    return [sk[3][2] - .55 * np.linalg.norm(sk[4] - sk[3]) - .25 if move in ('climb', 'climb_down') else 0. for sk in sks]


def centre(sk, move=None):
    """Point the camera follows, on the ground: smooth, because it comes from hips and shoulders."""
    if move == 'arm_hang':  # the camera does not swing with it
        return np.zeros(3)
    return (sk[3] + sk[4]) / 2 * [1, 1, 0]
