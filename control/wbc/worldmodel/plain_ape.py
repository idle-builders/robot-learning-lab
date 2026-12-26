"""Plain knuckle-walking chimpanzee, bonobo and gorilla, built from bone lengths and measured walking; depth video and exact joints.

    .venv-pose/bin/python control/wbc/worldmodel/plain_ape.py --species chimp bonobo gorilla --out DIR [--check]

The body is a smooth union of rounded cones around the skeleton, so it has no skin, seams or lumps for the painter to copy.
The walk is solved, not copied: feet and knuckles stay where they land, the trunk moves on at constant speed, and the free
numbers (hip height, trunk pitch, stride, reach, heel rise, hand tilt, shoulder travel) are fitted to published joint angles. Sources and what is
assumed: docs/research/chimp-motion-capture.md. Writes DIR/SPECIES/{depth.npy,truth.npz,scene.json,photo.npy} like ape_scene.py.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

FPS, N, W, H = 16, 81, 832, 480
JOINTS = 'neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split()
# metres; r = radii along each part including about 1.5 cm of coat; angles in degrees, 0 = segment vertical, + = lower end forward,
# at touchdown, a third of the stride and liftoff
SPECIES = dict(
    chimp=dict(arm=.294, fore=.297, hand=.244, thigh=.287, shank=.277, foot=.245, trunk=.50, shoulders=.29, hips=.17, track=(.165, .08),
               r=dict(arm=(.066, .060), fore=(.062, .040), thigh=(.088, .062), shank=(.058, .040), chest=(.155, .150), belly=(.150, .140), pelvis=(.130, .120), neck=.112),
               head=dict(size=1.14, crest=0., ear=1.), speed=.84, stride=1.0, duty=(.67, .66), lag=.58,
               thigh_deg=(31, 15, 13), knee_deg=(14, 29, 63), arm_deg=(-3, -19, -26), elbow_deg=(31, 24, 23), trunk_deg=14, arm_weight=1.),
    bonobo=dict(arm=.267, fore=.273, hand=.234, thigh=.277, shank=.265, foot=.219, trunk=.47, shoulders=.25, hips=.155, track=(.15, .072),
                r=dict(arm=(.055, .050), fore=(.054, .036), thigh=(.076, .056), shank=(.052, .037), chest=(.130, .130), belly=(.125, .120), pelvis=(.112, .108), neck=.088),
                head=dict(size=1.0, crest=0., ear=.7), speed=.95, stride=1.0, duty=(.66, .64), lag=.58,
                thigh_deg=(45, 27, 7), knee_deg=(55, 74, 88), arm_deg=(-3, -19, -26), elbow_deg=(31, 24, 23), trunk_deg=22, arm_weight=.3),
    gorilla=dict(arm=.43, fore=.345, hand=.29, thigh=.365, shank=.30, foot=.29, trunk=.60, shoulders=.42, hips=.24, track=(.235, .115),
                 r=dict(arm=(.095, .085), fore=(.088, .060), thigh=(.115, .085), shank=(.078, .056), chest=(.235, .205), belly=(.235, .210), pelvis=(.185, .165), neck=.165),
                 head=dict(size=1.42, crest=1., ear=.45), speed=.85, stride=1.12, duty=(.674, .65), lag=.525,
                 thigh_deg=(32, 5, -15), knee_deg=(13, 27, 38), arm_deg=(23, 2, -20), elbow_deg=(8, 0, 4), trunk_deg=15, arm_weight=1.))
R = np.radians


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def swing(u, x0, x1, v):
    """Fore-aft swing from x0 to x1 that leaves and lands at the ground's own speed (v per unit of u, backwards)."""
    a, b = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
    return a * x0 + (1 - a) * x1 + (b + u**3 - u**2) * -v


def two_bone(x, z, l1, l2, side):
    """Angles of upper and lower segment (0 = down, + = lower end forward) that reach (x, z); side +1 bends the knee, -1 the elbow."""
    d = np.sqrt(x * x + z * z)
    over = np.maximum(d - .999 * (l1 + l2), 0)
    d = np.minimum(d, .999 * (l1 + l2))
    a = np.arctan2(x, -z)
    k = np.arccos(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
    up = a + side * k
    lo = np.arctan2(d * np.sin(a) - l1 * np.sin(up), d * np.cos(a) - l1 * np.cos(up))
    return up, lo, over


def limbs(s, q, ph):
    """Sagittal solution of one hind limb and one fore limb at their own cycle phases ph (0 = touchdown)."""
    h, pitch, stride, foot_at, hand_at, rise, tilt0, tilt1, reach, ride = q
    df, dh = s['duty']
    # foot: ball planted at x = 0 of the stance, heel rises from 45 % of stance; ankle sits behind and above the ball
    ball, ah = .55 * s['foot'], .30 * s['foot']
    st = ph < dh
    u = np.where(st, ph / dh, (ph - dh) / (1 - dh))
    x = np.where(st, foot_at + dh * stride * (.5 - u), swing(u, foot_at - dh * stride / 2, foot_at + dh * stride / 2, (1 - dh) * stride))
    z = np.where(st, 0, .30 * s['foot'] * np.sin(np.pi * u)**2)
    heel = np.where(st, rise * smooth((u - .4) / .75), rise * smooth(.8) * (1 - smooth(u / .8)))
    ank = np.stack([x - ball * np.cos(heel) + ah * np.sin(heel), z + ah * np.cos(heel) + ball * np.sin(heel)], -1)
    thigh, shank, o1 = two_bone(ank[..., 0], ank[..., 1] - h, s['thigh'], s['shank'], 1)
    # hand: knuckles planted, the back of the hand tips over them
    st = ph < df
    u = np.where(st, ph / df, (ph - df) / (1 - df))
    xh = np.where(st, hand_at + df * stride * (.5 - u), swing(u, hand_at - df * stride / 2, hand_at + df * stride / 2, (1 - df) * stride))
    zh = np.where(st, 0, .34 * s['hand'] * np.sin(np.pi * u)**2)
    tilt = np.where(st, tilt0 + (tilt1 - tilt0) * u, tilt1 + (tilt0 - tilt1) * smooth(u) - .7 * np.sin(np.pi * u)**2)
    back = .47 * s['hand']
    wr = np.stack([xh - back * np.sin(tilt), zh + back * np.cos(tilt)], -1)
    # the shoulder blade slides with the arm, forward at touchdown and back at liftoff, and the shoulder rides up over the planted arm
    slide = reach * np.where(st, np.cos(np.pi * u), -np.cos(np.pi * u))
    sh = np.array([s['trunk'] * np.cos(pitch), h + s['trunk'] * np.sin(pitch)])
    up = ride * np.where(st, np.sin(np.pi * u), 0)
    arm, fore, o2 = two_bone(wr[..., 0] - slide, wr[..., 1] - sh[1] - up, s['arm'], s['fore'], -1)
    return dict(thigh=thigh, shank=shank, heel=heel, ankle=ank, arm=arm, fore=fore, tilt=tilt, wrist=wr, slide=slide, ride=up, knuckle=np.stack([xh, zh], -1), ball=np.stack([x, z], -1), over=o1 + o2)


def fit(s):
    leg, arm = s['thigh'] + s['shank'], s['arm'] + s['fore']
    q0 = np.array([.95 * leg + .06, R(s['trunk_deg']), s['stride'], .05, -.05, R(55), R(15), R(-25), .03, .02])
    lo = np.array([.6 * leg, R(4), .72 * s['stride'], -.25, -.35, R(25), R(-5), R(-60), 0, 0])
    hi = np.array([leg + .08, R(32), 1.15 * s['stride'], .35, .25, R(75), R(35), R(5), .16 * s['trunk'], .12 * s['trunk']])
    t = np.array([0., .33, .645])

    def res(q):
        k = limbs(s, q, t)
        g = limbs(s, q, np.linspace(0, 1, 60, endpoint=False))
        d = lambda a, b: (np.degrees(a) - np.array(b)) / 8
        return np.concatenate([d(k['thigh'], s['thigh_deg']), d(k['thigh'] - k['shank'], s['knee_deg']),
                               s['arm_weight'] * d(k['arm'], s['arm_deg']), s['arm_weight'] * d(k['fore'] - k['arm'], s['elbow_deg']),
                               [(np.degrees(q[1]) - s['trunk_deg']) / 6, (q[2] / s['stride'] - 1) / .08], g['over'] * 200, (q - q0) * .05])
    q = least_squares(res, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi)).x
    k = limbs(s, q, t)
    deg = lambda a: [int(round(v)) for v in np.degrees(a)]
    report = {n: dict(walk=deg(a), measured=list(s[m])) for n, a, m in (
        ('thigh', k['thigh'], 'thigh_deg'), ('knee', k['thigh'] - k['shank'], 'knee_deg'), ('upper arm', k['arm'], 'arm_deg'), ('elbow', k['fore'] - k['arm'], 'elbow_deg'))}
    report.update(hip_height=round(q[0], 3), trunk_pitch=round(math.degrees(q[1]), 1), stride=round(q[2], 3), stride_s=round(q[2] / s['speed'], 2), speed=s['speed'],
                  unreachable_mm=round(1000 * limbs(s, q, np.linspace(0, 1, 200))['over'].max(), 1))
    return q, report


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array(dict(x=[[1, 0, 0], [0, c, -s], [0, s, c]], y=[[c, 0, s], [0, 1, 0], [-s, 0, c]], z=[[c, -s, 0], [s, c, 0], [0, 0, 1]])[axis])


def skeleton(s, q, t):
    """All joints at time t: x forward, y left, z up. Touchdown of the left foot at phase 0."""
    h, pitch, stride, *_ = q
    T = stride / s['speed']
    c = t / T
    x0 = s['speed'] * t
    J, extra = {}, {}
    # small trunk movements (assumed): twice-a-stride bob, once-a-stride sway, roll and yaw
    bob, sway = .012 * s['trunk'] * math.cos(4 * math.pi * (c - .1)), .035 * s['trunk'] * math.sin(2 * math.pi * (c + .05))
    roll, yaw = R(2.5) * math.sin(2 * math.pi * (c + .05)), R(4) * math.cos(2 * math.pi * c)
    B = rot('z', yaw) @ rot('y', -pitch) @ rot('x', roll)
    mid = np.array([x0, sway, h + bob])
    top = mid + B @ [s['trunk'], 0, 0]
    for side, sg, off in (('l', 1, 0.), ('r', -1, .5)):
        k = limbs(s, q, np.array([(c - off) % 1]))
        a = limbs(s, q, np.array([(c - off - s['lag']) % 1]))
        hip = mid + B @ [0, sg * s['hips'] / 2, 0]
        ball = np.array([x0 + k['ball'][0, 0], sg * s['track'][1], k['ball'][0, 1]])
        ank = np.array([x0 + k['ankle'][0, 0], sg * s['track'][1], k['ankle'][0, 1]])
        sh = top + B @ [0, sg * s['shoulders'] / 2, -.10 * s['trunk']] + [a['slide'][0], 0, .10 * s['trunk'] + a['ride'][0]]
        front = s['trunk'] * math.cos(pitch)
        kn = np.array([x0 + front + a['knuckle'][0, 0], sg * s['track'][0], a['knuckle'][0, 1]])
        wr = np.array([x0 + front + a['wrist'][0, 0], sg * (s['track'][0] + .01), a['wrist'][0, 1]])

        def bend(p, e, l1, l2, way, out):
            v = e - p
            d = np.linalg.norm(v)
            if d > .999 * (l1 + l2):  # the sideways offsets make the limb a little longer than in the side view
                p = e - v / d * .999 * (l1 + l2)
                v, d = e - p, .999 * (l1 + l2)
            u = v / d
            along = (l1 * l1 + d * d - l2 * l2) / (2 * d)
            n = np.array(way) + [0, out, 0]
            n = n - u * (n @ u)
            return p, p + u * along + n / np.linalg.norm(n) * math.sqrt(max(l1 * l1 - along * along, 0))
        hip, knee = bend(hip, ank, s['thigh'], s['shank'], (1, 0, 0), .22 * sg)
        sh, elb = bend(sh, wr, s['arm'], s['fore'], (-1, 0, 0), .25 * sg)
        J.update({f'{side}_hip': hip, f'{side}_knee': knee, f'{side}_ankle': ank, f'{side}_toe': ball, f'{side}_shoulder': sh, f'{side}_elbow': elb, f'{side}_wrist': wr, f'{side}_hand': kn})
        extra[side] = dict(heel=k['heel'][0], tilt=a['tilt'][0])
    hs = s['head']['size']
    J['neck'] = top + B @ [.05 * s['trunk'], 0, .10 * s['trunk']]
    J['head'] = J['neck'] + rot('z', yaw * .3) @ (np.array([.125, 0, .055]) * hs + [0, 0, .01 * math.cos(4 * math.pi * (c - .05))])
    return J, extra, B, mid, top


def body(s, J, extra, B, mid, top):
    """Rounded cones (a, b, ra, rb, lateral direction, width factors at a and b, group). A group is one continuous surface; groups blend."""
    P = []
    r, tr = s['r'], s['trunk']
    Y = B @ [0, 1, 0]

    def cone(a, b, ra, rb, lat=Y, wide=1., group=None):
        w = wide if isinstance(wide, tuple) else (wide, wide)
        P.append((np.asarray(a, float), np.asarray(b, float), ra, rb, np.asarray(lat, float), w[0], w[1], group or f'part{len(P)}'))
    at = lambda x, z: mid + B @ [x * tr, 0, z * tr]
    w = lambda k: r[k][0] / r[k][1]
    rump, waist, ribs, top_ = r['pelvis'][1], r['belly'][1], r['chest'][1], r['chest'][1] * .84
    for x0, z0, x1, z1, r0, r1, w0, w1 in ((-.02, .0, .16, -.01, rump * .94, rump, w('pelvis'), w('pelvis')), (.16, -.01, .42, -.06, rump, waist, w('pelvis'), w('belly')),
                                           (.42, -.06, .66, -.05, waist, ribs, w('belly'), w('chest')), (.66, -.05, .95, .0, ribs, top_, w('chest'), w('chest') * .9)):
        cone(at(x0, z0), at(x1, z1), r0, r1, wide=(w0, w1), group='trunk')
    head, neck = J['head'], J['neck']
    cone(top + B @ [-.16 * tr, 0, .02 * tr], head + [-.03, 0, -.015], r['neck'] * 1.25, r['neck'] * .92)
    hs, F = s['head']['size'], rot('z', math.atan2(*(head - neck)[[1, 0]]) * .5)
    at = lambda x, y, z: head + F @ (np.array([x, y, z]) * hs)
    fy = F @ [0, 1, 0]
    cone(at(-.035, 0, .015), at(.03, 0, .02), .080 * hs, .074 * hs, fy, .98)
    cone(at(.075, 0, .022), at(.078, 0, .022), .030 * hs, .030 * hs, fy, 1.75)  # brow
    cone(at(.055, 0, -.03), at(.105, 0, -.055), .056 * hs, .040 * hs, fy, 1.12)  # muzzle
    if s['head']['crest']:
        cone(at(-.05, 0, .075), at(-.01, 0, .085), .045 * hs, .040 * hs, fy, .9)
        cone(top + B @ [-.10 * tr, 0, .16 * tr], at(-.07, 0, .045), r['neck'] * .8, .060 * hs)
    e = s['head']['ear']
    for sg in (1, -1):
        c = at(-.005, sg * .083, .012)
        cone(c, c + [0, 0, .016 * e], .024 * e, .026 * e, F @ [.35, sg, 0] / np.hypot(1, .35), .42)
    for side, sg in (('l', 1), ('r', -1)):
        j = lambda n: J[f'{side}_{n}']
        cone(top + B @ [-.10 * tr, sg * .25 * s['shoulders'], 0], j('shoulder'), r['chest'][1] * .62, r['arm'][0] * 1.02)
        cone(j('shoulder'), j('elbow'), r['arm'][0], r['arm'][1], group=side + 'arm')
        m = j('elbow') + .3 * (j('wrist') - j('elbow'))
        cone(j('elbow'), m, r['arm'][1], r['fore'][0], group=side + 'arm')
        cone(m, j('wrist'), r['fore'][0], r['fore'][1], group=side + 'arm')
        hl = s['hand']
        kn = j('hand')
        cone(j('wrist'), j('wrist') + .62 * (kn - j('wrist')), r['fore'][1] * .92, .135 * hl, [0, 1, 0], 1.25)
        cone(kn + [-.10 * hl, 0, .125 * hl], kn + [.07 * hl, 0, .125 * hl], .125 * hl, .105 * hl, [0, 1, 0], 1.45)  # fist
        cone(mid + B @ [.02 * tr, sg * .3 * s['hips'], -.02 * tr], j('hip'), r['pelvis'][1] * .8, r['thigh'][0] * 1.05)
        cone(j('hip'), j('knee'), r['thigh'][0] * 1.05, r['thigh'][1], group=side + 'leg')
        m = j('knee') + .3 * (j('ankle') - j('knee'))
        cone(j('knee'), m, r['thigh'][1], r['shank'][0], group=side + 'leg')
        cone(m, j('ankle'), r['shank'][0], r['shank'][1], group=side + 'leg')
        fl, ball, hl_ = s['foot'], j('toe'), extra[side]['heel']
        back = rot('y', hl_)  # heel up turns the foot about the ball
        at_ = lambda x, y, z: ball + back @ (np.array([x, sg * y, z]) * fl)
        cone(at_(-.62, 0, .13), j('ankle'), .125 * fl, r['shank'][1] * .95)
        cone(at_(-.60, 0, .125), at_(0, 0, .095), .12 * fl, .095 * fl, [0, 1, 0], 1.45)
        cone(ball + [0, 0, .09 * fl], ball + np.array([.26, .03 * sg, .06]) * fl, .09 * fl, .055 * fl, [0, 1, 0], 1.7)  # toes stay flat
        cone(at_(-.22, -.08, .09), ball + np.array([.04, -.25 * sg, .06]) * fl, .075 * fl, .055 * fl, [0, 1, 0], 1.1)  # big toe
    return P


class Shape:
    def __init__(self, P, blend, dev):
        f = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=dev)
        a, b = np.array([p[0] for p in P]), np.array([p[1] for p in P])
        L = np.maximum(np.linalg.norm(b - a, axis=1), 1e-5)
        ax = (b - a) / L[:, None]
        lat = np.array([p[4] for p in P])
        lat = lat - ax * (lat * ax).sum(1, keepdims=True)
        lat /= np.linalg.norm(lat, axis=1, keepdims=True)
        self.a, self.ax, self.lat, self.dep, self.L = f(a), f(ax), f(lat), f(np.cross(ax, lat)), f(L)
        self.ra, self.rb, self.wa, self.wb = (f([p[i] for p in P]) for i in (2, 3, 5, 6))
        names = [p[7] for p in P]
        self.groups = [torch.tensor([i for i, n in enumerate(names) if n == g], device=dev) for g in dict.fromkeys(names)]
        self.k = blend

    def __call__(self, p):
        v = p[:, None] - self.a
        x = (v * self.ax).sum(-1)
        h = (x / self.L).clamp(0, 1)
        w = self.wa + (self.wb - self.wa) * h
        y, z = (v * self.lat).sum(-1) / w, (v * self.dep).sum(-1)
        # ends are squeezed with the cross-section, so wide parts stay rounded
        d = torch.sqrt((x - h * self.L)**2 + y * y + z * z) - (self.ra + (self.rb - self.ra) * h)
        d = d * w.clamp(max=1.)
        d = torch.stack([d[:, g].amin(1) for g in self.groups], 1)
        return -self.k * torch.logsumexp(-d / self.k, 1)


def render(shape, cam, rows, f, near, far, dev):
    """Sphere-traced distance along the view axis (inf where nothing is hit) and the surface normal."""
    c, Rm = cam
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.stack([(xx + .5 - W / 2) / f, -(yy + .5 - H / 2) / f, -np.ones_like(xx, float)], -1).reshape(-1, 3)
    x0, x1, y0, y1 = rows
    keep = ((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)).ravel()
    D = torch.tensor(d[keep] @ Rm.T, dtype=torch.float32, device=dev)
    n = D.norm(dim=1)
    o = torch.tensor(c, dtype=torch.float32, device=dev)
    t = torch.full((len(D),), near, device=dev)
    for _ in range(70):
        t = t + .8 * shape(o + D * t[:, None]) / n
        t = t.clamp(max=far)
    p = o + D * t[:, None]
    hit = (shape(p) < .003) & (t < far * .99)
    e, g = .004, []
    for i in range(3):
        q = torch.zeros(3, device=dev)
        q[i] = e
        g.append(shape(p + q) - shape(p - q))
    g = torch.stack(g, 1)
    g = g / g.norm(dim=1, keepdim=True).clamp(min=1e-9)
    z, nor = np.full(H * W, np.inf), np.zeros((H * W, 3))
    hit, t, g = hit.cpu().numpy(), t.cpu().numpy(), g.cpu().numpy()
    idx = np.flatnonzero(keep)[hit]
    z[idx], nor[idx] = t[hit], g[hit]
    return z.reshape(H, W), nor.reshape(H, W, 3)


def camera(eye, look):
    z = (eye - look) / np.linalg.norm(eye - look)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return eye, np.stack([x, np.cross(z, x), z], 1)


def project(cam, p, f):
    q = (np.asarray(p) - cam[0]) @ cam[1]
    return np.stack([W / 2 + f * q[..., 0] / -q[..., 2], H / 2 - f * q[..., 1] / -q[..., 2]], -1), -q[..., 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--species', nargs='+', choices=sorted(SPECIES), default=sorted(SPECIES))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--yaw', type=float, default=20, help='camera turn from a pure side view, degrees, towards the front')
    ap.add_argument('--check', action='store_true', help='one pose from side, front, back and above instead of the video')
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    f = W * 50 / 36
    for name in a.species:
        s = SPECIES[name]
        q, report = fit(s)
        print(name, json.dumps(report), flush=True)
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        size = q[0] + s['trunk'] * math.sin(q[1]) + .25  # about the height of the walking animal
        views = [(-90 + x, .35) for x in (0, 90, -90)] + [(-90, 3.)] if a.check else [(-90 + a.yaw, .35)]
        times = [0.] if a.check else np.arange(N) / FPS
        depth, mask, photo, J3, J2, vis = [], [], [], [], [], []
        for t in times:
            # the ape faces +x and is seen from its left, so it walks to the left of the picture
            sk = skeleton(s, q, t)
            shape = Shape(body(s, *sk), .021 * size, dev)
            J = np.array([sk[0][j] for j in JOINTS])
            for az, up in views:
                look = np.array([s['speed'] * t + .30 * s['trunk'] + .1, 0, .52 * size])
                w = R(-az)
                eye = look + np.array([math.cos(w), math.sin(w), 0]) * 3.4 * size + [0, 0, up * size]
                cam = camera(eye, look)
                px, z = project(cam, J, f)
                m = .30 * size * f / z.min()
                rows = (px[:, 0].min() - m, px[:, 0].max() + m, px[:, 1].min() - m, px[:, 1].max() + m)
                D, nor = render(shape, cam, rows, f, z.min() - .6 * size, z.max() + .6 * size, dev)
                yy, xx = np.mgrid[0:H, 0:W]
                ray = np.stack([(xx + .5 - W / 2) / f, -(yy + .5 - H / 2) / f, -np.ones_like(xx, float)], -1) @ cam[1].T
                g = np.where(ray[..., 2] < -1e-6, -eye[2] / np.minimum(ray[..., 2], -1e-6), np.inf)
                ape = D < g + .02 * size
                near = np.where(ape, D, g)
                depth.append(1 / near)
                mask.append(ape)
                light = np.array([.3, .5, .8]) / np.linalg.norm([.3, .5, .8])
                shade = .35 + .6 * np.clip(nor @ light, 0, 1)
                X = eye + ray * np.where(np.isfinite(g), g, 0)[..., None]
                tile = ((np.floor(X[..., 0] / .25) + np.floor(X[..., 1] / .25)) % 2) * .08 + .62
                img = np.where(ape, shade, np.where(np.isfinite(g), tile, .9))
                photo.append((np.repeat(img[..., None], 3, 2) * 255).astype(np.uint8))
                J3.append(J)
                J2.append(px)
                x, y = px.round().astype(int).T
                ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                vis.append(ok & (z - near[y.clip(0, H - 1), x.clip(0, W - 1)] < .16 * size))
        photo = np.array(photo)
        if a.check:
            np.save(out / 'views.npy', photo)
            continue
        depth = np.array(depth)
        np.save(out / 'photo.npy', photo)
        np.save(out / 'depth.npy', (depth / depth.max() * 255).round().astype(np.uint8))
        np.savez_compressed(out / 'truth.npz', joints=JOINTS, xyz=np.array(J3), px=np.array(J2), visible=np.array(vis), mask=np.array(mask), fps=FPS)
        (out / 'scene.json').write_text(json.dumps(dict(species=name, **report), indent=1))


if __name__ == '__main__':
    main()
