"""Plain knuckle-walking chimpanzee, bonobo and gorilla, built from bone lengths and measured walking; depth video and exact joints.

    .venv-pose/bin/python control/ape_movement/shared/plain_ape.py --species chimp bonobo gorilla --out DIR [--check]

The body is a smooth union of rounded cones around the skeleton, so it has no skin, seams or lumps for the painter to copy.
The walk is solved, not copied: feet and knuckles stay where they land, the trunk moves on at constant speed, and the free
numbers (hip height, trunk pitch, stride, reach, heel rise, hand tilt, shoulder travel) are fitted to published joint angles. Sources and what is
assumed: docs/research/chimp-motion-capture.md. Writes DIR/SPECIES/{depth.npy,truth.npz,scene.json,photo.npy} and the
same walk as a film layout for painters that take pictures, not depth: clay.npy (grey), key.npy (green screen, one colour per body
part) and natural.npy (rough true colours). Marks on the ground and a hedge stand still in the world, so the forward movement shows.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

CX, CY = .5, .5  # where the camera's axis meets the picture, as shares of its size
FPS, N, W, H = 16, 81, 832, 480  # Wan; LTX takes 24, 97, 960, 544 (--format ltx)
JOINTS = 'neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split()
# metres; r = radii along each part including about 1.5 cm of coat; angles in degrees, 0 = segment vertical, + = lower end forward,
# at touchdown, a third of the stride and liftoff
# trunk movement of the two walking male gorillas, as (size, moment of its peak in shares of a stride after the left foot lands): bob and sway in
# trunk lengths, roll (left side up) and yaw (left side back) in degrees. Borrowed for chimp and bonobo: nothing is published for them.
WALK = dict(bob_hip=(.012, .33), bob_shoulder=(.008, .31), sway_hip=(.045, .97), sway_shoulder=(.038, .42), roll_hip=(1.8, .46), roll_shoulder=(5., .98), yaw_hip=(5.7, .44),
            yaw_shoulder=(3.9, .42))
SPECIES = dict(
    chimp=dict(arm=.294, fore=.297, hand=.244, grip=.60, thigh=.287, shank=.277, foot=.245, trunk=.575, lift=(.10, .05), sway=WALK, shoulders=.29, hips=.17, track=(.165, .08),
               r=dict(arm=(.066, .060), fore=(.062, .040), thigh=(.088, .062), shank=(.058, .040), chest=(.155, .150), belly=(.150, .140), pelvis=(.130, .120), neck=.112),
               head=dict(size=1.14, crest=0., ear=1.), speed=.84, stride=1.0, duty=(.67, .66), lag=.58,
               thigh_deg=(31, 15, 13), knee_deg=(14, 29, 63), arm_deg=(-3, -19, -26), elbow_deg=(31, 24, 23), trunk_deg=14, arm_weight=1.),
    bonobo=dict(arm=.267, fore=.273, hand=.234, grip=.60, thigh=.277, shank=.265, foot=.219, trunk=.595, lift=(.22, .06), sway=WALK, shoulders=.25, hips=.155, track=(.15, .072),
                r=dict(arm=(.055, .050), fore=(.054, .036), thigh=(.076, .056), shank=(.052, .037), chest=(.130, .130), belly=(.125, .120), pelvis=(.112, .108), neck=.088),
                head=dict(size=1.0, crest=0., ear=.7), speed=.95, stride=1.0, duty=(.66, .64), lag=.58,
                thigh_deg=(45, 27, 7), knee_deg=(55, 74, 88), arm_deg=(-3, -19, -26), elbow_deg=(31, 24, 23), trunk_deg=22, arm_weight=.3),
    # lengths, angles, timing and trunk movement of the two males in gorilla_check.py; radii as before
    gorilla=dict(arm=.405, fore=.336, hand=.29, grip=.62, ankle=.40, land=((.40, .05, -.22), (.41, .084, -.22)), thigh=.371, shank=.294, foot=.265, trunk=.72, shoulders=.41, hips=.245, track=(.235, .115), lift=(.13, .10),
                 r=dict(arm=(.095, .085), fore=(.088, .060), thigh=(.115, .085), shank=(.078, .056), chest=(.235, .205), belly=(.235, .210), pelvis=(.185, .165), neck=.165),
                 head=dict(size=1.42, crest=1., ear=.45, at=(.065, .012)), speed=.66, stride=1.03, duty=(.674, .65), lag=.53,
                 thigh_deg=(26, 2, -16), knee_deg=(6, 12, 28), arm_deg=(26, 2, -19), elbow_deg=(2, -1, 3), trunk_deg=14.5, arm_weight=1.,
                 sway=WALK))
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


def carried(s, part, half, c):
    """How far the trunk's own movement carries the left hip or shoulder forward and up at moment c of the stride, metres."""
    m = s['sway']
    w = lambda k, n=1: m[k + part][0] * np.cos(2 * np.pi * n * (c - m[k + part][1]))
    return -half * np.sin(R(w('yaw_'))), half * np.sin(R(w('roll_'))) + s['trunk'] * w('bob_', 2)


def limbs(s, q, ph):
    """Sagittal solution of one hind limb and one fore limb at their own cycle phases ph (0 = touchdown)."""
    h, pitch, stride, foot_at, hand_at, rise, tilt0, tilt1, reach, ride = q
    df, dh = s['duty']
    # foot: ball planted at x = 0 of the stance, heel rises from 45 % of stance; ankle sits behind and above the ball
    ball, ah = .55 * s['foot'], s.get('ankle', .30) * s['foot']
    st = ph < dh
    u = np.where(st, ph / dh, (ph - dh) / (1 - dh))
    x = np.where(st, foot_at + dh * stride * (.5 - u), swing(u, foot_at - dh * stride / 2, foot_at + dh * stride / 2, (1 - dh) * stride))
    z = np.where(st, 0, s['lift'][0] * s['foot'] * np.sin(np.pi * u)**2)
    heel = np.where(st, rise * smooth((u - .4) / .75), rise * smooth(.8) * (1 - smooth(u / .8)))
    ank = np.stack([x - ball * np.cos(heel) + ah * np.sin(heel), z + ah * np.cos(heel) + ball * np.sin(heel)], -1)
    fx, fz = carried(s, 'hip', s['hips'] / 2, ph)
    thigh, shank, o1 = two_bone(ank[..., 0] - fx, ank[..., 1] - h - fz, s['thigh'], s['shank'], 1)
    # hand: knuckles planted, the back of the hand tips over them
    st = ph < df
    u = np.where(st, ph / df, (ph - df) / (1 - df))
    xh = np.where(st, hand_at + df * stride * (.5 - u), swing(u, hand_at - df * stride / 2, hand_at + df * stride / 2, (1 - df) * stride))
    zh = np.where(st, 0, s['lift'][1] * s['hand'] * np.sin(np.pi * u)**2)
    tilt = np.where(st, tilt0 + (tilt1 - tilt0) * u, tilt1 + (tilt0 - tilt1) * smooth(u) - .7 * np.sin(np.pi * u)**2)
    back = s['grip'] * s['hand']
    wr = np.stack([xh - back * np.sin(tilt), zh + back * np.cos(tilt)], -1)
    # the shoulder blade slides with the arm, forward at touchdown and back at liftoff, and the shoulder rides up over the planted arm
    slide = reach * np.where(st, np.cos(np.pi * u), -np.cos(np.pi * u))
    sh = np.array([s['trunk'] * np.cos(pitch), h + s['trunk'] * np.sin(pitch)])
    up = ride * np.where(st, np.sin(np.pi * u), 0)
    fx, fz = carried(s, 'shoulder', s['shoulders'] / 2, ph + s['lag'])
    arm, fore, o2 = two_bone(wr[..., 0] - slide - fx, wr[..., 1] - sh[1] - up - fz, s['arm'], s['fore'], -1)
    return dict(thigh=thigh, shank=shank, heel=heel, ankle=ank, arm=arm, fore=fore, tilt=tilt, wrist=wr, slide=slide, ride=up, knuckle=np.stack([xh, zh], -1), ball=np.stack([x, z], -1), over=o1 + o2)


def fit(s):
    leg, arm = s['thigh'] + s['shank'], s['arm'] + s['fore']
    q0 = np.array([.95 * leg + .06, R(s['trunk_deg']), s['stride'], .05, -.05, R(55), R(15), R(-25), .03, .02])
    lo = np.array([.6 * leg, R(4), .72 * s['stride'], -.25, -.35, R(25), R(-5), R(-60), 0, 0])
    hi = np.array([leg + s.get('ankle', .30) * s['foot'], R(32), 1.15 * s['stride'], .35, .25, R(75), R(35), R(5), .16 * s['trunk'], .12 * s['trunk']])
    t = np.array([0., .33, .645])

    def near(q):  # measured: ball of the foot ahead of the hip and knuckles ahead of the shoulder, m, at 2, 33 and 60 % of the stride
        if 'land' not in s:
            return []
        k = limbs(s, q, np.array([.02, .33, .60]))
        return [(k['ball'][:, 0] - s['land'][0]) / .02, (k['knuckle'][:, 0] - s['land'][1]) / .02]

    def res(q):
        k = limbs(s, q, t)
        g = limbs(s, q, np.linspace(0, 1, 60, endpoint=False))
        d = lambda a, b: (np.degrees(a) - np.array(b)) / 8
        return np.concatenate([d(k['thigh'], s['thigh_deg']), d(k['thigh'] - k['shank'], s['knee_deg']),
                               s['arm_weight'] * d(k['arm'], s['arm_deg']), s['arm_weight'] * d(k['fore'] - k['arm'], s['elbow_deg']),
                               [(np.degrees(q[1]) - s['trunk_deg']) / 6, (q[2] / s['stride'] - 1) / .08], g['over'] * 200, (q - q0) * .05, *near(q)])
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
    m = {k: a * math.cos(2 * math.pi * (2 if k.startswith('bob') else 1) * (c - p)) for k, (a, p) in s['sway'].items()}
    frame = lambda j: rot('z', R(m['yaw_' + j])) @ rot('y', -pitch) @ rot('x', R(m['roll_' + j]))
    Bh, Bs = frame('hip'), frame('shoulder')
    mid = np.array([x0, m['sway_hip'] * s['trunk'], h + m['bob_hip'] * s['trunk']])
    top = np.array([x0 + s['trunk'] * math.cos(pitch), m['sway_shoulder'] * s['trunk'], h + s['trunk'] * math.sin(pitch) + m['bob_shoulder'] * s['trunk']])
    ax = (top - mid) / np.linalg.norm(top - mid)  # the trunk's own frame lies along the line from hips to shoulders, rolled half-way
    y = (Bh + Bs)[:, 1]
    y = y - ax * (y @ ax)
    y /= np.linalg.norm(y)
    B = np.stack([ax, y, np.cross(ax, y)], 1)
    for side, sg, off in (('l', 1, 0.), ('r', -1, .5)):
        k = limbs(s, q, np.array([(c - off) % 1]))
        a = limbs(s, q, np.array([(c - off - s['lag']) % 1]))
        hip = mid + Bh @ [0, sg * s['hips'] / 2, 0]
        ball = np.array([x0 + k['ball'][0, 0], sg * s['track'][1], k['ball'][0, 1]])
        ank = np.array([x0 + k['ankle'][0, 0], sg * s['track'][1], k['ankle'][0, 1]])
        sh = top + Bs @ [0, sg * s['shoulders'] / 2, -.10 * s['trunk']] + [a['slide'][0], 0, .10 * s['trunk'] + a['ride'][0]]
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
    hx, hz = s['head'].get('at', (.125, .055))
    J['neck'] = top + B @ [.05 * s['trunk'], 0, .10 * s['trunk']]
    J['head'] = J['neck'] + (np.array([hx, 0, hz]) * hs + [0, 0, .01 * math.cos(4 * math.pi * (c - .05))])
    return J, extra, B, mid, top


def body(s, J, extra, B, mid, top):
    """Rounded cones (a, b, ra, rb, lateral direction, width factors at a and b, group). A group is one continuous surface; groups blend."""
    P = []
    r, tr = s['r'], s['trunk']
    Y = B @ [0, 1, 0]

    def cone(a, b, ra, rb, lat=Y, wide=1., group=None, part='trunk'):
        w = wide if isinstance(wide, tuple) else (wide, wide)
        P.append((np.asarray(a, float), np.asarray(b, float), ra, rb, np.asarray(lat, float), w[0], w[1], group or f'part{len(P)}', part))
    at = lambda x, z: mid + B @ [x * tr, 0, z * tr]
    w = lambda k: r[k][0] / r[k][1]
    rump, waist, ribs, top_ = r['pelvis'][1], r['belly'][1], r['chest'][1], r['chest'][1] * .84
    for x0, z0, x1, z1, r0, r1, w0, w1 in ((-.02, .0, .16, -.01, rump * .94, rump, w('pelvis'), w('pelvis')), (.16, -.01, .42, -.06, rump, waist, w('pelvis'), w('belly')),
                                           (.42, -.06, .66, -.05, waist, ribs, w('belly'), w('chest')), (.66, -.05, .95, .0, ribs, top_, w('chest'), w('chest') * .9)):
        cone(at(x0, z0), at(x1, z1), r0, r1, wide=(w0, w1), group='trunk')
    head, neck = J['head'], J['neck']
    cone(top + B @ [-.16 * tr, 0, .02 * tr], head + [-.03, 0, -.015], r['neck'] * 1.25, r['neck'] * .92)
    hs, F = s['head']['size'], extra.get('head', rot('z', math.atan2(*(head - neck)[[1, 0]]) * .5))  # moves.py turns the head of a rolling ape
    at = lambda x, y, z: head + F @ (np.array([x, y, z]) * hs)
    fy = F @ [0, 1, 0]
    cone(at(-.035, 0, .015), at(.03, 0, .02), .080 * hs, .074 * hs, fy, .98, part='head')
    cone(at(.075, 0, .022), at(.078, 0, .022), .030 * hs, .030 * hs, fy, 1.75, part='face')  # brow
    cone(at(.055, 0, -.03), at(.105, 0, -.055), .056 * hs, .040 * hs, fy, 1.12, part='face')  # muzzle
    if s['head']['crest']:
        cone(at(-.05, 0, .075), at(-.01, 0, .085), .045 * hs, .040 * hs, fy, .9, part='head')
        cone(top + B @ [-.10 * tr, 0, .16 * tr], at(-.07, 0, .045), r['neck'] * .8, .060 * hs)
    e = s['head']['ear']
    for sg in (1, -1):
        c = at(-.012, sg * .086, .008)
        cone(c, c + F @ [0, 0, .014 * e], .017 * e, .019 * e, F @ [.35, sg, 0] / np.hypot(1, .35), .42, part='face')
    for side, sg in (('l', 1), ('r', -1)):
        j = lambda n: J[f'{side}_{n}']
        cone(top + B @ [-.10 * tr, sg * .25 * s['shoulders'], 0], j('shoulder'), r['chest'][1] * .62, r['arm'][0] * 1.02)
        cone(j('shoulder'), j('elbow'), r['arm'][0], r['arm'][1], group=side + 'arm', part=side + 'arm')
        m = j('elbow') + .3 * (j('wrist') - j('elbow'))
        cone(j('elbow'), m, r['arm'][1], r['fore'][0], group=side + 'arm', part=side + 'arm')
        cone(m, j('wrist'), r['fore'][0], r['fore'][1], group=side + 'arm', part=side + 'arm')
        hl = s['hand']
        kn = j('hand')
        cone(j('wrist'), j('wrist') + .62 * (kn - j('wrist')), r['fore'][1] * .92, .135 * hl, [0, 1, 0], 1.25, part=side + 'hand')
        F = extra[side].get('fist', np.eye(3))  # moves.py turns raised hands and feet
        cone(kn + F @ [-.10 * hl, 0, .125 * hl], kn + F @ [.07 * hl, 0, .125 * hl], .125 * hl, .105 * hl, F[:, 1], 1.45, part=side + 'hand')  # fist
        cone(mid + B @ [.02 * tr, sg * .3 * s['hips'], -.02 * tr], j('hip'), r['pelvis'][1] * .8, r['thigh'][0] * 1.05)
        cone(j('hip'), j('knee'), r['thigh'][0] * 1.05, r['thigh'][1], group=side + 'leg', part=side + 'leg')
        m = j('knee') + .3 * (j('ankle') - j('knee'))
        cone(j('knee'), m, r['thigh'][1], r['shank'][0], group=side + 'leg', part=side + 'leg')
        cone(m, j('ankle'), r['shank'][0], r['shank'][1], group=side + 'leg', part=side + 'leg')
        fl, ball, hl_ = s['foot'], j('toe'), extra[side]['heel']
        back = extra[side].get('sole', rot('y', hl_))  # heel up turns the foot about the ball
        flat = extra[side].get('toes', np.eye(3))
        at_ = lambda x, y, z: ball + back @ (np.array([x, sg * y, z]) * fl)
        cone(at_(-.62, 0, .13), j('ankle'), .125 * fl, r['shank'][1] * .95, part=side + 'leg')
        cone(at_(-.60, 0, .125), at_(0, 0, .095), .12 * fl, .095 * fl, back[:, 1], 1.45, part=side + 'foot')
        cone(ball + flat @ [0, 0, .09 * fl], ball + flat @ np.array([.26, .03 * sg, .06]) * fl, .09 * fl, .055 * fl, flat[:, 1], 1.7, part=side + 'foot')  # toes stay flat
        cone(at_(-.22, -.08, .09), ball + flat @ np.array([.04, -.25 * sg, .06]) * fl, .075 * fl, .055 * fl, flat[:, 1], 1.1, part=side + 'foot')  # big toe
    return P


PARTS = 'trunk head larm rarm lhand rhand lleg rleg lfoot rfoot face'.split()
KEY = dict(trunk=(60, 90, 230), head=(240, 220, 60), larm=(230, 50, 50), rarm=(130, 20, 20), lhand=(240, 60, 220), rhand=(120, 20, 110), lleg=(240, 130, 30),
           rleg=(130, 60, 10), lfoot=(60, 220, 230), rfoot=(20, 110, 120), face=(250, 170, 130))
TRUE = dict(chimp=dict(coat=(44, 40, 38), back=(44, 40, 38), skin=(104, 80, 68)), bonobo=dict(coat=(28, 26, 26), back=(28, 26, 26), skin=(52, 42, 40)),
            gorilla=dict(coat=(40, 40, 42), back=(118, 116, 112), skin=(38, 35, 35)))  # rough true colours; the gorilla is a silverback


def natural(species):
    c = TRUE[species]
    return {k: c['skin'] if k in ('lhand', 'rhand', 'lfoot', 'rfoot', 'face') else c['back'] if k == 'trunk' else c['coat'] for k in PARTS}


def noise(x, y, seed):
    """Smooth random field in the world, 0-1."""
    g = np.random.default_rng(seed).random((64, 64))
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    at = lambda a, b: g[a % 64, b % 64]
    return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v


def layout(eye, ray, near, ape, part, shade, unit, J, colours, scene='hedge', pole=None):
    """The frame as a rough film layout in three colourings; ground marks, hedge and trunks are fixed in the world."""
    ground = np.where(ray[..., 2] < -1e-6, -eye[2] / np.minimum(ray[..., 2], -1e-6), np.inf)
    wall = dict(hedge=-7, open=-30, room=-3.2)[scene] * unit * np.sign(eye[1])  # the hedge stands on the far side
    t = np.where(np.abs(ray[..., 1]) > 1e-6, (wall - eye[1]) / np.where(np.abs(ray[..., 1]) > 1e-6, ray[..., 1], 1), np.inf)
    t = np.where(t > 0, t, np.inf)
    back = t < ground
    X = eye + ray * np.where(np.isfinite(np.minimum(t, ground)), np.minimum(t, ground), 0)[..., None]
    x, y, z = X[..., 0] / unit, X[..., 1] / unit, X[..., 2] / unit
    hedge = back & (z < 1.5 + 1.3 * noise(x * .8, x * 0, 1) + .35 * noise(x * 4, z * 0, 2) if scene == 'hedge' else z < .6 + 2.2 * noise(x * .25, x * 0, 1))
    trunk = back & (noise(x * .9 + 20, x * 0, 3) > .80)
    if scene == 'room':
        hedge, trunk = back, back & (np.abs((x + 50) % 4.5 - .1) < .06)  # wall with upright joints
    marks = .55 * noise(x * 5, y * 5, 4) + .45 * noise(x * 16, y * 16, 5)  # tufts and leaves
    leaf = .5 * noise(x * 3, z * 3, 6) + .5 * noise(x * 9, z * 9, 7)
    dark = np.zeros(x.shape)  # soft shadow: tight under planted hands and feet, wide and faint under the body
    for j, w, a in [(i, .10, .55) for i, n in enumerate(JOINTS) if n[2:] in ('hand', 'toe', 'ankle')] + [(i, .30, .22) for i, n in enumerate(JOINTS) if n[2:] in ('hip', 'shoulder')]:
        d2 = ((X[..., :2] - J[j][:2])**2).sum(-1) / (w * unit)**2
        dark = 1 - (1 - dark) * (1 - a * np.exp(-d2) * (np.exp(-J[j][2] / (.12 * unit)) if w < .2 else 1))
    bark = None if pole is None else pole[1] * (.72 + .28 * noise(pole[2] * 3, pole[3] * 7, 8))
    out = []
    for g0, g1, h0, h1, tr, sky, cols in (((120,) * 3, (175,) * 3, (75,) * 3, (125,) * 3, (105,) * 3, (205,) * 3, None),
                                          ((0, 130, 48), (0, 190, 72), (0, 95, 36), (0, 140, 52), (0, 80, 30), (0, 215, 90), KEY),
                                          ((92, 98, 58), (140, 146, 92), (48, 60, 36), (92, 108, 66), (98, 88, 74), (190, 196, 186), colours)):
        if scene == 'room' and cols is not None and cols is not KEY:
            g0, g1, h0, h1, tr = (128, 122, 112), (156, 150, 138), (168, 162, 150), (178, 172, 160), (120, 114, 104)
        g0, g1, h0, h1 = (np.array(c, float) for c in (g0, g1, h0, h1))
        im = (g0 + (g1 - g0) * marks[..., None]) * (1 - dark)[..., None]
        im = np.where(back[..., None], np.array(sky, float), im)
        im = np.where(hedge[..., None], h0 + (h1 - h0) * leaf[..., None], im)
        im = np.where(trunk[..., None], np.array(tr, float), im)
        if pole is not None:
            im = np.where(pole[0][..., None], np.array(tr, float) * 1.25 * bark[..., None], im)
        body = np.array([cols[k] if cols else (150, 150, 150) for k in PARTS], float)[part] * (.45 + .8 * shade)[..., None]
        out.append(np.where(ape[..., None], body, im).clip(0, 255).astype(np.uint8))
    return out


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
        self.part = torch.tensor([PARTS.index(p[8]) for p in P], device=dev)

    def cones(self, p):
        v = p[:, None] - self.a
        x = (v * self.ax).sum(-1)
        h = (x / self.L).clamp(0, 1)
        w = self.wa + (self.wb - self.wa) * h
        y, z = (v * self.lat).sum(-1) / w, (v * self.dep).sum(-1)
        # ends are squeezed with the cross-section, so wide parts stay rounded
        d = torch.sqrt((x - h * self.L)**2 + y * y + z * z) - (self.ra + (self.rb - self.ra) * h)
        return d * w.clamp(max=1.)

    def label(self, p):
        return self.part[(self.cones(p) + .012 * (self.part >= PARTS.index('lleg')) - .006 * (self.part == 0)).argmin(1)]

    def __call__(self, p):
        d = self.cones(p)
        d = torch.stack([d[:, g].amin(1) for g in self.groups], 1)
        return -self.k * torch.logsumexp(-d / self.k, 1)


def render(shape, cam, rows, f, near, far, dev):
    """Sphere-traced distance along the view axis (inf where nothing is hit) and the surface normal."""
    c, Rm = cam
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.stack([(xx + .5 - W * CX) / f, -(yy + .5 - H * CY) / f, -np.ones_like(xx, float)], -1).reshape(-1, 3)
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
    lab = shape.label(p).cpu().numpy()
    z, nor, part = np.full(H * W, np.inf), np.zeros((H * W, 3)), np.zeros(H * W, int)
    hit, t, g = hit.cpu().numpy(), t.cpu().numpy(), g.cpu().numpy()
    idx = np.flatnonzero(keep)[hit]
    z[idx], nor[idx], part[idx] = t[hit], g[hit], lab[hit]
    return z.reshape(H, W), nor.reshape(H, W, 3), part.reshape(H, W)


def camera(eye, look):
    z = (eye - look) / np.linalg.norm(eye - look)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return eye, np.stack([x, np.cross(z, x), z], 1)


def project(cam, p, f):
    q = (np.asarray(p) - cam[0]) @ cam[1]
    return np.stack([W * CX + f * q[..., 0] / -q[..., 2], H * CY - f * q[..., 1] / -q[..., 2]], -1), -q[..., 2]


def watch(sk, x, tall, az, up, base=0.):
    """Camera that keeps level with the ape: x = the point ahead of the hips it follows, tall = height it must hold, base = its lowest point, m."""
    look = np.array([x, 0, base + .52 * tall])
    w = R(-az)
    return camera(look + np.array([math.cos(w), math.sin(w), 0]) * 3.4 * tall + [0, 0, up * tall], look)


def frame_box(s, sk, cam, size, f, dev):
    """Pixel box of the ape for a camera without shift."""
    shape = Shape(body(s, *sk), .021 * size, dev)
    _, z = project(cam, np.array([sk[0][j] for j in JOINTS]), f)
    D, *_ = render(shape, cam, (0, W, 0, H), f, z.min() - .6 * size, z.max() + .6 * size, dev)
    y, x = np.where(np.isfinite(D))
    return x.min(), y.min(), x.max(), y.max()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--species', nargs='+', choices=sorted(SPECIES), default=sorted(SPECIES))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--yaw', type=float, default=20, help='camera turn from a pure side view, degrees, towards the front')
    ap.add_argument('--up', type=float, default=.35, help='camera height above the middle of the ape, in ape heights')
    ap.add_argument('--scene', choices=('hedge', 'open', 'room'), default='hedge', help='open: bare ground to a low far line of bushes; room: grey floor and a plain wall')
    ap.add_argument('--frames', type=int, help='shorter clip')
    ap.add_argument('--fit', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'), help='place the ape of the first frame in this box, as shares of\n                    the picture (to match a photograph used as first frame)')
    ap.add_argument('--move', default='knuckle_walk', help='one of moves.MOVES')
    ap.add_argument('--start', type=float, default=0., help='seconds into the walk at which the clip begins')
    ap.add_argument('--fps', type=float, help='other frame rate than the format has')
    ap.add_argument('--format', choices=('wan', 'ltx'), default='wan')
    ap.add_argument('--check', action='store_true', help='one pose from side, front, back and above instead of the video')
    a = ap.parse_args()
    global FPS, N, W, H, CX, CY
    if a.format == 'ltx':
        FPS, N, W, H = 24, 97, 960, 544
    N, FPS = a.frames or N, a.fps or FPS
    dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    for name in a.species:
        s = SPECIES[name]
        q, report = fit(s)
        CX, CY, f = .5, .5, W * 50 / 36
        print(name, json.dumps(report), flush=True)
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        size = q[0] + s['trunk'] * math.sin(q[1]) + .25  # about the height of the walking animal
        views = [(-90 + x, .35) for x in (0, 90, -90)] + [(-90, 3.)] if a.check else [(-90 + a.yaw, a.up)]
        times = [a.start] if a.check else a.start + np.arange(N) / FPS
        depth, mask, photo, J3, J2, vis, looks = [], [], [], [], [], [], []
        if a.move == 'knuckle_walk':
            pole = None
            sks, xs, tall = [skeleton(s, q, t) for t in times], [s['speed'] * t + .30 * s['trunk'] + .1 for t in times], size
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'movements'))  # on a rented GPU both files lie in one folder
            import moves
            sks = [moves.skeleton(name, a.move, s, q, t) for t in times]
            pole = moves.pole(name, a.move, s)
            xs = [moves.centre(sk, a.move)[0] + .05 for sk in sks]
            tall = max(size, 1.02 * (max(max(sk[0]['head'][2] + .12 * s['head']['size'], sk[0]['l_hand'][2] + .04, sk[0]['r_hand'][2] + .04, sk[0]['l_toe'][2] + .04, sk[0]['r_toe'][2] + .04) - low for sk, low in zip(sks, moves.floor(sks, a.move)))))
        lows = [0.] * len(sks) if a.move == 'knuckle_walk' else moves.floor(sks, a.move)
        if a.fit:  # one small trial frame gives the ape's box; zoom and shift the picture so that it lands in the wanted one
            size_, k = frame_box(s, sks[0], watch(sks[0], xs[0], tall, *views[0], lows[0]), size, f, dev), a.fit
            zoom = min((k[2] - k[0]) * W / (size_[2] - size_[0]), (k[3] - k[1]) * H / (size_[3] - size_[1]))
            CX = (k[0] + k[2]) / 2 - (((size_[0] + size_[2]) / 2 / W - .5) * zoom)
            CY = k[3] - ((size_[3] / H - .5) * zoom)
            f *= zoom
        for sk, x, low in zip(sks, xs, lows):
            # the ape faces +x and is seen from its left, so it walks to the left of the picture
            shape = Shape(body(s, *sk), .021 * size, dev)
            J = np.array([sk[0][j] for j in JOINTS])
            for az, up in views:
                cam = watch(sk, x, tall, az, up, low)
                eye = cam[0]
                px, z = project(cam, J, f)
                m = .30 * size * f / z.min()
                rows = (px[:, 0].min() - m, px[:, 0].max() + m, px[:, 1].min() - m, px[:, 1].max() + m)
                D, nor, part = render(shape, cam, rows, f, z.min() - .6 * size, z.max() + .6 * size, dev)
                yy, xx = np.mgrid[0:H, 0:W]
                ray = np.stack([(xx + .5 - W * CX) / f, -(yy + .5 - H * CY) / f, -np.ones_like(xx, float)], -1) @ cam[1].T
                g = np.where(ray[..., 2] < -1e-6, -eye[2] / np.minimum(ray[..., 2], -1e-6), np.inf)
                stem = None
                if pole:  # across its axis: two coordinates and the radius
                    ax = [0, 1] if pole[0] == 'z' else [1, 2]
                    o, d = eye[ax] - pole[1:3], ray[..., ax]
                    A_, B_, C_ = (d**2).sum(-1), (d * o).sum(-1), o @ o - pole[3]**2
                    disc = B_ * B_ - A_ * C_
                    tp = np.where(disc > 0, (-B_ - np.sqrt(np.maximum(disc, 0))) / A_, np.inf)
                    hit = (tp > 0) & (tp < g)
                    P_ = eye + ray * np.where(hit, tp, 0)[..., None]
                    n_ = (P_[..., ax] - pole[1:3]) / pole[3]
                    stem = hit, .35 + .65 * np.clip(n_ @ np.array([.42, .9]), 0, 1), np.arctan2(n_[..., 1], n_[..., 0]), P_[..., 2 if pole[0] == 'z' else 0] / size
                    g = np.where(hit, tp, g)
                ape = D < g + .02 * size
                near = np.where(ape, D, g)
                depth.append(1 / near)
                mask.append(ape)
                light = np.array([.3, .5, .8]) / np.linalg.norm([.3, .5, .8])
                shade = .35 + .6 * np.clip(nor @ light, 0, 1)
                looks.append(layout(eye, ray, near, ape, part, shade, size, J, natural(name), a.scene, stem))
                X = eye + ray * np.where(np.isfinite(g), g, 0)[..., None]
                tile = ((np.floor(X[..., 0] / .25) + np.floor(X[..., 1] / .25)) % 2) * .08 + .62
                img = np.where(ape, shade, np.where(np.isfinite(g), tile, .9))
                photo.append((np.repeat(img[..., None], 3, 2) * 255).astype(np.uint8))
                J3.append(J)
                J2.append(px)
                u, v = px.round().astype(int).T
                ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                vis.append(ok & (z - near[v.clip(0, H - 1), u.clip(0, W - 1)] < .16 * size))
        photo = np.array(photo)
        if a.check:
            np.save(out / 'views.npy', photo)
            np.save(out / 'looks.npy', np.array(looks[0]))
            continue
        depth = np.array(depth)
        np.save(out / 'photo.npy', photo)
        for n, v in zip(('clay', 'key', 'natural'), zip(*looks)):
            np.save(out / f'{n}.npy', np.array(v))
        np.save(out / 'depth.npy', (depth / depth.max() * 255).round().astype(np.uint8))
        np.savez_compressed(out / 'truth.npz', joints=JOINTS, xyz=np.array(J3), px=np.array(J2), visible=np.array(vis), mask=np.array(mask), fps=FPS)
        (out / 'scene.json').write_text(json.dumps(dict(species=name, move=a.move, **report), indent=1))


if __name__ == '__main__':
    main()
