"""Candidate movement set for APE0, from research, scaled to a 50 cm body, each with a stick-figure preview video.

Every move carries its source, the source's numbers and the numbers scaled to APE0 (leg length L = hip height 0.22 m,
which equals the tufted capuchin's in Demes 2011). Speeds and times scale at equal Froude number (v ~ sqrt(gL),
t ~ sqrt(L/g)); jump heights and obstacles stay absolute (Haldane et al. 2016: the terrain sets them). The previews
are kinematic: hand-authored poses and procedural gaits at the move's real size and tempo, not physics, and say
nothing about whether a body can perform them.

    .venv/bin/python control/wbc/agility/moveset.py --out DIR [--only NAME ...]

Writes DIR/<name>.mp4 per move and DIR/moveset.json (the catalogue).
"""
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from stickman import Pose, Skeleton, render

G = 9.81
S = Skeleton()
L = S.stand_hip_z  # leg length used for scaling, m (0.23 with this skeleton; APE0 bodies 0.22)


def froude_speed(fr):
    return math.sqrt(fr * G * L)


# ---- kinematic helpers -------------------------------------------------------------------------------------------------

def smooth(s):
    s = np.clip(s, 0., 1.)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def keys(t, frames):
    """Interpolate a list of (time, value) with minimum-jerk blends; value may be a number or a tuple."""
    ts = [f[0] for f in frames]
    if t <= ts[0]:
        return np.asarray(frames[0][1], float)
    for (t0, v0), (t1, v1) in zip(frames, frames[1:]):
        if t <= t1:
            s = smooth((t - t0) / max(t1 - t0, 1e-9))
            return np.asarray(v0, float) + s * (np.asarray(v1, float) - np.asarray(v0, float))
    return np.asarray(frames[-1][1], float)


def leg_ik(hip, ankle, pitch, flat=True, toe=0.):
    """Hip pitch, knee and ankle pitch (Pose convention) placing the ankle at `ankle` (x, z) from a hip at `hip` (x, z)
    with the trunk pitched `pitch`; flat: the foot parallel to the floor, else tilted toe-down by `toe` rad."""
    dx, dz = ankle[0] - hip[0], ankle[1] - hip[1]
    D = min(math.hypot(dx, dz), S.thigh + S.shin - 1e-6)
    a = math.atan2(dx, -dz)
    beta = math.acos(np.clip((S.thigh ** 2 + D * D - S.shin ** 2) / (2 * S.thigh * D), -1, 1))
    knee = math.pi - math.acos(np.clip((S.thigh ** 2 + S.shin ** 2 - D * D) / (2 * S.thigh * S.shin), -1, 1))
    th1 = a + beta
    hp = th1 + pitch
    an = pitch - hp + knee + (0. if flat else -toe)
    return hp, knee, an


def arm_ik(shoulder, hand, pitch):
    """Shoulder pitch and elbow placing the hand at `hand` (x, z) from `shoulder` (x, z), elbow bending forward."""
    dx, dz = hand[0] - shoulder[0], hand[1] - shoulder[1]
    D = min(math.hypot(dx, dz), S.upper_arm + S.forearm - 1e-6)
    a = math.atan2(dx, -dz)
    beta = math.acos(np.clip((S.upper_arm ** 2 + D * D - S.forearm ** 2) / (2 * S.upper_arm * D), -1, 1))
    el = math.pi - math.acos(np.clip((S.upper_arm ** 2 + S.forearm ** 2 - D * D) / (2 * S.upper_arm * S.forearm), -1, 1))
    return a - beta + pitch, el


def shoulder_xz(root, pitch):
    return root[0] + S.trunk * math.sin(pitch), root[2] + S.trunk * math.cos(pitch)


def swing_xz(x0, x1, s, h):
    """Foot or hand path from x0 to x1 over swing phase s in [0, 1], lifted h at mid-swing."""
    return x0 + (x1 - x0) * smooth(s), h * math.sin(math.pi * np.clip(s, 0, 1))


def gait_pose(t, v, f, duty, swing_h, z0, lean, bob=0., arms='swing', hand_h=None, phase=None, lift=0.):
    """A periodic gait at speed v and stride frequency f. phase: per-limb phase offsets (fractions of the cycle) for
    'R', 'L' feet and, when arms == 'walk', 'Rh', 'Lh' hands; duty: share of the cycle each limb is on the floor.
    The torso bobs by `bob` twice per stride and rises by `lift` in flight phases (duty < .5)."""
    phase = phase or dict(R=0., L=.5)
    stride = v / f
    x = v * t
    cyc = f * t
    z = z0 + bob * math.cos(4 * math.pi * cyc) + lift * max(0., math.sin(2 * math.pi * cyc * 2)) * (duty < .5)
    root = (x, 0., z)
    out = {}

    def limb(ph):
        """World x of the limb's contact point (stride units -> m), its height, planted or not. Stance: planted at
        duty/2 strides ahead of the hip at touchdown, so it passes from +duty/2 to -duty/2 strides under the hip."""
        c = (cyc + ph) % 1.
        n = math.floor(cyc + ph)
        x0 = (n - ph + duty / 2) * stride
        if c < duty:
            return x0, 0., True
        xx, hh = swing_xz(x0, x0 + stride, (c - duty) / (1 - duty), swing_h)
        return xx, hh, False

    legs = {}
    for side in 'RL':
        fx, fz, planted = limb(phase[side])
        hip = (x, z)
        hp, kn, an = leg_ik(hip, (fx - S.foot / 6, fz + S.ankle_h), lean)
        if not planted:  # a swinging foot hangs near neutral instead of staying parallel to the floor
            an = .15
        legs[side] = (hp, 0., kn, an)
    arm = {}
    if arms == 'walk':
        sh = shoulder_xz(root, lean)
        for side in 'RL':
            hx, hz, _ = limb(phase[side + 'h'])
            hx = hx + S.trunk * math.sin(lean) * .6
            sp, el = arm_ik(sh, (hx, hz + .01), lean)
            arm[side] = (sp, .12, el)
    else:
        for side, sgn in (('R', 1), ('L', -1)):
            sw = .45 * math.sin(2 * math.pi * cyc) * sgn
            arm[side] = (sw - .1, .15, .5)
    return Pose(root=root, trunk=(lean, 0., 0.), legs=legs, arms=arm, neck=-lean * .6)


def stand_legs(z, lean, x_foot=0.):
    """Both feet flat under the hip at foot x offset x_foot, torso height z."""
    l = leg_ik((0., z), (x_foot - S.foot / 6, S.ankle_h), lean)
    return (l[0], 0., l[1], l[2])


class Move:
    """A movement: catalogue entry plus a pose function."""

    def __init__(self, name, family, title, source, numbers, scaled, duration, pose, tier='candidate', span=None, snap=False,
                 props=()):
        self.name, self.family, self.title, self.source = name, family, title, source
        self.numbers, self.scaled, self.duration, self.pose, self.tier, self.span = numbers, scaled, duration, pose, tier, span
        self.snap, self.props = snap, props
        # render camera azimuth (degrees): three-quarter front view; the cartwheel travels sideways, box moves from the side
        self.azimuth = 160. if name == 'cartwheel' else 100. if props else 130.

    def __call__(self, t):
        p = self.pose(t)
        if self.snap:  # hand-keyed poses: lift or lower the figure so its lowest point touches the floor
            from stickman import points
            low = min(v[2] - (S.head_r if k == 'head' else 0.) for k, v in points(S, p).items())
            p = replace(p, root=(p.root[0], p.root[1], p.root[2] - low))
        return p

    def entry(self):
        return dict(name=self.name, family=self.family, title=self.title, source=self.source, source_numbers=self.numbers,
                    ape0=self.scaled, tier=self.tier, video=f'{self.name}.mp4', duration_s=self.duration,
                    props=[list(p) for p in self.props], azimuth=self.azimuth)


# ---- the moves -----------------------------------------------------------------------------------------------------------

Z = S.stand_hip_z - .006  # standing pelvis height: knees slightly bent, as the APE0 model stands (torso 6 mm below straight)
REST = dict(R=(.05, .12, .35), L=(.05, .12, .35))


def reach(z):
    """How far a foot can sit ahead of or behind the hip with the pelvis at height z (leg nearly straight)."""
    h = z - S.ankle_h
    return math.sqrt(max((S.thigh + S.shin - .006) ** 2 - h * h, 0.))


def fit_freq(v, f, duty, z, share=.85):
    """Stride frequency at speed v: the source's f, raised so a foot's stance travel (v * duty / f) fits within `share`
    of the leg's reach both ways at pelvis height z."""
    return max(f, v * duty / (share * 2 * reach(z)))


def m_walk(v, f, duty=.62, lean=.25, swing=.025):
    z = Z - .01
    f = fit_freq(v, f, duty, z)
    pose = lambda t: gait_pose(t, v, f, duty, swing, z, lean, bob=.003)
    pose.freq = f
    return pose


def m_run(v, f, duty=.38, lean=.35):
    z = Z - .02
    f = fit_freq(v, f, duty, z)
    pose = lambda t: gait_pose(t, v, f, duty, .035, z, lean, bob=.0, lift=.02)
    pose.freq = f
    return pose


def m_knuckle(v, f):
    z = Z - .03
    f = fit_freq(v, f, .65, z)
    pose = lambda t: gait_pose(t, v, f, .65, .03, z, 1.05, arms='walk', phase=dict(R=0., L=.5, Rh=.75, Lh=.25))
    pose.freq = f
    return pose


def m_bound(v, f):
    z = Z - .025
    f = fit_freq(v, f, .35, z)
    pose = lambda t: gait_pose(t, v, f, .35, .04, z, 1.15, arms='walk', lift=.02, phase=dict(R=0., L=.08, Rh=.5, Lh=.58))
    pose.freq = f
    return pose


def m_turn(rate):
    def pose(t):
        yaw = rate * max(0., t - .3)
        step = .5 * (1 - math.cos(2 * math.pi * 2.5 * t)) * .02
        lr = stand_legs(Z, .15)
        legs = dict(R=lr, L=lr)
        side = 'R' if math.sin(2 * math.pi * 1.25 * t) > 0 else 'L'
        l2 = leg_ik((0., Z), (-S.foot / 6, S.ankle_h + step), .15, flat=True)
        legs[side] = (l2[0], 0., l2[1], l2[2])
        return Pose(root=(0, 0, Z), trunk=(.15, 0, yaw), legs=legs, arms=REST)
    return pose


def ballistic(t, t0, v, z0):
    tf = t - t0
    return z0 + v * tf - G * tf * tf / 2


def m_jump(h, crouch=.06, dist=0., spin=0., flip=0., count=1, period=None, lean=.35, land_z=0.):
    """Two-foot jumps: crouch, push, ballistic flight of rise h (plus `dist` forward, `spin` yaw, `flip` pitch),
    land at height land_z (a box), absorb, stand."""
    v = math.sqrt(2 * G * max(h, 1e-4))
    t_fl = (v + math.sqrt(max(v * v - 2 * G * land_z, 0))) / G
    t_cr, t_push = .45, .12
    period = period or (t_cr + t_push + t_fl + .5)

    def pose(t):
        k = min(int(t // period), count - 1)
        tt = t - k * period
        x_base = k * dist
        z_ground = land_z * k
        z_st = Z + z_ground
        if tt < t_cr:  # crouch
            s = smooth(tt / t_cr)
            z, x, yaw, pit = z_st - crouch * s, x_base, k * spin, 0.
            lean_now = lean * s
        elif tt < t_cr + t_push:  # push
            s = (tt - t_cr) / t_push
            z, x, yaw, pit = z_st - crouch + (crouch + .01) * smooth(s), x_base, k * spin, 0.
            lean_now = lean * (1 - .6 * s)
        elif tt < t_cr + t_push + t_fl:  # flight
            tf = tt - t_cr - t_push
            s = tf / t_fl
            z = ballistic(tf, 0, v, z_st + .01)
            x = x_base + dist * s
            yaw = k * spin + spin * smooth(s)
            pit = flip * smooth(s)
            lean_now = lean * .4
            tuck = math.sin(math.pi * s) * (.6 if flip else .25)
            legs = (tuck * 1.2, 0., tuck * 2.2, tuck * .6)
            arms = dict(R=(2.4 - 1.5 * s, .2, .2), L=(2.4 - 1.5 * s, .2, .2))
            return Pose(root=(x, 0, z), trunk=(lean_now + pit, 0, yaw), legs=dict(R=legs, L=legs), arms=arms)
        else:  # land and stand
            s = smooth((tt - t_cr - t_push - t_fl) / .5)
            z_land = Z + land_z * (k + 1)
            z = z_land - crouch * .7 * (1 - s) * (1 if s < 1 else 0) - crouch * .7 * math.sin(math.pi * min(s * 1.2, 1)) * 0
            z = z_land - crouch * .7 * math.sin(math.pi * min(s, 1) * .5 + math.pi / 2) * (1 - s)
            x, yaw, pit = x_base + dist, (k + 1) * spin if spin else 0., 0.
            lean_now = lean * (1 - s) * .8
            zg = land_z * (k + 1)
            lr = leg_ik((0., z - zg), (-S.foot / 6, S.ankle_h), lean_now)
            legs = (lr[0], 0., lr[1], lr[2])
            arms = dict(R=(.9 * (1 - s), .2, .4), L=(.9 * (1 - s), .2, .4))
            return Pose(root=(x, 0, z), trunk=(lean_now, 0, yaw), legs=dict(R=legs, L=legs), arms=arms)
        zg = land_z * k
        lr = leg_ik((0., z - zg), (-S.foot / 6, S.ankle_h), lean_now)
        legs = (lr[0], 0., lr[1], lr[2])
        swing = -.8 * smooth(tt / t_cr) if tt < t_cr else -.8 + 3.2 * smooth((tt - t_cr) / t_push)
        arms = dict(R=(swing, .2, .3), L=(swing, .2, .3))
        return Pose(root=(x, 0, z), trunk=(lean_now, 0, yaw), legs=dict(R=legs, L=legs), arms=arms)
    pose.period = period
    return pose


def m_hops(h, f, crouch=.015):
    v = math.sqrt(2 * G * h)
    t_fl = 2 * v / G
    T = 1 / f
    t_g = T - t_fl

    def pose(t):
        tt = t % T
        if tt < t_g:
            s = tt / t_g
            z = Z - crouch * math.sin(math.pi * s)
            lr = stand_legs(z, .2)
            arms = dict(R=(-.3 + .8 * s, .3, .6), L=(-.3 + .8 * s, .3, .6))
        else:
            z = ballistic(tt - t_g, 0, v, Z)
            lr = (.1, 0., .2, -.25)
            arms = dict(R=(.5, .35, .6), L=(.5, .35, .6))
        return Pose(root=(0, 0, z), trunk=(.2, 0, 0), legs=dict(R=lr, L=lr), arms=arms)
    return pose


def keyframed(frames, legs_from_root=None):
    """Pose from keyframes of (t, dict(root=(x,y,z), trunk=(p,r,y), R=leg, L=leg, Ra=arm, La=arm, neck=a))."""
    def pose(t):
        get = lambda k: keys(t, [(ti, f[k]) for ti, f in frames])
        return Pose(root=tuple(get('root')), trunk=tuple(get('trunk')), legs=dict(R=tuple(get('R')), L=tuple(get('L'))),
                    arms=dict(R=tuple(get('Ra')), L=tuple(get('La'))), neck=float(get('neck')))
    return pose


def F(root, trunk, R, L, Ra, La, neck=0.):
    return dict(root=root, trunk=trunk, R=R, L=L, Ra=Ra, La=La, neck=neck)


ST = stand_legs(Z, 0.)
ARM0 = (.05, .12, .35)


def m_roll():
    sq = (2.0, 0, 2.3, .3)
    return keyframed([
        (0, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
        (.5, F((.02, 0, .12), (1.2, 0, 0), sq, sq, (2.2, .2, .2), (2.2, .2, .2), .6)),
        (.8, F((.06, 0, .10), (2.0, 0, 0), sq, sq, (2.6, .2, .3), (2.6, .2, .3), 1.)),
        (1.1, F((.14, 0, .10), (3.3, 0, 0), sq, sq, (1.5, .2, .5), (1.5, .2, .5), 1.)),
        (1.4, F((.22, 0, .11), (4.6, 0, 0), sq, sq, (.8, .2, .6), (.8, .2, .6), .8)),
        (1.8, F((.28, 0, .13), (5.9, 0, 0), sq, sq, (1.2, .3, .5), (1.2, .3, .5), .3)),
        (2.4, F((.30, 0, Z), (2 * math.pi, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_cartwheel():
    """Side-on cartwheel: arms overhead so the hands reach the floor when inverted, legs straddled."""
    sp = (0., .7, 0., 0.)
    up = (3.05, .3, 0.)
    return keyframed([
        (0, F((0, 0, Z), (0, 0, 0), ST, ST, up, up)),
        (.35, F((0, .04, Z - .02), (0, .5, 0), sp, (0., .2, .3, 0.), up, up)),
        (.7, F((0, .20, .30), (0, math.pi / 2, 0), sp, sp, up, up)),
        (1.05, F((0, .38, .36), (0, math.pi, 0), sp, sp, up, up)),
        (1.4, F((0, .52, .28), (0, 3 * math.pi / 2, 0), sp, sp, up, up)),
        (1.8, F((0, .56, Z), (0, 2 * math.pi, 0), ST, ST, up, up)),
    ])


def m_backflip(h=.30):
    return m_jump(h, crouch=.07, flip=-2 * math.pi, lean=.15)


def m_getup_back():
    lie = (0., 0., 0., 0.)
    k = (1.6, 0., 2.4, .6)
    return keyframed([
        (0, F((0, 0, .03), (-math.pi / 2, 0, 0), lie, lie, (0., .3, 0.), (0., .3, 0.))),
        (.25, F((0, 0, .05), (-1.2, 0, 0), k, k, (-.6, .3, .4), (-.6, .3, .4), .5)),
        (.5, F((.0, 0, .08), (-.2, 0, 0), k, k, (-.9, .3, .2), (-.9, .3, .2), .3)),
        (.75, F((.02, 0, .12), (.6, 0, 0), (1.9, 0, 2.3, .4), (1.9, 0, 2.3, .4), (.6, .2, .4), (.6, .2, .4), .2)),
        (1.0, F((.03, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_getup_front():
    lie = (0., 0., 0., -.4)
    return keyframed([
        (0, F((0, 0, .04), (math.pi / 2, 0, 0), lie, lie, (2.9, .3, 0.), (2.9, .3, 0.))),
        (.3, F((0, 0, .10), (1.25, 0, 0), (.4, 0, .3, -.3), (.4, 0, .3, -.3), (1.6, .2, .1), (1.6, .2, .1), -.4)),
        (.65, F((-.04, 0, .14), (1.0, 0, 0), (1.9, 0, 2.3, .1), (1.9, 0, 2.3, .1), (1.1, .2, .1), (1.1, .2, .1), -.3)),
        (1.0, F((-.02, 0, .18), (.6, 0, 0), (1.3, 0, 1.7, .3), (1.3, 0, 1.7, .3), (.4, .2, .3), (.4, .2, .3), 0)),
        (1.3, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_kipup():
    lie = (0., 0., 0., 0.)
    tuck = (2.3, 0., 2.0, .4)
    return keyframed([
        (0, F((0, 0, .03), (-math.pi / 2, 0, 0), lie, lie, (2.9, .2, 1.4), (2.9, .2, 1.4))),
        (.3, F((-.02, 0, .05), (-1.9, 0, 0), tuck, tuck, (2.9, .2, 2.2), (2.9, .2, 2.2), .8)),
        (.5, F((.02, 0, .14), (-.9, 0, 0), (.9, 0, .3, .2), (.9, 0, .3, .2), (2.9, .2, .5), (2.9, .2, .5), .3)),
        (.68, F((.06, 0, .20), (.5, 0, 0), (1.6, 0, 2.0, .3), (1.6, 0, 2.0, .3), (.4, .3, .4), (.4, .3, .4))),
        (1.0, F((.07, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_sit():
    sitleg = (1.6, .1, 1.5, .2)
    return keyframed([
        (0, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
        (.7, F((-.05, 0, .14), (.6, 0, 0), stand_legs(.14, .6, .05), stand_legs(.14, .6, .05), (.6, .2, .5), (.6, .2, .5))),
        (1.2, F((-.08, 0, .055), (.1, 0, 0), sitleg, sitleg, (.3, .2, .6), (.3, .2, .6))),
        (2.0, F((-.08, 0, .055), (.1, 0, 0), sitleg, sitleg, (.3, .2, .6), (.3, .2, .6), .3)),
        (2.7, F((-.05, 0, .14), (.6, 0, 0), stand_legs(.14, .6, .05), stand_legs(.14, .6, .05), (.6, .2, .5), (.6, .2, .5))),
        (3.3, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_one_leg():
    up = (1.4, 0, 1.8, .3)
    stand = stand_legs(Z - .01, .2)
    return keyframed([
        (0, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
        (.6, F((0, .03, Z - .01), (.2, -.08, 0), stand, up, (1.4, 1.2, .1), (1.4, 1.2, .1))),
        (2.4, F((0, .03, Z - .01), (.2, -.08, 0), stand, up, (1.5, 1.3, .1), (1.3, 1.1, .1))),
        (3.0, F((0, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_push_recovery():
    st = stand_legs(Z, .1)
    step = leg_ik((0., Z - .01), (-.07 - S.foot / 6, S.ankle_h), -.15)
    step = (step[0], 0., step[1], step[2])
    lift = (-.3, 0., .9, .2)
    return keyframed([
        (0, F((0, 0, Z), (.1, 0, 0), st, st, ARM0, ARM0)),
        (.4, F((0, 0, Z), (.1, 0, 0), st, st, ARM0, ARM0)),
        (.55, F((-.02, 0, Z - .005), (-.25, 0, 0), st, lift, (1.2, .5, .3), (1.2, .5, .3))),
        (.75, F((-.05, 0, Z - .01), (-.15, 0, 0), stand_legs(Z, -.15, .05), step, (.8, .4, .4), (.8, .4, .4))),
        (1.3, F((-.04, 0, Z), (.05, 0, 0), stand_legs(Z, .05, .04), stand_legs(Z, .05, -.04), ARM0, ARM0)),
    ])


def m_chest_beat(f, dur=.65):
    def pose(t):
        z = Z - .005
        s = smooth(t / .3) * (1 - smooth((t - .4 - dur) / .3))
        beat = math.sin(2 * math.pi * f * t)
        a = lambda ph: (1.0 * s + .05, .25, 1.9 * s + .35 - .25 * s * math.sin(2 * math.pi * f * t + ph))
        return Pose(root=(0, 0, z), trunk=(-.12 * s, 0, 0), legs=dict(R=stand_legs(z, -.12 * s), L=stand_legs(z, -.12 * s)),
                    arms=dict(R=(a(0)[0] + .15 * s * beat, a(0)[1], a(0)[2]), L=(a(math.pi)[0] - .15 * s * beat, a(math.pi)[1], a(math.pi)[2])),
                    neck=-.3 * s)
    return pose


def m_play_bounce(f, depth=.02):
    def pose(t):
        dip = .5 * (1 - math.cos(2 * math.pi * f * t))
        z = Z - depth * dip
        lean = .25 + .2 * dip
        arms = dict(R=(.3 + .9 * dip, .4, .9), L=(.3 + .9 * dip, .4, .9))
        return Pose(root=(0, 0, z), trunk=(lean, 0, 0), legs=dict(R=stand_legs(z, lean), L=stand_legs(z, lean)), arms=arms,
                    neck=.3 * math.sin(2 * math.pi * f * t - 1))
    return pose


def m_dance(f):
    def pose(t):
        b = math.sin(2 * math.pi * f * t)
        side = .03 * math.sin(math.pi * f * t)
        z = Z - .012 * (1 - abs(b))
        lr = stand_legs(z, .1)
        legs = dict(R=(lr[0], .05 + .08 * max(0, b), lr[2], lr[3]), L=(lr[0], .05 + .08 * max(0, -b), lr[2], lr[3]))
        arms = dict(R=(1.2 + .8 * b, .6, 1.0), L=(1.2 - .8 * b, .6, 1.0))
        return Pose(root=(0, side, z), trunk=(.1, .12 * math.sin(math.pi * f * t), .3 * b), legs=legs, arms=arms,
                    neck=.2 * b)
    return pose


def m_wave_nod():
    def pose(t):
        w = math.sin(2 * math.pi * 2 * t)
        return Pose(root=(0, 0, Z), trunk=(0, 0, 0), legs=dict(R=ST, L=ST),
                    arms=dict(R=(2.6, .6 + .35 * w, .6), L=ARM0), neck=.25 * math.sin(2 * math.pi * 1.5 * t))
    return pose


def m_kick():
    st = stand_legs(Z - .01, .1)
    back = (-.6, 0, 1.3, .2)
    kick = (1.2, 0, .1, .3)
    return keyframed([
        (0, F((0, 0, Z), (.1, 0, 0), ST, ST, ARM0, ARM0)),
        (.4, F((0, .02, Z - .01), (.15, -.05, 0), st, back, (.6, .5, .4), (-.4, .5, .4))),
        (.58, F((.02, .02, Z - .01), (-.15, -.05, 0), st, kick, (-.4, .5, .4), (.8, .5, .4))),
        (.9, F((.02, 0, Z), (.05, 0, 0), st, (.3, 0, .6, .1), ARM0, ARM0)),
        (1.2, F((.02, 0, Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_climb_box(h=.15):
    tuck = (1.9, 0, 2.2, .2)
    return keyframed([
        (0, F((0, 0, Z), (.2, 0, 0), stand_legs(Z, .2), stand_legs(Z, .2), ARM0, ARM0)),
        (.5, F((.02, 0, Z - .04), (1.0, 0, 0), stand_legs(Z - .04, 1.0), stand_legs(Z - .04, 1.0), (1.4, .15, .2), (1.4, .15, .2), -.3)),
        (1.0, F((.06, 0, Z + .03), (1.1, 0, 0), (.3, 0, .3, .1), stand_legs(Z - .02, 1.1), (1.0, .15, .6), (1.0, .15, .6), -.3)),
        (1.5, F((.13, 0, h + .12), (.8, 0, 0), tuck, (.4, 0, .4, .1), (.5, .15, .7), (.5, .15, .7))),
        (2.1, F((.17, 0, h + Z), (0, 0, 0), ST, ST, ARM0, ARM0)),
    ])


def m_spin_all_fours(rate):
    def pose(t):
        lean = 1.1
        p = gait_pose(t, 0.0001, 2.0, .65, .02, Z - .03, lean, arms='walk', phase=dict(R=0., L=.5, Rh=.75, Lh=.25))
        return replace(p, trunk=(lean, 0, rate * t))
    return pose


def catalogue():
    fr = lambda v: v * v / (G * L)
    M = []

    def add(*a, **k):
        mv = Move(*a, **k)
        if hasattr(mv.pose, 'freq'):  # gaits: the cadence APE0's legs need at this speed
            mv.scaled = dict(mv.scaled, stride_hz=round(mv.pose.freq, 2))
        M.append(mv)
    # locomotion
    add('walk-0.5', 'walk and run', 'Bipedal walk, 0.5 m/s', 'ToddlerBot 0.25, OP3 0.57 m/s (arXiv 2502.00893, 2304.13653)',
        'small humanoids 0.25-0.57 m/s', dict(speed_m_s=.5, stride_hz=1.4, froude=round(fr(.5), 2)), 3., m_walk(.5, 1.4))
    add('walk-1.0', 'walk and run', 'Brisk bipedal walk, 1.0 m/s, 23 deg lean',
        'Tufted capuchin, 3 kg, hip height 0.22 m (Demes 2011)', '1.00 m/s, 1.71 Hz, duty .55, Fr .47, trunk 23 deg',
        dict(speed_m_s=1.0, stride_hz=1.7, froude=round(fr(1.), 2)), 3., m_walk(1.0, 1.7, duty=.55, lean=.4))
    v = froude_speed(1.3)
    add('run-skip', 'walk and run', f'Bipedal run with flight, {v:.1f} m/s', 'Japanese macaques, 8.7 kg (Blickhan 2024)',
        'Froude 0.4-1.3, skipping 1.7-2.2 m/s, flight phases', dict(speed_m_s=round(v, 2), stride_hz=2.4, froude=1.3), 2.5,
        m_run(v, 2.4))
    add('turn-in-place', 'walk and run', 'Turn on the spot, 2.85 rad/s', 'OP3 RL turn (arXiv 2304.13653); BDX 1.8 rad/s',
        '2.85 rad/s', dict(yaw_rate_rad_s=2.85), 3., m_turn(2.85))
    v = .34 * math.sqrt(G * L)
    add('knuckle-walk', 'all fours', f'Knuckle-walk, {v:.2f} m/s', 'Chimpanzee dimensionless speed 0.34 (JEB 2020)',
        'v / sqrt(gL) = 0.34', dict(speed_m_s=round(v, 2), stride_hz=1.4), 3., m_knuckle(v, 1.4))
    add('bound', 'all fours', 'Quadrupedal bound, 1.5 m/s', 'Capuchin amble 0.91-2.50 m/s, mean 1.51 (Demes & O\'Neill 2013)',
        'mean 1.51 m/s', dict(speed_m_s=1.5, stride_hz=2.5, froude=round(fr(1.5), 2)), 2.5, m_bound(1.5, 2.5))
    # jumps
    add('hop-in-place', 'jumps', 'Play hops in place, 3 cm, 2.5 Hz', 'Q8bot 7 cm hop (arXiv 2508.01149); play bounce',
        'repeated small hops', dict(rise_m=.03, hz=2.5), 3., m_hops(.03, 2.5))
    add('jump-10', 'jumps', 'Vertical jump, 10 cm', 'stand-in for "jump up" between toy (Q8bot 7 cm) and ape scale',
        '-', dict(rise_m=.10), 1.8, m_jump(.10))
    add('jump-25', 'jumps', 'Vertical jump, 25 cm (about one leg length)', 'Bonobo squat jump > 0.7 m, 1-1.5 leg lengths (Scholz 2006)',
        '>= 0.7 m COM rise, adult', dict(rise_m=.25), 2.0, m_jump(.25), tier='stretch')
    add('jump-onto-box', 'jumps', 'Jump onto a 15 cm box', 'A1 onto 2x hip height (arXiv 2309.14341); Ascento 10 cm step',
        '0.5 m box for 0.26 m hip', dict(box_m=.15, rise_m=.20, forward_m=.12), 2.0,
        m_jump(.20, dist=.12, land_z=.15), span=(-.35, .55), props=((.07, .6, .15),))
    add('long-jump', 'jumps', 'Standing long jump, 0.5 m', 'G1 forward jump 1.5 m = 2.5 leg lengths (ASAP, arXiv 2502.01143)',
        '2.5 leg lengths', dict(distance_m=.5, rise_m=.10), 2.0, m_jump(.10, dist=.5, lean=.5), span=(-.35, .9))
    add('jump-spin-180', 'jumps', 'Jump with a half turn', 'G1 jumps with 180/360 deg spins (BeyondMimic, ASAP)',
        '180 deg in flight', dict(rise_m=.12, spin_deg=180), 1.9, m_jump(.12, spin=math.pi))
    # acrobatics
    add('forward-roll', 'acrobatics', 'Forward roll (somersault)', 'Chimpanzee play somersaults (Mahale ethogram)',
        'frequent in young play', dict(duration_s=2.4), 2.8, m_roll(), span=(-.3, .65), snap=True)
    add('cartwheel', 'acrobatics', 'Cartwheel', 'ToddlerBot (low success), G1 aerial cartwheel (BeyondMimic: pelvis to 20 rad/s)',
        'G1 pelvis up to 20 rad/s', dict(duration_s=1.8), 2.2, m_cartwheel(), tier='stretch', snap=True)
    add('backflip', 'acrobatics', 'Standing backflip', 'Mini Cheetah, Go2 backflips; H1 backflip; no biped under 1 m',
        '360 deg, flight', dict(rise_m=.30, rotation_deg=360), 2.1, m_backflip(), tier='stretch')
    add('spin-all-fours', 'acrobatics', 'Play spin on all fours, 1 turn/s', 'Chimpanzee pirouettes in play (Nishida & Inaba 2009)',
        'several turns per bout', dict(yaw_rate_rad_s=round(2 * math.pi, 2)), 2.5, m_spin_all_fours(2 * math.pi))
    # ground transitions
    add('sit-and-stand', 'ground', 'Sit down and stand up', 'ToddlerBot / Microduck sit, crouch', '-', dict(duration_s=3.3), 3.4, m_sit(), snap=True)
    add('getup-back', 'ground', 'Get up from lying on the back, 1 s', 'OP3 RL get-up 0.93 s (arXiv 2304.13653)', '0.93 s',
        dict(duration_s=1.0), 1.6, m_getup_back(), snap=True)
    add('getup-front', 'ground', 'Get up from lying on the front, 1.3 s', 'OP3 get-up; Microduck "get up from many falls"', '-',
        dict(duration_s=1.3), 1.8, m_getup_front(), snap=True)
    add('kip-up', 'ground', 'Kip-up from the back', 'Unitree G1 kip-up (Mar 2025)', '-', dict(duration_s=1.0), 1.6, m_kipup(),
        tier='stretch', snap=True)
    # balance
    add('one-leg-pose', 'balance', 'One-leg balance pose, 2 s', 'G1 swallow balance, single-leg poses (HuB, arXiv 2505.07294)', '-',
        dict(hold_s=1.8), 3.2, m_one_leg(), snap=True)
    add('push-recovery', 'balance', 'Push recovery with a catch step', 'BDX survives nudges (TechRadar); Spot slip recovery', '-',
        dict(step_m=.07), 1.6, m_push_recovery(), snap=True)
    # expressive
    add('chest-beat', 'display', 'Chest beat, 6 beats/s', 'Mountain gorilla 13.7 beats/s for 0.65 s (Wright 2021); infants beat in play',
        'adult: 0.65 s, 8 beats, 13.7/s', dict(beats_hz=6., duration_s=.65), 1.6, m_chest_beat(6.))
    add('play-bounce', 'display', 'Excited play bounce, 2.5 Hz', 'BDX "Excited" episode; ape play bounce', '-',
        dict(hz=2.5, depth_m=.02), 3., m_play_bounce(2.5))
    add('dance', 'display', 'Dance groove, 2 beats/s', 'BD "Do You Love Me" (24M views); BDX "Happy Dance"', '-', dict(hz=2.), 4.,
        m_dance(2.))
    add('wave-and-nod', 'display', 'Wave and nod', 'BDX gestures; aibo, Go2 "Hello"', '-', dict(hz=2.), 2.5, m_wave_nod())
    # objects
    add('kick', 'objects', 'Kick a ball', 'OP3 RL soccer kick (arXiv 2304.13653)', 'run-up up to 3.4 m/s', dict(duration_s=1.2), 1.4,
        m_kick(), snap=True)
    add('climb-onto-box', 'objects', 'Scramble onto a 15 cm box with hands', 'A1 / Spot box climbs; ape climbing', '-',
        dict(box_m=.15), 2.4, m_climb_box(), span=(-.35, .55), props=((.10, .6, .15),))
    return M


# ---- APE0 model poses -------------------------------------------------------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parents[3] / 'artifacts/robot/model/ape0-main'


def model_dir():
    """APE0_MODEL_DIR when set (repository-relative or absolute), else APE0 main."""
    import os
    env = os.environ.get('APE0_MODEL_DIR')
    return (Path(__file__).resolve().parents[3] / env) if env else MODEL_DIR
TORSO_FROM_PELVIS = np.array([.002, 0., .081])  # torso body origin from the hip-pitch midpoint, zero pose


def to_qpos(m, pose):
    """APE0 model qpos (free root + 22 joints) for a stick Pose. Signs and sides were read off the model by moving each
    joint: the model's 'L' limbs are on -y (the stick figure's 'R'); hip pitch +, ankle pitch + and hip roll + move the
    thigh back, the toe down and the leg inward, the stick figure's opposite."""
    import mujoco
    from stickman import rot
    q = np.zeros(m.nq)
    pitch, roll, yaw = pose.trunk
    Rt = rot('z', yaw) @ rot('x', roll) @ rot('y', pitch)
    q[:3] = np.asarray(pose.root) + Rt @ TORSO_FROM_PELVIS
    mujoco.mju_mat2Quat(q[3:7], Rt.flatten())
    set_ = lambda name, v: q.__setitem__(m.jnt_qposadr[m.joint(name).id], v)
    for stick, model in (('L', 'R'), ('R', 'L')):
        hp, hr, kn, an = pose.legs[stick]
        set_(f'{model}_hip_pitch', -hp)
        set_(f'{model}_hip_roll', -hr)
        set_(f'{model}_knee', kn)
        set_(f'{model}_ankle_pitch', -an)
        sp, sr, el = pose.arms[stick]
        set_(f'{model}_shoulder_pitch', sp)
        set_(f'{model}_shoulder_roll', sr)
        set_(f'{model}_elbow', el)
    set_('neck_pitch', pose.neck)
    return q


def export(out, moves):
    """poses.npz (per move, qpos at the video rate) and stops.json (per move, how far past APE0 main's joint stops)."""
    import mujoco
    from stickman import FPS
    m = mujoco.MjModel.from_xml_path(str(MODEL_DIR / 'ape0-rigid.xml'))
    arrays, beyond = {}, {}
    for mv in moves:
        Q = np.array([to_qpos(m, mv(t)) for t in np.arange(0, mv.duration, 1 / FPS)])
        arrays[mv.name] = Q
        ex = {}
        for j in range(1, m.njnt):
            a = m.jnt_qposadr[j]
            lo, hi = m.jnt_range[j]
            over = max(0., Q[:, a].max() - hi, lo - Q[:, a].min())
            if over > np.radians(1):
                ex[m.joint(j).name] = round(float(np.degrees(over)), 1)
        beyond[mv.name] = ex
    np.savez_compressed(out / 'poses.npz', **arrays)
    (out / 'stops.json').write_text(json.dumps(beyond, indent=1))
    return beyond


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--export', action='store_true', help='write APE0 model poses (poses.npz) instead of stick videos')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cat = catalogue()
    if a.export:
        a.out.mkdir(parents=True, exist_ok=True)
        for name, ex in export(a.out, [m for m in cat if not a.only or m.name in a.only]).items():
            print(f'{name:16s} past APE0 main stops (deg): {ex}')
        (a.out / 'moveset.json').write_text(json.dumps([m.entry() for m in cat], indent=1))
        raise SystemExit
    for m in cat:
        if a.only and m.name not in a.only:
            continue
        nums = ', '.join(f'{k} {v}' for k, v in m.scaled.items())
        n = render(m, str(a.out / f'{m.name}.mp4'), S, title=m.title, notes=f'{m.source} | APE0: {nums}', span=m.span,
                   props=m.props)
        print(m.name, n, 'frames', flush=True)
    (a.out / 'moveset.json').write_text(json.dumps([m.entry() for m in cat], indent=1))
