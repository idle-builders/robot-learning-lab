"""APE0 play moves: a fresh motion set for the playful-ape target, authored for the body it is built on.

Replaces the 2026-11-08 R3 set (library.catalogue / ape_catalogue / knuckle_catalogue), whose poses predate every
declared joint range and shell (owner 2026-12-21: the body's ranges win; the moves were outdated). Inspired by how
juvenile apes and monkeys signal and play upright (gorilla, chimpanzee and macaque ethograms: Genty et al. 2009,
Froehlich et al. 2016, Wright et al. 2018 and 2021, Laumer et al. 2024): bounce, stamp, clap, play chest beat, arm
shake, head nod and shake, rocking, look-back, crouch-and-stare, peek, reach-down, pirouette turns, gambol, swagger,
plus the walking every ape needs.

Rules every move keeps, on whichever body library.Body loads (APE0_MODEL_DIR):
- every joint inside the body's declared stops on every frame: legs by bounded IK, arms and neck checked where they
  are authored in joint angles (no clipping: a move that leaves the stops raises);
- the stance is the body's own: standing height where the standing ankle sits at STAND_ANKLE_DEG (R3's stand put
  these bodies' ankles 4 deg from the stop);
- a swinging foot clears the floor by SWING_CLEAR_MIN_MM over the middle half of its swing and lands within
  TOUCHDOWN_TILT_MAX_DEG of flat (the IK's swing orientation is soft, so these are measured, not assumed);
- with the feet planted, the centre of mass stays COM_MARGIN_MIN_MM inside the convex hull of the sole corners on the
  floor (kinematic, a static reading; stepping moves keep their ZMP inside the support by the library's preview).

    APE0_MODEL_DIR=artifacts/robot/model/ape0-main .venv-control/bin/python -B control/wbc/agility/play.py --out DIR

writes DIR/report.json: per move, built or the reason it was not, joint spans against the stops, IK miss, stepping stance,
swing clearance and touchdown tilt, centre-of-mass margin inside the feet. --save also writes the built moves
(DIR/moves, library format) and the evaluation tape of them (DIR/eval: agility/tape.py, 0.5 s blends, -> motions.py),
which the WBC evaluate stage replays open loop (--modes reference).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import library as L
from library import DT, FEET, minjerk, osc, quat

STAND_ANKLE_DEG = -14.
SWING_CLEAR_MIN_MM = 5.
TOUCHDOWN_TILT_MAX_DEG = 1.
COM_MARGIN_MIN_MM = 10.
# Stepping stances, least change first: torso height below straight-leg (m) and forward lean (deg). With flat feet and the
# -25 deg ankle stop an upright torso can only drop ~6 mm, which leaves the stance leg straight enough to over-reach
# as the COM sways (Gemini challenge 2026-12-21); leaning forward moves the hips back and lets the knees bend.
GAIT_STANCES = sorted(((dz, l) for dz in (.006, .010, .015, .020) for l in (0, 5, 10, 15, 20, 25)),
                      key=lambda c: (c[0] / .005 + c[1] / 5., c[0]))
GAIT_TOE_OFF = np.radians(20.)  # heel lift before the swing: it keeps the trailing ankle off its dorsiflexion stop
ARM_REST = L.ARM_REST
HEAD = ('neck_yaw', 'neck_pitch')


# ---- the body's own stance -----------------------------------------------------------------------------------------

def body_stand(B):
    """Set library.STAND_Z / GAIT_Z to the height where the standing ankle is STAND_ANKLE_DEG; returns it."""
    a = B.m.jnt_qposadr[B.m.joint('R_ankle_pitch').id]
    for z in np.arange(B.z0 - .001, B.z0 - .03, -.0005):
        q = B.q_stand.copy()
        q[2] = z
        if np.degrees(B.legs(q, {f: B.foot0[f] for f in FEET})[a]) <= STAND_ANKLE_DEG:
            break
    L.STAND_Z = L.GAIT_Z = round(float(z), 4)
    B.fit.update(gait_z=L.GAIT_Z)
    B.set_fit()
    return L.STAND_Z


def stops(B):
    """{qpos address: (lo, hi)} of every limited hinge."""
    return {B.m.jnt_qposadr[j]: tuple(B.m.jnt_range[j]) for j in range(1, B.m.njnt) if B.m.jnt_limited[j]}


def head_adr(B):
    return [B.m.jnt_qposadr[B.m.joint(n).id] for n in HEAD]


def check_stops(B, qpos, name):
    """Raise if any limited joint leaves its stop on any frame (IK round-off 1e-6 rad allowed)."""
    names = {B.m.jnt_qposadr[j]: B.m.joint(j).name for j in range(1, B.m.njnt)}
    for a, (lo, hi) in stops(B).items():
        v = qpos[:, a]
        if v.min() < lo - 1e-6 or v.max() > hi + 1e-6:
            raise ValueError(f'{name}: {names[a]} reaches {np.degrees(v.min()):.1f}..{np.degrees(v.max()):.1f} deg, '
                             f'stops {np.degrees(lo):.1f}..{np.degrees(hi):.1f}')


def _sole_world(B, q, f):
    import body
    import mujoco
    B.d.qpos[:] = q
    mujoco.mj_kinematics(B.m, B.d)
    b = B.m.body(f).id
    return B.d.xpos[b] + body.sole_corners(B.m)[f] @ B.d.xmat[b].reshape(3, 3).T, B.d.xmat[b].reshape(3, 3)


def swing_check(B, motion):
    """(least sole clearance mm over the middle half of every swing, worst touchdown tilt deg); None without swings."""
    q, c = motion['qpos'], motion['corners']
    floor = min(_sole_world(B, q[0], f)[0][:, 2].min() for f in FEET)
    clear, td = np.inf, 0.
    for i, f in enumerate(FEET):
        idx = np.flatnonzero(~c[:, i].any(1))
        for run in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
            for k in run[len(run) // 4: 3 * len(run) // 4]:
                clear = min(clear, _sole_world(B, q[k], f)[0][:, 2].min() - floor)
            R = _sole_world(B, q[run[-1] + 1], f)[1]
            td = max(td, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
    return (None, None) if clear == np.inf else (round(1000 * float(clear), 1), round(td, 1))


def com_margin(B, motion, planted_only=False):
    """Smallest distance (mm) of the COM's ground projection inside the convex hull of the sole corners on the floor,
    every frame (negative: outside). Kinematic and static: a reading, not a balance proof."""
    from scipy.spatial import ConvexHull
    worst = np.inf
    for k, q in enumerate(motion['qpos']):
        on = motion['corners'][k] if motion['corners'] is not None else np.ones((2, 4), bool)
        if (planted_only and not on.all()) or not on.any():  # in flight nothing is under the COM to measure against
            continue
        pts = np.vstack([_sole_world(B, q, f)[0][on[i], :2] for i, f in enumerate(FEET) if on[i].any()])
        c = B.com(q)[:2]
        worst = min(worst, float(min(-(e[:2] @ c + e[2]) for e in ConvexHull(pts).equations)))
    return round(1000 * worst, 1)


def checked(B, motion, stepping=False):
    check_stops(B, motion['qpos'], motion['name'])
    if stepping:
        clear, td = swing_check(B, motion)
        if clear is not None and (clear < SWING_CLEAR_MIN_MM or td > TOUCHDOWN_TILT_MAX_DEG):
            raise ValueError(f"{motion['name']}: swing clearance {clear:.1f} mm (min {SWING_CLEAR_MIN_MM:g}), "
                             f"touchdown tilt {td:.1f} deg (max {TOUCHDOWN_TILT_MAX_DEG:g})")
    else:
        mg = com_margin(B, motion)
        if mg < COM_MARGIN_MIN_MM:
            raise ValueError(f"{motion['name']}: COM {mg:.1f} mm inside the feet (min {COM_MARGIN_MIN_MM:g})")
    return motion


# ---- planted moves with head ---------------------------------------------------------------------------------------

def planted(B, name, family, tempo, unit, duration, torso, arms, head, note, ramp=.4, feet_x=None):
    """library.planted with the head: head(t) -> (neck yaw, neck pitch) deg. torso(t) -> (dp, yaw, pitch, roll)."""
    feet = {f: B.foot0[f] for f in FEET}
    rest = (ARM_REST, ARM_REST)
    reach = max(max(np.abs(np.radians(np.subtract(arms(t), rest))).max() for t in (0., duration)), 1e-9)
    ramp = max(ramp, 1.875 * reach / L.BLEND_SPEED)
    hq = head_adr(B)
    qs = []
    for t in np.arange(0, duration + 2 * ramp, DT):
        w = minjerk(t / ramp) * minjerk((duration + 2 * ramp - t) / ramp)
        tt = np.clip(t - ramp, 0, duration)
        dp, yaw, pitch, roll = torso(tt)
        dp = w * np.asarray(dp, float)
        q = np.zeros(B.m.nq)
        q[:3] = np.r_[0, 0, L.STAND_Z] + dp
        q[0] -= B.fit['sit_back'] * (B.z0 - q[2])
        q[3:7] = quat(w * yaw, w * pitch + B.fit.get('lean_scale', 1.) * L.lean(-dp[2]), w * roll)
        r, l = arms(tt)
        B.set_arms(q, *(np.asarray(a) * w + np.asarray(b) * (1 - w) for a, b in zip((r, l), rest)))
        q[hq] = np.radians(np.asarray(head(tt), float) * w)
        qs.append(B.legs(B.seeded(q, qs[-1] if qs else B.q_stand), feet))
    return checked(B, L.finish(B, name, family, tempo, unit, np.array(qs), np.ones((len(qs), 2), bool), note))


PLANTED_FITS = [dict(c, lean_scale=k) for k in (1., .5, 1.5, 0.) for c in L.fit_candidates('planted')]


def fit_planted(B, make):
    """Build with the least stance change that keeps the legs inside the stops: sit-back (library.fit_candidates
    ('planted')) and how much the torso leans per mm of crouch."""
    first = None
    try:
        for change in PLANTED_FITS:
            B.set_fit(**change)
            try:
                return make()
            except ValueError as e:
                first = first or e
        raise first
    finally:
        B.set_fit(sit_back=0., lean_scale=1.)


still = lambda t: ((0, 0, 0), 0., 0., 0.)
level = lambda t: (0., 0.)


def bounce(B, f, depth=.02):
    """Play bounce: quick bobbing on bent knees, arms loose and swinging with it, head bobbing a beat behind."""
    dip = lambda t: .5 * (1 + osc(t, f, 3., -np.pi / 2))
    torso = lambda t: ((0, 0, -depth * dip(t)), 0., 0., 0.)
    arms = lambda t: ((15 + 15 * dip(t), 12., 0., 35. + 20 * dip(t)),) * 2
    head = lambda t: (0., -8. * osc(t, f, 3., np.pi / 3))
    deep = '' if depth == .02 else f'-{depth * 1000:g}mm'
    return planted(B, f'play-bounce{deep}-{f:g}hz', 'bounce', f, 'bounces/s', 3., torso, arms, head,
                   f'bobbing {depth * 1000:g} mm on bent knees, loose arms swinging with each dip, head nodding a beat behind')


def clap(B, f):
    """Clap: palms meet in front of the chest; the torso lifts a little with each clap."""
    s = lambda t: .5 * (1 + osc(t, f, 2.5, -np.pi / 2))  # 0 open, 1 together
    arm = lambda t: (55., 50. - 40. * s(t), -10. - 25. * s(t), 60. + 15. * s(t))
    torso = lambda t: ((0, 0, -.006 * (1 - s(t))), 0., 0., 0.)
    head = lambda t: (0., -6. * s(t))
    return planted(B, f'clap-{f:g}hz', 'clap', f, 'claps/s', 2.5, torso, lambda t: (arm(t), arm(t)), head,
                   'hands swing in from the sides and meet in front of the chest, small bob with each clap')


def chest_beat(B, f):
    """Play chest beat: alternating fists to the chest, elbows near their stop, head up."""
    base, amp = np.array([45., 30., -45., 82.]), np.array([8., 0., 20., 12.])
    arms = lambda t: (base + amp * osc(t, f, 2.5), base + amp * osc(t, f, 2.5, np.pi))
    head = lambda t: (0., 10. * min(1., t / .4))
    return planted(B, f'play-chest-beat-{f:g}hz', 'play chest beat', f, 'beats/s per hand', 2.5, still, arms, head,
                   'alternating fists toward the chest, chin up; shoulder yaw and elbow carry the beat')


def arm_shake(B, f):
    """Arm shake: both arms raised forward and shaken loosely, body bouncing slightly."""
    arm = lambda t, ph: (110. + 12. * osc(t, f, 2.5, ph), 30. + 10. * osc(t, f, 2.5, ph + np.pi / 2), 0., 25.)
    torso = lambda t: ((0, 0, -.008 * (1 + osc(t, f, 2.5))), 0., 0., 0.)
    head = lambda t: (12. * osc(t, f / 2, 2.5), 5.)
    return planted(B, f'arm-shake-{f:g}hz', 'arm shake', f, 'shakes/s', 2.5, torso,
                   lambda t: (arm(t, 0.), arm(t, np.pi)), head, 'both arms raised forward and shaken loosely, head wagging')


def head_nod(B, f):
    neck = lambda t: (0., -15. * osc(t, f, 2.5))
    return planted(B, f'head-nod-{f:g}hz', 'head nod and shake', f, 'nods/s', 2.5, still, lambda t: (ARM_REST,) * 2, neck,
                   'play nod: neck pitch +-15 deg, body still')


def head_shake(B, f):
    neck = lambda t: (35. * osc(t, f, 2.5), 0.)
    torso = lambda t: ((0, 0, -.004), np.radians(4) * osc(t, f, 2.5), 0., 0.)
    return planted(B, f'head-shake-{f:g}hz', 'head nod and shake', f, 'shakes/s', 2.5, torso, lambda t: (ARM_REST,) * 2,
                   neck, 'play head shake (self-handicap invitation): neck yaw +-35 deg, torso following a little')


def rock(B, f):
    """Bipedal rocking: weight swaying side to side over planted feet, arms out, head counter-tilting by yaw."""
    s = lambda t: osc(t, f, 4.)
    torso = lambda t: ((0, .022 * s(t), -.012), 0., 0., np.radians(5) * s(t))  # 12 mm down: the far leg stays bent
    arms = lambda t: ((20., 40. + 15. * s(t), 0., 30.), (20., 40. - 15. * s(t), 0., 30.))
    head = lambda t: (-10. * s(t), 0.)
    return planted(B, f'rock-{f:g}hz', 'rocking', f, 'rocks/s', 4., torso, arms, head,
                   'rocking +-22 mm and +-5 deg roll over planted feet, arms out, head turning against the rock')


def look_back(B, T):
    """Look-back: torso and head turn over one shoulder, hold, return (play invitation)."""
    hold = .5
    s = lambda t: minjerk(t / T) - minjerk((t - T - hold) / T)
    torso = lambda t: ((0, 0, -.005), np.radians(15) * s(t), 0., 0.)
    head = lambda t: (55. * s(t), 5. * s(t))
    arms = lambda t: ((ARM_REST[0], ARM_REST[1] + 10 * s(t), 0., ARM_REST[3]), ARM_REST)
    return planted(B, f'look-back-{T:g}s', 'look-back', T, 's turn (same back)', 2 * T + hold, torso, arms, head,
                   'torso 15 deg and head 55 deg over the left shoulder, hold 0.5 s, back', ramp=.3)


def crouch_stare(B, T, depth=.06):
    """Crouch-and-stare: drop low in T, hold staring up at the partner, pop back up in T."""
    hold = .6
    s = lambda t: minjerk(t / T) - minjerk((t - T - hold) / T)
    torso = lambda t: ((0, 0, -depth * s(t)), 0., 0., 0.)
    arms = lambda t: ((ARM_REST[0] + 35 * s(t), 15., 0., 45. * s(t) + ARM_REST[3]),) * 2
    head = lambda t: (0., 15. * s(t))
    return planted(B, f'crouch-stare-{T:g}s', 'crouch-and-stare', T, 's down (same up)', 2 * T + hold, torso, arms, head,
                   f'drop {depth * 1000:.0f} mm in T, hold 0.6 s staring up, pop back up in T', ramp=.3)


def peek(B, T):
    """Peek-a-boo: hands come up in front of the face, hold, then fly open with the head popping up."""
    hold = .4
    up = lambda t: minjerk(t / T) - minjerk((t - T - hold) / (T / 2))
    open_ = lambda t: minjerk((t - T - hold) / (T / 2)) - minjerk((t - 2 * T - hold) / T)
    arm = lambda t: (np.array([5., 8., 0., 15.]) + up(t) * np.array([125., 10., -20., 80.])
                     + open_(t) * np.array([95., 70., 0., 30.]))
    head = lambda t: (0., -12. * up(t) + 12. * open_(t))
    torso = lambda t: ((0, 0, -.01 * up(t)), 0., 0., 0.)
    return planted(B, f'peek-{T:g}s', 'peek-a-boo', T, 's hands up', 3 * T + hold, torso, lambda t: (arm(t), arm(t)), head,
                   'hands up in front of the face, head ducked; then arms fly open and the head pops up', ramp=.3)


def reach_down(B, T, depth=.05):
    """Reach-down: crouch low and sweep both hands toward the floor, as if picking something up, then rise."""
    hold = .4
    s = lambda t: minjerk(t / T) - minjerk((t - T - hold) / T)
    torso = lambda t: ((0, 0, -depth * s(t)), 0., 0., 0.)
    arms = lambda t: ((ARM_REST[0] - 5 * s(t), 12., 0., ARM_REST[3] * (1 - s(t))),) * 2
    head = lambda t: (0., -25. * s(t))
    return planted(B, f'reach-down-{T:g}s', 'reach-down', T, 's down (same up)', 2 * T + hold, torso, arms, head,
                   f'crouch {depth * 1000:.0f} mm with straight arms reaching to the floor, looking down, then rise', ramp=.3)


# ---- stepping ------------------------------------------------------------------------------------------------------

def gaited(B, make):
    """Build a stepping move in the first of GAIT_STANCES that keeps it inside the stops and checks, then check it."""
    first = None
    try:
        for dz, lean in GAIT_STANCES:
            B.set_fit(gait_z=B.z0 - dz, gait_lean=np.radians(lean))
            B.ik_miss = B.swing_tilt = 0.
            try:
                m = checked(B, make(), stepping=True)
                m['stance'] = dict(below_straight_mm=round(1000 * dz, 1), lean_deg=lean)
                return m
            except ValueError as e:
                first = first or e
        raise first
    finally:
        B.set_fit(gait_z=L.GAIT_Z, gait_lean=L.GAIT_LEAN, sit_back=0.)


def stamp(B, step_time, n=6):
    steps = [(FEET[i % 2], (0., 0.), 0.) for i in range(n)]
    return L.gait(B, f'stamp-{step_time:g}s', 'stamp', step_time, 's per stamp', steps, step_time,
                  'alternating stamps in place, 20 mm foot lift', swing_h=.02, toe_off=GAIT_TOE_OFF)


def pirouette(B, rate, per=15.):
    """Turn in place in small steps: 90 deg in per-deg step pairs."""
    n = int(round(90 / per))
    T = per / rate
    yaw = {f: 0. for f in FEET}
    steps = []
    for i in range(2 * n):
        f = FEET[i % 2]
        yaw[f] = np.radians(per) * (i // 2 + 1)
        steps.append((f, (0., 0.), yaw[f]))
    return L.gait(B, f'pirouette-{rate:g}dps', 'pirouette', rate, 'deg/s', steps, T,
                  f'90 deg turn in place in {per:g} deg step pairs', swing_h=.015, toe_off=GAIT_TOE_OFF)


def walk(B, step_time, stride=.02, n=6):
    """Forward walk: n steps of stride, feet alternating, then close up."""
    # the first foot steps half a stride, every later step lands one stride ahead of the other foot
    steps = [(FEET[i % 2], (stride * (i + .5), 0.), 0.) for i in range(n)]
    steps.append((FEET[n % 2], (stride * (n - .5), 0.), 0.))
    return L.gait(B, f'walk-{step_time:g}s', 'walk', step_time, 's per step', steps, step_time,
                  f'{n} forward steps of {stride * 1000:.0f} mm, then closing up', swing_h=.02, toe_off=GAIT_TOE_OFF)


def shuffle(B, step_time, width=.025, n=3):
    lead, close = sorted(FEET, key=lambda f: -B.foot0[f][0][1])
    steps = []
    for i in range(1, n + 1):
        steps += [(lead, (0., width * i), 0.), (close, (0., width * i), 0.)]
    for i in range(n - 1, -1, -1):
        steps += [(close, (0., width * i), 0.), (lead, (0., width * i), 0.)]
    return L.gait(B, f'shuffle-{step_time:g}s', 'side shuffle', step_time, 's per step', steps, step_time,
                  f'{n} sideways steps of {width * 1000:.0f} mm and back', swing_h=.015, toe_off=GAIT_TOE_OFF)


# ---- the set -------------------------------------------------------------------------------------------------------

def catalogue(B):
    """[(label, maker)] of the whole set."""
    P = lambda mk: (lambda: fit_planted(B, mk))
    G = lambda mk: (lambda: gaited(B, mk))
    out = [(f'bounce {f:g}', P(lambda f=f: bounce(B, f))) for f in (1.5, 2, 2.5, 3)]
    out += [(f'clap {f:g}', P(lambda f=f: clap(B, f))) for f in (1, 2, 3)]
    out += [(f'chest_beat {f:g}', P(lambda f=f: chest_beat(B, f))) for f in (2, 3, 4)]
    out += [(f'arm_shake {f:g}', P(lambda f=f: arm_shake(B, f))) for f in (2, 3, 4)]
    out += [(f'head_nod {f:g}', P(lambda f=f: head_nod(B, f))) for f in (1.5, 2.5)]
    out += [(f'head_shake {f:g}', P(lambda f=f: head_shake(B, f))) for f in (1.5, 2.5)]
    out += [(f'rock {f:g}', P(lambda f=f: rock(B, f))) for f in (.75, 1, 1.5)]
    out += [(f'look_back {T:g}', P(lambda T=T: look_back(B, T))) for T in (.6, .4)]
    out += [(f'crouch_stare {T:g}', P(lambda T=T: crouch_stare(B, T))) for T in (.6, .4, .3)]
    out += [(f'peek {T:g}', P(lambda T=T: peek(B, T))) for T in (.5, .35)]
    out += [(f'reach_down {T:g}', P(lambda T=T: reach_down(B, T))) for T in (.8, .5)]
    out += [(f'stamp {T:g}', G(lambda T=T: stamp(B, T))) for T in (.5, .4, .3)]
    out += [(f'pirouette {r:g}', G(lambda r=r: pirouette(B, r))) for r in (30, 45, 60)]
    out += [(f'walk {T:g}', G(lambda T=T: walk(B, T))) for T in (.5, .4)]
    out += [(f'shuffle {T:g}', G(lambda T=T: shuffle(B, T))) for T in (.6, .5)]
    return out


HOP_FITS = [dict(crouch=c, pitch=np.radians(p), sit_back=sb) for c in (.04, .05, .03) for p in (25, 15, 35, 5)
            for sb in (.01, 0., .02)]  # 40 mm first: the deepest crouch both bodies reach, so their hops match


def hop(B, h):
    """library.hops (flat-footed vertical hops from a crouch, ballistic flight) in the first crouch, lean and sit-back
    (HOP_FITS) that keeps the legs inside the stops and the COM inside the feet; the library's own (5 cm, 25 deg) needs
    more ankle dorsiflexion than these bodies have."""
    first = None
    for fit in HOP_FITS:
        try:
            m = checked(B, L.hops(B, h, **fit))
            m['stance'] = dict(crouch_mm=fit['crouch'] * 1000, lean_deg=round(float(np.degrees(fit['pitch']))),
                               sit_back_mm=fit['sit_back'] * 1000)
            return m
        except ValueError as e:
            first = first or e
    raise first


def ladder(B):
    """[(label, maker)]: the loaded moves at rising tempo, past what the play set asks, to find where each body's motors
    stop following (owner 2026-12-23: is RS05's extra power an agility advantage, and where is the threshold)."""
    P = lambda mk: (lambda: fit_planted(B, mk))
    G = lambda mk: (lambda: gaited(B, mk))
    out = [(f'bounce {f:g}', P(lambda f=f: bounce(B, f))) for f in (3, 4, 5, 6)]
    out += [(f'bounce 40mm {f:g}', P(lambda f=f: bounce(B, f, .04))) for f in (1.5, 2, 3, 4)]
    out += [(f'crouch_stare {T:g}', P(lambda T=T: crouch_stare(B, T))) for T in (.3, .2, .15, .12)]
    out += [(f'arm_shake {f:g}', P(lambda f=f: arm_shake(B, f))) for f in (4, 5, 6, 8)]
    out += [(f'chest_beat {f:g}', P(lambda f=f: chest_beat(B, f))) for f in (4, 5, 6, 8)]
    out += [(f'stamp {T:g}', G(lambda T=T: stamp(B, T))) for T in (.3, .25, .2, .15)]
    out += [(f'hop {h:g}', lambda h=h: hop(B, h)) for h in (.01, .02, .03, .045, .06)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--set', choices=('play', 'ladder'), default='play', help='the play set, or the speed ladder')
    ap.add_argument('--save', action='store_true', help='also write the built moves and their evaluation tape')
    a = ap.parse_args()
    B = L.Body()
    z = body_stand(B)
    names = {B.m.jnt_qposadr[j]: B.m.joint(j).name for j in range(1, B.m.njnt)}
    rep = dict(body=os.environ.get('APE0_MODEL_DIR'), stand_z_m=z, stand_ankle_deg=STAND_ANKLE_DEG, moves={})
    a.out.mkdir(parents=True, exist_ok=True)
    saved = []
    for label, make in (ladder if a.set == 'ladder' else catalogue)(B):
        t0 = time.time()
        try:
            m = make()
        except ValueError as e:
            rep['moves'][f'failed {label}'] = dict(error=str(e))
            print(f'FAIL {label}:', e, flush=True)
            continue
        q = m['qpos']
        span = {names[ad]: [round(float(np.degrees(q[:, ad].min())), 1), round(float(np.degrees(q[:, ad].max())), 1)]
                for ad in stops(B)}
        rep['moves'][m['name']] = dict(family=m['family'], note=m['note'], seconds=round(len(q) / m['fps'], 2),
            ik_max_miss_mm=round(1000 * m['ik_max_miss_m'], 3), stance=m.get('stance'),
            swing_clearance_mm_and_touchdown_tilt_deg=swing_check(B, m),
            com_margin_planted_mm=com_margin(B, m, planted_only=True), span_deg=span)
        if a.save:
            import target_tapes
            (a.out / 'moves').mkdir(exist_ok=True)
            saved.append(target_tapes.save(dict(m), a.out / 'moves'))
        print(f"{m['name']}: ok, {time.time() - t0:.1f} s, COM margin {rep['moves'][m['name']]['com_margin_planted_mm']} mm", flush=True)
    (a.out / 'report.json').write_text(json.dumps(rep, indent=1) + '\n')
    if a.save:
        import subprocess
        import sys
        (a.out / 'moves' / 'motions.json').write_text(json.dumps(dict(schema='cove50.agility.motions.v1', fps_generated=L.FPS,
            joint_names=[B.m.joint(i).name for i in range(1, B.m.njnt)], motions=saved), indent=1) + '\n')
        here = Path(__file__).resolve().parent
        for argv in ([here / 'tape.py', '--motions', a.out / 'moves', '--output', a.out / 'eval-tape', '--blend-s', .5],
                     [here.parent / 'motions.py', '--tape', a.out / 'eval-tape', '--output', a.out / 'eval']):
            subprocess.run([sys.executable, '-B', *map(str, argv)], check=True, cwd=here.parents[2])


if __name__ == '__main__':
    main()
