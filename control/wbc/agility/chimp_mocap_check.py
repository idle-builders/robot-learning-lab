"""Known motion in, error out: what chimp_mocap.py's solver itself costs (docs/research/chimp-motion-capture.md, stage 2).

A scripted chimp motion (hops with raised arms, a knuckle-walk, a chest beat) on a skeleton that differs from the
solver's start is projected into a side and a front camera, given tracker-like faults, and solved from the same rough
start the real clips get (forward from the side view, sideways from the front view, height from both). Faults: slowly
varying point offsets plus per-frame noise (NOISE, % of the leg), DROP of the samples missing, SWAP of the limbs
labelled left for right, a fraction of a frame between the views. --perspective uses pinhole cameras at DISTANCE leg
lengths. --artifact plants a generator contradiction: from ARTIFACT's frames on, the front view alone shows the left arm
hanging instead of what the side view shows; the solver should flag that limb there and nothing else.

This measures the solver and its camera model, not the trackers on chimp images nor the generator's artifacts.

    .venv-control/bin/python -B control/wbc/agility/chimp_mocap_check.py [--moves hops walk beat] [--perspective]
"""
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

import ape_retarget as R
import chimp_mocap as C

FPS, T = 24., 72
LEG_PX = 230.
NOISE_SLOW, NOISE_FAST = .015, .015  # of the leg
DROP, SWAP = .05, .05
DT, YAW_FRONT, ELEV = .4, .15, .08  # frames, rad, rad: the front view's offset, azimuth and both cameras' elevation
DISTANCE = 8.  # leg lengths from camera to ape
ARTIFACT = (28, 50)
TRUE_BONES = dict(hw=.16, px=.02, pz=.03, tx=-.12, tz=.02, trunk=1.06, sw=.24, sd=.06, head_f=.2, head_u=.18, upper=.56,
                  fore=.52, paw=.22, thigh=.5, shin=.5, heel=.07, toe=.28, mid=.14, foot_h=.06,
                  shoulder_h=.03, shoulder_a=-.02, hip_h=.07, hip_a=-.07, knee_h=.03, knee_a=-.06)


def states(t, move):
    """Scripted joint angles and hop height at times t (s)."""
    X = np.zeros((len(t), C.NS))
    ang = {(s, j): dict(flex=np.zeros(len(t)), abd=np.zeros(len(t)), twist=np.zeros(len(t))) for s in C.SIDES
           for j in C.BALL}  # shoulders and hips are scripted as flexion, abduction and twist

    def put(n, v):
        s, _, rest = n.partition('_')
        j, _, k = rest.partition('_')
        if s in C.SIDES and j in C.BALL:
            ang[s, j][k] = np.broadcast_to(v, len(t)).astype(float)
        else:
            X[:, C.S[n]] = v

    both = lambda n, v: [put(f'{s}_{n}', v) for s in C.SIDES]
    w = 2 * np.pi * t
    air = np.zeros(len(t))
    if move == 'hops':
        ph = np.sin(w * 1.2)
        put('pitch', .25 - .1 * ph)
        both('hip_flex', 1.0 - .5 * ph)
        both('hip_abd', .25)
        both('knee', 1.2 - .6 * ph)
        both('ank_pitch', .2 - .2 * ph)
        both('sh_flex', .5 + .3 * ph)  # arms raised sideways through the horizontal
        both('sh_abd', 1.3 + .6 * ph)
        both('elbow', 1.0 + .3 * ph)
        air = .35 * np.clip(ph, 0, None) ** 2
    elif move == 'walk':
        put('pitch', 1.05 + .05 * np.sin(w * 2))
        put('yaw', .1 * np.sin(w * .5))
        put('x', .9 * t)
        for s, o in (('l', 0.), ('r', np.pi)):
            put(f'{s}_hip_flex', 1.35 + .4 * np.sin(w * 1. + o))
            put(f'{s}_hip_abd', .1)
            put(f'{s}_knee', .7 + .3 * np.cos(w * 1. + o))
            put(f'{s}_ank_pitch', .3 + .15 * np.sin(w * 1. + o))
            put(f'{s}_sh_flex', 1.1 - .35 * np.sin(w * 1. + o))
            put(f'{s}_sh_abd', .08)
            put(f'{s}_elbow', .25 + .15 * np.cos(w * 1. + o))
    else:
        put('pitch', .3)
        both('hip_flex', .7)
        both('hip_abd', .3)
        both('knee', .8)
        both('ank_pitch', .15)
        for s, o in (('l', 0.), ('r', np.pi)):
            put(f'{s}_sh_flex', .7 + .25 * np.sin(w * 3. + o))
            put(f'{s}_sh_abd', .45)
            put(f'{s}_sh_twist', -.8)
            put(f'{s}_elbow', 1.7 + .3 * np.sin(w * 3. + o))
    for (s, j), v in ang.items():
        sg = 1. if s == 'l' else -1.
        i = C.S[f'{s}_{j}_x']
        X[:, i:i + 3] = C.ball_state(C.ry(-v['flex']) @ C.rx(sg * v['abd']) @ C.rz(sg * v['twist']), s, j)
    P = C.fk(X, TRUE_BONES)
    X[:, C.S['z']] = air - P[:, C.ENDS, 2].min(1)
    return X, air < 1e-3


def camera(P, B, Rcam, perspective):
    Q = P @ (Rcam @ B).T
    s = LEG_PX / (1 + Q[..., 1] / DISTANCE) if perspective else np.full(Q.shape[:-1], LEG_PX)
    return np.stack([s * Q[..., 0] + 320, -s * Q[..., 2] + 400], -1)


def view(P, B, Rcam, perspective, rng):
    v = C.View.__new__(C.View)
    v.ch = []
    n = len(P)
    for name, _, _, mapping in C.CHANNELS:
        mp = list(mapping)
        pts = [C.PI_[m] for m in mp]
        kp = camera(P[:, pts], B, Rcam, perspective)
        slow = gaussian_filter1d(rng.standard_normal(kp.shape), 6, axis=0)
        kp = kp + LEG_PX * (NOISE_SLOW * slow / slow.std() + NOISE_FAST * rng.standard_normal(kp.shape))
        w = np.where(rng.random(kp.shape[:2]) < DROP, 0., .9)
        pairs = [[(mp.index(f'l_{p}'), mp.index(f'r_{p}')) for p in ch if f'l_{p}' in mp] for ch in C.CHAINS]
        for pr in pairs:
            t = rng.random(n) < SWAP
            for a, b in pr:
                kp[t, a], kp[t, b] = kp[t, b].copy(), kp[t, a].copy()
        v.ch.append(dict(name=name, pts=pts, kp=kp, w=w, pairs=pairs, swap=np.zeros((n, len(C.CHAINS)), bool)))
    return v


def rough_points(c, names):
    """The real clips' start: x from the side view, y from the front view, z from both (human channel)."""
    human = {C.PTS[p]: j for j, p in enumerate(c.side.ch[0]['pts'])}
    P = np.zeros((c.T, len(names), 3))
    for j, n in enumerate(names):
        k = human[n if n in human else 'pelvis' if n == 'hip' else f'{n}_h']
        s, f = c.side.ch[0]['kp'][:, k], c.front.ch[0]['kp'][1:-1, k]
        P[:, j] = np.stack([s[:, 0], f[:, 0], -.5 * (s[:, 1] + f[:, 1])], -1)
    return P / LEG_PX


def clip(move, perspective, seed, artifact=False):
    rng = np.random.default_rng(seed)
    c = C.Clip.__new__(C.Clip)
    c.name, c.T, c.lag, c.leg_px = move, T, 0, LEG_PX
    t = np.arange(T) / FPS
    X, c.contact = states(t, move)
    c.B_side, c.B_front = C.basis([1, 0, 0], [0, 0, 1]), C.basis([0, 1, 0], [0, 0, 1])
    c.side = view(C.fk(X, TRUE_BONES), c.B_side, C.cam_rot(ELEV, 0.), perspective, rng)
    # stored front frame i is at side frame i - 1 - DT, so the solver should find dt = DT
    Xf, _ = states((np.arange(T + 2) - 1 - DT) / FPS, move)
    if artifact:
        i = C.S['l_sh_x']
        hang = C.ball_state(np.eye(3)[None], 'l', 'sh')[0]
        a0, a1 = ARTIFACT
        Xf[a0 + 1:a1 + 1, i:i + 3] = hang
        Xf[a0 + 1:a1 + 1, C.S['l_elbow']] = .2
    c.front = view(C.fk(Xf, TRUE_BONES), c.B_front, C.cam_rot(ELEV, 0., YAW_FRONT), perspective, rng)
    names = list(R.JOINTS)
    P = rough_points(c, names)
    o = .5 * (P[:, names.index('l_hip')] + P[:, names.index('r_hip')])[T // 2]
    c.X0 = C.init_states(P - o, names)
    c.cam_side0 = np.r_[0., 0., LEG_PX, LEG_PX * o[0], -LEG_PX * o[2]]
    c.cam_front0 = np.r_[0., 0., 0., LEG_PX, LEG_PX * o[1], -LEG_PX * o[2], 0.]
    return c, X


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--moves', nargs='+', default=['hops', 'walk', 'beat'])
    ap.add_argument('--perspective', action='store_true')
    ap.add_argument('--artifact', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=300)
    a = ap.parse_args()
    for mv in a.moves:
        c, X = clip(mv, a.perspective, a.seed, a.artifact)
        assert C.residuals(C.start([c]), [c]).size == C.sparsity([c]).shape[0]
        sol = C.fit([c], a.iters)
        _, (p,) = C.unpack(sol.x, [c])
        labels, conf = C.attribute(c, p)
        gen = {l: C._ranges(labels[:, k] == 'generator', np.arange(T)) for k, l in enumerate(C.LIMBS)}
        P, Q = C.fk(X, TRUE_BONES), C.fk(p['X'], p['b'])
        P0 = C.fk(c.X0, dict(zip(C.BN, C.B0)))
        rel = lambda V: V - V[T // 2, C.PI_['pelvis']]
        err = 100 * np.linalg.norm(rel(Q) - rel(P), axis=-1)  # % of the leg
        own = lambda V: V - V[:, [C.PI_['pelvis']]]
        pose = 100 * np.linalg.norm(own(Q) - own(P), axis=-1)  # each frame about its own pelvis: without the path
        err0 = 100 * np.linalg.norm(rel(P0) - rel(P), axis=-1)
        ang = lambda n: round(float(np.degrees(np.median(np.abs(
            np.stack([p['X'][:, C.S[f'{s}_{n}']] - X[:, C.S[f'{s}_{n}']] for s in C.SIDES]))))), 1)
        turn = lambda j: round(float(np.degrees(np.median([C.Rotation.from_matrix(
            C.ball_rot(p['X'], s, j).transpose(0, 2, 1) @ C.ball_rot(X, s, j)).magnitude() for s in C.SIDES]))), 1)
        print(json.dumps(dict(
            move=mv, perspective=a.perspective, status=int(sol.status), cost=round(float(sol.cost), 1),
            start_error_3d_pct_leg=round(float(np.median(err0)), 1),
            error_3d_pct_leg=dict(p50=round(float(np.median(err)), 1), p90=round(float(np.percentile(err, 90)), 1)),
            pose_error_pct_leg={q: round(float(np.percentile(pose, q)), 1) for q in (50, 90)},
            offsets={k: [TRUE_BONES[k], round(float(p['b'][k]), 3)] for k in C.OFFSETS},
            worst_points={C.PTS[j]: round(float(np.median(err[:, j])), 1) for j in np.argsort(np.median(err, 0))[::-1][:5]},
            angle_error_deg=dict(shoulder=turn('sh'), hip=turn('hip'), **{n: ang(n) for n in ('elbow', 'knee', 'ank_pitch')}),
            bone_error_pct={k: round(100 * float(p['b'][k] / TRUE_BONES[k] - 1), 1)
                            for k in ('trunk', 'upper', 'fore', 'thigh', 'shin', 'sw', 'hw')},
            dt=[DT, round(float(p['cf'][6]), 2)], front_yaw=[YAW_FRONT, round(float(p['cf'][2]), 2)],
            inverse_distance=[round(1 / DISTANCE, 3) if a.perspective else 0., round(float(p['cs'][5]), 3),
                              round(float(p['cf'][7]), 3)],
            planted=['l_arm', *ARTIFACT] if a.artifact else None, generator={k: v for k, v in gen.items() if v},
            tracker_pct=round(100 * float((labels == 'tracker').mean()), 1))), flush=True)


if __name__ == '__main__':
    main()
