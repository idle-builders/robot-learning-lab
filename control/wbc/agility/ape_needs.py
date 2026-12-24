"""Motor requirements calculated from the chimp moves: joint speeds from the joint positions, torques by inverse dynamics.

Owner 2026-12-24: "feed in joint positions from the videos & joint tracking ... and from that calculate motor speeds and
thus motor requirements. That doesn't need learning, that needs calculation." Input: the moves ape_motions.py exported
onto a body (DIR/moves/<move>.npz: qpos, qvel at true time, 200 fps), on that body's model (APE0_MODEL_DIR).

Per frame:
- speed: the joint velocity, the time derivative of the tracked joint positions (Savitzky-Golay, SMOOTH_S);
- torque: inverse dynamics (mj_inverse: mass x acceleration + gravity + velocity terms per segment). The floor's push is
  not in the video: it is solved for, as the smallest non-negative forces at the body's points within CONTACT_TOL of the
  floor, inside a friction pyramid (MU), that carry the root's six generalized forces (NNLS). What no floor force can
  carry is the phantom: a frame where the copied motion is not physically possible as tracked (24 fps tracking noise,
  a hand or foot the camera cannot see). Joint torque = the inverse-dynamics force minus the floor's share;
- power: torque x speed.

Required torque (one model, the clips at their own filmed timing, owner 2026-12-24): per joint group, both sides pooled,
over the frames a floor force can explain, the median over moves of each move's 99th percentile of |torque|; per move
and pooled, 95th/99th percentiles of torque, speed and power.

Sensitivity (owner 2026-12-24: "going down step by step in torque to see how much speed we would get in our movements",
and about 30% above): the pitch joints (SWEPT) get a torque limit of f x their required torque, f in TORQUE_FRACTIONS;
roll and yaw joints keep theirs. Per move,
the tempo k is the fastest playback (1 = as filmed) whose 99th-percentile torque stays within every limit: speeds scale
with k, inertial and velocity torques with k^2, holding torque stays. A move whose holding torque already exceeds a
limit cannot be done at any tempo (k = 0).

Calculation only, no simulation and no controller.

    APE0_MODEL_DIR=artifacts/robot/model/ape0-chimp .venv/bin/python -B control/wbc/agility/ape_needs.py \
        --moves .cache/work/chimp/chimp-cliptime/moves --out DIR
"""
import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.signal import savgol_filter

from design_space import min_line

ROOT = Path(__file__).resolve().parents[3]
G = 9.81
MU = .8
CONTACT_TOL = .012  # m: a body point this close to the floor can push
SMOOTH_S = .06
REG = .02
LEVER = .17  # m, about the chimp body's leg: turns an unbalanced root moment into an equivalent force
GROUPS = dict(hip_pitch=('R_hip_pitch', 'L_hip_pitch'), hip_roll=('R_hip_roll', 'L_hip_roll'),
              hip_yaw=('R_hip_yaw', 'L_hip_yaw'), knee=('R_knee', 'L_knee'), ankle_pitch=('R_ankle_pitch', 'L_ankle_pitch'),
              ankle_roll=('R_ankle_roll', 'L_ankle_roll'), shoulder_pitch=('R_shoulder_pitch', 'L_shoulder_pitch'),
              shoulder_roll=('R_shoulder_roll', 'L_shoulder_roll'), elbow=('R_elbow', 'L_elbow'))
TORQUE_FRACTIONS = (1.3, 1., .8, .6, .4)
# the joints that move the body and set the motor size; roll and yaw joints mostly hold the pose (their torque hardly
# changes with tempo), so they keep their own requirement while these are swept
SWEPT = ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'elbow')
TEMPI = np.round(np.arange(.1, 2.01, .1), 2)  # playback speeds searched
STRIDE = 4  # every 4th frame (200 fps) in the tempo search
EDGES = np.array([[MU, 0, 1], [-MU, 0, 1], [0, MU, 1], [0, -MU, 1]])  # friction pyramid edges (world frame)


class Body:
    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        m = self.m
        # inverse dynamics of the body alone: the model's own floor contacts and joint stops would add their constraint
        # forces to mj_inverse's result (the floor is solved for below), and the motors' rotor inertia (armature) and
        # damping belong to a motor choice, not to what the joint has to deliver
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        m.dof_armature[:] = 0.
        m.dof_damping[:] = 0.
        m.dof_frictionloss[:] = 0.
        self.d = mujoco.MjData(m)
        self.geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        self.verts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]] for g in self.geoms}
        self.dof = {n: m.jnt_dofadr[m.joint(n).id] for g in GROUPS.values() for n in g}
        self.mg = float(m.body_subtreemass[1]) * G

    def contacts(self):
        """World points within CONTACT_TOL of the floor and their bodies."""
        out = []
        for g in self.geoms:
            p = self.d.geom_xpos[g] + self.verts[g] @ self.d.geom_xmat[g].reshape(3, 3).T
            for x in p[p[:, 2] < CONTACT_TOL]:
                out.append((x, self.m.geom_bodyid[g]))
        return out

    def frame(self, q, v, a):
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:], d.qacc[:] = q, v, a
        mujoco.mj_inverse(m, d)
        need = d.qfrc_inverse.copy()
        cols = []
        jp = np.zeros((3, m.nv))
        for x, b in self.contacts():
            mujoco.mj_jac(m, d, jp, None, x, b)
            for e in EDGES:
                cols.append(jp.T @ e)
        f = np.zeros(m.nv)
        if cols:
            A = np.array(cols).T
            k = A.shape[1]
            coef, _ = nnls(np.r_[A[:6], REG * np.eye(k)], np.r_[need[:6], np.zeros(k)])
            f = A @ coef
        rest = need - f
        # impossible as copied: the floor can neither push the body as it accelerates nor turn it as it rotates; the
        # moment is counted as the force that, at the leg's length, would give it (a pose tipping over its support)
        return rest, float(max(np.linalg.norm(rest[:3]), np.linalg.norm(rest[3:6]) / LEVER))


def smooth(q, v, fps):
    w = int(SMOOTH_S * fps) | 1
    v = savgol_filter(v, w, 3, axis=0)
    a = np.gradient(v, 1 / fps, axis=0)
    return v, a


def move_needs(B, path, k=1., stride=1):
    z = np.load(path)
    fps = float(z['fps'][0])
    q = z['qpos']
    v, a = smooth(q, z['qvel'], fps)
    v, a = v * k, a * k * k
    pad = int(.25 * fps)  # library.finish's rest at each end
    rows = range(pad, len(q) - pad, stride)
    tau = np.zeros((len(rows), B.m.nv))
    ph = np.zeros(len(rows))
    for i, t in enumerate(rows):
        tau[i], ph[i] = B.frame(q[t], v[t], a[t])
    return tau, v[pad:len(q) - pad:stride], ph


def summarise(B, tau, vel, ph):
    ok = ph < .1 * B.mg
    out = dict(phantom_share=round(float((~ok).mean()), 3), phantom_mean_bw=round(float(ph.mean() / B.mg), 3))
    for g, names in GROUPS.items():
        ids = [B.dof[n] for n in names]
        T, W = tau[:, ids], vel[:, ids]
        r = {}
        for tag, mask in (('all', np.ones(len(T), bool)), ('physical', ok)):
            t, w = T[mask].ravel(), W[mask].ravel()
            if not len(t):
                continue
            keep = (np.abs(t) <= np.percentile(np.abs(t), 99)) & (np.abs(w) <= np.percentile(np.abs(w), 99))
            line = min_line(t[keep], w[keep])
            r[tag] = dict(torque_Nm=[round(float(np.percentile(np.abs(t), p)), 2) for p in (95, 99)],
                          speed_rad_s=[round(float(np.percentile(np.abs(w), p)), 1) for p in (95, 99)],
                          power_W=[round(float(np.percentile(np.abs(t * w), p)), 1) for p in (95, 99)],
                          line_99=dict(stall_Nm=round(line['stall'], 2), no_load_rad_s=round(min(line['w0'], 1e3), 1),
                                       peak_power_W=round(line['power'], 1)))
        out[g] = r
    return out


def p99(B, tau, ph, group):
    ok = ph < .1 * B.mg
    ids = [B.dof[n] for n in GROUPS[group]]
    t = np.abs(tau[ok][:, ids])
    return float(np.percentile(t, 99)) if t.size else 0.


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--moves', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    model = ROOT / os.environ.get('APE0_MODEL_DIR', 'artifacts/robot/model/ape0-chimp')
    B = Body(model / 'ape0-rigid.xml')
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.moves.glob('*.npz'))
    report = dict(model=str(model.relative_to(ROOT)), mass_kg=round(B.mg / G, 3), mu=MU, contact_tol_m=CONTACT_TOL,
                  smooth_s=SMOOTH_S, moves={}, tempo={})
    pooled = [[], [], []]
    (a.out / 'traces').mkdir(exist_ok=True)
    for f in files:
        tau, vel, ph = move_needs(B, f)
        np.savez_compressed(a.out / 'traces' / f.name, tau=tau, vel=vel, phantom_N=ph, fps=200.,
                            dof={g: [B.dof[n] for n in GROUPS[g]] for g in GROUPS})
        for lst, x in zip(pooled, (tau, vel, ph)):
            lst.append(x)
        report['moves'][f.stem] = summarise(B, tau, vel, ph)
    report['required'] = summarise(B, *(np.concatenate(x) for x in pooled))
    # one requirement per joint group for the whole set: the median over moves of each move's 99th percentile, so two
    # moves whose copied poses the floor cannot carry (sit-stand-a, vertical-jump-a: hip 40-55 N m) do not set it alone
    req = {g: float(np.median([report['moves'][m][g]['physical']['torque_Nm'][1] for m in report['moves']])) for g in GROUPS}
    report['required_torque_Nm'] = {g: round(v, 2) for g, v in req.items()}
    s = report['required']
    print(f'filmed timing: phantom {s["phantom_share"]:.0%};', '  '.join(
        f'{g} {s[g]["physical"]["torque_Nm"][1]}Nm/{s[g]["physical"]["speed_rad_s"][1]}rad/s' for g in
        ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'elbow')), flush=True)
    # torque per move and tempo, then the fastest tempo each torque limit allows
    per = {}
    curve = {}  # move -> tempo -> group -> per-frame (|torque|, |speed|) 99% envelope, for ape_motor_fit.py
    for f in files:
        per[f.stem], curve[f.stem] = {}, {}
        for k in TEMPI:
            tau, vel, ph = move_needs(B, f, k, STRIDE)
            ok = ph < .1 * B.mg
            per[f.stem][float(k)] = {g: p99(B, tau, ph, g) for g in GROUPS}
            curve[f.stem][str(float(k))] = {g: dict(tau=np.round(tau[ok][:, [B.dof[n] for n in GROUPS[g]]], 3).tolist(),
                                                    vel=np.round(vel[ok][:, [B.dof[n] for n in GROUPS[g]]], 3).tolist())
                                            for g in SWEPT}
    np.savez_compressed(a.out / 'tempo-curves.npz', curves=np.array(curve, dtype=object))
    for frac in TORQUE_FRACTIONS:
        row = {}
        for mv, by_k in per.items():
            ok = [k for k in TEMPI if all(by_k[float(k)][g] <= (frac if g in SWEPT else max(frac, 1.)) * req[g] + 1e-9
                                          for g in GROUPS)]
            row[mv] = float(max(ok)) if ok else 0.
        report['tempo'][str(frac)] = row
        print(f'torque {frac:.0%} of required: tempo per move', {m[6:]: v for m, v in row.items()}, flush=True)
    (a.out / 'needs.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
