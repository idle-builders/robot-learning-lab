"""Checks of ape_moves_needs.py's torques on two cases workable by hand.

1. A symmetric crouch held still on both feet. The floor pushes half the weight up under the centre of mass on each foot, so each knee holds
   (half the weight) x (horizontal distance knee to centre of mass) minus (weight of shin and foot) x (distance knee to their centre).
2. A straight arm swinging like a pendulum from a fixed shoulder: torque = m g l sin(angle) + I x angular acceleration.
Then a heavier motor: 1 kg more at each knee axis must make the body 2 kg heavier and leave the shoulder torque alone.

    .venv-control/bin/python -B control/wbc/agility/ape_moves_check.py --model DIR/ape0-chimp
"""
import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

import ape_moves_body as B
import ape_moves_needs as N

G = 9.81


def crouch(D):
    """Feet flat, knee 90 deg, trunk pitch turned until the centre of mass lies over the middle of the soles."""
    m, d = D.m, D.d
    adr = {j: m.joint(j).qposadr[0] for j in N.JOINTS}

    def pose(lean):
        q = m.qpos0.copy()
        ankle, knee = math.radians(-40), math.radians(90)
        for S in 'RL':
            q[adr[f'{S}_ankle_pitch']], q[adr[f'{S}_knee']], q[adr[f'{S}_hip_pitch']] = ankle, knee, -(ankle + knee) - lean
        q[3:7] = [math.cos(lean / 2), 0, math.sin(lean / 2), 0]
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        q[2] -= (d.xpos[m.body('R_foot').id] + d.xmat[m.body('R_foot').id].reshape(3, 3) @ [0, 0, B.SOLE])[2]
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        return q, d.subtree_com[D.root][0] - d.xpos[m.body('R_foot').id][0] - (B.TOE + B.HEEL) / 2
    lo, hi = -.5, 1.4
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pose(mid)[1] < 0 else (lo, mid)
    return pose((lo + hi) / 2)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--model', type=Path, required=True)
    xml = ap.parse_args().model / 'ape0-rigid.xml'
    D = N.Dyn(xml)
    m, d = D.m, D.d
    zero = np.zeros(m.nv)
    feet = dict(l_toe='floor', r_toe='floor', l_hand='', r_hand='', seat='')
    q = crouch(D)
    tau, gap, _ = D.frame(q, zero, zero, feet)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    com, W = d.subtree_com[D.root][0], D.mg
    for S in 'RL':
        i = N.JOINTS.index(f'{S}_knee')
        x = d.xanchor[m.joint(f'{S}_knee').id][0]
        below = [m.body(f'{S}_{b}').id for b in ('shin', 'ankle_pitch', 'foot')]
        w = sum(m.body_mass[b] for b in below) * G
        c = sum(m.body_mass[b] * d.xipos[b][0] for b in below) * G / w
        hand = W / 2 * (com - x) - w * (c - x)
        print(f'crouch, {S} knee: by hand {abs(hand):.3f} N m, calculated {abs(tau[i]):.3f} N m; unexplained {gap:.4f} of the weight')
        assert abs(abs(hand) - abs(tau[i])) < .02 * abs(hand)
    # the arm: everything still but one shoulder
    q = m.qpos0.copy()
    j, dof = m.joint('R_shoulder_pitch'), m.joint('R_shoulder_pitch').dofadr[0]
    arm = [m.body(f'R_{b}').id for b in ('shoulder_pitch_link', 'shoulder_roll_link', 'upper_arm', 'forearm')]
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    p = d.xanchor[j.id].copy()
    M = sum(m.body_mass[b] for b in arm)
    r = sum(m.body_mass[b] * (d.xipos[b] - p) for b in arm) / M
    inertia = 0.
    for b in arm:
        R = d.ximat[b].reshape(3, 3)
        s = d.xipos[b] - p
        inertia += (R @ np.diag(m.body_inertia[b]) @ R.T)[1, 1] + m.body_mass[b] * (s[0]**2 + s[2]**2)
    amp, om, worst, peak = math.radians(50), 2 * math.pi * 1.5, 0., 0.
    for t in np.linspace(0, 1 / 1.5, 41):
        a, acc = amp * math.sin(om * t), -amp * om * om * math.sin(om * t)
        d.qpos[:], d.qvel[:], d.qacc[:] = q, 0, 0
        d.qpos[j.qposadr[0]], d.qvel[dof], d.qacc[dof] = a, amp * om * math.cos(om * t), acc
        mujoco.mj_inverse(m, d)
        # the joint turns about -y: + swings the arm forward (+x)
        x = r[0] * math.cos(a) - r[2] * math.sin(a)
        hand = M * G * x + inertia * acc
        worst, peak = max(worst, abs(hand - d.qfrc_inverse[dof])), max(peak, abs(hand))
    print(f'swinging arm ({M:.3f} kg, 50 deg, 1.5 Hz): peak by hand {peak:.3f} N m, largest difference {worst:.4f} N m')
    assert worst < .01 * peak
    # one more kilogram at each knee axis
    q = crouch(D)
    base = D.frame(q, zero, zero, feet)[0]
    E = N.Dyn(xml, dict(knee='x'), dict(N.motors(), x=dict(mass_kg=N.motors()['st3025']['mass_kg'] + 1)))
    print(f'1 kg more per knee motor: body {D.mg / G:.3f} -> {E.mg / G:.3f} kg')
    assert abs(E.mg / G - D.mg / G - 2) < 1e-6
    heavy = E.frame(q, zero, zero, feet)[0]
    i = N.JOINTS.index('R_shoulder_pitch')
    assert abs(heavy[i] - base[i]) < 1e-6
    print('shoulder torque unchanged; all checks pass')


if __name__ == '__main__':
    main()
