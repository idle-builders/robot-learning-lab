"""Which motors cover what the chimp moves need: ape_needs.py's per-frame joint torques and speeds against every motor in
our list.

Motor list: the parts in robot/model/dynamics/actuator-dynamics.json (catalogue law: peak = stall torque, no-load speed,
rated torque; 12 V serial servos derated to the 11.1 V rail as the simulator does), plus RobStride's full joint range
(RS00-RS06) from robstride.com (product pages, read 2026-12-24, at 48 V rated except RS01 at 36 V; ROBSTRIDE below).
Prices: robot/actuators/parts.csv observed unit prices where recorded.

Per joint group (both sides) and motor, over the frames a floor force can explain:
- covered: share of frames inside the motor's straight torque-speed line (|tau| <= peak x (1 - w/w0) while driving,
  <= peak while braking);
- peak margin: the motor's peak torque over the move's 99th-percentile torque;
- thermal: RMS torque over the motor's rated (continuous) torque (above 1 it overheats on a sustained repeat);
- speed margin: the motor's no-load speed over the 99th-percentile joint speed.

    .venv/bin/python -B control/wbc/agility/ape_motor_fit.py --needs DIR [--out DIR/motor-fit.json]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAIL_12V = 11.1 / 12  # the simulator's best-estimate rail for the 12 V servos
REAL = ('c047', 'sts3250', 'st3025', 'st3215-hs', 'rsbl85-12', 'ak45-10', 'ak60-6', 'ake40-6', 'edulite-05',
        'gim3505-8', 'gim4305-10', 'dm-j3507', 'dm-j4310', 'rs05')
# robstride.com product pages (www.robstride.com/products/robStride0X), read 2026-12-24: peak, rated N m, no-load rad/s
# (rpm x 2 pi / 60, +-10%), mass kg, rated V
ROBSTRIDE = {'RobStride RS00': (14., 5., 33.0, .310, 48), 'RobStride RS01': (17., 6., 33.0, .380, 36),
             'RobStride RS02': (17., 6., 42.9, .405, 48), 'RobStride RS03': (60., 20., 20.4, .880, 48),
             'RobStride RS04': (120., 40., 20.9, 1.420, 48), 'RobStride RS05 (48 V)': (5.5, 1.6, 50.3, .191, 48),
             'RobStride RS06': (36., 11., 50.3, .621, 48)}
PRICE_IDS = {'st3025': 'waveshare-st3025', 'rsbl85-12': 'waveshare-rsbl85-12', 'st3215-hs': 'spotpear-st3215-hs',
             'ak60-6': 'cubemars-ak60-6-v3-0', 'edulite-05': 'robstride-edulite-05', 'rs05': 'robstride-robstride-05',
             'RobStride RS00': 'robstride-robstride-00', 'RobStride RS01': 'robstride-robstride-01',
             'RobStride RS02': 'robstride-robstride-02', 'RobStride RS03': 'robstride-robstride-03',
             'RobStride RS04': 'robstride-robstride-04', 'RobStride RS05 (48 V)': 'robstride-robstride-05',
             'RobStride RS06': 'robstride-robstride-06'}
GROUPS = ('hip_pitch', 'knee', 'ankle_pitch', 'hip_roll', 'hip_yaw', 'ankle_roll', 'shoulder_pitch', 'shoulder_roll',
          'elbow')


def motors():
    prices = {}
    with open(ROOT / 'robot/actuators/parts.csv') as f:
        for r in csv.DictReader(f):
            if r.get('observed_price_usd'):
                prices[r['id']] = float(r['observed_price_usd'])
    side = json.loads((ROOT / 'robot/model/dynamics/actuator-dynamics.json').read_text())['models']
    out = []
    for k in REAL:
        m = side[k]
        s = RAIL_12V if not m.get('supply_V') else 1.
        out.append(dict(id=k, name=m['model'].split(' (')[0], peak=m['stall_torque_Nm'] * s,
                        w0=m['no_load_speed_rad_s'] * s, rated=m['rated_torque_Nm'] * s, mass_kg=m['mass_kg'],
                        volts=m.get('supply_V') or 11.1, price_usd=prices.get(PRICE_IDS.get(k, ''))))
    for k, (pk, rated, w0, mass, v) in ROBSTRIDE.items():
        out.append(dict(id=k, name=k, peak=pk, w0=w0, rated=rated, mass_kg=mass, volts=v,
                        price_usd=prices.get(PRICE_IDS.get(k, ''))))
    return out


def fit(tau, w, mot):
    """tau, w: per-frame signed torque and speed of one joint."""
    drive = np.sign(tau) * w > 0
    lim = np.where(drive, mot['peak'] * np.clip(1 - np.abs(w) / mot['w0'], 0, None), mot['peak'])
    return dict(covered=round(float((np.abs(tau) <= lim).mean()), 3),
                peak_margin=round(float(mot['peak'] / max(np.percentile(np.abs(tau), 99), 1e-6)), 2),
                thermal=round(float(np.sqrt((tau ** 2).mean()) / mot['rated']), 2),
                speed_margin=round(float(mot['w0'] / max(np.percentile(np.abs(w), 99), 1e-6)), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--needs', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    needs = json.loads((a.needs / 'needs.json').read_text())
    mg = needs['mass_kg'] * 9.81
    tr = {f.stem: np.load(f, allow_pickle=True) for f in sorted((a.needs / 'traces').glob('*.npz'))}
    dof = tr[next(iter(tr))]['dof'].item()
    M = motors()
    out = dict(motors=M, moves={}, pooled={})
    for g in GROUPS:
        T, W = [], []
        for mv, t in tr.items():
            ok = t['phantom_N'] < .1 * mg
            T.append(t['tau'][ok][:, dof[g]].ravel())
            W.append(t['vel'][ok][:, dof[g]].ravel())
            out['moves'].setdefault(mv, {})[g] = {m['id']: fit(T[-1], W[-1], m) for m in M}
        out['pooled'][g] = {m['id']: fit(np.concatenate(T), np.concatenate(W), m) for m in M}
    # fastest tempo per move with each motor on every pitch joint: the largest playback speed k at which 99% of the
    # move's frames stay inside the motor's torque-speed line on every one of those joints
    cpath = a.needs / 'tempo-curves.npz'
    if cpath.exists():
        curves = np.load(cpath, allow_pickle=True)['curves'].item()
        out['tempo'] = {}
        for m in M:
            row = {}
            for mv, by_k in curves.items():
                ok = [float(k) for k, gs in by_k.items()
                      if all(fit(np.ravel(v['tau']), np.ravel(v['vel']), m)['covered'] >= .99 for v in gs.values()
                             if len(v['tau']))]
                row[mv] = max(ok) if ok else 0.
            out['tempo'][m['id']] = row
    (a.out or a.needs / 'motor-fit.json').write_text(json.dumps(out, indent=1) + '\n')
    for g in ('hip_pitch', 'knee', 'ankle_pitch', 'shoulder_pitch', 'elbow'):
        best = sorted(M, key=lambda m: (-(out['pooled'][g][m['id']]['covered'] >= .99), m['mass_kg']))
        print(g.ljust(15), ', '.join(f"{m['id']} {out['pooled'][g][m['id']]['covered']:.0%}" for m in best[:6]))


if __name__ == '__main__':
    main()
