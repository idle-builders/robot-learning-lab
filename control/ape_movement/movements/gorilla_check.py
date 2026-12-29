"""Our plain gorilla against real walking gorillas (Ito & Ogihara, Zenodo 21784326, CC BY 4.0: joint positions, 3 adults, 16 walks).

    .venv-pose/bin/python control/ape_movement/movements/gorilla_check.py --data DIR [--plot OUT.png]

DIR holds the 16 CSV files of the record. Prints body lengths per animal and the walk's sagittal angles in plain_ape.py's convention, beside ours.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
import plain_ape as A  # noqa: E402

SEG = dict(arm=('Shoulder', 'Elbow'), fore=('Elbow', 'Wrist'), hand_part=('Wrist', 'Hand'), thigh=('Hip', 'Knee'), shank=('Knee', 'Ankle'), foot_part=('Ankle', 'Foot'))
GRID = np.linspace(0, 1, 50, endpoint=False)


def load(path):
    names = path.read_text().splitlines()[0].split(',')
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    P = {n[:-2]: a[:, i:i + 3] for i, n in enumerate(names) if n.endswith('_x')}
    hip = (P['LHip'] + P['RHip']) / 2
    if np.nanmean(np.diff(hip[:, 0])) < 0:  # always walk towards +x, left stays left
        P = {k: v * [-1, -1, 1] for k, v in P.items()}
    return a[:, 0], P


def stance(t, p, speed):
    """Every recording is one whole stride: touchdown sample and duty factor of a hand or foot, taking the end as joined to the start."""
    v = np.gradient(p[:, 0], t)
    down = np.array([v[np.arange(i - 2, i + 3) % len(v)].mean() for i in range(len(v))]) < .35 * speed
    runs = [(n, k) for k in range(len(v)) if down[k] and not down[k - 1] for n in [next(n for n in range(1, len(v) + 1) if n == len(v) or not down[(k + n) % len(v)])]]
    n, k = max(runs)
    return k, n / len(v)


def seg_angle(P, a, b):
    d = P[b] - P[a]
    return np.degrees(np.arctan2(d[:, 0], -d[:, 2]))


def measure(files):
    L, cyc, info = {k: [] for k in (*SEG, 'trunk', 'shoulders', 'hips', 'hip_height', 'shoulder_height', 'ear_height', 'ear_forward')}, {k: [] for k in ('thigh', 'knee', 'arm', 'elbow')}, []
    for f in files:
        t, P = load(f)
        n = np.linalg.norm
        for k, (a, b) in SEG.items():
            L[k] += [np.nanmedian(n(P[s + a] - P[s + b], axis=1)) for s in 'LR']
        hip, sh, ear = [(P['L' + j] + P['R' + j]) / 2 for j in ('Hip', 'Shoulder', 'Ear')]
        ground = np.nanpercentile(np.concatenate([P[s + j][:, 2] for s in 'LR' for j in ('Foot', 'Hand')]), 5)
        L['trunk'].append(np.nanmedian(n(sh - hip, axis=1)))
        L['shoulders'].append(np.nanmedian(n(P['LShoulder'] - P['RShoulder'], axis=1)))
        L['hips'].append(np.nanmedian(n(P['LHip'] - P['RHip'], axis=1)))
        L['hip_height'].append(np.nanmedian(hip[:, 2]) - ground)
        L['shoulder_height'].append(np.nanmedian(sh[:, 2]) - ground)
        L['ear_height'].append(np.nanmedian(ear[:, 2]) - ground)
        L['ear_forward'].append(np.nanmedian(ear[:, 0] - sh[:, 0]))
        speed = np.polyfit(t, hip[:, 0], 1)[0]
        n_, T, roll_ = len(t) - 1, t[-1], lambda x, k: np.interp(GRID * n_, np.arange(n_ + 1), np.append(np.roll(x[:n_], -k), x[k]))
        d = sh - hip
        start = {}
        for s in 'LR':
            for tip, up, lo, pair in (('Foot', seg_angle(P, s + 'Hip', s + 'Knee'), seg_angle(P, s + 'Knee', s + 'Ankle'), ('thigh', 'knee')),
                                      ('Hand', seg_angle(P, s + 'Shoulder', s + 'Elbow'), seg_angle(P, s + 'Elbow', s + 'Wrist'), ('arm', 'elbow'))):
                k, duty = stance(t[:n_], P[s + tip][:n_], speed)
                start[s + tip] = k / n_
                cyc[pair[0]].append(roll_(up, k))
                cyc[pair[1]].append(roll_(up - lo if tip == 'Foot' else lo - up, k))
                info.append((tip, speed, T, duty))
        # trunk, from the left foot's touchdown; heights and sideways as shares of the trunk, a straight drift taken out
        k = int(start['LFoot'] * n_)
        flat = lambda x: x - np.polyval(np.polyfit(t, x, 1), t)
        side = lambda j: np.degrees(np.arctan2(P['L' + j][:, 2] - P['R' + j][:, 2], P['L' + j][:, 1] - P['R' + j][:, 1]))
        turn = lambda j: np.degrees(np.arctan2(P['R' + j][:, 0] - P['L' + j][:, 0], P['L' + j][:, 1] - P['R' + j][:, 1]))
        size = np.linalg.norm(d, axis=1).mean()
        for name, x in dict(trunk=np.degrees(np.arctan2(d[:, 2], d[:, 0])), bob_hip=flat(hip[:, 2]) / size, bob_shoulder=flat(sh[:, 2]) / size, sway_hip=flat(hip[:, 1]) / size,
                            sway_shoulder=flat(sh[:, 1]) / size, roll_hip=flat(side('Hip')), roll_shoulder=flat(side('Shoulder')), yaw_hip=flat(turn('Hip')), yaw_shoulder=flat(turn('Shoulder'))).items():
            cyc.setdefault(name, []).append(roll_(x, k))
        lag = [(start[s + 'Hand'] - start[s + 'Foot']) % 1 for s in 'LR']
        L.setdefault('hand after foot, of stride', []).append(np.mean(lag))
        L.setdefault('hand track, half width', []).append(np.median(np.abs(P['LHand'][:, 1] - P['RHand'][:, 1])) / 2)
    return {k: float(np.median(v)) for k, v in L.items()}, {k: np.array(v) for k, v in cyc.items()}, info


def ours():
    s = A.SPECIES['gorilla']
    q, rep = A.fit(s)
    k = A.limbs(s, q, GRID)
    d = np.degrees
    J = [A.skeleton(s, q, t)[0] for t in np.linspace(0, rep['stride_s'], 24, endpoint=False)]
    z = lambda n: np.mean([(j['l_' + n][2] + j['r_' + n][2]) / 2 for j in J])
    hand, foot = np.linalg.norm(J[0]['l_wrist'] - J[0]['l_hand']), np.linalg.norm(J[0]['l_ankle'] - J[0]['l_toe'])
    L = dict(arm=s['arm'], fore=s['fore'], hand_part=hand, thigh=s['thigh'], shank=s['shank'], foot_part=foot, trunk=s['trunk'], shoulders=s['shoulders'], hips=s['hips'],
             hip_height=z('hip'), shoulder_height=z('shoulder'), ear_height=np.mean([j['head'][2] for j in J]), ear_forward=np.mean([j['head'][0] - (j['l_shoulder'][0] + j['r_shoulder'][0]) / 2 for j in J]))
    return L, dict(thigh=d(k['thigh']), knee=d(k['thigh'] - k['shank']), arm=d(k['arm']), elbow=d(k['fore'] - k['arm']), trunk=np.full(50, d(q[1]))), rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--plot', type=Path)
    a = ap.parse_args()
    R = {n: measure(sorted(a.data.glob(n + '*.csv'))) for n in ('GK', 'GT', 'MT')}
    L, C, rep = ours()
    leg = lambda x: x['thigh'] + x['shank']
    print('length as share of thigh + shank   ' + ''.join(f'{n:>8}' for n in R) + '    mean    ours')
    for k in L:
        v = [r[0][k] / leg(r[0]) for r in R.values()]
        print(f'{k:34}' + ''.join(f'{x:8.2f}' for x in v) + f'{np.mean(v):8.2f}{L[k] / leg(L):8.2f}')
    print('thigh + shank, m                  ' + ''.join(f'{leg(r[0]):8.3f}' for r in R.values()) + f'        {leg(L):8.3f}')
    for n, r in R.items():
        for tip in ('Foot', 'Hand'):
            i = np.array([x[1:] for x in r[2] if x[0] == tip])
            if len(i):
                print(n, tip, len(i), 'strides: speed %.2f m/s, stride %.2f s, %.2f m, duty %.2f' % (*np.nanmean(i[:, :2], 0), np.nanmean(i[:, 0] * i[:, 1]), np.nanmean(i[:, 2])))
    print('ours', {k: rep[k] for k in ('speed', 'stride_s', 'stride')})
    for k in ('hand after foot, of stride', 'hand track, half width'):
        print(k, *(f'{n} {r[0][k]:.2f}' for n, r in R.items()))
    print('angles at touchdown / a third / 65 %, and lowest..highest')
    for k in C:
        f = lambda c: '/'.join(f'{c[int(p * 50)]:.0f}' for p in (0, .33, .65)) + f' {c.min():.0f}..{c.max():.0f}'
        print(f'{k:7}', *(f'{n} {f(r[1][k].mean(0))} |' for n, r in R.items()), 'ours', f(C[k]))
    print('trunk movement: amplitude and phase (share of stride after left foot touchdown) of the main wave')
    for k in ('bob_hip', 'bob_shoulder', 'sway_hip', 'sway_shoulder', 'roll_hip', 'roll_shoulder', 'yaw_hip', 'yaw_shoulder'):
        h = 2 if k.startswith('bob') else 1
        out = []
        for n, r in R.items():
            w = np.fft.rfft(r[1][k].mean(0))[h] * 2 / 50
            out.append(f'{n} {abs(w):.3f} @{(-np.angle(w) / 2 / np.pi / h) % (1 / h):.2f}')
        print(f'{k:14}', *out)
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
        for x, k in zip(ax, C):
            for (n, r), c in zip(R.items(), ('#9ab', '#789', '#456')):
                if len(r[1][k]):
                    x.plot(GRID * 100, r[1][k].mean(0), color=c, label='real ' + n)
            x.plot(GRID * 100, C[k], color='#d62', lw=2.5, label='ours')
            x.set(title=k + ', degrees', xlabel='% of stride')
        ax[0].legend()
        plt.tight_layout()
        plt.savefig(a.plot, dpi=80)


if __name__ == '__main__':
    main()
