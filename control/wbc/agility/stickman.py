"""Stick-figure videos of candidate movements: a 50 cm ape-proportioned skeleton driven by joint angles over time.

A kinematic preview, not a physics simulation: it shows what a movement asks for (poses, tempo, size, flight), not
whether a body can do it. Side view (x forward, z up) and front view (y left, z up) side by side, floor with a 10 cm
scale, the move's name, its numbers and a clock.

A movement is a function t -> Pose; `render(move, path)` samples it at 30 fps and writes an MP4. The skeleton defaults
are APE0 main's proportions, so the same poses drive the APE0 model (moveset.py --export).

    .venv/bin/python control/wbc/agility/stickman.py --demo OUT.mp4
"""
import argparse
from dataclasses import dataclass, field

import imageio.v2 as imageio
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FPS = 30


@dataclass
class Skeleton:
    """Segment lengths in metres; the defaults are APE0 main's (artifacts/robot/model/ape0-main, zero pose)."""
    pelvis_w: float = .094  # hip pitch axis to hip pitch axis
    trunk: float = .133  # hip line to shoulder line
    shoulder_w: float = .128
    neck: float = .03
    head_r: float = .045
    thigh: float = .096
    shin: float = .062
    foot: float = .118  # heel to toe of the sole; the ankle sits about a third from the heel
    ankle_h: float = .063
    upper_arm: float = .152
    forearm: float = .145

    @property
    def stand_hip_z(self):
        return self.thigh + self.shin + self.ankle_h


@dataclass
class Pose:
    """Root (pelvis centre) position and joint angles in radians. Trunk: pitch (forward +), roll (left side up +),
    yaw. Legs per side: hip pitch (forward swing +), hip roll (outward +), knee (flexion +), ankle pitch (toe up +).
    Arms per side: shoulder pitch (forward/up +), shoulder roll (outward +), elbow (flexion +). Neck: pitch (down +)."""
    root: tuple = (0., 0., .23)
    trunk: tuple = (0., 0., 0.)
    legs: dict = field(default_factory=lambda: dict(R=(0., 0., 0., 0.), L=(0., 0., 0., 0.)))
    arms: dict = field(default_factory=lambda: dict(R=(0., .1, 0.), L=(0., .1, 0.)))
    neck: float = 0.


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def points(S, p):
    """Named 3D points of the stick figure (world frame, z up, x forward, y left)."""
    root = np.array(p.root, float)
    pitch, roll, yaw = p.trunk
    # forward pitch tips the trunk toward +x: rotation about +y by +pitch
    Rt = rot('z', yaw) @ rot('x', roll) @ rot('y', pitch)
    P = dict(pelvis=root)
    P['neck'] = root + Rt @ [0, 0, S.trunk]
    P['head'] = P['neck'] + Rt @ rot('y', p.neck) @ [0, 0, S.neck + S.head_r]
    for side, sy in (('L', 1), ('R', -1)):
        hip = root + Rt @ [0, sy * S.pelvis_w / 2, 0]
        hp, hr, kn, an = p.legs[side]
        Rh = Rt @ rot('x', sy * hr) @ rot('y', -hp)  # hip pitch + swings the leg forward (toward +x)
        knee = hip + Rh @ [0, 0, -S.thigh]
        Rk = Rh @ rot('y', kn)  # knee flexion swings the shin backward
        ankle = knee + Rk @ [0, 0, -S.shin]
        Ra = Rk @ rot('y', -an)
        heel = ankle + Ra @ [-S.foot / 3, 0, -S.ankle_h]
        toe = ankle + Ra @ [2 * S.foot / 3, 0, -S.ankle_h]
        P.update({f'{side}hip': hip, f'{side}knee': knee, f'{side}ankle': ankle, f'{side}heel': heel, f'{side}toe': toe})
        sp, sr, el = p.arms[side]
        sh = P['neck'] + Rt @ [0, sy * S.shoulder_w / 2, 0]
        Rs = Rt @ rot('x', sy * sr) @ rot('y', -sp)
        elbow = sh + Rs @ [0, 0, -S.upper_arm]
        hand = elbow + Rs @ rot('y', -el) @ [0, 0, -S.forearm]
        P.update({f'{side}shoulder': sh, f'{side}elbow': elbow, f'{side}hand': hand})
    return P


BONES = [('pelvis', 'neck'), ('Lhip', 'Rhip'), ('Lshoulder', 'Rshoulder')] + [
    (f'{s}{a}', f'{s}{b}') for s in 'LR' for a, b in (('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'heel'),
                                                       ('heel', 'toe'), ('ankle', 'toe'), ('shoulder', 'elbow'),
                                                       ('elbow', 'hand'))]
COLOURS = dict(L='#1f6fa8', R='#b4571f', C='#222222')


def floor_offset(S, p):
    """Lowest point of the figure (feet, hands, head) above the floor."""
    P = points(S, p)
    return min(v[2] for k, v in P.items() if k != 'pelvis') - 0.


def render(move, path, S=None, title='', notes='', duration=None, span=None, props=(), follow=True):
    """Sample move(t) at FPS for `duration` s and write an MP4. span: (x_min, x_max) of the side view in metres, else a
    camera window that follows the pelvis (floor ticks every 10 cm show the travel). props: boxes (x0, x1, height)."""
    S = S or Skeleton()
    T = duration or move.duration
    frames = []
    xs = [points(S, move(t))['pelvis'][0] for t in np.arange(0, T, 1 / FPS)]
    ys = [points(S, move(t))['pelvis'][1] for t in np.arange(0, T, 1 / FPS)]
    follow_y = max(ys) - min(ys) > .2
    if span:
        x_lo, x_hi = span
    elif not follow or max(xs) - min(xs) < .5:
        x_lo, x_hi = min(xs) - .35, max(xs) + .35
    else:
        x_lo, x_hi = -.45, .45  # moved with the pelvis below
    # both views at one scale: axes widths proportional to their metre spans, same height
    side_w, front_w, height = x_hi - x_lo, .7, .78
    fig = plt.figure(figsize=(9.6, 5.44), dpi=100)
    unit = min(.94 / (side_w + front_w + .05), .80 / height * 5.44 / 9.6)
    ax1 = fig.add_axes([.03, .12, unit * side_w, unit * height * 9.6 / 5.44])
    ax2 = fig.add_axes([.03 + unit * (side_w + .05), .12, unit * front_w, unit * height * 9.6 / 5.44])
    for t in np.arange(0, T, 1 / FPS):
        P = points(S, move(t))
        cam = P['pelvis'][0] if (follow and not span and max(xs) - min(xs) >= .5) else 0.
        cy = P['pelvis'][1] if follow_y else 0.
        for ax, (i, j), lim, lab in ((ax1, (0, 2), (x_lo + cam, x_hi + cam), 'side'), (ax2, (1, 2), (-.35 + cy, .35 + cy), 'front')):
            ax.cla()
            ax.set_xlim(*lim)
            ax.set_ylim(-.03, .75)
            ax.set_autoscale_on(False)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.plot(lim, (0, 0), color='#888888', lw=2)
            if lab == 'side':
                for tick in np.arange(np.ceil(lim[0] * 10) / 10, lim[1], .1):
                    ax.plot((tick, tick), (0, -.008), color='#bbbbbb', lw=1)
            for x0, x1, h in props:
                if lab == 'side':
                    ax.add_patch(plt.Rectangle((x0, 0), x1 - x0, h, color='#dddddd', zorder=0))
                elif x0 <= P['pelvis'][0] + .1:
                    ax.add_patch(plt.Rectangle((-.3, 0), .6, h, color='#eeeeee', zorder=0))
            ax.plot((lim[0] + .02, lim[0] + .12), (-.015, -.015), color='#444444', lw=2)
            ax.text(lim[0] + .07, -.028, '10 cm', ha='center', va='top', fontsize=7, color='#444444')
            ax.set_title(lab, fontsize=9, color='#666666')
            order = sorted(BONES, key=lambda b: (P[b[0]][1] if lab == 'side' else -P[b[0]][0]))
            for a, b in order:
                side = a[0] if a[0] in 'LR' and b[0] in 'LR' and a[0] == b[0] else 'C'
                ax.plot((P[a][i], P[b][i]), (P[a][j], P[b][j]), color=COLOURS[side], lw=3, solid_capstyle='round')
            ax.add_patch(plt.Circle((P['head'][i], P['head'][j]), S.head_r, fill=False, lw=2.5, color=COLOURS['C']))
        fig.text(.02, .95, title, fontsize=12, ha='left', weight='bold')
        fig.text(.02, .02, notes, fontsize=8, color='#444444', ha='left')
        fig.text(.98, .02, f't = {t:4.2f} s', fontsize=9, ha='right', family='monospace')
        fig.text(.98, .95, 'kinematic preview, not physics', fontsize=7, ha='right', color='#999999')
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        for txt in fig.texts[:]:
            txt.remove()
    plt.close(fig)
    imageio.mimwrite(path, frames, fps=FPS, codec='libx264', quality=7, macro_block_size=8)  # 960 x 544
    return len(frames)


class _Demo:
    """A squat-and-hop to check the pipeline: 0.5 s squat, push, ballistic flight, landing."""
    duration = 2.

    def __call__(self, t):
        S = Skeleton()
        crouch = .5 * (1 - np.cos(2 * np.pi * min(t, 1) / 1)) * .04
        z = S.stand_hip_z - .01 - crouch
        if 1.1 < t < 1.3:
            tf = t - 1.1
            z = S.stand_hip_z - .01 + .98 * tf - 9.81 * tf * tf / 2
        k = np.arccos(np.clip((z - S.ankle_h) / (S.thigh + S.shin), -1, 1)) * 2
        legs = (k / 2, 0., k, k / 2)
        return Pose(root=(0, 0, z), trunk=(.2 + .3 * crouch / .04, 0, 0), legs=dict(R=legs, L=legs),
                    arms=dict(R=(-.4 + 2 * crouch / .04, .15, .3), L=(-.4 + 2 * crouch / .04, .15, .3)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--demo')
    a = ap.parse_args()
    if a.demo:
        n = render(_Demo(), a.demo, title='demo: squat and hop', notes='pipeline check')
        print(a.demo, n, 'frames')
