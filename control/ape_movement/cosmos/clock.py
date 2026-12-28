"""The true frame rate of a generated hop: how fast the trunk is pulled down in flight, against 9.81 m/s2.

    .venv-pose/bin/python control/ape_movement/videos/clock.py CLIP.mp4 [...] --leg-px SHARE --leg-m .30 .36

Points on the trunk are followed from picture to picture (Lucas-Kanade), the median vertical step is summed to a height, and every stretch of at least 7 frames that is one clean downward-bending parabola (R2 over .985, trunk well above
its resting height) counts as a hop; its middle 56 % is measured. Right physics on a wrong clock shows as clean parabolas with the same pull every time; the frame rate at which that pull is gravity is the clip's true one. Raising the arms in flight moves the trunk against
the centre of mass, so this is good to perhaps 20 %. The ape's size is assumed.
"""
import argparse

import cv2
import imageio.v3 as iio
import numpy as np


def height(v):
    """Upward way of the trunk, as a share of the picture height."""
    H, W = v.shape[1:3]
    g = [cv2.cvtColor(q, cv2.COLOR_RGB2GRAY) for q in v]
    y = [0.]
    for a, b, q in zip(g, g[1:], v):
        m = ((q.max(-1) < 75) * 255).astype(np.uint8)
        m[:, :int(W * .3)] = m[:, int(W * .7):] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((H // 40,) * 2, np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        k = 1 + st[1:, 4].argmax()
        x0, y0, w, h = st[k, :4]
        # the trunk: the thick middle of the ape
        trunk = np.zeros_like(m)
        d = cv2.distanceTransform((lab == k).astype(np.uint8), cv2.DIST_L2, 5)
        trunk[d > .45 * d.max()] = 255
        p = cv2.goodFeaturesToTrack(a, 150, .003, 4, mask=trunk)
        s, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(25, 25), maxLevel=4)
        y.append(y[-1] - float(np.median((s - p)[ok.ravel() == 1, 0, 1])) / H)
    return np.array(y)


def flights(y):
    out, t = [], 0
    while t < len(y) - 7:
        best = None
        for n in range(7, min(32, len(y) - t) + 1):
            x = np.arange(n)
            c = np.polyfit(x, y[t:t + n], 2)
            r = 1 - ((np.polyval(c, x) - y[t:t + n]) ** 2).sum() / max(((y[t:t + n] - y[t:t + n].mean()) ** 2).sum(), 1e-12)
            top = -c[1] / 2 / c[0]
            if c[0] < 0 and r > .985 and .25 * n < top < .75 * n and np.ptp(y[t:t + n]) > .025:
                best = n, -2 * c[0], r
        if best:  # the stretch reaches into push-off and landing: only its middle is surely in the air
            q = round(best[0] * .22)
            m = y[t + q:t + best[0] - q]
            out.append((t + q, t + best[0] - 1 - q, -2 * np.polyfit(np.arange(len(m)), m, 2)[0], best[2]))
            t += best[0]
        else:
            t += 1
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--leg-px', type=float, required=True, help='thigh and shank, as a share of the picture height')
    ap.add_argument('--leg-m', type=float, nargs=2, default=(.30, .36))
    a = ap.parse_args()
    for f in a.clips:
        y = height(iio.imread(f))
        print(f, iio.immeta(f)['fps'], 'fps in the file')
        for s, e, g, r in flights(y):
            print(f'   frames {s}-{e}: pull {g:.5f} of the picture height per frame2, R2 {r:.3f} -> true rate', *(f'{np.sqrt(9.81 / (g / a.leg_px * m)):.0f}' for m in a.leg_m), 'frames/s')
