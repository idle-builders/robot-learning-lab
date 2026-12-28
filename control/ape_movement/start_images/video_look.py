"""First look at a downloaded real video, locked in: locked.sh start_images/video_look.py sheets DIR reads DIR/video.webm and writes DIR/out/: facts.json (every picture's time, how much it differs from
the one before: cuts and repeated pictures stand out), sheet-NN.jpg (24 pictures each, evenly spaced, numbered) and video.mp4, written anew from the pictures, which is safe to use outside.

    ... cut DIR FIRST LAST      out/pictures/NNNN.png, every picture of one stretch at full size
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

what, d = sys.argv[1], Path(sys.argv[2])
cap = cv2.VideoCapture(str(d / 'video.webm'))
fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
if what == 'cut':
    a, b = map(int, sys.argv[3:5])
    (d / 'out/pictures').mkdir(exist_ok=True)
times, diff, small, old, n, film = [], [], [], None, 0, None
while True:
    ok, im = cap.read()
    if not ok:
        break
    if what == 'cut':
        if a <= n <= b:
            cv2.imwrite(str(d / f'out/pictures/{n:04d}.png'), im)
    else:
        if film is None:
            film = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{fps:.5f}', '-i', '-', '-an', '-c:v', 'libx264',
                                     '-pix_fmt', 'yuv420p', '-crf', '16', '-g', '12', str(d / 'out/video.mp4')], stdin=subprocess.PIPE)
        film.stdin.write(im.tobytes())
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (96, 54)).astype(float)
        diff.append(None if old is None else round(float(np.abs(g - old).mean()), 2))
        old = g
        k = (300 if W >= H else 190) / W
        small.append(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 3))
    n += 1
if what == 'sheets':
    film.stdin.close()
    assert film.wait() == 0
    v = [x for x in diff if x is not None]
    json.dump(dict(fps=fps, size=[W, H], pictures=n, seconds=n / fps, same_as_before=[i for i, x in enumerate(diff) if x is not None and x < .05], cuts=[i for i, x in enumerate(diff) if x is not None and x > 25],
                   median_change=float(np.median(v)), change=diff, times=times), open(d / 'out/facts.json', 'w'))
    step = max(1, round(fps / 4))
    pick = list(range(0, n, step))
    for s in range(0, len(pick), 24):
        tiles = []
        for i in pick[s:s + 24]:
            t = small[i].copy()
            cv2.putText(t, str(i), (5, 22), 0, .7, (0, 0, 0), 4)
            cv2.putText(t, str(i), (5, 22), 0, .7, (255, 255, 255), 2)
            tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
        cv2.imwrite(str(d / f'out/sheet-{s // 24:02d}.jpg'), np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)]))
    print(d.name, fps, W, H, n, round(n / fps, 1), 's')
