"""Side-by-side review videos: the generated ape clip (left) and APE0 replaying its retargeted joints (right).

The left side is the tracking overlay (ape_track.py's <clip>-overlay.mp4, joints drawn) when --clips holds one,
else the plain clip.

Both play at real time (the ape clip at 24 fps is resampled to the 30 fps render). The APE0 side is a kinematic
replay of ape_retarget.py's reference, rendered by render_moves.py from a side view, not physics.

    .venv/bin/python control/wbc/agility/ape_compare.py --clips DIR --render DIR --out DIR
"""
import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--clips', type=Path, required=True)
    ap.add_argument('--render', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for r in sorted(a.render.glob('*.mp4')):
        clip = a.clips / f'{r.stem}-overlay.mp4'
        clip = clip if clip.exists() else a.clips / r.name
        if not clip.exists():
            continue
        ape = [f for f in imageio.get_reader(clip)]
        bot = [f for f in imageio.get_reader(r)]
        w = imageio.get_writer(a.out / r.name, fps=30, codec='libx264', quality=6, macro_block_size=8)
        for i, f in enumerate(bot):
            g = ape[min(int(i * 24 / 30), len(ape) - 1)]
            w.append_data(np.concatenate([cv2.resize(g, (640, 360)), cv2.resize(f, (640, 360))], 1))
        w.close()
        print(r.name, len(bot), 'frames', flush=True)


if __name__ == '__main__':
    main()
