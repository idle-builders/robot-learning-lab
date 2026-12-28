"""Guide videos for repaint.py from an ape_scene.py folder: the ape alone, and the ape with only the ground close to it.

    .venv/bin/python control/ape_movement/videos/guides.py --scene DIR --name chimp --out DATA

Grey (127) tells the painter to invent that part. The ground fades to grey away from the ape, so its hands and feet stand on
something while the forest stays free.
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--scene', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    d = np.load(a.scene / 'depth.npy')
    m = np.load(a.scene / 'truth.npz')['mask']
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / f'{a.name}_plain.npy', np.where(m, d, 127).astype(np.uint8))
    ape = np.array([np.median(x[y]) for x, y in zip(d, m)])[:, None, None]
    w = np.clip(1.5 - np.abs(d / ape - 1) / .25, 0, 1)  # full within 12 % of the ape's nearness, gone at 37 %
    np.save(a.out / f'{a.name}_ground.npy', np.where(m, d, 127 + (d.astype(float) - 127) * w).round().astype(np.uint8))


if __name__ == '__main__':
    main()
