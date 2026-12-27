"""The reader's answers to look at: videos of the held-back painted clips and a sheet of held-back real apes.

    .venv-pose/bin/python control/wbc/worldmodel/reader_look.py DATA_DIR ANSWERS.npz RUN OUT_DIR      RUN is e.g. both_0

painted.mp4: the clip with the joints read from it, and the same 3D pose from the camera and from the ape's side, solid = read, pale = true. real.jpg: marks white, answers coloured.
"""
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

import reader as R

COL = dict(l=(60, 140, 255), r=(255, 70, 50))
BONES = [(i, p) for i, p in enumerate(R.PARENT) if p >= 0]


def sticks(im, q, pale=False, white=False, w=3):
    for i, p in BONES:
        if np.isfinite(q[[i, p]]).all():
            n = R.NAMES[i]
            c = np.array((255, 255, 255) if white else COL[n[0]] if n[1] == '_' else (250, 200, 0), float)
            c = c * .35 + 235 * .65 if pale else c
            cv2.line(im, *[tuple(int(round(v)) for v in q[k]) for k in (i, p)], tuple(map(float, c)), w, cv2.LINE_AA)
    return im


def main():
    data, ans, run, out = Path(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    D = R.Data(data, 1, None)
    P, S, n = D.painted, 360, 0
    with imageio.get_writer(out / 'painted.mp4', fps=24, codec='libx264', quality=7, macro_block_size=8) as w:
        for k, c in enumerate(np.flatnonzero(P['test'])):
            X, Y, uv = ans[f'{run}_painted_xyz'][k], P['xyz'][c], ans[f'{run}_painted_uv'][k]
            z = .45 * S / np.abs(Y).max()
            mid = (Y.reshape(-1, 3).max(0) + Y.reshape(-1, 3).min(0)) / 2
            for t in range(int(P['first'][c]), 97):
                im = cv2.resize(D.picture(D.p, c * 97 + t), (S, S), interpolation=cv2.INTER_AREA).copy()
                tiles = [im.copy(), sticks(im, uv[t] * S)]
                for ax, sg in ((0, 1), (2, -1)):
                    g = np.full((S, S, 3), 245, np.uint8)
                    f = lambda A: np.stack([S / 2 + sg * (A[:, ax] - mid[ax]) * z, S / 2 - (A[:, 1] - mid[1]) * z], -1)
                    tiles.append(sticks(sticks(g, f(Y[t]), pale=True, w=6), f(X[t])))
                v = np.concatenate(tiles, 1)
                v[:26] = 30
                name = f'{P["species"][c]}: {P["move"][c].replace("_", " ")}' + (' (movement never trained)' if P['move'][c] in R.NEW_MOVES else ' (new clip)')
                for x, s in ((8, name), (S + 8, 'joints read'), (2 * S + 8, '3D from the camera'), (3 * S + 8, '3D from the side')):
                    cv2.putText(v, s, (x, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
                w.append_data(v)
                n += 1
    it, rnd, rows = np.flatnonzero(D.real['test']), np.random.default_rng(3), []
    cuts = [(z, i) for z in D.real['jpg'] for i in range(len(z['clip']))]
    e = np.nanmedian(np.linalg.norm(ans[f'{run}_real_uv'] - D.real['px'][it], axis=-1) / D.real['size'][it][:, None], 1)
    order = np.argsort(e)
    for share, text in ((.1, 'good'), (.5, 'typical'), (.9, 'bad')):  # apes around these places in the ranking, not hand-picked
        near = order[int(share * len(order)) - 40:int(share * len(order)) + 40]
        r = []
        for k in rnd.choice(near, 6, replace=False):
            z, i = cuts[it[k]]
            im = cv2.resize(D.picture(z, i * 5 + 2), (300, 300)).copy()
            sticks(im, D.real['px'][it[k]] * 300, white=True, w=4)
            sticks(im, ans[f'{run}_real_uv'][k] * 300, w=2)
            r.append(cv2.putText(im, f'{text}: {e[k] * 100:.0f} %', (6, 18), 0, .5, (255, 255, 0), 1, cv2.LINE_AA))
        rows.append(np.concatenate(r, 1))
    cv2.imwrite(str(out / 'real.jpg'), np.concatenate(rows)[..., ::-1])
    print(n, 'frames')


if __name__ == '__main__':
    main()
