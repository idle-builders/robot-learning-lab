"""The readers' answers to look at: a video of the held-back painted clips and a sheet of held-back real apes.

    .venv-pose/bin/python control/ape_movement/training_data/reader_look.py DATA_DIR ANSWERS.npz OUT_DIR RUN [RUN ...]      RUN is e.g. dino_both_0

painted.mp4: per run the clip with the joints read from it and the same 3D pose from the ape's side, solid = read, pale = true (every third frame, slowed down). real.jpg: one row per run, marks white, answers coloured.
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
    data, ans, out, runs = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    label = lambda run: dict(dino='picture model', cosmos='Cosmos').get(run.split('_')[0], run)
    out.mkdir(parents=True, exist_ok=True)
    D = R.Data(data)
    P, S, n = D.painted, 360, 0
    text = lambda im, s, x: cv2.putText(im, s, (x, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
    with imageio.get_writer(out / 'painted.mp4', fps=6, codec='libx264', quality=7, macro_block_size=8) as w:
        k = -1
        for c, F in D.clip():
            if not P['test'][c]:
                continue
            k += 1
            Y = P['xyz'][c]
            z = .45 * S / np.abs(Y).max()
            mid = (Y.reshape(-1, 3).max(0) + Y.reshape(-1, 3).min(0)) / 2
            f = lambda A: np.stack([S / 2 - (A[:, 2] - mid[2]) * z, S / 2 - (A[:, 1] - mid[1]) * z], -1)
            for j, t in enumerate(ans['when']):
                im = cv2.resize(F[t], (S, S), interpolation=cv2.INTER_AREA).copy()
                tiles = [im.copy()]
                for run in runs:
                    tiles.append(sticks(im.copy(), ans[f'{run}_painted_uv'][k, j] * S))
                    tiles.append(sticks(sticks(np.full((S, S, 3), 245, np.uint8), f(Y[t]), pale=True, w=6), f(ans[f'{run}_painted_xyz'][k, j])))
                v = np.concatenate(tiles, 1)
                v[:26] = 30
                text(v, f'{P["species"][c]}: {P["move"][c].replace("_", " ")}' + (' (move never trained)' if P['move'][c] in R.NEW_MOVES else ' (new clip)'), 8)
                for q, run in enumerate(runs):
                    text(v, label(run), (1 + 2 * q) * S + 8)
                    text(v, '3D from the side, pale = true', (2 + 2 * q) * S + 8)
                w.append_data(v)
                n += 1
    it, rnd = np.flatnonzero(D.real['test']), np.random.default_rng(3)
    e = np.stack([np.nanmedian(np.linalg.norm(ans[f'{run}_real_uv'] - D.real['px'][it], axis=-1) / D.real['size'][it][:, None], 1) for run in runs])
    order, pick = np.argsort(e.mean(0)), []
    for share in (.1, .5, .9):  # apes around these places in the ranking of the average error, not hand-picked
        pick += list(rnd.choice(order[int(share * len(order)) - 40:int(share * len(order)) + 40], 3, replace=False))
    want = np.zeros(len(D.real['test']), bool)
    want[it[pick]] = True
    pics = {i: cv2.resize(F[8], (300, 300)) for i, F in D.videos(want)}
    rows = []
    for q, run in enumerate(runs):
        r = []
        for k in pick:
            im = sticks(pics[it[k]].copy(), D.real['px'][it[k]] * 300, white=True, w=4)
            sticks(im, ans[f'{run}_real_uv'][k] * 300, w=2)
            im[:26] = 30
            r.append(text(im, f'{label(run)}: {e[q, k] * 100:.0f} %', 6))
        rows.append(np.concatenate(r, 1))
    cv2.imwrite(str(out / 'real.jpg'), np.concatenate(rows)[..., ::-1])
    print(n, 'frames')


if __name__ == '__main__':
    main()
