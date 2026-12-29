"""MBW-Zoo's ape (Dabhi et al. 2022, zenodo 7058567, data/Chimpanzee only, CC BY 4.0) into plain arrays and one look: the same animal filmed by two moving phones, 204 frames each, 16 joints, few of them marked by hand.

Run by mbw.sh inside its jail; reads in/, writes out/. The marks come as pickles: only number arrays are let through.
"""
import io
import pickle
from pathlib import Path

import cv2
import numpy as np

SRC = Path('in/data/Chimpanzee')


class Numbers(pickle.Unpickler):
    def find_class(self, module, name):
        from numpy.core import multiarray
        ok = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype, ('numpy.core.multiarray', '_reconstruct'): multiarray._reconstruct, ('numpy.core.multiarray', 'scalar'): multiarray.scalar}
        if (module, name) not in ok:
            raise pickle.UnpicklingError(f'{module}.{name} not allowed')
        return ok[module, name]


def main():
    out, tiles = {}, []
    for c in (1, 2):
        d = Numbers(io.BytesIO((SRC / f'annot/CAM_{c}.pkl').read_bytes())).load()
        print(c, type(d), len(d))
        for k in d[0]:  # one entry per frame; a missing one becomes not-a-number
            shape = next((np.shape(f[k]) for f in d if f.get(k) is not None and np.size(f[k])), ())
            v = np.stack([np.asarray(f[k], float) if f.get(k) is not None and np.shape(f[k]) == shape else np.full(shape, np.nan) for f in d])
            print(c, k, v.shape)
            if k in ('W_GT', 'BBox', 'S_MV_Iter_6', 'W_MV_Iter_6', 'W_Predictions', 'W_Inliers'):
                out[f'cam{c}_{k}'] = v.astype(np.float64)
    np.savez_compressed('out/mbw.npz', **out)
    for c in (1, 2):
        g = out[f'cam{c}_W_GT']
        print('hand marks, camera', c, {int(t): int(np.isfinite(g[t]).all(-1).sum()) for t in range(len(g)) if np.isfinite(g[t]).any() and np.abs(np.nan_to_num(g[t])).sum() > 0})
    g = [out[f'cam{c}_W_GT'] for c in (1, 2)]
    marked, sift, K = [t for t in range(204) if np.isfinite(g[0][t]).all()], cv2.SIFT_create(6000), {}
    pic = lambda c, t: cv2.imread(str(SRC / f'images/CAM_{c}/{t:04d}.jpg'))
    turns = {}
    for t in marked:  # angle between the cameras from the background, for several focal lengths, and from the authors' own 3D
        A, B = pic(1, t), pic(2, t)
        (ka, da), (kb, db) = sift.detectAndCompute(cv2.cvtColor(A, 6), None), sift.detectAndCompute(cv2.cvtColor(B, 6), None)
        m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < .75 * y.distance]
        pa, pb = np.float64([ka[x.queryIdx].pt for x in m]), np.float64([kb[x.trainIdx].pt for x in m])
        row = []
        for f in (1500, 2500, 4000):
            M = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.]])
            E, keep = cv2.findEssentialMat(pa, pb, M, cv2.RANSAC, .999, 1.5)
            n, R, T, _ = cv2.recoverPose(E[:3], pa, pb, M, mask=keep.copy())
            row.append((int(keep.sum()), n, round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 1)))
        turns[t] = row
        X, Y = (out[f'cam{c}_S_MV_Iter_6'][t] for c in (1, 2))
        X, Y = X - X.mean(0), Y - Y.mean(0)
        U, _, V = np.linalg.svd(X.T @ Y)
        Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
        print(t, 'matches', len(m), '(inliers, in front, angle) for focal 1500 2500 4000:', row, '| authors 3D angle', round(float(np.degrees(np.arccos(np.clip((np.trace(Q) - 1) / 2, -1, 1)))), 1),
              'rest %', round(float(100 * np.linalg.norm(X @ Q - Y) / np.linalg.norm(Y)), 1))
    for t in marked[1:9:2]:
        col = []
        for c in (1, 2):
            im, q = pic(c, t), g[c - 1][t]
            m, r = (q.min(0) + q.max(0)) / 2, .65 * (q.max(0) - q.min(0)).max()
            W = np.array([[480 / r / 2, 0, 240 - m[0] * 240 / r], [0, 240 / r, 240 - m[1] * 240 / r]])
            im = cv2.warpAffine(im, W, (480, 480))
            for j, p in enumerate(q @ W[:, :2].T + W[:, 2]):
                cv2.circle(im, tuple(int(v) for v in p), 4, (0, 255, 255), -1)
                cv2.putText(im, str(j), (int(p[0]) + 5, int(p[1]) - 4), 0, .5, (80, 255, 80), 1, cv2.LINE_AA)
            col.append(im)
        tiles.append(np.concatenate(col))
    cv2.imwrite('out/marks.jpg', np.concatenate(tiles, 1))


if __name__ == '__main__':
    main()
