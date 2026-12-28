"""How far a repainted ape moved away from the exact 3D joints it was painted over.

    .venv-pose/bin/python control/ape_movement/videos/drift.py --scenes DIR --clips chimp-render.mp4 chimp-full.mp4 ... --out DIR

DIR/BODY/truth.npz comes from ape_scene.py; a clip is called BODY-something. Two views of the same question:
outline: SAM 2.1's mask of the ape against the exact one (overlap, and how far the outline moved);
joints: the animal and human pose models on the clip against the exact joints. BODY-render is the unpainted ape, so its error is
the pose model's own; only the part above it can be the painter's. Distances are in % of the ape's body length (shoulder to hip).
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # read when torch loads
import cv2  # noqa: E402
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'wbc/agility'))
import ape_track as tr  # noqa: E402

SAME = {  # exact joint -> (animal model's name, human model's name)
    **{f'{s}_{j}': (v and f'{s}_{v}', h and f'{s}_{h}') for s in 'lr' for j, v, h in (
        ('elbow', 'elbow', 'elbow'), ('wrist', None, 'wrist'), ('hand', 'front_paw', None), ('hip', 'hip', 'hip'), ('knee', 'knee', 'knee'),
        ('ankle', None, 'ankle'), ('toe', 'back_paw', None), ('shoulder', 'shoulder', 'shoulder'))}}


def edge(m):
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def outline(a, b):
    """Symmetric mean and 95th-percentile distance between two outlines, pixels."""
    da, db = [cv2.distanceTransform((~edge(x)).astype(np.uint8), cv2.DIST_L2, 5) for x in (a, b)]
    d = np.concatenate([da[edge(b)], db[edge(a)]])
    return d.mean(), np.percentile(d, 95)


def main():
    from rtmlib import RTMPose, ViTPose
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--scenes', type=Path, required=True)
    ap.add_argument('--clips', nargs='+', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = 'mps' if tr.torch.backends.mps.is_available() else 'cpu'
    rtm, vit = RTMPose(tr.RTM, model_input_size=(288, 384)), ViTPose(tr.VIT, model_input_size=(192, 256))
    for clip in a.clips:
        t = np.load(a.scenes / clip.stem.split('-')[0] / 'truth.npz')
        J, px, vis, mask = list(t['joints']), t['px'], t['visible'], t['mask']
        frames = [f for f in imageio.get_reader(clip)]
        n = min(len(frames), len(mask))
        body = np.linalg.norm(px[:n, J.index('l_shoulder')] - px[:n, J.index('l_hip')], axis=1).mean()
        got = tr.sam_track(frames, 0, tr.mask_box(mask[0], 0), device)
        iou, off = [], []
        err = {k: {j: [] for j in SAME} for k in ('animal', 'human')}
        w = imageio.get_writer(a.out / f'{clip.stem}-check.mp4', fps=int(t['fps']), quality=8, macro_block_size=8)
        for i in range(n):
            g = got[i] if got[i] is not None else np.zeros_like(mask[i])
            iou.append((g & mask[i]).sum() / max((g | mask[i]).sum(), 1))
            off.append(outline(g, mask[i]) if g.sum() > 50 else (np.nan, np.nan))
            bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            box = tr.mask_box(mask[i])
            for name, model, names, col in (('animal', vit, tr.APT17, 0), ('human', rtm, tr.HALPE26, 1)):
                k, s = model(bgr, [box.tolist()])
                for j, m in SAME.items():
                    if m[col]:
                        q = names.index(m[col])
                        err[name][j].append(np.linalg.norm(k[0][q] - px[i, J.index(j)]) if vis[i, J.index(j)] else np.nan)
            img = np.ascontiguousarray(frames[i].copy())
            cv2.drawContours(img, cv2.findContours(mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 230, 0), 2)
            for s, c in (('l', (255, 140, 0)), ('r', (0, 150, 255))):
                for p, q in (('shoulder', 'elbow'), ('elbow', 'wrist'), ('wrist', 'hand'), ('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'toe')):
                    cv2.line(img, *[tuple(map(int, px[i, J.index(f'{s}_{x}')])) for x in (p, q)], c, 2, cv2.LINE_AA)
            w.append_data(img)
        w.close()
        off = np.array(off) / body * 100
        rec = dict(clip=clip.stem, frames=n, body_px=round(float(body), 1), overlap=round(float(np.mean(iou)), 3), worst_overlap=round(float(np.min(iou)), 3),
                   outline_mean_pct=round(float(np.nanmean(off[:, 0])), 1), outline_p95_pct=round(float(np.nanmean(off[:, 1])), 1))
        for name in err:
            rec[name] = {j: round(float(np.nanmedian(v) / body * 100), 1) for j, v in err[name].items() if v and not np.all(np.isnan(v))}
            rec[name + '_all_median_pct'] = round(float(np.nanmedian(np.concatenate(list(err[name].values()))) / body * 100), 1)
        (a.out / f'{clip.stem}.json').write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
