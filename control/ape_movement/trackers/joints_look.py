"""Do the 3D joints fit the ape in the video? Pictures and raw numbers to judge by, for the joints read by read_video.py.

    .venv-pose/bin/python control/ape_movement/training_data/joints_look.py JOINTS.npz CLIP_DIR OUT_DIR --fps 60 [--only NAME ...]

NAME.mp4: left the video with the 3D joints fitted to the 2D predictions each frame, right the 3D skeleton from the camera's side and turned 90 degrees, both side panels at one scale per clip, nothing smoothed. all.mp4: the clips one after another, below 30 MB.
NAME.jpg: 12 evenly spaced frames cut around the ape with the reader's own 2D predictions. report.json and the printed table: the numbers. The joints are measured from the hips, so the 3D side does not know the height above the ground: the lowest joint is set on it.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np

from reader_look import BONES, COL, R, sticks

W, H, SIDE, TOP, MB = 1280, 720, 480, 64, 30  # the video, the 3D column beside it, the title, the largest combined file
TRUNK, INK, PAPER, EARTH = (250, 200, 0), (30, 30, 30), (112, 116, 122), (84, 80, 74)
COLOURS = [COL[n[0]] if n[1] == '_' else TRUNK for n in R.NAMES]
SHOWN = [('left limbs', COL['l']), ('right limbs', COL['r']), ('trunk, head', TRUNK)]


def text(im, s, x, y, size=.8, c=(255, 255, 255)):
    cv2.putText(im, s, (x, y), 0, size, c, 2, cv2.LINE_AA)
    return x + cv2.getTextSize(s, 0, size, 2)[0][0]


def body(im, q, w=4):
    """Bones and joints with a dark rim, so they stand out on fur and on grass."""
    at = np.round(np.nan_to_num(q, nan=-9999)).astype(int).tolist()
    for i, p in BONES:
        if np.isfinite(q[[i, p]]).all():
            cv2.line(im, at[i], at[p], INK, w + 3, cv2.LINE_AA)
    sticks(im, q, w=w)
    for a, c in zip(at, COLOURS):
        cv2.circle(im, a, w + 2, INK, -1, cv2.LINE_AA)
        cv2.circle(im, a, w, c, -1, cv2.LINE_AA)
    return im


def skeleton(X, h):
    """Both views of the 3D joints, frame by frame: (label, places in a SIDE x h tile), the ground's height in it."""
    ground, tall = h - 44, np.ptp(X[..., 1], 1).max()
    flat = [X[..., 0], -X[..., 2]]
    z = min((ground - 66) / tall, *[(SIDE - 50) / np.ptp(a) for a in flat])
    up = ground - (X[..., 1] - X[..., 1].min(1, keepdims=True)) * z
    return [(s, np.stack([SIDE / 2 + (a - (a.max() + a.min()) / 2) * z, up], -1)) for s, a in zip(("3D, camera's side", '3D, turned 90 degrees'), flat)], ground


def project(uv, X):
    """Orthographic camera with one scale and a translation fitted to the reader's 2D joints per frame."""
    A = X[..., :2] * [1, -1]
    A -= A.mean(1, keepdims=True)
    centre = uv.mean(1, keepdims=True)
    s = (A * (uv - centre)).sum((1, 2)) / (A * A).sum((1, 2))
    return A * s[:, None, None] + centre


def numbers(uv, X, w, h):
    bones = np.stack([np.linalg.norm(X[:, a] - X[:, b], axis=-1) for a, b in BONES], -1)
    size = np.ptp(uv, axis=1).max(-1)
    off = np.median(np.linalg.norm(project(uv, X) - uv, axis=-1) / size[:, None], 1) * 100
    wander = bones.std(0) / bones.mean(0) * 100
    out = dict(frames=len(uv), off_2d=np.median(off), bones=np.median(wander), worst_bone=wander.max(), worst_bone_is=R.NAMES[BONES[wander.argmax()][0]])
    for k, a, ape in (('2d', uv, np.median(size)), ('3d', X, np.median(np.ptp(X, axis=1).max(-1)))):
        d = np.linalg.norm(np.diff(a, axis=0), axis=-1) / ape * 100
        t, j = np.unravel_index(d.argmax(), d.shape)
        out |= {f'jump_{k}': d.max(), f'jump_{k}_is': f'{R.NAMES[j]}, frame {t + 2}'}
    out['outside'] = ((uv < 0) | (uv >= (w, h))).any(-1).mean() * 100
    return {k: round(float(v), 1) if isinstance(v, np.floating) else v for k, v in out.items()}


def plain(name):
    return re.sub(r'-\d+fps.*|-[a-z]$', '', name).replace('getup', 'get up from the').replace('-', ' ').replace('_', ' ').capitalize()


def writer(path, fps):
    return imageio.get_writer(path, fps=fps, codec='libx264', pixelformat='yuv420p', macro_block_size=8, output_params=['-crf', '20', '-movflags', '+faststart'])


def clip(name, video, uv, X, out, fps):
    F = imageio.get_reader(video)
    w, h = F.get_meta_data()['size']
    z = min(W / w, H / h)
    dx, dy = (W - w * z) / 2, (H - h * z) / 2
    M = np.array([[z, 0, dx], [0, z, dy]])
    title, (views, ground), n = plain(name), skeleton(X, H // 2), 0
    projected = project(uv, X)
    show = np.linspace(0, len(uv) - 1, 12).round().astype(int).tolist()
    a, b = 744, 558  # a tile of the sheet; one cut size for all, moved into the picture where it can be
    g = a / min(max(np.ptp(uv[..., 0], 1).max(), np.ptp(uv[..., 1], 1).max() * a / b) * 1.25, w)
    tiles = []
    with writer(out / f'{name}.mp4', fps) as v:
        for t, im in enumerate(F):
            if t < len(uv):
                page = np.zeros((TOP + H, W + SIDE, 3), np.uint8)
                page[:TOP] = INK
                x = text(page, title + " (3D projection)", 20, 44, 1.2)
                for s, c in SHOWN:
                    cv2.circle(page, (x + 50, 34), 11, c, -1, cv2.LINE_AA)
                    x = text(page, s, x + 70, 43)
                text(page, f'{t + 1}/{len(uv)}', W + SIDE - 150, 43)
                page[TOP:, :W] = body(cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR), projected[t] * z + (dx, dy))
                for k, (s, q) in enumerate(views):
                    tile = np.full((H // 2, SIDE, 3), PAPER, np.uint8)
                    tile[ground:] = EARTH
                    text(body(tile, q[t]), s, 14, 32)
                    tile[:2] = tile[:, :2] = INK
                    page[TOP + k * H // 2:TOP + (k + 1) * H // 2, W:] = tile
                v.append_data(page)
                if t in show:
                    c = (uv[t].min(0) + uv[t].max(0)) / 2
                    x, y = [np.clip(m, d / g / 2, e - d / g / 2) if d / g <= e else e / 2 for m, d, e in zip(c, (a, b), (w, h))]
                    cut = np.array([[g, 0, a / 2 - x * g], [0, g, b / 2 - y * g]])
                    tile = body(cv2.warpAffine(im, cut, (a, b), flags=cv2.INTER_AREA if g < 1 else cv2.INTER_CUBIC), uv[t] * g + cut[:, 2], 3)
                    tile[:, -3:] = tile[-3:] = 255
                    tile[:40, :72] = INK
                    text(tile, str(t + 1), 10, 30)
                    tiles.append(tile)
            n = t + 1
    tiles += [np.zeros((b, a, 3), np.uint8)] * (12 - len(tiles))
    head = np.full((TOP, 3 * a, 3), INK, np.uint8)
    x = text(head, title + " (2D)", 20, 44, 1.2)
    for s, c in SHOWN:
        cv2.circle(head, (x + 50, 34), 11, c, -1, cv2.LINE_AA)
        x = text(head, s, x + 70, 43)
    imageio.imwrite(out / f'{name}.jpg', np.concatenate([head] + [np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6, 9)]), quality=90)
    return dict(video_frames=n, **numbers(uv, X, w, h))


def together(files, out, seconds):
    """One file: constant quality, capped so that it stays below MB."""
    (out / 'all.txt').write_text(''.join(f"file '{f.resolve()}'\n" for f in files))
    cap = int(MB * .85 * 8000 / seconds)  # kbit/s
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(out / 'all.txt'), '-c:v', 'libx264', '-crf', '23', '-maxrate', f'{cap}k', '-bufsize', f'{cap}k',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'all.mp4')], check=True)
    (out / 'all.txt').unlink()
    return (out / 'all.mp4').stat().st_size / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('joints', type=Path)
    ap.add_argument('clips', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--fps', type=float, default=60)
    ap.add_argument('--only', nargs='+')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.joints)
    assert list(z['names']) == R.NAMES, 'other joints or another order than reader.py'
    names, report = a.only or [k[:-3] for k in z.files if k.endswith('_uv')], {}
    print('Bone variation = SD / mean length (%), outside = % of joints, offsets and jumps = % of joint span')
    print('clip'.ljust(26), 'frames  3D-own 2D  bones vary  worst bone         jump in picture          jump in 3D               outside')
    for n in names:
        r = report[n] = clip(n, a.clips / f'{n}.mp4', z[f'{n}_uv'], z[f'{n}_xyz'], a.out, a.fps)
        print(n.ljust(26), f"{r['frames']:6}{r['off_2d']:11}{r['bones']:12}  {r['worst_bone']:5} {r['worst_bone_is']:12} {r['jump_2d']:5} {r['jump_2d_is']:23} {r['jump_3d']:5} {r['jump_3d_is']:23} {r['outside']:5}",
              '' if r['frames'] == r['video_frames'] else f"  THE VIDEO HAS {r['video_frames']} FRAMES", flush=True)
    (a.out / 'report.json').write_text(json.dumps(report, indent=1))
    mb = together([a.out / f'{n}.mp4' for n in names], a.out, sum(r['frames'] for r in report.values()) / a.fps)
    print(f'all.mp4 {mb:.1f} MB', '' if mb < MB else f'ABOVE {MB} MB')


if __name__ == '__main__':
    main()
