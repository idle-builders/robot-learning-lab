"""Every clip of the ape data as a small video for the owner's approval page (data_clips.html), with its joints drawn. One folder of mp4, jpg and clips.json per source.

    locked.sh videos/page/data_clips.py deepwild DIR      out/page/: the whole clip; it stands still for a second at every picture people marked
    locked.sh videos/page/data_clips.py chimpact DIR      the same for the zoo sample, a quarter of a second at every marked picture
    .venv-pose/bin/python control/ape_movement/videos/page/data_clips.py painted OUT PAINTED_CLIPS_DIR      NAME.mp4 clean and NAME-joints.mp4, only the pictures we use
"""
import csv
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

LEFT, RIGHT, MID = (255, 150, 40), (60, 70, 255), (255, 255, 255)  # blue, green, red, as cv2 wants them
LIMBS = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('hip', 'knee'), ('knee', 'ankle')]
OURS = [(f'{s}_{a}', f'{s}_{b}') for s in 'lr' for a, b in LIMBS + [('wrist', 'hand'), ('ankle', 'toe')]] + [(f'{s}_{a}', 'neck') for s in 'lr' for a in ('shoulder', 'hip')] + [('head', 'neck')]
WILD = [(f'{s}_{a}', f'{s}_{b}') for s in ('left', 'right') for a, b in LIMBS + [('eye', 'ear')]] + [(f'{s}_{a}', 'lower_neck') for s in ('left', 'right') for a in ('shoulder', 'hip')] + [('nose', 'left_eye'), ('nose', 'right_eye')]
ZOO = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 10), (10, 11), (11, 12), (5, 13), (13, 14), (14, 15)]


def side(n):
    return LEFT if re.match(r'(l_|left)', n) else RIGHT if re.match(r'(r_|right)', n) else MID


def draw(im, P, names, bones, k):
    r = max(1, round(k * 2))
    ok = {n: tuple(int(round(v * 16)) for v in p) for n, p in zip(names, P) if np.isfinite(p).all()}
    for w, c in ((r + 2, lambda n: (0, 0, 0)), (r, side)):
        for a, b in bones:
            if a in ok and b in ok:
                cv2.line(im, ok[a], ok[b], c(a if side(a) != MID else b), w, cv2.LINE_AA, 4)
    for n, p in ok.items():
        cv2.circle(im, p, (r + 3) * 16, (0, 0, 0), -1, cv2.LINE_AA, 4)
        cv2.circle(im, p, (r + 1) * 16, side(n), -1, cv2.LINE_AA, 4)
    return im


class Film:
    def __init__(self, path, w, h, fps, rate):
        self.w, self.h = w, h
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', f'{fps:.5f}', '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                   '-preset', 'medium', *rate, '-movflags', '+faststart', '-g', '48', str(path)], stdin=subprocess.PIPE)

    def add(self, im, times=1):
        for _ in range(times):
            self.p.stdin.write(im.tobytes())

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0


def marked(job):
    """One real clip: plain, standing still with the marks at every marked picture."""
    name, video, marks, names, bones, hold, out, info = job
    cap = cv2.VideoCapture(video)
    fps, W0, H0 = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    k = 640 / W0
    w, h = 640, round(H0 * k / 2) * 2
    film, n, thumb, at = Film(out / f'{name}.mp4', w, h, fps, ['-crf', '30', '-maxrate', '260k', '-bufsize', '1040k']), 0, None, []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        film.add(im)
        if n in marks:
            for P in marks[n]:
                draw(im, P * [w / W0, h / H0], names, bones, .8)
            at.append(n)
            film.add(im, max(1, round(hold * fps)))
            thumb = im if thumb is None else thumb
        n += 1
    film.close()
    cv2.imwrite(str(out / f'{name}.jpg'), cv2.resize(thumb if thumb is not None else im, (320, round(320 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 72])
    gap = float(np.median(np.diff(at)) / fps) if len(at) > 1 else None
    print(name, n, len(at), flush=True)
    return dict(id=name, pictures=n, fps=round(fps, 2), seconds=round(n / fps, 1), marked=len(at), gap=gap and round(gap, 2), size=[W0, H0], apes=max(map(len, marks.values()), default=0), **info)


def deepwild(out):
    D, jobs = Path('deepwild'), []
    vid = {re.sub(r'\W', '', p.stem).lower(): p for p in D.glob('*.mp4')}
    for f in sorted(D.glob('*__CollectedData*.csv')):
        c = f.name.split('__')[0]
        v = vid.get(re.sub(r'\W', '', c).lower())
        if v is None:
            continue
        R = list(csv.reader(open(f)))
        h = {r[0]: r for r in R[:4]}
        J, marks = list(dict.fromkeys(b for b, k in zip(h['bodyparts'], h['coords']) if k == 'x')), {}
        for r in R[4:]:
            g = re.search(r'(\d+)\.png', ' '.join(r[:4]))
            if not g:
                continue
            ape = defaultdict(lambda: np.full((len(J), 2), np.nan))
            for i in range(1, len(r)):
                if h['coords'][i] in ('x', 'y') and r[i]:
                    try:
                        ape[h['individuals'][i]][J.index(h['bodyparts'][i]), 'xy'.index(h['coords'][i])] = float(r[i])
                    except ValueError:
                        pass
            if ape:
                marks[int(g.group(1))] = list(ape.values())
        place = re.match(r'[A-Za-z]+', c)[0].lower()
        jobs.append((c.lower(), str(v), marks, J, WILD, 1, out, dict(source='wild', place=place, ape='bonobo' if place == 'wamba' else 'chimpanzee')))
    return jobs


def chimpact(out):
    z, jobs = zipfile.ZipFile('dl/sample.zip'), []
    for i, n in enumerate(sorted(n for n in z.namelist() if n.endswith('.json'))):
        d = json.loads(z.read(n))
        J = d['categories'][0]['keypoints']
        v = f'tmp/{i}.mp4'
        Path(v).write_bytes(z.read(n[:-5] + '.mp4'))
        I = {q['id']: int(q['file_name'].split('/')[-1][:-4]) for q in d['images']}
        step, marks = max(I[d['images'][1]['id']], 1), defaultdict(list)
        for a in d['annotations']:
            k = np.array(a['keypoints'], float).reshape(-1, 3)
            marks[I[a['image_id']] // step * 10].append(np.where(k[:, 2:] > 0, k[:, :2], np.nan))
        jobs.append((f'zoo{i + 1}', v, dict(marks), J, [(J[a], J[b]) for a, b in ZOO], .25, out, dict(source='zoo', place='Leipzig zoo', ape='chimpanzee')))
    return jobs


def painted(job):
    d, r, repaint, out = job
    z, cap = np.load(repaint / d / f'painted/{r["clip"]}.npz'), cv2.VideoCapture(str(repaint / d / f'painted/{r["clip"]}.mp4'))
    first, name, J = r.get('first_frame', 8), f'{d}-{r["clip"]}'.replace('_', '-'), [str(j) for j in z['joints']]
    films, t, n = [Film(out / f'{name}{e}.mp4', 960, 544, 24, ['-crf', '25']) for e in ('', '-joints')], 0, 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if t >= first:
            im = cv2.resize(im, (960, 544), interpolation=cv2.INTER_AREA)
            films[0].add(im)
            draw(im, z['px'][t].astype(float), J, OURS, 1)
            films[1].add(im)
            if n == 0:
                cv2.imwrite(str(out / f'{name}.jpg'), cv2.resize(im, (320, 181)), [cv2.IMWRITE_JPEG_QUALITY, 72])
            n += 1
        t += 1
    [f.close() for f in films]
    assert t == len(z['px'])
    print(name, n, flush=True)
    ape = re.search('chimp|bonobo|gorilla', r['clip'])[0]
    return dict(id=name, source='painted', move=r.get('move', 'knuckle_walk'), view=r['view'], ape=dict(chimp='chimpanzee').get(ape, ape), pictures=n, fps=24, seconds=round(n / 24, 1), marked=n, gap=round(1 / 24, 3), size=[1920, 1088], apes=1,
                outside=int(((z['px'][first:] < 0) | (z['px'][first:] > [960, 544])).any(-1).any(1).sum()))


def main():
    what, where, *more = sys.argv[1:]
    if what == 'painted':
        out, repaint = Path(where), Path(more[0])
        run, jobs = painted, [(d, r, repaint, out) for d in ('set', 'set2', 'set3', 'set4', 'set5') for r in json.loads((Path(__file__).resolve().parents[1] / f'sets/{d}/check.json').read_text()) if r['keep']]
    else:
        os.chdir(where)
        out = Path('out/page')
        run, jobs = marked, dict(deepwild=deepwild, chimpact=chimpact)[what](out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(4) as p:
        rows = p.map(run, jobs, chunksize=1)
    (out / 'clips.json').write_text(json.dumps(rows, indent=0))
    print(len(rows), 'clips', round(sum(f.stat().st_size for f in out.glob('*')) / 1e6), 'MB')


if __name__ == '__main__':
    main()
