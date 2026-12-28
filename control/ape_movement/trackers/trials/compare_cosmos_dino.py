# cosmos against dino on the same samples, forest and zoo apes; seeds averaged as errors; bootstrap over clips
import sys, json, re, numpy as np
from pathlib import Path
rep = json.load(open(Path(sys.argv[1]) / 'report.json')); S = rep['score']; print('gpu', rep['gpu'], 'seen in', rep.get('see_s'), 's; runs', {k: v['s'] for k, v in rep['runs'].items()})
runs = [k for k in S if re.search(r'_\d$', k)]
for k in runs:
    print(k, {g: {p: round(v, 1) for p, v in S[k][g].items() if isinstance(v, (int, float))} for g in ('forest', 'zoo', 'new_moves', 'new_clips')})
E = {k: np.array([np.nan if r[2] is None else r[2] for r in S[k]['per_ape']]) for k in runs}
clip, src = (np.array([r[i] for r in S[runs[0]]['per_ape']]) for i in (0, 1))
rnd = np.random.default_rng(0); f = src == 0; C = sorted(set(clip[f])); idx = {c: np.flatnonzero(f & (clip == c)) for c in C}
for use in ('both', 'real'):
    X, Y = ([E[k] for k in runs if k.startswith(f'{e}_{use}')] for e in ('cosmos', 'dino'))
    if not X or not Y: continue
    m = lambda V, i: np.mean([np.nanmedian(v[i]) for v in V])
    d = []
    for _ in range(4000):
        i = np.concatenate([idx[c] for c in rnd.choice(C, len(C))]); d.append(m(X, i) / m(Y, i) - 1)
    print(use, 'seeds', len(X), len(Y), 'forest cosmos', round(m(X, f), 2), 'dino', round(m(Y, f), 2), 'change % (2.5/50/97.5)', (np.percentile(d, [2.5, 50, 97.5]) * 100).round(1), 'clips better', sum(m(X, idx[c]) < m(Y, idx[c]) for c in C), 'of', len(C))
    P = lambda e: np.mean([[r['error'] for r in S[k]['painted']] for k in runs if k.startswith(f'{e}_{use}')], 0)
    a, b = P('cosmos'), P('dino'); print('  painted 3D per clip', [(r['move'], round(x), round(y)) for r, x, y in zip(S[runs[0]]['painted'], a, b)], 'better in', (a < b).sum(), 'of', len(a))
