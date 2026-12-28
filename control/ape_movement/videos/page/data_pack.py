"""Clips of data_clips.py gathered for the page under short names: OUT/clips.json (every clip with its small picture) and p01.mp4, p01j.mp4 (with joints), z1.mp4, w001.mp4.

    .venv-pose/bin/python control/ape_movement/videos/page/data_pack.py OUT PAINTED_DIR ZOO_DIR WILD_DIR
"""
import base64
import json
import re
import shutil
import sys
from pathlib import Path

out, *dirs = map(Path, sys.argv[1:])
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
rows = []
for d, name in zip(dirs, ('p{:02}', 'z{}', 'w{:03}')):
    R = sorted(json.loads((d / 'clips.json').read_text()), key=lambda r: (r.get('move') or r['place'], [int(q) for q in re.findall(r'\d+', r['id'])]))
    for i, r in enumerate(R, 1):
        r['file'] = name.format(i)
        for a, b in (('', ''), ('-joints', 'j'))[:2 if r['source'] == 'painted' else 1]:
            shutil.copy(d / f'{r["id"]}{a}.mp4', out / f'{r["file"]}{b}.mp4')
        r['thumb'] = base64.b64encode((d / f'{r["id"]}.jpg').read_bytes()).decode()
        rows.append(r)
(out / 'clips.json').write_text('[' + ',\n'.join(json.dumps(r) for r in rows) + ']')
S = [f.stat().st_size / 1e6 for f in out.glob('*.mp4')]
print(len(rows), 'clips', len(S), 'videos', round(sum(S)), 'MB, largest', round(max(S), 1))
