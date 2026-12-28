#!/bin/zsh
R=.cache/work/worldmodel/repaint
A=(--source $PWD/$(ls $R/apes/b50cab27*) --action loopWalk --body $PWD/$(ls $R/apes/9fd4896d*) --bones chimp --distance 2.7 --stand-in --bare)
bash control/ape_movement/videos/ape_scene.sh "$R/plain" "${A[@]}"
bash control/ape_movement/videos/ape_scene.sh "$R/plain" "${A[@]}" --photo
.venv/bin/python - <<'P'
import numpy as np
from PIL import Image
R='.cache/work/worldmodel/repaint/'
p=np.load(R+'plain/photo.npy');z=np.load(R+'plain/truth.npz')
rows=[]
for r in ((4,12),(20,28)):
    c=[]
    for i in r:
        f=p[i].copy()
        for x,y in z['px'][i].round().astype(int):
            if 3<x<829 and 3<y<477: f[y-3:y+4,x-3:x+4]=(255,0,0)
        c.append(f)
    rows.append(np.concatenate(c,1))
Image.fromarray(np.concatenate(rows)).save(R+'plain.png')
P
