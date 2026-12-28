import sys,json;sys.path.insert(0,'control/wbc/worldmodel')
import variety as v,imageio.v3 as iio,numpy as np
from pathlib import Path
d=Path('.cache/work/worldmodel/repaint/set3');P={p['clip']:p for p in json.load(open(d/'plan-all.json'))};S=[]
for c in('n02_bonobo','n15_gorilla','n13_gorilla','n22_chimp','n24_gorilla','n19_gorilla'):
    Q=json.load(open(d/f'pick/{c}.json'));q=Q[1 if c[:3] in('n15','n22') else 0];im=iio.imread(d/f'looks/{q["clip"]}.mp4')[q['frame']];im=im[:,::-1] if q['mirror'] else im
    im2,b=v.roomy(im,q['box'],v.ROOM[P[c]['move']]);S.append(im2[::3,::3]);iio.imwrite(d/f'test/t_{c}_small.png',im2)
iio.imwrite(d/'test/s.png',np.concatenate([np.concatenate(S[i:i+3],1) for i in(0,3)]))
