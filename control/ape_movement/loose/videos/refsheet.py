import cv2,numpy as np,json
from pathlib import Path
d=Path('.cache/work/worldmodel/repaint/set3');r=[]
for p in json.load(open(d/'plan.json')):
    V=np.load(next((d/'ref'/p['clip']).glob('*/natural.npy')));im=cv2.resize(V[0],(400,227));cv2.putText(im,p['clip']+' '+p['move'],(5,18),0,.5,(255,255,0),1);r.append(im)
cv2.imwrite(str(d/'refs.png'),np.concatenate([np.concatenate(r[i:i+5],1) for i in range(0,30,5)])[...,::-1])
