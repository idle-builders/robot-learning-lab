import json,subprocess,sys,numpy as np,cv2,imageio.v3 as iio
from pathlib import Path
sys.path.insert(0,'control/wbc/worldmodel'); import variety as V
O=Path('.cache/work/worldmodel/repaint/first'); P={p['clip']:p for p in json.load(open(O.parent/'set3/plan.json'))}
rows=[]
for c in ('n00_chimp','n09_bonobo','n13_gorilla','n03_chimp','n17_chimp','n16_chimp','n29_gorilla','n06_bonobo'):
    p=P[c]; room=V.ROOM.get(p['move'],.05); h=min(.62,.86/(1+room)); 
    subprocess.run([sys.executable,'control/wbc/worldmodel/plain_ape.py','--species',p['ape'],'--move',p['move'],'--out',str(O/c),'--frames','1','--format','ltx',f'--yaw={p["yaw"]}',f'--up={p["up"]}','--scene',p['scene'],'--fit','.1',str(.92-h),'.9','.92'],check=True,stdout=subprocess.DEVNULL)
    q=O/c/p['ape']; n=np.load(q/'natural.npy')[0]; d=np.load(q/'depth.npy')[0]; print(c,p['move'],n.shape,d.shape,d.min(),d.max())
    im=np.concatenate([cv2.resize(n,(480,272)),np.repeat(cv2.resize(d,(480,272))[...,None],3,2)],1); cv2.putText(im,f'{c} {p["move"]} {p["view"]}',(6,20),0,.6,(255,0,255),2); rows.append(im)
iio.imwrite(O/'inputs.png',np.concatenate([np.concatenate(rows[i:i+2],1) for i in range(0,8,2)]))
