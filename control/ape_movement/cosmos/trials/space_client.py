import json,sys,time,shutil
from pathlib import Path
from gradio_client import Client,handle_file
Path('.cache').mkdir(exist_ok=True)
root=Path('.'); src=(root/'control/ape_movement/cosmos/baseline.py').read_text()
which,mv,frames=sys.argv[1],sys.argv[2],int(sys.argv[3])
ns=dict(json=json,H=480,W=832,FRAMES=frames,FPS=24); exec(src[src.index('MOVES = {'):src.index('def share(')],ns)
w=ns['prompt'](*ns['MOVES'][mv]); pic=handle_file(str(root/f'artifacts/runs/ape0-ape-clips-20261228/super-fast/data/{mv}.png'))
neg='static with no motion, slow motion, motion blur, distorted objects, extra limbs, jerky movements, unnatural transitions'
c=Client(dict(super4='hugging-apps/cosmos3-super-image2video-4step',nano='multimodalart/Cosmos3-Nano')[which],verbose=False)
t=time.time()
a=[pic,w,'832×480  (16:9)',frames,neg,0,False] if which=='super4' else ['Video',w,pic,'480p (832x480, fast)',frames,25,6.0,False,'',0,False]
try: r=c.predict(*a,api_name='/generate')
except Exception as e: sys.exit(f'{type(e).__name__}: {str(e)[:600]}')
print(round(time.time()-t),'s',r)
v=r[0] if isinstance(r,(list,tuple)) else r
while isinstance(v,dict): v=v.get('video') or v.get('path') or v.get('value')
shutil.copy(v,f'.cache/{which}-{mv}-{frames}.mp4'); print('saved')
