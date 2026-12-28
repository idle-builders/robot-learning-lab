"""One request to a public Space: space_ask.py super4|nano MOVE FRAMES"""
import json,re,subprocess,sys,time,uuid,urllib.request as u,types
from pathlib import Path
Path('.cache').mkdir(exist_ok=True)
src=Path('control/ape_movement/cosmos/baseline.py').read_text(); ns={}
which,mv,frames=sys.argv[1],sys.argv[2],int(sys.argv[3])
i=src.index('MOVES = {'); j=src.index('def share('); ns.update(json=json,H=480,W=832,FRAMES=frames,FPS=24); exec(src[i:j],ns)
host=dict(super4='https://hugging-apps-cosmos3-super-image2video-4step.hf.space',nano='https://multimodalart-cosmos3-nano.hf.space')[which]
img=f'artifacts/runs/ape0-ape-clips-20261228/super-fast/data/{mv}.png'
p=json.loads(subprocess.run(['curl','-s','-m','120','-F',f'files=@{img}',host+'/gradio_api/upload'],capture_output=True,text=True).stdout)[0]
pic=dict(path=p,meta={'_type':'gradio.FileData'}); words=ns['prompt'](*ns['MOVES'][mv])
neg='static with no motion, slow motion, motion blur, distorted objects, extra limbs, jerky movements, unnatural transitions'
data=[pic,words,'832×480  (16:9)',frames,neg,0,False] if which=='super4' else ['Video',words,pic,'480p (832x480, fast)',frames,25,6.0,False,'',0,False]
def req(url,d=None): return u.urlopen(u.Request(url,json.dumps(d).encode() if d else None,{'Content-Type':'application/json','User-Agent':'curl/8.7.1'}),timeout=560)
t=time.time(); e=json.load(req(host+'/gradio_api/call/generate',dict(data=data)))['event_id']
txt=req(f'{host}/gradio_api/call/generate/{e}').read().decode(); print(round(time.time()-t),'s',txt[-900:])
m=re.search(r'"url":\s*"([^"]+\.mp4)"',txt)
if m:
    out=f'.cache/{which}-{mv}-{frames}.mp4'; Path(out).write_bytes(req(m[1]).read()); print(out)
