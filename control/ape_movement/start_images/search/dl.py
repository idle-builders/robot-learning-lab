import json,sys,os,time,subprocess
from pathlib import Path
from net import get
man={}
for f in ('man.json','man_inat.json','man_com.json'):
    if os.path.exists(f): man.update(json.load(open(f)))
S=Path(__file__).resolve().parents[2]/'shared/locked.sh'
for k in sys.argv[1:]:
    d=f'{os.getcwd()}/sel/{k}'; u=man[k]['url']; ext=Path(u.split('?')[0]).suffix.lower().lstrip('.') or 'img'
    if os.path.exists(d+'/out/start.png'): continue
    os.makedirs(d,exist_ok=True)
    try: open(f'{d}/original.{ext}','wb').write(get(u,1.5 if 'wikimedia' not in u else 4))
    except Exception as e: print(k,e,flush=True); continue
    r=subprocess.run(['bash',S,'start_images/image_clean.py','clean',d],capture_output=True,text=True)
    f=(json.loads(r.stdout) if r.stdout else r.stderr[-200:]); print(k,man[k]['title'][:40],f if isinstance(f,str) else (f['size'],f['camera'][1],f['taken'],f['ai_signs']),flush=True)
