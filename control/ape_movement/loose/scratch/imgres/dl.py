import json,sys,os,time,subprocess
from net import get
man={}
for f in ('man.json','man_inat.json','man_com.json'):
    if os.path.exists(f): man.update(json.load(open(f)))
S='.worktrees/ape-movements/control/wbc/worldmodel/reader_data.sh'
for k in sys.argv[1:]:
    d=f'{os.getcwd()}/sel/{k}'; u=man[k]['url']; ext=u.rsplit('.',1)[1].lower().split('?')[0]
    if os.path.exists(d+'/out/start.png'): continue
    os.makedirs(d,exist_ok=True)
    try: open(f'{d}/original.{ext}','wb').write(get(u,1.5 if 'wikimedia' not in u else 4))
    except Exception as e: print(k,e,flush=True); continue
    r=subprocess.run(['bash',S,'clean',d],env={**os.environ,'SCRIPT':'image_clean.py'},capture_output=True,text=True)
    f=(json.loads(r.stdout) if r.stdout else r.stderr[-200:]); print(k,man[k]['title'][:40],f if isinstance(f,str) else (f['size'],f['camera'][1],f['taken'],f['ai_signs']),flush=True)
