# DeepWild 1.0: source videos and hand-marked joints (text files) only; data is never executed. Stops at 5 GB.
import json,re,time,urllib.request,http.cookiejar
from pathlib import Path
F=json.load(open('v10.json'));O=Path('deepwild');n=0;bad=[]
op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()));op.addheaders=[('User-Agent','Mozilla/5.0')]
want=[(f,i) for f,i in F if '/labeled-data/' in f and f.endswith('.csv') and 'CollectedData' in f]+[x for x in F if x[0].endswith('Bossou1/img021.png')]+[(f,i) for f,i in F if '/videos/' in f and f.lower().endswith('.mp4') and 'DLC_' not in f]
print(len(want),'files wanted',flush=True)
for f,i in want:
    a=f.split('/'); name=(a[-2]+'__'+a[-1]) if '/labeled-data/' in f else a[-1]
    name=re.sub(r'[^\w.-]','_',name); p=O/name; p.parent.mkdir(exist_ok=True)
    if p.exists(): n+=p.stat().st_size; continue
    for k in range(3):
        try:
            d=op.open(f'https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t',timeout=120).read()
            if d[:15].lower().startswith(b'<!doctype html') or d[:6]==b'<html>': raise ValueError('page instead of file: '+re.sub(rb'<[^>]+>',b' ',d)[:160].decode(errors='replace'))
            p.write_bytes(d); p.chmod(0o444); n+=len(d); break
        except Exception as e:
            err=str(e)[:200]; time.sleep(10*(k+1))
    else: bad.append((name,err)); print('FAILED',name,err,flush=True)
    if len(bad)>5 or n>5e9: print('STOP',n/1e9,'GB'); break
print('have',len(list(O.iterdir())),'files',round(n/1e9,2),'GB, failed',len(bad))
