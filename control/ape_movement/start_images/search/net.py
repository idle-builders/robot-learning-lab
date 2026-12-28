import json,urllib.request,urllib.parse,urllib.error,time,sys,hashlib,os
from pathlib import Path
work=Path(__file__).resolve().parents[4]/'.cache/work/ape-image-search'
(work/'cache').mkdir(parents=True,exist_ok=True)
os.chdir(work)
UA={'User-Agent':'image-research-script/1.0 (generic)'}
def get(url,pause=10):
    f='cache/'+hashlib.md5(url.encode()).hexdigest()
    if os.path.exists(f): return open(f,'rb').read()
    time.sleep(pause)
    for k in range(3):
        try:
            b=urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60).read()
            if b'"cirrussearch-too-busy' in b[:3000]: print('busy'); time.sleep(60); continue
            open(f,'wb').write(b); return b
        except urllib.error.HTTPError as e:
            ra=e.headers.get('Retry-After'); print('HTTP',e.code,'retry-after',ra,flush=True)
            if e.code!=429: raise
            w=int(ra) if ra and ra.isdigit() else 120
            if w>400: sys.exit('told to wait '+str(w))
            time.sleep(w+5)
    sys.exit('gave up')
def commons(**p):
    p.update(format='json',action='query',maxlag=5); return json.loads(get('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(sorted(p.items()))))
