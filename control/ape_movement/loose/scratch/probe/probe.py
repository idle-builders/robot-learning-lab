import sys,time,uuid,re,fcntl,json
R='.';sys.path.insert(0,R)
from datetime import datetime
from infra.compute import colab_infra as C
from colab_cli.client import Variant,Accelerator,Shape
now=lambda:datetime.now().strftime('%H:%M:%S')
lock=open(C.LOCK_PATH,'a')
t=time.time()
while True:
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:
        if time.time()-t>330: print('lock still held by another submission; no probe');sys.exit()
        time.sleep(3)
print(now(),'have submission lock')
c=C._colab_state().client
def ls(): return c._list_assignments_tunnel()
a=ls()
if a: print('foreign assignment present, not probing',[(x.accelerator.value,x.endpoint) for x in a]);sys.exit()
red=lambda s:re.sub(r'("(?:token|url)"\s*:\s*")[^"]*','\\1<redacted>',s)
def clean():
    x=ls()
    for y in x: print(now(),'GRANTED/orphan',y.accelerator.value,y.endpoint,'-> unassign');c.unassign(y.endpoint)
    if x: time.sleep(5);print(now(),'left after unassign',[(y.accelerator.value,y.endpoint) for y in ls()])
    return bool(x)
last=0
for g in ('H100','A100','G4'):
    time.sleep(max(0,65-(time.time()-last)))
    nb=uuid.uuid4();acc=Accelerator(g)
    try:
        got=c._get_assignment(nb,Variant.GPU,acc,Shape.STANDARD)
        url=c._build_assign_url(nb,Variant.GPU,acc,Shape.STANDARD)
        t0=time.time()
        r=c.session.request('POST',url,params={'authuser':'0'},headers={'Accept':'application/json','X-Colab-Client-Agent':'colab-cli','X-Goog-Colab-Token':got.token},data=b'{}',timeout=90)
        dt=time.time()-t0
        print(now(),g,r.status_code,f'{dt:.1f}s',r.headers.get('Content-Type'),'len',len(r.content),'Retry-After',r.headers.get('Retry-After'))
        print('  body:',red(re.sub(r'<style>.*?</style>','<style/>',r.text,flags=re.S))[:900])
        code,text=r.status_code,r.text
    except Exception as e:
        print(now(),g,type(e).__name__,str(e)[:200].split('nbh=')[0]);code,text=getattr(getattr(e,'response',None),'status_code',0),str(getattr(e,'response_body',''))
        print('  body:',red(text)[:500])
    last=time.time()
    stop=clean() or code in(200,429) or '"outcome":5' in text.replace(' ','') or 'rate' in text.lower() and 'limit' in text.lower()
    if not stop:
        time.sleep(20);stop=clean()
    if stop: print('stop probing');break
time.sleep(30);clean()
print(now(),'final assignments',[(y.accelerator.value,y.endpoint) for y in ls()]);print(C.colab_usage())
