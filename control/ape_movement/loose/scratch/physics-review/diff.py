import json,sys
from pathlib import Path
A=Path('.cache/work/worldmodel/moves_physics');B=Path(sys.argv[1])
def walk(a,b,p=''):
    if type(a)!=type(b) and not(isinstance(a,(int,float)) and isinstance(b,(int,float))): yield p,a,b
    elif isinstance(a,dict):
        for k in a.keys()|b.keys(): yield from walk(a.get(k),b.get(k),p+'/'+k)
    elif isinstance(a,list):
        if len(a)!=len(b): yield p,len(a),len(b)
        for i,(x,y) in enumerate(zip(a,b)): yield from walk(x,y,f'{p}/{i}')
    elif a!=b: yield p,a,b
for f in sorted(A.glob('*.json')):
    if f.name=='owner.json' or not (B/f.name).exists(): continue
    D=list(walk(json.loads(f.read_text()),json.loads((B/f.name).read_text())))
    if D:
        num=[abs(x-y) for _,x,y in D if isinstance(x,(int,float)) and isinstance(y,(int,float)) and not isinstance(x,bool)]
        oth=[d for d in D if not isinstance(d[1],(int,float)) or isinstance(d[1],bool)]
        print(f.name,len(D),'max num diff',max(num,default=0),'non-numeric',oth[:2],D[0])
