import csv,json,re,sys,collections
from pathlib import Path
D=Path('deepwild'); T={}
for f in sorted(D.glob('*__CollectedData*.csv')):
    R=list(csv.reader(open(f))); h={r[0]:r for r in R[:4]}
    n=0;per=[]
    for r in R[4:]:
        k=[i for i,c in enumerate(r) if i>0 and re.fullmatch(r'-?\d+(\.\d+)?',c or '')]
        per.append(collections.Counter(h['individuals'][i] for i in k if h['coords'][i]=='x'))
    T[f.name.split('__')[0]]=per
print(len(T),'clips with labels, frames',sum(map(len,T.values())),'ape-frames',sum(len([1 for v in p.values() if v>=8]) for q in T.values() for p in q))
print('joints',list(dict.fromkeys(h['bodyparts'][1:])));print(R[4][:4])
vid={re.sub(r'\W','',p.stem).lower():p for p in D.iterdir() if p.suffix.lower()=='.mp4'}
print(len(vid),'videos; labelled clips without video',[t for t in T if re.sub(r'\W','',t).lower() not in vid]);print('largest',sorted(((p.stat().st_size//10**6,p.name) for p in vid.values()),reverse=True)[:12])
F=[f for f,_ in json.load(open('v10.json')) if '/videos/' in f and f.lower().endswith('.mp4') and 'DLC_' not in f]; print('not downloaded',[f.split('/')[-1] for f in F if not (D/re.sub(r'[^\w.-]','_',f.split('/')[-1])).exists()])
