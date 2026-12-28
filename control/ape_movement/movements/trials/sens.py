import sys,copy,json,pickle; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, moves_physics as P
from multiprocessing import Pool
rows=json.load(open('artifacts/ape-movement/physics/all.json')); seen={}
for r in rows: seen.setdefault((r['species'],r['move']),r['id'])
def limbs(k):
    m=copy.deepcopy(P.MASS)
    for v in m.values():
        for a in ('arm','fore','thigh','shank'): v[a]=(v[a][0]*k,v[a][1])
        for a in ('hand','foot'): v[a]*=k
        v['trunk']=1-v['head']-2*sum(v[a][0] for a in ('arm','fore','thigh','shank'))-2*v['hand']-2*v['foot']
    return m
V=dict(base={},smooth30={'SMOOTH_S':.03},smooth120={'SMOOTH_S':.12},smooth200={'SMOOTH_S':.2},mu05={'MU':.5},mu15={'MU':1.5},limb75={'MASS':limbs(.75)},limb125={'MASS':limbs(1.25)},touch30={'TOUCH':.03})
def job(a):
    v,id_=a
    for k,x in V['base'].items(): pass
    old={k:getattr(P,k) for k in V[v]}
    for k,x in V[v].items(): setattr(P,k,x)
    try:
        n,mv,s,f,t0,c,pole,body,_=P.clip(id_)
        r=P.analyse(n,s,f,t0+np.arange(round((c-1)/24*200)+1)/200,pole,body)
    finally:
        for k,x in old.items(): setattr(P,k,x)
    return v,id_,n+' '+mv,r['size'],P.judge(n,r)[0]['fails'],np.median(np.abs(r['rest']),0)
if __name__=='__main__':
    with Pool(6) as p: R=p.map(job,[(v,i) for i in seen.values() for v in V],chunksize=1)
    pickle.dump(R,open(sys.argv[1],'wb')); D={(a,b):(sz,f,m,rs) for a,b,m,sz,f,rs in R}
    print(' '*22+' '.join(f'{v:>9s}' for v in V)+' | base time over 15% 20% 30% | median rest fx fy fz roll pitch yaw')
    for i in seen.values():
        b=D['base',i]; print(f'{b[2]:22s}'+' '.join(f'{100*(D[v,i][0]>.1).mean():9.0f}' for v in V),'|',*[f'{100*(b[0]>x).mean():3.0f}' for x in (.15,.2,.3)],'|',np.round(b[3],2),b[1])
