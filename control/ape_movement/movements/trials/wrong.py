import sys; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, moves_physics as P, moves as M, plain_ape as A
from multiprocessing import Pool
def shifted(s,sk,d):
    """trunk, head, hips, shoulders moved by d; planted hands and feet stay, knees and elbows follow"""
    J,e,B,mid,top=sk; d=np.asarray(d,float); J=dict(J)
    for h,sg in (('l',1),('r',-1)):
        for a,b,c,l1,l2,way in (('hip','knee','ankle',s['thigh'],s['shank'],(1,.22*sg,.15)),('shoulder','elbow','wrist',s['arm'],s['fore'],(-1,.25*sg,0))):
            J[f'{h}_{a}'],J[f'{h}_{b}']=M.two(J[f'{h}_{a}']+d,J[f'{h}_{c}'],l1,l2,way)
    J['neck']=J['neck']+d;J['head']=J['head']+d
    return J,e,B,mid+d,top+d
def move(sk,d): J,e,B,m,t=sk; return {k:v+d for k,v in J.items()},e,B,m+d,t+d
def make(name,case):
    s=dict(A.SPECIES[name]); q=A.fit(A.SPECIES[name])[0].copy(); base=lambda t:A.skeleton(s,q,t); k,*v=case.split('=');v=float(v[0]) if v else 0
    if k=='right': f=base
    if k=='slide whole ape m/s': f=lambda t:move(base(t),np.array([v*t,0,0]))
    if k=='stride x, same time': q[2]*=v; s['speed']*=v; f=base
    if k=='tempo x': f=lambda t:base(v*t)
    if k=='trunk forward m': f=lambda t:shifted(s,base(t),[v,0,0])
    if k=='trunk sideways m': f=lambda t:shifted(s,base(t),[0,v,0])
    if k=='floating m': f=lambda t:move(base(t),np.array([0,0,v]))
    if k=='sunk m': f=lambda t:move(base(t),np.array([0,0,-v]))
    if k=='hands never touch, m up':
        def f(t):
            J,e,B,m,tp=base(t);J=dict(J)
            for h,sg in (('l',1),('r',-1)):
                for x in ('hand','wrist'): J[f'{h}_{x}']=J[f'{h}_{x}']+[0,0,v]
                J[f'{h}_shoulder'],J[f'{h}_elbow']=M.two(J[f'{h}_shoulder'],J[f'{h}_wrist'],s['arm'],s['fore'],(-1,.25*sg,0))
            return J,e,B,m,tp
    if k=='trunk bobs m':  f=lambda t:shifted(s,base(t),[0,0,-v+v*np.sin(2*np.pi*2*t)])
    return s,f
C=['right=0']+[f'slide whole ape m/s={x}' for x in (.05,.1,.2,.4,.6)]+[f'stride x, same time={x}' for x in (1.25,1.5)]+[f'tempo x={x}' for x in (1.5,2,3)]+[f'trunk forward m={x}' for x in (.15,.3,-.15,-.3)]+[f'trunk sideways m={x}' for x in (.1,.2)]+[f'floating m={x}' for x in (.01,.03)]+['sunk m=0.025','hands never touch, m up=0.05','trunk bobs m=0.03','trunk bobs m=0.06']
def job(a):
    n,c=a; s,f=make(n,c); r=P.analyse(n,s,f,.5+np.arange(700)/200); v=P.judge(n,r)[0]
    return n,c,v['possible'],v['impossible_time_share'],v['missing_force_95'],v['fails'],max(v['slide_under_load_cm'].values())
if __name__=='__main__':
    with Pool(6) as p: R=p.map(job,[(n,c) for c in C for n in A.SPECIES],chunksize=1)
    for x in R: print(f'{x[1]:30s}{x[0]:8s}{"PASS" if x[2] else "fail"} {100*x[3]:4.0f}% p95 {x[4]:.2f} slide {x[6]} cm {x[5]}')
