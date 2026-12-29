import sys,re; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, inspect, moves_physics as P, moves as M, plain_ape as A
src=inspect.getsource(M.arm_hang)
def variant(per,amp,follow):
    t=src.replace("/ 9.81)",f"/ 9.81) * {per}",1).replace("R(13)",f"R({13*amp})").replace("a * 1.25",f"a * {follow}"); ns=dict(M.__dict__); exec(t,ns); return ns['arm_hang']
s=A.SPECIES['bonobo'];q=A.fit(s)[0];pole=M.pole('bonobo','arm_hang',s);T=np.arange(601)/200
def rep(n,g):
    r=P.analyse('bonobo',s,lambda t:g(s,q,t,'bonobo'),T,pole); b=r['size']>.1; print(n,'bad %.0f%% (first 1.1 s %.0f%%)'%(100*b.mean(),100*b[:220].mean()),'median rest while bad',np.round(np.median(np.abs(r['rest'][b]),0),2))
rep('as is',M.arm_hang); rep('no swing',variant(1,0.01,1.25))
for per in (1,1.1,1.2,1.3): 
    for fo in (.8,1.0,1.25,1.5): rep(f'period x{per} follow {fo}',variant(per,1,fo))
for n,mv in (('bonobo','sit_eat'),('gorilla','sit_eat'),('chimp','sit_eat')):
    s2=A.SPECIES[n];q2=A.fit(s2)[0]; r=P.analyse(n,s2,lambda t:M.skeleton(n,mv,s2,q2,t),np.arange(880)/200); print(n,mv,'largest speed step',np.round(r['jump_v'].max(),2),P.KEYS[r['jump_v'].max(0).argmax()],P.judge(n,r)[0]['possible'])
