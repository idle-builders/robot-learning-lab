import sys; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]; sys.path.insert(0,sys.argv[1])
import numpy as np, moves_physics as P, moves as M, plain_ape as A
from wrong import shifted
from multiprocessing import Pool
from scipy.optimize import minimize
real=P.needed
def go(name,mv,f,T,mode='all'):
    s=A.SPECIES[name]
    def n(*a):
        c,F,Q,X,w=real(*a)
        if mode=='no turning': Q=Q*0
        if mode=='static': Q=Q*0;F=F*0+[0,0,w.sum()*9.81]
        return c,F,Q,X,w
    P.needed=n
    try: return P.analyse(name,s,f,T)
    finally: P.needed=real
def fopt(name,mv,p,per):
    s=A.SPECIES[name];q=A.fit(s)[0]; p=np.asarray(p)
    def f(t):
        w=2*np.pi*t/per; d=np.array([p[0]+p[1]*np.sin(2*w)+p[2]*np.cos(2*w), p[3]*np.sin(w)+p[4]*np.cos(w)+p[5]*np.sin(3*w)+p[6]*np.cos(3*w),0])
        return shifted(s,M.skeleton(name,mv,s,q,t),d)
    return f
def job(a):
    kind,name,mv,x=a; s=A.SPECIES[name];q=A.fit(s)[0]; f=lambda t:M.skeleton(name,mv,s,q,t)
    if kind=='mode':
        T=.3+np.arange(700)/200 if mv in('upright_walk','gallop') else np.arange(800)/200
        r=go(name,mv,f,T,x); b=r['size']>.1; return f'{name} {mv} [{x}]: bad {100*b.mean():.0f}%  median {np.median(r["size"]):.2f}  in the air {100*np.mean(~np.any([r["touch"][g] for g in P.PLACES],0)):.0f}%'
    per=M.UPRIGHT[name][0]; T=.3+np.arange(int(per*200/4))/50   # coarse optimise on true-rate pieces
    T=.3+np.arange(int(per*200))/200
    base=go(name,mv,fopt(name,mv,np.zeros(7),per),T)['size']
    cost=lambda p:np.mean(np.maximum(go(name,mv,fopt(name,mv,p/100,per),T)['size']-.05,0)**2)*100+1e-4*np.sum(np.asarray(p)**2)
    m=minimize(cost,np.r_[-2.,0,0,0,0,0,0]+.5,method='Powell',options=dict(maxfev=260,xtol=.05,ftol=1e-3)); z=go(name,mv,fopt(name,mv,m.x/100,per),T)
    return f'{name} {mv} trunk path corrected by (cm) {np.round(m.x,1)}: bad {100*(base>.1).mean():.0f}% -> {100*(z["size"]>.1).mean():.0f}%, median {np.median(base):.2f} -> {np.median(z["size"]):.2f}'
if __name__=='__main__':
    J=[('mode',n,m,x) for n,m in (('chimp','upright_walk'),('bonobo','upright_walk'),('gorilla','upright_walk'),('chimp','gallop'),('gorilla','gallop'),('gorilla','chest_beat'),('gorilla','look_around'),('chimp','arm_hang'),('chimp','swing_along')) for x in ('all','no turning','static') if m not in ('arm_hang','swing_along')]
    J+=[('opt',n,'upright_walk',0) for n in ('chimp','bonobo','gorilla')]
    with Pool(6) as p:
        for l in p.imap(job,J,chunksize=1): print(l,flush=True)
