"""Independent: point-cloud bodies, plain central differences of momentum at fine step, no SG smoothing; compare with checker's needed(); LP feasibility / minimal residual force&moment against contacts."""
import sys,math; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, moves_physics as P, moves as M, plain_ape as A
def cloud(name,s,sk):
    J,ex,B,mid,top=sk; m=P.MASS[name]; r=s['r']; pts=[];w=[]
    def rod(p,q,cen,share,rad,L=None):
        v=q-p; L=L or np.linalg.norm(v); u=v/np.linalg.norm(v); c=p+cen*v
        # 3 mass points along + 4 radial giving L^2/12 & rad^2/4 across
        a=L/math.sqrt(12); e=np.cross(u,[.3,.8,.5]); e/=np.linalg.norm(e); f=np.cross(u,e)
        for x in (a,-a): pts.append(c+u*x); w.append(share/2*1.)
    for h in 'lr':
        rod(J[h+'_shoulder'],J[h+'_elbow'],m['arm'][1],m['arm'][0],0); rod(J[h+'_elbow'],J[h+'_wrist'],m['fore'][1],m['fore'][0],0)
        rod(J[h+'_hip'],J[h+'_knee'],m['thigh'][1],m['thigh'][0],0); rod(J[h+'_knee'],J[h+'_ankle'],m['shank'][1],m['shank'][0],0)
        rod(J[h+'_wrist'],J[h+'_hand'],.52,m['hand'],0)
        F=ex[h].get('sole',A.rot('y',ex[h]['heel'])); c=J[h+'_toe']+F@(np.array([-.14,0,.10])*s['foot']); a=s['foot']/math.sqrt(12)
        for x in (a,-a): pts.append(c+F[:,0]*x); w.append(m['foot']/2)
    pts.append(J['head']);w.append(m['head'])
    c=(mid+top)/2+B@[0,0,-.035*s['trunk']]; W,D=r['chest']; T=s['trunk']  # box of 8 points with ellipsoid-cylinder's second moments
    for x in (1,-1):
        for y in (1,-1):
            for z in (1,-1): pts.append(c+B@[x*T/math.sqrt(12),y*W/2,z*D/2]); w.append(m['trunk']/8)
    w=np.array(w); return np.array(pts),w/w.sum()*m['kg']
def wrench(name,s,f,t,h):
    X=[cloud(name,s,f(t+k*h)) for k in (-1,0,1)]; w=X[0][1]
    a=(X[0][0]-2*X[1][0]+X[2][0])/h**2; x=X[1][0]; c=w@x/w.sum()
    fo=w[:,None]*(a+[0,0,9.81]); return c,fo.sum(0),np.cross(x-c,fo).sum(0)
if __name__=='__main__':
    for name,mv in (('chimp','knuckle_walk'),('chimp','upright_walk'),('chimp','gallop'),('gorilla','chest_beat')):
        s=A.SPECIES[name];q=A.fit(s)[0];f=lambda t:M.skeleton(name,mv,s,q,t)
        T=.3+np.arange(300)/200
        r=P.analyse(name,s,f,T,None)
        sks=[f(t) for t in T]; J={k:np.array([z[0][k] for z in sks]) for k in P.KEYS}
        B,mid,top=(np.array([z[i] for z in sks]) for i in (2,3,4))
        c,F,Q,*_=P.needed(name,s,J,B,mid,top,{a:np.array([z[1][a].get('sole',A.rot('y',z[1][a]['heel'])) for z in sks]) for a in 'lr'})
        mg=P.MASS[name]['kg']*9.81; leg=s['thigh']+s['shank']
        for h in (.005,.015,.03):
            I=[wrench(name,s,f,t,h) for t in T]; Fi=np.array([i[1] for i in I]);Qi=np.array([i[2] for i in I]);ci=np.array([i[0] for i in I]); k=slice(15,-15)
            d=np.linalg.norm(Fi-F,axis=1)[k]/mg; e=np.linalg.norm(Qi-Q,axis=1)[k]/mg/leg
            print(f'{name} {mv} h={h}: com diff {1000*np.abs(ci-c)[k].max():.1f} mm; force diff median {np.median(d):.3f} 95% {np.percentile(d,95):.3f}; moment diff median {np.median(e):.3f} 95% {np.percentile(e,95):.3f} (moment size median {np.median(np.linalg.norm(Q,axis=1))/mg/leg:.2f})')
