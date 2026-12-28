import sys; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, moves_physics as P, moves as M, plain_ape as A
s=A.SPECIES['gorilla'];q=A.fit(s)[0]; T=1.45+np.arange(260)/200
f0=lambda t:M.skeleton('gorilla','chest_beat',s,q,t)
def counter(a,ph,only=True):
    def f(t):   # trunk alone turns about its own long axis; joints untouched (shoulder skin slides), x forward shift option
        J,e,B,m,tp=f0(t); return J,e,B@A.rot('x',a*np.cos(2*np.pi*6.85*t+ph)),m,tp
    return f
def shift(f,d):
    def g(t):
        J,e,B,m,tp=f(t);J={k:(v if k[2:] in('toe','ankle') else v+[d,0,0]) for k,v in J.items()};return J,e,B,m+[d,0,0],tp+[d,0,0]
    return g
def rep(n,f): r=P.analyse('gorilla',s,f,T); print(n,'bad %.0f%% median rest'%(100*(r['size']>.1).mean()),np.round(np.median(np.abs(r['rest']),0),2),'size %.2f'%np.median(r['size']))
rep('as is',f0); rep('balance point 10 cm back',shift(f0,-.10))
for a in (2,4,6,8):
    b=min(((np.median(np.abs(P.analyse('gorilla',s,counter(np.radians(a),ph),T[:90])['rest'][:,5])),ph) for ph in np.arange(8)*np.pi/4))
    rep(f'trunk counter-turn +-{a} deg',counter(np.radians(a),b[1])); rep(f'  and 10 cm back',shift(counter(np.radians(a),b[1]),-.10))
