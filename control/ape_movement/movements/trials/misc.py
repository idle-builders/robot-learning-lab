import sys; sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import numpy as np, moves_physics as P, moves as M, plain_ape as A
s=A.SPECIES['gorilla'];q=A.fit(s)[0]
# chest beat: static part before beating, during, after
r=P.analyse('gorilla',s,lambda t:M.skeleton('gorilla','chest_beat',s,q,t),np.arange(860)/200)
for a,b in ((1.2,1.4),(1.4,2.8),(3,3.05),(3.4,4.2)):
    k=slice(int(a*200),int(b*200)); print('chest_beat',a,b,'bad %.0f%%'%(100*(r['size'][k]>.1).mean()),'median rest',np.round(np.median(np.abs(r['rest'][k]),0),2),'outside cm %.1f'%(100*np.nanmedian(r['outside'][k,0])))
r=P.analyse('gorilla',s,lambda t:M.skeleton('gorilla','look_around',s,q,t),np.arange(860)/200); k=slice(260,560); print('look_around standing: outside cm %.1f rest %.3f'%(100*np.nanmedian(r['outside'][k,0]),np.median(r['size'][k])))
# arm hang: flight/one-hand
for n,mv in (('chimp','arm_hang'),('chimp','swing_along')):
    s=A.SPECIES[n];q=A.fit(s)[0]; pole=M.pole(n,mv,s); f=lambda t:M.skeleton(n,mv,s,q,t); T=np.arange(800)/200
    for off,g in ((.2,.02),(.2,.04),(.5,.02)):
        r=P.analyse(n,s,f,T,pole); 
        print(n,mv,'bad %.0f%%'%(100*(r['size']>.1).mean()),'median',np.round(np.median(np.abs(r['rest']),0),2),'peak load',{g:round(np.linalg.norm(r['load'][g],axis=1).max(),2) for g in P.LIMBS[:2]},'slides',P.judge(n,r)[0]['slide_under_load_cm']); break
    # static hang, how far may CoM lie from the hand line?
# grip strength: one hand holding off to the side, static, 'levitation' by torque of the grip
s=A.SPECIES['chimp'];q=A.fit(s)[0];high,rad=M.bar(s);pole=('x',0.,high,rad)
def hang(tilt):
    def f(t):
        axis=np.array([np.sin(tilt),0,np.cos(tilt)]);top=np.array([0,0,high])-.92*(s['arm']+s['fore']+s['grip']*s['hand'])*np.array([np.sin(tilt)*-1*-1,0,np.cos(tilt)])
        hands={h:M.on_bar(s,x) for h,x in (('l',.13),('r',-.13))}
        return M.pose(s,top-axis*s['trunk'],np.pi/2-tilt,M.dangling(s,top,axis),hands,knees=.35,elbows=.6)
    return f
for d in (5,10,20,30,45,60):
    r=P.analyse('chimp',s,hang(np.radians(d)),np.arange(40)/200,pole); print('hangs frozen, leaned along the branch',d,'deg: missing %.3f'%r['size'].max(),P.judge('chimp',r)[0]['fails'])
# one-foot-supported climb: climb with hands removed? climb with both feet moved off
s=A.SPECIES['chimp'];pole=M.pole('chimp','climb',s)
def nofeet(t):
    J,e,B,m,tp=M.skeleton('chimp','climb',s,q,t);J=dict(J)
    for h,sg in (('l',1),('r',-1)):
        J[h+'_toe']=J[h+'_toe']+[-.12,0,0];J[h+'_ankle']=J[h+'_ankle']+[-.12,0,0];J[h+'_hip'],J[h+'_knee']=M.two(J[h+'_hip'],J[h+'_ankle'],s['thigh'],s['shank'],(1,.9*sg,.15))
    return J,e,B,m,tp
for nme,f in (('climb right',lambda t:M.skeleton('chimp','climb',s,q,t)),('climb, feet 12 cm off the pole',nofeet)):
    r=P.analyse('chimp',s,f,.2+np.arange(500)/200,pole); v=P.judge('chimp',r)[0]; print(nme,v['impossible_time_share'],v['fails'],{g:round(float(np.median(r['held'][g][r['held'][g]<.05])) if (r['held'][g]<.05).any() else 9,3) for g in P.LIMBS},'both hands off share %.2f'%np.mean(~(r['carry']['l_hand']|r['carry']['r_hand'])))
