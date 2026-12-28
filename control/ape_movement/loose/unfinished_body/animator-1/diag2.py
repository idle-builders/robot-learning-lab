import sys; sys.path.insert(0,'control/wbc/worldmodel')
from video_fit import *
D=Path('.cache/work/worldmodel/gorilla-data')
np.set_printoptions(precision=2,suppress=True,linewidth=220)
def yaw(P,h): 
    v=(P[:,h.index('l_shoulder')]+P[:,h.index('r_shoulder')]-P[:,h.index('l_hip')]-P[:,h.index('r_hip')]).mean(0); w=(P[:,h.index('l_hip')]-P[:,h.index('r_hip')]).mean(0)
    return np.degrees([np.arctan2(v[1],v[0]),np.arcsin(v[2]/np.linalg.norm(v)),np.arctan2(w[1],w[0])-np.pi/2])
for name,seed in (('GT2',1),('MT2',1),('GK5',1),('GK2',1),('MT4',2)):
    view=TRY[name]; O=sorted(f for f in D.glob('*.csv') if f.stem[:2]!=name[:2]); L=lengths_of(O); c=film(D/f'{name}.csv',view,seed); h=c['have']; T=c['T']/c['trunk']*L['trunk']
    rng=np.random.default_rng(100+seed); f0=c['f']*np.exp(rng.normal(0,.15))
    fit=Fit(c['n'],c['fps'],L,(c['W'],c['H']),f0,c['touches'],bone_mm=10)
    fit.marks(c['rows'],.01*c['px']);fit.nearer(c['near']);fit.bend();fit.posture(sideways(O)); fit.smooth({k:.5*v for k,v in ACC.items()});g=c['pitch']+rng.normal(0,3); fit.camera(pitch=(g,5.),roll=(0.,2.),focal=.2)
    I=[K[k] for k in h]
    def show(w,x):
        X=fit.joints(x)[:,I]; Y,s=place(X,T); Y=Y.reshape(T.shape); e=np.linalg.norm(Y-T,axis=2)/L['trunk']
        body=X-X.mean(1,keepdims=True); tb=T-T.mean(1,keepdims=True); Yb=place(body,tb)[0].reshape(T.shape)
        print(' ',w,round(fit.total,1),fit.converged,{k:round(v) for k,v in fit.cost.items()},'err',np.median(e).round(3),'body only',np.median(np.linalg.norm(Yb-tb,axis=2)/L['trunk']).round(3),'depth-direction miss',np.median(np.abs((X-X.mean((0,1))-T+T.mean((0,1)))/L['trunk']),(0,1)),'yaw,pitch,hipyaw',yaw(X,h),yaw(T,h),'travel',X.mean(1)[-1]-X.mean(1)[0],T.mean(1)[-1]-T.mean(1)[0],'cam',[round(fit.shared(x)[k],2) for k in CAM])
    print(name,'true cam',np.log(c['f']/f0).round(2),np.radians(c['pitch']).round(2),'guess',np.radians(g).round(2))
    for fa in (90-view,90-view+25,90-view-25): show(fa,fit.solve(fit.begin(c['rows'],f0*L['trunk']/c['px'],1.5,fa,g)))
    x=fit.begin(c['rows'],f0*L['trunk']/c['px'],1.5,90-view,g); X=fit.joints(x)
    X[:,I]=T; X[:,K['neck']]=(X[:,K['l_shoulder']]+X[:,K['r_shoulder']])/2+[0,0,.05]
    x[fit.at['focal']]=np.log(c['f']/f0); x[fit.at['height']]=1.5/c['trunk']*L['trunk']; x[fit.at['pitch']]=np.radians(c['pitch'])
    for n,q in enumerate(fit.touches): x[fit.hold+3*n:fit.hold+3*n+3]=X[q['first']:q['last']+1,K[q['joint']]].mean(0)
    show('truth',fit.solve(x))
