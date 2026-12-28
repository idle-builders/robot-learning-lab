import sys; sys.path.insert(0,'control/wbc/worldmodel')
from video_fit import *
D=Path('.cache/work/worldmodel/gorilla-data')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for name,seed in (('GT2',1),('MT2',1),('GK5',1),('GT3',1)):
    view=TRY[name]; O=sorted(f for f in D.glob('*.csv') if f.stem[:2]!=name[:2]); L=lengths_of(O); c=film(D/f'{name}.csv',view,seed)
    rng=np.random.default_rng(100+seed); f0=c['f']*np.exp(rng.normal(0,.15))
    fit=Fit(c['n'],c['fps'],L,(c['W'],c['H']),f0,c['touches'],bone_mm=10)
    fit.marks(c['rows'],.01*c['px']);fit.nearer(c['near']);fit.bend();fit.posture(sideways(O)); fit.smooth({k:.5*v for k,v in ACC.items()});g=c['pitch']+rng.normal(0,3); fit.camera(pitch=(g,5.),roll=(0.,2.),focal=.2)
    x=fit.solve(fit.begin(c['rows'],f0*L['trunk']/c['px'],1.5,90-view,g)); X=fit.joints(x)[:,[K[k] for k in c['have']]]; T=c['T']
    print(name,round(fit.total),{k:round(v) for k,v in fit.cost.items()}, {k:round(v,2) for k,v in fit.shared(x).items()},'true',np.log(c['f']/f0).round(2),np.radians(c['pitch']).round(2), 'guess',np.radians(g).round(2))
    m=lambda A:A.mean(1); print(' travel found',m(X)[-1]-m(X)[0],'true',m(T)[-1]-m(T)[0],'depth',m(X)[0],m(T)[0])
    x0=fit.begin(c['rows'],f0*L['trunk']/c['px'],1.5,90-view,g); XX=fit.joints(x0).copy()
    for k,j in enumerate(c['have']): XX[:,K[j]]=T[:,k]
    XX[:,K['neck']]=(XX[:,K['l_shoulder']]+XX[:,K['r_shoulder']])/2+[0,0,.05]
    x0[:fit.nb]=XX.ravel(); x0[fit.at['focal']]=np.log(c['f']/f0); x0[fit.at['height']]=1.5; 
    best=None
    for p in np.linspace(-.3,.1,81):
        for r in (-.02,-.01,0,.01,.02):
            x0[fit.at['pitch']]=p; x0[fit.at['roll']]=r; e=fit.evaluate(x0,False)[0]['marks']
            if best is None or e<best[0]: best=e,p,r
    print(' marks cost at truth',best)
