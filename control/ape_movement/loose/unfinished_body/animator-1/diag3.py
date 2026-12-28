import sys; sys.path.insert(0,'control/wbc/worldmodel')
from video_fit import *
D=Path('.cache/work/worldmodel/gorilla-data')
for name,seed in (('GT2',1),('MT2',1),('GK5',1)):
    view=TRY[name]; O=sorted(f for f in D.glob('*.csv') if f.stem[:2]!=name[:2]); L=lengths_of(O); c=film(D/f'{name}.csv',view,seed); h=c['have']; T=c['T']/c['trunk']*L['trunk']
    rng=np.random.default_rng(100+seed); f0=c['f']*np.exp(rng.normal(0,.15))
    fit=Fit(c['n'],c['fps'],L,(c['W'],c['H']),f0,c['touches'],bone_mm=10)
    fit.marks(c['rows'],.01*c['px']);fit.nearer(c['near']);fit.bend();fit.posture(sideways(O)); fit.smooth({k:.5*v for k,v in ACC.items()});g=c['pitch']+rng.normal(0,3); fit.camera(pitch=(g,5.),roll=(0.,2.),focal=.2)
    x=fit.solve(fit.begin(c['rows'],f0*L['trunk']/c['px'],1.5,90-view,g),steps=200,tol=1e-7)
    tr=lambda x:(lambda X:(X[-1]-X[0]).round(2))(fit.joints(x)[:,[K[k] for k in h]].mean(1))
    true=(T[-1]-T[0]).mean(0)
    print(name,round(fit.total,1),{k:round(v) for k,v in fit.cost.items()},tr(x),true.round(2))
    n=c['n']-1; I=[K[k] for k in h]
    idx=[sum((fit.j(i,k) for k in h),[]) for i in range(c['n'])]
    fit.add('pin',lambda y,m:((y.reshape(-1,3).mean(0)-m)[1:2])/.005,idx,T.mean(1))
    x=fit.solve(x,steps=200,tol=1e-7); print('   pinned',round(fit.total,1),{k:round(v) for k,v in fit.cost.items()},tr(x))
