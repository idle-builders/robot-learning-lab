import sys; sys.path.insert(0,'control/wbc/worldmodel')
from video_fit import *
from scipy.optimize import least_squares
D=Path('.cache/work/worldmodel/gorilla-data')
np.set_printoptions(precision=1,suppress=True,linewidth=200)
for name in ('GT2','GT3'):
    c=film(D/f'{name}.csv',TRY[name],1); T=c['T']
    I=np.array([r[0] for r in c['rows']]); k=np.array([c['have'].index(r[1]) for r in c['rows']]); u=np.array([r[2:4] for r in c['rows']]); P=T[I,k]
    def res(q,full=False):
        yaw,p,r,h,lf,X,Y=q
        Q=(P-[X,Y,0])@np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]]).T
        cam=torch.tensor([lf,p,r,h]); px=vmap(lambda a:see(a,cam,c['f'],torch.tensor([960.,540.]))[0])(torch.tensor(Q)).numpy()-u
        return px if full else px.ravel()
    q=least_squares(res,[0,-.17,.015,1.5,0,0,0],bounds=([-1,-1,-1,1.49,-.001,-.01,-.01],[1,1,1,1.51,.001,.01,.01])).x
    e=res(q,True); print(name,q,'px sd one mark',.01*c['px'],'mean miss by picture',[ (int(i),e[I==i].mean(0)) for i in np.unique(I)], 'scatter',e.std(0))
