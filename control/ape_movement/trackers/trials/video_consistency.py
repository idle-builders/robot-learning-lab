import sys,numpy as np
sys.path.insert(0,'control/ape_movement/trackers'); import reader as R
z=np.load(sys.argv[1]); names=sorted(k[:-3] for k in z.files if k.endswith('_uv')); B=[(i,p) for i,p in enumerate(R.PARENT) if p>=0]
for n in names:
    X,uv=z[n+'_xyz'],z[n+'_uv']; l=np.stack([np.linalg.norm(X[:,a]-X[:,b],axis=-1) for a,b in B],-1)
    A=np.stack([X[...,0],-X[...,1]],-1); A=A-A.mean(1,keepdims=True); q=uv-uv.mean(1,keepdims=True); s=(A*q).sum((1,2))/(A*A).sum((1,2)); size=np.ptp(uv,axis=1).max(-1)
    e=np.median(np.linalg.norm(A*s[:,None,None]-q,axis=-1)/size[:,None],1)*100
    print(n.ljust(26),len(X),'3D against own 2D %.1f %% (95th %.1f)'%(np.median(e),np.percentile(e,95)),'bones wander %.1f %%'%(np.median(l.std(0)/l.mean(0))*100),'scale spread %.0f %%'%(s.std()/s.mean()*100))
