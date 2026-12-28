import sys,numpy as np,cv2,imageio.v2 as I,imageio.v3 as V
sys.path.insert(0,'control/wbc/worldmodel'); import reader as R; from reader_look import sticks
z=np.load(sys.argv[1]); names=sorted(k[:-3] for k in z.files if k.endswith('_uv')); B=[(i,p) for i,p in enumerate(R.PARENT) if p>=0]
L={}
for n in names:
    X,uv=z[n+'_xyz'],z[n+'_uv']; l=np.stack([np.linalg.norm(X[:,a]-X[:,b],axis=-1) for a,b in B],-1)
    A=np.stack([X[...,0],-X[...,1]],-1); A=A-A.mean(1,keepdims=True); q=uv-uv.mean(1,keepdims=True); s=(A*q).sum((1,2))/(A*A).sum((1,2)); size=np.ptp(uv,axis=1).max(-1)
    e=np.median(np.linalg.norm(A*s[:,None,None]-q,axis=-1)/size[:,None],1)*100
    print(n.ljust(26),len(X),'3D against own 2D %.1f %% (95th %.1f)'%(np.median(e),np.percentile(e,95)),'bones wander %.1f %%'%(np.median(l.std(0)/l.mean(0))*100),'scale spread %.0f %%'%(s.std()/s.mean()*100))
rows=[]
for n in names:
    f=f'.cache/work/ape-video/flow/{n}.mp4' if not n.startswith('super') else f'.cache/work/worldmodel/read/{n}.mp4'
    F=V.imread(f); uv=z[n+'_uv']; r=[]
    for t in np.linspace(8,len(uv)-9,8).astype(int):
        c=(uv[t].min(0)+uv[t].max(0))/2; h=.7*np.ptp(uv[t],0).max(); M=np.array([[100/h,0,100-c[0]*100/h],[0,100/h,100-c[1]*100/h]]); im=cv2.warpAffine(F[t],M,(200,200)); r.append(sticks(im,uv[t]@M[:,:2].T+M[:,2],w=2))
    row=np.concatenate(r,1).copy(); cv2.putText(row,n,(4,14),0,.45,(255,255,0),1,cv2.LINE_AA); rows.append(row)
h=(len(rows)+1)//2; rows+= [np.zeros_like(rows[0])]*(2*h-len(rows)); I.imwrite('.cache/work/worldmodel/read/sheet.jpg',np.concatenate([np.concatenate(rows[:h]),np.concatenate(rows[h:])],1))
