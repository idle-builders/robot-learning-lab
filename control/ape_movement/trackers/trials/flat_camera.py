# recover each frame's camera from the stored 3D and picture points; how far is a flat (scaled) camera off?
import json,numpy as np
def dlt(X,p):
    m,s=X.mean(0),X.std(); c,t=p.mean(0),p.std(); X=(X-m)/s; q=(p-c)/t; A=[]
    for (x,y,z),(u,v) in zip(X,q): A+=[[x,y,z,1,0,0,0,0,-u*x,-u*y,-u*z,-u],[0,0,0,0,x,y,z,1,-v*x,-v*y,-v*z,-v]]
    P=np.linalg.svd(np.array(A))[2][-1].reshape(3,4)
    P=np.array([[t,0,c[0]],[0,t,c[1]],[0,0,1]])@P@np.block([[np.eye(3)/s,-(m/s)[:,None]],[np.zeros((1,3)),1]]); return P/np.linalg.norm(P[2,:3])
R=[];E=[];F=[]
for d in('set','set2','set3','set4','set5'):
    for p in json.load(open(f'control/ape_movement/videos/sets/{d}/check.json')):
        if not p['keep']: continue
        z=np.load(f'artifacts/ape-movement/painted-clips/{d}/painted/{p["clip"]}.npz'); J=[str(j) for j in z['joints']]
        for t in range(8,97,16):
            X=z['xyz'][t].astype(float); q=z['px'][t].astype(float); P=dlt(X,q); h=X@P[:,:3].T+P[:,3];
            if h[:,2].mean()<0: P=-P; h=-h
            R.append(np.abs(h[:,:2]/h[:,2:]-q).max())
            r3=P[2,:3]; f=np.linalg.norm(np.cross(P[0,:3],r3)); depth=h[:,2]
            hip=[J.index('l_hip'),J.index('r_hip')]; sh=[J.index('l_shoulder'),J.index('r_shoulder')]
            T=np.linalg.norm(X[hip].mean(0)-X[sh].mean(0)); f2=np.linalg.norm(np.cross(P[1,:3],r3)); F.append((f/f2,depth.mean()))
            c=np.array([np.dot(P[0,:3],r3),np.dot(P[1,:3],r3)]); true=np.c_[(q-c)*depth[:,None]/f,depth]; true-=true[hip].mean(0)
            flat=(q-q[hip].mean(0)); s=(flat*true[:,:2]).sum()/(flat**2).sum(); flat=np.c_[flat*s,true[:,2]]
            E.append(np.linalg.norm(flat-true,axis=1)/T*100)
E=np.array(E);print('clips x frames',len(E),'picture error of the recovered camera, px max',max(R),'focal x/y',np.percentile([a for a,_ in F],[0,100]))
print('flat camera error, % of trunk: median',np.median(E).round(1),'95th',np.percentile(E,95).round(1)); print(dict(zip(J,np.median(E,0).round(1))))
