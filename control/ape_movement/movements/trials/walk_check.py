import numpy as np
import sys
R=sys.argv[1]+'/'  # plain_ape.py output directory, all three species
for n in ('chimp','bonobo','gorilla'):
    z=np.load(R+n+'/truth.npz'); J=list(z['joints']); X=z['xyz']; m=z['mask']; g=lambda j:X[:,J.index(j)]
    slip=[]
    for j in ('l_hand','r_hand','l_toe','r_toe'):
        p=g(j); st=p[:,2]<1e-4; d=np.linalg.norm(np.diff(p,axis=0),axis=1)[st[1:]&st[:-1]]; slip.append(d.max()*1000)
    gap=[np.linalg.norm(g(s+'_hand')-g(s+'_toe'),axis=1).min()*100 for s in 'lr']
    acc=np.abs(np.diff(X,2,axis=0)).max((0,2))*1000
    seg=[np.ptp(np.linalg.norm(g(s+a)-g(s+b),axis=1))*1000 for s in 'lr' for a,b in (('_shoulder','_elbow'),('_elbow','_wrist'),('_hip','_knee'),('_knee','_ankle'))]
    print(n,'slip mm',np.round(slip,2),'hand-foot min cm',np.round(gap,1),'largest second difference mm',J[acc.argmax()],round(acc.max(),1),'bone length change mm',round(max(seg),2),'ape touches border',bool(m[:,:,[0,-1]].any() or m[:,[0,-1]].any()),'over ground frac',round(m.mean(),3))
