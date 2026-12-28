import numpy as np, imageio.v3 as iio
from PIL import Image
R='.cache/work/worldmodel/repaint/apes3/'
V=[]
for n in ('chimp','bonobo','gorilla'):
    z=np.load(R+n+'/truth.npz'); J=list(z['joints']); X=z['xyz']; m=z['mask']; g=lambda j:X[:,J.index(j)]
    slip=[]
    for j in ('l_hand','r_hand','l_toe','r_toe'):
        p=g(j); st=p[:,2]<1e-4; d=np.linalg.norm(np.diff(p,axis=0),axis=1)[st[1:]&st[:-1]]; slip.append(d.max()*1000)
    gap=[np.linalg.norm(g(s+'_hand')-g(s+'_toe'),axis=1).min()*100 for s in 'lr']
    acc=np.abs(np.diff(X,2,axis=0)).max((0,2))*1000
    seg=[np.ptp(np.linalg.norm(g(s+a)-g(s+b),axis=1))*1000 for s in 'lr' for a,b in (('_shoulder','_elbow'),('_elbow','_wrist'),('_hip','_knee'),('_knee','_ankle'))]
    head=X[:,J.index('head'),2]
    print(n,'slip mm',np.round(slip,2),'hand-foot min cm',np.round(gap,1),'worst jerk',J[acc.argmax()],round(acc.max(),1),'bone length change mm',round(max(seg),2),'ape touches border',bool(m[:,:,[0,-1]].any() or m[:,[0,-1]].any()),'over ground frac',round(m.mean(),3))
    V.append(np.load(R+n+'/photo.npy'))
iio.imwrite(R+'walks.mp4',np.concatenate(V,1)[:, :, :],fps=16,codec='libx264',quality=8,macro_block_size=8)
i=[0,4,8,12]
Image.fromarray(np.concatenate([np.concatenate([np.asarray(Image.fromarray(v[k]).resize((500,288))) for k in i],1) for v in V])).save(R+'walks.png')
