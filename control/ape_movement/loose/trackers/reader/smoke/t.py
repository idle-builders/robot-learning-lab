import sys,time,json,numpy as np,torch
from pathlib import Path
sys.path[:0]=['control/wbc/worldmodel','.cache/work/worldmodel/reader/smoke']
import reader as R
R.DEV='cpu'; R.BEGAN=time.time(); R.OUT=Path('.cache/work/worldmodel/reader/smoke/out'); R.OUT.mkdir(exist_ok=True)
print(R.NAMES,R.PARENT); print([R.NAMES[f] for f in R.FLIP][:12])
class Eye:
    dim=1024
    def one(s,b): x=torch.from_numpy(np.stack(b)).float()/255; g=x[:,7::14,7::14].reshape(len(b),256,3); return torch.cat([torch.zeros(len(b),1,1024),torch.nn.functional.pad(g,(0,1021))],1)
    def run(s,ims,out,n=128):
        at=0
        for im in ims:
            if at in(1,3000): R.cv2.imwrite(str(R.OUT/f'v{at}.png'),im[...,::-1])
            at+=1
        assert at==len(out),(at,len(out))
# tiny pictures store: encode only shapes (memmap sparse), then real features for a few
o=np.lib.format.open_memmap
D=R.Data(Path('.cache/work/worldmodel/reader/data'),2,Eye()); print('real train/test',(~D.real['test']).sum(),D.real['test'].sum(),'by source test',np.bincount(D.real['source'][D.real['test']]),D.reach)
t=time.time(); D.encode(); print('encode loop',time.time()-t)
hop={'graph_hop':torch.zeros(19,19,dtype=torch.long),'graph_edge':torch.zeros(19,19,dtype=torch.long),'ancestor_mask':torch.eye(19).bool(),'joint_t5embed':torch.zeros(19,768)}
from models.v2.video2pose.model import RefGuidedVideo2PoseModel as M
net=R.Reader(M().state_dict(),hop); B=R.batches(D,'both',0,4)
opt=torch.optim.AdamW(net.parameters(),1e-3)
for i in range(12):
    L=R.losses(net,next(B)); s=L['place']+L['3d']+L['laid']+.3*L['bones']; opt.zero_grad(); s.backward(); opt.step()
    if i%4==0: print({k:round(float(v),3) for k,v in L.items()})
# versions move the answers with the picture: undo and compare
q,X=R.moved(D.painted['px'][3,40],*D.pp[1][3],D.painted['xyz'][3,40]); A,m=D.pp[1][3]; back=q[R.FLIP] if m else q; back=(back-A[:,2])@np.linalg.inv(A[:,:2]).T; print('undo',np.abs(back-D.painted['px'][3,40]).max(),'mirrored',m)
av=R.average(D); s=R.score(D,av); print({k:s[k] for k in('forest','zoo','new_moves','new_clips')})
# perfect answers score zero
it=np.flatnonzero(D.real['test']); ip=np.flatnonzero(D.painted['test']); s=R.score(D,dict(real_uv=D.real['px'][it],painted_xyz=D.painted['xyz'][ip],painted_uv=D.painted['px'][ip])); print('perfect',s['forest']['median'],s['forest']['within10'],s['forest']['swapped'],s['new_moves'],s['painted'][0])
# a perfect 3D pose laid flat: how far from its picture places
P=D.painted; g=lambda x:torch.tensor(np.array(x)).float(); c=np.arange(50); X=g(P['xyz'][c,60]); q=g(P['px'][c,60]); print('flat fit, % of size',float(((R.flat_fit(X,q,torch.ones(50,19))-q).norm(dim=-1)/g(P['size'][c,60])[:,None]).median()*100))
o=R.answer(net,D); print({k:v.shape for k,v in o.items()}); R.score(D,o)
D.fp[0][:]=0
pub=R.published(D,Eye(),net); print({k:v.shape for k,v in pub.items()}); json.dumps(s)
