# OpenApePose on the centre frames of the held-back real apes, scored like the reader; its marking habits towards each source fitted on training apes
import sys,json,numpy as np,cv2,imageio.v3 as iio; from pathlib import Path
sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]; import reader as R; from variety import find
P=Path('.cache/work/worldmodel/openapepose'); W=Path('.cache/work/worldmodel/reader')
D=R.Data(W/'data'); r=D.real; te=np.flatnonzero(r['test']); tr=np.flatnonzero(~r['test']); tr=np.random.default_rng(0).permutation(tr)[:500]; use=np.r_[te,tr]
wanted=np.zeros(len(r['test']),bool); wanted[use]=True
cuts={i:cv2.resize(F[R.LONG//2],(384,384)) for i,F in D.videos(wanted)}
(P/'in').mkdir(parents=True,exist_ok=True)
for a in range(0,len(use),500):
    n=f'yard{a//500}'
    if not (P/f'in/{n}.mp4').exists():
        F=[];B=[]
        for i in use[a:a+500]:
            F.append(cuts[i]); q=r['px'][i]*384; lo,hi=np.nanmin(q,0),np.nanmax(q,0); g=.1*(hi-lo).max(); B.append(np.clip([*(lo-g),*(hi+g)],0,383))
        iio.imwrite(P/f'in/{n}.mp4',np.array(F),fps=10,codec='libx264',quality=10,macro_block_size=8); np.save(P/f'in/{n}.npy',np.array(B))
    find([n],P,Path('control/ape_movement/videos'))
Z=[np.load(P/f'out/yard{a//500}.npz') for a in range(0,len(use),500)]; names=[str(n) for n in Z[0]['names']]; print(names)
q=np.concatenate([z['px'] for z in Z])/384; U=np.full((len(use),R.N,2),np.nan)
for j,n in enumerate(R.NAMES):
    k={'hips':'hip'}.get(n,n)
    if k in names: U[:,j]=q[:,names.index(k)]
def habit(U,px,h): 
    t=U[:,1:2]-U[:,:1]; b=U-U[:,[max(p,0) for p in R.PARENT]]; return U+h[None,:,:1]*np.nan_to_num(t)+h[None,:,1:]*np.nan_to_num(b)
n=len(te); H=np.zeros((2,R.N,2)); C=U.copy()
for s in(0,1):
    m=np.flatnonzero(r['source'][tr]==s)+n; px=r['px'][use[m]]
    # sides first: the finder names them at random
    V=U[m]; f=np.where((np.nansum(np.linalg.norm(V[:,R.FLIP]-px,axis=-1),1)<np.nansum(np.linalg.norm(V-px,axis=-1),1))[:,None,None],V[:,R.FLIP],V)
    for j in range(1,R.N):
        t=f[:,1]-f[:,0]; b=f[:,j]-f[:,max(R.PARENT[j],0)]; e=px[:,j]-f[:,j]; ok=np.isfinite(e).all(1)&np.isfinite(t).all(1)
        if ok.sum()<30: continue
        bb=np.nan_to_num(b)
        A=np.stack([t[ok].ravel(),bb[ok].ravel()],1); y=e[ok].ravel()
        for _ in range(20): w=1/np.maximum(np.abs(y-A@H[s,j]),.01); H[s,j]=np.linalg.lstsq(A*w[:,None]**.5,y*w**.5,rcond=1e-6)[0]
    k=r['source'][te]==s; C[:n][k]=habit(U[:n][k],None,H[s])
X=np.broadcast_to(D.painted['xyz'][:1,:1],(14,len(R.WHEN),R.N,3)); res={}
for name,V in(('raw',U[:n]),('habits fitted',C[:n])):
    s=R.score(D,dict(real_uv=V,painted_xyz=X)); res[name]={k:s[k] for k in('forest','zoo','per_ape')}
    px=r['px'][te]; G=np.where((np.nansum(np.linalg.norm(V[:,R.FLIP]-px,axis=-1),1)<np.nansum(np.linalg.norm(V-px,axis=-1),1))[:,None,None],V[:,R.FLIP],V)
    s2=R.score(D,dict(real_uv=G,painted_xyz=X)); res[name+', sides given']={k:s2[k] for k in('forest','zoo','per_ape')}
for k,v in res.items(): print(k,{a:{b:(round(c,1) if not isinstance(c,dict) else {x:round(y,1) for x,y in c.items()}) for b,c in v[a].items()} for a in('forest','zoo')})
json.dump(res,open(W/'yard.json','w')); np.savez(W/'yard.npz',raw=U[:n],fitted=C[:n])
