import sys,json,numpy as np; from pathlib import Path
sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]; import reader as R
W=Path('.cache/work/worldmodel/reader'); rep=json.load(open(W/'r1/evidence/reader/report.json')); a=np.load(W/'r1/evidence/reader/answers.npz'); yard=json.load(open(W/'yard.json'))
A={k:rep['score'][k]['per_ape'] for k in('both_0','real_0','painted_0','average')}; A['OpenApePose']=yard['habits fitted']['per_ape']; A['OpenApePose, sides given']=yard['habits fitted, sides given']['per_ape']
clip=np.array([r[0] for r in A['both_0']]); src=np.array([r[1] for r in A['both_0']]); V={k:np.array([np.nan if r[2] is None else r[2] for r in v]) for k,v in A.items()}
f=src==0; C=sorted(set(clip[f])); rnd=np.random.default_rng(0); idx={c:np.flatnonzero(f&(clip==c)) for c in C}
def boot(x,y):
    d=[]
    for _ in range(4000):
        i=np.concatenate([idx[c] for c in rnd.choice(C,len(C))]); d.append(np.nanmedian(V[x][i])/np.nanmedian(V[y][i])-1)
    return np.percentile(d,[2.5,50,97.5]).round(3)*100
print('clips',len(C),{k:round(float(np.nanmedian(v[f])),1) for k,v in V.items()})
for x,y in(('both_0','real_0'),('both_0','OpenApePose'),('both_0','OpenApePose, sides given'),('real_0','OpenApePose, sides given')): print(x,'against',y,'median per ape, % change',boot(x,y),'clips better',sum(np.nanmedian(V[x][idx[c]])<np.nanmedian(V[y][idx[c]]) for c in C))
Y=a['xyz']; it=a['test_painted']; mv=[r['move'] for r in rep['score']['both_0']['painted']]
def scaled(X,Y): s=(X*Y).sum()/(X*X).sum(); return X*s
for k in('published_alone','both_0_painted_xyz','real_0_painted_xyz','painted_0_painted_xyz'):
    X=a[k]; e=[];rot=[]
    for i in range(14):
        x=scaled(X[i,24:],Y[i,24:]); t=np.linalg.norm(Y[i,24:,1]-Y[i,24:,0],axis=-1).mean(); e.append(np.median(np.linalg.norm(x-Y[i,24:],axis=-1)[:,1:])/t*100)
        # best turn and size per frame: is the pose itself right?
        q=[]
        for u,v in zip(X[i,24::4],Y[i,24::4]):
            u0,v0=u-u.mean(0),v-v.mean(0); U,S,Vt=np.linalg.svd(u0.T@v0); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); r=U@D@Vt; s=(S*np.diag(D)).sum()/(u0**2).sum(); q.append(np.median(np.linalg.norm(u0@r*s-v0,axis=-1)))
        rot.append(np.mean(q)/t*100)
    print(k,'3D % of trunk, size matched per clip',np.median(e).round(1),'turned and sized per frame',np.median(rot).round(1),dict(zip([f'{m[:6]}{j}' for j,m in enumerate(mv)],np.round(rot,0).astype(int))))
print('both_0 painted'); [print({k:(round(v,1) if isinstance(v,float) else v) for k,v in r.items()}) for r in rep['score']['both_0']['painted']]
print({k:rep['score'][k]['forest']['joints'] for k in('both_0','real_0')}); print(yard['habits fitted']['forest']['joints'])
# steadiness: do bones keep their length, does the pose jump?
for k in('both_0','real_0','painted_0'):
    X=a[k+'_painted_xyz']; b=[(i,p) for i,p in R.BONE]; L=np.stack([np.linalg.norm(X[:,24:,i]-X[:,24:,p],axis=-1) for i,p in b],-1); print(k,'bone length wander % (sd/mean, median)',round(float(np.median(L.std(1)/L.mean(1))*100),1))
r=np.load(W/'yard.npz')
