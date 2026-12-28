# Historical GLB inspection, only inside the download sandbox.
import json,struct,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
A='apes/'  # under DIR in shared/locked.sh movements/trials/ct_bones.py inspect DIR
def glb(f):
    b=open(A+f+'.glb','rb').read(); k=struct.unpack('<I',b[12:16])[0]; g=json.loads(b[20:20+k]); B=b[28+k:]
    def acc(i):
        a=g['accessors'][i]; v=g['bufferViews'][a['bufferView']]; dt={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']]; n={'SCALAR':1,'VEC3':3}[a['type']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); st=v.get('byteStride')
        if st and st!=np.dtype(dt).itemsize*n: return np.ndarray((a['count'],n),dt,B,o,(st,np.dtype(dt).itemsize)).copy()
        return np.frombuffer(B,dt,a['count']*n,o).reshape(-1,n)
    V,F,o=[],[],0
    for m in g['meshes']:
        for p in m['primitives']:
            v=acc(p['attributes']['POSITION']); V.append(v); F.append(acc(p['indices']).reshape(-1,3).astype(np.int64)+o); o+=len(v)
    return np.concatenate(V).astype(float),np.concatenate(F)
def parts(f):
    V,F=glb(f); _,inv=np.unique(np.round(V,3),axis=0,return_inverse=True); inv=inv.ravel(); n=inv.max()+1; e=inv[F]
    c=connected_components(coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,2]])),(n,n)),directed=False)[1][inv]
    out=[]
    for k in np.flatnonzero(np.bincount(c)>300):
        P=V[c==k]; m=P.mean(0); w,U=np.linalg.eigh(np.cov((P-m).T)); q=(P-m)@U; out.append((np.ptp(q[:,2]),np.ptp(q[:,1]),np.ptp(q[:,0]),len(P),P,m,U[:,2]))
    return sorted(out,key=lambda x:-x[0])
if __name__=='__main__':
    for n,f in dict(chimp='ce2e42392cca4c4c8a45412a683e9859',bonobo='4f39586c99d544c7a7b7e4cabe14cc0b',gorilla='fee2fd28c0464477b26fb471d26fa04c').items():
        L=parts(f); print(n,len(L));
        for x in L[:16]: print('   length %4.0f width %4.0f x %4.0f  points %6d  centre'%x[:4],x[5].round())
