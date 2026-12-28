import sys, math
sys.path.insert(0,'control/wbc/worldmodel')
import numpy as np, torch, cv2
import plain_ape as A
dev='mps' if torch.backends.mps.is_available() else 'cpu'
def col(sp):
    c=A.natural(sp); return np.array([np.array(c[k])*.62+np.array([150,140,125])*.38 for k in A.PARTS])
def shot(P,sp,look,eye,span,size=520,blend=.012,poles=(),up=(0,0,1),text=''):
    """picture of a body from direction eye, span metres wide around look"""
    A.W=A.H=size; A.CX=A.CY=.5
    look=np.asarray(look,float); e=A.unit(np.asarray(eye,float)); dist=8*span
    z=e; x=A.unit(np.cross(up,z)); cam=(look+e*dist,np.stack([x,np.cross(z,x),z],1)); f=size*8
    D,n,lab=A.render(A.Shape(P,blend,dev),cam,(0,size,0,size),f,dist-span*1.5,dist+span*1.5,dev)
    img=np.full((size,size,3),205.)
    light=A.unit(cam[1]@np.array([-.45,.65,.6]))
    ok=np.isfinite(D); img[ok]=(col(sp)[lab]*(.38+.72*np.clip(n@light,0,1))[...,None])[ok]
    best=np.where(ok,D,np.inf)
    if poles:
        K=[(np.asarray(a,float),np.asarray(b,float),r,r,np.array([0,1.,0]) if abs(A.unit(np.asarray(b,float)-np.asarray(a,float))[1])<.9 else np.array([1.,0,0]),1,1,f'p{i}','trunk') for i,(a,b,r) in enumerate(poles)]
        D2,n2,_=A.render(A.Shape(K,.001,dev),cam,(0,size,0,size),f,dist-span*1.5,dist+span*1.5,dev)
        o=D2<best; img[o]=(np.array([188,150,96])*(.38+.72*np.clip(n2@light,0,1))[...,None])[o]
    img=img.clip(0,255).astype(np.uint8)[...,::-1].copy()
    cv2.putText(img,text,(8,22),0,.55,(20,20,20),1,cv2.LINE_AA); return img
def sheet(rows,path): cv2.imwrite(path,np.vstack([np.hstack(r) for r in rows])); print(path)
