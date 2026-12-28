"""Green-screen version of a plain ape: green ground and sky, each body part its own colour, shaded."""
import sys, numpy as np, torch
sys.path.insert(0,'control/wbc/worldmodel')
import plain_ape as A
R='.cache/work/worldmodel/repaint/apes3/'; n='chimp'; s=A.SPECIES[n]; q,_=A.fit(s)
d=np.load(R+n+'/depth.npy').astype(float); m=np.load(R+n+'/truth.npz')['mask']; ph=np.load(R+n+'/photo.npy')
size=q[0]+s['trunk']*np.sin(q[1])+.25; f=A.W*50/36; az=-70; scale=None; out=[]
C=dict(trunk=(60,90,230),head=(240,220,60),larm=(230,50,50),rarm=(130,20,20),lleg=(240,130,30),rleg=(130,60,10),lhand=(240,60,220),rhand=(120,20,110),lfoot=(60,220,230),rfoot=(20,110,120))
for i in range(A.N):
    t=i/A.FPS; sk=A.skeleton(s,q,t); P=A.body(s,*sk); names=[p[7] for p in P]; G=list(dict.fromkeys(names))
    w=A.R(-az); look=np.array([s['speed']*t+.30*s['trunk']+.1,0,.52*size]); eye=look+np.array([np.cos(w),np.sin(w),0])*3.4*size+[0,0,.35*size]; cam=A.camera(eye,look)
    yy,xx=np.mgrid[0:A.H,0:A.W]; ray=np.stack([(xx+.5-A.W/2)/f,-(yy+.5-A.H/2)/f,-np.ones_like(xx,float)],-1)@cam[1].T
    if scale is None:
        g=(~m[i])&(ray[...,2]<-.1); scale=np.median(d[i][g]*(-eye[2]/ray[...,2][g])); print('scale',scale)
    X=(eye+ray*(scale/np.maximum(d[i],1))[...,None])[m[i]]
    v=X[:,None]-np.array([p[0] for p in P]); ax=np.array([p[1]-p[0] for p in P]); L=np.maximum((ax**2).sum(1),1e-9)
    h=np.clip((v*ax).sum(-1)/L,0,1); D=np.linalg.norm(v-h[...,None]*ax,axis=-1)-(np.array([p[2] for p in P])*(1-h)+np.array([p[3] for p in P])*h)
    k=D.argmin(1); J=sk[0]
    # part names: limbs are named groups; the rest by which joint they are nearest to
    def lab(p):
        if p[7] in C: return p[7]
        c=(p[0]+p[1])/2; near=min((('head','head'),('neck','trunk'),('l_hand','lhand'),('r_hand','rhand'),('l_ankle','lfoot'),('r_ankle','rfoot'),('l_toe','lfoot'),('r_toe','rfoot'),('l_shoulder','trunk'),('r_shoulder','trunk'),('l_hip','trunk'),('r_hip','trunk')),key=lambda a:np.linalg.norm(J[a[0]]-c)); return near[1]
    col=np.array([C[lab(p)] for p in P],float)
    im=np.full((A.H,A.W,3),(0,177,64),np.uint8); im[m[i]]=(col[k]*(ph[i][m[i]][:,:1]/255.*.7+.35)).clip(0,255); out.append(im)
out=np.array(out,np.uint8); np.save(R+'guides/chimp_key.npy',out)
from PIL import Image
g=[np.load(R+f'guides/{x}_ground.npy')[12] for x in ('chimp','bonobo','gorilla')]
Image.fromarray(np.concatenate([np.concatenate([out[12],np.repeat(g[0][...,None],3,2)],1),np.concatenate([np.repeat(x[...,None],3,2) for x in g[1:]],1)])).save('.cache/work/worldmodel/repaint/guides3.png')
