# Pass the earlier plain_ape.py (git show 83614efb6^:control/wbc/worldmodel/plain_ape.py) as argument.
import sys, math, importlib.util, numpy as np, torch, cv2, imageio.v3 as iio
from pathlib import Path
sys.path.insert(0,'control/ape_movement/movements'); import gorilla_check as G
def mod(p,n): s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
new=G.A; old=mod(sys.argv[1],'old'); dev='mps'; W,H=832,480; f=W*50/36; N=24
t,P=G.load(Path('.cache/work/worldmodel/gorilla-data/MT4.csv')); hip=(P['LHip']+P['RHip'])/2; v=np.polyfit(t,hip[:,0],1)[0]; k0,_=G.stance(t[:-1],P['LFoot'][:-1],v); n=len(t)-1
ground=np.percentile(np.concatenate([P[a+b][:,2] for a in 'LR' for b in ('Foot','Hand')]),5); sc=.665/.679
BONES=[(s+a,s+b) for s in 'LR' for a,b in (('Shoulder','Elbow'),('Elbow','Wrist'),('Wrist','Hand'),('Hip','Knee'),('Knee','Ankle'),('Ankle','Foot'),('Shoulder','Hip'),('Ear','Shoulder'))]+[('LShoulder','RShoulder'),('LHip','RHip'),('LEar','Nose')]
def real(ph):
    i=(k0+ph*n)%n; a=int(i); u=i-a; q={k:(x[a]*(1-u)+x[a+1]*u) for k,x in P.items()}; h=(q['LHip']+q['RHip'])/2
    return {k:(x-[h[0],np.mean(hip[:,1]),ground])*sc for k,x in q.items()}
out=[]
sets=[(m,)+m.fit(m.SPECIES['gorilla']) for m in (old,new)]
for i in range(N*2):
    ph=i/N%1; row=[]
    for name,(m,q,rep) in zip(('Before','After'),sets):
        s=m.SPECIES['gorilla']; T=q[2]/s['speed']; tt=ph*T; sk=m.skeleton(s,q,tt); size=1.02; x0=s['speed']*tt
        look=np.array([x0+.33,0,.50]); w=m.R(90); eye=look+np.array([0,1,0])*3.6*size+[0,0,.12]; cam=m.camera(eye,look)
        if i<N:
            shape=m.Shape(m.body(s,*sk),.021*size,dev); J=np.array([sk[0][j] for j in m.JOINTS]); px,z=m.project(cam,J,f); g=.3*size*f/z.min()
            D,nor,part=m.render(shape,cam,(px[:,0].min()-g,px[:,0].max()+g,px[:,1].min()-g,px[:,1].max()+g),f,z.min()-.6*size,z.max()+.6*size,dev)
            sh=(.35+.6*np.clip(nor@(np.array([.3,.5,.8])/.99),0,1)); im=np.where(np.isfinite(D),sh*215,238).astype(np.uint8); im=np.repeat(im[...,None],3,2).copy()
            y=int(m.project(cam,np.array([[x0,0,0]]),f)[0][0,1]); im[y:y+2]=(120,140,100)
            r=real(ph);
            for a,b in BONES:
                p=m.project(cam,np.array([r[a]+[x0,0,0],r[b]+[x0,0,0]]),f)[0].round().astype(int); cv2.line(im,tuple(map(int,p[0])),tuple(map(int,p[1])),(235,90,20) if 'R' not in (a[0],b[0]) else (40,110,220),4,cv2.LINE_AA)
            cv2.putText(im,name+': our gorilla (grey), real male (lines)',(14,30),cv2.FONT_HERSHEY_SIMPLEX,.75,(20,20,20),2,cv2.LINE_AA)
            row.append(im)
    out.append(np.concatenate(row,1) if row else out[i-N])
R='.cache/work/worldmodel/repaint/'; Path(R).mkdir(exist_ok=True,parents=True); iio.imwrite(R+'gorilla-before-after.mp4',np.array(out),fps=16,codec='libx264',quality=9,macro_block_size=8)
iio.imwrite(R+'g40.png',np.concatenate([out[k] for k in (0,6,12,18)]))
