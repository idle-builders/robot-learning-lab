import cv2,numpy as np,glob,os
S='.cache/work/ape-counts';os.makedirs(S,exist_ok=True);B='artifacts/runs/ape0-ape-clips-20261228/read3/'
F=[1,18,35,52,69,86,104,121,138,155,172,189]
def rd(p):
    c=cv2.VideoCapture(p);o={};i=0
    while True:
        ok,f=c.read()
        if not ok:break
        i+=1
        if i in F:o[i]=f
    print(p,i);return o
for p in sorted(glob.glob(B+'look3d/*s1.mp4')):
    n=os.path.basename(p)[:-4];a=rd(p);b=rd(B+f'data/{n}.mp4');T=[]
    for f in F:
        h,w=b[f].shape[:2];L=a[f][64:784,:1280];z=min(1280/w,720/h);ww,hh=round(w*z),round(h*z)
        C=np.zeros((720,1280,3),np.uint8);x,y=(1280-ww)//2,(720-hh)//2;C[y:y+hh,x:x+ww]=cv2.resize(b[f],(ww,hh))
        d=(np.abs(L.astype(int)-C).max(2)>90).astype(np.uint8);d=cv2.morphologyEx(d,cv2.MORPH_OPEN,np.ones((4,4)))
        ys,xs=np.nonzero(d);s=max(np.ptp(ys),np.ptp(xs)*1.0)*1.35+40;s=int(min(s,720))
        cx,cy=(xs.min()+xs.max())//2,(ys.min()+ys.max())//2
        x0=int(np.clip(cx-s//2,0,1280-s));y0=int(np.clip(cy-s//2,0,720-s))
        t=np.hstack([cv2.resize(q[y0:y0+s,x0:x0+s],(700,700),interpolation=cv2.INTER_CUBIC) for q in(L,C)])
        cv2.putText(t,str(f),(8,40),0,1.3,(0,255,255),3);t[-4:]=255;t[:,-4:]=255;T.append(t)
    s=n.split('-60')[0]
    for k in range(3):
        q=T[4*k:4*k+4];cv2.imwrite(f'{S}/{s}_{k}.jpg',np.vstack([np.hstack(q[:2]),np.hstack(q[2:])]),[1,90])
    # side views
    R=np.hstack([cv2.resize(a[f][64:784,1280:],(320,480)) for f in F]);R=np.vstack([R[:,:1920],R[:,1920:]]);cv2.imwrite(f'{S}/{s}_side.jpg',R)
