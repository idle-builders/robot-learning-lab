import cv2,numpy as np,os
S='.cache/work/ape-counts';os.makedirs(S,exist_ok=True);B='artifacts/runs/ape0-ape-clips-20261228/read3/'
L=[('biped-run',52),('vertical-jump',155),('leap-onto-crate',104),('leap-onto-crate',121),('scramble-log',18),('scramble-log',35),('scramble-log',52),('scramble-log',69),('scramble-log',86),('scramble-log',104),('forward-roll',18),('forward-roll',69),('getup-back',104),('getup-back',121),('side-tumble',69),('side-tumble',86),('side-tumble',104),('side-tumble',121),('forward-roll',104),('forward-roll',121)]
def fr(p,f):
    c=cv2.VideoCapture(p)
    for _ in range(f):ok,x=c.read()
    return x
lut=(255*(np.arange(256)/255)**.55).astype(np.uint8)
T=[]
for n,f in L:
    A=fr(B+f'look3d/{n}-60fps-189f-s1.mp4',f)[64:784,:1280];b=fr(B+f'data/{n}-60fps-189f-s1.mp4',f)
    print(b.shape)
    h,w=b.shape[:2];z=min(1280/w,720/h);ww,hh=round(w*z),round(h*z);C=np.zeros((720,1280,3),np.uint8);x,y=(1280-ww)//2,(720-hh)//2;C[y:y+hh,x:x+ww]=cv2.resize(b,(ww,hh))
    d=(np.abs(A.astype(int)-C).max(2)>90).astype(np.uint8);d=cv2.morphologyEx(d,cv2.MORPH_OPEN,np.ones((4,4)));ys,xs=np.nonzero(d)
    s=int(min(max(np.ptp(ys),np.ptp(xs))*1.2+20,720));cx,cy=(xs.min()+xs.max())//2,(ys.min()+ys.max())//2
    x0=int(np.clip(cx-s//2,0,1280-s));y0=int(np.clip(cy-s//2,0,720-s))
    t=np.hstack([cv2.resize(cv2.LUT(q[y0:y0+s,x0:x0+s],lut),(960,960),interpolation=cv2.INTER_CUBIC) for q in(A,C)])
    for k in range(1,10):
        for o in(0,960):cv2.line(t,(o+96*k,0),(o+96*k,960),(200,200,200),1);cv2.line(t,(o,96*k),(o+960,96*k),(200,200,200),1)
    cv2.putText(t,f'{n} {f}',(8,40),0,1.2,(0,0,255),3);T.append(t)
for i in range(0,len(T),2):cv2.imwrite(f'{S}/z{i//2}.jpg',np.vstack(T[i:i+2]),[1,88])
