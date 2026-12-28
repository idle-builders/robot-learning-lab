import sys,cv2,numpy as np,glob,os
V='.cache/work/ape-counts';os.makedirs(V,exist_ok=True);B='artifacts/runs/ape0-ape-clips-20261228/read3/'
Z=np.load(B+'result/evidence/read/joints.npz')
fr=np.linspace(0,188,12).round().astype(int)
for f in sorted(glob.glob(B+'look/*-60fps-*.mp4')):
    n=os.path.basename(f)[:-4]; uv=Z[n+'_uv']
    def load(p):
        c=cv2.VideoCapture(p);o={};t=0
        while 1:
            k,i=c.read()
            if not k:return o,t
            if t in fr:o[t]=i
            t+=1
    A,na=load(f);C,nc=load(B+'data/'+n+'.mp4')
    h,w=C[0].shape[:2]; z=min(1280/w,720/h);dx,dy=(1280-w*z)/2,(720-h*z)/2
    if f.endswith('hops-60fps-189f-s1.mp4'):print(w,h)
    print(n,na,nc)
    rows=[]
    for t in fr:
        q=uv[t]*z+(dx,dy);lo,hi=q.min(0),q.max(0);c=(lo+hi)/2
        bw=max((hi-lo)[0],(hi-lo)[1]*1.17,150)*1.4;g=700/bw
        M=np.array([[g,0,350-c[0]*g],[0,g,300-c[1]*g]])
        a=cv2.warpAffine(A[t][64:,:1280],M,(700,600),flags=cv2.INTER_AREA if g<1 else cv2.INTER_CUBIC)
        base=cv2.warpAffine(C[t],np.array([[z,0,dx],[0,z,dy]]),(1280,720))
        b=cv2.warpAffine(base,M,(700,600),flags=cv2.INTER_CUBIC)
        s=cv2.resize(A[t][64:,1280:],(400,600))
        r=np.concatenate([a,b,s],1);r[-3:]=255
        cv2.putText(r,str(t+1),(8,40),0,1.3,(0,255,255),3);rows.append(r)
    for i in range(0,12,2):cv2.imwrite(f'{V}/{n.split("-60")[0]}_{i//2+1}.jpg',np.concatenate(rows[i:i+2]),[1,88])
