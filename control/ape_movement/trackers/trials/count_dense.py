# count_dense.py clip a b step : overlay+clean pairs, 4 columns
import sys,cv2,numpy as np,os
V='.cache/work/ape-counts';os.makedirs(V,exist_ok=True);B='artifacts/runs/ape0-ape-clips-20261228/read3/'
c,a,b,s=sys.argv[1],*map(int,sys.argv[2:5]);n=c+'-60fps-189f-s1'
uv=np.load(B+'result/evidence/read/joints.npz')[n+'_uv']*1.5+(16,0)
A=cv2.VideoCapture(B+'look/'+n+'.mp4');C=cv2.VideoCapture(B+'data/'+n+'.mp4');T=[];t=0
fr=list(range(a,b+1,s))
allq=uv[[f-1 for f in fr]];sz=max(np.ptp(allq,axis=1).max(),150)*1.45
while 1:
    k,i=A.read();k2,j=C.read()
    if not k:break
    t+=1
    if t in fr:
        q=uv[t-1];m=(q.min(0)+q.max(0))/2;g=500/sz
        M=np.array([[g,0,250-m[0]*g],[0,g,210-m[1]*g]])
        x=cv2.warpAffine(i[64:,:1280],M,(500,420));z=min(1280/832,720/480)
        y=cv2.warpAffine(cv2.warpAffine(j,np.array([[z,0,(1280-832*z)/2],[0,z,0]]),(1280,720)),M,(500,420))
        r=np.concatenate([x,y],0);cv2.putText(r,str(t),(5,30),0,1,(0,255,255),2);r[-3:]=255;r[:,-3:]=255;T.append(r)
while len(T)%4:T.append(T[0]*0)
cv2.imwrite(f'{V}/dense_{c}_{a}.jpg',np.concatenate([np.concatenate(T[i:i+4],1) for i in range(0,len(T),4)]),[1,88])
