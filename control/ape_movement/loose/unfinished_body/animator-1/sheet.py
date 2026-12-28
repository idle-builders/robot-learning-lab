import cv2,sys,numpy as np
from pathlib import Path
R=Path('artifacts/ape-clips/real-videos')
n,a,b,st,cols,w,out=sys.argv[1],*map(int,sys.argv[2:7]),sys.argv[7]
T=[]
for i in range(a,b+1,st):
    im=cv2.imread(str(R/n/'out/pictures'/f'{i:04d}.png')); im=cv2.resize(im,(w,int(im.shape[0]*w/im.shape[1])),interpolation=cv2.INTER_AREA)
    cv2.putText(im,str(i),(5,28),0,.9,(0,255,255),2); T.append(im)
while len(T)%cols: T.append(np.zeros_like(T[0]))
cv2.imwrite(out,np.vstack([np.hstack(T[k:k+cols]) for k in range(0,len(T),cols)]))
