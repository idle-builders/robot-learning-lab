"""cut_out_on_white.py CLIP FRAME X0 Y0 X1 Y1 OUT.png [cx cy r]: ape on white; optional soft patch darkened to the coat."""
import os; os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1'
import sys; sys.path.insert(0,'control/wbc/agility')
import ape_track as tr, imageio.v3 as iio, numpy as np, cv2
from PIL import Image
c,k,*b=sys.argv[1:7]; out=sys.argv[7]; k=int(k)
v=iio.imread(c); lo=max(0,k-1); fr=[f for f in v[lo:k+2]]
g=tr.sam_track(fr,k-lo,np.array(b,float),'mps')[k-lo]; im=fr[k-lo].astype(np.float32)
if len(sys.argv)>8:
    x,y,r=map(float,sys.argv[8:11]); yy,xx=np.mgrid[:im.shape[0],:im.shape[1]]; w=np.clip(1.6-np.hypot(xx-x,yy-y)/r,0,1)[...,None]
    L=im.mean(-1,keepdims=True); im=im*(1-w)+w*(im*.35+L*.0+np.array([8,8,9]))*np.minimum(1,60/np.maximum(L*.35+8,1))
a=cv2.GaussianBlur(g.astype(np.float32),(0,0),.8)[...,None]; im=(im*a+255*(1-a)).clip(0,255).astype(np.uint8)
ys,xs=np.where(g); print(xs.min(),xs.max(),ys.min(),ys.max(),g.sum())
Image.fromarray(im[max(0,ys.min()-10):ys.max()+10,max(0,xs.min()-10):xs.max()+10]).save(out)
