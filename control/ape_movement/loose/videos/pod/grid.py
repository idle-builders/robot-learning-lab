"""grid.py OUT.png FRAME name... : labelled stills of pod/out clips, two per row"""
import sys, imageio.v3 as iio, numpy as np
from PIL import Image, ImageDraw, ImageFont
R='.cache/work/worldmodel/repaint/pod/out/'; F=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',26); T=[]
for n in sys.argv[3:]:
    n,_,k=n.partition('@'); v=iio.imread(R+n+'.mp4'); f=v[min(int(k or sys.argv[2]),len(v)-1)]
    im=Image.fromarray(f).resize((960,544),3); d=ImageDraw.Draw(im); d.rectangle((0,0,340,34),fill='black'); d.text((8,3),n+' '+k,font=F,fill='white'); T.append(np.asarray(im))
if len(T)%2: T.append(T[0]*0)
Image.fromarray(np.concatenate([np.concatenate(T[i:i+2],1) for i in range(0,len(T),2)])).save(sys.argv[1])
