# strips for looking: painted clip clean above, with our skeleton below, cropped around the ape
import sys,json,numpy as np,cv2,imageio.v3 as iio
D=sys.argv[1]; P=json.load(open(f'{D}/check.json'))
B=[(a+x,a+y) for a in ('l_','r_') for x,y in (('shoulder','elbow'),('elbow','wrist'),('hip','knee'),('knee','ankle'),('shoulder','hip'))]+[('neck','head'),('l_shoulder','r_shoulder'),('l_hip','r_hip')]
rows=[]
for p in P:
    c=p['clip']; F=iio.imread(f'{D}/painted/{c}.mp4'); z=np.load(f'{D}/painted/{c}.npz'); J=[str(j) for j in z['joints']]
    px=z['px']*2; T=(10,24,38,52,66,80,94)
    m=np.argwhere(z['mask'][list(T)].any(0))*2; (y0,x0),(y1,x1)=m.min(0),m.max(0); s=int(max(x1-x0,y1-y0)*1.15); cy,cx=(y0+y1)//2,(x0+x1)//2
    s=min(s,1080); X=int(np.clip(cx-s//2,0,1920-s)); Y=int(np.clip(cy-s//2,0,1080-s)); r=[[],[]]
    for t in T:
        for k in(0,1):
            im=F[t].copy()
            if k:
                for a,b in B: cv2.line(im,*[tuple(int(v) for v in px[t,J.index(q)]) for q in(a,b)],(60,140,255) if a[0]=='l' else (255,60,40) if a[0]=='r' else (255,255,0),5,cv2.LINE_AA)
            r[k].append(cv2.resize(im[Y:Y+s,X:X+s],(270,270),interpolation=cv2.INTER_AREA))
    im=np.concatenate([np.concatenate(q,1) for q in r]); cv2.putText(im,f"{c} {p['move']} {p['view']} {'KEEP' if p['keep'] else 'drop'}",(6,22),0,.65,(255,0,255),2); rows.append(im)
for i in range(0,len(rows),3): iio.imwrite(f'{D}/eye/{i//3:02}.jpg',np.concatenate(rows[i:i+3]))
