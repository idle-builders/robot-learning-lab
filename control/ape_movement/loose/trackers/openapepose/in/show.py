import numpy as np, cv2, imageio.v3 as iio
D='.cache/work/worldmodel/openapepose/'; R='.cache/work/worldmodel/repaint/'
B=[('head','neck'),('neck','l_shoulder'),('l_shoulder','l_elbow'),('l_elbow','l_wrist'),('neck','r_shoulder'),('r_shoulder','r_elbow'),('r_elbow','r_wrist'),('neck','hip'),('hip','l_knee'),('l_knee','l_ankle'),('hip','r_knee'),('r_knee','r_ankle'),('nose','head')]
rows=[]
for a in ('chimp','bonobo','gorilla'):
    r=[]
    for k in ('render','painted1'):
        z=np.load(D+f'out/{a}-{k}.npz'); N=list(z['names']); v=iio.imread(D+f'in/{a}-{k}.mp4'); i=40; im=v[i].copy(); u=im.shape[1]/960
        for p,q in B:
            c=(255,120,30) if 'l_' in p+q else (60,150,255) if 'r_' in p+q else (255,255,255); cv2.line(im,tuple(int(x) for x in z['px'][i,N.index(p)]),tuple(int(x) for x in z['px'][i,N.index(q)]),c,int(3*u),cv2.LINE_AA)
        r.append(cv2.resize(im,(960,544)))
    rows.append(np.concatenate(r,1))
iio.imwrite(R+'g44.png',np.concatenate(rows))
