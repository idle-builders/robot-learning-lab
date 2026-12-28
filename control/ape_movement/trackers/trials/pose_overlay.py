# Three-species OpenApePose comparison on the original fin4 renders and painted1 clips.
import numpy as np, cv2, imageio.v3 as iio
D='.cache/work/worldmodel/openapepose/'; R='.cache/work/worldmodel/repaint/'; S=['shoulder','elbow','wrist']; L=['knee','ankle']; out=[]
for a in ('chimp','bonobo','gorilla'):
    z=np.load(D+f'out/{a}-painted1.npz'); N=list(z['names']); t=np.load(R+f'fin4/{a}/truth.npz'); J=list(t['joints']); v=iio.imread(D+f'in/{a}-painted1.mp4'); o=[]
    for i in range(8,97):
        im=v[i].copy(); q=lambda j:tuple(int(x) for x in z['px'][i,N.index(j)]); p=lambda j:t['px'][i,J.index(j)]*2; c=lambda x:tuple(int(k) for k in x)
        hip=(p('l_hip')+p('r_hip'))/2; sh=(p('l_shoulder')+p('r_shoulder'))/2; qs=((z['px'][i,N.index('l_shoulder')]+z['px'][i,N.index('r_shoulder')])/2)
        for col,seg in (((40,230,90),[(c(sh),c(hip))]+[(c(p(s+x)),c(p(s+y))) for s in('l_','r_') for x,y in(('shoulder','elbow'),('elbow','wrist'),('knee','ankle'))]+[(c(hip),c(p(s+'knee'))) for s in('l_','r_')]),
                        ((255,60,160),[(c(qs),q('hip'))]+[(q(s+x),q(s+y)) for s in('l_','r_') for x,y in(('shoulder','elbow'),('elbow','wrist'),('knee','ankle'))]+[(q('hip'),q(s+'knee')) for s in('l_','r_')])):
            for x,y in seg: cv2.line(im,x,y,col,7,cv2.LINE_AA)
        im=cv2.resize(im,(960,544),interpolation=cv2.INTER_AREA); cv2.putText(im,a+':  green = our joints,  pink = found by the ape model',(14,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA); o.append(im)
    out.append(np.array(o))
iio.imwrite(R+'ape-model-check.mp4',np.concatenate(out,1),fps=24,codec='libx264',quality=8,macro_block_size=8)
