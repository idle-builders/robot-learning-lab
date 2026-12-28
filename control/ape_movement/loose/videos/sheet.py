import numpy as np,cv2,sys
R=sys.argv[1]; rows=[]
for n in sys.argv[2:]:
    d=np.load(f'{R}/{n}/depth.npy'); t=np.load(f'{R}/{n}/truth.npz'); J=list(t['joints']); r=[]
    B=[(a,b) for s in 'lr' for a,b in (('shoulder','elbow'),('elbow','wrist'),('wrist','hand'),('hip','knee'),('knee','ankle'),('ankle','toe'))]
    for f in (0,4,8,12):
        im=cv2.cvtColor(d[f],cv2.COLOR_GRAY2BGR); p=t['px'][f]
        for s,c in (('l',(0,160,255)),('r',(255,120,0))):
            for a,b in B: cv2.line(im,*[tuple(map(int,p[J.index(s+'_'+q)])) for q in (a,b)],c,3)
        for i,q in enumerate(p): cv2.circle(im,tuple(map(int,q)),5,(0,255,0) if t['visible'][f][i] else (0,0,255),-1)
        r.append(cv2.resize(im,(480,277)))
    rows.append(np.hstack(r))
cv2.imwrite(f'{R}/sheet.png',np.vstack(rows))
