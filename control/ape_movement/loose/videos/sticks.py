import sys,numpy as np,cv2,imageio.v3 as iio
sys.path.insert(0,'control/wbc/worldmodel'); import plain_ape as A, moves as M
B=[(a+x,a+y) for a in ('l_','r_') for x,y in (('shoulder','elbow'),('elbow','wrist'),('wrist','hand'),('hip','knee'),('knee','ankle'),('ankle','toe'),('shoulder','hip'))]+[('neck','head'),('l_shoulder','r_shoulder'),('l_hip','r_hip')]
rows=[]
for ap,mv in [(a,m) for m in list(M.MOVES)[1:] for a in M.MOVES[m][1][:1 if len(sys.argv)<2 else 3]]:
    s=A.SPECIES[ap]; q,_=A.fit(s); per=M.UPRIGHT[ap][0] if mv=='upright_walk' else M.GALLOP[ap][0] if mv=='gallop' else q[2]/s['speed'] if mv=='carry_walk' else 4.
    r=[]; k=250/ (q[0]+.6*s['trunk'])*.8
    for u in np.linspace(0,1,9)[:8]:
        sk=M.skeleton(ap,mv,s,q,u*per+ (0 if per<4 else .05)); J=sk[0]; c=M.centre(sk); im=np.full((330,330,3),245,np.uint8)
        f=lambda p:(int(165-(p[0]-c[0])*k),int(300-p[2]*k)); cv2.line(im,(0,300),(330,300),(120,140,100),2)
        for a,b in B: cv2.line(im,f(J[a]),f(J[b]),(235,90,20) if a[0]=='l' else (40,110,220) if a[0]=='r' else (60,60,60),4,cv2.LINE_AA)
        cv2.circle(im,f(J['head']),int(.09*s['head']['size']*k),(90,90,90),2,cv2.LINE_AA)
        r.append(im)
    cv2.putText(r[0],f'{ap} {mv}',(6,22),0,.6,(0,0,0),2); rows.append(np.concatenate(r,1))
iio.imwrite('.cache/work/worldmodel/repaint/sticks.png',cv2.resize(np.concatenate(rows),None,fx=.7,fy=.7,interpolation=cv2.INTER_AREA))
