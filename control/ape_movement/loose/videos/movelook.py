import sys,numpy as np,cv2
from pathlib import Path
sys.path.insert(0,'control/wbc/worldmodel')
import plain_ape as A, moves
O=Path('.cache/work/worldmodel/repaint/movelook')
rows=[]
for a in sys.argv[2:]:
    n,m,y=a.split(':')
    A.FPS=1.75
    sys.argv=['x','--species',n,'--move',m,'--out',str(O/a.replace(':','_')),'--frames','8',f'--yaw={y}','--scene','open']
    A.main()
    V=np.load(O/a.replace(':','_')/n/'natural.npy'); z=np.load(O/a.replace(':','_')/n/'truth.npz')
    r=[cv2.resize(v,(300,int(300*v.shape[0]/v.shape[1])),interpolation=cv2.INTER_AREA) for v in V]
    r=np.concatenate(r,1).copy(); cv2.putText(r,a,(5,18),0,.55,(255,255,0),2); rows.append(r)
cv2.imwrite(str(O/'sheet.png') if len(sys.argv)<1 else str(O)+'/'+'sheet.png',np.concatenate(rows)[...,::-1])
