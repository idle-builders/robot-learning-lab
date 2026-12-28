import sys,imageio.v3 as iio,numpy as np,cv2
rows=[]
for f in sys.argv[2:]:
    F=iio.imread(f);rows.append(np.concatenate([cv2.resize(F[t],(320,181),interpolation=cv2.INTER_AREA) for t in(0,8,24,40,56,88)],1))
iio.imwrite(sys.argv[1],np.concatenate(rows))
