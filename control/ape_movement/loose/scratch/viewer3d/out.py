import sys,glob,numpy as np
sys.path.insert(0,'control/wbc/worldmodel')
from joints_look import project,R
for p in glob.glob('.cache/work/worldmodel/read3/**/*.npz',recursive=True):
    z=np.load(p)
    if 'names' not in z.files: continue
    print(p)
    for k in z.files:
        if not k.endswith('_uv'):continue
        q=project(z[k],z[k[:-3]+'_xyz'])
        for f in [1,18,35,52,69,86,104,121,138,155,172,189]:
            o=[R.NAMES[i] for i,(x,y) in enumerate(q[f-1]) if x<0 or y<0 or x>=832 or y>=480]
            if o:print(k[:12],f,o)
