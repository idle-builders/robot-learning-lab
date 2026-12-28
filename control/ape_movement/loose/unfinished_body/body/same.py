"""old movements: every cone equal to the version before"""
import sys, types, importlib.util
import numpy as np
W='control/wbc/worldmodel/'
def load(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
O=load('.cache/work/worldmodel/body/before/plain_ape.py','plain_ape'); MO=load(W+'moves.py','moves_o')
N=load(W+'plain_ape.py','plain_ape'); MN=load(W+'moves.py','moves')
worst=0;c=0
for sp in ('chimp','bonobo','gorilla'):
    qo,qn=O.fit(O.SPECIES[sp])[0],N.fit(N.SPECIES[sp])[0]
    for mv in MN.MOVES:
        for t in (0,.37,1.3,2.9):
            try: a=O.body(O.SPECIES[sp],*MO.skeleton(sp,mv,O.SPECIES[sp],qo,t))
            except (KeyError,SystemExit): continue
            b=N.body(N.SPECIES[sp],*MN.skeleton(sp,mv,N.SPECIES[sp],qn,t))
            assert len(a)==len(b) and [x[7:9] for x in a]==[x[7:9] for x in b]
            for x,y in zip(a,b):
                worst=max(worst,*(np.abs(np.asarray(x[i])-np.asarray(y[i])).max() for i in range(7)))
            c+=1
print('bodies',c,'largest difference m',worst)
