import sys; sys.path[:0]=['control/wbc/worldmodel','.cache/work/worldmodel/body']
import numpy as np, plain_ape as A
def cover(sp,how,frac,back=None,limb='hand',closed=1):
    s=A.SPECIES[sp]; R_=frac*s[limb]; at=np.zeros(3); g=dict(how=how,at=at,along=(0,1,0),radius=R_,closed=closed)
    if limb=='hand':
        kn,wr=A.grip_hand(s,at,(0,1,0),R_,(-1,0,0),(0,0,1),how); J=dict(l_wrist=wr,l_hand=kn)
        C=A.paw_cones(s,'l','hand',A.paw_pose(s,'l','hand',J,np.eye(3),g),s['r']['fore'][1]*.8)
    else:
        ba,an=A.grip_foot(s,at,(0,1,0),R_,(-1,0,0),(0,0,1)); J=dict(l_ankle=an,l_toe=ba)
        C=A.paw_cones(s,'l','foot',A.paw_pose(s,'l','foot',J,np.eye(3),g,np.eye(3)),0)
    c=[np.array([x[i] for x in C]) for i in range(7)]
    g,d,_,_=A.lying(c[0],c[1],c[4],c[2],c[3],c[5],c[6],at,np.array([0,1.,0]),R_)
    return d,1000*g
if __name__=='__main__':
    fr=(.06,.1,.14,.18,.22,.28,.35)
    for sp in A.SPECIES:
        for how,limb in (('hold','hand'),('hook','hand'),('hold','foot')): print(sp,how,limb,*(f'{cover(sp,how,f,limb=limb)[0]:.0f}/{cover(sp,how,f,limb=limb)[1]:.0f}@{A.best_place(sp,limb,how,f):.2f}' for f in fr))
