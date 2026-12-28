# bones, floor, jumps between frames and a strip of every new movement
import sys,math,numpy as np
sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import plain_ape as A, moves as M
new=sys.argv[1:] or 'carry_walk sit_eat sit_scratch sit_beg forage drink reach_up swagger climb_down arm_hang swing_along rock_back somersault'.split()
seg=[('shoulder','elbow','arm'),('elbow','wrist','fore'),('hip','knee','thigh'),('knee','ankle','shank')]
for n in ('chimp','bonobo','gorilla'):
    s=A.SPECIES[n]; q,_=A.fit(s)
    for m in new:
        S=[M.skeleton(n,m,s,q,t/24) for t in range(97)]
        J={k:np.array([x[0][k] for x in S]) for k in S[0][0]}
        bone=max(np.abs(np.linalg.norm(J[f'{a}_{u}']-J[f'{a}_{v}'],axis=1)-s[l]).max() for a in 'lr' for u,v,l in seg)*100
        hand=max(np.ptp(np.linalg.norm(J[f'{a}_wrist']-J[f'{a}_hand'],axis=1)) for a in 'lr')*100
        top=np.array([x[4] for x in S]);mid=np.array([x[3] for x in S])
        sh=np.abs(np.linalg.norm((J['l_shoulder']+J['r_shoulder'])/2-top,axis=1)).max()*100
        hp=np.abs(np.linalg.norm((J['l_hip']+J['r_hip'])/2-mid,axis=1)).max()*100
        lowest=min(v[:,2].min() for v in J.values())*100
        ac=max((np.linalg.norm(np.diff(v,axis=0),axis=1).max(),k) for k,v in J.items())
        jr=max((np.linalg.norm(np.diff(v,2,axis=0),axis=1).max()*576,k) for k,v in J.items())
        print(f'{n:8}{m:12} bone {bone:4.1f} hand {hand:4.1f} shoulder off {sh:4.1f} hip off {hp:4.1f} lowest {lowest:5.1f} cm  fastest {ac[0]*24:4.1f} m/s {ac[1]}  acc {jr[0]:4.0f} m/s2 {jr[1]}')
