import sys,numpy as np
sys.path[:0]=['control/ape_movement/shared','control/ape_movement/movements']; import plain_ape as A, moves as M
B=[(a+x,a+y) for a in('l_','r_') for x,y in(('shoulder','elbow'),('elbow','wrist'),('wrist','hand'),('hip','knee'),('knee','ankle'),('ankle','toe'))]
for ap in('chimp','bonobo','gorilla'):
    s=A.SPECIES[ap]; q,_=A.fit(s)
    for mv in('sit_down','sit_eat','sit_scratch','sit_beg','rock_back'):
        L=[];low=9;sh=0
        for t in np.linspace(0,4,41):
            sk=M.skeleton(ap,mv,s,q,t); J=sk[0]; L.append([np.linalg.norm(J[a]-J[b]) for a,b in B]); low=min(low,min(J[k][2] for k in J)); sh=max(sh,np.abs(np.array([np.linalg.norm(J[x+'shoulder']-J[x+'hip']) for x in('l_','r_')])).max()-s['trunk'])
        J=M.skeleton(ap,mv,s,q,2.2 if mv=='sit_down' else .05)[0]; h=(J['l_hip']+J['r_hip'])/2;t=np.linalg.norm(J['neck']-h);k,a,hh=J['l_knee'],J['l_ankle'],J['l_hip']
        print(ap,mv,'foot',round((a[0]-h[0])/t,2),'knee above',round((k[2]-h[2])/t,2),'angle',round(np.degrees(np.arccos(((hh-k)@(a-k))/np.linalg.norm(hh-k)/np.linalg.norm(a-k)))),'bone change',np.ptp(np.array(L),0).max().round(4),'lowest',round(low,3),'trunk stretch',round(sh,3))
