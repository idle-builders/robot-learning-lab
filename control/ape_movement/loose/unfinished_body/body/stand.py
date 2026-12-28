from look import *
import moves as M
def standing(sp):
    s=A.SPECIES[sp]; q=A.fit(s)[0]
    h,p,feet,hands=M.stand4(s,q)
    if 'thigh_deg' not in s:
        k=s['grip']*s['hand']; arm=.96*(s['arm']+s['fore']); 
        if sp=='baboon': hands={d:(kn,kn+A.unit(np.array([-.30,0,1]))*k) for d,(kn,w) in hands.items()}
        reach=arm+.95*k; lo=(reach-h)/s['trunk']; p=np.arcsin(np.clip(lo,-.9,.95)); x=s['trunk']*np.cos(p)
        hands={d:(kn+[x-s['trunk']*np.cos(q[1]),0,0],w+[x-s['trunk']*np.cos(q[1]),0,0]) for d,(kn,w) in hands.items()}
    J,e,B,mid,top=M.pose(s,[0,0,h],p,feet,hands); e['grip']={}
    if sp=='baboon':
        J['neck']=top+B@[.07*s['trunk'],0,.10*s['trunk']]
    return s,(J,e,B,mid,top)
if __name__=='__main__':
    rows=[]
    for sp in sys.argv[1:]:
        s,sk=standing(sp); P=A.body(s,*sk); J=sk[0]
        z=max(J['head'][2]+.15*s['head']['size'],.3); c=[(J['l_toe'][0]+J['head'][0])/2,0,z/2]; span=max(z,abs(J['head'][0])+.5*s['trunk'])*1.35
        rows.append([shot(P,sp,c,e,span,blend=.021*z,text=f'{sp} {n}') for n,e in (('left',(0,1,.08)),('front quarter',(1,.7,.25)),('front',(1,0,.05)))])
        h=J['l_hand']; f=J['l_toe']
        rows.append([shot(P,sp,h+[0,0,.05*z],(.3,1,.15),s['hand']*1.6,text='hand'),shot(P,sp,h+[0,0,.05*z],(1,.2,.2),s['hand']*1.6,text='hand front'),shot(P,sp,f,(.4,1,.5),s['foot']*1.7,text='foot')])
    sheet(rows,f'.cache/work/worldmodel/body/stand-{sys.argv[1]}.png')
