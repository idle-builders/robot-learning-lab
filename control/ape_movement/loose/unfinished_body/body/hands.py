from look import *
import sys
def arm(sp,side,kn,wr,grip,kind='hand'):
    """only hand and forearm"""
    s=A.SPECIES[sp]; sg=1 if side=='l' else -1
    J={side+'_wrist':np.asarray(wr,float),side+'_hand':np.asarray(kn,float)}
    p=A.paw_pose(s,side,'hand',J,np.eye(3),grip)
    d=A.unit(J[side+'_wrist']-J[side+'_hand']); w=J[side+'_wrist']; r=s['r']['fore']
    return [(*c[:5],*c[5:],'pawh',side+'hand') for c in A.paw_cones(s,side,'hand',p,r[1])]+[(w,w+d*.6*s['fore'],r[1],r[0],np.array([.3,.4,.5]),1,1,'f',side+'arm')],p
if __name__=='__main__':
    rows=[]
    for sp in sys.argv[1:] or ['chimp']:
        s=A.SPECIES[sp]; hl=s['hand']; R_=.16*hl
        def views(kn,wr,g,poles,c,name):
            P,p=arm(sp,'l',kn,wr,g)
            return [shot(P,sp,c,e,hl*1.5,poles=poles,blend=.004,text=f'{sp} {name} {n}') for n,e in (('from palm side',(1,.25,.15)),('along pole',(.02,.02,1) if name!='hang' else (0,1,.02)),('from fingers',(-.2,1,.2)))]
        at=np.zeros(3)
        kn,wr=A.grip_hand(s,at,(0,0,1),R_,(-1,0,0),(0,-1,0)); g=dict(how='hold',at=at,along=(0,0,1),radius=R_)
        pole=[((0,0,-1),(0,0,1),R_)]
        rows.append(views(kn,wr,g,pole,at,'pole'))
        kn,wr=A.grip_hand(s,at,(0,1,0),.13*hl,(-1,0,0),(0,0,1),'hook'); g=dict(how='hook',at=at,along=(0,1,0),radius=.13*hl)
        rows.append(views(kn,wr,g,[((0,-1,0),(0,1,0),.13*hl)],at-[0,0,.2*hl],'hang'))
    sheet(rows,f'.cache/work/worldmodel/body/hands-{"-".join(sys.argv[1:] or ["chimp"])}.png')
