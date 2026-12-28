import sys,json,shutil,copy,subprocess,numpy as np,re
from pathlib import Path
R=Path('.');S=Path(sys.argv[1]);D=R/'control/wbc/worldmodel/moves_page'
sys.path.insert(0,str(D));import export as X
W=R/'.cache/work/worldmodel'
# grip: a hand made of small cones bent to an arc around a 5 cm pole, or straight beside it
def arc(deg,r=.05,f=.012,axis=np.array([0,0,1.])):
    a=np.radians(np.linspace(0,deg,12));p=np.stack([np.cos(a),np.sin(a),0*a],1)*(r+f)
    return X.Cones([(p[i],p[i+1],f,f,np.array([0,0,1.]),1.,1.,'','lhand') for i in range(11)])
for deg in (60,150,250,330):print('hand bent',deg,'degrees: lies against',round(X.around(arc(deg),np.arange(11),np.array([[0,0,-1.],[0,0,1.]]),.05)),'gap mm',round(1000*X.from_object(arc(deg),np.arange(11),np.array([[0,0,-1.],[0,0,1.]]),.05),1))
rope=np.array([[0,0,-1.],[0,0,.0],[.3,0,1.]]);print('rope of three points',round(X.around(arc(250),np.arange(11),rope,.05)))
# body put around bare joints against the exact body
for n in ('gorilla-knuckle-walk','chimpanzee-sit-down','bonobo-swing-along','bonobo-climb','gorilla-chest-beat'):
    z=np.load(W/f'movements/{n}.npz');e=[]
    for i in range(0,97,12):
        P=X.dress(X.TABLE[n.split('-')[0]],dict(zip(X.A.JOINTS,z['xyz'][i])));Q=z['cones'][i]
        e.append([max(np.linalg.norm(p[0]-q[:3]),np.linalg.norm(p[1]-q[3:6])) for p,q in zip(P,Q)])
    e=np.array(e);print('dressed',n,'mean cm',round(100*e.mean(),1),'worst cm',round(100*e.max(),1),z['parts'][e.max(0).argmax()])
# gate: a knuckle walk that has everything, then one thing taken away at a time
def make(name,change,clip='set-gorilla00',src='gorilla-knuckle-walk',first=8):
    d=S/'gate'/name;d.mkdir(parents=True,exist_ok=True);(d/'in').mkdir(exist_ok=True);(d/'phys').mkdir(exist_ok=True)
    e=json.loads((W/f'movements/{src}.json').read_text());z=dict(np.load(W/f'movements/{src}.npz'))
    for k in ('xyz','cones'):z[k]=z[k][first:]
    sh=lambda r:[{**c,'pictures':[max(0,c['pictures'][0]-first),c['pictures'][1]-first]} for c in r if c['pictures'][1]>=first]
    e.update(contacts=sh(e['contacts']),balance=sh(e['balance']),marks='marks.json',picture_source=dict(url='https://example.org/test',maker='Test maker',licence='CC BY 4.0',kind='video',real=True));e.pop('physics')
    px,_=X.project(e['camera'],z['xyz'][0]);m=dict(size=[960,544],joints={j:(p+np.random.default_rng(1).normal(0,2,2)).tolist() for j,p in zip(X.A.JOINTS,px)})
    p=json.loads((W/f'moves_physics/{clip}.json').read_text());p['against_published']=['speed 0.66 m/s, published 0.55-0.79 m/s (Ito 2025): inside']
    extra=change(e,z,m,p) or []
    np.savez_compressed(d/'in'/e['motion'],**z);(d/'in/marks.json').write_text(json.dumps(m))
    for q in [e]+extra:(d/'in'/f'{q["id"]}.json').write_text(json.dumps(q))
    if p is not None and not p.get('gone'):
        for q in [e]+extra:(d/'phys'/f'{q["id"]}.json').write_text(json.dumps(p))
    r=subprocess.run([sys.executable,'-B',D/'export.py',d/'in',d/'out',d/'phys'],capture_output=True,text=True);print(f'{name:22}',r.stdout.splitlines()[:1+len(extra)] or r.stderr[-300:],sorted(str(f.relative_to(d/'out')) for f in (d/'out').rglob('*') if f.is_file()))
make('all there',lambda e,z,m,p:None)
make('AI picture',lambda e,z,m,p:e['picture_source'].update(real=False))
make('no licence',lambda e,z,m,p:e['picture_source'].update(licence=''))
make('no physics',lambda e,z,m,p:p.update(gone=1))
make('physics finding',lambda e,z,m,p:p['findings'].append('left hand slides 4 cm while it carries, from 0.2 to 0.3 s'))
make('resting note',lambda e,z,m,p:p['findings'].append('note: left hand stays in the air, 11 cm above the ground and 12 cm from its own body, from 0.4 to 2.0 s'))
make('marks 8 % off',lambda e,z,m,p:m.update(joints={k:[v[0]+20,v[1]] for k,v in m['joints'].items()}))
make('food not there',lambda e,z,m,p:e.update(needs=['food']))
make('same one twice',lambda e,z,m,p:[{**e,'id':'gorilla-knuckle-walk-2'}])
def lift(e,z,m,p):z['cones'][30:60,:,2]+=.04;z['cones'][30:60,:,5]+=.04
make('body lifted 4 cm',lift)
def bare(e,z,m,p):[z.pop(k) for k in ('cones','radii','parts')]
make('joints only',bare)
