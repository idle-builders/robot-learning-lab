import json,cv2,numpy as np,glob
S='.cache/work/worldmodel/repaint/set5/'; J=json.load(open(S+'in/jobs.json'))
try: m={o['name']:o['mean'] for o in json.load(open(S+'pictures/check.json'))}
except Exception: m={}
rows=[]
for j in J:
    x0,y0,x1,y1=j['box']; T=[cv2.imread(S+'in/'+j['clip']+'.png')]+[cv2.imread(f) for f in sorted(glob.glob(S+f"pictures/{j['clip']}_k*.png"))]
    r=[]
    for i,t in enumerate(T):
        t=cv2.resize(t,(960,544),interpolation=cv2.INTER_AREA); t=t[max(0,int(544*(y0-.12))):540]; w=int(t.shape[0]*1.35); t=t[:,480-w//2:480+w//2]; t=cv2.resize(t,(330,245),interpolation=cv2.INTER_AREA)
        cv2.putText(t,(j['clip']+' '+j['move']) if i==0 else f"s{i} {m.get(sorted(glob.glob(S+f'''pictures/{j['clip']}_k*.png'''))[i-1].split('/')[-1][:-4],0):.0f}",(4,16),0,.5,(0,255,255),1); r.append(t)
    rows.append(np.concatenate(r,1))
rows.append(rows[0]*0)
for k in range(0,26,10):
    b=rows[k:k+10]; b=b if len(b)%2==0 else b+[rows[0]*0]; cv2.imwrite(S+f'pictures/look{k//10}.jpg',np.concatenate([np.concatenate(b[i:i+2],1) for i in range(0,len(b),2)]))
