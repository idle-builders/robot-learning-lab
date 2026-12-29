"""Hand-marked joints of real wild chimpanzees and bonobos: DeepWild 1.0 (Wiltshire et al. 2023), 110 clips, 2,147 marked frames, 18 joints.

    python3 -I control/ape_movement/training_data/deepwild.py list DIR    names and ids of the public Drive folder into DIR/v10.json, nothing else is downloaded
    python3 -I control/ape_movement/training_data/deepwild.py get DIR     source videos and joint tables (text) into DIR/deepwild, stops at 5 GB; the model and pickle files are left out
    locked.sh training_data/deepwild.py cut DIR    marked apes cut out of the videos, locked in (no network, writes only to DIR/out): marked.mp4/.npz/.npy for ape_pose.sh, marked.png to look at
Frame imgNNN of a table is frame NNN of the video. Code and model are MIT, no separate terms for the footage were found (2026-12-27): private use, credit the authors.
"""
import collections
import csv
import html
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def ls(i):
    for k in range(4):
        try:
            h=urllib.request.urlopen(urllib.request.Request('https://drive.google.com/embeddedfolderview?id='+i+'#list',headers={'User-Agent':'Mozilla/5.0'}),timeout=40).read().decode(); break
        except Exception as e: time.sleep(3*(k+1)); h=''
    if not h: print('FAILED',i)
    out=[]
    for u,n in re.findall(r'href="(https://[^"]+)"[^>]*>.*?flip-entry-title">([^<]*)',h,re.S):
        m=re.search(r'/folders/([\w-]+)|/d/([\w-]+)|id=([\w-]+)',u); out.append((html.unescape(n),[g for g in m.groups() if g][0],'/folders/' in u))
    return out


def tree():
    files=[];level=[('','1abp21T7ExoGwqwP0nKhd-yX0O63JQbN4')]
    with ThreadPoolExecutor(4) as ex:
        while level:
            nxt=[]
            for (p,_),r in zip(level,ex.map(lambda x:ls(x[1]),level)):
                for n,i,d in r: (nxt if d else files).append((p+'/'+n,i))
            level=nxt; print(len(files),'files',len(level),'folders next',flush=True)
    json.dump(files,open('v10.json','w'),indent=0)


def get():
    F=json.load(open('v10.json'));O=Path('deepwild');n=0;bad=[]
    op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()));op.addheaders=[('User-Agent','Mozilla/5.0')]
    want=[(f,i) for f,i in F if '/labeled-data/' in f and f.endswith('.csv') and 'CollectedData' in f]+[x for x in F if x[0].endswith('Bossou1/img021.png')]+[(f,i) for f,i in F if '/videos/' in f and f.lower().endswith('.mp4') and 'DLC_' not in f]
    print(len(want),'files wanted',flush=True)
    for f,i in want:
        a=f.split('/'); name=(a[-2]+'__'+a[-1]) if '/labeled-data/' in f else a[-1]
        name=re.sub(r'[^\w.-]','_',name); p=O/name; p.parent.mkdir(exist_ok=True)
        if p.exists(): n+=p.stat().st_size; continue
        for k in range(3):
            try:
                d=op.open(f'https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t',timeout=120).read()
                if d[:15].lower().startswith(b'<!doctype html') or d[:6]==b'<html>': raise ValueError('page instead of file: '+re.sub(rb'<[^>]+>',b' ',d)[:160].decode(errors='replace'))
                p.write_bytes(d); p.chmod(0o444); n+=len(d); break
            except Exception as e:
                err=str(e)[:200]; time.sleep(10*(k+1))
        else: bad.append((name,err)); print('FAILED',name,err,flush=True)
        if len(bad)>5 or n>5e9: print('STOP',n/1e9,'GB'); break
    print('have',len(list(O.iterdir())),'files',round(n/1e9,2),'GB, failed',len(bad))


def cut():
    import cv2
    import numpy as np
    D=Path('deepwild');vid={re.sub(r'\W','',p.stem).lower():p for p in D.iterdir() if p.suffix.lower()=='.mp4'}
    J=['left_shoulder','right_shoulder','lower_neck','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle','nose','left_ear','right_ear','left_eye','right_eye']
    info=[];S=[];
    rnd=np.random.default_rng(0)
    ref=cv2.imread(str(next(D.glob('*img021.png'))));print('png',ref.shape)
    for f in sorted(D.glob('*__CollectedData*.csv')):
        c=f.name.split('__')[0];v=vid.get(re.sub(r'\W','',c).lower())
        if v is None: continue
        R=list(csv.reader(open(f)));h={r[0]:r for r in R[:4]}
        cap=cv2.VideoCapture(str(v));fps,n,w,hh=[cap.get(k) for k in(cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        A={}
        for r in R[4:]:
            g=re.search(r'(\d+)\.png',' '.join(r[:4]))
            if not g: continue
            t=int(g.group(1));ape={}
            for i in range(1,len(r)):
                if h['coords'][i] in 'xy' and r[i]:
                    try:x=float(r[i])
                    except ValueError:continue
                    ape.setdefault(h['individuals'][i],np.full((18,2),np.nan))[J.index(h['bodyparts'][i]),'xy'.index(h['coords'][i])]=x
            A[t]=ape
        info.append(dict(clip=c,fps=round(fps,2),frames=int(n),size=[int(w),int(hh)],marked=len(A)))
        good=[(t,k) for t,a in A.items() for k,p in a.items() if np.isfinite(p[:13,0]).sum()>=10]
        pick=[good[i] for i in rnd.permutation(len(good))[:3]]
        if c=='Bossou1': pick.append((21,None))
        for t,k in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES,t);ok,im=cap.read()
            if not ok: print('no frame',c,t);continue
            if k is None:
                print('frame 21 against its png: mean difference',np.abs(im.astype(int)-ref).mean() if im.shape==ref.shape else (im.shape,ref.shape));continue
            p=A[t][k];q=p[np.isfinite(p[:,0])];S.append((c,t,im,p))
    print(json.dumps(info[:3]))
    print('sizes',collections.Counter(tuple(i['size']) for i in info).most_common(8),'fps',collections.Counter(i['fps'] for i in info).most_common(6),'seconds',sum(i['frames']/max(i['fps'],1) for i in info),len(S),'samples')
    json.dump(info,open('out/info.json','w'))
    # each ape cut out with margin to one size, as a clip for the pose finder
    side=512;V=[];P=[];B=[];N=[]
    for c,t,im,p in S:
        q=p[np.isfinite(p[:,0])];a,b=q.min(0),q.max(0);m=.25*(b-a).max();s=(b-a).max()+2*m;o=(a+b)/2-s/2;k=side/s
        M=np.array([[k,0,-o[0]*k],[0,k,-o[1]*k]]);V.append(cv2.warpAffine(im,M,(side,side),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR));P.append((p-o)*k)
        lo,hi=(a-o)*k,(b-o)*k;g=.10*(hi-lo).max();B.append([*(lo-g),*(hi+g)]);N.append(f'{c}:{t}')
    import imageio.v3 as iio
    iio.imwrite('out/marked.mp4',np.array(V)[...,::-1],fps=10,codec='libx264',quality=10,macro_block_size=8)
    np.savez('out/marked.npz',px=np.array(P),names=J,where=N);np.save('out/marked.npy',np.clip(np.array(B),0,side-1))
    L=[(0,2),(1,2),(0,3),(3,5),(1,4),(4,6),(2,7),(2,8),(7,9),(9,11),(8,10),(10,12)]
    T=[]
    for i in range(0,len(V),max(1,len(V)//40)):
        im=V[i].copy()
        for a,b in L:
            if np.isfinite(P[i][[a,b]]).all(): cv2.line(im,*[tuple(int(x) for x in P[i][j]) for j in(a,b)],(0,170,255) if a in(0,3,7,9) else (255,200,0),3,cv2.LINE_AA)
        cv2.putText(im,N[i],(6,24),0,.7,(0,255,255),2);T.append(cv2.resize(im,(250,250)))
    T=T[:40];cv2.imwrite('out/marked.png',np.concatenate([np.concatenate(T[i:i+8],1) for i in range(0,len(T)//8*8,8)]))


if __name__ == '__main__':
    os.chdir(sys.argv[2])
    dict(list=tree, get=get, cut=cut)[sys.argv[1]]()
