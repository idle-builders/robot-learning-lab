"""The four labelled clips of the ChimpACT sample (Ma et al. 2023, Leipzig zoo, CC BY-NC 4.0: credit, non-commercial): 1,053 marked apes, 16 joints, every 10th frame.

    chimpact.sh DIR    DIR/dl/sample.zip = drive.google.com file 1QUKYqhB8019y5zn0C2swtmTixrP7prMM (345 MB, videos and text only). Locked in like deepwild.sh; writes
                       DIR/out/full.png (joints drawn on whole frames) and chimpact.mp4/.npy/.npz (60 apes a clip cut out, for ape_pose.sh)
Flags: 2 = joint seen, 1 = hidden but marked by a person's estimate, 0 = not marked. Label NNNNNN is video frame 10 x NNNNNN. The owner uses only this sample (2026-12-27).
"""
import collections
import json
import zipfile

import cv2
import imageio.v3 as iio
import numpy as np

z=zipfile.ZipFile('dl/sample.zip');J=None;V=[];P=[];B=[];N=[];S=[];full=[]
flags=collections.Counter();sizes=[]
for n in z.namelist():
    if not n.endswith('.json'): continue
    d=json.loads(z.read(n));J=d['categories'][0]['keypoints'];c=n.split('/')[-1][:-5];open('tmp/v.mp4','wb').write(z.read(n[:-5]+'.mp4'))
    cap=cv2.VideoCapture('tmp/v.mp4');F={}
    print(c,[cap.get(k) for k in(cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_SAR_NUM,cv2.CAP_PROP_SAR_DEN)],'images',len(d['images']),d['images'][1]['file_name'].split('/')[-1],d['images'][-1]['file_name'].split('/')[-1])
    t=0
    while True:
        ok,im=cap.read()
        if not ok: break
        if t%10==0: F[t//10]=im
        t+=1
    I={i['id']:int(i['file_name'].split('/')[-1][:-4]) for i in d['images']};step=I[d['images'][1]['id']]
    by=collections.defaultdict(list)
    for a in d['annotations']:
        k=np.array(a['keypoints'],float).reshape(-1,3);flags.update(k[:,2].astype(int));by[I[a['image_id']]//max(step,1)].append((a,k));sizes.append(a['bbox'][3])
    L=[(0,1),(1,2),(0,3),(3,4),(0,5),(5,10),(10,11),(11,12),(5,13),(13,14),(14,15)]
    def draw(im,k,w):
        for a,b in L:
            if k[a,2] and k[b,2]: cv2.line(im,*[tuple(int(x) for x in k[j,:2]) for j in(a,b)],(255,200,0) if b in(1,2,10,11,12) else (0,170,255) if b!=5 else (255,255,255),w,cv2.LINE_AA)
    for q in(5,35,65,95):
        im=F[q].copy(); [draw(im,k,2) for _,k in by[q]];cv2.putText(im,c[15:]+f' {q}',(8,24),0,.7,(0,255,255),2);full.append(cv2.copyMakeBorder(cv2.resize(im,(500,int(500*im.shape[0]/im.shape[1]))),0,400-int(500*im.shape[0]/im.shape[1]),0,0,cv2.BORDER_CONSTANT))
    good=[(q,a,k) for q,x in by.items() for a,k in x if q in F and (k[:,2]>0).sum()>=12 and a['bbox'][3]>70]
    for i in np.random.default_rng(0).permutation(len(good))[:60]:
        q,a,k=good[i];x,y,w,h=a['bbox'];s=max(w,h)*1.4;o=np.array([x+w/2,y+h/2])-s/2;f=512/s
        V.append(cv2.warpAffine(F[q],np.array([[f,0,-o[0]*f],[0,f,-o[1]*f]]),(512,512),flags=cv2.INTER_LINEAR));p=(k[:,:2]-o)*f;p[k[:,2]==0]=np.nan;P.append(p);S.append(k[:,2]);B.append([(x-o[0])*f,(y-o[1])*f,(x+w-o[0])*f,(y+h-o[1])*f]);N.append(f'{c}:{q}')
print('flags',flags,'apes',len(sizes),'box height px p10/50/90',np.percentile(sizes,[10,50,90]).round())
cv2.imwrite('out/full.png',np.concatenate([np.concatenate(full[i:i+4],1) for i in range(0,16,4)]))
iio.imwrite('out/chimpact.mp4',np.array(V)[...,::-1],fps=10,codec='libx264',quality=10,macro_block_size=8);np.save('out/chimpact.npy',np.clip(np.array(B),0,511));np.savez('out/chimpact.npz',px=np.array(P),flag=np.array(S),names=J,where=N)
