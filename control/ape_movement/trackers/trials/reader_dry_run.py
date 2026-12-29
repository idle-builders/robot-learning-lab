import sys,time,json,numpy as np,torch,cv2
from pathlib import Path
sys.path[:0]=[f'control/ape_movement/{d}' for d in ('shared','movements','videos','trackers','training_data')]
import reader as R, reader_data as RD
W=Path('.cache/work/worldmodel'); M=W/'reader/mini'
M.mkdir(parents=True,exist_ok=True)
if not (M/'zoo.npz').exists():
    for name,src in(('real',W/'real/out/windows'),('zoo',W/'chimpact/out/windows')):
        z={k:v for k,v in np.load(str(src)+'.npz').items()}; n=len(z['clip']); keep=set(range(0,n,70)) if name=='real' else set(range(0,n,40)); cap=cv2.VideoCapture(str(src)+'.mp4'); o=RD.Out(M/f'{name}.mp4')
        for i in range(n):
            if i in keep: o.add([cap.read()[1] for _ in range(17)],**{k:v[i] for k,v in z.items() if k!='names'})
            else: [cap.grab() for _ in range(17)]
        assert not cap.grab(); o.save(M/f'{name}.npz',names=z['names'])
    for e in('npz','mp4'): (M/f'painted.{e}').symlink_to((W/f'reader/painted17.{e}').resolve())
R.DEV='cpu'; R.BEGAN=time.time(); R.OUT=M
D=R.Data(M); print('real',len(D.real['test']),D.real['test'].sum())
class Eye(R.Dino):
    def __init__(s): s.net=None
    def look(s,F17):
        assert F17.shape==(17,512,512,3) and F17.dtype==np.uint8; x=np.stack([cv2.resize(f,(16,16),interpolation=cv2.INTER_AREA) for f in F17[::4]]).reshape(5,256,3)/255.; x=torch.tensor(x).float(); return torch.nn.functional.pad(torch.cat([x.mean(1,keepdim=True),x],1),(0,1021)).half()
class Cfg: pass
class T:
    def __call__(s,**k):
        n=k['vision_sequence_indexes'].numel(); assert n==1280 and k['position_ids'].shape==(3,k['sequence_length']) and len(k['vision_timesteps'])==1280 and k['vision_tokens'][0].shape==(1,48,5,32,32)
        v=k['vision_tokens'][0][0].float().unfold(2,2,2).unfold(3,2,2).permute(1,2,3,0,4,5).reshape(1280,192); 
        for i in R.TAPS: s.got[i]=(torch.cat([v,v**2],1)*(1+i)).to(torch.bfloat16)
class P:
    def __init__(s): s.transformer=T()
    def _encode_video(s,x): assert x.shape==(1,3,17,512,512) and -1.001<=x.min() and x.max()<=1.001; y=torch.nn.functional.avg_pool3d(x[:,:,::4],(1,16,16)); return y.repeat(1,16,1,1,1)
    def _prepare_vision_segment(s,z,c,o,f,cur,d): assert z.shape==(1,48,5,32,32); return dict(vision_token_shapes=[(5,16,16)],vision_sequence_indexes=torch.arange(cur,cur+1280),vision_mse_loss_indexes=torch.arange(1280),vision_noisy_frame_indexes=[torch.arange(5)],vision_mrope_ids=torch.zeros(3,1280),num_vision_tokens=1280,num_noisy_vision_tokens=1280)
class Cos(R.Cosmos):
    def __init__(s): s.got={}; s.pipe=P(); s.pipe.transformer.got=s.got; s.text=dict(input_ids=torch.zeros(9),text_indexes=torch.arange(9),und_len=9,text_mrope_ids=torch.zeros(3,9),vision_start_temporal_offset=15009.); s.fix=None
e=[Eye(),Cos()]
*like,rep=e[1].fit(D.requests('try',np.random.default_rng(99)),e[0]); print(rep, [x.shape for x in like],round(time.time()-R.BEGAN),'s')
D.see(e,0); print(len(D.rows),{k:len(v) for k,v in D.train.items()},round(time.time()-R.BEGAN),'s')
R.score(D,R.average(D))
from mocapanything_stub import RefGuidedVideo2PoseModel as Mo
hop={'graph_hop':torch.zeros(19,19,dtype=torch.long),'graph_edge':torch.zeros(19,19,dtype=torch.long),'ancestor_mask':torch.eye(19).bool(),'joint_t5embed':torch.zeros(19,768)}
for eye,lk in(('dino',None),('cosmos',like)):
    for use in('both','real'):
        net=R.Reader(Mo().state_dict(),hop,lk); B=R.batches(D,eye,use,0,4); opt=torch.optim.AdamW(net.parameters(),1e-3)
        for i in range(6): L=R.losses(net,next(B)); s=L['place']+L['3d']+L['laid']+.3*L['bones']; opt.zero_grad(); s.backward(); opt.step()
        o=R.answer(net,D,eye); q=R.score(D,o); print(eye,use,{k:round(v.item(),3) for k,v in L.items()},{k:v.shape for k,v in o.items()},round(q['forest']['median'],1)); json.dumps(q)
# are answers and pictures of a stored sample still a pair? draw some
r=[]; rn=np.random.default_rng(5)
for what in('test','real','painted'):
    for n,(row,F) in enumerate(D.requests(what,np.random.default_rng(1))):
        if n in(3,30,60,300,500):
            im=cv2.resize(F[8],(256,256)).copy()
            for i,p in enumerate(R.PARENT):
                if p>=0 and np.isfinite(row['px'][[i,p]]).all(): cv2.line(im,*[tuple((row['px'][k]*256).astype(int)) for k in(i,p)],(60,140,255) if R.NAMES[i][:2]=='l_' else (255,70,50),2,cv2.LINE_AA)
            r.append(im)
        if n>500: break
r+=[r[0]*0]*(12-len(r)); cv2.imwrite(str(M/'pairs.jpg'),np.concatenate([np.concatenate(r[:6],1),np.concatenate(r[6:12],1)])[...,::-1])
