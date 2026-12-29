import torch
from torch import nn
class Tm(nn.Module):
    def __init__(s):
        super().__init__(); s.img_proj=nn.Linear(1024,256); s.att=nn.MultiheadAttention(256,4,batch_first=True); s.head=nn.Linear(256,3)
class RefGuidedVideo2PoseModel(nn.Module):
    def __init__(s,**k): super().__init__(); s.temporal_model=Tm(); s.pose=nn.Linear(3,256); s.t=nn.Linear(768,256)
    def forward(s,b,kw):
        i=b['image_embed']; B,F=i.shape[:2]; J=b['ref_position'].shape[1]; assert b['graph_hop'].shape==(B,J,J) and kw['seq_len']==F
        q=(s.pose(b['ref_position'])+s.t(b['joint_t5embed']))[:,None].expand(B,F,J,256).reshape(B*F,J,256); k=s.temporal_model.img_proj(i).reshape(B*F,257,256)
        h=q+s.temporal_model.att(q,k,k)[0]; return s.temporal_model.head(h).reshape(B,F,J,3)
