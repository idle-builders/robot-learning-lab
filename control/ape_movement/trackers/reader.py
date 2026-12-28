"""Joints of apes read from video: MoCapAnything V2's video-to-pose decoder (Gong et al. 2026, code and weights MIT) trained further on our samples, looking at DINOv2 or at a frozen Cosmos 3.

    python reader.py --data DIR --out DIR [--steps 2000] [--seeds 0 1 2] [--budget-s S]      GPU (launch.py's job joint-reader)

DIR holds real, zoo and painted as .npz and .mp4 from reader_data.py. A sample is 17 frames around one ape (24 a second, 512 x 512); the answer is for the middle one. Both eyes see the same samples on the same 16 x 16 grid at
the same five moments: DINOv2-large frames 0, 4, 8, 12, 16 one by one; Cosmos the whole second, read after five of its layers at a little noise, with an empty text, each layer shrunk to 256 numbers.
The decoder gets our ape as its skeleton (19 joints, names, one reference pose and picture from a training clip of the same species) and answers with 3D places around the hips, seen from the camera, in shares of the species'
largest reach. Added here: the place in the picture, as the mean of the patch centres weighted by where a joint looks (as in Joints, Camera, Action!, 2610.28632), and two numbers per joint and real source for the marking
habits of its people. docs/research/chimp-motion-capture.md, 10. The run on single pictures with the untouched decoder beside it: commit 1ca363482.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CODE = ('https://github.com/phongdaot/MocapAnything.git', 'c99fb22c2f6001958c73c197065322b98ca0b93b')
WEIGHTS = ('kehong/MoCapAnythingV2-weights', 'video2pos2rot_epoch60.pt')
COSMOS = ('nvidia/Cosmos3-Edge', '09e9b1216e26fbd0e7e3e8472b0b5e5953335c81')
TAPS, NOISE, SHRINK = (5, 10, 16, 21, 26), .1, 256  # of its 28 layers
DEV, T, LONG, PX = 'cuda', 5, 17, 512
WHEN = np.arange(24, 88, 3)  # frames of the held-back painted clips that are scored
SIDE = [('upper arm', 'shoulder'), ('forearm', 'elbow'), ('hand', 'wrist'), ('finger', 'hand')], [('thigh', 'hip'), ('calf', 'knee'), ('foot', 'ankle'), ('toe', 'toe')]
# our joint, name the text model reads (a rig's joint is named after the bone that starts there), parent
TREE = [('hips', 'Hips', -1), ('neck', 'Neck', 0), ('head', 'Head', 1)]
for s, w in (('l', 'Left'), ('r', 'Right')):
    for limb, root in zip(SIDE, (1, 0)):
        for i, (bone, j) in enumerate(limb):
            TREE.append((f'{s}_{j}', f'{w} {bone.title()}', root if i == 0 else len(TREE) - 1))
NAMES, PARENT = [t[0] for t in TREE], [t[2] for t in TREE]
N = len(TREE)
FLIP = [NAMES.index({'l': 'r', 'r': 'l'}[n[0]] + n[1:] if n[1] == '_' else n) for n in NAMES]
DEEP = dict(neck=['lower_neck'], head=['left_eye', 'right_eye'], hips=['left_hip', 'right_hip'], **{f'{s}_{j}': [f'{w}_{j}'] for s, w in (('l', 'left'), ('r', 'right')) for j in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')})
ZOO = dict(neck=['neck'], head=['l_eye', 'r_eye'], hips=['hip'], **{f'{s}_{j}': [f'{s}_{j}'] for s in 'lr' for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle')})
# held back (owner, 2026-12-27: painted clips too)
NEW_MOVES = ('drink', 'swing_along', 'swagger', 'climb_down')
NEW_CLIPS = ('set/chimp06', 'set/bonobo05', 'set/gorilla02', 'set2/w04_chimp', 'set3/n24_gorilla')
FOREST = ('sonso', 'waibira')  # both Budongo


def gather(px, names, of):
    names, out = [str(n) for n in names], np.full((len(px), N, 2), np.nan)
    for k, marks in of.items():
        out[:, NAMES.index(k)] = px[:, [names.index(m) for m in marks]].mean(1)
    return out


def with_hips(a, names, axis=-2):
    names = [str(n) for n in names]
    hips = (np.take(a, names.index('l_hip'), axis) + np.take(a, names.index('r_hip'), axis)) / 2
    return np.stack([hips if n == 'hips' else np.take(a, names.index(n), axis) for n in NAMES], axis)


class Data:
    """Every sample seen by every eye, and its answers. Pictures come out of the videos in order, so nothing is searched."""

    def __init__(self, root):
        self.root = root
        d, z, p = ({k: v for k, v in np.load(root / f'{f}.npz').items()} for f in ('real', 'zoo', 'painted'))
        place = np.array([str(c).lower() for c in d['clip']])
        self.real = dict(px=np.concatenate([gather(d['px'], d['names'], DEEP), gather(z['px'], z['names'], ZOO)]), size=np.concatenate([d['size'], z['size']]),
                         source=np.r_[np.zeros(len(d['px']), int), np.ones(len(z['px']), int)], clip=np.r_[d['clip'].astype(str), z['clip'].astype(str)])
        zoo = sorted(set(z['clip'].astype(str)))
        self.real['test'] = np.r_[np.array([c.startswith(FOREST) for c in place]), z['clip'].astype(str) == zoo[-1]]
        self.real['species'] = np.r_[np.array(['bonobo' if c.startswith('wamba') else 'chimp' for c in place]), np.full(len(z['px']), 'chimp')]
        self.painted = P = dict(px=with_hips(p['px'], p['names']), xyz=with_hips(p['xyz'], p['names']), clip=p['clip'].astype(str), move=p['move'].astype(str), species=p['ape'].astype(str), first=p['first'])
        P['test'] = np.isin(P['move'], NEW_MOVES) | np.isin(P['clip'], NEW_CLIPS)
        assert P['test'].sum() == 14 and len(P['test']) == 50, (P['test'].sum(), len(P['test']))
        self.reach = {s: float(np.abs(P['xyz'][(P['species'] == s) & ~P['test']]).max()) for s in ('chimp', 'bonobo', 'gorilla')}
        P['xyz'] = P['xyz'] / np.array([self.reach[s] for s in P['species']])[:, None, None, None]
        P['size'] = np.nanmax(P['px'].max(2) - P['px'].min(2), -1)
        self.rows, self.eyes = [], {}

    def videos(self, wanted):
        """(row number of the real samples, its 17 pictures) for the wanted ones, in order."""
        first = 0
        for f, n in (('real', int((self.real['source'] == 0).sum())), ('zoo', int((self.real['source'] == 1).sum()))):
            cap = cv2.VideoCapture(str(self.root / f'{f}.mp4'))
            for i in range(n):
                if wanted[first + i]:
                    yield first + i, np.stack([cap.read()[1][..., ::-1] for _ in range(LONG)])
                else:
                    for _ in range(LONG):
                        cap.grab()
            assert not cap.grab(), f'{f}.mp4 is longer than its samples'
            first += n

    def clip(self):
        """(clip number, its 97 pictures) of the painted ones."""
        cap = cv2.VideoCapture(str(self.root / 'painted.mp4'))
        for c in range(50):
            yield c, np.stack([cap.read()[1][..., ::-1] for _ in range(97)])

    def requests(self, what, rnd):
        """Yields (row, pictures as an eye gets them). what: 'try' a spread to fit the shrinking, 'test', 'painted', 'real'."""
        R, P = self.real, self.painted
        if what in ('try', 'test', 'painted'):
            for c, F in self.clip():
                if P['test'][c] != (what == 'test'):
                    continue
                times = WHEN if what == 'test' else rnd.choice(np.arange(max(8, P['first'][c]), 89), 3 if what == 'try' else 24, replace=what != 'try')
                for t in times:
                    look, A, m = vary(rnd, what != 'painted')
                    q, X = moved(P['px'][c, t], A, m, P['xyz'][c, t])
                    yield dict(kind='painted', i=c, t=int(t), px=q, xyz=X, size=P['size'][c, t] * abs(A[1, 1]), source=-1, species=P['species'][c], test=what == 'test'), np.stack([look(f) for f in F[t - 8:t + 9]])
        if what in ('try', 'test', 'real'):
            want = R['test'] if what == 'test' else ~R['test'] & (np.arange(len(R['test'])) % 25 == 0 if what == 'try' else True)
            for i, F in self.videos(want):
                look, A, m = vary(rnd, what != 'real')
                q, _ = moved(R['px'][i], A, m)
                yield dict(kind='real', i=i, t=0, px=q, xyz=np.full((N, 3), np.nan), size=R['size'][i] * abs(A[1, 1]), source=int(R['source'][i]), species=R['species'][i], test=what == 'test'), np.stack([look(f) for f in F])

    def see(self, eyes, until):
        """until: seconds from the start after which no further round of varied samples begins."""
        room = 12000
        for e in eyes:
            self.eyes[e.name] = np.lib.format.open_memmap(f'/tmp/{e.name}.npy', 'w+', np.float16, (room, T, 257, e.dim))
        took = {}
        for k, what in enumerate(('test', 'real', 'painted', 'real', 'painted')):
            if k > 2 and time.time() - BEGAN + took.get(what, 0) > until:
                print('no time for another round of', what, flush=True)
                continue
            t0, n0 = time.time(), len(self.rows)
            for row, F in self.requests(what, np.random.default_rng(k)):
                for e in eyes:
                    self.eyes[e.name][len(self.rows)] = e.look(F).cpu().numpy()
                self.rows.append(row)
                if len(self.rows) % 500 == 0:
                    print(what, len(self.rows), round(time.time() - BEGAN), 's', flush=True)
            took[what] = time.time() - t0
            print('round', k, what, len(self.rows) - n0, 'samples', round(took[what]), 's', flush=True)
        g = lambda k: np.array([r[k] for r in self.rows])
        self.s = {k: g(k) for k in self.rows[0]}
        self.train = {k: np.flatnonzero(~self.s['test'] & (self.s['kind'] == k)) for k in ('real', 'painted')}


def vary(rnd, plain):
    """One change for a whole sample: cut, size, mirror, light. Returns a function on pictures and a 2x3 matrix on places in shares."""
    s, dx, dy, m = (1., 0., 0., False) if plain else (rnd.uniform(.72, 1.12), *rnd.uniform(-.08, .08, 2), rnd.random() < .5)
    light = np.ones(3) if plain else rnd.uniform(.7, 1.3) * rnd.uniform(.92, 1.08, 3)
    gamma = 1. if plain else rnd.uniform(.8, 1.25)
    A = np.array([[1 / s, 0, .5 - (.5 + dx) / s], [0, 1 / s, .5 - (.5 + dy) / s]])
    if m:
        A[0] = [-A[0, 0], 0, 1 - A[0, 2]]

    def look(im, side=PX):
        if plain and im.shape[0] == side:
            return im
        B = A * side
        B[:, :2] /= im.shape[0]
        return im_light(cv2.warpAffine(im, B, (side, side), flags=cv2.INTER_AREA if side < im.shape[0] / s else cv2.INTER_LINEAR), light, gamma)
    return look, A, m


def im_light(q, light, gamma):
    table = np.clip((np.arange(256)[:, None] / 255.) ** gamma * light, 0, 1) * 255
    return cv2.LUT(q, table.astype(np.uint8)[:, None])


def moved(px, A, m, xyz=None):
    q = px @ A[:, :2].T + A[:, 2]
    if m:
        q = q[..., FLIP, :]
        if xyz is not None:
            xyz = (xyz * [-1, 1, 1])[..., FLIP, :]
    return q, xyz


class Dino:
    name, dim = 'dino', 1024

    def __init__(self):
        from transformers import Dinov2Model
        self.net = Dinov2Model.from_pretrained('facebook/dinov2-large').to(DEV, torch.float16).eval()
        self.m, self.s = (torch.tensor(x, device=DEV).view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))

    @torch.no_grad()
    def look(self, F17):
        x = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in F17[::4]])
        x = torch.from_numpy(x).to(DEV).permute(0, 3, 1, 2).float() / 255
        return self.net(((x - self.m) / self.s).half()).last_hidden_state


class Cosmos:
    """Cosmos 3, never changed: video encoder, a little noise, one pass, the video half's numbers after five layers."""
    name, dim = 'cosmos', len(TAPS) * SHRINK

    def __init__(self):
        from diffusers import Cosmos3OmniPipeline
        self.pipe = p = Cosmos3OmniPipeline.from_pretrained(COSMOS[0], revision=COSMOS[1], torch_dtype=torch.bfloat16, enable_safety_checker=False)
        p.transformer.layers = p.transformer.layers[:max(TAPS) + 1]
        p.transformer.to(DEV).eval()
        p.vae.to(DEV).eval()
        self.got = {}
        for i in TAPS:
            p.transformer.layers[i].register_forward_hook(lambda m, a, o, i=i: self.got.__setitem__(i, o[1]))
        ids = p.tokenize_prompt('', None, num_frames=LONG, height=PX, width=PX, fps=24.)[0]
        self.text = p._prepare_text_segment(ids, device=DEV)
        self.fix = None

    @torch.no_grad()
    def raw(self, F17):
        """(5 layers, 5 moments, 256 patches, width)"""
        p, t = self.pipe, self.text
        x = torch.from_numpy(np.ascontiguousarray(F17)).to(DEV).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        z = p._encode_video(x)
        v = p._prepare_vision_segment(z, False, t['vision_start_temporal_offset'], 24., t['und_len'], DEV)
        assert v['vision_token_shapes'] == [(T, 16, 16)], v['vision_token_shapes']
        e = torch.randn(z.shape, generator=torch.Generator(DEV).manual_seed(0), device=DEV)
        n = v['num_noisy_vision_tokens']
        p.transformer(input_ids=t['input_ids'], text_indexes=t['text_indexes'], position_ids=torch.cat([t['text_mrope_ids'], v['vision_mrope_ids']], 1), und_len=t['und_len'], sequence_length=t['und_len'] + v['num_vision_tokens'],
                      vision_tokens=[((1 - NOISE) * z + NOISE * e).to(torch.bfloat16)], vision_token_shapes=v['vision_token_shapes'], vision_sequence_indexes=v['vision_sequence_indexes'],
                      vision_mse_loss_indexes=v['vision_mse_loss_indexes'], vision_timesteps=torch.full((n,), NOISE * 1000, device=DEV), vision_noisy_frame_indexes=v['vision_noisy_frame_indexes'], return_dict=False)
        return torch.stack([self.got[i].float() for i in TAPS]).reshape(len(TAPS), T, 256, -1)

    def fit(self, tries, other):
        """The shrinking (every number to the same spread, then the strongest directions, per layer) and the linear map that best imitates the other eye, from training samples."""
        raws, seen = [], []
        rnd = torch.Generator().manual_seed(0)
        for _, F17 in tries:
            k = torch.randperm(T * 256, generator=rnd)[:200].to(DEV)
            raws.append(self.raw(F17).reshape(len(TAPS), T * 256, -1)[:, k])
            seen.append(other.look(F17)[:, 1:].reshape(T * 256, -1)[k].float())
        X, Y = torch.cat(raws, 1), torch.cat(seen)
        self.fix, kept = [], []
        for x in X:
            m, s = x.mean(0), x.std(0).clamp(min=1e-3)
            C = ((x - m) / s).T @ ((x - m) / s) / len(x)
            w, V = torch.linalg.eigh(C.double())
            V = V[:, -SHRINK:].float()
            kept.append(float(w[-SHRINK:].sum() / w.sum()))
            self.fix.append((m, s, V / w[-SHRINK:].float().sqrt().mean()))
        Z = self.shrink(X[:, :, None, :]).float()[:, 0]
        Z1 = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1).double()
        W = torch.linalg.solve(Z1.T @ Z1 + len(Z) * .01 * torch.eye(Z1.shape[1], device=Z.device), Z1.T @ Y.double()).float()
        r2 = 1 - float(((Z1.float() @ W - Y) ** 2).mean() / Y.var(0).mean())
        print('shrinking keeps', [round(k, 2) for k in kept], 'of the spread per layer; imitates the picture model with r2', round(r2, 2), flush=True)
        return W[:-1], W[-1], dict(kept=kept, r2=r2)

    def shrink(self, x):
        """(layers, a, b, width) -> (a, b, layers * SHRINK)"""
        return torch.cat([((y - m) / s) @ V for y, (m, s, V) in zip(x, self.fix)], -1).half()

    def look(self, F17):
        z = self.shrink(self.raw(F17))
        return torch.cat([z.mean(1, keepdim=True), z], 1)


def skeleton():
    """What the decoder wants to know about our skeleton besides the pose: hops, kinds of relation, ancestors, names read by T5."""
    from transformers import AutoTokenizer, T5EncoderModel
    hop, rel, up = np.zeros((N, N), int), np.full((N, N), 4), np.eye(N, dtype=bool)
    for i in range(N):
        p = PARENT[i]
        while p != -1:
            up[i, p] = True
            p = PARENT[p]
    for i in range(N):
        for j in range(N):
            both = up[i] & up[j]
            hop[i, j] = min(5, up[i].sum() + up[j].sum() - 2 * both.sum())
            rel[i, j] = 0 if i == j else 2 if PARENT[j] == i else 1 if PARENT[i] == j else 3 if PARENT[i] == PARENT[j] else 4
        if i not in PARENT:
            rel[i, i] = 5
    tok, enc = AutoTokenizer.from_pretrained('google-t5/t5-base'), T5EncoderModel.from_pretrained('google-t5/t5-base').eval()
    q = tok([t[1] for t in TREE], return_tensors='pt', padding=True)
    with torch.no_grad():
        h, m = enc(**q).last_hidden_state, q['attention_mask'][..., None]
    t = lambda x: torch.as_tensor(x, device=DEV)
    return dict(graph_hop=t(hop), graph_edge=t(rel), ancestor_mask=t(up), joint_t5embed=t((h * m).sum(1) / m.sum(1)).float())


class Reader(nn.Module):
    def __init__(self, state, skel, like=None):
        super().__init__()
        from models.v2.video2pose.model import RefGuidedVideo2PoseModel
        self.net = RefGuidedVideo2PoseModel(q_dim=256, num_layers=8, num_heads=8, ref_layers=4, img_dim=1024, num_joints=150, use_graph_ref_inner=True, use_graph_temporal_inner=True, use_joint_embed=True)
        self.net.load_state_dict(state)
        self.skel = skel
        self.inp = nn.Identity()
        if like is not None:  # starts as the best translation into what the decoder was trained on
            self.inp = nn.Linear(like[0].shape[0], 1024)
            self.inp.weight.data, self.inp.bias.data = like[0].T.clone(), like[1].clone()
        self.q, self.k, self.sharp = nn.Linear(256, 128), nn.Linear(256, 128), nn.Parameter(torch.tensor(1.))
        self.habit = nn.Parameter(torch.zeros(2, N, 2))
        y, x = torch.meshgrid((torch.arange(16) + .5) / 16, (torch.arange(16) + .5) / 16, indexing='ij')
        self.register_buffer('centre', torch.stack([x, y], -1).reshape(-1, 2))
        self.net.temporal_model.head.register_forward_pre_hook(lambda m, i: setattr(self, 'h', i[0]))

    def forward(self, img, ref_xyz, ref_img):
        """img (B, F, 257, D); returns 3D (B, F, N, 3) and places (B, F, N, 2)."""
        B, n = img.shape[:2]
        img, ref_img = self.inp(img.float()), self.inp(ref_img.float())
        e = lambda k: self.skel[k][None].expand(B, *self.skel[k].shape)
        batch = dict(image_embed=img, ref_position=ref_xyz, ref_image_embed=ref_img, joint_mask=torch.ones(B, N, dtype=torch.bool, device=DEV), static_pos_joint_mask=torch.zeros(B, N, dtype=torch.bool, device=DEV),
                     **{k: e(k) for k in self.skel})
        X = self.net(batch, dict(seq_len=n, selfatt_temporal_layer_flag=[], selfatt_temporal=True, crossatt2_temporal=True, selfatt_slidwindow=5, crossatt2_slidwindow=5))
        k = self.k(self.net.temporal_model.img_proj(img[:, :, 1:])).reshape(B * n, 256, 128)
        a = (self.q(self.h) @ k.transpose(1, 2)).float() * self.sharp.exp() / 128 ** .5
        with torch.autocast('cuda', enabled=False):  # places need full precision
            return X.float(), (a.softmax(-1) @ self.centre).reshape(B, n, N, 2)

    def as_marked(self, uv, source):
        """Our joint moved to where the people of this source click: along the trunk and along its own bone."""
        h, par = self.habit[source], [max(p, 0) for p in PARENT]
        return uv + h[..., :1] * (uv[:, 1:2] - uv[:, :1]) + h[..., 1:] * (uv - uv[:, par])


def flat_fit(X, q, w):
    """Scale and shift that best lay the 3D places (right, up) on the picture places; returns them laid on. w: which joints count."""
    a, w = torch.stack([X[..., 0], -X[..., 1]], -1), w[..., None].float()
    n = w.sum(1, keepdim=True).clamp(min=1)
    ma, mq = (a * w).sum(1, keepdim=True) / n, (q * w).sum(1, keepdim=True) / n
    s = (((a - ma) * (q - mq) * w).sum((1, 2), keepdim=True) / ((a - ma) ** 2 * w).sum((1, 2), keepdim=True).clamp(min=1e-4)).clamp(min=.02)
    return (a - ma) * s + mq


def batches(D, eye, use, seed, n=16):
    """16 real samples, and 16 painted beside them when both are used, so that either way as many real apes are seen."""
    rnd, S, f = np.random.default_rng(seed), D.s, D.eyes[eye]
    ir, ip = D.train['real'], D.train['painted']
    # crowded clips count less: Bossou would rule otherwise
    _, back, count = np.unique(D.real['clip'][S['i'][ir]], return_inverse=True, return_counts=True)
    pr = 1 / np.sqrt(count[back])
    pr /= pr.sum()
    by = {s: ip[S['species'][ip] == s] for s in ('chimp', 'bonobo', 'gorilla')}
    g = lambda x, d=torch.float32: torch.as_tensor(np.array(x), dtype=d, device=DEV)
    while True:
        j = np.r_[rnd.choice(ir, n, p=pr) if use != 'painted' else [], rnd.choice(ip, n) if use != 'real' else []].astype(int)
        k = np.array([rnd.choice(by[s]) for s in S['species'][j]])  # the reference: any training frame of this species, with its own picture
        yield g(f[np.sort(j)][np.argsort(np.argsort(j))], torch.float16), g(S['px'][j]), g(S['xyz'][j]), g(S['size'][j]), g(S['source'][j], torch.long), g(S['xyz'][k]), g(np.stack([f[a, T // 2] for a in k]), torch.float16)


BONE = [(i, p) for i, p in enumerate(PARENT) if p >= 0 and NAMES[i] not in ('l_hip', 'r_hip', 'l_shoulder', 'r_shoulder', 'head')]


def losses(net, b):
    img, px, xyz, size, src, rx, ri = b
    X, uv = net(img, rx, ri)
    X, uv = X[:, T // 2], uv[:, T // 2]
    real = src >= 0
    out, zero = {}, X.sum() * 0
    want = torch.where(real[:, None, None], net.as_marked(uv, src.clamp(min=0)), uv)
    ok = torch.isfinite(px).all(-1) & (px > 0).all(-1) & (px < 1).all(-1)
    e = (want - px.nan_to_num()).norm(dim=-1) / size[:, None]
    out['place'] = (e * ok).sum() / ok.sum().clamp(min=1)
    out['3d'] = 3 * (X[~real] - xyz[~real]).norm(dim=-1).mean() if (~real).any() else zero
    # the 3D pose laid flat has to land on the marks too (real) and on its own picture places
    lay = flat_fit(X, px.nan_to_num(), ok)
    lay = torch.where(real[:, None, None], net.as_marked(lay, src.clamp(min=0)), lay)
    few = ok.sum(1) >= 5
    f = (lay - px.nan_to_num()).norm(dim=-1) / size[:, None]
    out['laid'] = (f * ok * few[:, None]).sum() / (ok * few[:, None]).sum().clamp(min=1)
    i, p = torch.tensor(BONE, device=DEV).T
    L, L0 = (X[:, i] - X[:, p]).norm(dim=-1), (rx[:, i] - rx[:, p]).norm(dim=-1)
    out['bones'] = ((L - L0).abs() / L0.mean(1, keepdim=True)).mean()
    return out


@torch.no_grad()
def answer(net, D, eye):
    """Places and 3D of the middle frame of every held-back sample. Always the same references."""
    net.eval()
    S, f, rnd = D.s, D.eyes[eye], np.random.default_rng(7)
    ref = {s: rnd.choice(D.train['painted'][S['species'][D.train['painted']] == s]) for s in ('chimp', 'bonobo', 'gorilla')}
    it, uv, X = np.flatnonzero(S['test']), [], []
    g = lambda x: torch.as_tensor(np.array(x), device=DEV)
    for k in range(0, len(it), 32):
        j = it[k:k + 32]
        q = np.array([ref[s] for s in S['species'][j]])
        a, u = net(g(f[j]), g(S['xyz'][q]).float(), g(np.stack([f[b, T // 2] for b in q])))
        u, src = u[:, T // 2], g(S['source'][j])
        uv.append(torch.where((src >= 0)[:, None, None], net.as_marked(u, src.clamp(min=0)), u).cpu().numpy())
        X.append(a[:, T // 2].cpu().numpy())
    uv, X, real = np.concatenate(uv), np.concatenate(X), S['kind'][it] == 'real'
    assert (S['i'][it][real] == np.flatnonzero(D.real['test'])).all()
    net.train()
    return dict(real_uv=uv[real], real_xyz=X[real], painted_uv=uv[~real].reshape(14, len(WHEN), N, 2), painted_xyz=X[~real].reshape(14, len(WHEN), N, 3))


def bend(X, a, b, c):
    u, v = X[..., a, :] - X[..., b, :], X[..., c, :] - X[..., b, :]
    return np.degrees(np.arccos(np.clip((u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1), -1, 1)))


def score(D, o):
    """Medians and shares; errors in % of the ape's larger side (real) or of the trunk (painted), whole clips resampled by whoever compares."""
    R, P, rep = D.real, D.painted, {}
    it = np.flatnonzero(R['test'])
    px, size, src = R['px'][it], R['size'][it], R['source'][it]
    core = [NAMES.index(f'{s}_{j}') for s in 'lr' for j in ('shoulder', 'elbow', 'wrist', 'knee', 'ankle')] + [1]
    e = np.linalg.norm(o['real_uv'] - px, axis=-1) / size[:, None] * 100
    f = np.linalg.norm(o['real_uv'][:, FLIP] - px, axis=-1) / size[:, None] * 100
    for name, w in (('forest', src == 0), ('zoo', src == 1)):
        x, y = e[w][:, core], f[w][:, core]
        limb = [i for i, c in enumerate(core) if NAMES[c] in ('l_elbow', 'r_elbow', 'l_wrist', 'r_wrist', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle')]
        both = np.isfinite(x[:, limb])
        rep[name] = dict(apes=int(w.sum()), median=float(np.nanmedian(x)), within10=float(np.nanmean((x < 10)[np.isfinite(x)]) * 100), swapped=float((y[:, limb] < x[:, limb])[both].mean() * 100),
                         joints={NAMES[c][2:] if NAMES[c][1] == '_' else NAMES[c]: float(np.nanmedian(e[w][:, [c] + ([FLIP[c]] if FLIP[c] != c else [])])) for c in core if NAMES[c][:2] != 'r_'})
    rep['per_ape'] = [[R['clip'][i], int(R['source'][i]), None if not np.isfinite(e[k][core]).any() else round(float(np.nanmedian(e[k][core])), 2)] for k, i in enumerate(it)]
    rows = []
    for k, c in enumerate(np.flatnonzero(P['test'])):
        X, Y, t = o['painted_xyz'][k], P['xyz'][c][WHEN], WHEN
        trunk = np.linalg.norm(Y[:, 1] - Y[:, 0], axis=-1).mean()
        d = (X - Y) / trunk * 100
        ang = {j: float(np.median(np.concatenate([np.abs(bend(X, *q) - bend(Y, *q)) for q in [[NAMES.index(f'{s}_{n}') for n in tri] for s in 'lr']]))) for j, tri in
               dict(elbow=('shoulder', 'elbow', 'wrist'), knee=('hip', 'knee', 'ankle'), hip=('shoulder', 'hip', 'knee')).items()}
        rows.append(dict(clip=str(P['clip'][c]), move=str(P['move'][c]), new=bool(P['move'][c] in NEW_MOVES), error=float(np.median(np.linalg.norm(d, axis=-1)[:, 1:])), depth=float(np.median(np.abs(d[:, 1:, 2]))),
                         flat=float(np.median(np.linalg.norm(d[:, 1:, :2], axis=-1))), place=float(np.median(np.linalg.norm(o['painted_uv'][k] - P['px'][c][t], axis=-1) / P['size'][c][t][:, None]) * 100) if 'painted_uv' in o else None, **ang))
    rep['painted'] = rows
    for name, w in (('new_moves', True), ('new_clips', False)):
        rep[name] = {k: float(np.median([r[k] for r in rows if r['new'] == w])) for k in ('error', 'depth', 'flat', 'elbow', 'knee', 'hip')}
    return rep


def average(D):
    """Always the average training pose: the least a reader has to beat."""
    R, P = D.real, D.painted
    it, ip = np.flatnonzero(R['test']), np.flatnonzero(P['test'])
    mean = {s: np.nanmean(((R['px'] - .5) / R['size'][:, None, None])[(R['source'] == s) & ~R['test']], 0) for s in (0, 1)}
    X = np.concatenate([P['xyz'][c][P['first'][c]:] for c in np.flatnonzero(~P['test'])]).mean(0)
    return dict(real_uv=np.stack([mean[R['source'][i]] * R['size'][i] + .5 for i in it]), painted_xyz=np.broadcast_to(X, (len(ip), len(WHEN), N, 3)))


def main():
    global BEGAN, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--seeds', type=int, nargs='+', default=(0, 1, 2))
    ap.add_argument('--budget-s', type=float, default=7600)
    ap.add_argument('--see-until', type=float, default=3600, help='seconds after which no further round of varied samples is looked at')
    a = ap.parse_args()
    BEGAN, OUT = time.time(), a.out
    OUT.mkdir(parents=True, exist_ok=True)
    code = Path('MocapAnything')
    if not code.exists():
        subprocess.run(['git', 'clone', '-q', CODE[0], str(code)], check=True)
        subprocess.run(['git', '-C', str(code), 'checkout', '-q', CODE[1]], check=True)
    sys.path.insert(0, str(code.resolve()))
    from huggingface_hub import hf_hub_download
    s = torch.load(hf_hub_download(*WEIGHTS), map_location='cpu', weights_only=True)  # tensors only, nothing in the file is run
    while not any(k.startswith(('video2pos.', 'module.')) for k in s):
        s = next(v for k, v in s.items() if isinstance(v, dict) and any(torch.is_tensor(x) for x in v.values()))
    state = {k.removeprefix('module.').removeprefix('video2pos.'): v for k, v in s.items() if k.removeprefix('module.').startswith('video2pos.')}
    rep = dict(gpu=torch.cuda.get_device_name(0), code=CODE, weights=WEIGHTS, steps=a.steps, runs={}, score={})
    save = lambda: (OUT / 'report.json').write_text(json.dumps(rep))
    skel, D, eyes = skeleton(), Data(a.data), [Dino(), Cosmos()]
    print('train real', int((~D.real['test']).sum()), 'test', int(D.real['test'].sum()), 'painted test', *D.painted['clip'][D.painted['test']], 'reach', D.reach, 'loaded', round(time.time() - BEGAN), 's', flush=True)
    t0 = time.time()
    *like, rep['shrink'] = eyes[1].fit(D.requests('try', np.random.default_rng(99)), eyes[0])
    print('tried', round(time.time() - t0), 's, card holds', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'GB', flush=True)
    D.see(eyes, a.see_until)
    like = [x.cpu() for x in like]
    del eyes
    torch.cuda.empty_cache()
    rep.update(see_s=round(time.time() - BEGAN), reach=D.reach, samples={k: len(v) for k, v in D.train.items()}, cosmos=COSMOS, taps=TAPS, noise=NOISE)
    keep = dict(when=WHEN, test_real=np.flatnonzero(D.real['test']), test_painted=np.flatnonzero(D.painted['test']), px=D.real['px'][D.real['test']], size=D.real['size'][D.real['test']],
                xyz=D.painted['xyz'][D.painted['test']][:, WHEN], ppx=D.painted['px'][D.painted['test']][:, WHEN], names=NAMES)
    rep['score']['average'] = score(D, average(D))
    save()
    short = lambda q: {k: {p: round(v, 1) for p, v in q[k].items() if not isinstance(v, dict)} for k in ('forest', 'zoo', 'new_moves', 'new_clips') if k in q}
    print('average', short(rep['score']['average']), flush=True)
    fast = torch.cuda.is_bf16_supported(including_emulation=False)
    took = 0
    for use in ('both', 'real'):  # the comparison of the two eyes comes first, for every seed
        for seed, eye in ((s, e) for s in a.seeds for e in ('dino', 'cosmos')):
            if time.time() - BEGAN + took * 1.1 > a.budget_s:
                print('no time left for', eye, use, seed, flush=True)
                continue
            t0 = time.time()
            torch.manual_seed(seed)
            net = Reader(state, skel, like if eye == 'cosmos' else None).to(DEV).train()
            new = [p for n, p in net.named_parameters() if not n.startswith(('net.', 'inp.'))]
            opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if n.startswith(('net.', 'inp.'))], lr=1e-4), dict(params=new, lr=1e-3)], weight_decay=.01)
            plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100) * .5 * (1 + np.cos(np.pi * i / a.steps)))
            log, B = [], batches(D, eye, use, seed)
            for i in range(a.steps):
                with torch.autocast('cuda', torch.bfloat16, enabled=fast):
                    L = losses(net, next(B))
                    total = L['place'] + L['3d'] + L['laid'] + .3 * L['bones']
                opt.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                plan.step()
                if i % 250 == 0 or i == a.steps - 1:
                    log.append(dict(step=i, **{k: round(v.item(), 4) for k, v in L.items()}))
                    print(eye, use, seed, log[-1], round(time.time() - t0), 's', flush=True)
                    if not torch.isfinite(total):
                        raise SystemExit('loss is not a number')
            o, name = answer(net, D, eye), f'{eye}_{use}_{seed}'
            rep['score'][name], rep['runs'][name] = score(D, o), dict(log=log, s=round(time.time() - t0))
            took = time.time() - t0
            keep.update({f'{name}_{k}': v.astype(np.float32) for k, v in o.items()})
            np.savez_compressed(OUT / 'answers.npz', **keep)
            if seed == a.seeds[0] and use == 'both':
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, OUT / f'reader-{eye}.pt')
            save()
            print(name, short(rep['score'][name]), round(took), 's', flush=True)


if __name__ == '__main__':
    main()
