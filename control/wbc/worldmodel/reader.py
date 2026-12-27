"""Joints of apes read from video by MoCapAnything V2's video-to-pose decoder (Gong et al. 2026, code and weights MIT), as published and trained further on our samples.

    python reader.py --data DIR --out DIR [--steps 2500] [--seeds 0 1 2] [--budget-s S]      GPU (launch.py's job joint-reader)

DIR holds real.npz (DeepWild), zoo.npz (ChimpACT) and painted.npz from reader_data.py. The decoder gets our ape as its skeleton (19 joints, names, one reference pose and picture from a training clip of the same
species) and looks at DINOv2-large patches of five frames; it answers with 3D places around the hips, seen from the camera, in shares of the species' largest reach. Added here: the place in the picture, as the mean of
the patch centres weighted by where a joint looks (as in Joints, Camera, Action!, 2610.28632), and two numbers per joint and real source for the marking habits of its people. docs/research/chimp-motion-capture.md, 10.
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
DEV, T = 'cuda', 5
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
    """Pictures of every sample as DINOv2 patches in several versions, and the answers moved along."""

    def __init__(self, root, versions, eye):
        self.eye, self.versions = eye, versions
        load = lambda f: {k: v for k, v in np.load(root / f).items()}
        d, z, p = load('real.npz'), load('zoo.npz'), load('painted.npz')
        place = np.array([str(c).lower() for c in d['clip']])
        self.real = dict(jpg=[d, z], px=np.concatenate([gather(d['px'], d['names'], DEEP), gather(z['px'], z['names'], ZOO)]), size=np.concatenate([d['size'], z['size']]),
                         source=np.r_[np.zeros(len(d['px']), int), np.ones(len(z['px']), int)], clip=np.r_[d['clip'].astype(str), z['clip'].astype(str)])
        zoo = sorted(set(z['clip'].astype(str)))
        self.real['test'] = np.r_[np.array([c.startswith(FOREST) for c in place]), z['clip'].astype(str) == zoo[-1]]
        self.real['species'] = np.r_[np.array(['bonobo' if c.startswith('wamba') else 'chimp' for c in place]), np.full(len(z['px']), 'chimp')]
        self.p = p
        self.painted = dict(px=with_hips(p['px'], p['names']), xyz=with_hips(p['xyz'], p['names']), clip=p['clip'].astype(str), move=p['move'].astype(str), species=p['ape'].astype(str), first=p['first'], box=p['box'])
        P = self.painted
        P['test'] = np.isin(P['move'], NEW_MOVES) | np.isin(P['clip'], NEW_CLIPS)
        assert P['test'].sum() == 14 and len(P['test']) == 50, (P['test'].sum(), len(P['test']))
        self.reach = {s: float(np.abs(P['xyz'][(P['species'] == s) & ~P['test']]).max()) for s in ('chimp', 'bonobo', 'gorilla')}
        P['xyz'] = P['xyz'] / np.array([self.reach[s] for s in P['species']])[:, None, None, None]
        o = with_hips(np.ones((1, 18, 1)), p['names'])  # keeps the joint order honest
        assert o.shape[1] == N
        P['size'] = np.nanmax(P['px'].max(2) - P['px'].min(2), -1)

    def picture(self, z, i):
        return cv2.imdecode(z['jpg'][z['offset'][i]:z['offset'][i + 1]], 1)[..., ::-1]

    def vary(self, rnd, plain):
        """One change for a whole window: cut, size, mirror, light. Returns a function on pictures and a 2x3 matrix on places in shares."""
        s, dx, dy, m = (1., 0., 0., False) if plain else (rnd.uniform(.72, 1.12), *rnd.uniform(-.08, .08, 2), rnd.random() < .5)
        light = np.ones(3) if plain else rnd.uniform(.7, 1.3) * rnd.uniform(.92, 1.08, 3)
        gamma = 1. if plain else rnd.uniform(.8, 1.25)
        A = np.array([[1 / s, 0, .5 - (.5 + dx) / s], [0, 1 / s, .5 - (.5 + dy) / s]])
        if m:
            A[0] = [-A[0, 0], 0, 1 - A[0, 2]]

        def look(im, side=224):
            h = im.shape[0]
            B = A * side
            B[:, :2] /= h
            q = cv2.warpAffine(im, B, (side, side), flags=cv2.INTER_AREA if side < h / s else cv2.INTER_LINEAR)
            return im_light(q, light, gamma)
        return look, A, m

    def encode(self):
        """Fills self.fr[v][i, T] and self.fp[v][clip, frame] with half-precision patches (257 x 1024; the first is the picture token)."""
        R, P, d = self.real, self.painted, self.real['jpg']
        cuts = [(z, i) for z in d for i in range(len(z['clip']))]
        big = lambda n: np.lib.format.open_memmap(f'/tmp/f{time.time_ns()}.npy', 'w+', np.float16, (*n, 257, self.eye.dim))
        self.fr, self.fp, self.pr, self.pp = [], [], [], []
        for v in range(self.versions):
            rnd = np.random.default_rng(100 + v)
            if v < 3:
                fr, pr = big((len(cuts), T)), []

                def ims():
                    for z, i in cuts:
                        look, A, m = self.vary(rnd, v == 0)
                        pr.append((A, m))
                        t = len(z['offset']) // len(z['clip'])
                        for k in range(T):
                            yield look(self.picture(z, i * t + t // 2 - T // 2 + k))
                self.eye.run(ims(), fr.reshape(-1, 257, self.eye.dim))
                self.fr.append(fr)
                self.pr.append(pr)
            fp, pp = big((50, 97)), []

            def ims():
                for c in range(50):
                    look, A, m = self.vary(rnd, v == 0)
                    pp.append((A, m))
                    for k in range(97):
                        yield look(self.picture(self.p, c * 97 + k))
            self.eye.run(ims(), fp.reshape(-1, 257, self.eye.dim))
            self.fp.append(fp)
            self.pp.append(pp)
            print('version', v, 'encoded', round(time.time() - BEGAN), 's', flush=True)


def im_light(q, light, gamma):
    return (np.clip((q / 255.) ** gamma * light, 0, 1) * 255).astype(np.uint8)


def moved(px, A, m, xyz=None):
    q = px @ A[:, :2].T + A[:, 2]
    if m:
        q = q[..., FLIP, :]
        if xyz is not None:
            xyz = (xyz * [-1, 1, 1])[..., FLIP, :]
    return q, xyz


class Dino:
    dim = 1024

    def __init__(self):
        from transformers import Dinov2Model
        self.net = Dinov2Model.from_pretrained('facebook/dinov2-large').to(DEV, torch.float16).eval()
        self.m, self.s = (torch.tensor(x, device=DEV).view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225]))

    @torch.no_grad()
    def one(self, b):
        x = torch.from_numpy(np.stack(b)).to(DEV).permute(0, 3, 1, 2).float() / 255
        return self.net(((x - self.m) / self.s).half()).last_hidden_state

    def run(self, ims, out, n=128):
        b, at = [], 0
        for im in ims:
            b.append(im)
            if len(b) == n:
                out[at:at + n] = self.one(b).cpu().numpy()
                at, b = at + n, []
        if b:
            out[at:at + len(b)] = self.one(b).cpu().numpy()
            at += len(b)
        assert at == len(out), (at, len(out))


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
    def __init__(self, state, skel, dim=1024):
        super().__init__()
        from models.v2.video2pose.model import RefGuidedVideo2PoseModel
        self.net = RefGuidedVideo2PoseModel(q_dim=256, num_layers=8, num_heads=8, ref_layers=4, img_dim=1024, num_joints=150, use_graph_ref_inner=True, use_graph_temporal_inner=True, use_joint_embed=True)
        self.net.load_state_dict(state)
        self.skel = skel
        self.inp = nn.Identity() if dim == 1024 else nn.Linear(dim, 1024)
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
        a = (self.q(self.h) @ k.transpose(1, 2) * self.sharp.exp() / 128 ** .5).softmax(-1)
        return X, (a @ self.centre).reshape(B, n, N, 2)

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


def reference(D, rnd, species, n):
    """A frame of a training clip of this species: its pose and its picture."""
    P = D.painted
    ok = [c for c in np.flatnonzero((P['species'] == species) & ~P['test'])]
    c, t = rnd.choice(ok, n), rnd.integers(24, 97, n)
    return P['xyz'][c, t], np.stack([D.fp[0][a, b] for a, b in zip(c, t)])


def batches(D, use, seed, n=16):
    """Half real, half painted when both are used."""
    rnd, R, P = np.random.default_rng(seed), D.real, D.painted
    # clips count alike within a place's share, not apes: Bossou's crowded frames would rule otherwise
    ir = np.flatnonzero(~R['test'])
    names, back, count = np.unique(R['clip'][ir], return_inverse=True, return_counts=True)
    pr = 1 / np.sqrt(count[back])
    pr /= pr.sum()
    ip = np.flatnonzero(~P['test'])
    m = {'both': (n, n), 'real': (2 * n, 0), 'painted': (0, 2 * n)}[use]
    while True:
        img, px, xyz, size, src, rx, ri = [], [], [], [], [], [], []
        for i in rnd.choice(ir, m[0], p=pr) if m[0] else []:
            v = rnd.integers(len(D.fr))
            q, _ = moved(R['px'][i], *D.pr[v][i])
            img.append(D.fr[v][i]); px.append(q); xyz.append(np.full((N, 3), np.nan)); size.append(R['size'][i] * abs(D.pr[v][i][0][1, 1])); src.append(R['source'][i])
            a, b = reference(D, rnd, R['species'][i], 1)
            rx.append(a[0]); ri.append(b[0])
        for c in rnd.choice(ip, m[1]) if m[1] else []:
            v, t = rnd.integers(len(D.fp)), rnd.integers(P['first'][c] + 2, 95)
            q, X = moved(P['px'][c, t], *D.pp[v][c], P['xyz'][c, t])
            img.append(D.fp[v][c, t - 2:t + 3]); px.append(q); xyz.append(X); size.append(P['size'][c, t] * abs(D.pp[v][c][0][1, 1])); src.append(-1)
            a, b = reference(D, rnd, P['species'][c], 1)
            rx.append(a[0]); ri.append(b[0])
        g = lambda x, d=torch.float32: torch.as_tensor(np.array(x), dtype=d, device=DEV)
        yield g(img, torch.float16), g(px), g(xyz), g(size), g(src, torch.long), g(rx), g(ri, torch.float16)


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
def answer(net, D, seed=0):
    """Places and 3D for every held-back real ape and every frame of the held-back painted clips. Always the same references."""
    net.eval()
    rnd, R, P, out = np.random.default_rng(7), D.real, D.painted, {}
    it = np.flatnonzero(R['test'])
    ref = {s: reference(D, rnd, s, 1) for s in ('chimp', 'bonobo', 'gorilla')}
    g = lambda x: torch.as_tensor(np.array(x), device=DEV)
    uv, raw, X = [], [], []
    for k in range(0, len(it), 32):
        j = it[k:k + 32]
        a, u = net(g(D.fr[0][j]), g(np.concatenate([ref[s][0] for s in R['species'][j]])).float(), g(np.concatenate([ref[s][1] for s in R['species'][j]])))
        raw.append(u[:, T // 2].cpu().numpy())
        uv.append(net.as_marked(u[:, T // 2], g(R['source'][j])).cpu().numpy())
        X.append(a[:, T // 2].cpu().numpy())
    out.update(real_uv=np.concatenate(uv), real_raw=np.concatenate(raw), real_xyz=np.concatenate(X))
    ux, xx = [], []
    for c in np.flatnonzero(P['test']):
        r = ref[P['species'][c]]
        a, u = net(g(D.fp[0][c][None]), g(r[0]).float(), g(r[1]))
        ux.append(u[0].cpu().numpy())
        xx.append(a[0].cpu().numpy())
    out.update(painted_uv=np.array(ux), painted_xyz=np.array(xx))
    net.train()
    return out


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
        t = slice(int(P['first'][c]), 97)
        X, Y = o['painted_xyz'][k][t], P['xyz'][c][t]
        trunk = np.linalg.norm(Y[:, 1] - Y[:, 0], axis=-1).mean()
        d = (X - Y) / trunk * 100
        ang = {j: float(np.median(np.concatenate([np.abs(bend(X, *q) - bend(Y, *q)) for q in [[NAMES.index(f'{s}_{n}') for n in tri] for s in 'lr']]))) for j, tri in
               dict(elbow=('shoulder', 'elbow', 'wrist'), knee=('hip', 'knee', 'ankle'), hip=('shoulder', 'hip', 'knee')).items()}
        rows.append(dict(clip=str(P['clip'][c]), move=str(P['move'][c]), new=bool(P['move'][c] in NEW_MOVES), error=float(np.median(np.linalg.norm(d, axis=-1)[:, 1:])), depth=float(np.median(np.abs(d[:, 1:, 2]))),
                         flat=float(np.median(np.linalg.norm(d[:, 1:, :2], axis=-1))), place=float(np.median(np.linalg.norm(o['painted_uv'][k][t] - P['px'][c][t], axis=-1) / P['size'][c][t][:, None]) * 100) if 'painted_uv' in o else None, **ang))
    rep['painted'] = rows
    for name, w in (('new_moves', True), ('new_clips', False)):
        rep[name] = {k: float(np.median([r[k] for r in rows if r['new'] == w])) for k in ('error', 'depth', 'flat', 'elbow', 'knee', 'hip')}
    return rep


def published(D, eye, net):
    """The decoder untouched, once on pictures made its way (ape alone on white, tight), once on ours with the background."""
    P, out = D.painted, {}
    masks = np.unpackbits(D.p['mask'], axis=-1).astype(np.uint8)

    def alone(c, t):
        im = D.picture(D.p, c * 97 + t).copy()
        m = cv2.dilate(cv2.resize(masks[c, t], im.shape[1::-1], interpolation=cv2.INTER_LINEAR), np.ones((9, 9), np.uint8))
        im[m == 0] = 255
        y, x = np.where(m)
        x0, y0, w, h = x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1
        s = int(max(w, h) * 1.2)
        q = np.full((s, s, 3), 255, np.uint8)
        a, b = (s - h) // 2, (s - w) // 2
        q[a:a + h, b:b + w] = im[y0:y0 + h, x0:x0 + w]
        return cv2.resize(q, (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240]
    rnd = np.random.default_rng(7)
    test = np.flatnonzero(P['test'])
    for how in ('alone', 'background'):
        xx = []
        ref = {}
        for s in ('chimp', 'bonobo', 'gorilla'):
            c = rnd.choice(np.flatnonzero((P['species'] == s) & ~P['test']))
            ref[s] = (P['xyz'][c, 30][None], eye.one([alone(c, 30)]) if how == 'alone' else torch.as_tensor(np.array(D.fp[0][c, 30][None]), device=DEV))
        for c in test:
            img = torch.cat([eye.one([alone(c, t) for t in range(k, min(k + 48, 97))]) for k in range(0, 97, 48)])[None] if how == 'alone' else torch.as_tensor(np.array(D.fp[0][c][None]), device=DEV)
            r = ref[P['species'][c]]
            with torch.no_grad():
                xx.append(net(img, torch.as_tensor(r[0], device=DEV).float(), r[1])[0][0].cpu().numpy())
        out[how] = np.array(xx)
    cv2.imwrite(str(OUT / 'alone.jpg'), np.concatenate([alone(c, 50) for c in test[:7]], 1)[..., ::-1])
    return out


def average(D):
    """Always the average training pose: the least a reader has to beat."""
    R, P = D.real, D.painted
    it, ip = np.flatnonzero(R['test']), np.flatnonzero(P['test'])
    mean = {s: np.nanmean(((R['px'] - .5) / R['size'][:, None, None])[(R['source'] == s) & ~R['test']], 0) for s in (0, 1)}
    X = np.concatenate([P['xyz'][c][P['first'][c]:] for c in np.flatnonzero(~P['test'])]).mean(0)
    return dict(real_uv=np.stack([mean[R['source'][i]] * R['size'][i] + .5 for i in it]), painted_xyz=np.broadcast_to(X, (len(ip), 97, N, 3)))


def main():
    global BEGAN, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--seeds', type=int, nargs='+', default=(0, 1, 2))
    ap.add_argument('--budget-s', type=float, default=4800)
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
    eye, skel = Dino(), skeleton()
    D = Data(a.data, 4, eye)
    print('train real', int((~D.real['test']).sum()), 'test', int(D.real['test'].sum()), 'painted test', D.painted['clip'][D.painted['test']], 'reach', D.reach, flush=True)
    D.encode()
    rep.update(encode_s=round(time.time() - BEGAN), reach=D.reach)
    net = Reader(state, skel).to(DEV).eval()
    rep['weights_m'] = round(sum(p.numel() for p in net.parameters()) / 1e6, 1)
    keep = dict(test_real=np.flatnonzero(D.real['test']), test_painted=np.flatnonzero(D.painted['test']), px=D.real['px'][D.real['test']], size=D.real['size'][D.real['test']], xyz=D.painted['xyz'][D.painted['test']],
                ppx=D.painted['px'][D.painted['test']], names=NAMES)
    o = average(D)
    rep['score']['average'] = score(D, o)
    for how, X in published(D, eye, net).items():
        rep['score'][f'published_{how}'] = score(D, dict(o, painted_xyz=X))
        rep['score'][f'published_{how}'].pop('forest'), rep['score'][f'published_{how}'].pop('zoo'), rep['score'][f'published_{how}'].pop('per_ape')
        keep[f'published_{how}'] = X.astype(np.float32)
    np.savez_compressed(OUT / 'answers.npz', **keep)
    save()
    short = lambda r: {k: {q: round(v, 1) for q, v in r[k].items() if not isinstance(v, dict)} for k in ('forest', 'zoo', 'new_moves', 'new_clips') if k in r}
    for k, r in rep['score'].items():
        print(k, short(r), flush=True)
    took = 0
    for seed in a.seeds:
        for use in ('both', 'real', 'painted'):
            if time.time() - BEGAN + took * 1.1 > a.budget_s:
                print('no time left for', use, seed, flush=True)
                continue
            t0 = time.time()
            torch.manual_seed(seed)
            net = Reader(state, skel).to(DEV).train()
            new = [p for n, p in net.named_parameters() if not n.startswith('net.')]
            opt = torch.optim.AdamW([dict(params=net.net.parameters(), lr=1e-4), dict(params=new, lr=1e-3)], weight_decay=.01)
            plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100) * .5 * (1 + np.cos(np.pi * i / a.steps)))
            log, B = [], batches(D, use, seed)
            for i in range(a.steps):
                with torch.autocast('cuda', torch.float16, enabled=False):
                    L = losses(net, next(B))
                    total = L['place'] + L['3d'] + L['laid'] + .3 * L['bones']
                opt.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                plan.step()
                if i % 250 == 0 or i == a.steps - 1:
                    log.append(dict(step=i, **{k: round(float(v), 4) for k, v in L.items()}))
                    print(use, seed, log[-1], round(time.time() - t0), 's', flush=True)
                    if not torch.isfinite(total):
                        raise SystemExit('loss is not a number')
            o, name = answer(net, D), f'{use}_{seed}'
            rep['score'][name], rep['runs'][name] = score(D, o), dict(log=log, s=round(time.time() - t0))
            took = time.time() - t0
            keep.update({f'{name}_{k}': v.astype(np.float32) for k, v in o.items()})
            np.savez_compressed(OUT / 'answers.npz', **keep)
            if seed == a.seeds[0] and use == 'both':
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, OUT / 'reader.pt')
            save()
            print(name, short(rep['score'][name]), round(took), 's', flush=True)


if __name__ == '__main__':
    main()
