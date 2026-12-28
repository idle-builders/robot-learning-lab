"""Version 0 of the goal: one model that makes an ape video and its 3D joints together. Cosmos 3 Edge (4B), whose per-frame "action" stream carries our joints, trained with small adapters on one card.

    .venv-pose/bin/python control/ape_movement/cosmos/ape_wam.py data OUT_DIR PAINTED_CLIPS_DIR      laptop: painted and plain clips with their joints, cut to the model's shape
    python ape_wam.py train --data DIR --out DIR [--tier 256|480] [--use painted|both]      GPU (launch.py's job ape-wam); goes on from DIR/checkpoint.pt when it is there

A frame's 57 numbers: 18 joints from the hips' middle and the way of the hips since the window's first frame, metres, axes right / up / towards the camera (the camera turns with the ape's side, never around it).
Modes, as the model was made for: picture and words -> video + joints (what we want), video -> joints, joints -> video. Noise as NVIDIA trains it (waver, shift 3 at 256p, 5 at 480p), video and action weighted alike.
Held back everywhere, plain versions too: drink, swing_along, swagger, climb_down and five clips of known movements (reader.py). Corrections to trial.py after a review by Codex: docs/research/ape-cosmos.md.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

NEW_MOVES = ('drink', 'swing_along', 'swagger', 'climb_down')
NEW_CLIPS = ('set/chimp06', 'set/bonobo05', 'set/gorilla02', 'set2/w04_chimp', 'set3/n24_gorilla')
EDGE = ('nvidia/Cosmos3-Edge', '09e9b1216e26fbd0e7e3e8472b0b5e5953335c81')
DOMAIN, FPS, LEN, DIM = 10, 24., 49, 57  # 10: a retired robot's place in the released table
SHAPE = {256: (192, 320), 480: (480, 832)}
LORA = ['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']
MODES = (('policy', .6), ('inverse_dynamics', .25), ('forward_dynamics', .15))


# ---------------------------------------------------------------- laptop

def data(out, repaint):
    import imageio.v2 as imageio
    import imageio.v3 as iio
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training_data'))
    from reader_data import camera
    SETS = Path(__file__).resolve().parents[1] / 'videos/sets'
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ('kind', 'clip', 'move', 'ape', 'words', 'first', 'xyz', 'cam')}
    w = imageio.get_writer(out / 'clips.mp4', fps=24, codec='libx264', quality=None, macro_block_size=8, output_params=['-crf', '14', '-preset', 'fast', '-g', '97'])
    H, W = SHAPE[480]
    for d in ('set', 'set2', 'set3', 'set4', 'set5'):
        plan = {r['clip']: r for r in json.loads((SETS / d / 'plan.json').read_text())}
        good = {r['clip']: r for r in json.loads((SETS / d / 'check.json').read_text()) if r['keep']}
        for c, p in plan.items():
            f = repaint / d / 'painted' / f'{c}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            J = [str(j) for j in z['joints']]
            for kind, v in (('painted', f.with_suffix('.mp4')), ('plain', f.with_name(f'{c}_plain.mp4'))):
                if not v.exists() or kind == 'painted' and c not in good:
                    continue
                F = iio.imread(v)
                h, wide = F.shape[1:3]
                s, x0 = H / h, (wide - h * W / H) / 2  # the middle of the picture, full height
                if len(F) != 97 or len(z['xyz']) != 97 or not np.isfinite(z['xyz']).all():
                    print('left out', d, c, kind, len(F))
                    continue
                px = z['px'].astype(float) * (wide / z['mask'].shape[2])
                px = np.stack([(px[..., 0] - x0) * s / W, px[..., 1] * s / H], -1)  # shares of the cut
                if ((px < 0) | (px > 1)).any(-1).mean() > .02:
                    print('ape leaves the picture', d, c, kind)
                    continue
                for q in F:
                    w.append_data(cv2.warpAffine(q, np.array([[s, 0, -x0 * s], [0, s, 0.]]), (W, H), flags=cv2.INTER_AREA))
                X = z['xyz'].astype(float)
                rows['cam'].append([camera(a, b) for a, b in zip(X, px)])
                rows['xyz'].append(X)
                ape = re.search('chimp|bonobo|gorilla', c)[0]
                words = p['prompt'] if kind == 'painted' else re.sub(r'\s*(Real documentary footage|Real footage)[^.]*\.', '', p['prompt']) + f' Plain computer animation of a simple smooth {ape} figure without fur, flat colours, empty scene.'
                for k, x in dict(kind=kind, clip=f'{d}/{c}', move=p.get('move') or 'knuckle_walk', ape=ape, words=words, first=good[c].get('first_frame', 8) if kind == 'painted' else 0).items():
                    rows[k].append(x)
        print(d, len(rows['clip']), flush=True)
    w.close()
    np.savez_compressed(out / 'clips.npz', joints=J, **{k: np.array(v) for k, v in rows.items()})
    k, m = np.array(rows['kind']), np.array(rows['move'])
    print({a: int((k == a).sum()) for a in ('painted', 'plain')}, 'pictures', len(k) * 97, round((out / 'clips.mp4').stat().st_size / 1e6), 'MB')


# ---------------------------------------------------------------- both

def held(z):
    """Clips nothing is trained on; True also for the plain twin of a held-back painted clip."""
    return np.isin(z['move'], NEW_MOVES) | np.isin(z['clip'], NEW_CLIPS)


def axes(P):
    """Right, up, towards the camera, as rows, from a camera of the window's first frame."""
    r = np.cross(P[2, :3], [0, 0, 1.])
    r /= np.linalg.norm(r)
    return np.stack([r, [0, 0, 1.], np.cross(r, [0, 0, 1.])])


def numbers(X, P0, J):
    """(frames, 57) of a window's world joints; the first frame's hips are the origin."""
    A, hips = axes(P0), X[:, [J.index('l_hip'), J.index('r_hip')]].mean(1)
    return np.concatenate([((X - hips[:, None]) @ A.T).reshape(len(X), -1), (hips - hips[0]) @ A.T], 1)


def joints(a, P0, hips0):
    """Back to world joints."""
    A = axes(P0)
    return a[:, :54].reshape(-1, 18, 3) @ A + ((a[:, 54:] @ A) + hips0)[:, None]


def mirrored(a, J):
    b = a.copy()
    q = b[:, :54].reshape(-1, 18, 3)[:, [J.index({'l': 'r', 'r': 'l'}[j[0]] + j[1:]) if j[1] == '_' else i for i, j in enumerate(J)]] * [-1, 1, 1]
    b[:, :54] = q.reshape(len(b), -1)
    b[:, 54] *= -1
    return b


def swap(words):
    return re.sub(r'\b(left|right)\b', lambda m: dict(left='right', right='left')[m[0]], words)


# ---------------------------------------------------------------- GPU

def train(a):
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    import torch
    import torch.nn.functional as F
    from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler
    from diffusers.pipelines.cosmos import pipeline_cosmos3_omni as C3
    from peft import LoraConfig
    began, DEV = time.time(), 'cuda'
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rnd = np.random.default_rng(0)
    z = dict(np.load(a.data / 'clips.npz'))
    J, test = [str(j) for j in z['joints']], held(z)
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    tier = a.tier or (480 if gb > 20 else 256)
    H, W = SHAPE[tier]
    rep = dict(gpu=torch.cuda.get_device_name(0), tier=tier, args={k: str(v) for k, v in vars(a).items()}, log=[], held=[], read=[])
    save = lambda: (a.out / 'report.json').write_text(json.dumps(rep, indent=1))

    # pictures
    cap, V = cv2.VideoCapture(str(a.data / 'clips.mp4')), []
    for i in range(len(z['clip'])):
        V.append(np.stack([cv2.resize(cap.read()[1][..., ::-1], (W, H), interpolation=cv2.INTER_AREA) for _ in range(97)]))
    use = ~test & (np.isin(z['kind'], ['painted'] if a.use == 'painted' else ['painted', 'plain']))

    pipe = Cosmos3OmniPipeline.from_pretrained(EDGE[0], revision=EDGE[1], torch_dtype=torch.bfloat16, enable_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=10., use_karras_sigmas=False)
    pipe.vae.to(dtype=torch.float32)
    pipe.to(DEV)
    pipe.set_progress_bar_config(disable=True)
    t = pipe.transformer
    t.requires_grad_(False)
    t.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=LORA, init_lora_weights='gaussian'))
    slot = []
    for layer in (t.action_proj_in, t.action_proj_out):
        layer.float()
        w = layer.fc.weight.data
        w[DOMAIN] = torch.randn_like(w[DOMAIN]) * w[[1, 2, 3, 7, 8, 9]].std()
        layer.bias.weight.data[DOMAIN] = 0
        for p in (layer.fc.weight, layer.bias.weight):  # only our row learns
            p.requires_grad_(True)
            p.register_hook(lambda g: g * (torch.arange(len(g), device=g.device) == DOMAIN)[:, None])
            slot.append(p)
    mark = torch.nn.Parameter(t.action_modality_embed.data.float().clone())  # learned here in full precision; the model's own half-precision copy adds nothing
    t.action_modality_embed.data.zero_()
    slot.append(mark)
    t.action_proj_in.register_forward_pre_hook(lambda m, i: (i[0].float(), i[1]))
    t.action_proj_in.register_forward_hook(lambda m, i, o: (o + mark).to(torch.bfloat16))
    t.action_proj_out.register_forward_pre_hook(lambda m, i: (i[0].float(), i[1]))
    inner = t.forward

    def forward(*x, **kw):
        with torch.autocast('cuda', torch.bfloat16):
            return inner(*x, **kw)
    t.forward = forward
    params = dict({n: p for n, p in t.named_parameters() if p.requires_grad}, mark=mark)
    for p in params.values():
        p.data = p.data.float()
    ids = {id(p) for p in slot}
    lora = [p for p in params.values() if id(p) not in ids]
    if tier > 256:
        t.enable_gradient_checkpointing()
    C3._EMBODIMENT_TO_DOMAIN_ID['ape'], C3._EMBODIMENT_TO_RAW_ACTION_DIM['ape'] = DOMAIN, DIM
    rep['trained_million'] = round(sum(p.numel() for p in lora) / 1e6, 1)
    print({k: rep[k] for k in ('gpu', 'tier', 'trained_million')}, 'clips', int(use.sum()), 'held back', int(test.sum()), 'loaded', round(time.time() - began), 's', flush=True)

    starts = {i: list(range(int(z['first'][i]), 97 - LEN + 1, 8)) for i in range(len(V))}
    pool = np.concatenate([numbers(z['xyz'][i][s:s + LEN], z['cam'][i][s], J)[1:] for i in np.flatnonzero(use) for s in starts[i]])
    pool = np.concatenate([pool, mirrored(pool, J)])
    mean, std = pool.mean(0), np.maximum(pool.std(0), .03)
    mean[54:] = 0

    @torch.no_grad()
    def encode(v):
        return pipe._encode_video(torch.from_numpy(np.ascontiguousarray(v)).to(DEV).permute(3, 0, 1, 2)[None].float() / 127.5 - 1).float()

    def window(i, s, flip):
        v, n = V[i][s:s + LEN], numbers(z['xyz'][i][s:s + LEN], z['cam'][i][s], J)
        if flip:
            v, n = v[:, :, ::-1], mirrored(n, J)
        return v, torch.tensor((n[1:] - mean) / std, dtype=torch.float32), swap(str(z['words'][i])) if flip else str(z['words'][i])

    packs = {}

    def pack(words, mode, x0):
        if (words, mode) not in packs:
            ids_, _ = pipe.tokenize_prompt(words, None, num_frames=LEN, height=H, width=W, fps=FPS, action_mode=mode, action_view_point=None)
            text, n = pipe._prepare_text_segment(ids_, device=DEV), x0.shape[2]
            given = list(range(n)) if mode == 'inverse_dynamics' else [0]
            vis = pipe._prepare_vision_segment(x0, True, text['vision_start_temporal_offset'], FPS, text['und_len'], DEV, given)
            act = pipe._prepare_action_segment(torch.zeros(LEN - 1, 64), list(range(LEN - 1)) if mode == 'forward_dynamics' else [], text['vision_start_temporal_offset'], FPS, text['und_len'] + vis['num_vision_tokens'], DEV)
            packs[words, mode] = dict(text, **vis, **act, given=given, position_ids=torch.cat([text['text_mrope_ids'], vis['vision_mrope_ids'], act['action_mrope_ids']], 1),
                                      sequence_length=text['und_len'] + vis['num_vision_tokens'] + act['action_len'])
        return packs[words, mode]
    KEYS = ('input_ids', 'text_indexes', 'position_ids', 'und_len', 'sequence_length', 'vision_token_shapes', 'vision_sequence_indexes', 'vision_mse_loss_indexes', 'vision_noisy_frame_indexes', 'action_token_shapes',
            'action_sequence_indexes', 'action_mse_loss_indexes', 'action_noisy_frame_indexes')

    def loss(item, mode, sigma, gen=None):
        x0, n, words = item
        x0, a0 = x0.to(DEV).float(), F.pad(n.to(DEV), (0, 64 - DIM))
        s = pack(words, mode, x0)
        ev = torch.randn(x0.shape, device=DEV, generator=gen)
        ea = F.pad(torch.randn(n.shape, device=DEV, generator=gen), (0, 64 - DIM))
        mv = torch.ones(x0.shape[2], device=DEV)
        mv[s['given']] = 0
        mv = mv.view(1, 1, -1, 1, 1)
        xt = torch.where(mv > 0, (1 - sigma) * x0 + sigma * ev, x0)
        given = mode == 'forward_dynamics'
        at = a0 if given else (1 - sigma) * a0 + sigma * ea
        pv, _, pa = t(**{k: s[k] for k in KEYS}, vision_tokens=[xt.to(torch.bfloat16)], action_tokens=[at.to(torch.bfloat16)], vision_timesteps=torch.full((s['num_noisy_vision_tokens'],), sigma * 1000, device=DEV),
                      action_timesteps=torch.full((s['num_noisy_action_tokens'],), sigma * 1000, device=DEV), action_domain_ids=[torch.tensor([DOMAIN], device=DEV)], return_dict=False)
        lv = la = x0.new_zeros(())
        if mode != 'inverse_dynamics':
            lv = ((pv[0].float() - (ev - x0)) ** 2 * mv).sum() / (mv.sum() * x0[0, :, 0].numel())
        if not given:
            la = ((pa[0].float()[:, :DIM] - (ea - a0)[:, :DIM]) ** 2).mean()
        return lv, la

    def noise(u=None):
        u = rnd.random() if u is None else u
        x = 1 - u - 1.29 * (np.cos(np.pi / 2 * u) ** 2 - 1 + u)
        k = 3. if tier == 256 else 5.
        return float(np.clip(k * x / (1 + (k - 1) * x), .001, .999))

    @torch.no_grad()
    def exam(step):
        """The same held-back and training windows with the same noise every time: a growing gap means copying."""
        t.eval()
        row = dict(step=step)
        some = list(bank)[::max(1, len(bank) // 14)][:14]
        for name, items in (('held', list(quiz.values())), ('seen', [bank[k] for k in some])):
            for mode in ('policy', 'inverse_dynamics'):
                got = [[float(x) for x in loss(it, mode, sg, torch.Generator(DEV).manual_seed(j))] for j, it in enumerate(items) for sg in (.3, .6, .85)]
                v, n = np.mean(got, 0)
                row[f'{name}_{mode[:7]}'] = [round(float(v), 4), round(float(n), 4)]
        t.train()
        rep['held'].append(row)
        print('exam [video, joints]', row, flush=True)
        save()

    def make(item, i, s, mode, seed=0, steps=30):
        kw = dict(video=[C3.Image.fromarray(f) for f in V[i][s:s + LEN]]) if mode == 'inverse_dynamics' else dict(image=C3.Image.fromarray(V[i][s]))
        with torch.no_grad():
            o = pipe(prompt=item[2], action=C3.CosmosActionCondition(mode=mode, chunk_size=LEN - 1, domain_name='ape', resolution_tier=tier, view_point=None, **kw), fps=FPS, num_inference_steps=steps, guidance_scale=1.,
                     output_type='latent' if mode == 'inverse_dynamics' else 'np', enable_safety_check=False, generator=torch.Generator(DEV).manual_seed(seed))
        return o, o.action[0].float().cpu().numpy()[:, :DIM] * std + mean

    def show(step, films):
        """Joints read from held-back clips; and new videos with their joints from held-back first pictures."""
        import imageio.v3 as iio
        torch.cuda.empty_cache()
        pipe.vae.to(DEV)
        t.eval()
        errs = []
        keep = {}
        for (i, s), item in quiz.items() if step else ():  # nothing to read before the joints' slot has learned
            _, n = make(item, i, s, 'inverse_dynamics')
            y = item[1].numpy() * std + mean
            X, Y = n[:, :54].reshape(-1, 18, 3), y[:, :54].reshape(-1, 18, 3)
            trunk = np.linalg.norm(Y[:, J.index('neck')] - (Y[:, J.index('l_hip')] + Y[:, J.index('r_hip')]) / 2, axis=-1).mean()
            avg = np.broadcast_to(mean[:54].reshape(18, 3), Y.shape)
            e = [float(np.median(np.linalg.norm(q - Y, axis=-1)) / trunk * 100) for q in (X, avg)]
            errs.append(dict(clip=str(z['clip'][i]), move=str(z['move'][i]), error=round(e[0], 1), average_pose=round(e[1], 1), way=round(float(np.linalg.norm(n[-1, 54:] - y[-1, 54:]) / trunk * 100), 1)))
            keep[f'read_{i}'] = n
        if errs:
            new = [r['error'] for r in errs if r['move'] in NEW_MOVES], [r['error'] for r in errs if r['move'] not in NEW_MOVES]
            rep['read'].append(dict(step=step, clips=errs, new_moves=round(float(np.median(new[0])), 1), new_clips=round(float(np.median(new[1])), 1)))
            print('joints read from video, % of trunk:', {k: rep['read'][-1][k] for k in ('step', 'new_moves', 'new_clips')}, 'average pose', round(float(np.median([r['average_pose'] for r in errs])), 1), flush=True)
        # one of each held-back movement first
        order = sorted(quiz, key=lambda k: ([str(z['move'][q[0]]) for q in quiz if q <= k].count(str(z['move'][k[0]])), str(z['move'][k[0]]) not in NEW_MOVES, k))
        for i, s in order[:films]:
            item = quiz[i, s]
            o, n = make(item, i, s, 'policy')
            v = (np.asarray(o.video).reshape(-1, *np.asarray(o.video).shape[-3:]).clip(0, 1) * 255).round().astype(np.uint8)
            iio.imwrite(a.out / f'made-{step:05d}-{i}.mp4', v, fps=24, codec='libx264', quality=8, macro_block_size=8)
            keep[f'made_{i}'] = n
            np.savez_compressed(a.out / f'numbers-{step:05d}.npz', **keep)
        pipe.vae.to('cpu')
        torch.cuda.empty_cache()
        t.train()
        save()

    def rehearse():
        """Every step once, before the slow encoding: an error or a full card shows in minutes."""
        vae = pipe.vae
        i = int(np.flatnonzero(use)[0])
        k = int(z['first'][i])
        v, n, words = window(i, k, 0)
        t0 = time.time()
        full = encode(v)
        t1 = time.time()
        vae.to(dtype=torch.float16)
        half = encode(v)
        t2 = time.time()
        off = float((half - full).abs().mean() / full.abs().mean())
        if not off < .01:  # also when it is not a number
            vae.to(dtype=torch.float32)
        rep['encoding'] = dict(full_s=round(t1 - t0, 1), half_s=round(t2 - t1, 1), half_differs_percent=round(off * 100, 2), used='half' if off < .01 else 'full')
        item = full.half().cpu(), n, words
        vae.to('cpu')  # not needed while learning
        torch.cuda.empty_cache()
        t.train()
        for again in range(2):
            try:
                torch.cuda.reset_peak_memory_stats()
                t3 = time.time()
                for mode, _ in MODES:
                    lv, la = loss(item, mode, .7)
                    (lv + la).backward()
                    assert np.isfinite([float(lv), float(la)]).all(), mode
                rep['three_passes_s'] = round(time.time() - t3, 1)
                break
            except torch.cuda.OutOfMemoryError:
                if again or t.is_gradient_checkpointing:
                    raise
                t.enable_gradient_checkpointing()
            torch.cuda.empty_cache()
        without = [n for n, p in params.items() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not without, f'nothing learned by {without[:5]}'
        for p in params.values():
            p.grad = None
        rep['gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if rep['gb'] > .8 * gb:  # longer words and the optimiser need the rest
            t.enable_gradient_checkpointing()
        vae.to(DEV)
        t.eval()
        t4 = time.time()
        for mode in ('policy', 'inverse_dynamics'):
            _, x = make(item, i, k, mode, steps=2)
            assert x.shape == (LEN - 1, DIM) and np.isfinite(x).all(), (mode, x.shape)
        rep['two_short_makes_s'] = round(time.time() - t4, 1)
        t.train()
        print('rehearsed', {k: rep[k] for k in ('encoding', 'three_passes_s', 'gb', 'two_short_makes_s')}, 'checkpointing', t.is_gradient_checkpointing, flush=True)
        save()

    rehearse()
    kept = f'encoded-{tier}-{a.use}.pt'
    if (a.data / kept).exists():
        c = torch.load(a.data / kept, map_location='cpu', weights_only=True)
        bank, quiz = ({tuple(k): (x, n, w) for k, x, n, w in c[q]} for q in ('bank', 'quiz'))
    else:
        bank = {}
        for i in np.flatnonzero(use):
            plain = z['kind'][i] == 'plain'  # plenty of these: three windows, one of the two sides; encoding is slow
            for s in (starts[i][::3] if plain else starts[i] if tier == 256 else starts[i][::2]):
                for flip in ([int(rnd.random() < .5)] if plain else (0, 1)):
                    v, n, words = window(i, s, flip)
                    bank[int(i), s, flip] = encode(v).half().cpu(), n, words
        quiz = [(int(i), int(z['first'][i])) for i in np.flatnonzero(test & (z['kind'] == 'painted'))]
        quiz = {k: (encode(window(*k, 0)[0]).half().cpu(), *window(*k, 0)[1:]) for k in quiz}
        torch.save({q: [[list(k), *x] for k, x in d.items()] for q, d in (('bank', bank), ('quiz', quiz))}, a.out / kept)  # the next job starts from it
    pipe.vae.to(dtype=torch.float32)
    print(len(bank), 'windows,', len(quiz), 'held back, ready after', round(time.time() - began), 's', flush=True)

    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr), dict(params=slot, lr=5 * a.lr)], betas=(.9, .95), weight_decay=0)
    base, step = [g['lr'] for g in opt.param_groups], 0
    if (a.data / 'checkpoint.pt').exists():
        c = torch.load(a.data / 'checkpoint.pt', map_location=DEV, weights_only=True)
        for n, p in params.items():
            p.data.copy_(c['params'][n])
        opt.load_state_dict(c['opt'])
        step, mean, std = c['step'], c['mean'].cpu().numpy(), c['std'].cpu().numpy()
        rnd = np.random.default_rng(step)
        print('going on from step', step, flush=True)
    elif not (a.data / kept).exists():  # a job that starts from encoded clips follows one that made these
        show(0, a.films)
    pipe.vae.to('cpu')
    torch.cuda.empty_cache()
    exam(step)
    # the painted clips are few: half of all draws, movements alike
    keys = list(bank)
    group = [(str(z['kind'][k[0]]), str(z['move'][k[0]])) for k in keys]
    kinds = {g[0] for g in group}
    pr = np.array([1 / group.count(g) / len({h for h in group if h[0] == g[0]}) / len(kinds) for g in group])
    pr /= pr.sum()
    names, probs = [m for m, _ in MODES], [p for _, p in MODES]
    first, hist, t0 = step, [], time.time()
    leave = a.budget_s - a.keep_s
    while step < a.steps and time.time() - began < leave:
        step += 1
        for g, b in zip(opt.param_groups, base):
            g['lr'] = b * min(1, (step - 0) / 50)
        for _ in range(a.accumulate):
            mode = names[rnd.choice(3, p=probs)]
            pick, sigma = bank[keys[rnd.choice(len(keys), p=pr)]], noise()
            for again in range(2):
                try:
                    lv, la = loss(pick, mode, sigma)
                    ((lv + la) / a.accumulate).backward()
                    break
                except torch.cuda.OutOfMemoryError:
                    if again or t.is_gradient_checkpointing:
                        raise
                    print('card full at step', step, '- computing more, keeping less', flush=True)
                    t.enable_gradient_checkpointing()
                lv = la = None
                torch.cuda.empty_cache()
            hist.append((mode, float(lv), float(la)))
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == first + 5 or step % 50 == 0:
            r = hist[-400:]
            avg = lambda k, m: round(float(np.mean([x[k] for x in r if x[0] == m] or [0])), 4)
            rep['log'].append(dict(step=step, s=round(time.time() - t0), video=avg(1, 'policy'), joints=avg(2, 'policy'), joints_from_video=avg(2, 'inverse_dynamics'), video_from_joints=avg(1, 'forward_dynamics'),
                                   gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)))
            print(rep['log'][-1], flush=True)
            save()
            if not np.isfinite(hist[-1][1:]).all():
                raise SystemExit('loss is not a number')
        if step % a.exam == 0:
            exam(step)
            torch.save(dict(params={n: p.data for n, p in params.items()}, opt=opt.state_dict(), step=step, mean=torch.tensor(mean), std=torch.tensor(std)), a.out / 'checkpoint.pt')
    exam(step)
    torch.save(dict(params={n: p.data for n, p in params.items()}, opt=opt.state_dict(), step=step, mean=torch.tensor(mean), std=torch.tensor(std)), a.out / 'checkpoint.pt')
    show(step, len(quiz) if gb > 20 else 6)
    print('done, step', step, round(time.time() - began), 's', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'data':
        data(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('what')
        ap.add_argument('--data', type=Path, required=True)
        ap.add_argument('--out', type=Path, required=True)
        ap.add_argument('--tier', type=int, default=0, help='0: 480 on a card above 20 GB, else 256')
        ap.add_argument('--use', choices=('painted', 'both'), default='both')
        ap.add_argument('--rank', type=int, default=16)
        ap.add_argument('--lr', type=float, default=1e-4)
        ap.add_argument('--steps', type=int, default=100000)
        ap.add_argument('--accumulate', type=int, default=4)
        ap.add_argument('--exam', type=int, default=100)
        ap.add_argument('--films', type=int, default=4)
        ap.add_argument('--budget-s', type=float, required=True)
        ap.add_argument('--keep-s', type=float, default=1500, help='kept for the last videos')
        train(ap.parse_args())
