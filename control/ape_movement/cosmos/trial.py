"""One-GPU trial: can Cosmos 3 Edge (4B) take our chimp skeleton as its action, on one Colab GPU, and learn at all?

Runs on the Colab worker only (launch.py). The model denoises video latents and an action vector per frame together;
the chimp takes a retired robot's body slot (DOMAIN), its action is chimp_mocap.py's 35 states per frame, normalised.
Trained: LoRA on the generation pathway plus the action input and output layers. The loss is the flow matching the
Diffusers pipeline samples with (x_t = (1 - s) x_0 + s e, target e - x_0), over the pipeline's own packing.

Modes per training step (MODES): policy (first frame and text -> video and joints), inverse (video -> joints), forward
(first frame and joints -> video).

Test: windows cut from each clip's last frames, which no training window touches. Error of the joints read from video,
against always answering the training frames' mean pose of that clip and against holding its last training pose. The same
three clips supply training and test, so this shows whether the setup learns, not whether it generalises to new clips.
"""
import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import Cosmos3OmniPipeline
from diffusers.pipelines.cosmos import pipeline_cosmos3_omni as C3
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image

DOMAIN = 10  # unused in the released model's registry ("retired embodiments")
DEV = 'cuda'
FPS = 24.
LORA = ['add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']
MODES = (('inverse_dynamics', .45), ('policy', .4), ('forward_dynamics', .15))
CAPTION = {'biped-hops': 'A young chimpanzee stands upright on grass and hops in place with its arms raised.',
           'knuckle-walk-bounce': 'A young chimpanzee knuckle-walks on grass, then rises onto its hind legs and bounces.',
           'gorilla-chest-beat': 'A young chimpanzee stands up on grass, beats its chest and drops back onto its knuckles.'}


def load(weights):
    pipe = Cosmos3OmniPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16, enable_safety_checker=False)
    pipe.vae.to(dtype=torch.float32)
    pipe.to(DEV)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def add_chimp(pipe, dim, rank):
    """Freeze the model; add LoRA on the generation pathway and a fresh chimp slot in the action layers."""
    t = pipe.transformer
    t.requires_grad_(False)
    t.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=LORA, init_lora_weights='gaussian'))
    for layer in (t.action_proj_in, t.action_proj_out):
        layer.float()
        w = layer.fc.weight.data
        used = w[[1, 2, 3, 7, 8, 9]]
        w[DOMAIN] = torch.randn_like(w[DOMAIN]) * used.std()
        layer.bias.weight.data[DOMAIN] = 0
        layer.requires_grad_(True)
    # trained layers are float32 inside a bfloat16 model: cast at their edges, and run every pass under autocast (the
    # pipeline's own calls too), but not the video encoder, which stays float32 outside it
    t.action_proj_in.register_forward_pre_hook(lambda m, i: (i[0].float(), i[1]))
    t.action_proj_in.register_forward_hook(lambda m, i, o: o.to(torch.bfloat16))
    t.action_proj_out.register_forward_pre_hook(lambda m, i: (i[0].float(), i[1]))
    inner = t.forward

    def forward(*args, **kw):
        with torch.autocast('cuda', torch.bfloat16):
            return inner(*args, **kw)
    t.forward = forward
    train = [p for p in t.parameters() if p.requires_grad]
    for p in train:
        p.data = p.data.float()
    C3._EMBODIMENT_TO_DOMAIN_ID['chimp'] = DOMAIN
    C3._EMBODIMENT_TO_RAW_ACTION_DIM['chimp'] = dim
    return train


def static(pipe, caption, latents, mode, chunk, size):
    """The pipeline's packing of one sample: text, vision and action segments and what is given in this mode."""
    h, w = size
    ids, _ = pipe.tokenize_prompt(caption, None, num_frames=chunk + 1, height=h, width=w, fps=FPS, action_mode=mode,
                                  action_view_point='concat_view')
    text = pipe._prepare_text_segment(ids, device=DEV)
    n = latents.shape[2]
    given = list(range(n)) if mode == 'inverse_dynamics' else [0]
    vis = pipe._prepare_vision_segment(latents, True, text['vision_start_temporal_offset'], FPS, text['und_len'], DEV, given)
    act = pipe._prepare_action_segment(torch.zeros(chunk, 64), list(range(chunk)) if mode == 'forward_dynamics' else [],
                                       text['vision_start_temporal_offset'], FPS, text['und_len'] + vis['num_vision_tokens'], DEV)
    return dict(text, **vis, **act, given=given,
                position_ids=torch.cat([text['text_mrope_ids'], vis['vision_mrope_ids'], act['action_mrope_ids']], 1),
                sequence_length=text['und_len'] + vis['num_vision_tokens'] + act['action_len'])


KEYS = ('input_ids', 'text_indexes', 'position_ids', 'und_len', 'sequence_length', 'vision_token_shapes',
        'vision_sequence_indexes', 'vision_mse_loss_indexes', 'vision_noisy_frame_indexes', 'action_token_shapes',
        'action_sequence_indexes', 'action_mse_loss_indexes', 'action_noisy_frame_indexes')


def loss_fn(pipe, s, x0, a0, aw, dim, mode, sigma):
    """Flow-matching loss of one sample; aw weighs each action entry (the solver's confidence)."""
    a = F.pad(a0, (0, 64 - dim))
    ev, ea = torch.randn_like(x0), F.pad(torch.randn_like(a0), (0, 64 - dim))
    mv = torch.ones(x0.shape[2], device=DEV)
    mv[s['given']] = 0
    mv = mv.view(1, 1, -1, 1, 1)
    xt = torch.where(mv > 0, (1 - sigma) * x0 + sigma * ev, x0)
    noisy_a = mode != 'forward_dynamics'
    at = (1 - sigma) * a + sigma * ea if noisy_a else a
    ts = float(sigma) * 1000
    pv, _, pa = pipe.transformer(
        **{k: s[k] for k in KEYS}, vision_tokens=[xt.to(torch.bfloat16)], action_tokens=[at.to(torch.bfloat16)],
        vision_timesteps=torch.full((s['num_noisy_vision_tokens'],), ts, device=DEV),
        action_timesteps=torch.full((s['num_noisy_action_tokens'],), ts, device=DEV),
        action_domain_ids=[torch.tensor([DOMAIN], device=DEV)], return_dict=False)
    lv = la = x0.new_zeros(())
    if mode != 'inverse_dynamics':
        lv = ((pv[0].float() - (ev - x0)) ** 2 * mv).sum() / (mv.sum() * x0[0, :, 0].numel())
    if noisy_a:
        e2 = (pa[0].float()[:, :dim] - (ea - a)[:, :dim]) ** 2
        la = (e2 * aw).sum() / aw.sum()
    return lv, la


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--chunk', type=int, default=24)
    ap.add_argument('--tier', type=int, default=480)
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--train-s', type=float, default=2400)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--lr', type=float, default=1e-4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rep = dict(gpu=torch.cuda.get_device_name(0), gpu_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
               args={k: str(v) for k, v in vars(a).items()}, memory=[], log=[], evals=[])

    def save():
        (a.out / 'report.json').write_text(json.dumps(dict(rep, native={}), indent=1))

    pipe = load(a.weights)
    rep['loaded_gb'] = round(torch.cuda.memory_allocated() / 1e9, 1)
    print('loaded', rep['loaded_gb'], 'GB on', rep['gpu'], flush=True)

    clips = []
    for f in sorted(a.data.glob('*.npz')):
        z = np.load(f)
        video = iio.imread(f.with_suffix('.mp4'))
        n = min(len(video), len(z['states']))
        clips.append(dict(name=f.stem, video=video[:n], states=z['states'][:n].astype(np.float32),
                          conf=z['weights'][:n].astype(np.float32)))
    dim = clips[0]['states'].shape[1]
    cut = [len(c['video']) - a.chunk - 1 for c in clips]  # the last chunk + 1 frames of each clip are the test window
    rep['clips'] = [dict(name=c['name'], frames=len(c['video']), test_from=k) for c, k in zip(clips, cut)]
    pool = np.concatenate([c['states'][:k] for c, k in zip(clips, cut)])
    # the root's place is relative to the window's first frame, so its spread is of displacements
    disp = np.concatenate([c['states'][a.chunk:k, :3] - c['states'][:k - a.chunk, :3] for c, k in zip(clips, cut)])
    mean, std = pool.mean(0), np.maximum(pool.std(0), .05)
    mean[:3], std[:3] = 0, np.maximum(disp.std(0), .05)

    def window(ci, t0, chunk):
        c = clips[ci]
        st = c['states'][t0:t0 + chunk + 1].copy()
        st[:, :3] -= st[0, :3]
        act = torch.from_numpy((st[1:] - mean) / std).to(DEV)  # token t goes with frame t + 1
        return c['video'][t0:t0 + chunk + 1], act, torch.from_numpy(c['conf'][t0 + 1:t0 + chunk + 1]).to(DEV)

    @torch.no_grad()
    def encode(frames, tier, chunk):
        frames = [Image.fromarray(f) for f in frames]
        x, size, h, w = pipe._prepare_action_video_conditioning(frames, tier, chunk + 1, device=DEV, dtype=torch.float32)
        return pipe._remove_action_video_padding_from_latent(pipe._encode_video(x).float(), size), (h, w)

    train = add_chimp(pipe, dim, a.rank)
    pipe.transformer.enable_gradient_checkpointing()
    rep['trained_million'] = round(sum(p.numel() for p in train) / 1e6, 1)
    opt = torch.optim.AdamW(train, lr=a.lr, betas=(.9, .95), weight_decay=0)

    # 1. does it fit: one full training step per size
    for tier, chunk in ((256, 24), (480, 24), (480, 64)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            v, act, w = window(0, 0, chunk)
            x0, size = encode(v, tier, chunk)
            s = static(pipe, CAPTION[clips[0]['name']], x0, 'policy', chunk, size)
            t = time.time()
            lv, la = loss_fn(pipe, s, x0, act, w, dim, 'policy', torch.tensor(.5, device=DEV))
            (lv + la).backward()
            torch.cuda.synchronize()
            row = dict(tier=tier, frames=chunk + 1, tokens=int(s['sequence_length']), step_s=round(time.time() - t, 2),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        except torch.cuda.OutOfMemoryError as exc:
            row = dict(tier=tier, frames=chunk + 1, oom=str(exc)[:200])
        opt.zero_grad(set_to_none=True)
        rep['memory'].append(row)
        print('memory', row, flush=True)
        save()

    # 2. latents and packing of every training window, once
    cache = {}
    for ci, (c, k) in enumerate(zip(clips, cut)):
        for t0 in range(0, k - a.chunk, 2):
            v, act, w = window(ci, t0, a.chunk)
            x0, size = encode(v, a.tier, a.chunk)
            cache[ci, t0] = (x0.half().cpu(), act, w)
    packs = {(ci, m): static(pipe, CAPTION[c['name']], cache[ci, 0][0].to(DEV).float(), m, a.chunk, size)
             for ci, c in enumerate(clips) for m, _ in MODES}
    print(len(cache), 'training windows', flush=True)

    def evaluate(step, media):
        """Joints read from the test and one training window of each clip; optionally video and joints from one frame."""
        pipe.transformer.eval()
        for ci, c in enumerate(clips):
            for split, t0 in (('test', cut[ci]), ('train', 0)):
                v, act, w = window(ci, t0, a.chunk)
                frames = [Image.fromarray(f) for f in v]
                cond = lambda mode, **kw: C3.CosmosActionCondition(mode=mode, chunk_size=a.chunk, domain_name='chimp',
                                                                   resolution_tier=a.tier, view_point='concat_view', **kw)
                common = dict(prompt=CAPTION[c['name']], fps=FPS, num_inference_steps=30, enable_safety_check=False,
                              generator=torch.Generator(DEV).manual_seed(0))
                with torch.no_grad():
                    out = pipe(action=cond('inverse_dynamics', video=frames), guidance_scale=1., output_type='latent', **common)
                pred = out.action[0].float().numpy()
                truth, ww = act.cpu().numpy(), w.cpu().numpy()
                rmse = lambda p: round(float(np.sqrt(((p - truth) ** 2 * ww).sum() / ww.sum())), 3)
                seen = (c['states'][:cut[ci]] - mean) / std
                hold = seen[-1:].repeat(a.chunk, 0)
                avg = seen.mean(0, keepdims=True).repeat(a.chunk, 0)
                for b in (hold, avg):
                    b[:, :3] = 0  # both baselines stay in place
                rep['evals'].append(dict(step=step, clip=c['name'], split=split, model=rmse(pred), mean_pose=rmse(avg),
                                         hold_pose=rmse(hold)))
                print('eval', rep['evals'][-1], flush=True)
                np.savez_compressed(a.out / f"joints-{c['name']}-{split}-{step}.npz", pred=pred * std + mean,
                                    truth=truth * std + mean, first_frame=t0)
                if media and split == 'test':
                    with torch.no_grad():
                        out = pipe(action=cond('policy', image=frames[0]), guidance_scale=1., output_type='np', **common)
                    iio.imwrite(a.out / f"generated-{c['name']}-{step}.mp4", (np.asarray(out.video) * 255).astype(np.uint8),
                                fps=int(FPS))
                    np.savez_compressed(a.out / f"generated-{c['name']}-{step}.npz", pred=out.action[0].float().numpy() * std + mean)
        pipe.transformer.train()
        save()

    evaluate(0, True)
    began, keys, hist = time.time(), list(cache), []
    names, probs = [m for m, _ in MODES], [p for _, p in MODES]
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g['lr'] = a.lr * min(1, step / 100)
        ci, t0 = keys[rng.integers(len(keys))]
        mode = names[rng.choice(len(names), p=probs)]
        x0, act, w = cache[ci, t0]
        sigma = torch.sigmoid(torch.randn((), device=DEV) + (0. if mode == 'inverse_dynamics' else .8)).clamp(.001, .999)
        lv, la = loss_fn(pipe, packs[ci, mode], x0.to(DEV).float(), act, w, dim, mode, sigma)
        (lv + la).backward()
        torch.nn.utils.clip_grad_norm_(train, 1.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append((mode, float(lv), float(la)))
        if step % 50 == 0:
            r = hist[-200:]
            avg = lambda k, on: round(float(np.mean([x[k] for x in r if x[0] in on] or [np.nan])), 4)
            row = dict(step=step, s=round(time.time() - began), video=avg(1, ('policy', 'forward_dynamics')),
                       joints_from_video=avg(2, ('inverse_dynamics',)), joints_with_video=avg(2, ('policy',)))
            rep['log'].append({k: (None if v != v else v) for k, v in row.items()})
            print(rep['log'][-1], flush=True)
        if step in (500, 1500):
            evaluate(step, False)
        if time.time() - began > a.train_s:
            break
    evaluate(step, True)
    rep['steps'] = step
    rep['train_peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    t = pipe.transformer
    torch.save(dict(lora=get_peft_model_state_dict(t), mean=mean, std=std, domain=DOMAIN,
                    action={n: getattr(t, n).fc.weight[DOMAIN].detach().cpu() for n in ('action_proj_in', 'action_proj_out')},
                    bias={n: getattr(t, n).bias.weight[DOMAIN].detach().cpu() for n in ('action_proj_in', 'action_proj_out')}),
               a.out / 'chimp-adapter.pt')
    save()


if __name__ == '__main__':
    main()
