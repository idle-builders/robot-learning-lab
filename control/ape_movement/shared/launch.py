"""GPU jobs for the ape movement work on Colab: painting first pictures, joints of videos, the Cosmos and Wan experiments, over the WBC launcher's transport, worker and record keeping.

    .venv-control/bin/python -B control/ape_movement/shared/launch.py --job J data --work DIR     # clips and chimp states
    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J bundle|submit --work DIR [--gpu A100]
    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J status|cancel
    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J restore --evidence DIR --work DIR

data: first pictures for the four untrained video jobs. For cosmos-edge-chimp-trial, per split-screen clip, a video whose front half is moved by the solver's whole-frame offset so both halves show
the same instant, and chimp_mocap.py's states for its frames with a weight per state (the limb's confidence).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'control/wbc/compute'))
APE = HERE.parent
WEIGHTS = ('nvidia/Cosmos3-Edge', '09e9b1216e26fbd0e7e3e8472b0b5e5953335c81')
CLIPS = ('biped-hops', 'knuckle-walk-bounce', 'gorilla-chest-beat')
NANO = ('nvidia/Cosmos3-Nano', '2cb71cf6eccc2a8146b1fe1de958835cdb6266d1')


def _baseline(name, model, revision, shift, budget):
    return dict(name=name, timeout_s=budget + 300, argv=['control/ape_movement/cosmos/baseline.py', '--model', model, '--revision',
                revision, '--shift', str(shift), '--images', 'data', '--out', f'evidence/{name}', '--budget-s', str(budget)])


_BASELINE = dict(
    schema='lab.worldmodel.baseline.v1', bootstrap='control/ape_movement/shared/bootstrap.sh', bootstrap_args=[],
    stage_script='control/ape_movement/cosmos/baseline.py', hard_deadline_s=8400, ttl_safety_s=120, reserve_s=240,
    heartbeat_s=300, stall_s=1800, timeouts_s=dict(bootstrap=900),
    provider_policy=dict(executionTimeout=8_700_000, ttl=14_400_000), target='playful-ape-t1',
    question='How well does Cosmos 3 (4B and 16B) already generate a chimpanzee doing our moves, without training?',
    decision='How large the gap is, and so how much chimpanzee data a fine-tune needs (owner, 2026-12-25).',
    cheaper_check='No published chimpanzee or animal results; the only check is to generate them.',
    value='Avoids collecting data for what the model already does.')
JOBS = {
    'cosmos-edge-chimp-trial': dict(
        schema='lab.worldmodel.trial.v1', bootstrap='control/ape_movement/shared/bootstrap.sh', bootstrap_args=list(WEIGHTS),
        stage_script='control/ape_movement/cosmos/trial.py', gpu='A100', hard_deadline_s=5400, ttl_safety_s=120, reserve_s=240,
        heartbeat_s=300, stall_s=900, timeouts_s=dict(bootstrap=1500),
        commands=[dict(name='trial', timeout_s=3300, argv=['control/ape_movement/cosmos/trial.py', '--data', 'data',
                       '--weights', 'weights', '--out', 'evidence/trial', '--train-s', '1800'])],
        provider_policy=dict(executionTimeout=5_700_000, ttl=10_800_000), target='playful-ape-t1',
        question='Does Cosmos 3 Edge (4B) train on one Colab GPU with our chimp skeleton as its action, and does it learn '
                 'to read joints from frames it did not train on better than the mean pose?',
        decision='Whether to build the real-chimp video dataset for a joint video and joint-curve model (owner, 2026-12-25).',
        cheaper_check='Published recipes give no memory figures and use 4-8 GPUs; nothing cheaper answers it.',
        value='A yes gives one model for generating, tracking and checking chimp moves; a no saves the dataset work.'),
    # large cards only (A100, H100, G4): 16B needs about 38 GB (owner, 2026-12-25: wait for them)
    'cosmos-chimp-baseline': dict(_BASELINE, gpu='A100', commands=[
        _baseline('edge', *WEIGHTS, 12., 2400), _baseline('nano', *NANO, 10., 4200)]),
    # Edge alone fits an L4; the first two clips are Super's own (same words and first pictures), so the two sizes can be compared
    'small-cosmos-videos': dict(_BASELINE, gpu='L4', stall_s=2400, commands=[(lambda c: dict(c, argv=c['argv'] + ['--only', 'knuckle-walk:image', 'biped-hops:image', 'vertical-jump:image',
        'knuckle-walk:text', 'leap-onto-crate:image', 'chest-beat:image', 'biped-hops:text', 'forward-roll:image']))(_baseline('edge', *WEIGHTS, 12., 6600))],
        question='Does untrained Cosmos 3 Edge (4B) make a chimpanzee move believably, beside what Super made from the same words and first pictures?',
        decision='Whether a model we can train on one Colab card is a possible start for a primate movement model (owner, 2026-12-28).'),
    # 16B at full precision; on an L4 half the layers wait in main memory (baseline.py's share)
    'nano-cosmos-videos': dict(_BASELINE, gpu='L4', stall_s=2700, commands=[(lambda c: dict(c, argv=c['argv'] + ['--only', 'knuckle-walk:image', 'biped-hops:image', 'vertical-jump:image',
        'chest-beat:image', 'leap-onto-crate:image', 'knuckle-walk:text', 'scramble-log:image', 'biped-run:image', 'forward-roll:image', 'getup-back:image']))(_baseline('nano', *NANO, 10., 6600))],
        question='Does untrained Cosmos 3 Nano (16B) make a chimpanzee move believably, beside what Super (64B) made from the same words and first pictures?',
        decision='Whether Nano is enough or Super is rented (owner, 2026-12-28: "first try the 16B version before super").',
        cheaper_check='VideoPhy-2 gives Nano 60, Super 61, Edge 33 (2609.40358), but nobody shows animals.'),
    'small-wan-videos': dict(_BASELINE, stage_script='control/ape_movement/cosmos/wan_video.py', gpu='L4', stall_s=2700, commands=[dict(name='wan', timeout_s=6900, argv=[
        'control/ape_movement/cosmos/wan_video.py', '--data', 'data', '--out', 'evidence/wan', '--budget-s', '6600', '--only', 'biped-hops:image', 'knuckle-walk:image', 'vertical-jump:image',
        'leap-onto-crate:image', 'knuckle-walk:text', 'chest-beat:image', 'biped-hops:text', 'forward-roll:image', 'biped-hops:image:704x1280'])],
        question='Does untrained Wan2.2-5B make a chimpanzee move more believably than Cosmos 3 Edge from the same first pictures?',
        decision='Which small video model gets our ape clips as training (plan of 2026-12-28, step 1).',
        cheaper_check='Published physics scores favour Wan (48 against 27, 2612.11319), but nobody shows animals.'),
    'read-video': dict(_BASELINE, stage_script='control/ape_movement/trackers/read_video.py', gpu='T4', hard_deadline_s=4800, stall_s=1500, commands=[dict(name='read', timeout_s=3600, argv=[
        'control/ape_movement/trackers/read_video.py', 'read', '--data', 'data', '--out', 'evidence/read'])], provider_policy=dict(executionTimeout=5_100_000, ttl=10_800_000),
        question='Which movements in the generated ape clips we already have can be read as 3D joints and repaired into physically possible ones?',
        decision='Whether generated video gives movements we did not animate ourselves (plan of 2026-12-28, step 3).',
        cheaper_check='None: the clips exist, only reading them needs a card.', value='Tests the plan without generating anything new.'),
    # the goal's version 0: 256p on a T4, 480p on larger cards; a checkpoint.pt among the data makes it go on
    'ape-wam': dict(_BASELINE, stage_script='control/ape_movement/cosmos/ape_wam.py', gpu='L4', hard_deadline_s=8700, stall_s=3000, commands=[dict(name='wam', timeout_s=8000, argv=[
        'control/ape_movement/cosmos/ape_wam.py', 'train', '--data', 'data', '--out', 'evidence/wam', '--budget-s', '7500'])], provider_policy=dict(executionTimeout=9_000_000, ttl=14_400_000),
        question='Can Cosmos 3 Edge learn to make ape videos together with their 3D joints from 36 painted and about 100 plain clips?',
        decision='Whether joint generation is the way to the owner\'s goal of 2026-12-28, or motion first and painting.',
        cheaper_check='No publication shows a new body learned from minutes of video by a model this small.'),
    # MoCapAnything V2's decoder on DINOv2 and on frozen Cosmos 3 Edge, same samples (reader.py); the video encoder wants more than a T4
    'joint-reader': dict(_BASELINE, stage_script='control/ape_movement/trackers/reader.py', gpu='L4', hard_deadline_s=8700, stall_s=2400, commands=[dict(name='reader', timeout_s=8100, argv=[
        'control/ape_movement/trackers/reader.py', '--data', 'data', '--out', 'evidence/reader', '--budget-s', '7500', '--see-until', '3000'])], provider_policy=dict(executionTimeout=9_000_000, ttl=14_400_000),
        question='Does a frozen Cosmos 3 (4B) let the same decoder read ape joints better than a plain picture model does?',
        decision='Whether Super is worth trying for reading joints (owner, 2026-12-27: small Cosmos first).',
        cheaper_check='None: nobody has published joints of animals read from Cosmos.',
        value='Saves the 128 GB model if a picture model reads as well; shows what Super has to add if not.'),
    # the plain ape's depth map keeps pose, size and place (first_picture.py); 19 GB, so an L4 or larger; a T4 swaps layers but has never finished a picture
    'first-pictures': dict(_BASELINE, stage_script='control/ape_movement/videos/first_picture.py', gpu='L4', hard_deadline_s=6000, stall_s=1500, commands=[dict(name='pictures', timeout_s=4500, argv=[
        'control/ape_movement/videos/first_picture.py', 'paint', '--data', 'data', '--out', 'evidence/pictures'])], provider_policy=dict(executionTimeout=6_300_000, ttl=10_800_000),
        question='Can a picture model with depth control paint a real-looking ape exactly over our plain one?',
        decision='Whether the next movement clips start from such pictures instead of the closest of several free ones (owner, 2026-12-27).',
        cheaper_check='None: no published test shows an animal painted over a 3D stand-in with its joints measured.',
        value='Most of the lost clips fail in their first picture.'),
}


def first_frames(work):
    """baseline.py's starting images: the first frame of our generated single-view clip of each move."""
    import imageio.v3 as iio
    src = (APE / 'cosmos/baseline.py').read_text()  # its move list, without importing the worker's packages
    ns = {}
    exec(src[src.index('MOVES = {'):src.index('\n\ndef prompt')], ns)
    out = Path(work) / 'data'
    out.mkdir(parents=True, exist_ok=True)
    for mv in ns['MOVES']:
        clip = ROOT / f"artifacts/ape-video/flow/{ns['IMAGE'].get(mv, mv + '-a')}.mp4"
        iio.imwrite(out / f'{mv}.png', next(iter(iio.imiter(clip))))
        print(mv, clip.name)


def data(work):
    import imageio.v3 as iio
    import numpy as np
    import chimp_mocap as C
    out = Path(work) / 'data'
    out.mkdir(parents=True, exist_ok=True)
    mv = ROOT / 'artifacts/ape-video/multiview'
    fits = ROOT / 'artifacts/chimp/multiview/mocap'
    for clip in CLIPS:
        z = np.load(fits / f'{clip}-chimp3d.npz')
        lag = json.loads((fits / f'fit-{clip}.json').read_text())['clips'][clip]['lag']
        v = iio.imread(mv / f'{clip}-split.mp4')
        t = z['frames']
        frames = np.concatenate([v[t][:, :, :640], v[t + lag][:, :, 640:]], 2)
        w = np.ones(z['states'].shape)
        for k, limb in enumerate(z['limb_names']):
            s, part = str(limb).split('_')
            for j, (n, *_) in enumerate(C.STATE):
                if n.startswith(s + '_') and n.split('_')[1] in (('sh', 'elbow', 'wr') if part == 'arm' else ('hip', 'knee', 'ank')):
                    w[:, j] = np.clip(z['limb_confidence'][:, k], .05, 1)
        iio.imwrite(out / f'{clip}.mp4', frames, fps=24, codec='libx264', quality=9, macro_block_size=8)
        np.savez_compressed(out / f'{clip}.npz', states=z['states'], weights=w, names=np.array([n for n, *_ in C.STATE]))
        print(clip, frames.shape, 'lag', lag, 'mean weight', w.mean().round(2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--job', choices=sorted(JOBS), required=True)
    ap.add_argument('action', choices=('data', 'bundle', 'submit', 'status', 'cancel', 'restore'))
    ap.add_argument('--work', type=Path)
    ap.add_argument('--evidence', type=Path)
    ap.add_argument('--gpu', choices=('T4', 'L4', 'G4', 'A100', 'H100'))
    a = ap.parse_args()
    if a.action == 'data':
        sys.path.insert(0, str(ROOT / 'control/wbc/agility'))
        if a.job in ('cosmos-chimp-baseline', 'small-cosmos-videos', 'nano-cosmos-videos', 'small-wan-videos'):
            return first_frames(a.work)
        if a.job == 'cosmos-edge-chimp-trial':
            return data(a.work)
        ap.error('prepare WORK/data with the job-specific script before bundle (see README.md)')
    import launch as L
    L.PILOT, L.PLAN, L.RECORD = a.job, JOBS[a.job], ROOT / f'.bookkeeping/worldmodel-{a.job}'
    if a.action == 'bundle':
        files = {f'control/ape_movement/{n}': APE / n for n in ('cosmos/trial.py', 'cosmos/baseline.py', 'cosmos/wan_video.py', 'cosmos/ape_wam.py', 'videos/first_picture.py', 'trackers/reader.py', 'trackers/read_video.py', 'shared/bootstrap.sh')}
        files.update({f'data/{p.name}': p for p in sorted(p for p in (a.work / 'data').iterdir() if p.is_file())})
        L.members = lambda motions: files
        L.PLAN = dict(L.PLAN, motion=next(iter(files)))  # the shared bundler checks that its plan's input exists
        (a.work / 'motions').mkdir(exist_ok=True)
        (a.work / 'motions' / Path(L.PLAN['motion']).name).write_bytes(b'')
        result = L.bundle(a.work)
    elif a.action == 'submit':
        L.PLAN = L.read(L.RECORD / 'bundle.json')['plan']
        if a.gpu == 'T4':  # layers or pictures wait in main memory; Colab rejects the large-memory shape for H100 and G4 (HTTP 400, not a lack of cards)
            L.PLAN['high_mem'] = True
            receipt = L.read(L.RECORD / 'bundle.json')
            L.write(L.RECORD / 'bundle.json', dict(receipt, plan=L.PLAN))
        result = L.submit(a.work, gpu=a.gpu)
    elif a.action == 'restore':
        result = L.restore(a.evidence, a.work)
    else:
        result = getattr(L, a.action)()
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
