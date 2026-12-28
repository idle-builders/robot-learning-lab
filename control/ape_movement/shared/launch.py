"""GPU jobs for the ape movement data on Colab, over the WBC launcher's transport, worker and record keeping.

    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J bundle|submit --work DIR [--gpu L4]      DIR/data holds the job's inputs
    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J status|cancel
    .venv-colab/bin/python -B control/ape_movement/shared/launch.py --job J restore --evidence DIR --work DIR
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'control/wbc/compute'))
SCRIPTS = ('control/ape_movement/videos/first_picture.py', 'control/ape_movement/training_data/reader.py', 'control/ape_movement/training_data/read_video.py', 'control/ape_movement/shared/bootstrap.sh')
_JOB = dict(
    schema='lab.ape-movement.job.v1', bootstrap='control/ape_movement/shared/bootstrap.sh', bootstrap_args=[],
    hard_deadline_s=8400, ttl_safety_s=120, reserve_s=240, heartbeat_s=300, stall_s=1800, timeouts_s=dict(bootstrap=900),
    provider_policy=dict(executionTimeout=8_700_000, ttl=14_400_000), target='playful-ape-t1')
JOBS = {
    'read-video': dict(_JOB, stage_script='control/ape_movement/training_data/read_video.py', gpu='T4', hard_deadline_s=4800, stall_s=1500, commands=[dict(name='read', timeout_s=3600, argv=[
        'control/ape_movement/training_data/read_video.py', 'read', '--data', 'data', '--out', 'evidence/read'])], provider_policy=dict(executionTimeout=5_100_000, ttl=10_800_000),
        question='Which movements in the generated ape clips we already have can be read as 3D joints and repaired into physically possible ones?',
        decision='Whether generated video gives movements we did not animate ourselves (plan of 2026-12-28, step 3).',
        cheaper_check='None: the clips exist, only reading them needs a card.', value='Tests the plan without generating anything new.'),
    # MoCapAnything V2's decoder on DINOv2 and on frozen Cosmos 3 Edge, same samples (reader.py); the video encoder wants more than a T4
    'joint-reader': dict(_JOB, stage_script='control/ape_movement/training_data/reader.py', gpu='L4', hard_deadline_s=8700, stall_s=2400, commands=[dict(name='reader', timeout_s=8100, argv=[
        'control/ape_movement/training_data/reader.py', '--data', 'data', '--out', 'evidence/reader', '--budget-s', '7500', '--see-until', '3000'])], provider_policy=dict(executionTimeout=9_000_000, ttl=14_400_000),
        question='Does a frozen Cosmos 3 (4B) let the same decoder read ape joints better than a plain picture model does?',
        decision='Whether Super is worth trying for reading joints (owner, 2026-12-27: small Cosmos first).',
        cheaper_check='None: nobody has published joints of animals read from Cosmos.',
        value='Saves the 128 GB model if a picture model reads as well; shows what Super has to add if not.'),
    # the plain ape's depth map keeps pose, size and place (first_picture.py); 19 GB, so an L4 or larger; a T4 swaps layers but has never finished a picture
    'first-pictures': dict(_JOB, stage_script='control/ape_movement/videos/first_picture.py', gpu='L4', hard_deadline_s=6000, stall_s=1500, commands=[dict(name='pictures', timeout_s=4500, argv=[
        'control/ape_movement/videos/first_picture.py', 'paint', '--data', 'data', '--out', 'evidence/pictures'])], provider_policy=dict(executionTimeout=6_300_000, ttl=10_800_000),
        question='Can a picture model with depth control paint a real-looking ape exactly over our plain one?',
        decision='Whether the next movement clips start from such pictures instead of the closest of several free ones (owner, 2026-12-27).',
        cheaper_check='None: no published test shows an animal painted over a 3D stand-in with its joints measured.',
        value='Most of the lost clips fail in their first picture.'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--job', choices=sorted(JOBS), required=True)
    ap.add_argument('action', choices=('bundle', 'submit', 'status', 'cancel', 'restore'))
    ap.add_argument('--work', type=Path)
    ap.add_argument('--evidence', type=Path)
    ap.add_argument('--gpu', choices=('T4', 'L4', 'G4', 'A100', 'H100'))
    a = ap.parse_args()
    import launch as L
    L.PILOT, L.PLAN, L.RECORD = a.job, JOBS[a.job], ROOT / f'.bookkeeping/worldmodel-{a.job}'
    if a.action == 'bundle':
        files = {n: ROOT / n for n in SCRIPTS}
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
