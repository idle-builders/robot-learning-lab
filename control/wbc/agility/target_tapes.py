"""The target's training tape and held-out validation tape, built on the selected body (R3 with APE0_FEET_SCALE /
APE0_ARM_SCALE / APE0_FIST as for library.py, or a generated model named by APE0_MODEL_DIR).

    .venv-control/bin/python -B control/wbc/agility/target_tapes.py --target playful-ape-t1 --output DIR

Writes, all cheap and exact to regenerate:
  DIR/target/       the target's motions (library.py agility, ape and knuckle catalogues; target names only)
  DIR/heldout/      the validation catalogue (library.py --catalogue validation): the target's held-out motions
  DIR/train/        tape.py over target/ (1 s blends) -> motions.py: the training tape (agility-tape.npz, motions.json)
  DIR/eval/         tape.py over target/ and heldout/, shuffled (seed 7), 0.5 s blends, windows of 4 -> motions.py: the
                    evaluation tape the t1 validation and the t2 trials used
  DIR/build.json    per move the stance change it was built with (library.fitted: {} = R3's stance; sit-back, gait height
                    and lean, all-fours stance where R3's leaves the body's stops),
                    which motions were built, and which this body cannot reach (leg or arm IK beyond its stops), by name
Both tapes clip every joint angle to 0.02 rad inside its stop (tape.py --clip-stops, as the t2 trials): retained R3
rollouts and authored moves may ask for more range than a body has.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import library

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLIP = .02


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(motion, folder):
    """library.main's per-motion output: NAME.npz and its motions.json row."""
    path = folder / f"{motion['name']}.npz"
    corners = motion.pop('corners')
    meta = {k: motion.pop(k) for k in list(motion) if not isinstance(motion[k], np.ndarray)}
    np.savez(path, fps=np.array([meta['fps']]), **motion, **({} if corners is None else dict(corners=corners)))
    if 'hand_contacts' in motion:
        meta['hand_contact_share'] = round(float(motion['hand_contacts'].mean()), 3)
    q = motion['qpos']
    return dict(**meta, frames=len(q), duration_s=round(len(q) / meta['fps'], 3), motion=path.name, sha256=sha(path),
        torso_z_m=[round(float(q[:, 2].min()), 4), round(float(q[:, 2].max()), 4)],
        peak_joint_speed_rad_s=round(float(np.abs(motion['qvel'][:, 6:]).max()), 2))


def build(B, makers, names, folder, order):
    folder.mkdir(parents=True, exist_ok=True)
    rows, unreachable, fits = {}, {}, {}
    for make in makers:
        try:
            motion, change = library.fitted(B, make)
        except (ValueError, FileNotFoundError) as e:  # IK beyond the body's stops, or a retained R3 rollout not on this
            # computer (any body misses it alike): named by the maker's call and its arguments
            kind = 'source missing' if isinstance(e, FileNotFoundError) else 'unreachable'
            unreachable[f"{'/'.join(n for n in make.__code__.co_names if n != 'B')} {make.__defaults__ or ''}"] = f'{kind}: {e}'
            continue
        name = motion['name']
        if name in names and name not in rows:
            rows[name] = save(motion, folder)
            fits[name] = {k: (dict(pitch_deg=round(float(np.degrees(v['pitch'])), 1), **{x: v[x] for x in ('hip_z', 'hip_x', 'ahead')})
                              if k == 'knuckle' else round(float(np.degrees(v)), 1) if k == 'gait_lean' else v) for k, v in change.items()}
    ordered = [rows[n] for n in order if n in rows]
    (folder / 'motions.json').write_text(json.dumps(dict(schema='cove50.agility.motions.v1', fps_generated=library.FPS,
        joint_names=[B.m.joint(i).name for i in range(1, B.m.njnt)], motions=ordered), indent=1) + '\n')
    return ordered, unreachable, fits


def run(*argv):
    subprocess.run([sys.executable, '-B', *map(str, argv)], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--target', default='playful-ape-t1')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--like', type=Path, help='another body\'s output DIR: keep only the motions it built, so both '
        'bodies train and are scored on the same motions (a matched comparison)')
    a = ap.parse_args()
    target = next(t for t in json.loads((ROOT / 'infra/config/targets.json').read_text())['targets'] if t['id'] == a.target)
    out = a.output.resolve()
    B = library.Body()
    makers = library.catalogue(B) + library.ape_catalogue(B) + library.knuckle_catalogue(B)
    keep = set(target['motions']) | set(target['held_out'])
    if a.like:  # the other body's built motions only
        keep = {m['name'] for d in ('target', 'heldout') for m in json.loads((a.like / d / 'motions.json').read_text())['motions']}
    built, lost, fits = build(B, makers, set(target['motions']) & keep, out / 'target', target['motions'])
    held, lost_held, fits_held = build(B, library.validation_catalogue(B), set(target['held_out']) & keep, out / 'heldout',
                                       target['held_out'])
    missing = sorted(set(target['motions']) - {r['name'] for r in built})
    missing_held = sorted(set(target['held_out']) - {r['name'] for r in held})
    record = dict(schema='ape0.target-tapes.v1', target=a.target, like=str(a.like) if a.like else None,
        body=dict(model_dir=os.environ.get('APE0_MODEL_DIR') or 'artifacts/robot/model/timestep (R3)',
                  **{k: os.environ[k] for k in ('APE0_FEET_SCALE', 'APE0_ARM_SCALE', 'APE0_FIST') if os.environ.get(k)}),
        fits=dict(target=fits, held_out=fits_held), target_built=len(built), target_missing=missing, held_out_built=len(held), held_out_missing=missing_held,
        ik_failures=dict(target=lost, held_out=lost_held), clip_stops_rad=CLIP,
        ik_max_miss_m={r['name']: r['ik_max_miss_m'] for r in built + held if r.get('ik_max_miss_m')})
    (out / 'build.json').write_text(json.dumps(record, indent=1) + '\n')
    print(f"target {len(built)}/{len(target['motions'])} built (missing {missing}); held out {len(held)}/{len(target['held_out'])} "
          f'(missing {missing_held})')
    tape, conv = HERE / 'tape.py', HERE.parent / 'motions.py'
    run(tape, '--motions', out / 'target', '--output', out / 'train-tape', '--clip-stops', CLIP)
    run(conv, '--tape', out / 'train-tape', '--output', out / 'train')
    run(tape, '--motions', out / 'target', out / 'heldout', '--output', out / 'eval-tape', '--shuffle', 7, '--blend-s', .5,
        '--windows', 4, '--clip-stops', CLIP)
    run(conv, '--tape', out / 'eval-tape', '--output', out / 'eval')


if __name__ == '__main__':
    main()
