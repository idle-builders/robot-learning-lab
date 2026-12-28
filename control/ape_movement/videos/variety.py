"""The generated training set: which ape, movement, camera, place, light and coat every clip has, and the job files for the rented GPU.

    .venv-pose/bin/python control/ape_movement/videos/variety.py plan SET DIR      DIR/plan.json and DIR/looks.sh: LOOKS text clips per planned clip, for ltx.sh look
    .venv-pose/bin/python control/ape_movement/videos/variety.py refs SET DIR      DIR/ref/CLIP: the plain ape around the clip's first pose, the scorer's reference (laptop)
    .venv-pose/bin/python control/ape_movement/videos/variety.py pick SET DIR POSE scores DIR/looks/CLIP_*.mp4 with the ape model in folder POSE; first pictures to DIR/first
    .venv-pose/bin/python control/ape_movement/videos/variety.py choose SET DIR [CLIP=2 CLIP=0 ...]   after a look at DIR/sheet.png: the scorer sees joints, not species
    .venv-pose/bin/python control/ape_movement/videos/variety.py check SET DIR POSE [CLIP=reason ...]  the painted DIR/painted/CLIP.mp4 against our joints: DIR/check.json, and which to keep
    .venv-pose/bin/python control/ape_movement/videos/variety.py paint SET DIR     DIR/render.sh and DIR/paint.sh from the scores in DIR/pick/CLIP.json

Owner's rule (2026-12-26): every clip differs in place, ape, fur colour, movement and camera at once, the camera always a few degrees elsewhere, some places zoo or
indoor. So values are dealt out of shuffled decks, never tied to each other. Prompts only name what should be seen.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

LOOKS, EVERY = 2, 2  # text clips per planned clip; every how many of their frames is scored
# movement: how the first picture is described, how the whole clip is, seconds in which the first pose may lie (None = anywhere in one cycle)
STAND = 'stands still on all fours on its knuckles'
SEAT = 'sits upright on its rump on the ground, knees bent, feet flat in front, forearms resting on its knees'
DO = dict(
    knuckle_walk=('walks on its knuckles', 'walks on its knuckles', None),
    upright_walk=('stands upright on two bent hind legs like a person, one foot a step ahead, trunk leaning a little forward, both long arms hanging down in the air, the hands far off the ground', 'walks upright on its two hind legs with bent hips and knees, long arms hanging down', None),
    carry_walk=('hobbles along on two feet and one hand; the arm nearer to the camera is folded up and presses a yellow fruit against its chest, that hand far off the ground',
                'hobbles along on two feet and its far hand only; the arm nearer to the camera stays folded and presses a fruit against its chest', None),
    gallop=('gallops fast on all fours', 'gallops fast on all fours', None),
    climb=('climbs up a bare vertical wooden pole, hands and feet on the pole and its body close to it', 'climbs steadily up a bare vertical wooden pole with hands and feet', None),
    chest_beat=(STAND, 'stands on all fours, rises onto its hind legs, drums on its chest with both hands and drops back onto its knuckles', .15),
    look_around=(STAND, 'stands on all fours, rises onto its hind legs, looks around and drops back onto its knuckles', .15),
    sit_down=(STAND, 'stands on all fours, sits down on its rump, rests with its arms on its knees and gets up again', .25),
    squat_jump=('stands upright on two bent hind legs, arms hanging down', 'crouches deeply, jumps straight up with both arms thrown high and lands on its feet', .15),
    sit_eat=(SEAT, 'sits on its rump, picks food from the ground with one hand and puts it in its mouth again and again', None),
    sit_scratch=(SEAT, 'sits on its rump and scratches its own side with long strokes of one hand', .3),
    sit_beg=(SEAT, 'sits on its rump, holds one open hand out in front with a straight arm, waits and takes it back', .4),
    forage=(STAND, 'stands on all fours, picks food from the ground with one hand and puts it in its mouth, the other three limbs stay on the ground', .4),
    drink=(STAND, 'stands on all fours, lowers its chest on bent arms until its mouth is at the ground, drinks and comes up again', .4),
    reach_up=(STAND, 'stands on all fours, rises onto its hind legs, reaches high above its head with one arm, brings the hand down to its mouth and drops back onto its knuckles', .15),
    swagger=(STAND, 'stands on all fours, rises onto its hind legs, waves both raised arms in a threat display and drops back onto its knuckles', .15),
    climb_down=('clings to a bare vertical wooden pole, hands and feet on the pole and its body close to it', 'climbs steadily down a bare vertical wooden pole, rump first, with hands and feet', None),
    arm_hang=('hangs by both straight arms from a long bare horizontal branch that crosses the whole picture, body upright, knees bent, feet in the air far above the ground',
              'hangs by its arms from a long bare horizontal branch, swings to and fro, lets go with one hand and takes hold again', None),
    swing_along=('hangs by its long arms from a long bare horizontal branch that crosses the whole picture, one arm reaching ahead, knees bent, feet in the air far above the ground',
                 'swings hand over hand along a long bare horizontal branch, feet in the air', None),
    rock_back=(SEAT, 'sits on its rump, rolls onto its back, rocks there playfully with its feet in its hands and rolls up again', .3),
    somersault=(STAND, 'crouches, does a playful forward roll over its back and ends on all fours', .2))
ROOM = dict(look_around=.7, chest_beat=.6, squat_jump=1.4, sit_down=.17, climb=.17, gallop=.15, reach_up=1.3, swagger=.95, arm_hang=.05, swing_along=.05, sit_eat=.05, sit_scratch=.05)  # free space above the first pose the movement needs, in heights of the ape (measured on our own clips)
CYCLE = dict(sit_eat=dict.fromkeys(('chimp', 'bonobo', 'gorilla'), 2.2), arm_hang=dict.fromkeys(('chimp', 'bonobo', 'gorilla'), 1.0), swing_along=dict.fromkeys(('chimp', 'bonobo', 'gorilla'), 2.0),
             climb_down=dict(chimp=1.6, bonobo=1.25, gorilla=2.), knuckle_walk=dict(chimp=1.08, bonobo=1.0, gorilla=1.58), carry_walk=dict(chimp=1.08, bonobo=1.0, gorilla=1.58), upright_walk=dict(chimp=.72, bonobo=.8, gorilla=1.4),
             gallop=dict(chimp=.52, bonobo=.52, gorilla=.62), climb=dict(chimp=1.6, bonobo=1.25, gorilla=2.))
MOVE_SET = dict(chimp='upright_walk look_around carry_walk sit_down sit_down gallop climb climb upright_walk'.split(),
                bonobo='upright_walk look_around carry_walk sit_down sit_down gallop climb climb squat_jump squat_jump squat_jump'.split(),
                gorilla='upright_walk look_around carry_walk sit_down sit_down gallop climb climb chest_beat chest_beat chest_beat'.split())
NEW = dict(chimp='carry_walk upright_walk look_around sit_eat sit_scratch swagger arm_hang climb_down rock_back drink'.split(),
           bonobo='upright_walk reach_up sit_beg sit_eat swing_along arm_hang somersault forage carry_walk rock_back'.split(),
           gorilla='chest_beat chest_beat sit_eat sit_down reach_up forage climb_down drink look_around upright_walk'.split())
# no somersault: our trunk does not bend, so the plain ape flips over stretched out like a plank
OVER = dict(chimp='sit_eat sit_beg sit_scratch drink upright_walk swing_along rock_back look_around sit_down'.split(),
            bonobo='sit_eat sit_scratch sit_beg drink upright_walk swing_along rock_back swagger carry_walk'.split(),
            gorilla='sit_eat sit_scratch upright_walk drink forage climb_down chest_beat'.split())
SETS = dict(moves=MOVE_SET, new=NEW, over=OVER)  # over: first pictures painted over our ape (first_picture.py) instead of looks and pick
VIEWS = dict(  # camera turn, height, words
    side=(12, .35, 'Seen exactly from the side, facing left'),
    low=(0, .12, 'Seen from the side by a camera close to the ground, facing left'),
    front=(48, .35, 'Seen at an angle from the front, facing left and a little towards the camera, so that its face, chest and left side show'),
    rear=(-35, .4, 'Seen at an angle from behind, facing away to the left, so that its back and left side show'),
    high=(18, 1.2, 'Seen from the side by a raised camera that looks down on it, facing left'))
OUTSIDE = dict(clearing='on short green grass at the edge of a forest', savanna='on short yellow savanna grass, a few acacias far behind', river='on a sandy river bank', track='on a red earth track between low bushes',
               meadow='on a misty mountain meadow', rocks='on flat grey rock with tufts of grass', lake='on a muddy lake shore, reeds behind', forest='on a forest floor covered with brown leaves, tree trunks behind',
               clay='on bare cracked clay, dry bushes behind', gravel='on a gravel plain, hills far behind', zoo_lawn='on the mown lawn of an outdoor zoo enclosure, a concrete wall and a climbing frame behind',
               zoo_sand='on the raked sand of an outdoor zoo enclosure, artificial rocks and a fence behind')
INSIDE = dict(zoo_hall='in a large indoor zoo enclosure with a smooth concrete floor and artificial rock walls', ape_house='in an ape house with straw on the floor and pale plaster walls',
              glass='in a bright zoo hall with wood chips on the floor and a glass front behind', climbing='in an indoor climbing hall with a rubber floor and wooden platforms behind',
              room='in a bare light room with a grey floor and a plain grey wall', barn='in a wooden barn with a dusty earth floor and plank walls')
SUN = ('Soft overcast light', 'Low golden evening sun from the side', 'Hazy early morning light', 'Bright midday sun with short shadows', 'Dull light after rain, the ground still damp', 'Cool dim light before sunset')
LAMP = ('Soft daylight from a skylight', 'Even light from ceiling lamps', 'Low sun through a large window')
BODY = dict(
    # "chimpanzee" with a grey back or a shaggy coat comes out as a gorilla, "pygmy chimpanzee" alone sometimes with a tail (2026-12-26)
    chimp=('A common chimpanzee with big bare round ears, a wrinkled pale brown face and a long flat upper lip', ('a black coat', 'a dark brown coat', 'a thin black coat and a dark face', 'a black coat with a brown sheen',
           'a black coat and a few grey hairs on the chin')),
    bonobo=('A pygmy chimpanzee, a slender great ape with a long slim trunk, narrow chest, long legs and a small round head', (
        'sleek jet black hair and a black face', 'fine black hair, tufts on the cheeks and pink lips', 'short brownish black hair and a dark face', 'long silky black hair parted on the head')),
    gorilla=('A lean, long-limbed adult gorilla with much space between belly and ground', (
        'charcoal hair with a silver-grey back and a rusty crown', 'dense black hair all over', 'dark grey-brown hair with a silver-grey back', 'black hair with a grey back and a dark brown crown')))
FRAME = 'Wide full-body shot: the whole animal from head to feet is in the frame with plenty of space around it, hands and feet clearly visible. '
FAR = ' Filmed from far away: the animal is small and stands in the lower half of the picture, with a lot of empty space above it.'
WILD = 'Real BBC wildlife documentary footage, muted true-to-life colours, telephoto lens, background softly out of focus, tack sharp fur, fast shutter.'
KEPT = 'Real documentary footage filmed in a zoo, muted true-to-life colours, background slightly out of focus, tack sharp fur, fast shutter.'


def deck(values, n, rnd):
    """n values that use every one equally often, in random order without the same one twice in a row where possible."""
    out = []
    while len(out) < n:
        v = list(values)
        rnd.shuffle(v)
        if out and v[0] == out[-1]:
            v.append(v.pop(0))
        out += v
    return out[:n]


def plan(which):
    rnd = random.Random(which)
    clips = [(a, m) for a in BODY for m in (SETS[which][a] if which in SETS else ['knuckle_walk'] * 10)]
    rnd.shuffle(clips)
    n = len(clips)
    places = deck(list(OUTSIDE), n, rnd)
    for i, inside in zip(rnd.sample(range(n), n // 3), deck(list(INSIDE), n // 3, rnd)):
        places[i] = inside
    views, sun, lamp = deck(list(VIEWS), n, rnd), deck(SUN, n, rnd), deck(LAMP, n, rnd)
    coats = {a: deck(c, n, rnd) for a, (_, c) in BODY.items()}
    out = []
    for i, (ape, move) in enumerate(clips):
        yaw, up, seen = VIEWS[views[i]]
        inside = places[i] in INSIDE
        where, light, coat = (INSIDE if inside else OUTSIDE)[places[i]], lamp[i] if inside else sun[i], coats[ape].pop()
        words = lambda what: f'{BODY[ape][0]} with {coat} {what} {where}. {seen}. {light}. {FRAME}{KEPT if inside or places[i].startswith("zoo") else WILD}'
        out.append(dict(clip=f'{which[0]}{i:02d}_{ape}', ape=ape, move=move, view=views[i], place=places[i], light=light, coat=coat, yaw=round(yaw + rnd.uniform(-9, 9), 1), up=round(up + rnd.uniform(-.08, .1), 2),
                        scene='room' if inside else rnd.choice(('hedge', 'open')), look=words(DO[move][0]) + (FAR if ROOM.get(move, 0) > .5 else ''), prompt=words(DO[move][1]), window=DO[move][2] or CYCLE[move][ape], cyclic=DO[move][2] is None))
    return out


def boxes(mask, scale=1):
    import numpy as np
    out = []
    for m in mask:
        y, x = np.where(m)
        out.append([x.min(), y.min(), x.max(), y.max()])
    return np.array(out, float) * scale


def find(names, pose, here):
    names = [n for n in names if not (pose / f'out/{n}.npz').exists() or (pose / f'out/{n}.npz').stat().st_mtime < (pose / f'in/{n}.mp4').stat().st_mtime]
    if not names:
        return
    subprocess.run(['bash', here.parent / 'trackers/ape_pose.sh', pose, *names], check=True, stdout=subprocess.DEVNULL)


def older(a, b):
    return not a.exists() or a.stat().st_mtime < b.stat().st_mtime


def pick(P, d, pose, here, only_read=False):
    import cv2
    import imageio.v3 as iio
    import numpy as np
    names = []
    for p in P:
        r = d / 'ref' / p['clip'] / p['ape']
        g = pose / f'in/ref-{p["clip"]}.mp4'
        if older(g, r / 'truth.npz'):
            np.save(pose / f'in/ref-{p["clip"]}.npy', boxes(np.load(r / 'truth.npz')['mask']))
            iio.imwrite(g, np.load(r / 'natural.npy'), fps=24, codec='libx264', quality=10, macro_block_size=8)
        names.append(f'ref-{p["clip"]}')
        for f in sorted((d / 'looks').glob(f'{p["clip"]}_?.mp4')) + sorted((d / 'looks').glob(f'{p["clip"]}[ab].mp4')):
            if older(pose / 'in' / f.name, f):
                iio.imwrite(pose / 'in' / f.name, iio.imread(f)[::EVERY], fps=12, codec='libx264', quality=9, macro_block_size=8)
            names.append(f.stem)
    find(names, pose, here)
    if only_read:
        return
    sheet = []
    for k in ('pick', 'first'):
        (d / k).mkdir(exist_ok=True)
    for p in P:
        c = p['clip']
        found = [pose / f'out/{n}.npz' for n in names if n.startswith(c)]
        j = d / f'pick/{c}.json'
        subprocess.run([sys.executable, here / 'ape_pick.py', '--plain', pose / f'out/ref-{c}.npz', '--truth', d / 'ref' / c / p['ape'] / 'truth.npz', '--json', j, '--room', str(ROOM.get(p['move'], .05)), '.1', '--found', *found], check=True, stdout=subprocess.DEVNULL)
        Q = json.loads(j.read_text())
        row = []
        for q in Q:
            q['frame'] *= EVERY
            im = iio.imread(d / f'looks/{q["clip"]}.mp4')[q['frame']]
            q['png'] = im[:, ::-1] if q['mirror'] else im
            row.append(cv2.putText(cv2.resize(q['png'], (640, 363)).copy(), f'{q["clip"]} {p["move"]} {q["score"]:.1f}', (8, 26), 0, .7, (255, 255, 0), 2))
        sheet.append(np.concatenate(row, 1))
        iio.imwrite(d / f'first/{c}.png', Q[0].pop('png'))
        [q.pop('png', None) for q in Q]
        j.write_text(json.dumps(Q, indent=1))
        print(f'{c:12} {p["move"]:13} {p["view"]:6} {Q[0]["score"]:5.1f} %')
    if len(sheet) % 2:
        sheet.append(sheet[0] * 0)
    iio.imwrite(d / 'sheet.png', np.concatenate([np.concatenate(sheet[i:i + 2], 1) for i in range(0, len(sheet), 2)]))


def roomy(box, room):
    """Smaller box on the same spot, so that a movement that rises stays in the picture. The picture itself stays as it is: the painter drops its larger ape for ours within
    8 frames and keeps the background clean (tried 2026-12-27; shrinking the picture too only left patches)."""
    x0, y0, x1, y1 = box
    foot = min(y1, .95)
    f = min(1., (foot - .03) / ((1 + room) * (y1 - y0)))
    cx = min(max((x0 + x1) / 2, .3), .7)
    return [cx - (x1 - x0) / 2 * f, foot - (y1 - y0) * f, cx + (x1 - x0) / 2 * f, foot]


def choose(P, d, words):
    """After looking at DIR/sheet.png: CLIP=2 takes the second candidate, CLIP=0 leaves the clip out (wrong species, a tail, a second animal)."""
    import imageio.v3 as iio
    want = dict(w.split('=') for w in words)
    for c, k in want.items():
        j = d / f'pick/{c}.json'
        if k == '2':
            Q = json.loads(j.read_text())[::-1]
            j.write_text(json.dumps(Q, indent=1))
            im = iio.imread(d / f'looks/{Q[0]["clip"]}.mp4')[Q[0]['frame']]
            iio.imwrite(d / f'first/{c}.png', im[:, ::-1] if Q[0]['mirror'] else im)
    (d / 'left-out.json').write_text(json.dumps([p for p in P if want.get(p['clip']) == '0'], indent=1))
    late = json.loads((d / 'late.json').read_text()) if (d / 'late.json').exists() else []  # chosen before, left over from another round
    (d / 'plan.json').write_text(json.dumps([p for p in P if want.get(p['clip']) != '0'] + late, indent=1))
    (d / 'go').touch()


def check(P, d, pose, here, words=()):
    # the finder cannot see a third arm or a wrong animal: reasons to drop a clip found by eye stay in DIR/eye.json
    eye = json.loads((d / 'eye.json').read_text()) if (d / 'eye.json').exists() else {}
    eye.update(w.split('=', 1) for w in words)
    (d / 'eye.json').write_text(json.dumps(eye, indent=1))
    import numpy as np
    sys.path.insert(0, str(here.parent / 'trackers'))
    from ape_pose_check import compare
    missing = [p['clip'] for p in P if not (d / f'painted/{p["clip"]}.mp4').exists()]
    P = [p for p in P if p['clip'] not in missing]
    if missing:
        print('not painted:', *missing)
    names = []
    for p in P:
        c = p['clip']
        b = boxes(np.load(d / f'painted/{c}.npz')['mask'])
        for k, scale in ((f'{c}_plain', 1), (c, 2)):
            f, g = d / f'painted/{k}.mp4', pose / f'in/{k}.mp4'
            if not g.exists() or g.read_bytes() != f.read_bytes():
                g.write_bytes(f.read_bytes())
            np.save(pose / f'in/{k}.npy', b * scale)
            names.append(k)
    find(names, pose, here)
    out = []
    for p in P:
        c = p['clip']
        z = np.load(d / f'painted/{c}.npz')
        # our ape replaces the one in the first picture within 8 frames when the pose is close, but needs up to a second in the movements
        first = 8 if p['move'] == 'knuckle_walk' else 24
        px, J, (H, W) = z['px'][first:], [str(j) for j in z['joints']], z['mask'].shape[1:]
        there = ((px >= 0) & (px < [W, H])).all(2)
        body = float(there[:, [J.index(j) for j in ('head', 'neck', 'l_shoulder', 'r_shoulder', 'l_hip', 'r_hip')]].all(1).mean())
        a, b = (compare(d / f'painted/{c}.npz', pose / f'out/{k}.npz', first) for k in (f'{c}_plain', c))
        # The finder misreads hidden arms and cut-off heads on the plain ape too: a joint counts only where it is seen, in the picture and read right on the plain one.
        see = z['visible'][first:].astype(bool) & there
        size = lambda e: np.linalg.norm(e, axis=1)
        ok = {}
        for k in a:
            of = ['l_hip', 'r_hip'] if k == 'hip' else [k]
            seen = there[:, [J.index(j) for j in of]].all(1) if k in ('hip', 'neck') or 'shoulder' in k else see[:, J.index(k)]
            ok[k] = seen[:len(a[k])] & (size(a[k]) < 25)
        judged = {g: np.concatenate([b[k][ok[k]] - a[k][ok[k]] for k in b if k.endswith(g)]) for g in ('neck', 'shoulder', 'hip', 'elbow', 'wrist', 'knee', 'ankle')}
        shift = {g: float(np.linalg.norm(np.median(v, 0))) if len(v) >= 20 else None for g, v in judged.items()}
        err = {g: float(np.median(np.concatenate([size(b[k][ok[k]]) for k in b if k.endswith(g)]))) if shift[g] is not None else None for g in ('elbow', 'knee')}
        lost = float(np.mean(np.concatenate([size(b[k][ok[k]]) > 25 for k in b if k[:2] in ('l_', 'r_')])))
        read = float(np.mean(np.concatenate([ok[k] for k in ok])))  # share of joints and frames the finder could judge at all
        why = [t for t, bad in (('body leaves the picture', body < .75), ('too little to judge', None in shift.values() or read < .5), ('shift', max(v or 0 for v in shift.values()) >= 12),
                                ('elbow or knee', max(v or 0 for v in err.values()) >= 15), ('lost joints', lost >= .15), (f'by eye: {eye.get(c)}', c in eye)) if bad]
        out.append(dict(clip=c, first_frame=first, move=p['move'], view=p['view'], keep=not why, why=why, shift=shift, limb_error=err, lost=lost, judged=read, body_in_picture=body))
        g = max((k for k in shift if shift[k] is not None), key=shift.get)
        n = lambda v: '  - ' if v is None else f'{v:4.1f}'
        print(f'{c:12} {p["move"]:13} {p["view"]:6} {"DROP" if why else "keep"}  largest shift {shift[g]:4.1f} % ({g})  elbow {n(err["elbow"])} knee {n(err["knee"])} %  lost {lost:.0%}  judged {read:.0%}  body in picture {body:.0%}  {", ".join(why)}')
    (d / 'check.json').write_text(json.dumps(out, indent=1))
    print(sum(o['keep'] for o in out), 'of', len(out), 'kept')


def main():
    what, which, d = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    d.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    if what == 'plan':
        P = plan(which)
        (d / 'plan.json').write_text(json.dumps(P, indent=1))
        (d / 'looks.sh').write_text('\n'.join(['cd /root'] + [f'bash ltx.sh look {p["clip"]}_{"ab"[k]} {700 + 60 * k + i} "{p["look"]}"' for k in range(LOOKS) for i, p in enumerate(P)]) + '\necho ALL\n')
        for p in P:
            print(f'{p["clip"]:12} {p["move"]:13} {p["view"]:6}{p["yaw"]:6.1f} {p["place"]:10} {p["light"][:28]:28} {p["coat"]}')
        return
    P = json.loads((d / 'plan.json').read_text())
    if what == 'refs':
        for p in P:
            if not (d / 'ref' / p['clip'] / p['ape'] / 'truth.npz').exists():
                subprocess.run([sys.executable, here.parent / 'shared/plain_ape.py', '--species', p['ape'], '--move', p['move'], '--out', d / 'ref' / p['clip'], '--format', 'ltx', '--fps', '12', '--frames', str(max(3, round(p['window'] * 12))),
                                f'--yaw={p["yaw"]}', '--up', str(p['up']), '--scene', p['scene']], check=True)
        return
    if what == 'choose':
        return choose(P, d, sys.argv[4:])
    if what == 'read':  # the finder's part of pick for the clips that are here already
        return pick(P, d, Path(sys.argv[4]), here, True)
    if what == 'pick':
        return pick(P, d, Path(sys.argv[4]), here)
    if what == 'check':
        return check(P, d, Path(sys.argv[4]), here, sys.argv[5:])
    render, paint = [], []
    for i, p in enumerate(P):
        n, q = p['clip'], json.loads((d / 'pick' / f'{p["clip"]}.json').read_text())[0]
        b = roomy(q['box'], ROOM.get(p['move'], .05))
        render.append(f'python plain_ape.py --species {p["ape"]} --move {p["move"]} --out l_{n} --format ltx --yaw={p["yaw"]} --up {p["up"]} --scene {p["scene"]} --start {q["start"] if p["cyclic"] else 0:.3f} --fit '
                      f'{b[0]:.4f} {b[1]:.4f} {b[2]:.4f} {b[3]:.4f} > /dev/null; cp l_{n}/{p["ape"]}/truth.npz out/{n}.npz; python -c "import numpy as np, imageio.v3 as iio; '
                      f'iio.imwrite(\'out/{n}_plain.mp4\', np.load(\'l_{n}/{p["ape"]}/natural.npy\'), fps=24, codec=\'libx264\', quality=10, macro_block_size=8)"; rm -r l_{n}; echo {n} plain')
        paint.append(f'while [ ! -f out/{n}.npz ] || [ ! -s out/{n}_plain.mp4 ] || [ -d l_{n} ]; do sleep 2; done; bash ltx.sh paint {n} out/{n}_plain.mp4 {n}.png "{p["prompt"]}" --seed {i + 1}')
    (d / 'render.sh').write_text('\n'.join(['cd /root'] + render) + '\necho RENDERED\n')
    (d / 'paint.sh').write_text('\n'.join(['cd /root'] + paint) + '\necho ALL\n')


if __name__ == '__main__':
    main()
