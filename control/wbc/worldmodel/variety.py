"""The knuckle-walk set: which ape, camera, place, light and coat every clip has, and the job files for the rented GPU.

    .venv-pose/bin/python control/wbc/worldmodel/variety.py views DIR     plain walks of one stride per ape and camera, the scorer's reference (laptop)
    .venv-pose/bin/python control/wbc/worldmodel/variety.py looks DIR     DIR/looks.sh: LOOKS text clips per planned clip, for ltx.sh look
    .venv-pose/bin/python control/wbc/worldmodel/variety.py paint DIR     DIR/paint.sh from the scores DIR/pick/CLIP.json

Every clip changes several things at once, so no place or light belongs to one ape or camera. Prompts only name what should be seen.
"""
import json
import subprocess
import sys
from pathlib import Path

APES, PER_APE, LOOKS = ('chimp', 'bonobo', 'gorilla'), 10, 2
VIEWS = dict(  # camera turn, height, scene, words
    side=(20, .35, 'hedge', 'seen exactly from the side, walks on its knuckles from right to left, head in profile facing left'),
    low=(-5, .15, 'open', 'seen exactly from the side by a camera close to the ground, walks on its knuckles from right to left, head in profile facing left'),
    front=(50, .35, 'hedge', 'seen at an angle from the front, so that its face, chest and left side show, walks on its knuckles towards the left and a little towards the camera'),
    rear=(-35, .35, 'open', 'seen at an angle from behind, so that its back, rump and left side show, walks on its knuckles away towards the left'),
    high=(15, 1.3, 'open', 'seen from the side by a raised camera that looks down on it against the ground, walks on its knuckles from right to left'))
PLACES = dict(clearing='across short green grass at the edge of a forest', savanna='across short yellow savanna grass, a few acacias far behind', river='along a sandy river bank',
              track='along a red earth track between low bushes', meadow='across a misty mountain meadow', rocks='across flat grey rock with tufts of grass', lake='along a muddy lake shore, reeds behind',
              forest='across a forest floor covered with brown leaves, tree trunks behind', park='across the mown lawn of a wildlife park, a few logs behind', clay='across bare cracked clay, dry bushes behind')
LIGHTS = dict(overcast='Soft overcast light', evening='Low golden evening sun from the side', morning='Hazy early morning light', noon='Bright midday sun with short shadows', rain='Dull light after rain, the ground still damp',
              dusk='Cool dim light before sunset')
BODY = dict(
    chimp=('An adult chimpanzee', ('a matte black coat', 'a brownish black coat with a greying lower back', 'a thick shaggy black coat', 'a short sleek black coat and a pale face')),
    bonobo=('A slender pygmy chimpanzee with a long slim trunk, narrow chest, long legs with bent knees and a small head held low', (
        'sleek jet black hair and a black face', 'fine black hair, tufts on the cheeks and pink lips', 'short brownish black hair and a dark face', 'long silky black hair parted on the head')),
    gorilla=('A lean, long-limbed adult gorilla with straight arms and legs, shoulders clearly higher than the hips and much space between belly and ground', (
        'charcoal hair with a silver-grey back and a rusty crown', 'dense black hair all over', 'dark grey-brown hair with a silver-grey back', 'black hair with a grey back and a dark brown crown')))
END = ('Wide full-body shot: the whole animal from head to feet is in the frame with plenty of space around it, hands and feet clearly visible. The background is softly out of focus. '
       'Real BBC wildlife documentary footage, muted true-to-life colours, 600 mm telephoto lens, the camera moves along with the animal, tack sharp fur, fast shutter.')


def plan():
    out = []
    for a, ape in enumerate(APES):
        for i in range(PER_APE):
            k = i + a * 3
            view, place, light = list(VIEWS)[i % 5], list(PLACES)[(k * 3 + i // 5) % 10], list(LIGHTS)[(i + 2 * (i // 5) + 2 * a) % 6]
            name, coats = BODY[ape]
            yaw, up, scene, words = VIEWS[view]
            out.append(dict(clip=f'{ape}{i:02d}', ape=ape, view=view, place=place, light=light, coat=coats[(i + i // 5) % 4], yaw=yaw, up=up, scene=scene,
                            prompt=f'{name}, with {coats[(i + i // 5) % 4]}, {words}, {PLACES[place]}. {LIGHTS[light]}. {END}'))
    return out


def main():
    what, d = sys.argv[1], Path(sys.argv[2])
    d.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    if what == 'views':
        for ape, n in zip(APES, (27, 25, 39)):
            for v, (yaw, up, scene, _) in VIEWS.items():
                if not (d / 'views' / v / ape / 'truth.npz').exists():
                    subprocess.run([sys.executable, here / 'plain_ape.py', '--species', ape, '--out', d / 'views' / v, '--format', 'ltx', '--frames', str(n), f'--yaw={yaw}', '--up', str(up), '--scene', scene], check=True)
    elif what == 'looks':
        (d / 'plan.json').write_text(json.dumps(plan(), indent=1))
        (d / 'looks.sh').write_text('\n'.join(['cd /root'] + [f'bash ltx.sh look {p["clip"]}{"ab"[k]} {300 + 40 * k + i} "{p["prompt"]}"' for k in range(LOOKS) for i, p in enumerate(plan())]) + '\necho ALL\n')
    else:
        render, paint = [], []
        for i, p in enumerate(json.loads((d / 'plan.json').read_text())):
            q = json.loads((d / 'pick' / f'{p["clip"]}.json').read_text())[0]
            b = q['box']
            down = max(0, b[3] - .985)  # our feet stay in the picture
            n = p['clip']
            render.append(f'python plain_ape.py --species {p["ape"]} --out l_{n} --format ltx --yaw={p["yaw"]} --up {p["up"]} --scene {p["scene"]} --start {q["start"]:.3f} --fit '
                          f'{b[0]:.4f} {b[1] - down:.4f} {b[2]:.4f} {b[3] - down:.4f} > /dev/null; cp l_{n}/{p["ape"]}/truth.npz out/{n}.npz; python -c "import numpy as np, imageio.v3 as iio; '
                          f'iio.imwrite(\'out/{n}_plain.mp4\', np.load(\'l_{n}/{p["ape"]}/natural.npy\'), fps=24, codec=\'libx264\', quality=10, macro_block_size=8)"; rm -r l_{n}; echo {n} plain')
            paint.append(f'while [ ! -f out/{n}.npz ] || [ ! -s out/{n}_plain.mp4 ] || [ -d l_{n} ]; do sleep 2; done; bash ltx.sh paint {n} out/{n}_plain.mp4 {n}.png "{p["prompt"]}" --seed {i + 1}')
        (d / 'render.sh').write_text('\n'.join(['cd /root'] + render) + '\necho RENDERED\n')
        (d / 'paint.sh').write_text('\n'.join(['cd /root'] + paint) + '\necho ALL\n')


if __name__ == '__main__':
    main()
