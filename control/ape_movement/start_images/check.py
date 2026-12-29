"""The accepted start images: collectors' lists + grades.txt + what the source pages say, into artifacts/ape-movement/start-images/.

    python3 control/ape_movement/start_images/check.py sources   asks iNaturalist and Commons, in groups, one request every 6 s, for licence, maker, date, camera and the maker's history
    python3 control/ape_movement/start_images/check.py file      copies A and B (start.png), writes start-images.json (the collectors' words unchanged, ours under `checked`) and `pictures` in manifest.json
    .venv/bin/python control/ape_movement/start_images/check.py overview   all A pictures, small, by species: overview.jpg
    python3 control/ape_movement/start_images/check.py counts    the tables of docs/research/ape-data-sources.md

Reads artifacts/ape-movement/start-images-collected/*.json (originals, rejected and graded-out pictures lie there too). Afterwards shared/store.py add, put, check start-images. Deletes nothing.
"""
import collections
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FROM, TO = ROOT / 'artifacts/ape-movement/start-images-collected', ROOT / 'artifacts/ape-movement/start-images'
SEEN, LIST = ROOT / 'artifacts/ape-movement/image-search/sources.json', ROOT / 'control/ape_movement/manifest.json'
NAME = dict(W='walk on all fours', R='run or gallop', S='sit or feed', U='climb up', D='climb or slide down', H='hang by the arms', X='swing hand over hand', L='leap', P='play',
            T='stand or walk upright', C='chest beat')
WAS = {'walk on all fours': 'W', 'run/charge': 'R', 'run/gallop': 'R', 'sit down or feed/forage': 'S', 'sit down or feed': 'S', 'climb up': 'U', 'climb/slide down': 'D', 'hang by arms': 'H',
       'hang by the arms': 'H', 'swing hand over hand': 'X', 'swing': 'X', 'leap': 'L', 'stand/walk upright': 'T', 'chest beat': 'C'}  # every kind of play: P
KIND = ['chimpanzee', 'bonobo', 'gorilla', 'orangutan', 'gibbon', 'monkey']
WAYS = ['left', 'three-quarter left', 'front', 'three-quarter right', 'right', 'behind']
kind = lambda e: e['id'].rsplit('-', 1)[0]
obs = lambda u: re.search(r'observations/(\d+)', u)[1]
title = lambda u: urllib.parse.unquote(u.split('/wiki/')[1]).replace('_', ' ')


def collected():
    return sorted((e for f in FROM.glob('*.json') for e in json.loads(f.read_text())), key=lambda e: e['id'])


def grades():
    out, k = {}, None
    for line in (Path(__file__).parent / 'grades.txt').read_text().splitlines():
        t = line.split(None, 3)
        if line.startswith('#') or not t:
            continue
        if len(t) == 1:
            k = t[0]
            continue
        why = (t[3] if len(t) > 3 else '').removeprefix('- ')
        out[f'{k}-{int(t[0]):03d}'] = t[1], '' if t[2] == '-' else t[2], why
    return out


def way(turn):  # 0 faces the left edge of the picture, 90 the camera, 180 the right edge, 270 away
    t = turn % 360
    return 'left' if t < 22.5 or t >= 337.5 else WAYS[int((t + 22.5) // 45)] if t < 202.5 else 'behind'


def sources(L):
    def ask(u):
        r = urllib.request.Request(u, headers={'User-Agent': 'hobby-image-search/1.0', 'Accept': 'application/json'})
        d = json.load(urllib.request.urlopen(r, timeout=90))  # a refusal stops the run: wait as long as it says
        time.sleep(6)
        return d
    U = [e['picture_source']['url'] for e in L]
    I, C, plain = {}, {}, lambda s: re.sub('<[^>]+>', '', str(s)).strip()
    ids = sorted({obs(u) for u in U if 'inaturalist' in u})
    for k in range(0, len(ids), 50):
        for o in ask('https://api.inaturalist.org/v1/observations?per_page=200&id=' + ','.join(ids[k:k + 50]))['results']:
            I[str(o['id'])] = dict(species=(o['taxon'] or {}).get('name'), taken=o['observed_on'], uploaded=o['created_at'][:10], maker=[o['user']['name'], o['user']['login']],
                                   maker_observations=o['user']['observations_count'], maker_since=o['user']['created_at'][:4], licences={str(p['id']): p['license_code'] for p in o['photos']})
    T = sorted({title(u) for u in U if 'commons.wikimedia' in u})
    for k in range(0, len(T), 30):
        q = dict(action='query', format='json', prop='imageinfo', iiprop='extmetadata|user|timestamp|metadata', titles='|'.join(T[k:k + 30]))
        for p in ask('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(q))['query']['pages'].values():
            i = p['imageinfo'][0]
            m = {x['name']: str(x['value']) for x in i.get('metadata') or []}
            C[p['title']] = dict(licence=plain(i['extmetadata'].get('LicenseShortName', {}).get('value', '')), taken=plain(i['extmetadata'].get('DateTimeOriginal', {}).get('value', ''))[:10],
                                 uploaded=i['timestamp'][:10], camera=' '.join(m[x] for x in ('Make', 'Model') if x in m), camera_date=m.get('DateTimeOriginal'))
    SEEN.parent.mkdir(parents=True, exist_ok=True)
    SEEN.write_text(json.dumps(dict(inaturalist=I, commons=C), indent=1, ensure_ascii=False))
    bad = [e['id'] for e in L if not same(e, I, C)]
    print(len(I), 'observations,', len(C), 'Commons files; licence differs from the list:', bad or 'none')


def same(e, I, C):
    s = e['picture_source']
    if 'inaturalist' in s['url']:
        return I[obs(s['url'])]['licences'].get(s['photo'].rsplit('/', 1)[1]) == s['licence'].lower().replace(' 4.0', '').replace(' ', '-')
    return C[title(s['url'])]['licence'].lower() == s['licence'].lower()


def checked(L):
    G, S = grades(), json.loads(SEEN.read_text())
    I, C = S['inaturalist'], S['commons']
    if set(G) != {e['id'] for e in L}:
        raise SystemExit(f'grades.txt and the lists differ: {set(G) ^ {e["id"] for e in L}}')
    for e in L:
        g, m, why = G[e['id']]
        u, was = e['picture_source']['url'], {WAS.get(x['name'], 'P') for x in e['movements']}
        if 'inaturalist' in u:
            o = I[obs(u)]
            real = f"iNaturalist, observed {o['taken']}, {len(o['licences'])} photograph(s), maker has {o['maker_observations']} observations since {o['maker_since']}"
        else:
            c = C[title(u)]
            real = f"Wikimedia Commons, {'camera ' + c['camera'] if c['camera'] else 'video' if e['picture_source']['kind'] != 'photograph' else 'no camera data'}, dated {c['taken'] or c['camera_date']}"
        have = {NAME[x.upper()]: 'none' if x.isupper() else 'short' for x in m}
        far = {NAME[x]: 'long' for x in NAME if g != 'C' and x in was and NAME[x] not in have}
        yield {**e, 'checked': dict(grade=g, weakness=why, bridge={**have, **far}, movements=list(have), added=[n for n in have if n not in {NAME[x] for x in was}],
                                    direction=way(e['view']['turn']), real=real, licence_same_on_source=same(e, I, C), by='second agent, 2026-12-29')}


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what not in ('sources', 'file', 'overview', 'counts'):
        raise SystemExit(__doc__)
    L = collected()
    if what == 'sources':
        return sources(L)
    L = list(checked(L))
    keep = [e for e in L if e['checked']['grade'] in 'AB']
    ready = [e for e in L if e['checked']['grade'] == 'A']
    if what == 'file':
        for e in keep:
            f = TO / e['file']
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                subprocess.run(['cp', '-c', FROM / e['file'], f], check=True)
        out = [dict(id=e['id'], species=e['species'], reason=e['checked']['weakness'], url=e['picture_source']['url']) for e in L if e['checked']['grade'] == 'C']
        (TO / 'start-images.json').write_text(json.dumps(dict(turn='0 faces the left edge of the picture, 90 the camera, 180 the right edge, 270 away',
             bridge='none: the movement begins from this pose at once; short: after a shift of up to about half a second; long: the picture does not count for it', pictures=keep, out=out), indent=1, ensure_ascii=False) + '\n')
        M = json.loads(LIST.read_text())
        s = lambda e: e['picture_source']
        M = dict(note=M['note'], groups=M['groups'], pictures={'start-images/' + e['file']: f"{s(e)['url']} | {s(e)['maker']} | {s(e)['licence']} | {e['checked']['grade']}" for e in keep}, files=M['files'])
        LIST.write_text(json.dumps(M, indent=1, ensure_ascii=False) + '\n')  # store.py add brings `files` back to one line a file
        print(len(keep), 'pictures,', len(out), 'out')
    if what == 'counts':
        n = lambda es, k: sum(kind(e) == k for e in es)
        print('| | ' + ' | '.join(KIND) + ' | all |\n' + '|---' * 8 + '|')
        for g in 'ABC':
            r = [e for e in L if e['checked']['grade'] == g]
            print(f'| {g} | ' + ' | '.join(str(n(r, k)) for k in KIND) + f' | {len(r)} |')
        print('\n| A only | ' + ' | '.join(KIND) + ' | all | ' + ' / '.join(WAYS) + ' |\n|---' + '|---' * 8 + '|')
        for m in NAME.values():
            r = [e for e in ready if m in e['checked']['movements']]
            c = collections.Counter(e['checked']['direction'] for e in r)
            now = sum(e['checked']['bridge'][m] == 'none' for e in r)
            print(f'| {m} | ' + ' | '.join(str(n(r, k)) for k in KIND) + f' | {len(r)} ({now} at once) | ' + ' / '.join(str(c[w]) for w in WAYS) + ' |')
        print('\n' + str(sum('long' in e['checked']['bridge'].values() for e in keep)), 'pictures lost a movement,', sum(bool(e['checked']['added']) for e in keep), 'gained one')
    if what == 'overview':
        from PIL import Image, ImageDraw
        q, n = 200, 12
        rows = sum((sum(kind(e) == k for e in ready) + n - 1) // n for k in KIND)
        s = Image.new('RGB', (n * q, rows * (q + 16) + 34 * len(KIND)), 'white')
        d, y = ImageDraw.Draw(s), 0
        for k in KIND:
            r = [e for e in ready if kind(e) == k]
            d.text((6, y + 4), f'{k}: {len(r)}', fill='black', font_size=22)
            y += 34
            for j, e in enumerate(r):
                im = Image.open(TO / e['file']).convert('RGB')
                im.thumbnail((q - 6, q - 6))
                a, b = j % n * q, y + j // n * (q + 16)
                s.paste(im, (a + (q - im.width) // 2, b + 14 + (q - im.height) // 2))
                d.text((a + 4, b), e['id'].rsplit('-', 1)[1] + ' ' + ''.join(x for x in NAME if NAME[x] in e['checked']['movements']), fill='black', font_size=12)
            y += (len(r) + n - 1) // n * (q + 16)
        s.save(TO / 'overview.jpg', quality=85)
        print(s.size, round((TO / 'overview.jpg').stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
