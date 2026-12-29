"""inat_all.py PAGES 'LATIN NAME' [...]: every free photograph of a species or genus on iNaturalist, 100 observations a page, into meta/inat-all.json (used for the pictures of 29 December 2026)."""
import json
import sys
import urllib.parse

from polite import R, get

f = R / 'meta/inat-all.json'
out = json.loads(f.read_text()) if f.exists() else {}
for name in sys.argv[2:]:
    b, c = get('https://api.inaturalist.org/v1/taxa?per_page=10&q=' + urllib.parse.quote(name))
    if not b:
        sys.exit(c)
    tid = next(t['id'] for t in json.loads(b)['results'] if t['name'] == name)
    for page in range(1, int(sys.argv[1]) + 1):
        b, c = get(f'https://api.inaturalist.org/v1/observations?taxon_id={tid}&photo_license=cc0,cc-by,cc-by-sa&per_page=100&page={page}')
        if not b:
            sys.exit(c)
        res = json.loads(b)['results']
        for o in res:
            for p in o['photos']:
                if p.get('license_code') in ('cc0', 'cc-by', 'cc-by-sa'):
                    out[str(p['id'])] = dict(species=o['taxon']['name'], page=o['uri'], maker=o['user']['name'] or o['user']['login'], lic=p['license_code'], url=p['url'].replace('/square.', '/original.'),
                                             size=p.get('original_dimensions'), taken=o['observed_on'], uploaded=o['created_at'][:10], place=o.get('place_guess'))
        print(name, page, len(res), len(out), flush=True)
        f.write_text(json.dumps(out, ensure_ascii=False))
        if len(res) < 100:
            break
