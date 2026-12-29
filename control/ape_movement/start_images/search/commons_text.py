"""commons_text.py 'SPECIES|bitmap|PAGES|WORDS' [...]: text search on Wikimedia Commons, free licences and 1000 pixels or more only, into meta/commons-text.json; `video` instead of `bitmap` for videos."""
import json
import re
import sys
import time
import urllib.parse

from polite import R, get

f = R / 'meta/commons-text.json'
out = json.loads(f.read_text()) if f.exists() else {}


def api(**p):
    for k in range(6):
        b, c = get('https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(dict(format='json', formatversion=2, maxlag=5, **p)))
        if not b:
            sys.exit(c)
        j = json.loads(b)
        if 'error' not in j:
            return j
        print(j['error']['code'], flush=True)
        time.sleep(30 * (k + 1))
    sys.exit('too busy')


for a in sys.argv[1:]:
    species, kind, pages, words = a.split('|', 3)
    more = {}
    for _ in range(int(pages)):
        j = api(action='query', prop='imageinfo', iiprop='url|size|mime|extmetadata|timestamp', iiurlwidth=500, generator='search', gsrsearch=f'{words} filetype:{kind}', gsrnamespace=6, gsrlimit=50, **more)
        for p in j.get('query', {}).get('pages', []):
            if p['title'] in out or 'imageinfo' not in p:
                continue
            i = p['imageinfo'][0]
            m = {k: re.sub('<[^>]+>', '', str(v['value'])).strip() for k, v in i.get('extmetadata', {}).items()}
            lic = m.get('LicenseShortName', '')
            if not re.match(r'CC0|CC BY|Public domain', lic, re.I) or 'NC' in lic or 'ND' in lic or max(i['width'], i['height']) < 1000:
                continue
            out[p['title']] = dict(species=species, words=words, url=i['url'], page=i['descriptionurl'], size=[i['width'], i['height']], lic=lic, maker=m.get('Artist', '')[:120],
                                   taken=m.get('DateTimeOriginal', '')[:40], uploaded=i['timestamp'][:10], text=m.get('ImageDescription', '')[:300], small=i.get('thumburl'))
        f.write_text(json.dumps(out, ensure_ascii=False))
        if 'continue' not in j:
            break
        more = j['continue']
    print(a, len(out), flush=True)
