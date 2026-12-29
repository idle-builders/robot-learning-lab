"""One request every 5 s over all processes; honours every stated wait; a long wait closes the site for that time. get(URL) gives (bytes, '200') or (None, why); get(URL, FILE) writes FILE."""
import fcntl
import subprocess
import time
from pathlib import Path

R = Path(__file__).resolve().parents[4] / '.cache/work/ape-image-search'
(R / 'meta').mkdir(parents=True, exist_ok=True)


def get(u, out=None, limit=60_000_000):
    site = u.split('/')[2]
    for k in range(8):
        with open(R / 'meta/lock', 'a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            closed, w = R / f'meta/closed-{site}', 0
            if closed.exists() and float(closed.read_text()) > time.time():
                w = float(closed.read_text()) - time.time()
                if w > 900:
                    return None, 'closed'
            if not w:
                p = R / 'meta/last'
                time.sleep(max(0, (float(p.read_text()) if p.exists() else 0) + 5.05 - time.time()))
                tmp = R / f'meta/part-{time.time_ns()}'
                r = subprocess.run(['curl', '-sS', '--proto', '=https', '-m', '180', '--max-filesize', str(limit), '-A', 'hobby-image-search/1.0', '-o', str(tmp),
                                    '-w', '%{http_code} %header{retry-after}', u], capture_output=True, text=True)
                p.write_text(str(time.time()))
                c = r.stdout.split() or ['0']
                if c[0] in ('429', '503') or (len(c) > 1 and c[1].isdigit()):
                    w = int(c[1]) if len(c) > 1 and c[1].isdigit() else 90 * (k + 1)
                    closed.write_text(str(time.time() + w + 5))
                    print('asked to wait', site, c, w, flush=True)
        if w:
            time.sleep(min(w + 6, 900))
            continue
        if c[0] != '200':
            tmp.unlink(missing_ok=True)
            return None, c[0] + r.stderr[:80]
        if out:
            tmp.rename(out)
            return out, '200'
        b = tmp.read_bytes()
        tmp.unlink()
        return b, '200'
    return None, 'still refused'
