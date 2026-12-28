"""Lists or fetches single members of a zip on the web by byte ranges; nothing is run or unpacked elsewhere."""
import io, sys, urllib.request, zipfile, pathlib
class Far(io.RawIOBase):
    def __init__(s, u):
        s.u, s.p, s.got = u, 0, 0
        s.n = int(urllib.request.urlopen(urllib.request.Request(u, headers={'Range': 'bytes=0-0', 'User-Agent': 'python'}), timeout=60).headers['Content-Range'].split('/')[1])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def readinto(s, b):
        n = min(len(b), s.n - s.p)
        if n <= 0: return 0
        d = urllib.request.urlopen(urllib.request.Request(s.u, headers={'Range': f'bytes={s.p}-{s.p+n-1}', 'User-Agent': 'python'}), timeout=120).read()
        b[:len(d)] = d; s.p += len(d); s.got += len(d); return len(d)
f = Far(sys.argv[1]); z = zipfile.ZipFile(io.BufferedReader(f, 1 << 22))
if len(sys.argv) == 2:
    for i in z.infolist(): print(i.file_size, i.compress_size, i.filename)
else:
    out, want, cap = pathlib.Path(sys.argv[2]).resolve(), sys.argv[3], int(sys.argv[4])
    m = [i for i in z.infolist() if want in i.filename and not i.is_dir()]
    assert sum(i.file_size for i in m) < cap, sum(i.file_size for i in m)
    for i in m:
        p = (out / i.filename).resolve(); assert p.is_relative_to(out), i.filename
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(z.read(i))
    print(len(m), 'files', sum(i.file_size for i in m), 'bytes; read', f.got)
