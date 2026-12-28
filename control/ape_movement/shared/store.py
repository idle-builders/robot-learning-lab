"""The ape data that cannot be made again for nothing: the same folders in artifacts/ape-movement/ and on the private Drive, with size and checksum of every file in ../manifest.json.

    .venv/bin/python -B control/ape_movement/shared/store.py add PATH [...]   note files or folders of artifacts/ape-movement/ (named from there) in manifest.json; their group must be described there first
    .venv/bin/python -B control/ape_movement/shared/store.py put [PATH ...]   upload what the Drive does not have yet, or has differently
    .venv/bin/python -B control/ape_movement/shared/store.py check [PATH ...] compare the Drive's own checksums, and the files here, with manifest.json; nothing is changed
    .venv/bin/python -B control/ape_movement/shared/store.py get [PATH ...]   fetch what is missing here

A PATH also stands for everything below it. Never deletes. What belongs on the Drive and what does not: ../README.md.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIST, HERE, THERE = ROOT / 'control/ape_movement/manifest.json', ROOT / 'artifacts/ape-movement', 'robot-learning-lab/ape-movement/'
SKIP = {'.DS_Store', 'jail.sb'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    what, *paths = sys.argv[1:] or ['']
    if what not in ('add', 'put', 'check', 'get') or what == 'add' and not paths:
        raise SystemExit(__doc__)
    M = json.loads(LIST.read_text())
    files = M['files']
    if what == 'add':
        for p in paths:
            p = HERE / p
            for f in [p] if p.is_file() else sorted(q for q in p.rglob('*') if q.is_file() and q.name not in SKIP):
                n = f.relative_to(HERE).as_posix()
                if n.split('/')[0] not in M['groups']:
                    raise SystemExit(f'{n}: say in manifest.json first what this group is, where it comes from and under which licence')
                files[n] = [f.stat().st_size, sha(f)]
        M['files'] = dict(sorted(files.items()))
        text = json.dumps({k: v for k, v in M.items() if k != 'files'}, indent=1, ensure_ascii=False)[:-2]  # one line a file
        LIST.write_text(text + ',\n "files": {\n' + ',\n'.join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in M['files'].items()) + '\n }\n}\n')
        return print(len(M['files']), 'files,', round(sum(v[0] for v in M['files'].values()) / 1e6, 1), 'MB in manifest.json')
    chosen = {n: v for n, v in files.items() if not paths or any(n == p.rstrip('/') or n.startswith(p.rstrip('/') + '/') for p in paths)}
    if not chosen:
        raise SystemExit('nothing in manifest.json under that name')
    sys.path.insert(0, str(ROOT))
    from infra.storage.drive_store import DriveArchiveClient
    D = DriveArchiveClient()
    B = D.default_bucket
    there = {}
    for page in D.get_paginator('list_objects_v2').paginate(Bucket=B, Prefix=THERE):
        for o in page.get('Contents', []):
            there[o['Key'][len(THERE):]] = o['Size']
    have = lambda n: D.head_object(B, THERE + n).get('ChecksumSHA256')  # the Drive's own, of the bytes it holds
    bad = []
    for i, (n, (size, want)) in enumerate(chosen.items()):
        f = HERE / n
        if what == 'put' and (n not in there or have(n) != want):
            if not f.exists() or sha(f) != want:
                bad.append(f'{n}: not here, or not the file in manifest.json')
                continue
            D.upload_file(f, B, THERE + n)
            print(f'{i + 1}/{len(chosen)} {n}', flush=True)
        if what == 'get' and not f.exists():
            if n not in there:
                bad.append(f'{n}: not on the Drive')
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            part = f.with_name(f.name + '.part')
            D.download_file(B, THERE + n, part)
            if sha(part) != want:
                bad.append(f'{n}: came back with another checksum, left as {part.name}')
                continue
            part.rename(f)
            print(n, flush=True)
        if what == 'check':
            if n not in there:
                bad.append(f'{n}: not on the Drive')
            else:
                if there[n] != size or have(n) != want:
                    bad.append(f'{n}: differs on the Drive')
            if f.exists() and sha(f) != want:
                bad.append(f'{n}: differs here')
    print('\n'.join(bad))
    print(len(chosen), 'files,', round(sum(v[0] for v in chosen.values()) / 1e6, 1), 'MB,', len(bad), 'problems')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
