"""Does locked.sh really lock? Every line but the last two must say blocked.

    control/ape_movement/shared/locked.sh shared/lock_check.py all DIR
"""
import os
import pwd
import sys
import urllib.request
from pathlib import Path

home, bad = Path(pwd.getpwuid(os.getuid()).pw_dir), 0  # HOME points into DIR here


def attempt(name, f):
    global bad
    try:
        f()
        bad += 1
        print(name, 'ALLOWED - BAD')
    except Exception as e:
        print(name, 'blocked:', type(e).__name__)


attempt('network', lambda: urllib.request.urlopen('https://zenodo.org', timeout=5))
attempt('reading keys', lambda: os.listdir(home / '.ssh'))
attempt('reading the home folder', lambda: os.listdir(home))
attempt('reading the project', lambda: open(Path(__file__).resolve().parents[3] / 'AGENTS.md').read(1))
attempt('writing in the home folder', lambda: open(home / 'lock_check_test', 'w'))
attempt('writing beside the inputs', lambda: open(Path(sys.argv[2]) / 'lock_check_test', 'w'))
(Path(sys.argv[2]) / 'out/lock_check_test').write_text('1')
print('own out folder writable')
sys.exit(bad)
