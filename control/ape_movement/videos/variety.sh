#!/bin/bash
# variety.sh SET DIR POSE: from the text clips of a rented GPU to checked painted clips. The pod must be up and running DIR/looks.sh into /root/looks.log.
# Stops once for a look at the species (variety.py choose). Copies as it goes and deletes the pod when all clips are here or the pod's time is up.
set -u
set=$1 dir=$2 pose=$3
here=$(dirname "$0") py=.venv-pose/bin/python
rr() { python3 -I - "$here/../shared" "$@" <<'P'
import subprocess, sys
sys.path.insert(0, sys.argv[1])
import pod
a = sys.argv[2:]
p = pod.pod()
C = ['scp', '-q', '-i', str(pod.KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={pod.STATE.parent}/known_hosts']
H = f"root@{p['ip']}:"
if a[0] == 'put':
    sys.exit(subprocess.run([*C, *a[1:-1], H + a[-1]]).returncode)
if a[0] == 'get':
    sys.exit(subprocess.run([*C, H + a[1], a[2]], stderr=subprocess.DEVNULL).returncode)
if a[0] == 'bg':
    try:
        pod.ssh(f"cd /root; setsid nohup bash -c '{a[1]}' > {a[2]} 2>&1 < /dev/null &", stdin=subprocess.DEVNULL, timeout=15)
    except subprocess.TimeoutExpired:
        pass
    sys.exit()
sys.exit(pod.ssh(a[0]).returncode)
P
}
late() { python3 -I -c "import json,datetime,time,sys; sys.exit(0 if time.time() > datetime.datetime.fromisoformat(json.load(open('.bookkeeping/worldmodel-runpod/pod.json'))['expires_utc']).timestamp() - 200 else 1)"; }
mkdir -p "$dir/looks" "$dir/painted"
seen=" "
fetch() {  # finished text clips only
    for c in $(rr "grep -o '^[a-z0-9_]* exit 0' /root/looks.log | cut -d' ' -f1"); do
        case "$seen" in *" $c "*) ;; *) rr get "/root/out/$c.mp4" "$dir/looks/" && seen="$seen$c " ;; esac
    done
}
until rr "grep -q ALL /root/looks.log"; do fetch; $py "$here/variety.py" read "$set" "$dir" "$pose" > /dev/null; sleep 5; late && break; done  # read while the GPU makes the next ones
fetch
rm -f "$dir/go"
$py "$here/variety.py" pick "$set" "$dir" "$pose" || { echo "PICK FAILED, POD STILL UP"; exit 1; }
echo "LOOK AT $dir/sheet.png, then variety.py choose"
until [ -f "$dir/go" ]; do sleep 5; late && { echo "nobody chose"; break; }; done
$py "$here/variety.py" paint "$set" "$dir" || exit 1
rr "rm -f /root/out/*"
rr put "$dir"/first/*.png "$dir/render.sh" "$dir/paint.sh" "$here/../shared/plain_ape.py" "$here/../movements/moves.py" /root/
rr bg "bash render.sh > render.log 2>&1 & bash paint.sh > paint.log 2>&1; wait" all.log
until rr "grep -q ALL /root/paint.log"; do sleep 45; rr get "/root/out/*" "$dir/painted/"; late && { echo "time up"; break; }; done
rr get "/root/out/*" "$dir/painted/"
rr "grep -v 'exit 0' /root/paint.log"
python3 -I "$here/../shared/pod.py" delete
$py "$here/variety.py" check "$set" "$dir" "$pose"
