"""One bounded RunPod GPU for painting or testing ape videos: rent, run, fetch, delete. The owner approves each rental and its cap.

    python3 -I control/ape_movement/shared/pod.py create --gpu "NVIDIA B200" --hours 2 --max-usd 18
    python3 -I control/ape_movement/shared/pod.py run --script SCRIPT.py --data DIR | log | wait --out DIR | fetch --out DIR | delete | status

The pod is deleted by RunPod at its expiry (terminateAfter) and, independently, by a timer inside it; delete ends it
earlier. wait copies each result as it appears and deletes the pod when the job ends or its time is nearly up. No credential of ours goes onto it, except the
read-only Hugging Face token when --hf-secret names it. State: .bookkeeping/worldmodel-runpod/pod.json.
"""
import argparse
import datetime
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / '.bookkeeping/worldmodel-runpod/pod.json'
KEY = Path.home() / '.runpod/ssh/runpodctl-ssh-key'
IMAGE = 'runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404'
PACKAGES = 'diffusers==0.43.0 transformers accelerate safetensors sentencepiece huggingface_hub hf_transfer ftfy imageio imageio-ffmpeg'


def api(query, variables=None):
    key = re.search(r'api_?key\s*=\s*["\']([^"\']+)', (Path.home() / '.runpod/config.toml').read_text(), re.I)[1]
    req = urllib.request.Request('https://api.runpod.io/graphql', json.dumps(dict(query=query, variables=variables or {})).encode(),
                                 {'content-type': 'application/json', 'user-agent': 'Mozilla/5.0', 'authorization': 'Bearer ' + key})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'RunPod {exc.code}: {exc.read()[:600].decode(errors="replace")}')
    if out.get('errors'):
        raise SystemExit('RunPod: ' + json.dumps([e.get('message') for e in out['errors']])[:600])
    return out['data']


def pod():
    return json.loads(STATE.read_text())


def info(i):
    return api('query($i:PodFilter){pod(input:$i){id desiredStatus costPerHr runtime{uptimeInSeconds ports{ip publicPort privatePort type}}}}',
               dict(i=dict(podId=i)))['pod']


def ssh(cmd, **kw):
    p = pod()
    return subprocess.run(['ssh', '-i', str(KEY), '-p', str(p['port']), '-o', 'StrictHostKeyChecking=accept-new', '-o',
                           f'UserKnownHostsFile={STATE.parent}/known_hosts', '-o', 'ConnectTimeout=20', f"root@{p['ip']}", cmd], **kw)


def create(a):
    if STATE.exists():
        raise SystemExit('A pod is on record; delete it first')
    price = api('query($i:String!){gpuTypes(input:{id:$i}){lowestPrice(input:{gpuCount:1,secureCloud:true}){uninterruptablePrice}}}',
                dict(i=a.gpu))['gpuTypes'][0]['lowestPrice']['uninterruptablePrice']
    if price * a.hours > a.max_usd:
        raise SystemExit(f'{price} $/h x {a.hours} h is over the approved {a.max_usd} $')
    end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=a.hours)
    inner = ("bash -c '(sleep %d; curl -s -H \"content-type: application/json\" -H \"authorization: Bearer $RUNPOD_API_KEY\" "
             "-d \"{\\\"query\\\":\\\"mutation{podTerminate(input:{podId:\\\\\\\"$RUNPOD_POD_ID\\\\\\\"})}\\\"}\" "
             "https://api.runpod.io/graphql) & exec /start.sh'") % int(a.hours * 3600 - 120)
    d = api('mutation($i:PodFindAndDeployOnDemandInput){podFindAndDeployOnDemand(input:$i){id costPerHr machine{gpuDisplayName}}}', dict(i=dict(
        cloudType='SECURE', gpuCount=1, gpuTypeId=a.gpu, name='ape0-worldmodel', imageName=IMAGE, containerDiskInGb=250,
        volumeInGb=0, ports='22/tcp', startSsh=True, dockerArgs=inner, terminateAfter=end.strftime('%Y-%m-%dT%H:%M:%S.000Z'),
        env=[dict(key='PUBLIC_KEY', value=KEY.with_suffix('.pub').read_text().strip())]
        + ([dict(key='HF_TOKEN', value='{{ RUNPOD_SECRET_%s }}' % a.hf_secret)] if a.hf_secret else []))))['podFindAndDeployOnDemand']
    STATE.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(id=d['id'], gpu=d['machine']['gpuDisplayName'], usd_per_h=d['costPerHr'], created=time.time(), expires_utc=end.isoformat(), max_usd=a.max_usd)
    STATE.write_text(json.dumps(rec, indent=1))
    print(rec, flush=True)
    for _ in range(60):
        time.sleep(10)
        p = info(rec['id'])
        port = next((q for q in ((p or {}).get('runtime') or {}).get('ports') or [] if q['privatePort'] == 22 and q['type'] == 'tcp'), None)
        if port:
            rec.update(ip=port['ip'], port=port['publicPort'])
            STATE.write_text(json.dumps(rec, indent=1))
            if ssh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | sed -n 2p; df -h / | tail -1', capture_output=False).returncode == 0:
                return
    raise SystemExit('No SSH after 10 minutes; delete the pod')


def run(a):
    p = pod()
    left = datetime.datetime.fromisoformat(p['expires_utc']).timestamp() - time.time() - 540  # room for the last clip's copy
    ssh('mkdir -p /root/job/data')
    copy = ['scp', '-q', '-r', '-i', str(KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={STATE.parent}/known_hosts']
    subprocess.run([*copy, str(a.script), f"root@{p['ip']}:/root/job/"], check=True)
    subprocess.run([*copy, *map(str, sorted(a.data.iterdir())), f"root@{p['ip']}:/root/job/data/"], check=True)
    try:  # the job starts even when ssh does not return
        ssh(f"cd /root/job; setsid nohup bash -c 'pip install -q --break-system-packages {PACKAGES} && PYTORCH_ALLOC_CONF=expandable_segments:True "
            f"HF_XET_HIGH_PERFORMANCE=1 python -u {a.script.name} --data data --out out --budget-s {int(left)} {a.args}; echo EXIT $?' "
            f"> log.txt 2>&1 < /dev/null &", stdin=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        pass
    print('started, budget', int(left), 's')


def fetch(out):
    p = pod()
    out.mkdir(parents=True, exist_ok=True)
    return subprocess.run(['scp', '-q', '-r', '-i', str(KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={STATE.parent}/known_hosts',
                           f"root@{p['ip']}:/root/job/out", f"root@{p['ip']}:/root/job/log.txt", str(out)]).returncode == 0


def wait(out):
    end = datetime.datetime.fromisoformat(pod()['expires_utc']).timestamp() - 240
    while True:
        ended = ssh('grep -q "^EXIT" /root/job/log.txt', capture_output=True).returncode == 0
        got = fetch(out)
        if ended and got or time.time() > end:
            print('job ended' if ended else 'time nearly up', '; copied' if got else '; LAST COPY FAILED', sorted(f.name for f in (out / 'out').glob('*')))
            return delete()
        time.sleep(60)


def delete():
    p = pod()
    try:
        api('mutation($i:PodTerminateInput!){podTerminate(input:$i)}', dict(i=dict(podId=p['id'])))
    except SystemExit as e:
        if 'pod not found' not in str(e):  # already gone at its expiry
            raise
    time.sleep(5)
    left = [q['id'] for q in api('query{myself{pods{id}}}')['myself']['pods']]
    if p['id'] in left:
        raise SystemExit('The pod is still listed; check the RunPod console')
    p.update(deleted=time.time(), usd=round(min((time.time() - p['created']) / 3600 * p['usd_per_h'], p['max_usd']), 2))
    STATE.with_name(f"pod-{p['id']}.json").write_text(json.dumps(p, indent=1))
    STATE.unlink()
    print('deleted, about $', p['usd'])


def access(repos):
    """Whether the pod's Hugging Face token opens these gated models: 200 = yes, 401 = bad token, 403 = terms not accepted (a README opens either way)."""
    for repo in repos:
        ssh("T=$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p'); [ -n \"$T\" ] || echo no token; "
            f"printf 'header = \"authorization: Bearer %s\"\\n' \"$T\" | curl -s -o /dev/null -w '{repo} %{{http_code}}\\n' -K - https://huggingface.co/api/models/{repo}/auth-check")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('action', choices=('create', 'run', 'log', 'wait', 'fetch', 'access', 'delete', 'status'))
    ap.add_argument('repos', nargs='*', help='access: gated Hugging Face models')
    ap.add_argument('--hf-secret', help='name of a RunPod secret holding a read-only Hugging Face token')
    ap.add_argument('--gpu')
    ap.add_argument('--hours', type=float)
    ap.add_argument('--max-usd', type=float)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--script', type=Path)
    ap.add_argument('--data', type=Path)
    ap.add_argument('--args', default='')
    a = ap.parse_args()
    if a.action == 'create':
        create(a)
    elif a.action == 'run':
        run(a)
    elif a.action == 'log':
        ssh("tr '\\r' '\\n' < /root/job/log.txt | grep -v '^$' | tail -12 | cut -c1-300; ls /root/job/out 2>/dev/null | wc -l; du -sh /root/job | cut -f1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
    elif a.action == 'fetch':
        if not fetch(a.out):
            raise SystemExit('Copy failed')
    elif a.action == 'access':
        access(a.repos)
    elif a.action == 'wait':
        wait(a.out)
    elif a.action == 'status':
        p = pod()
        print(info(p['id']), p['expires_utc'], 'spent about $', round((time.time() - p['created']) / 3600 * p['usd_per_h'], 2))
    else:
        delete()


if __name__ == '__main__':
    main()
