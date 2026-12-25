"""One bounded RunPod GPU for a world-model test: rent, run, fetch, delete. The owner approves each rental and its cap.

    python3 -I control/wbc/worldmodel/pod.py create --gpu "NVIDIA B200" --hours 2 --max-usd 18
    python3 -I control/wbc/worldmodel/pod.py run | log | fetch --out DIR | delete | status

The pod is deleted by RunPod at its expiry (terminateAfter) and, independently, by a timer inside it; delete ends it
earlier. No credential of ours goes onto it. State: .bookkeeping/worldmodel-runpod/pod.json.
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
SUPER = ('nvidia/Cosmos3-Super', 'db27758060060da6dce1ef468d6ff0f5275bb27d')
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
        cloudType='SECURE', gpuCount=1, gpuTypeId=a.gpu, name='cosmos-super-chimp-baseline', imageName=IMAGE, containerDiskInGb=250,
        volumeInGb=0, ports='22/tcp', startSsh=True, dockerArgs=inner, terminateAfter=end.strftime('%Y-%m-%dT%H:%M:%S.000Z'),
        env=[dict(key='PUBLIC_KEY', value=KEY.with_suffix('.pub').read_text().strip())])))['podFindAndDeployOnDemand']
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
    left = datetime.datetime.fromisoformat(p['expires_utc']).timestamp() - time.time() - 420  # room for the last clip's copy
    only = f"--only {' '.join(a.only)} " if a.only else ''
    ssh('mkdir -p /root/job/data')
    subprocess.run(['scp', '-q', '-i', str(KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={STATE.parent}/known_hosts',
                    str(ROOT / 'control/wbc/worldmodel/baseline.py'), f"root@{p['ip']}:/root/job/"], check=True)
    subprocess.run(['scp', '-q', '-i', str(KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={STATE.parent}/known_hosts',
                    *map(str, sorted((ROOT / '.cache/work/worldmodel/baseline/data').glob('*.png'))), f"root@{p['ip']}:/root/job/data/"], check=True)
    ssh(f"cd /root/job; nohup bash -c 'pip install -q --break-system-packages {PACKAGES} && PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_HIGH_PERFORMANCE=1 "
        f"python -u baseline.py --model {SUPER[0]} --revision {SUPER[1]} --shift 10 --size 720 1280 --images data --out out {only}--budget-s {int(left - 120)}; "
        f"echo EXIT $?' > log.txt 2>&1 < /dev/null &")
    print('started, budget', int(left - 120), 's')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('action', choices=('create', 'run', 'log', 'fetch', 'delete', 'status'))
    ap.add_argument('--gpu')
    ap.add_argument('--hours', type=float)
    ap.add_argument('--max-usd', type=float)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--only', nargs='+')
    a = ap.parse_args()
    if a.action == 'create':
        create(a)
    elif a.action == 'run':
        run(a)
    elif a.action == 'log':
        ssh("tr '\\r' '\\n' < /root/job/log.txt | grep -v '^$' | tail -12 | cut -c1-300; ls /root/job/out 2>/dev/null | wc -l; du -sh /root/job | cut -f1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
    elif a.action == 'fetch':
        p = pod()
        a.out.mkdir(parents=True, exist_ok=True)
        subprocess.run(['scp', '-q', '-r', '-i', str(KEY), '-P', str(p['port']), '-o', f'UserKnownHostsFile={STATE.parent}/known_hosts',
                        f"root@{p['ip']}:/root/job/out", f"root@{p['ip']}:/root/job/log.txt", str(a.out)], check=True)
    elif a.action == 'status':
        p = pod()
        print(info(p['id']), p['expires_utc'], 'spent about $', round((time.time() - p['created']) / 3600 * p['usd_per_h'], 2))
    else:
        p = pod()
        api('mutation($i:PodTerminateInput!){podTerminate(input:$i)}', dict(i=dict(podId=p['id'])))
        time.sleep(5)
        left = [q['id'] for q in api('query{myself{pods{id}}}')['myself']['pods']]
        if p['id'] in left:
            raise SystemExit('The pod is still listed; check the RunPod console')
        p.update(deleted=time.time(), usd=round((time.time() - p['created']) / 3600 * p['usd_per_h'], 2))
        STATE.with_name(f"pod-{p['id']}.json").write_text(json.dumps(p, indent=1))
        STATE.unlink()
        print('deleted, about $', p['usd'])


if __name__ == '__main__':
    main()
