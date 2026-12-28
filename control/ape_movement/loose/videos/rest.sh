#!/bin/bash
# waits for the painted clips of set 1, copies them, deletes the pod, checks them
cd .; R=.cache/work/worldmodel/repaint; mkdir -p $R/set/painted
r() { python3 $R/pod/r.py "$@"; }
late() { python3 -I -c "import json,datetime,time,sys; sys.exit(0 if time.time() > datetime.datetime.fromisoformat(json.load(open('.bookkeeping/worldmodel-runpod/pod.json'))['expires_utc']).timestamp() - 200 else 1)"; }
until r "grep -q ALL /root/paint.log"; do sleep 45; r get "/root/out/*" $R/set/painted/ 2>/dev/null; late && { echo "time up"; break; }; done
r get "/root/out/*" $R/set/painted/; r "cat /root/paint.log"; python3 -I control/wbc/worldmodel/pod.py delete; date; ls $R/set/painted | grep -vc "plain\|npz"
