cd .; S=.cache/work/worldmodel/repaint/set5; r() { python3 .cache/work/worldmodel/repaint/pod/r.py "$@"; }
late() { python3 -I -c "import json,datetime,time,sys; sys.exit(0 if time.time() > datetime.datetime.fromisoformat(json.load(open('.bookkeeping/worldmodel-runpod/pod.json'))['expires_utc']).timestamp() - 200 else 1)"; }
until r 'grep -q ^ALL paint.log' 2>/dev/null; do sleep 40; r get '/root/out/*' $S/painted/ 2>/dev/null; late && { echo time up; break; }; done
r get '/root/out/*' $S/painted/; r 'cat paint.log'
ls $S/painted
python3 -I control/wbc/worldmodel/pod.py delete
.venv-pose/bin/python control/wbc/worldmodel/variety.py check over $S .cache/work/worldmodel/openapepose
.venv-pose/bin/python control/wbc/worldmodel/clip_look.py strips $S
