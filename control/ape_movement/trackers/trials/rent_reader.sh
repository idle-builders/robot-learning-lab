# rents one L40S for at most 2.5 h, runs reader.py, copies as it goes, deletes the GPU
W=.cache/work/worldmodel/reader; r() { python3 control/ape_movement/shared/pod_files.py "$@"; }
G=${1:-NVIDIA L40S} USD=${2:-2.73}
python3 -I control/ape_movement/shared/pod.py create --gpu "$G" --hours 2.5 --max-usd $USD || exit 1
date; r 'mkdir -p /root/data /root/out'; r put $W/job/data/* /root/data/; r put control/ape_movement/trackers/reader.py /root/; date
r bg 'pip install -q --break-system-packages diffusers==0.43.0 transformers accelerate safetensors sentencepiece huggingface_hub opencv-python-headless ftfy && HF_XET_HIGH_PERFORMANCE=1 python -u reader.py --data data --out out --budget-s 7400 --see-until 3000; echo EXIT $?' log.txt
mkdir -p $W/r2
late() { python3 -I -c "import json,datetime,time,sys; sys.exit(0 if time.time() > datetime.datetime.fromisoformat(json.load(open('.bookkeeping/worldmodel-runpod/pod.json'))['expires_utc']).timestamp() - 240 else 1)"; }
n=0
until r 'grep -q "^EXIT" log.txt' 2>/dev/null; do sleep 60; n=$((n+1)); [ $((n%5)) = 0 ] && { date +%H:%M; r 'grep -v "it/s\|B/s" log.txt | tail -2 | cut -c1-400; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'; r get '/root/out/*' $W/r2/ 2>/dev/null; }; late && { echo time up; break; }; done
r get '/root/out/*' $W/r2/; r get /root/log.txt $W/r2/; ls -la $W/r2
python3 -I control/ape_movement/shared/pod.py delete
