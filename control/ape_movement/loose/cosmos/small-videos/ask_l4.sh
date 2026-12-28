# one request for an L4 every 10 minutes for at most 4 hours; ends at the first machine, a rate limit, a fast refusal (account block) or an unknown error
cd .; W=.cache/work/worldmodel/small-videos; R=.bookkeeping/worldmodel-small-cosmos-videos; L="control/wbc/worldmodel/launch.py --job small-cosmos-videos"
while kill -0 4734 2>/dev/null; do sleep 5; done
if grep -q '"accepted"' $R/submission.json 2>/dev/null || grep -q '"job_id"' $W/submit.log; then echo "ACCEPTED by the earlier request"; exit 0; fi
tail -3 $W/submit.log | cut -c1-200; sleep 300
for i in $(seq 1 24); do
  [ -f $R/submission.json ] && mv $R/submission.json $R/submission-refused-$(date +%H%M%S).json
  t=$(date +%s)
  if .venv-colab/bin/python -B $L submit --work $W --gpu L4 > $W/submit.log 2>&1; then echo "ACCEPTED $(date +%H:%M)"; exit 0; fi
  d=$(( $(date +%s) - t )); why=$(grep -oE "HTTP [0-9]+|rate_limited|Too Many Requests" $W/submit.log | tail -1); echo "$(date +%H:%M) ${why:-unknown error} after $d s"
  { [ "$why" = "HTTP 503" ] && [ $d -ge 15 ]; } || { echo STOPPED; tail -5 $W/submit.log | cut -c1-300; exit 1; }
  sleep 570
done
echo "no L4 in 4 hours"
