# asks for an L4 every ~3 minutes for at most 2 hours; ends at the first machine, a rate limit or an unknown error
cd .; W=.cache/work/worldmodel/small-videos; R=.bookkeeping/worldmodel-small-cosmos-videos; L="control/wbc/worldmodel/launch.py --job small-cosmos-videos"
end=$(( $(date +%s) + 7200 ))
while [ $(date +%s) -lt $end ]; do
  [ -f $R/submission.json ] && mv $R/submission.json $R/submission-refused-$(date +%H%M%S).json
  if .venv-colab/bin/python -B $L submit --work $W --gpu L4 > $W/submit.log 2>&1; then echo "ACCEPTED $(date +%H:%M)"; exit 0; fi
  why=$(grep -oE "HTTP [0-9]+|rate_limited|Too Many Requests" $W/submit.log | tail -1); echo "$(date +%H:%M) ${why:-unknown error}"
  [ "$why" = "HTTP 503" ] || { tail -5 $W/submit.log | cut -c1-300; exit 1; }
  sleep 110
done
echo "no L4 in 2 hours"
