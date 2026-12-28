#!/bin/bash
W=.cache/work/worldmodel/repaint/colab; R=.bookkeeping/worldmodel-wan-repaint
for g in A100 H100 G4; do
  if .venv-colab/bin/python -B control/wbc/worldmodel/launch.py --job wan-repaint submit --work $W --gpu $g > $W/submit-$g.log 2>&1; then echo "SUBMITTED $g"; exit 0; fi
  grep -oE "HTTP [0-9]+ while allocating [A-Z0-9]+|rate.limited|HTTP 429" $W/submit-$g.log | head -2
  grep -qiE "HTTP 429|rate.limited" $W/submit-$g.log && break
  grep -q "HTTP 503" $W/submit-$g.log || { echo "OTHER FAILURE $g"; tail -5 $W/submit-$g.log; exit 2; }
  mv $R/submission.json $R/submission-no-capacity-$(date +%H%M%S).json
done
.venv-colab/bin/python infra/compute/colab_infra.py sessions
echo NO COLAB; exit 1
