#!/bin/sh
# One round of submissions, biggest card first; stops at the first machine or at any leftover assignment.
cd .
R=.bookkeeping/worldmodel-cosmos-chimp-baseline
for g in A100 H100 G4; do
  if [ -f $R/submission.json ]; then
    if grep -q '"state": "accepted"' $R/submission.json; then echo "already accepted"; exit 0; fi
    mv $R/submission.json $R/submission-no-capacity-$(date +%H%M%S).json
  fi
  if .venv-colab/bin/python -B control/wbc/worldmodel/launch.py --job cosmos-chimp-baseline submit --work .cache/work/worldmodel/baseline --gpu $g > .cache/work/worldmodel/submit-$g.log 2>&1; then
    echo "ACCEPTED on $g"; tail -9 .cache/work/worldmodel/submit-$g.log; exit 0
  fi
  grep -o "HTTP [0-9]* while allocating [A-Z0-9]*\|HTTP 429" .cache/work/worldmodel/submit-$g.log | tail -1
  grep -q "HTTP 429\|rate_limited\|Too Many Requests" .cache/work/worldmodel/submit-$g.log && { echo "rate limited, stopping"; exit 1; }
  .venv-colab/bin/python -B -c "
import sys; sys.path.insert(0,'.')
from infra.compute import colab_infra as C
s=C.colab_sessions(); print('sessions',s); sys.exit(1 if s else 0)" || exit 1
done
echo "no capacity on any card"; exit 1
