cd .; W=.cache/work/worldmodel/repaint/set5/job; R=.bookkeeping/worldmodel-first-pictures
.venv-colab/bin/python -B control/wbc/worldmodel/launch.py --job first-pictures bundle --work $W
for g in H100 A100 G4 L4 T4; do echo "try $g"; .venv-colab/bin/python -B control/wbc/worldmodel/launch.py --job first-pictures submit --work $W --gpu $g > $W/submit-$g.log 2>&1 && { echo ACCEPTED on $g; break; }; grep -o "HTTP [0-9]* while allocating [A-Z0-9]*\|rejected accelerator .[A-Z0-9]*" $W/submit-$g.log | tail -1; grep -q "429\|rate_limited" $W/submit-$g.log && { echo RATE LIMITED; break; }; [ -f $R/submission.json ] && mv $R/submission.json $R/submission-refused-$g-$(date +%H%M%S).json; done
[ -f $R/submission.json ] || { echo NO COLAB CARD; exit 0; }
sleep 600; .venv-colab/bin/python -B control/wbc/worldmodel/launch.py --job first-pictures status
