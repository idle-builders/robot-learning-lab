cd .; W=.cache/work/worldmodel/reader/job; R=.bookkeeping/worldmodel-joint-reader; L="control/wbc/worldmodel/launch.py --job joint-reader"
.venv-colab/bin/python -B $L bundle --work $W || exit 1
for g in ${CARDS:-L4 T4 A100 G4 H100}; do echo "try $g $(date +%H:%M)"; .venv-colab/bin/python -B $L submit --work $W --gpu $g > $W/submit-$g.log 2>&1 && { echo ACCEPTED on $g; break; }; grep -o "HTTP [0-9]* while allocating [A-Z0-9]*\|rejected accelerator .[A-Z0-9]*" $W/submit-$g.log | tail -1; grep -q "429\|rate_limited" $W/submit-$g.log && { echo RATE LIMITED; break; }; [ -f $R/submission.json ] && mv $R/submission.json $R/submission-refused-$g-$(date +%H%M%S).json; done
[ -f $R/submission.json ] || { echo NO COLAB CARD; exit 0; }
sleep 900; .venv-colab/bin/python -B $L status
