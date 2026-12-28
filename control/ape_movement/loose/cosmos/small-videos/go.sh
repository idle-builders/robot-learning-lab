cd .; W=.cache/work/worldmodel/small-videos; L="control/wbc/worldmodel/launch.py --job small-cosmos-videos"
[ "$1" = submit ] || .venv-colab/bin/python -B $L bundle --work $W || exit 1
.venv-colab/bin/python -B $L submit --work $W --gpu L4 2>&1 | tail -14
