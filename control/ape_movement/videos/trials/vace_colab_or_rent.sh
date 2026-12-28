#!/bin/bash
R=.cache/work/worldmodel/repaint; pod() { python3 -I control/ape_movement/shared/pod.py "$@"; }
.venv-colab/bin/python -B control/ape_movement/shared/launch.py --job wan-repaint bundle --work $R/colab || exit 3
bash $R/colab_try.sh; X=$?
[ $X -eq 0 ] && { echo "ON COLAB"; exit 0; }
[ $X -eq 1 ] || { echo "COLAB ERROR, NOT RENTING"; exit 4; }
pod create --gpu "NVIDIA A100-SXM4-80GB" --hours 1.25 --max-usd 2.74 --hf-secret huggingface_read || { echo "CREATE FAILED"; pod delete; exit 5; }
pod access Lightricks/LTX-2.5 Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render
pod run --script control/ape_movement/videos/repaint.py --data $R/colab/data || { echo "RUN FAILED"; pod delete; exit 6; }
rm -rf $R/round3; echo STARTED; pod wait --out $R/round3
