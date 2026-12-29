#!/bin/bash
R=.cache/work/worldmodel/repaint; pod() { python3 -I control/ape_movement/shared/pod.py "$@"; }
# The original wan-repaint job and its batch worker were retired at d56334590.
# For the later queue worker, stage GUIDE.npy, REFERENCE.png and jobs/NAME.json in colab/data.
# Only use the rental path with separate owner approval.
[ "$1" = rent ] && ls "$R"/colab/data/jobs/*.json >/dev/null || exit 3
pod create --gpu "NVIDIA A100-SXM4-80GB" --hours 1.25 --max-usd 2.74 --hf-secret huggingface_read || { echo "CREATE FAILED"; exit 5; }
pod access Lightricks/LTX-2.5 Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render
pod run --script control/ape_movement/videos/repaint.py --data $R/colab/data --args='--jobs data/jobs' || { echo "RUN FAILED"; pod delete; exit 6; }
echo STARTED; pod wait --out $R/round3
