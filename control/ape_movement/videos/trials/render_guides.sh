R=.cache/work/worldmodel/repaint
.venv-pose/bin/python control/ape_movement/shared/plain_ape.py --species chimp --out $R/ltx --format ltx
.venv-pose/bin/python control/ape_movement/shared/plain_ape.py --species chimp --out $R/wan
.venv-pose/bin/python - <<'P'
import numpy as np, imageio.v3 as iio
R='.cache/work/worldmodel/repaint/'
for n in ('clay','key','natural'):
    iio.imwrite(R+f'ltx/{n}.mp4',np.load(R+f'ltx/chimp/{n}.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)
P
ls -l $R/ltx $R/wan/chimp
