cd /root
python plain_ape.py --species gorilla --out l_gorilla --format ltx --start 1.25 --fit 0.2292 0.068 0.824 0.9669 | cut -c1-30
python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('data/gorilla.mp4',np.load('l_gorilla/gorilla/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
python plain_ape.py --species bonobo --out l_bonobo --format ltx --start 0.3125 --fit 0.3354 0.1268 0.7646 0.9062 | cut -c1-30
python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('data/bonobo.mp4',np.load('l_bonobo/bonobo/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
