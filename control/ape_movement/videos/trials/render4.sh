cd /root
go() { python plain_ape.py --species $1 --out l_$1 --format ltx --start $2 --fit $3 $4 $5 $6 | cut -c1-20; python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('data/$1.mp4',np.load('l_$1/$1/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"; }
go chimp 0 0.3938 0.2194 0.8391 0.8444
go bonobo 0.32 0.3354 0.1268 0.7646 0.9062
go gorilla 1.52 0.2292 0.068 0.824 0.9669
