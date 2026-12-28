cd /root
eval "$(grep '^[TGB]=' paint3.sh)"
python plain_ape.py --species bonobo --out l_bo12 --format ltx --start 2.903 --fit 0.2910 0.2229 0.7378 0.9661 | cut -c1-20; cp l_bo12/bonobo/truth.npz out/bo12.npz; python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('out/bo12_plain.mp4',np.load('l_bo12/bonobo/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
python plain_ape.py --species bonobo --out l_bo10 --format ltx --start 3.903 --fit 0.2312 0.2530 0.6699 0.9828 | cut -c1-20; cp l_bo10/bonobo/truth.npz out/bo10.npz; python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('out/bo10_plain.mp4',np.load('l_bo10/bonobo/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
python plain_ape.py --species gorilla --out l_go01 --format ltx --start 5.395 --fit 0.2582 0.0839 0.7740 0.9850 | cut -c1-20; cp l_go01/gorilla/truth.npz out/go01.npz; python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('out/go01_plain.mp4',np.load('l_go01/gorilla/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
python plain_ape.py --species gorilla --out l_go02 --format ltx --start 4.395 --fit 0.3255 0.1708 0.7939 0.9652 | cut -c1-20; cp l_go02/gorilla/truth.npz out/go02.npz; python -c "
import numpy as np, imageio.v3 as iio
iio.imwrite('out/go02_plain.mp4',np.load('l_go02/gorilla/natural.npy'),fps=24,codec='libx264',quality=10,macro_block_size=8)"
bash ltx.sh paint bo12_1 out/bo12_plain.mp4 bo12.png "$B" --seed 1
bash ltx.sh paint bo12_2 out/bo12_plain.mp4 bo12.png "$B" --seed 2
bash ltx.sh paint bo10_1 out/bo10_plain.mp4 bo10.png "$B" --seed 1
bash ltx.sh paint bo10_2 out/bo10_plain.mp4 bo10.png "$B" --seed 2
bash ltx.sh paint go01_1 out/go01_plain.mp4 go01.png "$G" --seed 1
bash ltx.sh paint go01_2 out/go01_plain.mp4 go01.png "$G" --seed 2
bash ltx.sh paint go02_1 out/go02_plain.mp4 go02.png "$G" --seed 1
bash ltx.sh paint go02_2 out/go02_plain.mp4 go02.png "$G" --seed 2
echo ALL5
