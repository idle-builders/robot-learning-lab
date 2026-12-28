import numpy as np
from PIL import Image
R='.cache/work/worldmodel/repaint/'
Image.fromarray(np.concatenate([np.concatenate([np.asarray(Image.fromarray(v[::1]).resize((500,288))) for v in np.load(R+f'apes3/{n}/views.npy')],1) for n in ('chimp','bonobo','gorilla')])).save(R+'views.png')
