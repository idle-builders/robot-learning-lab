import sys; sys.path.insert(0,'.')
from infra.compute import colab_infra as C
s=C.colab_sessions(); print('sessions',s); sys.exit(1 if s else 0)
