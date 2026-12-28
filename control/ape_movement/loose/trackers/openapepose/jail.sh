#!/bin/bash
# runs python locked in: no network, reads only this folder and the python environment, writes only out/ and tmp/
cd .cache/work/worldmodel/openapepose; exec env -i PATH=/usr/bin:/bin TMPDIR=.cache/work/worldmodel/openapepose/tmp HOME=.cache/work/worldmodel/openapepose/tmp MPLCONFIGDIR=.cache/work/worldmodel/openapepose/tmp /usr/bin/sandbox-exec -f .cache/work/worldmodel/openapepose/jail.sb .venv-pose/bin/python -I "$@"
