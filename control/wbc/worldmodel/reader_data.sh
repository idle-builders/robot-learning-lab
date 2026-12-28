#!/bin/bash
# reader_data.sh deepwild|chimpact DIR [T SIDE]: reader_data.py on downloaded videos, locked in: no network, no reading of the home folder except DIR and the python environment, no writing except DIR/out and DIR/tmp
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
script=${SCRIPT:-reader_data.py}  # or data_clips.py
what=$1 dir=$(cd "$2" && pwd)
shift 2
mkdir -p "$dir/out" "$dir/tmp"
cat > "$dir/jail.sb" <<S
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "$dir/out") (subpath "$dir/tmp") (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))
(deny file-read* (subpath "$HOME"))
(allow file-read-metadata (subpath "$HOME"))
(allow file-read* (subpath "$dir") (subpath "$root/.venv-pose") (literal "$root/control/wbc/worldmodel/$script") (subpath "$HOME/.local/share/uv/python"))
S
cd "$dir"
env -i PATH=/usr/bin:/bin TMPDIR="$dir/tmp" HOME="$dir/tmp" sandbox-exec -f jail.sb "$root/.venv-pose/bin/python" -I "$root/control/wbc/worldmodel/$script" "$what" "$dir" "$@"
