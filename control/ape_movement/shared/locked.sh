#!/bin/bash
# locked.sh SCRIPT WHAT DIR [...]: a script of control/ape_movement on downloaded files, locked in: no network, no reading of the home folder except DIR and the python environment, no writing except
# DIR/out and DIR/tmp. SCRIPT is named from control/ape_movement, e.g. locked.sh start_images/video_look.py sheets DIR. Used by image_clean, video_look, deepwild, chimpact, reader_data and data_clips.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
env=$(cd "$root/.venv-pose" && pwd -P)  # a link in a worktree, and the lock goes by real paths
script=control/ape_movement/$1
[ -f "$root/$script" ] || { echo "no $script"; exit 1; }
what=$2 dir=$(cd "$3" && pwd -P)
shift 3
mkdir -p "$dir/out" "$dir/tmp"
cat > "$dir/jail.sb" <<S
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "$dir/out") (subpath "$dir/tmp") (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))
(deny file-read* (subpath "$HOME"))
(allow file-read-metadata (subpath "$HOME"))
(allow file-read* (subpath "$dir") (subpath "$env") (literal "$root/$script") (subpath "$HOME/.local/share/uv/python"))
S
cd "$dir"
env -i PATH=/usr/bin:/bin TMPDIR="$dir/tmp" HOME="$dir/tmp" sandbox-exec -f jail.sb "$env/bin/python" -I "$root/$script" "$what" "$dir" "$@"
