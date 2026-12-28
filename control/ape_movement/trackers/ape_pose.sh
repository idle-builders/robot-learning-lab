#!/bin/bash
# ape_pose.sh DIR [CLIP ...]: runs ape_pose.py on DIR/in/CLIP.mp4 (with DIR/in/CLIP.npy as boxes if there) into DIR/out/CLIP.npz, locked in: no network, no
# reading of the home folder except DIR and the python environment, no writing except DIR/out and DIR/tmp. The weights go to DIR/w48.safetensors:
#   https://zenodo.org/records/22989835 openapepose_hrnet_w48_fp16.safetensors, md5 ac686bc866d8cf8dad0dc59bdef805f9, MIT (owner's OK 2026-12-26)
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
env=$(cd "$root/.venv-pose" && pwd -P)  # a link in a worktree, and the lock goes by real paths
dir=$(cd "$1" && pwd -P)
shift
[ "$(md5 -q "$dir/w48.safetensors")" = ac686bc866d8cf8dad0dc59bdef805f9 ] || { echo "wrong or missing weights"; exit 1; }
mkdir -p "$dir/out" "$dir/tmp"
cat > "$dir/jail.sb" <<S
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "$dir/out") (subpath "$dir/tmp") (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))
(deny file-read* (subpath "$HOME"))
(allow file-read-metadata (subpath "$HOME"))
(allow file-read* (subpath "$dir") (subpath "$env") (literal "$root/control/ape_movement/trackers/ape_pose.py") (subpath "$HOME/.local/share/uv/python"))
S
cd "$dir"
[ $# -gt 0 ] || set -- $(cd in && ls *.mp4 | sed 's/\.mp4$//')
for c in "$@"; do
    env -i PATH=/usr/bin:/bin TMPDIR="$dir/tmp" HOME="$dir/tmp" sandbox-exec -f jail.sb "$env/bin/python" -I "$root/control/ape_movement/trackers/ape_pose.py" \
        --weights w48.safetensors --clip "in/$c.mp4" $([ -f "in/$c.npy" ] && echo --boxes "in/$c.npy") --out "out/$c.npz" 2> "tmp/$c.log" && echo "$c done" || { tail -3 "tmp/$c.log"; exit 1; }
done
