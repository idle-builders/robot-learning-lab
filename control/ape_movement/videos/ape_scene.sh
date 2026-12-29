#!/bin/bash
# ape_scene.sh OUT_DIR args...   ape_scene.py in Blender, locked in: no network, no writing in the home folder except OUT_DIR
# Needs Blender 5.2 (blender.org) in BLENDER (default .cache/tools/blender/Blender.app of the main checkout; the daily cleanup may have taken it) and rigged apes as .glb
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/tmp"
out=$(cd "$1" && pwd -P)
shift
app=${BLENDER:-$(dirname "$(cd "$(git -C "$here" rev-parse --git-common-dir)" && pwd)")/.cache/tools/blender/Blender.app}
cat > "$out/jail.sb" <<S
(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath "$HOME/.ssh") (subpath "$HOME/.runpod") (subpath "$HOME/.config") (subpath "$HOME/Library/Keychains") (subpath "$HOME/Documents"))
(deny file-write* (subpath "$HOME"))
(allow file-write* (subpath "$out"))
S
TMPDIR=$out/tmp HOME=$out sandbox-exec -f "$out/jail.sb" "$app/Contents/MacOS/Blender" -b --factory-startup --disable-autoexec -P "$here/ape_scene.py" -- --out "$out" "$@" > "$out/log.txt" 2>&1 || true
grep -E "^period|^done|Error|error|line [0-9]" "$out/log.txt" | head
