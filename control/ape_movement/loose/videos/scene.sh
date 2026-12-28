#!/bin/zsh
# scene.sh OUT args...   Blender without network or writes outside the repaint folder
R=.cache/work/worldmodel/repaint; T=$R/../../../tools/blender
o=$1; shift; mkdir -p $R/$o
TMPDIR=$R/tmp HOME=$R sandbox-exec -f $T/jail.sb $T/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec -P $R/ape_scene.py -- --out $R/$o "$@" > $R/$o/log.txt 2>&1
grep -E "^period|^done|Error|error|line [0-9]" $R/$o/log.txt | head
