#!/bin/sh
# Wait for the pod's job to end (or 45 minutes), fetch its clips, delete the pod whatever happened.
cd .
P="python3 -I control/wbc/worldmodel/pod.py"
i=0; while [ $i -lt 135 ]; do $P log > .cache/work/worldmodel/podlog 2>/dev/null; grep -q "EXIT" .cache/work/worldmodel/podlog && break; i=$((i+1)); sleep 20; done
$P fetch --out .cache/work/worldmodel/super
grep "'move'\|EXIT\|Error" .cache/work/worldmodel/podlog
$P delete; ls .cache/work/worldmodel/super/out; date +%H:%M:%S
