#!/bin/bash
# Standalone launch check: start the binary, confirm it stays alive 8 s, then stop only that pid.
W=$HOME/EXPOSE_mac_1216
rm -rf $W/val/sa_teeth; mkdir -p $W/val/sa_teeth
launch(){ # $1 label  $2 binary
  "$2" > $W/val/sa_$1.out 2>&1 &
  pid=$!
  sleep 8
  if kill -0 $pid 2>/dev/null; then echo "$1: ALIVE after 8 s (pid $pid)"; kill $pid; sleep 1; kill -0 $pid 2>/dev/null && kill -9 $pid; else wait $pid; echo "$1: EXITED early rc=$?"; fi
}
for n in Send Return; do launch $n "$W/build/Expose${n}_artefacts/Release/Standalone/EXPOSE $n.app/Contents/MacOS/EXPOSE $n"; done
# teeth: a truncated copy of the Send binary must not stay alive
cp "$W/build/ExposeSend_artefacts/Release/Standalone/EXPOSE Send.app/Contents/MacOS/EXPOSE Send" $W/val/sa_teeth/trunc
head -c 100000 $W/val/sa_teeth/trunc > $W/val/sa_teeth/trunc2; chmod +x $W/val/sa_teeth/trunc2
launch TEETH_truncated $W/val/sa_teeth/trunc2
rm -rf $W/val/sa_teeth
echo ALLDONE
