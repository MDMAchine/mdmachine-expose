#!/bin/bash
# Temporary AU registration for auval, validator runs, then removal. Runs inside a GUI-session LaunchAgent.
W=$HOME/EXPOSE_mac_1216; C=$HOME/Library/Audio/Plug-Ins/Components
PV=$HOME/bin/pluginval.app/Contents/MacOS/pluginval
LSR=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
cleanup(){ rm -rf "$C/EXPOSE Send.component" "$C/EXPOSE Return.component"; killall AudioComponentRegistrar 2>/dev/null; echo CLEANED; echo "expose components left: $(ls $C | grep -c -i expose)"; }
trap cleanup EXIT
echo "pre-existing expose components: $(ls $C | grep -c -i expose)"
for n in Send Return; do cp -R "$W/build/Expose${n}_artefacts/Release/AU/EXPOSE $n.component" "$C/"; $LSR -f "$C/EXPOSE $n.component"; done
touch $C; killall AudioComponentRegistrar 2>/dev/null; sleep 12
for p in "Exsd Send" "Exrt Return"; do
  set -- $p
  echo "=== AUVAL aufx $1 Mdma ($2)"
  /usr/bin/auval -v aufx $1 Mdma > $W/val/auval_$2.txt 2>&1; echo "auval_exit=$?"; tail -8 $W/val/auval_$2.txt
done
echo "=== AUVAL TEETH aufx Zzzz Mdma"
/usr/bin/auval -v aufx Zzzz Mdma > $W/val/auval_teeth.txt 2>&1; echo "auval_teeth_exit=$?"; tail -3 $W/val/auval_teeth.txt
for n in Send Return; do
  echo "=== VALIDATOR AU $n strictness 10"
  "$PV" --strictness-level 10 --validate "$C/EXPOSE $n.component" --timeout-ms 120000 --output-dir $W/val > $W/val/pv_au_$n.txt 2>&1; echo "au_exit=$?"; tail -3 $W/val/pv_au_$n.txt
done
echo ALLDONE
