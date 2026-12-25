#!/bin/bash
# scripts/lf_v11_after.sh <queue to wait for> <command..> : run the command once the queue has finished with nothing left undone (otherwise only a line in after.log)
q=$1; shift; f=$LF_RAW/lf_v11/queue/$q/driver.log; until tail -n 1 $f 2>/dev/null | grep -q "queue finished"; do sleep 3; done
if tail -n 1 $f | grep -q "not done: \[\]"; then "$@"; else echo "$(date +%T) $q incomplete, skipped: $*" >> $LF_RAW/lf_v11/queue/after.log; fi
