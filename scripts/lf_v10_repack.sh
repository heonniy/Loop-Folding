#!/bin/bash
# scripts/lf_v10_repack.sh <queue> : Huginn jobs two per GPU on 3-5; when the Ouro queue has finished, on 0-5. Only the queue driver of this state directory is
# replaced (running jobs go on and are tracked by pid; a finished orphan is started once more and returns at once, every shard is resumable).
S=$LF_RAW/lf_v10/queue/$1
drv() { for p in $(pgrep -f "c1f_queue.py .*--state $S/h "); do [ "$p" != $$ ] && grep -qa python /proc/$p/cmdline && kill $p; done; sleep 2
  setsid nohup $LF_PY_KVP scripts/c1f_queue.py --settle 25 --poll 5 --jobs $S/h.jobs --state $S/h --gpus $1 --per_gpu 2 --free_mb 70000 >> $S/driver_h.log 2>&1 < /dev/null & }
drv 3,4,5
until tail -n 1 $S/driver_o.log | grep -q "queue finished"; do sleep 10; done
tail -n 1 $S/driver_h.log | grep -q "queue finished" || drv 0,1,2,3,4,5
