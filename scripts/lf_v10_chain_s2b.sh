#!/bin/bash
# gate -> S2b (Huginn GPUs 2-4 at once; Ouro GPUs 0,1 after the rest of S2, whose out-of-memory jobs are run again) and S1 on GPU 5
L=$LF_RAW/lf_v10/logs; Q=$LF_RAW/lf_v10/queue; R="$LF_PY_KVP scripts/c1f_queue.py --settle 25 --poll 5"
until grep -q GATEDONE $L/gate2.log; do sleep 3; done
setsid nohup $R --jobs configs/lf_v10/s1.jobs --state $Q/s1/a --gpus 5 --per_gpu 1 --free_mb 60000 >> $Q/s1/driver.log 2>&1 < /dev/null &
rm -f $L/s2_rest
( until grep -q "queue finished" $Q/s2/driver_o.log; do sleep 5; done
  for f in $(grep -l '"failed"' $Q/s2/o/*.json); do rm $f; done
  $R --jobs $Q/s2/o.jobs --state $Q/s2/o --gpus 0,1 --per_gpu 1 --free_mb 40000 > $Q/s2/driver_o2.log 2>&1; echo CHAINDONE > $L/s2_rest ) &
AFTER=$L/s2_rest G0=2 GO=0,1 PO=2 GH=2,3,4 scripts/lf_v10_launch.sh s2b s2b
