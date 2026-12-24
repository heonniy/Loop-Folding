#!/bin/bash
# lf_v9_chain.sh: after the Ouro part of queue s2 is finished, run the fork jobs of all models on GPUs 0-2, then aggregate
S=$LF_RAW/lf_v9/queue; mkdir -p $S/fork
until grep -q 'queue finished' $S/s2/driver_o.log; do sleep 10; done
$LF_PY_KVP scripts/lf_v9_jobs.py fork > configs/lf_v9/fork.jobs
$LF_PY_KVP scripts/c1f_queue.py --settle 25 --poll 5 --jobs configs/lf_v9/fork.jobs --state $S/fork/a --gpus 0,1,2 --per_gpu 2 --free_mb 62000 > $S/fork/driver_o.log 2>&1
$LF_PY_KVP scripts/lf_v9_fork_agg.py > $S/fork/agg.log 2>&1; echo CHAINDONE >> $S/fork/driver_o.log
