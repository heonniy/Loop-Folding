#!/bin/bash
# after the test queue: (1) final latency, 5 shuffled processes per model, exclusive GPUs 0-5; (2) forks and response diagnostics of the new representatives (dev)
Q=$LF_RAW/lf_v10/queue; L=$LF_RAW/lf_v10/logs
until tail -n 1 $Q/test/driver_o.log | grep -q "queue finished" && tail -n 1 $Q/test/driver_h.log | grep -q "queue finished"; do sleep 10; done
grep "not done: \[\]" <(tail -qn 1 $Q/test/driver_o.log $Q/test/driver_h.log) | wc -l | grep -qx 2 || { echo "test incomplete, stopping"; exit 1; }
sleep 20; g=0
for m in ouro14t ouro26t huginn; do
  scripts/lf_v10_bench_rep.sh freeze final 1,8,32 512,2048 "0 1 2" $g $m > $L/final_a_$m.log 2>&1 &
  scripts/lf_v10_bench_rep.sh freeze final 1,8,32 512,2048 "3 4" $((g+3)) $m > $L/final_b_$m.log 2>&1 & g=$((g+1)); done; wait; echo "timing done"
mkdir -p $Q/s1new; $LF_PY_KVP scripts/c1f_queue.py --settle 20 --poll 5 --jobs configs/lf_v10/s1new.jobs --state $Q/s1new --gpus 0,1,2,3,4,5 --per_gpu 2 --free_mb 60000 > $Q/s1new/driver.log 2>&1; echo "CHAINDONE"
