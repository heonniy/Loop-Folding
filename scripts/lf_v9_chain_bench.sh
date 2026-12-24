#!/bin/bash
# after both S4 queues finish: three independent latency processes per model, shuffled arm order, one exclusive GPU each (0-2 and 3-5, then 0-2)
S=$LF_RAW/lf_v9/queue/s4; L=$LF_RAW/lf_v9/logs
for d in o h; do until grep -q 'queue finished' $S/driver_$d.log; do sleep 10; done; done; sleep 15
G0=0 scripts/lf_v9_bench_run.sh freeze test_r1 512,2048 11 > $L/bench_r1.log 2>&1 & G0=3 scripts/lf_v9_bench_run.sh freeze test_r2 512,2048 22 > $L/bench_r2.log 2>&1 & wait
G0=0 scripts/lf_v9_bench_run.sh freeze test_r3 512,2048 33 > $L/bench_r3.log 2>&1
$LF_PY_KVP scripts/lf_v9_agg.py test > $L/agg_test.log 2>&1; $LF_PY_KVP scripts/lf_v9_join.py test test > $L/join_test.log 2>&1; echo BENCHDONE >> $L/bench_r3.log
