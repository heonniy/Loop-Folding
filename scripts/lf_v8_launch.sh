#!/bin/bash
# scripts/lf_v8_launch.sh <queue name> <waves,comma> [gpus] [per_gpu]: starts the queue only if every gate log and the preflight pass
Q=$1; WV=$2; GP=${3:-0,1,2,3,4,5}; PG=${4:-2}; S=$LF_RAW/lf_v8/queue/$Q; mkdir -p $S; g=0
$LF_PY_KVP - <<'PY' || exit 1
import json, sys
b = [(p, m) for p in "parity P H K hist graph".split() for m in ("ouro14t", "ouro26t", "huginn") if json.load(open(f"results/lf_v8/gate/{p}_{m}.json"))["fail"]]
print("gate", "FAIL" if b else "OK", b); sys.exit(bool(b))
PY
P=(); for m in ouro14t ouro26t huginn; do CUDA_VISIBLE_DEVICES=$g $LF_PY_KVP scripts/lf_v8_preflight.py --wave $WV --model $m > $S/preflight_$m.log 2>&1 & P+=($!); g=$((g+1)); done
for p in ${P[@]}; do wait $p || { grep -h FAIL $S/preflight_*.log; echo "preflight FAILED, nothing started"; exit 1; }; done
for w in ${WV//,/ }; do $LF_PY_KVP scripts/lf_v8_jobs.py $w; done > configs/lf_v8/$Q.jobs
nohup $LF_PY_KVP scripts/c1f_queue.py --jobs configs/lf_v8/$Q.jobs --state $S --gpus $GP --per_gpu $PG --free_mb 60000 --settle 30 --poll 10 > $S/driver.log 2>&1 < /dev/null &
echo "driver pid $!  jobs $(wc -l < configs/lf_v8/$Q.jobs)"
