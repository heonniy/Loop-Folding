#!/bin/bash
# scripts/lf_v10_launch.sh <queue name> <waves,comma>: starts only if every gate result and the preflight pass.
# Ouro jobs: GPUs 0-2, two per GPU. Huginn jobs (many 32-depth banks): GPUs 3-5, one per GPU. GPUs 6,7 are never used.
Q=$1; WV=$2; S=$LF_RAW/lf_v10/queue/$Q; mkdir -p $S configs/lf_v10; g=${G0:-0}
$LF_PY_KVP - <<'PY' || exit 1
import json, os, sys
b = []
for p in "parity0 parity1 parity2 parity3 mem hid kvw delay hist0 hist1 graph0 graph1 graph2 graph3".split():
    for m in ("ouro14t", "ouro26t", "huginn"):
        f = f"results/lf_v10/gate/{p}_{m}.json"
        if not os.path.exists(f) or json.load(open(f))["fail"] or os.path.getmtime(f) < max(os.path.getmtime(f"src/loopfold/{x}.py") for x in ("lf_v10_rig", "lf_v9_rig", "lf_v9_engine")): b.append((p, m))
print("gate", "FAIL or stale" if b else "OK", b); sys.exit(bool(b))
PY
P=(); for m in ouro14t ouro26t huginn; do CUDA_VISIBLE_DEVICES=$g $LF_PY_KVP scripts/lf_v10_preflight.py --wave $WV --model $m > $S/preflight_$m.log 2>&1 & P+=($!); g=$((g+1)); done
for p in ${P[@]}; do wait $p || { tail -qn 3 $S/preflight_*.log; echo "preflight FAILED, nothing started"; exit 1; }; done
for w in ${WV//,/ }; do $LF_PY_KVP scripts/lf_v10_jobs.py $w; done > configs/lf_v10/$Q.jobs
grep -v _huginn_ configs/lf_v10/$Q.jobs > $S/o.jobs; grep _huginn_ configs/lf_v10/$Q.jobs > $S/h.jobs
R="$LF_PY_KVP scripts/c1f_queue.py --settle 25 --poll 5"
nohup ${AFTER:+scripts/lf_v10_after.sh $AFTER} $R --jobs $S/o.jobs --state $S/o --gpus ${GO:-0,1,2} --per_gpu ${PO:-2} --free_mb 62000 > $S/driver_o.log 2>&1 < /dev/null &
nohup $R --jobs $S/h.jobs --state $S/h --gpus ${GH:-3,4,5} --per_gpu ${PH:-1} --free_mb 5000 > $S/driver_h.log 2>&1 < /dev/null &
sleep 1; echo "started ouro $(wc -l < $S/o.jobs) huginn $(wc -l < $S/h.jobs)"
