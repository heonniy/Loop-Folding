#!/bin/bash
# scripts/lf_v9_bench_run.sh <config select|freeze> <tag> [ctxs] [shuffle seed] : every arm of the config, one exclusive GPU per model
O=$LF_RAW/lf_v9/bench; mkdir -p $O; g=${G0:-0}
for m in ouro14t ouro26t huginn; do
  X=$($LF_PY_KVP -c "import json,sys; A=json.load(open('configs/lf_v9/$1.json'))['models'].get('$m',{}).get('arms',{}); k=sorted(A,key=lambda n:n!='seq_own'); import random; s='${4:-}'; s and random.Random(int(s)).shuffle(k); print(';'.join(['nat']+[n[:-4]+'='+A[n] for n in k]))")
  CUDA_VISIBLE_DEVICES=$g $LF_PY_KVP scripts/lf_v9_bench.py --model $m --arms "$X" --ctxs ${3:-2048} --out $O/$2_$m.json > $O/$2_$m.log 2>&1 & g=$((g+1)); done; wait; tail -qn 1 $O/$2_*.log
