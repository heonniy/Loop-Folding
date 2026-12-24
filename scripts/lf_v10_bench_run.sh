#!/bin/bash
# scripts/lf_v10_bench_run.sh <config> <tag> <Bs> <ctxs> <shuffle seed> [models] : arms of the config, one exclusive GPU per model (G0, G0+1, ..)
O=$LF_RAW/lf_v10/bench; mkdir -p $O; g=${G0:-0}
for m in ${6:-ouro14t ouro26t huginn}; do
  X=$($LF_PY_KVP -c "import json,random; q=json.load(open('configs/lf_v10/$1.json'))['models']['$m']; A={n[:-4] if n.endswith('_own') else n:v for n,v in q['arms'].items()}; k=[n for n in (q.get('timed') or list(A)) if n!='seq']; k=k if '$1'!='val' else [n for n in k if n[0] in 'xw' or n=='base']; random.Random(int('$5')).shuffle(k); print(';'.join(['nat']+[n+'='+A[n] for n in ['seq']+k]))")
  CUDA_VISIBLE_DEVICES=$g $LF_PY_KVP scripts/lf_v10_bench.py --model $m --arms "$X" --Bs $3 --ctxs $4 --out $O/$2_r$5_$m.json > $O/$2_r$5_$m.log 2>&1 & g=$((g+1)); done; wait; tail -qn 1 $O/$2_r$5_*.log
