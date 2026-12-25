#!/bin/bash
# long-prefix check, part 2: the 12 composite documents of the lf_v10 'long' role at prefix 512 and 2048 (paired). Waits for lf_v10_ctx.sh. GPUs 0-5
L=$LF_RAW/lf_v10/logs; until grep -q CTXDONE $L/ctx.log; do sleep 10; done
g=0
for P in 2048 512; do for m in ouro14t ouro26t huginn; do
  A=$($LF_PY_KVP -c "
import json; q=json.load(open('configs/lf_v10/freeze.json'))['models']['$m']['arms']
print(';'.join(f'{n}_own={q[n]}' for n in dict.fromkeys(['base','off','seq','v8','p03','p013','mix13','mix20','x100','x110','w0','wK']) if n in q))")
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src:scripts $LF_PY_KVP scripts/lf_v10_long.py --model $m --panel nat --role long --split lf_v10 --exp long$P --tag long${P}_${m}_nat_0 --arms "$A" --P $P --N 128 --bd 1 --n_docs 12 > $L/long${P}_$m.log 2>&1 & g=$((g+1)); done; done; wait; echo LONGDONE
