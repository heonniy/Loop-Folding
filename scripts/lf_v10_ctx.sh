#!/bin/bash
# long-prefix check of the frozen arms on the nat dev documents (48, reused; no selection). Prefix 512 and 1024, 128 scored tokens. GPUs 0-5 -> waves ctx512, ctx1024
g=0; L=$LF_RAW/lf_v10/logs
for P in 512 1024; do for m in ouro14t ouro26t huginn; do
  A=$($LF_PY_KVP -c "
import json; q=json.load(open('configs/lf_v10/freeze.json'))['models']['$m']['arms']
print(';'.join(f'{n}_own={q[n]}' for n in dict.fromkeys(['base','off','seq','v8','p03','p013','mix13','mix20','x100','x110','w0','wK']) if n in q))")
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src:scripts $LF_PY_KVP scripts/lf_v10_roll.py --model $m --panel nat --exp ctx$P --tag ctx${P}_${m}_nat_0 --arms "$A" --P $P --N 128 --bd 4 --n_docs 48 > $L/ctx${P}_$m.log 2>&1 & g=$((g+1)); done; done; wait; echo CTXDONE
