#!/bin/bash
# main table: 4 models x 4 methods x 500 questions, batch 1.  Each shard runs the four methods on the same questions on one GPU (order rotated by the runner).  Names start with a so they go before the ablation.
#   lf_v16_main_queue.sh [print]     refuses without the frozen files
cd "$(dirname "$0")/.."; Q=$LF_RAW/lf_v16/queue; F=configs/lf_v16
for f in frozen.json frozen_detail.json frozen_arms.json; do [ -s $F/$f ] || { echo "not frozen: $f"; [ "$1" = print ] || exit 1; }; done
declare -A N=([dory]=16 [ouro26t]=16 [huginn]=8 [ouro14t]=8); i=100
for k in $(seq 0 15); do for m in dory ouro26t huginn ouro14t; do n=${N[$m]}; [ $k -lt $n ] || continue
  l="$m lf_v16_gen.py --frozen ../$F/frozen.json --cfg ../$F/frozen_arms.json --arms full_depth,depth_reduction,naive_parallel,ours --role test --B 1 --shard $k/$n --trace 1 --tag main"
  if [ "$1" = print ]; then echo "a5_main_${i}_${m}_$k: $l"; else echo "$l" > $Q/a5_main_${i}_${m}_$k.job; fi; i=$((i+1)); done; done
