#!/bin/bash
# all gate parts on GPUs 0-5; usage: scripts/lf_v10_gate.sh [parts] [models]   part:q/n = shard
GL=(${GPUS:-0 1 2 3 4 5}); PARTS=${1:-"parity:0/4 parity:1/4 parity:2/4 parity:3/4 mem hid kvw delay hist:0/2 hist:1/2 graph:0/4 graph:1/4 graph:2/4 graph:3/4"}; MODELS=${2:-"ouro14t ouro26t huginn"}; O=$LF_RAW/lf_v10/gate; mkdir -p $O; n=0
f() { echo $O/$(echo $1 | tr ":/" "__")_$2.log; }
for m in $MODELS; do for p in $PARTS; do
  CUDA_VISIBLE_DEVICES=${GL[$((n % ${#GL[@]}))]} $LF_PY_KVP tests/lf_v10_checks.py --model $m --part ${p%%:*} --sub $([[ $p == *:* ]] && echo ${p##*:} || echo 0/1) > $(f $p $m) 2>&1 & n=$((n+1)); done; done; wait; r=0
for m in $MODELS; do for p in $PARTS; do echo "== $p $m: $(tail -1 $(f $p $m) | cut -c1-300)"; grep '^FAIL\|Error' $(f $p $m) | cut -c1-200; grep -q "ALL OK" $(f $p $m) || r=1; done; done; exit $r
