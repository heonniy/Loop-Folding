#!/bin/bash
# all gate parts in parallel on GPUs 0-5; usage: scripts/lf_v9_gate.sh [parts] [models]
PARTS=${1:-"parity resp two pred kv graph:0/3 graph:1/3 graph:2/3"}; MODELS=${2:-"ouro14t ouro26t huginn"}; O=$LF_RAW/lf_v9/gate; mkdir -p $O; n=0
for m in $MODELS; do for p in $PARTS; do
  CUDA_VISIBLE_DEVICES=$((n % 6)) $LF_PY_KVP tests/lf_v9_checks.py --model $m --part ${p%%:*} --sub $([[ $p == *:* ]] && echo ${p##*:} || echo 0/1) > $O/$(echo $p | tr ":/" "__")_$m.log 2>&1 & n=$((n+1)); done; done; wait; r=0
for m in $MODELS; do for p in $PARTS; do echo "== $p $m: $(tail -1 $O/$(echo $p | tr ":/" "__")_$m.log | cut -c1-300)"; grep '^FAIL' $O/$(echo $p | tr ":/" "__")_$m.log; grep -q "ALL OK" $O/$(echo $p | tr ":/" "__")_$m.log || r=1; done; done; exit $r
