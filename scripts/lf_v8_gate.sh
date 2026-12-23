#!/bin/bash
# all gate parts in parallel on GPUs 0-5; usage: scripts/lf_v8_gate.sh [parts] [models]
PARTS=${1:-"parity P H K hist graph"}; MODELS=${2:-"ouro14t ouro26t huginn"}; O=$LF_RAW/lf_v8/gate; mkdir -p $O; n=0
for m in $MODELS; do for p in $PARTS; do
  CUDA_VISIBLE_DEVICES=$((n % 6)) $LF_PY_KVP tests/lf_v8_checks.py --model $m --part $p > $O/${p}_$m.log 2>&1 & n=$((n+1)); done; done; wait
for m in $MODELS; do for p in $PARTS; do echo "== $p $m: $(tail -1 $O/${p}_$m.log)"; grep '^FAIL' $O/${p}_$m.log; done; done
