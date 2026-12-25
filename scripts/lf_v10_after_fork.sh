#!/bin/bash
# after the fork queue: distance diagnostic, 16 dev documents per model and panel, GPUs 0-5 -> $LF_RAW/lf_v10/dist
until grep -q CHAINDONE $LF_RAW/lf_v10/logs/after_test.log; do sleep 10; done
mkdir -p $LF_RAW/lf_v10/logs; g=0
for m in ouro14t ouro26t huginn; do for p in nat sol; do
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src:scripts $LF_PY_KVP scripts/lf_v10_dist.py --model $m --panel $p > $LF_RAW/lf_v10/logs/dist_${m}_$p.log 2>&1 & g=$((g+1)); done; done; wait; echo DISTDONE
