#!/bin/bash
# fit every (model, schedule) whose four moment files exist: lf_v2_fitall.sh PREFIX PROFDIR JSONDIR [extra fit args]
cd "$(dirname "$0")/.."
P=$1; O=$2; R=$3; shift 3
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12
mkdir -p $LF_RAW/lf_v2/$O $R
for f in $LF_RAW/lf_v2/mom/${P}*_nat_fit.pt; do
  b=$(basename $f _nat_fit.pt); b=${b#$P}; m=${b%%_*}; s=${b#*_}
  [[ $b == uni* ]] && continue; [[ $b =~ ^(huginn|ouro14t|ouro26t|dory)_ ]] || continue
  [ -f $LF_RAW/lf_v2/mom/${P}${b}_sol_dev.pt ] && [ -f $LF_RAW/lf_v2/mom/${P}${b}_nat_dev.pt ] && [ -f $LF_RAW/lf_v2/mom/${P}${b}_sol_fit.pt ] || continue
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 1; done
  $LF_PY_KVP analysis/lf_v2_fit.py --model $m --sched $s --prefix "$P" --out $LF_RAW/lf_v2/$O/$b.pt --json $R/$b.json "$@" 2>&1 | grep -v -i pynvml &
done; wait
