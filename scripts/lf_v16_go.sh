#!/bin/bash
# go <gpu> <name> <model> <script> args..   one detached job; log in $LF_RAW/lf_v16/log/<name>.log
g=$1; n=$2; m=$3; s=$4; shift 4; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; L=$LF_RAW/lf_v16/log; py=$LF_PY_KVP; [ $m = dory ] && py=$LF_PY_LF
cd $(dirname $0); CUDA_VISIBLE_DEVICES=$g setsid nohup $py $s --model $m "$@" > $L/$n.log 2>&1 < /dev/null & echo "$n gpu$g pid $!"
