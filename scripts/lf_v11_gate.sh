#!/bin/bash
# scripts/lf_v11_gate.sh [queue name] : every gate part of every model as independent jobs on GPUs 0-5 (toy reference on CPU first); lf_v11_launch.sh reads results/lf_v11/gate
Q=${1:-gate}; S=$LF_RAW/lf_v11/queue/$Q; mkdir -p $S; J=configs/lf_v11/$Q.jobs; : > $J
add() { echo "{\"name\": \"$2_$3_$1\", \"cmd\": \"CUDA_VISIBLE_DEVICES={GPU} $LF_PY_KVP tests/lf_v11_checks.py --model $1 --part $2 --sub $3/$4\"}" >> $J; }
for m in huginn ouro26t ouro14t; do n=3; [ $m = huginn ] && n=4
  for i in $(seq 0 $((n-1))); do add $m parity $i $n; done
  for p in graph; do add $m $p 0 2; add $m $p 1 2; done; for p in lane path causal delay; do add $m $p 0 1; done; done
timeout 100 $LF_PY_KVP tests/lf_v11_toy.py > $S/toy.log 2>&1; tail -n 1 $S/toy.log; wc -l $J
nohup $LF_PY_KVP scripts/c1f_queue.py --settle 5 --poll 3 --jobs $J --state $S/s --gpus ${GPUS:-0,1,2,3,4,5} --per_gpu ${PER:-2} --free_mb 50000 > $S/driver.log 2>&1 < /dev/null &
