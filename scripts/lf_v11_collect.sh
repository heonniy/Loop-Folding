#!/bin/bash
# scripts/lf_v11_collect.sh <queue> <tag> <arms file: model<TAB>arm> <roles, e.g. "fit:512 cal:128"> : job list of trace collection, 64-document shards
Q=$1; TAG=$2; S=$LF_RAW/lf_v11/queue/$Q; mkdir -p $S configs/lf_v11; J=configs/lf_v11/$Q.jobs; : > $J
while IFS=$'\t' read -r m arm; do for r in $4; do n=${r#*:}; r=${r%:*}; st=64; ev=1; bd=16; [ $m = huginn ] && { ev=8; st=32; bd=8; }
  for p in nat sol; do for s in $(seq 0 $st $((n-1))); do
    mem=40; [ $m = ouro26t ] && mem=60; [ $m = huginn ] && mem=60; echo "{\"mem\": $mem, \"name\": \"${TAG}_${m}_${p}_${r}_$s\", \"cmd\": \"CUDA_VISIBLE_DEVICES={GPU} $LF_PY_KVP scripts/lf_v11_collect.py --model $m --panel $p --role $r --tag $TAG --arm '$arm' --every $ev --bd $bd --n_docs $st --skip_docs $s\"}" >> $J; done; done; done; done < $3
wc -l $J
scripts/lf_v11_submit.sh $Q
