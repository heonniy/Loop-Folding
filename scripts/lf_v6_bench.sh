#!/bin/bash
# lf_v6 timing on EXCLUSIVE GPUs (0-5 only; never 6/7). Usage: bash scripts/lf_v6_bench.sh <gpu> <set>
# hmix: Huginn serial(+lxe) vs warm-start mixing (single lane, +lxe) over R, plus V5 lane methods; ouro14/ouro26: Ouro
# baselines incl. path03 and the 2-round c (missing V5 timings: path03, Ouro2.6B); dory: Dory B1-32 (missing in V5)
set -u
G=$1; S=$2
HP="$LF_RAW/lf_v2/profx/uni_huginn.pt,$LF_RAW/lf_v2/proff/unilast_huginn.pt"
O=results/lf_v6/bench; mkdir -p $O $LF_RAW/lf_v6/bench
PY=$LF_PY_KVP
case $S in
 hmix) M=huginn; P=$HP; C=512,2048,3328
   I="nat=native"
   for R in 6 7 8 9 10 12; do I="$I;r${R}lxe=pruned|s$((32-R))/1:1+|last|triton|jac|lxe:lx_uni;sv$R=phys|1:1+|last|triton|sv:R=$R|lxe:lx_uni;mix$R=phys|1:1+|last|triton|sv:R=$R,st=mix|lxe:lx_uni"; done
   I="$I;l2qx8=phys|1:1+|last|triton|sv:R=8,lanes=s0+pf,comb=aaL|lxe:lx_uni;l2mx8=phys|1:1+|last|triton|sv:R=8,lanes=s0+pf+mix,comb=aaL|lxe:lx_uni" ;;
 ouro14|ouro26) [ $S = ouro14 ] && M=ouro14t || M=ouro26t; P="$LF_RAW/corrop/v3/profiles/${M}_a.pt"; C=512,2048,4096
   I="nat=native;nat3=native||||||3;nat2=native||||||2;fullt=pruned|1:1+|full|triton|jac;seq=pruned|1:1+|0_1_3_3|triton|jac;path013=pruned|path:0,1,3|0_1_3_3|triton|jac;path03=pruned|path:0,3|0_3_3_3|triton|jac;s13_12=pruned|1:1/3:2|0_1_3_3|triton|jac;d4c=phys|1:1+|0_1_3_3|triton|d4:c:none:none" ;;
 dory) M=dory; P=""; C=512,2048,4096; PY=$LF_PY_LF
   I="nat=native;nat2=native||||||2;seq=pruned|1:1+|last|triton|jac;r2=pruned|s2/1:1+|last|triton|jac;r3=pruned|s1/1:1+|last|triton|jac" ;;
esac
CUDA_VISIBLE_DEVICES=$G $PY scripts/lf_v6_bench.py --model $M --items "$I" --Bs 1,2,4,8,16,32 --ctxs $C ${P:+--profile $P} --out $O/bench_$S.json > $LF_RAW/lf_v6/bench/bench_$S.log 2>&1
echo "EXIT $?" >> $LF_RAW/lf_v6/bench/bench_$S.log
