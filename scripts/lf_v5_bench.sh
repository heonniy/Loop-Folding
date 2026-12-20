#!/bin/bash
# lf_v5 timing on exclusive GPUs (0-5 only). Usage: bash scripts/lf_v5_bench.sh <gpu> <set>
set -u
G=$1; S=$2
HP="$LF_RAW/lf_v2/profx/uni_huginn.pt,$LF_RAW/lf_v2/proff/unilast_huginn.pt"
OP="$LF_RAW/lf_v2/profx2/ouro14t_s13_12.pt,$LF_RAW/corrop/v3/profiles/ouro14t_a.pt"
O=results/lf_v5/bench; mkdir -p $O
case $S in
 hser) M=huginn; P=$HP; C=512,2048,3328
   I="nat=native;fullt=pruned|1:1+|full|triton|jac;seq=pruned|1:1+|last|triton|jac"
   for R in 8 9 10 11 12 13 16; do I="$I;r$R=pruned|s$((32-R))/1:1+|last|triton|jac"; done
   I="$I;r8lxe=pruned|s24/1:1+|last|triton|jac|lxe:lx_uni;r10lxe=pruned|s22/1:1+|last|triton|jac|lxe:lx_uni;sv8=phys|1:1+|last|triton|sv:R=8;sv10=phys|1:1+|last|triton|sv:R=10" ;;
 hlane) M=huginn; P=$HP; C=512,2048,3328; I=""
   for R in 8 10 12; do I="$I;l2q$R=phys|1:1+|last|triton|sv:R=$R,lanes=s0+pf,comb=aaL;l3q$R=phys|1:1+|last|triton|sv:R=$R,lanes=s0+s0b+pf,comb=aaL;l2qx$R=phys|1:1+|last|triton|sv:R=$R,lanes=s0+pf,comb=aaL|lxe:lx_uni"; done
   I=${I#;} ;;
 hlong) M=huginn; P=$HP; C=3328  # Huginn rotary table ends at 4096 (T = ctx + timing tokens)
   I="nat=native;r8=pruned|s24/1:1+|last|triton|jac;r9=pruned|s23/1:1+|last|triton|jac;r10=pruned|s22/1:1+|last|triton|jac;r11=pruned|s21/1:1+|last|triton|jac;l2q8=phys|1:1+|last|triton|sv:R=8,lanes=s0+pf,comb=aaL;l2q10=phys|1:1+|last|triton|sv:R=10,lanes=s0+pf,comb=aaL;l2qx8=phys|1:1+|last|triton|sv:R=8,lanes=s0+pf,comb=aaL|lxe:lx_uni" ;;
 ouro) M=ouro14t; P=$OP; C=512,2048,4096
   I="nat=native;nat2=native||||||2;nat3=native||||||3;seq=pruned|1:1+|0_1_3_3|triton|jac;path013=pruned|path:0,1,3|0_1_3_3|triton|jac;s13_11=pruned|1:1/3:1|0_1_3_3|triton|jac;s13_12=pruned|1:1/3:2|0_1_3_3|triton|jac;s13_12h2=phys|1:1/3:2|0_1_3_3|triton|jac>hm:all_layer_2.ret;v2s13_12h2p=phys|1:1/3:2|full|triton|jac>hm:all_layer_2.ret;d4c=phys|1:1+|0_1_3_3|triton|d4:c:none:none" ;;
 ouro2) M=ouro14t; P=$OP; C=512,2048,4096  # same executors on the phys path (fair implementation of every baseline)
   I="seqtr=phys|1:1+|0_1_3_3|triton|d4:tr:none:none;s13_12p=phys|1:1/3:2|0_1_3_3|triton|jac;s13_11p=phys|1:1/3:1|0_1_3_3|triton|jac;path013p=phys|path:0,1,3|0_1_3_3|triton|jac;seqp=phys|1:1+|0_1_3_3|triton|jac;fulltp=phys|1:1+|full|triton|jac" ;;
esac
CUDA_VISIBLE_DEVICES=$G $LF_PY_KVP scripts/lf_v5_bench.py --model $M --items "$I" --Bs 1,2,4,8,16,32 --ctxs $C --profile $P --out $O/bench_$S.json > $LF_RAW/lf_v5/bench_$S.log 2>&1
echo "EXIT $?" >> $LF_RAW/lf_v5/bench_$S.log
