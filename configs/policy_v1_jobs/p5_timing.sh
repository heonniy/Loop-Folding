#!/bin/bash
# policy-v1 P5 timing on ONE isolated H200 (waits until the GPU has no compute process). Usage: p5_timing.sh GPU
# env: LF_PY_KVP, LF_PY_LF, LF_RAW. Outputs results/policy_v1/P5/bench_<model>[_<ctx>].json
G=$1
R=$LF_RAW/corrop
OUT=results/policy_v1/P5
mkdir -p $OUT
until [ -z "$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
date +%T; nvidia-smi -i $G --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
T=bro_msec_0_m4
HO="v4:w5it1_off_T_c0.75~l0.25"
HI="w8K4j=8:4+|jac|last;w8K4b=8:4+|$T|last;w8K4o=8:4+|$HO|last;w8K4r=8:4+|v3:rw_lin_urxp|last;w8K2j=8:2+|jac|last;w4K2j=4:2+|jac|last;w4K2b=4:2+|$T|last;w16K4j=16:4+|jac|last;w8K2S4j=8:2:4+|jac|last;E1j=16:1/8:2/4:2/4:3|jac|last;E1b=16:1/8:2/4:2/4:3|$T|last;suf16=@16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31|jac|last"
HP="tp03j=pol:tol:v=d,agg=prefix,tau=0.03,W=8,kmax=8,fb=k|jac|last;tm03j=pol:tol:v=d,agg=max,tau=0.03,W=8,kmax=6|jac|last;tm03b=pol:tol:v=d,agg=max,tau=0.03,W=8,kmax=6|$T|last;tm01j=pol:tol:v=d,agg=max,tau=0.01,W=8,kmax=6|jac|last"
HPR=$R/v5/profiles/huginn_w5it1.pt,$R/v4/profiles/huginn_whd_dev.pt,$R/v3/profiles/huginn_b.pt
for C in "512,2048" "4032"; do
  CUDA_VISIBLE_DEVICES=$G $LF_PY_KVP scripts/policy_v1_benchmark.py --model huginn --out $OUT/bench_huginn_${C/,/_}.json --Bs 1,4,16 --ctxs $C --n 32 --reps 2 --warm 6 --profile $HPR --cost_Ws 1,2,4,8,16,32 --cost_methods jac,$T,$HO,v3:rw_lin_urxp --items "$HI;$HP" 2>&1 | grep -v Warn | tail -8
done
for M in ouro14t ouro26t; do
  case $M in ouro14t) PR=$R/v3/profiles/ouro14t_dagb.pt,$R/v2/profiles/ouro14t_c2anchor.pt;; ouro26t) PR=$R/v3/profiles/ouro26t_b.pt,$R/v2/profiles/ouro26t_c2anchor.pt;; esac
  OI="s13_12j=1:1/3:2|jac|full;s13_12r=1:1/3:2|v3:ret_a_lin_urxp|full;s13_12w=1:1/3:2|v3:rw_lin_urxp|full;s13_12b=1:1/3:2|$T|full;s13_12rf2l=1:1/3:2|v3:ret_a_lin_urxp|f2l;s13_12rfl=1:1/3:2|v3:ret_a_lin_urxp|fl;s13_11r=1:1/3:1|v3:ret_a_lin_urxp|full;w4K2r=4:2|v3:ret_a_lin_urxp|full;red3=@0,1,2|jac|full"
  OP="tm1r=pol:tol:v=d,agg=max,tau=0.1,W=3,kmax=3#f|v3:ret_a_lin_urxp|full;tm03r=pol:tol:v=d,agg=max,tau=0.03,W=3,kmax=3#f|v3:ret_a_lin_urxp|full"
  CUDA_VISIBLE_DEVICES=$G $LF_PY_KVP scripts/policy_v1_benchmark.py --model $M --out $OUT/bench_$M.json --Bs 1,4,16 --ctxs 512,2048,4096 --n 32 --reps 2 --warm 6 --profile $PR --cost_Ws 1,2,3,4 --cost_methods jac,$T,v3:ret_a_lin_urxp,v3:rw_lin_urxp --items "$OI;$OP" 2>&1 | grep -v Warn | tail -8
done
DI="s13_12j=1:1/3:2|jac|full;s13_12w=1:1/3:2|v3:rw_lin_urxp|full;s13_12wl=1:1/3:2|v3:rw_lin_urxp|last;w4K2j=4:2|jac|full;w4K2w=4:2|v3:rw_lin_urxp|full;s31_11j=3:1/1:1|jac|full;red3=@0,1,2|jac|full"
DP="tm1w=pol:tol:v=d,agg=max,tau=0.1,W=4,kmax=4|v3:rw_lin_urxp|full"
CUDA_VISIBLE_DEVICES=$G $LF_PY_LF scripts/policy_v1_benchmark.py --model dory --out $OUT/bench_dory.json --Bs 1,4,16 --ctxs 512,2048,4096 --n 32 --reps 2 --warm 6 --profile $R/v3/profiles/dory_b.pt --cost_Ws 1,2,3,4 --cost_methods jac,v3:rw_lin_urxp --items "$DI;$DP" 2>&1 | grep -v Warn | tail -8
date +%T; echo TIMING_DONE
