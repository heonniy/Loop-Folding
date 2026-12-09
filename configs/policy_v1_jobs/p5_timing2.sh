#!/bin/bash
# policy-v1 P5 timing of the FROZEN finalists (configs/policy_v1_finalists_*.json) on one isolated H200, after p5_timing.sh.
# Usage: p5_timing2.sh GPU WAIT_LOG
G=$1
until grep -q TIMING_DONE $2 2>/dev/null; do sleep 30; done
until [ -z "$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
R=$LF_RAW/corrop
OUT=results/policy_v1/P5
FD=configs/policy_v1_fitted
date +%T
T=bro_msec_0_m4
HPR=$R/v5/profiles/huginn_w5it1.pt,$R/v4/profiles/huginn_whd_dev.pt,$R/v3/profiles/huginn_b.pt
HI="w8K3=8:3+|jac|last;w8K4=8:4+|jac|last;w8K6=8:6+|jac|last;w8K3S4=8:3:4+|jac|last;E1=16:1/8:2/4:2/4:3|jac|last"
HP="T6_3e-4=pol:risk:tau=3e-4,W=8,kmax=8,v=d,fb=k|jac|last;T6_1e-4=pol:risk:tau=1e-4,W=8,kmax=8,v=d,fb=k|jac|last;T6_3e-5=pol:risk:tau=3e-5,W=8,kmax=8,v=d,fb=k|jac|last;T7_1e-4=pol:risk:tau=1e-4,W=8,kmax=8,v=d,fb=k,rule=cost|jac|last;T7_3e-5=pol:risk:tau=3e-5,W=8,kmax=8,v=d,fb=k,rule=cost|jac|last;T1p_W8_0.1=pol:tol:v=d,agg=prefix,tau=0.1,W=8,kmax=8,fb=k|jac|last;T1p_W8_0.03=pol:tol:v=d,agg=prefix,tau=0.03,W=8,kmax=8,fb=k|jac|last;T4p_0.3=pol:tol:v=d,agg=prefix,tau=0.3,W=8,kmax=8,fb=k|jac|last"
CUDA_VISIBLE_DEVICES=$G $LF_PY_KVP scripts/policy_v1_benchmark.py --model huginn --out $OUT/bench2_huginn.json --Bs 1,4,16 --ctxs 512,2048 --n 32 --reps 2 --warm 6 --profile $HPR --coef $FD/huginn_p4b_jac_coef.json --dep $FD/huginn_p4b_jac_dep.json --items "$HI;$HP" 2>&1 | grep -v Warn | grep "\"native\""
for M in ouro14t ouro26t; do
  case $M in ouro14t) PR=$R/v3/profiles/ouro14t_dagb.pt,$R/v2/profiles/ouro14t_c2anchor.pt;; ouro26t) PR=$R/v3/profiles/ouro26t_b.pt,$R/v2/profiles/ouro26t_c2anchor.pt;; esac
  OI="s13_11=1:1/3:1|v3:ret_a_lin_urxp|f2l;s13_12=1:1/3:2|v3:ret_a_lin_urxp|f2l;s13_13=1:1/3:3|v3:ret_a_lin_urxp|f2l"
  OP="T1m_0.3=pol:tol:v=d,agg=max,tau=0.3,W=3,kmax=3#f|v3:ret_a_lin_urxp|f2l;T1m_0.1=pol:tol:v=d,agg=max,tau=0.1,W=3,kmax=3#f|v3:ret_a_lin_urxp|f2l;T3m_0.03=pol:tol:v=d,agg=max,ext=1,tau=0.03,W=3,kmax=3#f|v3:ret_a_lin_urxp|f2l;T4m_0.3=pol:tol:v=d,agg=max,tau=0.3,W=3,kmax=3#f|v3:ret_a_lin_urxp|f2l"
  CUDA_VISIBLE_DEVICES=$G $LF_PY_KVP scripts/policy_v1_benchmark.py --model $M --out $OUT/bench2_$M.json --Bs 1,4,16 --ctxs 512,2048 --n 32 --reps 2 --warm 6 --profile $PR --dep $FD/${M}_p4b_v3ret_a_lin_urxp_dep.json --items "$OI;$OP" 2>&1 | grep -v Warn | grep "\"native\""
done
DI="s13_12=1:1/3:2|v3:rw_lin_urxp|full;s31_11=3:1/1:1|v3:rw_lin_urxp|full;w4K2=4:2|v3:rw_lin_urxp|full"
DP="T1m_0.1=pol:tol:v=d,agg=max,tau=0.1,W=4,kmax=4|v3:rw_lin_urxp|full;T1m_0.01=pol:tol:v=d,agg=max,tau=0.01,W=4,kmax=4|v3:rw_lin_urxp|full;T4m_0.3=pol:tol:v=d,agg=max,tau=0.3,W=4,kmax=4|v3:rw_lin_urxp|full"
CUDA_VISIBLE_DEVICES=$G $LF_PY_LF scripts/policy_v1_benchmark.py --model dory --out $OUT/bench2_dory.json --Bs 1,4,16 --ctxs 512,2048 --n 32 --reps 2 --warm 6 --profile $R/v3/profiles/dory_b.pt --dep $FD/dory_p4b_v3rw_lin_urxp_dep.json --items "$DI;$DP" 2>&1 | grep -v Warn | grep "\"native\""
date +%T; echo TIMING2_DONE
