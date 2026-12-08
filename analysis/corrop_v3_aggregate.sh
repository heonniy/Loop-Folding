#!/bin/bash
# corrop-v3: regenerate public aggregate JSONs from the raw stores ($LF_RAW/corrop/v3/...). Usage: bash analysis/corrop_v3_aggregate.sh [STEP...]
# Steps: v1 v2 v3 v4 v5 (default: all that have data). Python: $LF_PY_KVP (falls back to python3).
set -u
cd "$(dirname "$0")/.."
P=${LF_PY_KVP:-python3}
B=${BOOT:-1000}
R=results/corrop_v3
mk(){ # what split exp models out [extra...]
  local what=$1 split=$2 exp=$3 models=$4 out=$5; shift 5
  $P analysis/corrop_report.py "$what" --ns v3 --split "$split" --exp "$exp" --models "$models" --boot $B --out "$out" "$@" 2>&1 | tail -1; }
# V4 cascade search (theta chosen on fresh policy) and the V5 frozen cascades (theta from configs/corrop_v3_finalists.json)
CAS_FREE="ouro14t=p0|path>s13_12|v3:ret_a_lin_urxp=cont;ouro14t=p0|path>s112|v3:a_lin_urxp=cont;ouro26t=p0|path>s13_12|v3:ret_a_lin_urxp=cont;ouro26t=p0|path>s112|v3:a_lin_urxp=cont;huginn=suf8|path>suf16|path=restart;huginn=suf6|path>suf12|path=restart;dory=p3|path>p123|path=restart;dory=p23|path>p123|path=restart"
CAS_FIXED=$($P -c "import json;print(';'.join('%s=%s>%s=%s=%r'%(c['model'],c['A'],c['B'],c['mode'],c['theta']) for c in json.load(open('configs/corrop_v3_finalists.json'))['cascades']))")
PAIRS="ouro14t=s13_12|v3:ret_a_lin_urxp=s13_12|v3:anchor_binned4_geom;ouro26t=s13_12|v3:ret_a_lin_urxp=s13_12|v3:anchor_binned4_geom;\
ouro14t=s13_12|v3:ret_a_lin_urxp=p023|path;ouro26t=s13_12|v3:ret_a_lin_urxp=p023|path;\
ouro14t=s112|v3:a_lin_urxp=p023|path;ouro26t=s112|v3:a_lin_urxp=p013|path;ouro14t=s112|v3:a_lin_urxp=p013|path;\
ouro26t=s112|v3:a_lin_urxp=s112|v3:anchor_binned4_geom;ouro14t=s112|v3:a_lin_urxp=s112|v3:anchor_binned4_geom;\
huginn=suf8|path=E1|jac;huginn=E1|v3:rw_lin_urxp=E1|jac;huginn=suf12|path=E1ov|jac;huginn=suf16|path=E1ov|jac;huginn=g8|path=suf8|path;\
dory=p23|path=s31|jac;dory=s31|v3:rw_lin_urxp=s31|jac"
steps=${*:-v1 v2 v3 v4 v5}
for s in $steps; do case $s in
v1)
  for w in mech hook; do $P analysis/corrop_v3_report.py $w --exp v1_main --split old_fit --out $R/V1/${w}_old_fit.json; done
  mk win old_fit v1_main ouro14t,ouro26t,huginn,dory $R/V1/win_old_fit.json ;;
v2)
  mk win old_cal v2_cal_a ouro14t $R/V2/win_ouro14t_cal_a.json
  mk stride old_cal v2_cal_a ouro14t $R/V2/stride_ouro14t_cal_a.json
  mk win old_cal v2_hug_a huginn $R/V2/win_huginn_cal_a.json
  mk stride old_cal v2_hug_a huginn $R/V2/stride_huginn_cal_a.json
  mk win old_cal v2_hug_b huginn $R/V2/win_huginn_cal_b.json
  mk stride old_cal v2_hug_b huginn $R/V2/stride_huginn_cal_b.json
  mk win old_cal v2_cal_a ouro26t,dory $R/V2/win_o26dory_cal_a.json
  mk stride old_cal v2_cal_a ouro26t,dory $R/V2/stride_o26dory_cal_a.json
  mk win old_cal v2_dag_eval ouro14t $R/V2/win_ouro14t_dag_eval.json
  mk stride old_cal v2_dag_eval ouro14t $R/V2/stride_ouro14t_dag_eval.json ;;
v3)
  mk stride old_cal v3_grid ouro14t,ouro26t,huginn,dory $R/V3/stride_grid_cal.json ;;
v4)
  $P analysis/corrop_v3_policy.py --split fresh_policy --exp v4_policy --out $R/V4/policy_fresh_policy.json | tail -3
  $P analysis/corrop_v3_policy.py --split fresh_policy --exp v4_conf --out $R/V4/cascade_fresh_policy.json --cascades "$CAS_FREE" | tail -3 ;;
v5)
  for m in ouro14t ouro26t huginn dory; do
    mk win fresh_test v5_test $m $R/V5/win_${m}_test.json
    mk stride fresh_test v5_test $m $R/V5/stride_${m}_test.json
  done
  for m in ouro14t ouro26t; do mk win fresh_test v5_test $m $R/V5/win_${m}_test_vsanchor.json --ref v3:anchor_binned4_geom; done
  mk win fresh_test v5_bf16 ouro14t,ouro26t,huginn,dory $R/V5/win_bf16_test.json
  mk stride fresh_test v5_bf16 ouro14t,ouro26t,huginn,dory $R/V5/stride_bf16_test.json
  $P analysis/corrop_v3_bf16_parity.py --out $R/V5/bf16_parity_test.json | tail -40
  $P analysis/corrop_v3_policy.py --split fresh_test --exp v5_test --out $R/V5/policy_fresh_test.json \
     --cascades "$CAS_FIXED" --pairs "$PAIRS" | tail -40
  $P analysis/corrop_v3_replay_report.py --split fresh_test --exp v5_replay --boot $B --out $R/V5/replay_test.json | tail -40
  $P analysis/corrop_v3_replay_report.py --split fresh_test --exp v5_replay2 --models huginn --boot $B --out $R/V5/replay2_huginn_test.json | tail -12
  $P analysis/corrop_v3_bench_table.py $R/V5/bench_ouro14t.json $R/V5/bench_ouro26t.json $R/V5/bench_huginn.json $R/V5/bench_dory.json --out $R/V5/bench_summary.json > /dev/null
  $P analysis/corrop_v3_figures.py --policy $R/V5/policy_fresh_test.json --bench "$R/V5/bench_*.json" --B 1 --ctx 2048 --outdir figures/corrop_v3 ;;
esac; done
