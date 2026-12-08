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
steps=${*:-v1 v2 v3}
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
esac; done
