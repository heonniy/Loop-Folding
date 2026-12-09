cd "$(dirname "$0")/../.."
PY=${LF_PY_KVP:?}; R=${LF_RAW:?}
O="s13_12=1:1/3:2|v3:ret_a_lin_urxp|full;s13_12fl=1:1/3:2|v3:ret_a_lin_urxp|fl;s13_12f2l=1:1/3:2|v3:ret_a_lin_urxp|f2l;s13_12K=1:1/3:2^K|v3:ret_a_lin_urxp|full;s112=1:1/1:1/2:1|v3:ret_a_lin_urxp|full"
if [ "$1" = ouro ]; then
 CUDA_VISIBLE_DEVICES=6 $PY scripts/corrop_v5_benchmark.py --model ouro14t --out results/corrop_v5/V5/bench_ouro14t.json --profile $R/corrop/v3/profiles/ouro14t_dagb.pt,$R/corrop/v2/profiles/ouro14t_c2anchor.pt --items "$O" --n 64
 CUDA_VISIBLE_DEVICES=6 $PY scripts/corrop_v5_benchmark.py --model ouro26t --out results/corrop_v5/V5/bench_ouro26t.json --profile $R/corrop/v3/profiles/ouro26t_b.pt,$R/corrop/v2/profiles/ouro26t_c2anchor.pt --items "$O" --n 64
else
 H="w8K4j=8:4+|jac|last;w8K4o=8:4+|v4:w5it1_off_T_c0.75~l0.25|last;E1j=16:1/8:2/4:2/4:3|jac|last;E1o=16:1/8:2/4:2/4:3|v4:w5it1_off_T_c0.75~l0.25|last;w4K2j=4:2+|jac|last;w16K4j=16:4+|jac|last;suf16=@16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31|jac|last"
 CUDA_VISIBLE_DEVICES=7 $PY scripts/corrop_v5_benchmark.py --model huginn --out results/corrop_v5/V5/bench_huginn.json --profile $R/corrop/v5/profiles/huginn_w5it1.pt,$R/corrop/v4/profiles/huginn_whd_dev.pt --items "$H" --n 64
fi
echo BENCHDONE
# Huginn ctx 4096 + 64 decode slots exceeds the native 4096 RoPE table -> rerun at ctx 4032
if [ "$1" = huginn4k ]; then
 H="w8K4j=8:4+|jac|last;w8K4o=8:4+|v4:w5it1_off_T_c0.75~l0.25|last;E1j=16:1/8:2/4:2/4:3|jac|last;E1o=16:1/8:2/4:2/4:3|v4:w5it1_off_T_c0.75~l0.25|last;w4K2j=4:2+|jac|last;w16K4j=16:4+|jac|last;suf16=@16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31|jac|last"
 CUDA_VISIBLE_DEVICES=7 $PY scripts/corrop_v5_benchmark.py --model huginn --ctxs 4032 --out results/corrop_v5/V5/bench_huginn_ctx4032.json --profile $R/corrop/v5/profiles/huginn_w5it1.pt,$R/corrop/v4/profiles/huginn_whd_dev.pt --items "$H" --n 64
fi
