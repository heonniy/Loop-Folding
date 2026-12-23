#!/bin/bash
# scripts/lf_v8_bench_sel.sh : selection-stage latency, one exclusive GPU per model
O=$LF_RAW/lf_v8/bench; mkdir -p $O
H="nat;seq=path:$(seq -s, 0 31)||||;base=w8s4||||mix0.5;mix8=path:$(seq -s, 24 31)||||mix.5;mix12=path:$(seq -s, 20 31)||||mix.5"
for x in "cl=w8s4||cl||mix0.5" "ex25=w8s4||ex:.25||mix0.5" "c2=w8s4|pp:c:0:.5|||mix0.5" "l0=w8s4|||l0|mix0.5" "l0V=w8s4|||l0/V|mix0.5" "dl50=w8s4|||dl:.5|mix0.5" "dl50V=w8s4|||dl:.5/V|mix0.5" "PK=w8s4||ex:.25|dl:.5|mix0.5" "PHK=w8s4|pp:c:0:.5|ex:.25|dl:.5|mix0.5"; do H="$H;$x"; done
A="nat;seq=path:0,1,2,3||||;base=O13||||;p03=path:0,3||||;ret=O13|ret|||"
for x in "pt50=O13||pt:.5/d3||" "va25=O13||va:.25/d3||" "c2=O13|pp:c:0:.5|||" "l0=O13|||l0|" "l0V=O13|||l0/V|" "dl25=O13|||dl:.25|" "PHK=O13|pp:c:0:.5|pt:.5/d3|dl:.25|"; do A="$A;$x"; done
g=0; for m in ouro14t ouro26t huginn; do [ $m = huginn ] && X="$H" || X="$A"; CUDA_VISIBLE_DEVICES=$g $LF_PY_KVP scripts/lf_v8_bench.py --model $m --arms "$X" --out $O/sel_$m.json > $O/sel_$m.log 2>&1 & g=$((g+1)); done; wait; tail -n 1 $O/sel_*.log
