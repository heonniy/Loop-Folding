#!/bin/bash
# scripts/lf_v10_bench_rep.sh <config> <tag> <Bs> <ctxs> <seeds> <gpu> <model> : independent processes one after another on one exclusive GPU, arm order shuffled by the seed
for s in $5; do G0=$6 scripts/lf_v10_bench_run.sh $1 $2 $3 $4 $s $7; done; echo REPDONE $7
