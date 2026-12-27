#!/bin/bash
# started once after validation is submitted: waits for it, lists the ties of the committed rule and hands their timing runs (5 processes, B1 / B8, ctx 2048) to the scheduler. Decides nothing.
Q=$LF_RAW/lf_v14/queue; while [ ! -f $Q/val/go.fin ] || [ -f $Q/val/go ]; do sleep 5; done
$LF_PY_KVP scripts/lf_v14_select.py ties > analysis/lf_v14/val_ties.txt 2>&1 || { echo FAILED; exit 1; }
$LF_PY_KVP - <<'P' || { echo FAILED; exit 1; }
import json, subprocess, sys
T = json.loads([l for l in open("analysis/lf_v14/val_ties.txt") if l.startswith("TIME ")][0][5:]); V = json.load(open("configs/lf_v14/waves/val.json"))["models"]
json.dump(dict(models={m: dict(arms={k: V[m]["arms"][k] for k in ["B13"] + ids}) for m, ids in T.items() if ids}), open("configs/lf_v14/bench_val.json", "w"), indent=1)
P
$LF_PY_KVP scripts/lf_v14_benchjobs.py configs/lf_v14/bench_val.json val 1,8 2048 0-4 && bash scripts/lf_v14_submit.sh bench_val && echo SUBMITTED
