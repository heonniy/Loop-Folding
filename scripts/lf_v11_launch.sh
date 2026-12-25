#!/bin/bash
# scripts/lf_v11_launch.sh <wave>: refuses to start unless every gate part of every model in the wave passed on the CURRENT executor source, then queues on physical GPUs 0-5
W=$1; S=$LF_RAW/lf_v11/queue/$W; mkdir -p $S; $LF_PY_KVP scripts/lf_v11_jobs.py $W || exit 1
$LF_PY_KVP - $W <<'PY' || exit 1
import glob, json, os, sys
src = max(os.path.getmtime(f"src/loopfold/{x}.py") for x in ("lf_v11_rig", "lf_v10_rig", "lf_v9_rig", "lf_v9_engine")); b = []
for m in json.load(open(f"configs/lf_v11/waves/{sys.argv[1]}.json"))["models"]:
    need = ["lane", "path", "causal", "delay"] + (["parity0", "parity1", "parity2", "graph0", "graph1"] + (["parity3"] if m == "huginn" else []))
    for p in need:
        f = f"results/lf_v11/gate/{p}_{m}.json"
        if not os.path.exists(f) or json.load(open(f))["fail"] or os.path.getmtime(f) < src: b.append((p, m))
print("gate", b or "OK"); sys.exit(bool(b) and not os.environ.get("PILOT"))
PY
nohup $LF_PY_KVP scripts/c1f_queue.py --settle ${SETTLE:-15} --poll 5 --jobs configs/lf_v11/$W.jobs --state $S/s --gpus ${GPUS:-0,1,2,3,4,5} --per_gpu ${PER:-2} --free_mb ${FREE:-65000} > $S/driver.log 2>&1 < /dev/null &
echo started
