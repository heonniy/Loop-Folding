"""corrop-v3 compute ledger: GPU-hours per stage from the queue state files ($LF_RAW/corrop/v3queue/<queue>/*.json:
started / ended wall-clock of each job, one GPU per job). Queue -> plan stage mapping below; CPU-only steps (operator fits,
aggregation) are not GPU time. Output: public JSON (no paths, commands reduced to the script name and model).

python analysis/corrop_v3_ledger.py --out results/corrop_v3/ledger.json
"""
import argparse
import glob
import json
import os
import re
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--caps", default="V0:4,V1:14,V2:32,V3:10,V4:8,V5:8,reserve:4")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
STAGE = {"v0_gen": "V0", "v1_main": "V1", "v2_ouro14t_a": "V2", "v2_huginn_a": "V2", "v2_huginn_b": "V2", "v2_b": "V2",
         "v3_paths": "V3", "v3_grid": "V3", "v4_policy": "V4", "v4_conf": "V4", "v5_test": "V5", "v5_bench": "V5", "v5_replay": "V5", "v5_replay2": "V5"}
caps = {k: float(v) for k, v in (t.split(":") for t in args.caps.split(","))}
now = time.time()
jobs, tot = [], {}
t0, t1 = None, None
for f in sorted(glob.glob(f"{RAW}/corrop/v3queue/*/*.json")):
    q = os.path.basename(os.path.dirname(f))
    j = json.load(open(f))
    if "started" not in j:
        continue
    end = j.get("ended") or now
    h = (end - j["started"]) / 3600
    st = STAGE.get(q, "other")
    tot[st] = tot.get(st, 0.0) + h
    t0 = min(t0 or j["started"], j["started"])
    t1 = max(t1 or end, end)
    m = re.search(r"--model (\S+)", j["cmd"])
    s = re.search(r"scripts/(\S+)\.py", j["cmd"])
    jobs.append({"queue": q, "stage": st, "name": os.path.basename(f)[:-5], "script": s.group(1) if s else None,
                 "model": m.group(1) if m else None, "status": j.get("status"), "gpu_h": round(h, 3),
                 "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(j["started"]))})
res = {"gpu_h_by_stage": {k: round(v, 2) for k, v in sorted(tot.items())}, "caps": caps,
       "gpu_h_total": round(sum(tot.values()), 2), "cap_total": 80.0,
       "wall_h_first_to_last_job": round((t1 - t0) / 3600, 2) if t0 else 0.0, "jobs": jobs}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "jobs"}))
