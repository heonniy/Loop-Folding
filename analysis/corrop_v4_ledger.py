"""corrop-v4 compute ledger from the queue state files ($LF_RAW/corrop/v4queue/<queue>/*.json: gpu, started, ended).

Two measures (v4 co-locates up to 2 jobs per GPU):
  job_gpu_h      : sum over jobs of (ended - started)  (co-located jobs counted separately; upper bound)
  occupied_gpu_h : per GPU, length of the union of its job intervals (GPU held by >= 1 corrop-v4 job; the allocation
                   actually consumed), attributed to stages proportionally to job time inside each occupied slice
Jobs stopped by decision (no 'ended') end at their log's last write. Interactive smoke tests / CPU analyses are not
queue jobs and are listed separately in RUN_STATUS (small). Output: public JSON (no paths; script + model only).

python analysis/corrop_v4_ledger.py --out results/corrop_v4/ledger.json
"""
import argparse
import glob
import json
import os
import re
import time
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--caps", default="V0:4,C:16,B:18,A2:20,C4:14,A1:6,reserve:2")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def stage(q):
    if q.startswith("v0"):
        return "V0"
    if q.startswith(("c1", "c2", "c6")):  # c2w = warm-seed pilot, c6 = Ouro conditional C3 follow-up (refresh)
        return "C"
    if q.startswith("b1"):
        return "B"
    if q.startswith("a2"):
        return "A2"
    if q.startswith(("c3_", "c4_", "c5", "c7_")):  # c5f = fused-refresh bench, c7 = 1024-token long replay
        return "C4"
    if q.startswith("a1"):
        return "A1"
    return "other"


caps = {k: float(v) for k, v in (t.split(":") for t in args.caps.split(","))}
now = time.time()
jobs = []
for f in sorted(glob.glob(f"{RAW}/corrop/v4queue/*/*.json")):
    q = os.path.basename(os.path.dirname(f))
    j = json.load(open(f))
    if "started" not in j:
        continue
    end = j.get("ended")
    stopped = False
    if end is None:
        lg = f[:-5] + ".log"
        alive = j.get("pid") and os.path.exists(f"/proc/{j['pid']}")
        end = now if alive else (os.path.getmtime(lg) if os.path.exists(lg) else now)
        stopped = not alive
    m = re.search(r"--model (\S+)", j["cmd"])
    s = re.search(r"scripts/(\S+)\.py", j["cmd"])
    jobs.append({"queue": q, "stage": stage(q), "name": os.path.basename(f)[:-5], "script": s.group(1) if s else None,
                 "model": m.group(1) if m else None, "status": "stopped_by_decision" if stopped else j.get("status"),
                 "gpu": j.get("gpu"), "t0": j["started"], "t1": end, "gpu_h": round((end - j["started"]) / 3600, 3),
                 "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(j["started"]))})
job_h = defaultdict(float)
for j in jobs:
    job_h[j["stage"]] += j["gpu_h"]
occ = defaultdict(float)
by_gpu = defaultdict(list)
for j in jobs:
    by_gpu[j["gpu"]].append(j)
for g, js in by_gpu.items():
    ts = sorted({j["t0"] for j in js} | {j["t1"] for j in js})
    for a, b in zip(ts[:-1], ts[1:]):
        act = [j for j in js if j["t0"] <= a and j["t1"] >= b]
        if act:
            for j in act:
                occ[j["stage"]] += (b - a) / 3600 / len(act)
t0 = min(j["t0"] for j in jobs) if jobs else None
t1 = max(j["t1"] for j in jobs) if jobs else None
res = {"caps": caps, "cap_total": 80.0,
       "occupied_gpu_h_by_stage": {k: round(v, 2) for k, v in sorted(occ.items())},
       "occupied_gpu_h_total": round(sum(occ.values()), 2),
       "job_gpu_h_by_stage": {k: round(v, 2) for k, v in sorted(job_h.items())},
       "job_gpu_h_total": round(sum(job_h.values()), 2),
       "first_job": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)) if t0 else None,
       "last_job_end": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t1)) if t1 else None,
       "wall_h_first_to_last_job": round((t1 - t0) / 3600, 2) if t0 else 0.0,
       "n_jobs": len(jobs), "n_failed": sum(j["status"] == "failed" for j in jobs),
       "jobs": [{k: v for k, v in j.items() if k not in ("t0", "t1")} for j in jobs]}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "jobs"}))
