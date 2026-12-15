"""csr-v1 compute ledger: allocation GPU-h (8 GPUs held from the allocation start) and per-wave job GPU-slot hours
from the queue state files ($LF_RAW/csr_v1/queue/<wave>/<job>.json). Several jobs share one GPU (per_gpu > 1), so job
slot-hours exceed occupied GPU-hours; occupied GPU-hours = union of busy intervals per GPU.

python analysis/csr_v1_ledger.py --start 2026-12-15T13:52 [--end now]
"""
import argparse
import datetime as dt
import glob
import json
import os
import time
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True, help="allocation start, local time ISO (KST)")
ap.add_argument("--end", default="now")
ap.add_argument("--gpus", type=int, default=8)
ap.add_argument("--out", default="results/csr_v1/audit/csr_v1_ledger.json")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
t0 = dt.datetime.fromisoformat(args.start).timestamp()
t1 = time.time() if args.end == "now" else dt.datetime.fromisoformat(args.end).timestamp()
waves, busy = {}, defaultdict(list)
for d in sorted(glob.glob(f"{RAW}/csr_v1/queue/*")):
    w = os.path.basename(d)
    jobs = defaultdict(int)
    hours = 0.0
    for f in glob.glob(f"{d}/*.json"):
        s = json.load(open(f))
        if "started" not in s:
            continue
        a, b = s["started"], s.get("ended") or t1
        hours += (b - a) / 3600
        jobs[s["status"]] += 1
        busy[s["gpu"]].append((a, b))
    waves[w] = {"job_slot_hours": round(hours, 2), "jobs": dict(jobs)}
occ = 0.0
for g, iv in busy.items():
    iv.sort()
    cs, ce = iv[0]
    for a, b in iv[1:]:
        if a > ce:
            occ += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    occ += ce - cs
L = {"allocation_start": args.start, "snapshot": dt.datetime.fromtimestamp(t1).isoformat(timespec="minutes"),
     "wall_hours": round((t1 - t0) / 3600, 2), "allocation_gpu_hours": round(args.gpus * (t1 - t0) / 3600, 2),
     "cap": {"allocation_gpu_hours": 80, "wall_hours": 10},
     "occupied_gpu_hours": round(occ / 3600, 2), "waves": waves,
     "note": "allocation counts all 8 GPUs from the moment the previous workload was stopped (setup/coding time included)"}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(L, open(args.out, "w"), indent=1)
print(json.dumps(L, indent=1))
