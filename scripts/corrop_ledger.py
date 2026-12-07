"""corrop-v2 GPU budget ledger from c1f_queue state files ($LF_RAW/corrop/queue/<queue>/<job>.json).

GPU-seconds per job = ended - started of its last attempt (+ earlier attempts reconstructed from the job log headers
'### <date> attempt n GPU g' and the next header / file mtime). One job = one GPU. Stage = job-name prefix (c0..c6).
Running jobs are counted up to now. Writes a JSON ledger (public: job names, commands, seconds, status; no paths).

python scripts/corrop_ledger.py --alloc_start 2026-12-08T00:33:27+09:00 --out configs/corrop_actual_manifest.json
"""
import argparse
import datetime as dtm
import glob
import json
import os
import re
import time

ap = argparse.ArgumentParser()
ap.add_argument("--alloc_start", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--extra", default="", help="optional JSON list of manual entries {stage,name,gpu_sec,note}")
ap.add_argument("--caps", default="C0:4,C1:12,C2:18,C3:14,C4:6,C5:8,C6:10")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
now = time.time()
t_alloc = dtm.datetime.fromisoformat(args.alloc_start).timestamp()
jobs = []
for sf in sorted(glob.glob(f"{RAW}/corrop/queue/*/*.json")):
    q = os.path.basename(os.path.dirname(sf))
    s = json.load(open(sf))
    if "started" not in s:
        continue
    name = os.path.basename(sf)[:-5]
    log = sf[:-5] + ".log"
    hdr = []
    if os.path.exists(log):
        for l in open(log, errors="replace"):
            m = re.match(r"### (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) attempt (\d+) GPU (\d+)", l)
            if m:
                hdr.append(time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")))
    end = s.get("ended") or now
    last = end - s["started"]
    earlier = sum(hdr[i + 1] - hdr[i] for i in range(len(hdr) - 1)) if len(hdr) > 1 else 0.0
    jobs.append({"queue": q, "name": name, "stage": name.split("_")[0].upper(), "status": s["status"],
                 "attempts": s.get("attempts", 1), "gpu": s.get("gpu"), "rc": s.get("rc"),
                 "gpu_sec": round(last + earlier, 1), "failed_attempt_sec": round(earlier, 1),
                 "started": dtm.datetime.fromtimestamp(s["started"]).isoformat(timespec="seconds"),
                 "ended": dtm.datetime.fromtimestamp(s["ended"]).isoformat(timespec="seconds") if s.get("ended") else None,
                 "cmd": s.get("cmd")})
if args.extra and os.path.exists(args.extra):
    for e in json.load(open(args.extra)):
        jobs.append(dict(e, queue="manual", status=e.get("status", "done")))
caps = {k: float(v) for k, v in (x.split(":") for x in args.caps.split(","))}
stages = {}
for j in jobs:
    st = stages.setdefault(j["stage"], {"gpu_h": 0.0, "jobs": 0, "failed": 0, "running": 0, "cap_gpu_h": caps.get(j["stage"])})
    st["gpu_h"] += j["gpu_sec"] / 3600
    st["jobs"] += 1
    st["failed"] += j["status"] == "failed"
    st["running"] += j["status"] == "running"
for st in stages.values():
    st["gpu_h"] = round(st["gpu_h"], 3)
total = round(sum(j["gpu_sec"] for j in jobs) / 3600, 3)
out = {"protocol": "corrop-v2", "allocation_start": args.alloc_start,
       "elapsed_wall_h": round((now - t_alloc) / 3600, 3), "wall_cap_h": 10, "gpu_h_total": total, "gpu_h_cap": 80,
       "stages": stages, "generated": dtm.datetime.fromtimestamp(now).isoformat(timespec="seconds"), "jobs": jobs}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("elapsed_wall_h", "gpu_h_total", "stages")}, indent=1))
