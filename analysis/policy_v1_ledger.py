"""policy-v1 compute ledger from the queue state (LF_RAW/policy_v1/queue/<state>/*.json, incl. cancelled/) and the
isolated timing GPU log. Reports: allocation GPU-h (8 GPUs x wall window), occupied GPU-h (union of job intervals per
GPU), job wall-hours (sum; jobs shared a GPU up to 4-way), per-stage breakdown and failures.
python analysis/policy_v1_ledger.py --start 2026-12-10T00:02:00 --end now --out results/policy_v1/ledger.json
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
from collections import defaultdict

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def stage(name):
    for k, v in (("p0", "P0 gen"), ("p1r", "P1 own-cache"), ("p1x", "P1 exact screen"), ("p3", "P3 probes"),
                 ("p4a", "P4 dev A"), ("p4b", "P4 dev B"), ("p5c", "P5 cal"), ("p5t", "P5 test"), ("p5a", "P5 AR")):
        if name.startswith(k):
            return v
    return "other"


def union(iv):
    iv = sorted(iv)
    tot, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        tot += cur[1] - cur[0]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default="now")
    ap.add_argument("--states", default="wave1,wave1b,p0gen")
    ap.add_argument("--timing_log", default=f"{RAW}/policy_v1/timing_g7.out")
    ap.add_argument("--extra", default="", help="json list of {name, gpu, start_epoch, end_epoch} (e.g. AR shards)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = dt.datetime.fromisoformat(a.start).timestamp()
    t1 = dt.datetime.now().timestamp() if a.end == "now" else dt.datetime.fromisoformat(a.end).timestamp()
    jobs = []
    for st in a.states.split(","):
        for f in glob.glob(f"{RAW}/policy_v1/queue/{st}/*.json") + glob.glob(f"{RAW}/policy_v1/queue/{st}/cancelled/*.json"):
            d = json.load(open(f))
            if not d.get("started"):
                continue
            nm = os.path.basename(f)[:-5]
            end = d.get("ended") or t1
            jobs.append({"name": nm, "gpu": d.get("gpu"), "s": max(d["started"], t0), "e": min(end, t1),
                         "status": d.get("status"), "rc": d.get("rc"), "cancelled": "/cancelled/" in f,
                         "attempts": d.get("attempts")})
    if a.extra:
        for x in json.load(open(a.extra)):
            jobs.append({"name": x["name"], "gpu": x["gpu"], "s": x["start_epoch"], "e": x["end_epoch"], "status": "done",
                         "rc": 0, "cancelled": False, "attempts": 1})
    per_gpu = defaultdict(list)
    by_stage = defaultdict(float)
    for j in jobs:
        if j["e"] > j["s"]:
            per_gpu[j["gpu"]].append((j["s"], j["e"]))
            by_stage[stage(j["name"])] += (j["e"] - j["s"]) / 3600
    tm = None
    if os.path.exists(a.timing_log):
        ts = [l.strip() for l in open(a.timing_log) if re.fullmatch(r"\d\d:\d\d:\d\d", l.strip())]
        if ts:
            tm = {"first_stamp": ts[0], "last_stamp": ts[-1]}
    alloc = 8 * (t1 - t0) / 3600
    occ = {str(g): union(v) / 3600 for g, v in per_gpu.items()}
    res = {"window": {"start": a.start, "end": dt.datetime.fromtimestamp(t1).isoformat(timespec="seconds"),
                      "hours": (t1 - t0) / 3600},
           "allocation_gpu_h": alloc, "occupied_gpu_h_queue": sum(occ.values()), "occupied_by_gpu_h": occ,
           "job_wall_h_sum": sum(by_stage.values()), "job_wall_h_by_stage": dict(by_stage),
           "n_jobs": len(jobs), "n_failed_nonorphan": sum(1 for j in jobs if j["status"] == "failed" and j["rc"] != -999),
           "n_cancelled": sum(1 for j in jobs if j["cancelled"]), "timing_gpu": tm,
           "note": ("jobs shared GPUs up to 4-way (per_gpu=4); job_wall_h_sum therefore exceeds occupied GPU-h. GPU 7 was "
                    "drained from the queue at ~01:55 and used only for isolated timing from 02:19.")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in res.items() if k != "occupied_by_gpu_h"}, indent=1))


if __name__ == "__main__":
    main()
