"""GPU-hours per lf_v6 queue wave (sum over jobs of ended-started from the queue state files; failed attempts that were
retried are counted only through the final state's timestamps). python scripts/lf_v6_gpuh.py"""
import glob, json, os
raw = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
tot = 0
for d in sorted(glob.glob(f"{raw}/lf_v6/queue/*/")):
    w = os.path.basename(d.rstrip("/")); h = 0; n = {}; t0 = t1 = None
    for f in glob.glob(f"{d}*.json"):
        try:
            s = json.load(open(f))
        except Exception:
            continue
        n[s.get("status")] = n.get(s.get("status"), 0) + 1
        if s.get("started") and s.get("ended"):
            h += (s["ended"] - s["started"]) / 3600
            t0 = min(t0 or s["started"], s["started"]); t1 = max(t1 or s["ended"], s["ended"])
    tot += h
    print(f"{w:14s} {n} gpu_h={h:6.1f} wall_h={((t1 - t0) / 3600 if t0 else 0):5.1f}")
print(f"total gpu_h={tot:.1f}")
