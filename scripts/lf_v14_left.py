"""queue state from the per-job status files (driver.log restarts at every submission).   python scripts/lf_v14_left.py"""
import collections, glob, json, os
Q = os.environ["LF_RAW"] + "/lf_v14/queue"
for g in sorted(glob.glob(Q + "/*/go"), key=os.path.getmtime):
    w = g.split("/")[-2]; c, bad = collections.Counter(), []
    for l in open(g):
        if not l.strip(): continue
        n = json.loads(l)["name"]; f = f"{Q}/{w}/s/{n}.json"; s = json.load(open(f)).get("status", "?") if os.path.exists(f) else "waiting"; c[s] += 1
        if s == "failed": bad.append(n)
    print(f"{w:14s}", dict(c), *bad)
