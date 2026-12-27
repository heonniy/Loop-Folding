"""lf_v14: one check of the run. Prints PROBLEM lines (failed for good, stopped chain, dead scheduler, idle GPU with work waiting) and the number of jobs left.   python scripts/lf_v14_watch.py"""
import collections, glob, json, os, re, subprocess, time
from lf_v14_heal import can
Q = os.environ["LF_RAW"] + "/lf_v14/queue"; c = collections.Counter()
for go in glob.glob(Q + "/*/go"):
    w = go.split("/")[-2]
    for l in open(go):
        if not l.strip(): continue
        n = json.loads(l)["name"]
        try: s = json.load(open(f"{Q}/{w}/s/{n}.json"))
        except (OSError, ValueError): s = {}
        t = s.get("status", "waiting"); c[t] += 1
        if t == "failed" and s.get("attempts", 0) >= 3 and not can(w, n): print("PROBLEM failed", w, n)
        if t == "running" and time.time() - s.get("started", time.time()) > 5400: print("PROBLEM long", w, n)
for g in glob.glob(Q + "/*/go.fin"):      # finished waves too
    w = g.split("/")[-2]
    if os.path.exists(g[:-4]) or w.startswith("smk") or w == "k1": continue
    for f in glob.glob(f"{Q}/{w}/s/*.json"):
        s = json.load(open(f)); n = os.path.basename(f)[:-5]
        if s.get("status") == "failed" and not can(w, n): print("PROBLEM failed", w, n)
last = {}
for l in open(Q + "/when.log"):
    m = re.match(r"\S+ (\S+): (.*)", l)
    if m: last[m[1]] = m[2]
P = subprocess.run(["pgrep", "-af", "lf_v14_(when|sched|heal)"], capture_output=True, text=True).stdout
for w, t in last.items():
    if t.startswith("STOPPED"): print("PROBLEM chain", w, t)
    if t.startswith("waits") and not re.search(rf"when\.py \S+ {w}\b", P): print("PROBLEM chain process gone", w)
if time.time() - float(open(Q + "/sched.heartbeat").read()) > 120: print("PROBLEM scheduler silent")
if "lf_v14_heal.py" not in P: print("PROBLEM heal process gone")
U = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True).split("\n")
idle = [int(x.split(",")[0]) for x in U if x and int(x.split(",")[0]) < 6 and float(x.split(",")[1]) < 2000]
if len(idle) > 1 and c["waiting"]: print("IDLE", *idle)
print("LEFT", c["waiting"] + c["running"], dict(c), "chains", sum(t.startswith("waits") for t in last.values()))
