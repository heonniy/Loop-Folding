"""python scripts/lf_v11_usage.py -> analysis/lf_v11/usage.{json,txt}: per queue jobs, attempts, failures, job-hours per GPU and the union of busy time per physical GPU (from the scheduler's state files)"""
import collections, glob, json, os, time
Q = os.environ["LF_RAW"] + "/lf_v11/queue"; U = collections.defaultdict(list); T = []; tot = {}
for d in sorted(glob.glob(f"{Q}/*/s"), key=os.path.getmtime):
    w = d.split("/")[-2]; S = []
    for f in glob.glob(d + "/*.json") + glob.glob(d + "/*.json.old"):
        s = json.load(open(f)); g = f.split(".json")[0] + ".log"; s["ended"] = s.get("ended") or (os.path.getmtime(g) if os.path.exists(g) else s.get("started")); S.append(s)      # adopted jobs have no end stamp: last write of their log; S = [s for s in S if s.get("started")]
    if not S: continue
    e = [(s["started"], s["ended"], s["gpu"]) for s in S]; [U[g].append((a, b)) for a, b, g in e]; o = dict(jobs=len(S), done=sum(s["status"] == "done" for s in S), job_h=round(sum(b - a for a, b, _ in e) / 3600, 1), first=time.strftime("%m-%d %H:%M", time.localtime(min(a for a, _, _ in e))), last=time.strftime("%m-%d %H:%M", time.localtime(max(b for _, b, _ in e)))); tot[w] = o; T.append(f"{w:10s} jobs {o['jobs']:4d} done {o['done']:4d} job-hours {o['job_h']:6.1f}  {o['first']} - {o['last']}")
busy = {}
for g, v in sorted(U.items()):
    s = 0; end = 0
    for a, b in sorted(v): s += max(0, b - max(a, end)); end = max(end, b)
    busy[g] = round(s / 3600, 2)
T.append(f"busy hours per physical GPU (union of our jobs' last attempts) {busy}  total {sum(busy.values()):.1f} GPU-h"); json.dump(dict(queues=tot, busy=busy), open("analysis/lf_v11/usage.json", "w"), indent=1); open("analysis/lf_v11/usage.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
