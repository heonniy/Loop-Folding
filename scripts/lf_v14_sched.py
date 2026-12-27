"""lf_v14 single scheduler for physical GPUs 0-5: every wave drops configs/lf_v14/<wave>.jobs into $LF_RAW/lf_v14/queue/<wave>/go; jobs reserve their estimated memory, so waves cannot collide.
job {"name","cmd","mem": GB, "solo": true (timing: nothing else of ours on that GPU)}. State files and log lines are those of c1f_queue. Only processes started here are ever waited for; nothing is killed.
Waves run in the order of their go files; at most --per jobs per GPU. A failed job is retried twice, never on a GPU without the full reservation. python scripts/lf_v14_sched.py [--gpus 0,1,2,3,4,5]"""
import argparse, glob, json, os, subprocess, time
ap = argparse.ArgumentParser(); ap.add_argument("--gpus", default="0,1,2,3,4,5"); ap.add_argument("--per", type=int, default=4); a = ap.parse_args(); Q = os.environ["LF_RAW"] + "/lf_v14/queue"; G = [int(g) for g in a.gpus.split(",")]; run = {}
sp = lambda w, n: f"{Q}/{w}/s/{n}.json"  # noqa


def get(w, n):
    try: s = json.load(open(sp(w, n)))
    except (OSError, ValueError): return {"status": "pending", "attempts": 0}
    if s["status"] == "running" and (w, n) not in run:      # left by an earlier driver: alive -> wait, finished -> judged by the last line of its log
        if os.path.exists(f"/proc/{s.get('pid')}"): return {**s, "status": "orphan"}
        t = open(sp(w, n)[:-5] + ".log").read().strip().split("\n")[-1]; s["status"] = "done" if t.startswith("ALLDONE") else "failed"; put(w, n, s)
    return s


def put(w, n, s): json.dump(s, open(sp(w, n) + ".tmp", "w")); os.replace(sp(w, n) + ".tmp", sp(w, n))
def log(w, t): open(f"{Q}/{w}/driver.log", "a").write(time.strftime("%H:%M:%S ") + t + "\n")  # noqa
def used(): return {int(x.split(",")[0]): float(x.split(",")[1]) / 1024 for x in subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True).strip().split("\n")}  # noqa


def tree(pid):
    try: kids = open(f"/proc/{pid}/task/{pid}/children").read().split()
    except OSError: return []
    return [pid] + [q for k in kids for q in tree(int(k))]


def held():      # GB actually held per process
    o = {}
    for l in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True).strip().split("\n"):
        if "," in l: p, m = l.split(","); o[int(p)] = o.get(int(p), 0) + float(m) / 1024
    return o


while True:
    for k, r in list(run.items()):
        rc = r["p"].poll()
        if rc is not None: s = get(*k); s.update(status="done" if rc == 0 else "failed", rc=rc, ended=time.time()); put(*k, s); log(k[0], f"{k[1]} -> {s['status']} rc={rc}"); del run[k]
    try: TXT = {g: open(g).read().split("\n") for g in sorted(glob.glob(f"{Q}/*/go"), key=os.path.getmtime)}      # one consistent copy per round: a list withdrawn meanwhile must not stop the scheduler
    except FileNotFoundError: time.sleep(1); continue
    W = list(TXT); U, o = used(), held(); M = {k: sum(o.get(q, 0) for q in tree(r["p"].pid)) for k, r in run.items()}; free = {g: 139 - U[g] - sum(max(0, r["mem"] - M[k]) for k, r in run.items() if r["g"] == g) for g in G}; nj = {g: sum(r["g"] == g for r in run.values()) for g in G}; solo = {r["g"] for r in run.values() if r["solo"]}
    for go in W:      # jobs left by an earlier scheduler keep their reservation
        for j in map(json.loads, filter(str.strip, TXT[go])):
            q = get(go.split("/")[-2], j["name"])
            if q["status"] == "orphan" and q["gpu"] in free: free[q["gpu"]] -= max(0, j.get("mem", 60) - sum(o.get(x, 0) for x in tree(q["pid"]))); nj[q["gpu"]] += 1
    held_ = {}      # GPUs kept free for a job of an earlier wave that does not fit yet (at most 1)
    for wi, go in enumerate(W):
        w = go.split("/")[-2]; J = [json.loads(l) for l in TXT[go] if l.strip()]; S = {j["name"]: get(w, j["name"]) for j in J}; left = [j for j in J if S[j["name"]]["status"] not in ("done", "orphan") and (w, j["name"]) not in run and S[j["name"]].get("attempts", 0) < 3]
        if not left and not any(k[0] == w for k in run) and not any(s["status"] == "orphan" for s in S.values()): bad = [n for n, s in S.items() if s["status"] != "done"]; log(w, f"queue finished; not done: {bad}"); os.path.exists(go) and os.replace(go, go + ".fin"); continue
        for j in left:
            m = j.get("mem", 60); so = bool(j.get("solo")); c = [g for g in G if g not in solo and held_.get(g, wi) >= wi and nj[g] < a.per and free[g] >= m and (not so or (nj[g] == 0 and U[g] < 1))]
            if not c:
                h = [g for g in G if g not in solo and g not in held_]
                if h and len(held_) < 1: held_[max(h, key=lambda x: free[x])] = wi
                continue
            g = max(c, key=lambda x: (-nj[x], free[x])); s = S[j["name"]]; s.update(status="running", gpu=g, attempts=s.get("attempts", 0) + 1, started=time.time(), cmd=j["cmd"]); lf = open(f"{Q}/{w}/s/{j['name']}.log", "a"); p = subprocess.Popen(j["cmd"].replace("{GPU}", str(g)), shell=True, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True); s["pid"] = p.pid; put(w, j["name"], s); log(w, f"GPU {g} <- {j['name']}"); run[(w, j["name"])] = dict(p=p, g=g, mem=m, solo=so); free[g] -= m; nj[g] += 1
            if so: solo.add(g)
    open(f"{Q}/sched.heartbeat", "w").write(str(time.time())); time.sleep(2)
