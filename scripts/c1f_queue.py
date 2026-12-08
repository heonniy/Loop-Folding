"""C1F resumable multi-GPU job driver (one GPU per worker).

jobs file (*.jobs, JSON lines; *.jsonl is git-ignored as raw data): {"name": str, "cmd": str (may contain {GPU}), "after": [names] (optional)}.
State: <state_dir>/<name>.json  {status: pending|running|done|failed, gpu, pid, rc, attempts, started, ended, cmd}
       <state_dir>/<name>.log   job stdout/stderr;  <state_dir>/driver.heartbeat
A GPU is free when no job of this driver runs on it AND its used memory is < --free_mb (never preempts other jobs).
Restart-safe: on start, a 'running' job whose pid is gone is marked failed (attempt counted) and retried up to
--retries; 'done' jobs are never rerun. Workers themselves are idempotent (UidStore markers), so a retry only
recomputes unfinished uids. Exit code of the job decides done/failed.

python scripts/c1f_queue.py --jobs JOBS.jobs --state ~/lf_raw/c1f/queue/NAME --gpus 0,1,2,3,4,5,6,7 [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
ap.add_argument("--free_mb", type=int, default=1000)
ap.add_argument("--retries", type=int, default=2)
ap.add_argument("--poll", type=float, default=20)
ap.add_argument("--settle", type=float, default=60, help="seconds after a launch before placing on more GPUs")
ap.add_argument("--per_gpu", type=int, default=1, help="max concurrent jobs of this driver per GPU (corrop-v4)")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
os.makedirs(args.state, exist_ok=True)
GPUS = [int(g) for g in args.gpus.split(",")]
jobs = [json.loads(l) for l in open(args.jobs) if l.strip() and not l.startswith("#")]
names = [j["name"] for j in jobs]
assert len(set(names)) == len(names), "duplicate job names"


def sp(n):
    return os.path.join(args.state, n + ".json")


def get(n):
    try:
        return json.load(open(sp(n)))
    except (OSError, json.JSONDecodeError):
        return {"status": "pending", "attempts": 0}


def put(n, s):
    tmp = sp(n) + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, sp(n))


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(", ") for l in out.strip().splitlines())}


if args.dry_run:
    for j in jobs:
        print(f"{get(j['name'])['status']:8s} {j['name']}: {j['cmd']}")
    sys.exit(0)

procs = {}
# recover state from a previous driver
for j in jobs:
    s = get(j["name"])
    if s["status"] == "running":
        if alive(s.get("pid")):
            procs[j["name"]] = None  # orphan still running: track by pid only
        else:
            s.update(status="failed", rc=None, note="driver restart: process gone")
            put(j["name"], s)
last_launch = 0.0
while True:
    open(os.path.join(args.state, "driver.heartbeat"), "w").write(f"{time.time():.0f}\n")
    busy = {}
    for j in jobs:
        n = j["name"]
        s = get(n)
        if s["status"] != "running":
            continue
        p = procs.get(n)
        rc = p.poll() if p is not None else (None if alive(s.get("pid")) else -999)
        if rc is None:
            busy[s["gpu"]] = busy.get(s["gpu"], 0) + 1
            continue
        s.update(status="done" if rc == 0 else "failed", rc=rc, ended=time.time())
        put(n, s)
        procs.pop(n, None)
        print(f"{time.strftime('%H:%M:%S')} {n} -> {s['status']} rc={rc}", flush=True)
    st = {j["name"]: get(j["name"]) for j in jobs}
    pending = [j for j in jobs if st[j["name"]]["status"] == "pending" or
               (st[j["name"]]["status"] == "failed" and st[j["name"]]["attempts"] <= args.retries)]
    pending = [j for j in pending if all(st.get(a, {}).get("status") == "done" for a in j.get("after", []))]
    running = [n for n, s in st.items() if s["status"] == "running"]
    if not pending and not running:
        blocked = [n for n, s in st.items() if s["status"] != "done"]
        print(f"{time.strftime('%H:%M:%S')} queue finished; not done: {blocked}", flush=True)
        break
    if pending and time.time() - last_launch > args.settle:
        mem = gpu_mem()
        free = sorted([g for g in GPUS if busy.get(g, 0) < args.per_gpu and mem.get(g, 1 << 30) < args.free_mb],
                      key=lambda g: (busy.get(g, 0), mem.get(g, 0)))
        if free:
            j, g = pending[0], free[0]
            n = j["name"]
            s = st[n]
            cmd = j["cmd"].replace("{GPU}", str(g))
            log = open(os.path.join(args.state, n + ".log"), "a")
            log.write(f"\n### {time.strftime('%F %T')} attempt {s.get('attempts', 0) + 1} GPU {g}\n### {cmd}\n")
            log.flush()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
            procs[n] = p
            s.update(status="running", gpu=g, pid=p.pid, cmd=cmd, started=time.time(),
                     attempts=s.get("attempts", 0) + 1)
            put(n, s)
            last_launch = time.time()
            print(f"{time.strftime('%H:%M:%S')} GPU {g} <- {n}", flush=True)
            continue
    time.sleep(args.poll)
