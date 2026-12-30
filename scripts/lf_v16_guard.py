"""runs on the server next to the queue: restarts a dead worker, retries a failed job once (then leaves it in fail/), records how long every GPU was empty, reports a process that holds a GPU without using it.   python lf_v16_guard.py
state: $LF_RAW/lf_v16/log/guard.log (events), guard.json (idle seconds per GPU, time of the last check)"""
import glob, json, os, subprocess, sys, time
R = os.environ["LF_RAW"] + "/lf_v16"; Q = R + "/queue"; here = os.path.dirname(os.path.abspath(__file__)); idle, zero, tried = {str(g): 0 for g in range(8)}, {str(g): 0 for g in range(8)}, set(); empty = dict(idle); last = time.time()
say = lambda *x: print(time.strftime("%m-%d %H:%M:%S"), *x, flush=True)  # noqa: E731
while not os.path.exists(Q + "/STOPGUARD"):
    ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines(); live = {p.split()[-1] for p in ps if "lf_v16_q.py" in p and "python" in p.split()[1]}
    for g in idle:
        if g not in live and not os.path.exists(f"{Q}/STOP{g}"):
            for r in glob.glob(f"{Q}/*.run{g}"):                       # its job died with it unless the process is still there
                n = os.path.basename(r)[:-len(f".run{g}")]
                if not any(open(r).read().split()[1] in p and f"--model {open(r).read().split()[0]}" in p for p in ps): os.rename(r, f"{Q}/{n}.job"); say("REQUEUED", n)
            subprocess.Popen([os.environ["LF_PY_KVP"], here + "/lf_v16_q.py", g], stdout=open(f"{R}/log/worker{g}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); say("RESTARTED worker", g)
    for j in glob.glob(Q + "/fail/*.job"):
        n = os.path.basename(j)
        if n not in tried: tried.add(n); lg = f"{R}/log/{n[:-4]}.log"; os.path.exists(lg) and os.replace(lg, lg[:-4] + ".failed1.txt"); os.rename(j, f"{Q}/{n}"); say("RETRY", n)
    now = time.time(); dt, last = now - last, now
    for x in subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines():
        g, m, u = x.replace(" ", "").split(","); e = int(m) < 500; idle[g] += dt * e; empty[g] = empty[g] + dt if e else 0; zero[g] = zero[g] + dt if not e and int(u) == 0 else 0
        if empty[g] >= 90 and empty[g] - dt < 90: say("IDLE GPU", g, "queue", len(glob.glob(Q + "/*.job")))
        if zero[g] >= 600 and zero[g] - dt < 600: say("NOT COMPUTING for 10 min: GPU", g)
    json.dump(dict(idle_s={g: round(v) for g, v in idle.items()}, empty_now_s={g: round(v) for g, v in empty.items()}, waiting=len(glob.glob(Q + "/*.job")), t=now), open(f"{R}/log/guard.json", "w")); time.sleep(20)
