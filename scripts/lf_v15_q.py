"""queue worker of lf_v15: one process per GPU, takes the first *.job of $LF_RAW/lf_v15/queue in name order (a job = one shell line), one retry, log per job.
start: lf_v15_q.py <gpu>;  stop after the current job: touch queue/STOP<gpu>.  A GPU that someone else uses is left alone."""
import glob, os, subprocess, sys, time
g = sys.argv[1]; Q = os.path.expanduser(os.environ["LF_RAW"]) + "/lf_v15/queue"; os.makedirs(Q + "/done", exist_ok=True); os.makedirs(Q + "/fail", exist_ok=True); os.makedirs(Q + "/log", exist_ok=True); S = os.path.dirname(os.path.abspath(__file__))
say = lambda *t: print(time.strftime("%m-%d %H:%M:%S"), g, *t, flush=True)
mem = lambda: int(subprocess.run(["nvidia-smi", "-i", g, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip() or 9 ** 9)
while not os.path.exists(f"{Q}/STOP{g}"):
    for f in sorted(glob.glob(f"{Q}/*.job")):
        n = os.path.basename(f)[:-4]; r = f"{Q}/{n}.run{g}"
        if "@" in n and g not in n.split("@")[1]: continue            # name@012 = only these GPUs
        if mem() > 1500: say("GPU in use by another process, waiting"); time.sleep(30); break
        try: os.rename(f, r)
        except FileNotFoundError: continue
        t = time.time(); say("start", n); rc = 1
        for k in range(2):
            rc = subprocess.run(["bash", "-c", "cd " + S + " && " + open(r).read()], env=dict(os.environ, CUDA_VISIBLE_DEVICES=g), stdout=open(f"{Q}/log/{n}.log", "a"), stderr=subprocess.STDOUT).returncode
            if rc == 0: break
            say("FAILED", n, "rc", rc, "try", k); time.sleep(5)
        os.rename(r, f"{Q}/{'done' if rc == 0 else 'fail'}/{n}.job"); say("end", n, "rc", rc, round(time.time() - t), "s"); break
    else: time.sleep(5)
say("stopped")
