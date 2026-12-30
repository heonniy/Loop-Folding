"""V16 queue: one worker per GPU, jobs = $LF_RAW/lf_v16/queue/<name>.job holding '<model> <script> <args>'; taken in name order.  python lf_v16_q.py <gpu>   stop after the current job: touch queue/STOP<gpu>.
A GPU with somebody else's process is left alone."""
import glob, os, shlex, subprocess, sys, time
g = sys.argv[1]; R = os.environ["LF_RAW"] + "/lf_v16"; Q = R + "/queue"; here = os.path.dirname(os.path.abspath(__file__)); [os.makedirs(f"{Q}/{d}", exist_ok=True) for d in ("done", "fail")]
while not os.path.exists(f"{Q}/STOP{g}"):
    if subprocess.run(["nvidia-smi", "-i", g, "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(): time.sleep(5); continue
    for j in sorted(glob.glob(Q + "/*.job")):
        n = os.path.basename(j)[:-4]; r = f"{Q}/{n}.run{g}"
        try: os.rename(j, r)
        except OSError: continue
        c = shlex.split(open(r).read()); py = os.environ["LF_PY_LF" if c[0] == "dory" else "LF_PY_KVP"]; e = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(f"{R}/log/{n}.log", "w") as L: k = subprocess.run([py, f"{here}/{c[1]}", "--model", c[0], *c[2:]], stdout=L, stderr=subprocess.STDOUT, env=e, cwd=here).returncode
        ok = k == 0 and "ALLDONE" in open(f"{R}/log/{n}.log").read()[-400:]; os.rename(r, f"{Q}/{'done' if ok else 'fail'}/{n}.job"); break
    else: time.sleep(4)
