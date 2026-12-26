"""lf_v13 S6 K/V separation jobs. python scripts/lf_v13_forkjobs.py <one-wave> <model> <source wave json> <candidate arm> <docs per panel> [docs per job] [GB]  (base = N of the same wave; role ext)"""
import json, shlex, subprocess, sys
w, m, src, c, n, per, gb = (sys.argv[1:] + ["16", "60"])[:7] if len(sys.argv) < 7 else (sys.argv[1:] + ["60"])[:7]
A = json.load(open(f"configs/lf_v13/waves/{src}.json"))["models"][m]["arms"]; J = []
for p in ("nat", "sol"):
    for k in (1, 32):
        for s in range(0, int(n), int(per)): J.append(f"fk_{m}_{p}_m{k}_{s}|{gb}|scripts/lf_v13_fork.py --model {m} --panel {p} --role ext --tag {c}_s{s} --base {shlex.quote(A['N'])} --cand {shlex.quote(A[c])} --n_docs {per} --skip_docs {s} --m {k} --bd 4")
subprocess.run([sys.executable, "scripts/lf_v13_mkjobs.py", w, *J], check=True); print(len(J))
