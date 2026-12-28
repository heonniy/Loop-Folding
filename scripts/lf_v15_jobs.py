"""job files of the main evaluation from configs/lf_v15/frozen.json, longest first inside each priority. Priorities: c0 baselines only (configs/lf_v15/baseline.json, allowed before the candidates are frozen); c1 B1 whole sets; c2 PPL and fixed length (5 processes); c3 B 8 whole sets; c4 other batch sizes; c5 four more repeats of a 60-item stratified sample at B1.
frozen.json: {"arms": {model: [names]}, "tasks": [...]}. A set is cut into fixed shards (same shards for every arm); the shards of one item set are spread over jobs so that all arms of a shard run on one GPU, one after the other.
python scripts/lf_v15_jobs.py --what c1 [--write]"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--what", default="c1"); ap.add_argument("--write", action="store_true"); ap.add_argument("--cfg", default="frozen.json"); ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory"); ap.add_argument("--tasks", default=""); a = ap.parse_args()
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); Z = json.load(open(R + "/configs/lf_v15/" + a.cfg)); Q = os.environ["LF_RAW"] + "/lf_v15/queue"; T = a.tasks.split(",") if a.tasks else Z["tasks"]
PY = lambda m: "$LF_PY_LF" if m == "dory" else "$LF_PY_KVP"  # noqa: E731
SH = dict(ouro14t=dict(math500=4, gpqa=2, humaneval=1), ouro26t=dict(math500=8, gpqa=4, humaneval=2), dory=dict(math500=8, gpqa=4, humaneval=3), huginn=dict(math500=3, gpqa=1, humaneval=1)); jobs = []
MB = dict(ouro14t=16, ouro26t=8, dory=16, huginn=8)                                                                 # largest batch whose K/V banks fit one GPU at the full context
for m in a.models.split(","):
    A = Z["arms"][m]; g = f"{PY(m)} lf_v15_gen.py --model {m} --role test --tag test"
    if a.what in ("c0", "c1"):
        for t in T:
            for s in range(SH[m][t]): r = A[s % len(A):] + A[:s % len(A)]; jobs.append((f"{a.what}_{s}_{m}_{t}", f"{g} --task {t} --arm {','.join(r)} --B 1 --shard {s}/{SH[m][t]}"))
    if a.what == "c2":
        jobs.append((f"c2_a_{m}_ppl", f"{PY(m)} lf_v15_ppl.py --model {m} --arms {','.join(A + Z.get('ppl_extra', {}).get(m, []))} --B {32 if m == 'huginn' else 64} --tag test"))
        for r in range(5): jobs.append((f"c2_b{r}_{m}_fix", f"{PY(m)} lf_v15_fixed.py --model {m} --arms {','.join(A + Z.get('fix_extra', {}).get(m, []))} --rep {r} --tag fix"))
    if a.what in ("c3", "c4"):
        for B in ((8,) if a.what == "c3" else (16, 4, 2)):
            if B > MB[m]: continue
            for t in T: jobs.append((f"{a.what}_{m}_{t}_B{B}", f"{g} --task {t} --arm {','.join(A)} --B {B}"))
    if a.what == "c5":
        for r in range(1, 5):
            for t in T: k = r % len(A); jobs.append((f"c5_{r}_{m}_{t}", f"{g} --task {t} --arm {','.join(A[k:] + A[:k])} --B 1 --rep {r} --sample 60"))
for n, c in jobs:
    print(n, "|", c)
    if a.write and not any(os.path.exists(f"{Q}/{d}{n}.job") for d in ("", "done/")): open(f"{Q}/{n}.job", "w").write(c.replace("$LF_PY_LF", os.environ["LF_PY_LF"]).replace("$LF_PY_KVP", os.environ["LF_PY_KVP"]) + "\n")
print(len(jobs), "jobs")
