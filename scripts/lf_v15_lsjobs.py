"""LoopSpec jobs (Ouro only; official repository, pinned commit, its own engine; both published modes and its autoregressive baseline). First the fixed 60-item sample of every task, then the full sets of the baseline and mode 1:2.
$LF_LS_ENV is a shell file outside the repository that names the CUDA toolchain. python scripts/lf_v15_lsjobs.py [--write]"""
import os, sys
Q = f"{os.environ['LF_RAW']}/lf_v15/queue"; jobs = []; SH = dict(ouro14t=dict(math500=2, gpqa=1, humaneval=1), ouro26t=dict(math500=4, gpqa=2, humaneval=1)); T = ("math500", "gpqa", "humaneval")
C = lambda m, k, t, x: f". {os.environ.get('LF_LS_ENV', '$LF_LS_ENV')}; {os.environ['LF_PY_KVP']} lf_v15_loopspec.py --model {m} --mode {k} --task {t} --role test --tag test {x}"  # noqa: E731
for m in SH:
    ks = ("base", "1", "1:2"); jobs += [(f"c2z_a_{m}_ls{k.replace(':', '')}", C(m, k, ",".join(T), "--sample 60")) for k in ks]
    jobs += [(f"c5z_{t}_{s}_{m}_ls{k.replace(':', '')}", C(m, k, t, f"--shard {s}/{SH[m][t]}")) for t in T for s in range(SH[m][t]) for k in ("base", "1:2")]
for n, c in jobs:
    print(n)
    if "--write" in sys.argv and not any(os.path.exists(f"{Q}/{d}{n}.job") for d in ("", "done/")): open(f"{Q}/{n}.job", "w").write(c + "\n")
print(len(jobs), "jobs")
