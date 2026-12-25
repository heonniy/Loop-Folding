"""lf_v12 job lists. python scripts/lf_v12_jobs.py <wave>  reads configs/lf_v12/waves/<wave>.json -> configs/lf_v12/<wave>.jobs
wave file: {"role", "n_docs" (per panel), "models": {model: {arm name: body}}, optional "chunk", "shard", "bd" (per model), "N", "P", "panels", "split"}.
'base' (= B, lf_v9 primary) runs in the first chunk only: results are joined per document and the gate checks that a request does not depend on its batch. Few arms per process and large
batches: the arms of one process run one after the other, so every extra arm only holds memory."""
import json, os, sys
w = sys.argv[1]; c = json.load(open(f"configs/lf_v12/waves/{w}.json")); PY = os.environ.get("LF_PY_KVP", "python"); F = json.load(open("configs/lf_v10/freeze.json"))["models"]; out = []
CH, SH, BD, GB = dict(ouro14t=6, ouro26t=4, huginn=3), dict(ouro14t=32, ouro26t=24, huginn=16), dict(ouro14t=16, ouro26t=12, huginn=8), dict(ouro14t=.47, ouro26t=1.0, huginn=1.9)
g = lambda k, m, d: (c[k].get(m, d) if isinstance(c.get(k), dict) else c.get(k, d))  # noqa
for m, A in c["models"].items():
    A = A.get("arms", A)
    X = [("base", F[m]["arms"]["base"])] + [(k, v) for k, v in A.items() if k != "base"]; n, sh, bd = g("chunk", m, CH[m]), g("shard", m, SH[m]), g("bd", m, BD[m])
    for p in c.get("panels", ["nat", "sol"]):
        for i in range(0, len(X), n):
            for s in range(0, c["n_docs"], sh):
                arms = ";".join(f"{k}_own={v}" for k, v in X[i:i + n]); assert "'" not in arms; long = (c.get("P", 256) + c.get("N", 256)) / 512
                out.append(dict(mem=round(8 + bd * (len(X[i:i + n]) + 1) * GB[m] * long), name=f"{w}_{m}_{p}_{i // n}_{s}", cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} {c.get('env', '')}{PY} scripts/{c.get('script', 'lf_v12_roll.py')} --model {m} --panel {p} --role {c['role']} --exp {w} --tag k{i // n} --n_docs {min(sh, c['n_docs'] - s)} --skip_docs {s} --bd {bd} --N {c.get('N', 256)} --P {c.get('P', 256)} --split {c.get('split', 'lf_v12')} --arms '{arms}'"))
open(f"configs/lf_v12/{w}.jobs", "w").write("\n".join(map(json.dumps, out)) + "\n"); print(w, len(out), "jobs, GB", sorted({j["mem"] for j in out}))
