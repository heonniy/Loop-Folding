"""fixed future query diagnostic (scripts/lf_v10_attn.py): document means -> analysis/lf_v10/attn.txt"""
import os
import numpy as np
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")); O = []
for m in ("ouro14t", "ouro26t", "huginn"):
    for p in ("nat", "sol"):
        F = [np.load(f, allow_pickle=False) for f in (f"{RAW}/lf_v10/attn/{m}/{p}/a{k:03d}.npz" for k in (0, 8))]        # the registered 16 documents (a040 = smoke run)
        if not F: continue
        u, v, x = (np.concatenate([f[k] for f in F]) for k in ("uid", "var", "val")); c = str(F[0]["cols"]).split() if F[0]["cols"].ndim == 0 else list(F[0]["cols"])
        ok = ~np.isnan(x[:, 0]); n0 = len(ok); u, v, x = u[ok], v[ok], x[ok]       # a point whose document ends inside the future window is dropped from every column
        O.append(f"\n## {m}/{p}  docs {len(set(u))}  points per variant {int((v == v[0]).sum())} (dropped, document too short: {(n0 - len(v)) // len(set(v))})   mean±SE over documents\n{'variant':8s}" + "".join(f"{k:>18s}" for k in c))
        for n in dict.fromkeys(v):
            D = np.array([x[(v == n) & (u == d)].mean(0) for d in dict.fromkeys(u)])
            O.append(f"{n:8s}" + "".join(f"{a:+11.4f}±{b:.4f}" for a, b in zip(D.mean(0), D.std(0, ddof=1) / len(D) ** .5)))
open("analysis/lf_v10/attn.txt", "w").write("\n".join(O) + "\n"); print("\n".join(O))
