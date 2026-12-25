"""long-prefix tables -> analysis/lf_v10/ctx.txt. python scripts/lf_v10_ctx_agg.py
ctx512 / ctx1024: 48 nat dev documents; long512 / long2048: 12 composites. dNLL [95% CI], paired bootstrap over documents (5000), token weighted; ratio = PPL / full depth."""
import os

import numpy as np

import lf_v10_agg as G

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = []
for m in ("ouro14t", "ouro26t", "huginn"):
    for e, role in (("ctx512", "dev"), ("ctx1024", "dev"), ("long512", "long"), ("long2048", "long")):
        A = {k.replace("_own", ""): v for k, v in G.load([e], m, "nat", role).items()}
        U = sorted(A["base"]); assert all(sorted(v) == U for v in A.values()), (m, e)
        n = np.array([A["base"][u]["n"] for u in U]); D = {k: np.array([v[u]["dnll"] for u in U]) for k, v in A.items()}
        I = np.random.default_rng(0).integers(0, len(U), (5000, len(U)))

        def f(x):
            b = x[I].sum(1) / n[I].sum(1); lo, hi = np.percentile(b, [2.5, 97.5])
            return f"{x.sum() / n.sum():+.4f}{'*' if lo * hi > 0 else ' '}[{lo:+.4f},{hi:+.4f}]"
        T.append(f"## {m} {e}  docs {len(U)} tokens {int(n.sum())}")
        for k in D:
            c = "w0" if k == "wK" else "base"; c2 = "p013" if "p013" in D else "mix13"
            T.append(f"{k:6} PPL ratio {np.exp(D[k].sum() / n.sum()):.4f}  vs {c}: {f(D[k] - D[c]) if k != c else '-':34} vs {c2}: {f(D[k] - D[c2]) if k != c2 else '-'}")
open(f"{ROOT}/analysis/lf_v10/ctx.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
