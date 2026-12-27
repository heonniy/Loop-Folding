"""lf_v14 S6: main effects and interactions of P, H, K, R from the 2^4 table (wave s6).   python scripts/lf_v14_factor.py [wave] -> analysis/lf_v14/factor.{json,txt}
effect of X at the others off / averaged over the 8 settings of the others; XY = L11 - L10 - L01 + L00 averaged over the 4 settings of the other two (negative: more than the sum). Family bootstrap 10000."""
import json, sys
from itertools import combinations
import numpy as np
w = (sys.argv + ["s6"])[1]; sys.argv = sys.argv[:1] + [w]
from lf_v14_agg import boot, load, star  # noqa: E402
V = json.load(open(f"configs/lf_v14/waves/{w}.json")); out, T = {}, []; nm = lambda i: "B13" if i == 0 else f"x{i:04b}"  # noqa
for m in V["models"]:
    out[m] = {}
    for p in ("nat", "sol"):
        L = load([w], m, p); us = sorted(L["B13"]); assert len(us) == V["n_docs"] and all(set(L[nm(i)]) == set(us) for i in range(16)), (m, p)
        Q = np.stack([np.stack([L[nm(i)][u] for u in us]) for i in range(16)]); den, X = Q[0][:, 0], Q[:, :, 1]; bit = lambda i, k: (i >> (3 - k)) & 1; o = out[m].setdefault(p, {})  # noqa
        for k, n in enumerate("PHKR"):
            o[n] = dict(alone=boot(X[1 << (3 - k)] - X[0], den), averaged=boot(sum((1 if bit(i, k) else -1) * X[i] for i in range(16)) / 8, den), from_all=boot(X[15] - X[15 - (1 << (3 - k))], den))
        for (a, x), (b, y) in combinations(enumerate("PHKR"), 2): o[x + y] = dict(averaged=boot(sum((1 if bit(i, a) == bit(i, b) else -1) * X[i] for i in range(16)) / 4, den))
    T.append(f"\n## {m}: dNLL per token, nat | sol   (alone: only this element on; averaged: over the other elements; from_all: all four against all but this one)")
    for n in out[m]["nat"]: T.append(f"{n:3s} " + "   ".join(f"{k} " + " | ".join(star(out[m][p][n][k]) for p in ("nat", "sol")) for k in out[m]["nat"][n]))
open("analysis/lf_v14/factor.txt", "w").write("\n".join(T) + "\n"); json.dump(out, open("analysis/lf_v14/factor.json", "w"), indent=1); print("\n".join(T))
