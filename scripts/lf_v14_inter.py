"""2x2 of the delivery paths: L(z,z) - L(z,y) - L(y,z) + L(y,y), first letter = value read by H, second = value the future K/V is rebuilt from.   python scripts/lf_v14_inter.py <wave>
arms K2 = (z,z), K1 = (z,y), yz = (y,z), yy = (y,y); paired document bootstrap."""
import json, os, sys
import numpy as np
W = sys.argv[1]; sys.argv = sys.argv[:1] + [W]
from lf_v14_agg import boot, load, star  # noqa: E402
out = {}
for m in ("ouro14t", "ouro26t"):
    for p in ("nat", "sol"):
        L = load([W], m, p); us = sorted(set.intersection(*(set(L[n]) for n in ("K2", "K1", "yz", "yy")))); q = {n: np.stack([L[n][u] for u in us]) for n in ("K2", "K1", "yz", "yy")}; den = q["K2"][:, 0]; c = lambda s: boot(sum(k * q[n][:, 1] for n, k in s.items()), den)  # noqa
        r = dict(docs=len(us), H_at_y=c(dict(K1=1, yy=-1)), H_at_z=c(dict(K2=1, yz=-1)), K_at_y=c(dict(yz=1, yy=-1)), K_at_z=c(dict(K2=1, K1=-1)), interaction=c(dict(K2=1, K1=-1, yz=-1, yy=1))); out[f"{m}|{p}"] = r
        print(m, p, len(us), "  ".join(f"{k} {star(v)}" for k, v in r.items() if k != "docs"))
json.dump(out, open(f"analysis/lf_v14/inter_{W}.json", "w"), indent=1)
