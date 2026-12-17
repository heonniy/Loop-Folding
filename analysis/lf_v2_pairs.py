"""Paired document bootstrap between (schedule, arm) cells of one experiment that ran on the same documents.
python analysis/lf_v2_pairs.py --exp test2 --model huginn --pairs 'p8:lx/p8:last;p8:lx/w8k2:lx' [--out f.json]   ratio = KL(A) / KL(B)"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--B", type=int, default=4000)
ap.add_argument("--out", default="")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
O = {}
for e in a.exp.split(","):
    for f in sorted(glob.glob(f"{RAW}/{e}/{a.model}/*/*/b*.npz")):
        panel, tag = f.split("/")[-3:-1]
        cell = tag.split("_", 2)[2].rsplit("_", 1)[0]
        with np.load(f) as z:
            z = {k: z[k] for k in ("valid", "kl", "nll", "nat_nll", "uids", "arms")}
        for n, arm in enumerate(z["arms"]):
            for d, u in enumerate(z["uids"]):
                w = z["valid"][d].astype(bool)
                O.setdefault((cell, str(arm)), {})[(panel, str(u))] = [w.sum(), z["kl"][n, d][w].sum(), (z["nll"][n, d] - z["nat_nll"][d])[w].sum()]
res, rng = [], np.random.default_rng(0)
for p in a.pairs.split(";"):
    A, B = (tuple(x.split(":")) for x in p.split("/"))
    ks = sorted(set(O[A]) & set(O[B]))
    X, Y = (np.array([O[c][k] for k in ks], float) for c in (A, B))
    i = rng.integers(0, len(ks), (a.B, len(ks)))
    x, y, bx, by = X.sum(0), Y.sum(0), X[i].sum(1), Y[i].sum(1)
    q = lambda v: [float(t) for t in np.quantile(v, [.025, .975])]  # noqa: E731
    res.append({"model": a.model, "exp": a.exp, "A": ":".join(A), "B": ":".join(B), "docs": len(ks), "kl_A": x[1] / x[0], "kl_B": y[1] / y[0], "ratio": (x[1] / x[0]) / (y[1] / y[0]), "ratio_ci": q((bx[:, 1] / bx[:, 0]) / (by[:, 1] / by[:, 0])),
                "dppl_pct": 100 * (np.exp(x[2] / x[0]) - np.exp(y[2] / y[0])), "dppl_ci": q(100 * (np.exp(bx[:, 2] / bx[:, 0]) - np.exp(by[:, 2] / by[:, 0])))})
    r = res[-1]
    print(f"{a.model:8s} {p:28s} docs {r['docs']} KL {r['kl_A']:.2e} / {r['kl_B']:.2e} = x{r['ratio']:.3f} [{r['ratio_ci'][0]:.3f},{r['ratio_ci'][1]:.3f}]  dPPL {r['dppl_pct']:+.2f}%p [{r['dppl_ci'][0]:+.2f},{r['dppl_ci'][1]:+.2f}]")
if a.out:
    old = json.load(open(a.out)) if os.path.exists(a.out) else []
    key = lambda r: (r["exp"], r["model"], r["A"], r["B"])  # noqa: E731
    new = {key(r) for r in res}
    json.dump([r for r in old if key(r) not in new] + res, open(a.out, "w"), indent=1)
