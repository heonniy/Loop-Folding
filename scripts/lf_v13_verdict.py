"""lf_v13 frozen test -> verdict. python scripts/lf_v13_verdict.py      (committed before the test split is opened)
primary   per model: S - N on the same documents, S = the arm frozen on validation, N = V12 predictor + V11 corrector. PPL = exp(sum of NLL / number of tokens). 95% CI: paired bootstrap over families (10,000). p: two-sided
          sign-flip randomisation over families (100,000) of the token-weighted mean difference; claim p = the larger of the two panels; Holm over the three models.
          'pass' = both CI upper bounds < 0 AND Holm-adjusted p < .05. Nothing is re-selected on test. Every other row is descriptive (its own CI, no claim)."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1] + ["test"]
from lf_v13_agg import boot, load, star, RESIZED  # noqa: E402
Z = json.load(open("configs/lf_v13/freeze.json"))["models"]; W = json.load(open("configs/lf_v13/waves/test.json")); U = json.load(open("configs/lf_v13/splits/docs.json")); PR, out = [], {}


def fam(u): return U["meta"][u]["group"]  # noqa


def group(q, us):
    g = {}
    for x, u in zip(q, us): g[fam(u)] = g.get(fam(u), 0) + x
    return np.stack([g[k] for k in sorted(g)])


def flip(d, n=100000, bs=5000):
    """sign-flip p of |sum d|; the denominator (tokens) is the same under every flip"""
    r, t, c = np.random.default_rng(1), abs(d.sum()), 0
    for _ in range(n // bs): c += int((np.abs(r.choice([-1., 1.], (bs, len(d))) @ d) >= t - 1e-12).sum())
    return (c + 1) / (n + 1)


for m, C in Z.items():
    S = C["pick"]; X = {p: load(["test"], m, p) for p in ("nat", "sol")}; R = {}; ps = {}
    for p, L in X.items():
        us = sorted(L["N"]); assert len(us) == W["n_docs"] and set(L[S]) == set(us), (m, p, len(us), len(L[S])); G = {n: group(np.stack([o[u] for u in us]), us) for n, o in L.items() if set(o) == set(us)}; den = G["N"][:, 0]
        for n, q in G.items():
            d = q[:, 1] - G["N"][:, 1]; f = q[:, 1] - q[:, 2]; R.setdefault(n, {})[p] = dict(families=len(q), docs=len(us), tokens=int(den.sum()), ppl=float(np.exp(q[:, 1].sum() / den.sum())), full=float(np.exp(q[:, 2].sum() / den.sum())), vsN=boot(d, den), ratio=boot(f, den, np.exp), kl=float(q[:, 3].sum() / den.sum()), kl_vsN=boot(q[:, 3] - G["N"][:, 3], den), worst=np.sort(d / den)[::-1][:3].round(4).tolist(), worse=float((d > 0).mean()))
            if len(q[0]) > 6: R[n][p]["top1"] = float(q[:, 6].sum() / den.sum())
        ps[p] = flip(G[S][:, 1] - G["N"][:, 1])
    PR.append(dict(model=m, arm=S, nat=R[S]["nat"]["vsN"], sol=R[S]["sol"]["vsN"], p_nat=ps["nat"], p_sol=ps["sol"], p=max(ps.values()))); out[m] = dict(pick=S, arms=R)
o, c = sorted(PR, key=lambda r: r["p"]), 0.
for i, r in enumerate(o): c = max(c, min(1., (len(o) - i) * r["p"])); r["holm"] = c
for r in PR: r["pass"] = bool(r["nat"][2] < 0 and r["sol"][2] < 0 and r["holm"] < .05); print(f"{r['model']:8s} {r['arm']:14s} nat {star(r['nat'])} sol {star(r['sol'])} p {r['p_nat']:.5f} {r['p_sol']:.5f} holm {r['holm']:.5f} {'PASS' if r['pass'] else 'not shown'}")
json.dump(dict(primary=PR, models=out), open("analysis/lf_v13/test.json", "w"), indent=1)
for m, q in out.items():
    print("\n##", m); [print(f"  {n:14s} " + " | ".join(f"{p} n{r[p]['docs']} PPL {r[p]['ppl']:.4f} Full {r[p]['full']:.4f} x{r[p]['ratio'][0]:.4f} vsN {star(r[p]['vsN'])} KL {r[p]['kl']:.4f}" for p in r)) for n, r in sorted(q["arms"].items(), key=lambda t: t[1]["nat"]["ppl"] if "nat" in t[1] else 9e9)]
print("\nrequests batched with others:", len(RESIZED))
