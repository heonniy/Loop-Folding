"""lf_v14 frozen test -> verdict. python scripts/lf_v14_verdict.py      (committed before the test split is opened)
primary   per model: S - B13 on the same documents, S = the arm frozen on validation, B13 = the lf_v13 choice. PPL = exp(sum of NLL / number of tokens). 95% CI: paired bootstrap over families (10,000). p: two-sided
          sign-flip randomisation over families (100,000) of the token-weighted mean difference; claim p = the larger of the two panels; Holm over the three models.
          'pass' = both CI upper bounds < 0 AND Holm-adjusted p < .05. Nothing is re-selected on test. Every other row is descriptive (its own CI, no claim).
secondary Ouro only, fixed chained correctors of S1: K2 - K1 and the interaction K2 - K1 - yz + yy, per panel: 2 models x 2 contrasts x 2 panels = 8 tests, their own Holm correction.
R         r_pick against the same P/H/K applied everywhere: quality part of the saving target = 95% CI upper bound < +.001 in both panels; the time part (>= 5% lower p50 at B1 and B8, ctx 2048) is read by lf_v14_lat.py.
          A difference that is not significant is not called equal."""
import json, sys
import numpy as np
sys.argv = sys.argv[:1] + ["test"]
from lf_v14_agg import boot, load, star, RESIZED  # noqa: E402
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; W = json.load(open("configs/lf_v14/waves/test.json")); U = json.load(open("configs/lf_v14/splits/docs.json")); PR, out = [], {}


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
        us = sorted(L["B13"]); assert len(us) == W["n_docs"] and set(L[S]) == set(us), (m, p, len(us), len(L[S])); G = {n: group(np.stack([o[u] for u in us]), us) for n, o in L.items() if set(o) == set(us)}; den = G["B13"][:, 0]
        for n, q in G.items():
            d = q[:, 1] - G["B13"][:, 1]; f = q[:, 1] - q[:, 2]; R.setdefault(n, {})[p] = dict(families=len(q), docs=len(us), tokens=int(den.sum()), ppl=float(np.exp(q[:, 1].sum() / den.sum())), full=float(np.exp(q[:, 2].sum() / den.sum())), vsB=boot(d, den), ratio=boot(f, den, np.exp), kl=float(q[:, 3].sum() / den.sum()), kl_vsB=boot(q[:, 3] - G["B13"][:, 3], den), worst=np.sort(d / den)[::-1][:3].round(4).tolist(), worse=float((d > 0).mean()))
            if len(q[0]) > 6: R[n][p]["top1"] = float(q[:, 6].sum() / den.sum())
        ps[p] = flip(G[S][:, 1] - G["B13"][:, 1])
    PR.append(dict(model=m, arm=S, nat=R[S]["nat"]["vsB"], sol=R[S]["sol"]["vsB"], p_nat=ps["nat"], p_sol=ps["sol"], p=max(ps.values()))); out[m] = dict(pick=S, arms=R)
o, c = sorted(PR, key=lambda r: r["p"]), 0.
for i, r in enumerate(o): c = max(c, min(1., (len(o) - i) * r["p"])); r["holm"] = c
for r in PR: r["pass"] = bool(r["nat"][2] < 0 and r["sol"][2] < 0 and r["holm"] < .05); print(f"{r['model']:8s} {r['arm']:14s} nat {star(r['nat'])} sol {star(r['sol'])} p {r['p_nat']:.5f} {r['p_sol']:.5f} holm {r['holm']:.5f} {'PASS' if r['pass'] else 'not shown'}")
SEC, RQ = [], {}
for m, C in Z.items():
    for p in ("nat", "sol"):
        L = load(["test"], m, p); us = sorted(L["B13"]); g = {n: group(np.stack([L[n][u] for u in us]), us) for n in ("K1", "K2", "yy", "yz", C["r_pick"], C["r_partner"]) if n and n in L}
        if m != "huginn":
            den = g["K1"][:, 0]
            for c_, w_ in (("K2-K1", dict(K2=1, K1=-1)), ("interaction", dict(K2=1, K1=-1, yz=-1, yy=1))): d = sum(k * g[n][:, 1] for n, k in w_.items()); SEC.append(dict(model=m, panel=p, contrast=c_, d=boot(d, den), p=flip(d)))
        if C["r_pick"]: d = g[C["r_pick"]][:, 1] - g[C["r_partner"]][:, 1]; RQ.setdefault(m, dict(arm=C["r_pick"], partner=C["r_partner"]))[p] = boot(d, g[C["r_partner"]][:, 0])
o, c = sorted(SEC, key=lambda r: r["p"]), 0.
for i, r in enumerate(o): c = max(c, min(1., (len(o) - i) * r["p"])); r["holm"] = c
for r in SEC: print(f"secondary {r['model']:8s} {r['panel']} {r['contrast']:12s} {star(r['d'])} p {r['p']:.5f} holm {r['holm']:.5f}")
for m, r in RQ.items(): r["quality_ok"] = bool(max(r["nat"][2], r["sol"][2]) < 1e-3); print("R", m, r["arm"], "vs", r["partner"], star(r["nat"]), star(r["sol"]), "quality part met" if r["quality_ok"] else "quality part NOT met")
C2 = {}      # controls: first 256 documents (test2), each row paired with N and with the pick on exactly those documents; descriptive
for m, C in Z.items():
    for p in ("nat", "sol"):
        A, B = load(["test"], m, p), load(["test2"], m, p); K = [n for n in B if n not in A]
        if not K: continue
        us = sorted(set.intersection(*(set(B[n]) for n in K))); g = lambda o: group(np.stack([o[u] for u in us]), us); B_, S_ = g(A["B13"]), g(A[C["pick"]]); den = B_[:, 0]  # noqa
        for n in K + [C["pick"]]:
            q = S_ if n == C["pick"] else g(B[n]); C2.setdefault(m, {}).setdefault(n, {})[p] = dict(docs=len(us), vsB=boot(q[:, 1] - B_[:, 1], den), vsPick=boot(q[:, 1] - S_[:, 1], den), ratio=boot(q[:, 1] - q[:, 2], den, np.exp), kl_vsB=boot(q[:, 3] - B_[:, 3], den), kl=float(q[:, 3].sum() / den.sum()))
json.dump(dict(primary=PR, secondary=SEC, r=RQ, models=out, controls=C2), open("analysis/lf_v14/test.json", "w"), indent=1)
for m, q in out.items():
    print("\n##", m); [print(f"  {n:14s} " + " | ".join(f"{p} n{r[p]['docs']} PPL {r[p]['ppl']:.4f} Full {r[p]['full']:.4f} x{r[p]['ratio'][0]:.4f} vsB {star(r[p]['vsB'])} KL {r[p]['kl']:.4f}" for p in r)) for n, r in sorted(q["arms"].items(), key=lambda t: t[1]["nat"]["ppl"] if "nat" in t[1] else 9e9)]
print("\nrequests batched with others:", len(RESIZED))
for m, q in C2.items():
    print("\n## controls", m); [print(f"  {n:10s} " + " | ".join(f"{p} n{r[p]['docs']} vsB {star(r[p]['vsB'])} vsPick {star(r[p]['vsPick'])} KL {r[p]['kl']:.4f}" for p in r)) for n, r in q.items()]
