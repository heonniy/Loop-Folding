"""python scripts/lf_v11_report.py power | test      (contrasts and families are read from configs/lf_v11/waves/test.json, committed before the test split is opened)
power: standard error of the token-weighted paired dNLL on validation, scaled to the test size -> two-sided 5% power for |dNLL| .001 and .002, and the smallest effect found with 80% power.
test : first table against Full, dNLL vs B, primary R - B (95% CI upper bound < 0 on both panels), secondary claims with Holm within the model (p of a claim = the larger of the two panels' two-sided bootstrap p)."""
import json, os, sys
import numpy as np
from math import erf
mode = sys.argv[1]; sys.argv = [sys.argv[0], "x"]
from lf_v11_agg import load  # noqa
C = json.load(open("configs/lf_v11/waves/test.json")); T, J = [], {}; Phi = lambda x: .5 * (1 + erf(x / 2 ** .5)); IX = {}  # noqa


def bs(num, den, n=10000):
    k = len(num); IX.setdefault(k, np.random.default_rng(0).integers(0, k, (n, k))); return num[IX[k]].sum(1) / den[IX[k]].sum(1)


for m, q in C["models"].items():
    X = {}
    for p in ("nat", "sol"):
        L = load(["val" if mode == "power" else "test"], m, p); us = sorted(L["base"]); need = 128 if mode == "power" else C["n_docs"]
        assert len(us) == need and all(set(o) == set(us) for n, o in L.items()), (m, p, {n: len(o) for n, o in L.items()}); X[p] = {n: np.stack([o[u] for u in us]) for n, o in L.items()}
    nm = {"R": q["roles"]["R"], "E": q["roles"]["E"]}; ar = lambda k: nm.get(k, k)  # noqa
    if mode == "power":
        T.append(f"\n## {m}"); J[m] = {}
        for x, y in q["contrasts"]:
            for p in X:
                a, b = X[p].get(ar(x)), X[p].get(ar(y))
                if a is None or b is None: continue
                se = bs(a[:, 1] - b[:, 1], b[:, 0]).std() * (128 / C["n_docs"]) ** .5; pw = lambda d: 1 - Phi(1.96 - d / se) + Phi(-1.96 - d / se)  # noqa
                J[m][f"{x}-{y}/{p}"] = dict(se=float(se), p001=pw(.001), p002=pw(.002), mde80=2.8 * float(se)); T.append(f"{x + ' - ' + y:18s} {p}  se {se:.5f}  power(.001) {pw(.001):.2f}  power(.002) {pw(.002):.2f}  80% at {2.8 * se:.4f}")
        continue
    den = {p: X[p]["base"][:, 0] for p in X}; f = lambda x, y, p: (lambda d, v: [float(d), *map(float, np.percentile(v, [2.5, 97.5])), float(min(1., 2 * max(min((v <= 0).mean(), (v >= 0).mean()), .5 / len(v))))])((X[p][x][:, 1] - X[p][y][:, 1]).sum() / den[p].sum(), bs(X[p][x][:, 1] - X[p][y][:, 1], den[p]))  # noqa
    T.append(f"\n## {m}  docs {({p: len(den[p]) for p in X})} tokens {({p: int(den[p].sum()) for p in X})}  Full PPL {({p: round(float(np.exp(X[p]['base'][:, 2].sum() / den[p].sum())), 4) for p in X})}   PPL | x Full | dNLL vs Full | dNLL vs B [95% CI] | KL"); J[m] = dict(arms={}, contrasts={}, roles=nm)
    for n in X["nat"]:
        r = {}
        for p in X:
            Q = X[p][n]; d = (Q[:, 1] - Q[:, 2]).sum() / den[p].sum(); fb = bs(Q[:, 1] - Q[:, 2], den[p]); r[p] = dict(ppl=float(np.exp(Q[:, 1].sum() / den[p].sum())), full=[float(d), *map(float, np.percentile(fb, [2.5, 97.5]))], vsB=f(n, "base", p) if n != "base" else [0, 0, 0, 1], kl=float(Q[:, 3].sum() / den[p].sum()), fallback=float(Q[:, 4].sum() / den[p].sum()))
        J[m]["arms"][n] = r; T.append(f"{n:12s}{'R' if n == nm['R'] else ' '}{'E' if n == nm['E'] else ' '} " + "  ||  ".join(f"{v['ppl']:.4f} | {np.exp(v['full'][0]):.4f} | {v['full'][0]:+.4f} [{v['full'][1]:+.4f},{v['full'][2]:+.4f}] | {v['vsB'][0]:+.4f} [{v['vsB'][1]:+.4f},{v['vsB'][2]:+.4f}] | {v['kl']:.4f}" for v in r.values()))
    for x, y in q["contrasts"]: J[m]["contrasts"][f"{x}-{y}"] = {p: f(ar(x), ar(y), p) for p in X}
    fam = [tuple(c) for c in q["holm"]]; ps = sorted((max(J[m]["contrasts"][f"{x}-{y}"][p][3] for p in X), f"{x}-{y}") for x, y in fam); go = True; H = {}
    for i, (pv, k) in enumerate(ps): go = go and pv <= .05 / (len(ps) - i); s = {np.sign(J[m]["contrasts"][k][p][0]) for p in X}; H[k] = dict(p=pv, threshold=.05 / (len(ps) - i), holds=bool(go and s == {-1.}), harmful=bool(go and s == {1.}))
    J[m]["holm"] = H; c = J[m]["contrasts"]["R-base"]; J[m]["primary"] = bool(all(c[p][2] < 0 for p in X)); T.append(f"PRIMARY R - B better on both panels: {J[m]['primary']}")
    for k, v in J[m]["contrasts"].items(): T.append(f"  {k:14s} " + " | ".join(f"{v[p][0]:+.4f} [{v[p][1]:+.4f},{v[p][2]:+.4f}] p {v[p][3]:.4f}" for p in v) + (f"   Holm p {H[k]['p']:.4f} thr {H[k]['threshold']:.4f} -> {'holds' if H[k]['holds'] else 'harmful' if H[k]['harmful'] else 'no'}" if k in H else ""))
json.dump(J, open(f"analysis/lf_v11/{mode if mode == 'power' else 'test_report'}.json", "w"), indent=1); open(f"analysis/lf_v11/{mode if mode == 'power' else 'test_report'}.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
