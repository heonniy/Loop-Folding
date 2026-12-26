"""lf_v12 frozen test -> verdicts. python scripts/lf_v12_verdict.py      (committed before the test split was opened)
primary    per model: S - R11 and S - I. Panel p = two-sided paired document bootstrap (10,000), claim p = the larger panel p, both panels must point the same way; Holm over the 6 claims.
           'pass' = both 95% CI upper bounds < 0 AND Holm-adjusted p < .05. The primary candidate S was fixed on validation; another arm doing better does not replace it.
secondary  (own Holm family) the pair that adds one prediction (p2 on Ouro, later windows on Huginn) under the S correction and under V11's; its interaction with H; delayed bank 3 against 4 lanes and against the computed-and-dropped fifth lane.
everything else is descriptive. A CI that covers 0 is not evidence of equality."""
import json
import numpy as np
from lf_v12_agg import load, boot, star, RESIZED
W = json.load(open("configs/lf_v12/waves/test.json")); MAP = W["map"]; NB = 10000; out, F1, F2 = {}, [], []; _I = {}


def bs(d, den):
    """token-weighted mean difference: value, CI, two-sided p"""
    n = len(d); _I.setdefault(n, np.random.default_rng(0).integers(0, n, (NB, n))); v = d[_I[n]].sum(1) / den[_I[n]].sum(1); lo, hi = np.percentile(v, [2.5, 97.5]); p = min(1., 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (NB + 1)); return [float(d.sum() / den.sum()), float(lo), float(hi), float(p)]


def holm(L):
    o = sorted(L, key=lambda r: r["p"]); k, c = len(o), 0.
    for i, r in enumerate(o): c = max(c, min(1., (k - i) * r["p"])); r["holm"] = c
    return L


for m, M in MAP.items():
    X = {p: load(["test", "test2"], m, p) for p in ("nat", "sol")}; S, I, C, F = (M[k] for k in "SICF"); n1 = [n for n in W["models"][m]] + ["base"]; R = {}
    for p, L in X.items():
        us = sorted(L["R11"]); assert len(us) == W["n_docs"] and all(set(L[n]) == set(us) for n in n1), (m, p, {n: len(L[n]) for n in n1 if n in L}); u2 = sorted(L["off"]); assert len(u2) == 256 and set(u2) <= set(us) and all(set(o) == set(u2) for n, o in L.items() if n not in n1)
        for n, o in L.items():
            u = us if n in n1 else u2; q = np.stack([o[x] for x in u]); t = np.array([o[x][0] for x in u]); R.setdefault(n, {})[p] = dict(docs=len(u), tokens=int(t.sum()), ppl=float(np.exp(q[:, 1].sum() / t.sum())), full=float(np.exp(q[:, 2].sum() / t.sum())), ratio=boot(q[:, 1] - q[:, 2], t, np.exp), kl=float(q[:, 3].sum() / t.sum()), fallback=float(q[:, 4].sum() / t.sum()))

    def con(*w):
        """signed sum of arms on the documents they share: con('S', '-R') = S - R"""
        r = {}
        for p, L in X.items():
            ar = [(-1. if a[0] == "-" else 1., a.lstrip("-")) for a in w]; u = sorted(set.intersection(*(set(L[a]) for _, a in ar))); den = np.array([L[ar[0][1]][x][0] for x in u]); r[p] = bs(sum(s * np.array([L[a][x][1] for x in u]) for s, a in ar), den) + [len(u)]
        return r

    def claim(name, fam, *w):
        r = con(*w); same = np.sign(r["nat"][0]) == np.sign(r["sol"][0]); q = dict(model=m, claim=name, **r, p=max(r["nat"][3], r["sol"][3]) if same else 1., same_sign=bool(same), ci_below_0=all(r[p][2] < 0 for p in r)); fam.append(q); return q
    claim("SHARED - V11 R", F1, S, "-R11"); claim("SHARED - IND", F1, S, "-" + I); one = "p2" if m != "huginn" else "later windows"; a, b = M["lone_S"], M["lone_V"]
    c0 = "c010" if m != "huginn" else "c100"; claim(f"{one} | SHARED H", F2, S, "-" + a); claim(f"{one} | V11 H", F2, "N", "-" + b); claim(f"{one} x H (V11 H)", F2, "N", "-" + b, "-N_P", c0); claim(f"{one} x H (SHARED)", F2, S, "-" + a, "-N_P", c0)
    if m != "huginn": [claim(f"delayed KV on {t}: {v}", F2, k + "_dxk", "-" + x) for t, k in (("V11 R", "R11"), ("V11 E", "E11"), ("SHARED", "S")) for v, x in (("- 4 lanes", {"S": S}.get(k, k)), ("- fifth lane dropped", k + "_dx0"))]
    D = {"S - base (B)": (S, "-base"), "R11 - base": ("R11", "-base"), "I - R11": (I, "-R11"), "C - R11": (C, "-R11"), "N - R11": ("N", "-R11"), "S - N": (S, "-N"), "I - N": (I, "-N"), "C - N": (C, "-N"), "N - N_P (V11 H)": ("N", "-N_P"), "S - E11": (S, "-E11"), "S - seq": (S, "-seq"), "H12 - R11": ("H12", "-R11"), "onU - onP": ("onU", "-onP"), "S - onP": (S, "-onP"), "S - off": (S, "-off"), **{f"S - {n}": (S, "-" + n) for n in ("p03", "p013", "mix8", "mix13", "mix20", "mix32") if n in X["nat"]}, **{f"11{h} - {c}": (x, "-" + c) for h, x in (("0", "N_P"), ("V", "N"), ("S", S)) for c in (f"c{i}{h}" for i in ("00", "01", "10"))}}
    out[m] = dict(map=M, arms=R, contrasts={k: con(*v) for k, v in D.items()})
for f in (F1, F2): holm(f)
for q in F1: q["pass"] = bool(q["ci_below_0"] and q["holm"] < .05)
json.dump(dict(primary=F1, secondary=F2, models=out), open("analysis/lf_v12/test.json", "w"), indent=1)
for t, f in (("PRIMARY", F1), ("SECONDARY", F2)):
    print("\n## " + t); [print(f"{q['model']:8s} {q['claim']:46s} nat {star(q['nat'])} sol {star(q['sol'])} n {q['nat'][4]} p {q['p']:.4f} holm {q['holm']:.4f} " + ("PASS" if q.get("pass") else "")) for q in f]
for m, o in out.items():
    print("\n##", m, o["map"]); [print(f"  {n:12s} " + " | ".join(f"{p} n{r[p]['docs']} PPL {r[p]['ppl']:.4f} Full {r[p]['full']:.4f} x{r[p]['ratio'][0]:.4f}[{r[p]['ratio'][1]:.4f},{r[p]['ratio'][2]:.4f}] KL {r[p]['kl']:.4f}" for p in r)) for n, r in o["arms"].items()]; [print(f"  [{k:18s}] nat {star(v['nat'])} sol {star(v['sol'])} n {v['nat'][4]}") for k, v in o["contrasts"].items()]
print("\ndocuments batched with other documents in test2 (kept: test; [batch size test, test2, |dNLL| per token]):", {" ".join(k): {u: [*map(int, x[:2]), round(float(x[2]), 5)] for u, x in v.items()} for k, v in RESIZED.items()})
