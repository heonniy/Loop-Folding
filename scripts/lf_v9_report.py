"""Tables for RESULTS_LF_V9.md from the frozen test: decisions, per-axis paired on/off, quality + latency. -> analysis/lf_v9/report.{json,txt}"""
import glob, json, os
import numpy as np
from lf_v9_agg import boot, col, load
from lf_v9_jobs import M
F = json.load(open("configs/lf_v9/freeze.json"))["models"]; J = json.load(open("analysis/lf_v9/join_test.json")); PP = json.load(open("analysis/lf_v9/extra.json")); out, T = {}, []
f = lambda q: f"{q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}]{'*' if q[1] * q[2] > 0 else ''}"  # noqa
for m in M:
    X, D = {}, {}
    for p in ("nat", "sol"):
        L = load(["test"], m, p, "test"); us = sorted(set.intersection(*(set(o) for o in L.values()))); assert len(us) == 96 and all(len(o) == 96 for o in L.values()), (m, p, len(us))
        X[p] = {n: col(o, us, "dnll") for n, o in L.items()}; D[p] = col(L["base_own"], us, "n"); T.append(f"\n## {m} {p} docs 96 tokens {int(D[p].sum())} bad {sum(float(col(o, us, 'bad').sum()) for o in L.values())}")
        for n, o in L.items():
            r = J[f"{m}/{p}"][n]; T.append(f"{n[:-4]:8s} PPL {PP[f'ppl/test/{m}/{p}'][n]:.3f} x{r['ppl'][0]:.4f} KL {col(o, us, 'kl').sum() / D[p].sum():.4f} use {np.nansum(col(o, us, 'use')) / D[p].sum():.2f}")
    d = lambda a, b: {p: boot(X[p][a] - X[p][b], D[p]) for p in X}  # noqa
    pr, v8 = F[m]["primary"], F[m]["v8"]; C = {f"D1 {pr}-{v8}": d(pr, v8)}
    for k in ("B1/ctx512", "B1/ctx2048", "B8/ctx512", "B8/ctx2048"):
        q = J[f"{m}/nat"][pr]["matched"].get(k)
        if q: C[f"D2 {k} {pr}-{q}"] = d(pr, q)
    for r in ("base_own", "plain_own", "p03_own", "p013_own", "mix8_own", "mix12_own", "mix13_own", "seq_own"):
        if r in X["nat"] and r != v8: C[f"ref {pr}-{r}"] = d(pr, r)
    for s in F[m]["singles"]: C[f"single {s}-base"] = d(s, "base_own")
    for r in F[m]["ablations"]: C[f"axis on/off {pr}-{r}"] = d(pr, r)
    s = F[m]["lowest_mean_without_tie_rule"]
    if s != pr: C[f"descr {s}-{v8}"] = d(s, v8); C[f"descr {s}-{pr}"] = d(s, pr)
    if "wprobe_own" in X["nat"]: C["paid wprobe-w5"] = d("wprobe_own", "w5_own"); C["paid w5-base"] = d("w5_own", "base_own"); C[f"paid wprobe-{pr}"] = d("wprobe_own", pr); C[f"paid wprobe-{v8}"] = d("wprobe_own", v8)
    if "qK_own" in X["nat"]: C[f"paid qK-{v8}"] = d("qK_own", v8)
    C[f"ref {v8}-base"] = d(v8, "base_own"); out[m] = C; T.append(f"\n# {m} primary {pr}"); T += [f"{k:34s} {f(v['nat'])} / {f(v['sol'])}" for k, v in C.items()]
    T.append("latency p50/p95 ms (range of 3 p50), tok/s, peak GB")
    for n in F[m]["arms"]:
        b = J[f"{m}/nat"][n]["bench"]; s = J[f"{m}/nat"]["seq_own"]["bench"]
        T.append(f"{n[:-4]:8s} " + " | ".join(f"{k} {v['p50']:.2f}/{v['p95']:.2f} ({v['lo']:.2f}-{v['hi']:.2f}, n{v['runs']}) x{s[k]['p50'] / v['p50']:.2f} {int(k[1]) / v['p50'] * 1e3:.0f}t/s {v['peak'] / 1e9:.1f}G" for k, v in b.items()))
json.dump(out, open("analysis/lf_v9/report.json", "w"), indent=1); open("analysis/lf_v9/report.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
# hypothetical straight line between path03 and path013 at the primary's own measured time (NOT an experiment: a token-wise mixture was never run)
R = {}
for m in ("ouro14t", "ouro26t"):
    pr = F[m]["primary"]; X, D = {}, {}
    for p in ("nat", "sol"):
        L = load(["test"], m, p, "test"); us = sorted(L["base_own"]); X[p] = {n: col(o, us, "dnll") for n, o in L.items()}; D[p] = col(L["base_own"], us, "n")
    for k in ("B1/ctx512", "B1/ctx2048", "B8/ctx512", "B8/ctx2048"):
        t = {n: J[f"{m}/nat"][n]["ms"][k] for n in ("p03_own", "p013_own", pr)}; w = (t[pr] - t["p03_own"]) / (t["p013_own"] - t["p03_own"])
        R[f"{m} {k}"] = dict(share_path013=w, **{p: boot(X[p][pr] - (1 - w) * X[p]["p03_own"] - w * X[p]["p013_own"], D[p]) for p in X}); q = R[f"{m} {k}"]; print(f"line {m} {k} share {w:.2f} primary - line: {f(q['nat'])} / {f(q['sol'])}")
out["line_path03_path013"] = R; json.dump(out, open("analysis/lf_v9/report.json", "w"), indent=1); open("analysis/lf_v9/report.txt", "a").write("\n# primary minus the straight line path03-path013 at equal time (hypothetical)\n" + "\n".join(f"{k} share {q['share_path013']:.2f} {f(q['nat'])} / {f(q['sol'])}" for k, q in R.items()) + "\n")
