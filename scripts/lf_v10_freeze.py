"""S3 -> frozen S4 config, before the test split is opened. python scripts/lf_v10_freeze.py      (rule written before validation was run)
Primary: among the base-width combinations x001..x111 (0 = the lf_v9 part), point estimate of paired dNLL vs B <= 0 on BOTH validation panels and < 0 on at
least one; lowest mean over panels. Ties (< .0005 from the lowest mean): lowest p50(B1) + p50(B8) (each the median over >= 5 shuffled processes) at ctx 2048, sums within 2% of the fastest are equal; then
smallest extra state, then lowest mean. A combination whose
string equals B is not eligible. No qualifying arm = 'no candidate passed'; the lowest mean is then kept as exploratory only.
Paid table: the same rule on w* (one extra lane, still two / eight calls), never eligible as primary. Nothing is re-selected on test."""
import glob, json, os
import numpy as np
from lf_v10_agg import boot, col, load
from lf_v10_jobs import M
V = json.load(open("configs/lf_v10/val.json"))["models"]; RAW = os.environ["LF_RAW"]; T = 5e-4; out = {}


def pickt(tie, t, mean):
    if len(tie) == 1: return tie[0]
    q = [n for n in tie if t[n][0] <= 1.02 * min(t[k][0] for k in tie)]; return min(q, key=lambda n: (t[n][1], mean[n]))


for m in M:
    A = V[m]["arms"]; X = {}; t = {}; D, st = {}, {}
    for g in sorted(glob.glob(f"{RAW}/lf_v10/bench/val_r*_{m}.json")):
        for r in json.load(open(g)):
            if r["ctx"] == 2048 and r["B"] in (1, 8) and "p50" in r: D.setdefault(r["item"], {}).setdefault(r["B"], []).append(r["p50"]); st[r["item"]] = max(st.get(r["item"], 0), r.get("state_bytes", 0))
    t = {n: (float(sum(np.median(x) for x in v.values())), st[n], min(map(len, v.values())) * (len(v) == 2)) for n, v in D.items()}     # median over independent processes
    for p in ("nat", "sol"):
        L = load(["val"], m, p, "validation"); us = sorted(set.intersection(*(set(o) for o in L.values()))); assert len(us) == 48 and all(len(o) == 48 for o in L.values()) and {n[:-4] for n in L} == set(A), (m, p, len(us))
        den = col(L["base_own"], us, "n"); D = {n[:-4]: col(o, us, "dnll") for n, o in L.items()}; X[p] = {n: boot(D[n] - D["base"], den) for n in D if n != "base"}
    mean = {n: (X["nat"][n][0] + X["sol"][n][0]) / 2 for n in X["nat"]}

    def rule(pool):
        ok = [n for n in pool if max(X[p][n][0] for p in X) <= 0 and min(X[p][n][0] for p in X) < 0]; c = ok or pool; lo = min(mean[n] for n in c); tie = [n for n in c if mean[n] < lo + T]
        assert len(tie) == 1 or all(t[n][2] >= 5 for n in tie), ("timing incomplete", tie)
        return dict(qualifying=ok, tie=tie, pick=pickt(tie, t, mean), lowest_mean=min(c, key=mean.get))
    b = rule([n for n in A if n[0] == "x" and A[n] != A["base"]]); w = rule([n for n in A if n[0] == "w" and not n.startswith("w0")]); pr = b["pick"]; bits = pr[1:]
    rem = ["x" + bits[:i] + "0" + bits[i + 1:] for i in range(3) if bits[i] == "1"]; rem = ["base" if r == "x000" else r for r in rem]
    drop = {n for n in A if n in ("aP", "aH", "aK") or (n[0] == "w" and n not in ("w0", w["pick"], "wK"))}; arms = {n: q for n, q in A.items() if n not in drop}
    timed = [n for n in arms if n[0] in "xwsmpv" or n in ("off", "base", "cPHK", "kPHK", "cP", "cH", "cK")]
    out[m] = dict(primary=pr if b["qualifying"] else None, exploratory=None if b["qualifying"] else pr, paid=w["pick"] if w["qualifying"] else None, paid_exploratory=None if w["qualifying"] else w["pick"], ablations=rem, rule_base=b, rule_paid=w, ops=V[m]["ops"], common=V[m]["common"], c1=V[m]["c1"], imported_from=V[m]["imported_from"], arms=arms, timed=timed,
                  validation={n: dict(nat=X["nat"][n], sol=X["sol"][n], mean=mean[n], ms_B1_plus_B8=t.get(n, [None])[0]) for n in sorted(mean, key=mean.get)})
    print("\n##", m, "primary", out[m]["primary"], "exploratory", out[m]["exploratory"], "| paid", out[m]["paid"], out[m]["paid_exploratory"], "| tie", b["tie"], w["tie"], "| arms", len(arms), "timed", len(timed)); print("  ", A[pr]); print("  ", A[w["pick"]])
    for n in sorted(mean, key=mean.get): f = lambda q: f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ' '}[{q[1]:+.4f},{q[2]:+.4f}]"; print(f"  {n:6s} {f(X['nat'][n])} | {f(X['sol'][n])} mean {mean[n]:+.4f} ms {t.get(n, [0])[0]:.2f}")  # noqa
json.dump(dict(stage="frozen before any model evaluation on the lf_v10 test split", rule=__doc__, bits="P,H,KV", validation="48 documents per panel, 256 tokens", test=dict(split="lf_v10 / test", docs_per_panel=96, tokens=256, seed=0),
    decision=dict(unit="document, paired bootstrap 5000, token-weighted NLL, 95% CI, per panel; only the primary is confirmatory", D1="improves both panels: CI upper bound of dNLL(primary - B) < 0 on BOTH panels", axes="claims for a single axis: x100 / x010 / x001 vs B, six tests per model, Holm; claimed only if both panels are rejected in the improving direction",
                  sequential="quality and time next to every sequential arm; matched = p50 within 2%, otherwise the neighbours on both sides are listed and no equal-time claim or interpolation is made", no_reselection=True),
    latency="5 independent processes, shuffled arm order, one exclusive GPU per model, BF16, B1 / B8 (B32 if it fits), ctx 512 / 2048", models=out), open("configs/lf_v10/freeze.json", "w"), indent=1)
