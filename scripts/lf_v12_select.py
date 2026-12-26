"""lf_v12 validation -> frozen test config. python scripts/lf_v12_select.py ties|freeze       (rule and candidates committed before the validation split was opened)
configs/lf_v12/waves/val.json: models -> {arms, S: [ids], I: [ids], C: [ids], F: [ids]}   S SHARED, I IND (same P, observation, base, ranks, gains: the same number of candidates), C RELAXED (same number), F new P without a V12 correction
rule, applied to every group separately   lowest max(dNLL nat, dNLL sol) against V11 R (R11). Ties (< .0005 from the lowest): lowest two-panel mean; means within .0005 of the best are again tied: lowest
      p50(B1) + p50(B8) at ctx 2048 (median over >= 5 independent shuffled processes, sums within 2% equal), then the smallest state, then the id.
The primary candidate is the S pick whatever the other groups do; nothing is re-selected on test."""
import glob, json, os, sys
import numpy as np
from lf_v12_agg import boot, load
RAW = os.environ["LF_RAW"] + "/lf_v12"; V = json.load(open("configs/lf_v12/waves/val.json")); T = 5e-4; out = {}; BASE = json.load(open("configs/lf_v10/freeze.json"))["models"]


def times(m, need=5):
    D, st = {}, {}
    for f in sorted(glob.glob(f"{RAW}/bench/val_r*_{m}*.json")):
        for r in json.load(open(f)):
            if r["ctx"] == 2048 and r["B"] in (1, 8) and "p50" in r: D.setdefault(r["item"], {}).setdefault(r["B"], []).append(r["p50"]); st[r["item"]] = r.get("state_bytes", 0)
    return {n: (float(sum(np.median(x) for x in v.values())), st[n]) for n, v in D.items() if len(v) == 2 and min(map(len, v.values())) >= need}


for m, C in V["models"].items():
    X = {}; assert len(C["S"]) == len(C["I"]) == len(C["C"])
    for p in ("nat", "sol"):
        L = load(["val"], m, p); us = sorted(L["base"]); assert len(us) == V["n_docs"] and all(set(o) == set(us) for o in L.values()) and set(L) == set(C["arms"]) | {"base"}, (m, p, {n: len(o) for n, o in L.items()}, set(C["arms"]) - set(L))
        Q = {n: np.stack([o[u] for u in us]) for n, o in L.items()}; den = Q["R11"][:, 0]; X[p] = {n: boot(q[:, 1] - Q["R11"][:, 1], den) for n, q in Q.items()}
    worst = {n: max(X[p][n][0] for p in X) for n in X["nat"]}; mean = {n: float(np.mean([X[p][n][0] for p in X])) for n in X["nat"]}; t = times(m); res = {}
    for k in "SICF":
        pool = C[k]; lo = min(worst[n] for n in pool); tie = [n for n in pool if worst[n] < lo + T]; b = min(mean[n] for n in tie); tie2 = [n for n in tie if mean[n] < b + T]
        if len(tie2) > 1 and sys.argv[1] == "freeze": assert all(n in t for n in tie2), ("timing incomplete", m, k, tie2); q = [n for n in tie2 if t[n][0] <= 1.02 * min(t[x][0] for x in tie2)]; pick = min(q, key=lambda n: (t[n][1], n))
        else: pick = min(tie2, key=mean.get)
        res[k] = dict(pick=pick, tie_worst=tie, tie_mean=tie2, better_than_R11=all(X[p][pick][2] < 0 for p in X))
    out[m] = dict(**{k: v for k, v in C.items() if k != "arms"}, arms=dict(C["arms"], base=BASE[m]["arms"]["base"]), selected=res, validation={n: dict(nat=X["nat"][n], sol=X["sol"][n], worst=worst[n], mean=mean[n], ms=t.get(n, [None])[0]) for n in sorted(worst, key=worst.get)})
    print("\n##", m, json.dumps(res)); [print(f"  {n:14s} " + " | ".join(f"{X[p][n][0]:+.4f}[{X[p][n][1]:+.4f},{X[p][n][2]:+.4f}]" for p in X) + f" worst {worst[n]:+.4f} mean {mean[n]:+.4f} ms {t.get(n, [0])[0]:.2f} " + "".join(k for k in "SICF" if n in C[k])) for n in sorted(worst, key=worst.get)]
json.dump(out, open("analysis/lf_v12/val_select.json", "w"), indent=1)
if sys.argv[1] == "ties": print("\nTIME " + json.dumps({m: sorted({n for r in o["selected"].values() if len(r["tie_mean"]) > 1 for n in r["tie_mean"]}) for m, o in out.items()}))
if sys.argv[1] == "freeze": json.dump(dict(stage="frozen before any model evaluation on the lf_v12 test split", rule=__doc__, models=out), open("configs/lf_v12/freeze.json", "w"), indent=1)
