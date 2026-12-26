"""lf_v13 validation -> frozen choice. python scripts/lf_v13_select.py ties|freeze     (rule committed before the validation split is opened)
configs/lf_v13/waves/val.json: models -> {arms, cand: [ids of new H with the V12 predictor fixed]}; every arm in cand passed the exclusion rules below on dev.
rule      lowest max(dNLL nat, dNLL sol) against N; ties (< .0005 from the lowest): lowest two-panel mean; means within .0005 of the best are tied again: lowest p50(B1) + p50(B8) at ctx 2048 (median of >= 5
          independent shuffled processes), then the smallest state, then the id. If every candidate is worse than N the best of them is still the primary arm and N is shown next to it.
excluded  maps whose coefficients were fitted on the correct tokens (they lower the loss of Full by the same amount: adaptation to the text, not repair of the fold), arms with oracle inputs, extra backbone calls or
          hidden lanes, partial re-computation of a block stack, delayed K/V. They are reported as controls."""
import glob, json, os, sys
import numpy as np
sys.argv, mode = sys.argv[:1] + ["val"], sys.argv[1]
from lf_v13_agg import boot, load, star  # noqa: E402
RAW = os.environ["LF_RAW"] + "/lf_v13"; V = json.load(open("configs/lf_v13/waves/val.json")); T, out = 5e-4, {}


def times(m, need=5):
    D, st = {}, {}
    for f in sorted(glob.glob(f"{RAW}/bench/val_r*_{m}*.json")):
        for r in json.load(open(f)):
            if r["ctx"] == 2048 and r["B"] in (1, 8) and "p50" in r: D.setdefault(r["item"], {}).setdefault(r["B"], []).append(r["p50"]); st[r["item"]] = r.get("state_bytes", 0)
    return {n: (float(sum(np.median(x) for x in v.values())), st[n]) for n, v in D.items() if len(v) == 2 and min(map(len, v.values())) >= need}


for m, C in V["models"].items():
    if mode == "ties" and os.environ.get("LF_ONLY", m) != m: continue      # look at one finished model; freeze always reads all three
    X = {}
    for p in ("nat", "sol"):
        L = load(["val"], m, p); us = sorted(L["N"]); assert len(us) == V["n_docs"] and set(L) == set(C["arms"]) | {"base"} and all(set(o) == set(us) for o in L.values()), (m, p, {n: len(o) for n, o in L.items()})
        Q = {n: np.stack([o[u] for u in us]) for n, o in L.items()}; den = Q["N"][:, 0]; X[p] = {n: boot(q[:, 1] - Q["N"][:, 1], den) for n, q in Q.items()}
    worst = {n: max(X[p][n][0] for p in X) for n in X["nat"]}; mean = {n: float(np.mean([X[p][n][0] for p in X])) for n in X["nat"]}; t = times(m); pool = C["cand"]
    lo = min(worst[n] for n in pool); tie = [n for n in pool if worst[n] < lo + T]; b = min(mean[n] for n in tie); tie2 = [n for n in tie if mean[n] < b + T]
    if len(tie2) > 1 and mode == "freeze": assert all(n in t for n in tie2), ("timing incomplete", m, tie2); pick = min(tie2, key=lambda n: (round(t[n][0], 3), t[n][1], n))
    else: pick = min(tie2, key=mean.get)
    out[m] = dict(cand=pool, arms=C["arms"], pick=pick, tie_worst=tie, tie_mean=tie2, better_than_N=all(X[p][pick][2] < 0 for p in X), validation={n: dict(nat=X["nat"][n], sol=X["sol"][n], worst=worst[n], mean=mean[n], ms=t.get(n, [None])[0]) for n in worst})
    print("\n##", m, "pick", pick, "| tied on worst", tie, "| tied on mean", tie2)
    for n in sorted(worst, key=worst.get): print(f"  {n:14s} {star(X['nat'][n])} | {star(X['sol'][n])} worst {worst[n]:+.4f} mean {mean[n]:+.4f} ms {t.get(n, [0])[0]:.2f} {'cand' if n in pool else ''}")
json.dump(out, open("analysis/lf_v13/val_select.json", "w"), indent=1)
if mode == "ties": print("\nTIME " + json.dumps({m: o["tie_mean"] for m, o in out.items() if len(o["tie_mean"]) > 1}))
if mode == "freeze": json.dump(dict(stage="frozen before any model evaluation on the lf_v13 test split", rule=__doc__, models=out), open("configs/lf_v13/freeze.json", "w"), indent=1)
