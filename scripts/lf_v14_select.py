"""lf_v14 validation -> frozen choice. python scripts/lf_v14_select.py ties|freeze     (rule committed before the validation split is opened)
configs/lf_v14/waves/val.json: models -> {arms, cand: [ids that keep the default number of backbone calls and lanes]}. Reference = B13, the arm frozen in lf_v13.
rule      lowest max(dNLL nat, dNLL sol) against B13; ties (< .0005 from the lowest): lowest two-panel mean; means within .0005 of the best are tied again: lowest p50(B1) + p50(B8) at ctx 2048 (median of >= 5
          independent shuffled processes), then the smallest peak memory (B8), then the id. If every candidate is worse than B13 the best of them is still the primary arm and B13 is shown next to it.
excluded  maps whose coefficients were fitted on the correct tokens (they lower the loss of Full by the same amount: adaptation to the text, not repair of the fold), arms with oracle inputs, extra backbone calls or
          lanes. They are reported as controls. 5 lanes: models -> cand5, own choice by the same rule, never the primary arm.
R         models -> rpairs {arm with a selection rule: the same P/H/K applied everywhere}. Of the arms whose dNLL against their partner is <= +.001 in BOTH panels (point estimates) the fastest is frozen as r_pick;
          none if no arm qualifies. Whether the saving target is met is decided on test (lf_v14_verdict.py) and in the timing runs (lf_v14_lat.py)."""
import glob, json, os, sys
import numpy as np
sys.argv, mode = sys.argv[:1] + ["val"], sys.argv[1]
from lf_v14_agg import boot, load, star  # noqa: E402
RAW = os.environ["LF_RAW"] + "/lf_v14"; V = json.load(open("configs/lf_v14/waves/val.json")); T, out = 5e-4, {}


def times(m, need=5):
    D, st = {}, {}
    for f in sorted(glob.glob(f"{RAW}/bench/val_r*_{m}*.json")):
        for r in json.load(open(f)):
            if r["ctx"] == 2048 and r["B"] in (1, 8) and "p50" in r: D.setdefault(r["item"], {}).setdefault(r["B"], []).append(r["p50"]); st.setdefault(r["item"], []).append(r.get("peak", 0)) if r["B"] == 8 else None
    return {n: (float(sum(np.median(x) for x in v.values())), float(np.median(st[n]))) for n, v in D.items() if len(v) == 2 and min(map(len, v.values())) >= need}


for m, C in V["models"].items():
    if mode == "ties" and os.environ.get("LF_ONLY", m) != m: continue      # look at one finished model; freeze always reads all three
    X, Y = {}, {}
    for p in ("nat", "sol"):
        L = load(["val"], m, p); us = sorted(L["B13"]); assert len(us) == V["n_docs"] and set(L) == set(C["arms"]) | {"base"} and all(set(o) == set(us) for o in L.values()), (m, p, {n: len(o) for n, o in L.items()})
        Q = {n: np.stack([o[u] for u in us]) for n, o in L.items()}; den = Q["B13"][:, 0]; Y[p] = Q; X[p] = {n: boot(q[:, 1] - Q["B13"][:, 1], den) for n, q in Q.items()}
    worst = {n: max(X[p][n][0] for p in X) for n in X["nat"]}; mean = {n: float(np.mean([X[p][n][0] for p in X])) for n in X["nat"]}; t = times(m); pool = C["cand"]
    def choose(pool):
        lo = min(worst[n] for n in pool); tie = [n for n in pool if worst[n] < lo + T]; b = min(mean[n] for n in tie); tie2 = [n for n in tie if mean[n] < b + T]
        if len(tie2) > 1 and mode == "freeze": assert all(n in t for n in tie2), ("timing incomplete", m, tie2); return min(tie2, key=lambda n: (round(t[n][0], 3), t[n][1], n)), tie, tie2
        return min(tie2, key=mean.get), tie, tie2
    pick, tie, tie2 = choose(pool); five = choose(C["cand5"]) if C.get("cand5") else None; RP = {}
    for r, q in C.get("rpairs", {}).items(): RP[r] = dict(partner=q, **{p: boot(Y[p][r][:, 1] - Y[p][q][:, 1], Y[p][q][:, 0]) for p in Y})
    okr = [r for r, q in RP.items() if max(q["nat"][0], q["sol"][0]) <= 1e-3]
    if mode == "freeze" and okr: assert all(r in t for r in okr), ("timing incomplete", m, okr)
    rp = min(okr, key=lambda n: (t.get(n, (9e9, 0))[0], n)) if okr else None
    out[m] = dict(cand=pool, arms=C["arms"], pick=pick, pick5=five and five[0], tie5=five and five[2], r_pick=rp, r_partner=rp and RP[rp]['partner'], r_ok=okr, r_pairs=RP, tie_worst=tie, tie_mean=tie2, better_than_B13=all(X[p][pick][2] < 0 for p in X), validation={n: dict(nat=X["nat"][n], sol=X["sol"][n], worst=worst[n], mean=mean[n], ms=t.get(n, [None])[0]) for n in worst})
    print("\n##", m, "pick", pick, "| tied on worst", tie, "| tied on mean", tie2, "| 5 lanes", five, "| R", rp, {r: (star(q["nat"]), star(q["sol"])) for r, q in RP.items()})
    for n in sorted(worst, key=worst.get): print(f"  {n:14s} {star(X['nat'][n])} | {star(X['sol'][n])} worst {worst[n]:+.4f} mean {mean[n]:+.4f} ms {t.get(n, [0])[0]:.2f} {'cand' if n in pool else ''}")
json.dump(out, open("analysis/lf_v14/val_select.json", "w"), indent=1)
if mode == "ties": print("\nTIME " + json.dumps({m: sorted({*(o["tie_mean"] if len(o["tie_mean"]) > 1 else []), *((o["tie5"] or []) if len(o["tie5"] or []) > 1 else []), *o["r_ok"], *(o["r_pairs"][r]["partner"] for r in o["r_ok"])}) for m, o in out.items()}))
if mode == "freeze": json.dump(dict(stage="frozen before any model evaluation on the lf_v14 test split", rule=__doc__, models=out), open("configs/lf_v14/freeze.json", "w"), indent=1)
