"""S3 -> frozen S4 config, before the test split is opened. Rule (plan section 5): among the combinations xPHK without extra lanes, point
estimate of paired dNLL vs the lf_v8 final candidate <= 0 on BOTH dev panels and < 0 on at least one; primary = lowest mean over panels;
ties (|difference of means| < 0.0005) are resolved by the B1+B8 p50 at ctx 2048. No qualifying arm = no primary; the best mean is then exploratory."""
import json
import numpy as np
from lf_v9_agg import boot, col, load
from lf_v9_jobs import M, f_
S = json.load(open("configs/lf_v9/select.json"))["models"]; J = json.load(open("analysis/lf_v9/join_C8.json")); out, dec = {}, {}
for m in M:
    A = S[m]["arms"]; v8 = "v8_own" if "v8_own" in A else "base_own"; X = {}
    for p in ("nat", "sol"):
        L = load(["C8"], m, p, "dev"); us = sorted(set.intersection(*(set(o) for o in L.values()))); assert len(us) == 48 and all(len(o) == 48 for o in L.values()), (m, p, len(us))
        den = col(L["base_own"], us, "n"); D = {n: col(o, us, "dnll") for n, o in L.items()}; X[p] = {n: boot(D[n] - D[v8], den) for n in D if n[0] == "x"}
    mean = {n: (X["nat"][n][0] + X["sol"][n][0]) / 2 for n in X["nat"]}; ms = {n: sum(J[f"{m}/nat"][n]["ms"].get(k) or 1e9 for k in ("B1/ctx2048", "B8/ctx2048")) for n in mean}
    ok = [n for n in mean if A[n] != A[v8] and max(X[p][n][0] for p in X) <= 0 and min(X[p][n][0] for p in X) < 0]; pool = ok or [n for n in mean if A[n] != A[v8]]
    lo = min(mean[n] for n in pool); prim = min((n for n in pool if mean[n] < lo + 5e-4), key=lambda n: ms[n])
    b = prim[1:4]; rem = [f"x{b[:i]}0{b[i + 1:]}_own" for i in range(3) if b[i] == "1"]; rem = [r if r != "x000_own" else "base_own" for r in rem]
    sing = [n for n in ("x100_own", "x010_own", "x001_own")]; keep = ["seq_own", "v8_own", "base_own", "plain_own", "p03_own", "p013_own", "mix8_own", "mix12_own", "mix13_own", "mix16_own", prim] + rem + sing + [n for n in ("w5_own", "wprobe_own", "qK_own") if n in A]
    strict = min(pool, key=mean.get); keep.append(strict); arms = {n: A[n] for n in dict.fromkeys(keep) if n in A}
    if f_(m) == "h": arms["mix20_own"] = "path:" + ",".join(map(str, range(12, 32))) + "||||mix.5"   # time-matched at B8 / ctx 2048
    dec[m] = dict(v8=v8, qualifying=ok, vs_v8={n: {p: X[p][n] for p in X} | dict(mean=mean[n], ms_B1_plus_B8=ms[n]) for n in sorted(mean, key=mean.get)})
    out[m] = dict(primary=prim if ok else None, exploratory=None if ok else prim, v8=v8, lowest_mean_without_tie_rule=strict, ablations=rem, singles=sing, paid=[n for n in ("wprobe_own", "qK_own") if n in A], arms=arms, texts={n: A[n] for n in (prim,)}, off=S[m]["off"], ops=S[m]["ops"])
    print(m, "V8 =", A[v8], "| qualifying", ok, "| primary" if ok else "| NO PRIMARY, exploratory", prim, "=", A[prim], "| arms", len(arms))
    for n in sorted(mean, key=mean.get): print(f"   {n} mean {mean[n]:+.4f} nat {X['nat'][n][0]:+.4f} [{X['nat'][n][1]:+.4f},{X['nat'][n][2]:+.4f}] sol {X['sol'][n][0]:+.4f} [{X['sol'][n][1]:+.4f},{X['sol'][n][2]:+.4f}] ms {ms[n]:.2f}")
if __name__ == "__main__":
    json.dump(dict(stage="frozen before any model evaluation on the lf_v9 test split", bits="P,H,K", rule=__doc__, dev="C8: 48 documents per panel, 128 tokens",
        test=dict(split="lf_v9 / test", docs_per_panel=96, tokens=256, history="own", seed=0), operators="definition of every arm string: src/loopfold/lf_v9_rig.py docstring",
        decision=dict(unit="document, paired bootstrap 2000, 95% CI, per panel; primary only, everything else is descriptive", D1_improves_v8="CI upper bound of dNLL(primary - v8) < 0 on BOTH panels",
                      D2_beats_sequential="CI upper bound of dNLL(primary - time-matched sequential) < 0 on BOTH panels, separately for B1 and B8; LOSES if the lower bound is > 0 on any panel, otherwise INCONCLUSIVE",
                      time_matched="sequential arm of the same job with the largest median p50 <= 1.02 x the candidate's at the same batch and ctx 2048", full_depth="PPL ratio and dNLL vs sequential D4 / D32 and speed vs it are always reported",
                      paid="extra-lane and partial re-execution arms are reported in a separate table and cannot become primary", no_reselection=True),
        latency="3 independent processes, shuffled arm order, one exclusive GPU per model, B1/B8, ctx 512/2048; median of the three p50; arm_id join only", tie_tolerance_note="the 0.0005 tie width was written down after the ouro14t and huginn dev tables had been seen; the arm that wins without it is therefore also evaluated (lowest_mean_without_tie_rule, descriptive)", dev_decision=dec, models=out), open("configs/lf_v9/freeze.json", "w"), indent=1)
