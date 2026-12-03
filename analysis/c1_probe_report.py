"""Aggregate the intervention tier (scripts/c1_probe.py) into C1-B / C1-C / C1-D tables.

Statistics are per position (token) but every CI is a problem-cluster bootstrap. Outputs one JSON per model.

python analysis/c1_probe_report.py --model ouro14t --tag probe_disc
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="probe_disc")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", default=None)
ap.add_argument("--nboot", type=int, default=1000)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = args.out or f"{ROOT}/results/category1/probe_{args.model}_{args.tag}.json"

rows = []
for f in glob.glob(f"{args.raw}/c1/{args.tag}/{args.model}/rows_*.jsonl"):
    rows += [json.loads(l) for l in open(f)]
df = pd.DataFrame(rows)
rng = np.random.default_rng(0)


def cluster_ci(sub, fn, n=args.nboot):
    """bootstrap over problems (uid clusters) of statistic fn(DataFrame)->float"""
    groups = [g for _, g in sub.groupby("uid")]
    if len(groups) < 3:
        return None
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in pick])))
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"n": int(len(x)), **{f"p{p}": float(np.quantile(x, p / 100)) for p in (10, 25, 50, 75, 90, 95, 99)},
            "mean": float(x.mean())}


res = {"model": args.model, "tag": args.tag, "n_rows": len(df), "n_problems": int(df["uid"].nunique())}
pos = df[df.kind == "pos"]
if len(pos):
    zc = np.array(pos["zero_ctrl_rel"].tolist())
    res["zero_control_rel_by_depth_p99"] = np.quantile(zc, 0.99, axis=0).tolist()
    res["n_positions"] = int(len(pos))

# ------------------------------------------------------------------ C1-B predictability
P = df[df.kind == "pred"].copy()
if len(P):
    key = ["uid", "pos", "anchor", "horizon"]
    const = P[P.predictor == "const"].set_index(key)["rel_err"]
    P = P.join(const.rename("const_err"), on=key)
    P["log_gain"] = np.log(P["rel_err"] / P["const_err"])  # <0: better than constant
    tab = []
    for (a, k, p), g in P.groupby(["anchor", "horizon", "predictor"]):
        tab.append({"anchor": int(a), "horizon": int(k), "predictor": p, "n": len(g), "n_prob": g.uid.nunique(),
                    "rel_err": q(g["rel_err"]), "err_over_true_update_med": float(g["err_over_true_update"].median()),
                    "median_log_gain_vs_const": float(g["log_gain"].median()),
                    "ci_median_log_gain": cluster_ci(g, lambda x: x["log_gain"].median()) if p != "const" else None,
                    "p_better_than_const": float((g["log_gain"] < 0).mean()),
                    "agree_same": float(g["agree_same"].mean()), "agree_ref": float(g["agree_ref"].mean()),
                    "kl_same": q(g["kl_same"]),
                    "upd_rel_err_med": float(g["upd_rel_err"].median()) if "upd_rel_err" in g and g["upd_rel_err"].notna().any() else None,
                    "upd_cos_med": float(g["upd_cos"].median()) if "upd_cos" in g and g["upd_cos"].notna().any() else None})
    res["pred"] = tab

# ------------------------------------------------------------------ C1-C perturbation
T = df[df.kind == "pert"].copy()
if len(T):
    T = T[T.cond != "zero"]
    T["log_drift_over_out"] = np.log(T["R_drift"] / T["R_out"])
    for c in ("imm", "fin"):
        for m in ("kl_ref", "agree_ref", "kl_same", "agree_same", "target_lp"):
            T[f"{c}_{m}"] = [d.get(m) for d in T[c]]
    T["family"] = T["cond"].str.replace(r"_k\d$", "", regex=True)
    real = []
    for (a, c), g in T[T.cond.str.startswith(("pred_", "iso_"))].groupby(["anchor", "cond"]):
        real.append({"anchor": int(a), "cond": c, "n": len(g), "n_prob": g.uid.nunique(), "rel_in": q(g["rel_in"]),
                     "R_out": q(g["R_out"]), "R_drift": q(g["R_drift"]),
                     "p_drift_lt_out": float((g["R_drift"] < g["R_out"]).mean()),
                     "median_log_drift_over_out": float(g["log_drift_over_out"].median()),
                     "ci": cluster_ci(g, lambda x: x["log_drift_over_out"].median()),
                     "fin_agree_ref": float(g["fin_agree_ref"].mean()), "fin_kl_ref": q(g["fin_kl_ref"]),
                     "final_gain": q([gg[-1] for gg in g["gain_to_depth"]])})
    res["E1_9_realistic"] = real
    sw = T[T.cond.str.startswith("sweep_")].copy()
    sw["dir"] = sw["cond"].str.replace("sweep_", "", regex=False)
    sweep = []
    for (a, d_, mg), g in sw.groupby(["anchor", "dir", "mag"]):
        sweep.append({"anchor": int(a), "dir": d_, "mag": float(mg), "n": len(g), "R_out_med": float(g["R_out"].median()),
                      "R_drift_med": float(g["R_drift"].median()), "p_drift_lt_out": float((g["R_drift"] < g["R_out"]).mean()),
                      "imm_agree_same": float(g["imm_agree_same"].mean()), "fin_agree_ref": float(g["fin_agree_ref"].mean()),
                      "fin_kl_ref_med": float(g["fin_kl_ref"].median()), "fin_kl_ref_p90": float(g["fin_kl_ref"].quantile(.9)),
                      "final_gain_med": float(np.median([gg[-1] for gg in g["gain_to_depth"]]))})
    res["E1_10_sweep"] = sweep
    # E1-11 propagation curves (random directions pooled), per anchor and magnitude
    prop = []
    rnd = sw[sw.dir.str.startswith("rand")]
    for (a, mg), g in rnd.groupby(["anchor", "mag"]):
        G = np.array(g["gain_to_depth"].tolist())
        prop.append({"anchor": int(a), "mag": float(mg), "n": len(g), "gain_median_by_boundary": np.median(G, 0).tolist(),
                     "gain_p90_by_boundary": np.quantile(G, .9, 0).tolist(),
                     "frac_final_recover": float((G[:, -1] < 1).mean()), "frac_final_amplify": float((G[:, -1] > 1).mean())})
    res["E1_11_propagation_random"] = prop
    # ---------------------------------------------------------------- C1-D output sensitivity (E1-14/15/16)
    T["hid_rel_final"] = [r[-1] for r in T["rel_err_to_depth"]]
    from scipy.stats import spearmanr
    out = {}
    for a, g in T.groupby("anchor"):
        rho = spearmanr(g["hid_rel_final"], g["fin_kl_ref"]).correlation
        rho_in = spearmanr(g["rel_in"], g["fin_kl_ref"]).correlation
        # 2x2: immediate (same-depth) agreement vs final agreement with the full-depth reference
        imm = g["imm_agree_same"].astype(bool); fin = g["fin_agree_ref"].astype(bool)
        small_h = g["hid_rel_final"] < g["hid_rel_final"].quantile(.25)
        large_kl = g["fin_kl_ref"] > g["fin_kl_ref"].quantile(.9)
        out[int(a)] = {"spearman_hidden_final_vs_kl": float(rho), "spearman_rel_in_vs_kl": float(rho_in),
                       "imm_fin_2x2": {"agree_agree": int((imm & fin).sum()), "agree_disagree": int((imm & ~fin).sum()),
                                       "disagree_agree": int((~imm & fin).sum()), "disagree_disagree": int((~imm & ~fin).sum())},
                       "n_small_hidden_large_kl": int((small_h & large_kl).sum()),
                       "n_large_hidden_agree": int(((g["hid_rel_final"] > g["hid_rel_final"].quantile(.9)) & fin).sum())}
    res["E1_14_15"] = out
    # E1-16 empirical robustness vs observable reference margin (random dirs): agreement by margin tercile
    rb = []
    rnd = sw[sw.dir.str.startswith("rand")].copy()
    if len(rnd):
        rnd["margin_bin"] = pd.qcut(rnd["ref_margin"], 3, labels=["low", "mid", "high"], duplicates="drop")
        for (mb, mg), g in rnd.groupby(["margin_bin", "mag"], observed=True):
            rb.append({"margin_bin": str(mb), "mag": float(mg), "n": len(g), "fin_agree_ref": float(g["fin_agree_ref"].mean())})
    res["E1_16_margin"] = rb

# ------------------------------------------------------------------ E1-12 cumulative drift error
C = df[df.kind == "cum"].copy()
if len(C):
    C["sum_over_rand"] = C["norm_sum_eta"] / C["randsign_norm"].clip(lower=1e-30)
    C["cum_over_jac"] = C["err_cum"] / C["err_jacobi"].clip(lower=1e-30)
    cum = []
    for (p, W), g in C.groupby(["predictor", "W"]):
        cum.append({"predictor": p, "W": int(W), "n": len(g), "n_terms_max": int(g["n_terms"].max()) if "n_terms" in g else None,
                    "coherence": q(g["coherence"]), "sum_over_randsign_med": float(g["sum_over_rand"].median()),
                    "ci_sum_over_randsign": cluster_ci(g, lambda x: x["sum_over_rand"].median()),
                    "mean_pair_cos_med": float(g["mean_pair_cos"].median()) if g["mean_pair_cos"].notna().any() else None,
                    "err_cum": q(g["err_cum"]), "err_jacobi": q(g["err_jacobi"]), "err_pred": q(g["err_pred"]),
                    "p_cum_better_than_jacobi": float((g["cum_over_jac"] < 1).mean()),
                    "identity_check_max": float(g["identity_check"].max())})
    res["E1_12_cum"] = cum

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT, res["n_rows"], "rows", res["n_problems"], "problems")
