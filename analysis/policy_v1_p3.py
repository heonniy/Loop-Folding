"""policy-v1 P3: recoverability and reachable-action oracle from exact-prefix probe / injection rows (fit role).

inject  : recovery gain g(b) = final hidden error / boundary relative error, output KL and |dNLL| per boundary depth,
          direction and magnitude (native completion and static completion); nonmonotonicity counts.
probe   : (i) state-fidelity labels: final KL / dNLL of 'commit S after k rounds, then native completion' and 'then the
          driver itself' from REACHED states (exact and inherited anchors); (ii) current-error-only vs final-output
          labels (how often small boundary error is risky / large error harmless); (iii) O-reachable one-step oracle:
          per window, the cheapest (k, S) whose final damage (driver continuation) is within a per-token budget vs the
          driver's own static action, charged with sunk rounds -> headroom in rounds per token; (iv) observable vs
          label calibration: Spearman of log update / residual features with log boundary error and log final KL;
          (v) offline fit of risk models (ridge on causal features, policy_v1.RISK_FEATS) predicting log10 final KL of
          'commit S' -> coefficient JSON for risk policies, plus depth multipliers g(i) for depth-conditioned tolerance.
Outputs results/policy_v1/P3/<model>_p3.json and configs/policy_v1_fitted/<model>_{coef,dep}.json (fit role only).
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
FEATS = ("one", "lv_bnd", "lv_pre", "lv_max", "dep", "rem", "k", "lW")
FLOOR = 1e-7  # fp32 KL noise floor (negative KL down to ~-3e-7 observed for exact completions)


def rows_of(model, tag, role="fit"):
    out = []
    for d in glob.glob(f"{RAW}/policy_v1/*_{role}/{model}/p3_{tag}"):
        for f in glob.glob(f"{d}/rows/*.jsonl"):
            out += [json.loads(l) for l in open(f)]
    return out


def lg(x):
    return math.log10(max(x, FLOOR))


def spearman(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def feat_vec(r, S, v="ld"):
    vals = r[v]
    W, a, D = r["W"], r["a"], r.get("D", 32)
    return {"one": 1.0, "lv_bnd": vals[S - 1], "lv_pre": max(vals[:S]), "lv_max": max(vals), "dep": (a + S) / D,
            "rem": (D - a - S) / D, "k": float(r["k"]), "lW": math.log2(W)}


def ridge(X, y, lam=1e-2):
    X, y = np.asarray(X), np.asarray(y)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def analyse_inject(model, D):
    rows = [r for r in rows_of(model, "inject") if r.get("type") == "inject"]
    if not rows:
        return None
    out = {"n": len(rows), "by_depth": {}}
    by = defaultdict(list)
    for r in rows:
        by[(r["b"], r["eps"])].append(r)
    for (b, ep), rs in sorted(by.items()):
        g = [r["nat"]["hid_err"] / ep for r in rs]
        e = out["by_depth"].setdefault(str(b), {})
        e[str(ep)] = {"n": len(rs), "gain_med": float(np.median(g)), "gain_p90": float(np.quantile(g, 0.9)),
                      "kl_mean": float(np.mean([r["nat"]["kl"] for r in rs])),
                      "absdnll_mean": float(np.mean([abs(r["nat"]["nll"] - r["nll_nat"]) for r in rs])),
                      "dnll_mean": float(np.mean([r["nat"]["nll"] - r["nll_nat"] for r in rs])),
                      "by_dir_kl": {d: float(np.mean([r["nat"]["kl"] for r in rs if r["dir"] == d]))
                                    for d in sorted({r["dir"] for r in rs})}}
        for cn in [k for k in rs[0] if isinstance(rs[0][k], dict) and k not in ("nat",)]:
            e[str(ep)][f"cont_{cn}_kl"] = float(np.mean([r[cn]["kl"] for r in rs]))
    # monotonicity in eps and depth (per direction, sign averaged): count violations of KL increasing with eps
    viol = tot = 0
    by2 = defaultdict(dict)
    for r in rows:
        by2[(r["uid"], r["pos"], r["b"], r["dir"], r["sign"])][r["eps"]] = r["nat"]["kl"]
    for v in by2.values():
        es = sorted(v)
        for i in range(len(es) - 1):
            if v[es[i + 1]] > 2 * FLOOR or v[es[i]] > 2 * FLOOR:
                tot += 1
                viol += v[es[i + 1]] < v[es[i]]
    out["eps_monotone_violations"] = [viol, tot]
    # depth multiplier: output KL per unit boundary error^2 (KL ~ quadratic in small perturbations), eps=0.03
    gk = {}
    for b in range(1, D):
        rs = by.get((b, 0.03), [])
        if rs:
            gk[b] = max(float(np.mean([r["nat"]["kl"] for r in rs])), FLOOR) / 0.03 ** 2
    out["kl_per_err2_eps0.03"] = {str(k): v for k, v in gk.items()}
    return out, gk


def analyse_probe(model, D, budgets=(1e-5, 1e-4, 1e-3)):
    rows = rows_of(model, "probeA*") + rows_of(model, "probeB")
    pr = [r for r in rows if r.get("type") == "probe"]
    xw = [r for r in rows if r.get("type") == "xwin"]
    ends = [r for r in rows if r.get("type") == "probe_end"]
    if not pr and not xw:
        return None, None
    out = {"n_probe": len(pr), "n_xwin": len(xw)}
    # (iv) calibration of observables vs labels (reached states, nat completion)
    cal = {}
    for v in ("ld", "lr"):
        xs = [r[v][r["S"] - 1] for r in pr + xw]
        be = [lg(r["bnd_err"]) for r in pr + xw]
        fk = [lg(r["nat"]["kl"]) for r in pr + xw]
        cal[v] = {"spearman_bnd_feature_vs_bnd_err": spearman(xs, be), "spearman_bnd_feature_vs_final_kl": spearman(xs, fk)}
    cal["spearman_bnd_err_vs_final_kl"] = spearman([lg(r["bnd_err"]) for r in pr + xw], [lg(r["nat"]["kl"]) for r in pr + xw])
    dd = [((r["a"] + r["S"]) / D) for r in pr + xw]
    cal["spearman_depth_vs_final_kl"] = spearman(dd, [lg(r["nat"]["kl"]) for r in pr + xw])
    # within committed-depth strata (the pooled numbers are dominated by depth)
    strat = defaultdict(list)
    for r in pr + xw:
        strat[r["a"] + r["S"]].append(r)
    wd = {}
    for name, fx in (("bnd_err", lambda r: lg(r["bnd_err"])), ("ld_bnd", lambda r: r["ld"][r["S"] - 1]),
                     ("lr_bnd", lambda r: r["lr"][r["S"] - 1]), ("ld_max", lambda r: max(r["ld"]))):
        num = den = 0.0
        per = {}
        for b, rs in strat.items():
            if len(rs) >= 30:
                rho = spearman([fx(r) for r in rs], [lg(r["nat"]["kl"]) for r in rs])
                if rho == rho:
                    per[str(b)] = rho
                    num += rho * len(rs)
                    den += len(rs)
        wd[name] = {"weighted_mean": num / den if den else None, "by_depth": per}
    cal["within_depth_spearman_vs_final_kl"] = wd
    out["calibration"] = cal
    # (ii) current-error vs final-output: within boundary-error deciles, spread of final KL
    be = np.array([r["bnd_err"] for r in pr + xw])
    fk = np.array([max(r["nat"]["kl"], FLOOR) for r in pr + xw])
    dep = np.array([r["a"] + r["S"] for r in pr + xw])
    qs = np.quantile(be, np.linspace(0, 1, 11))
    dec = []
    for i in range(10):
        m = (be >= qs[i]) & (be <= qs[i + 1])
        if m.sum():
            dec.append({"bnd_err_range": [float(qs[i]), float(qs[i + 1])], "n": int(m.sum()),
                        "final_kl_p10": float(np.quantile(fk[m], 0.1)), "final_kl_p50": float(np.quantile(fk[m], 0.5)),
                        "final_kl_p90": float(np.quantile(fk[m], 0.9)),
                        "corr_depth_vs_kl": spearman(dep[m], np.log10(fk[m])) if m.sum() > 5 else None})
    out["error_vs_damage_deciles"] = dec
    small_bad = int(((be < np.quantile(be, 0.25)) & (fk > np.quantile(fk, 0.9))).sum())
    big_ok = int(((be > np.quantile(be, 0.75)) & (fk < np.quantile(fk, 0.25))).sum())
    out["counterexamples"] = {"small_err_high_damage": small_bad, "large_err_low_damage": big_ok, "n": int(len(be))}
    # (iii) O-reachable one-step oracle per window (driver continuation), per driver x method
    orc = {}
    grp = defaultdict(list)
    for r in pr:
        if "drv" in r:
            grp[(r["driver"], r["method"], r["uid"], r["pos"], r["widx"])].append(r)
    endr = {(r["driver"], r["method"], r["uid"], r["pos"]): r for r in ends}
    for B in budgets:
        acc = defaultdict(lambda: {"n": 0, "drv_rounds": 0.0, "orc_rounds": 0.0, "feasible": 0, "drv_ok": 0})
        for (dn, m, u, p, w), rs in grp.items():
            dk, dS = rs[0]["drv_k"], rs[0]["drv_S"]
            sunk = rs[0]["sunk_rounds"]
            drv_cost = None
            ok = []
            for r in rs:
                tot = sunk + r["k"] + r["drv"]["rounds"]
                if r["k"] == dk and r["S"] == dS:
                    drv_cost = (tot, r["drv"]["kl"])
                if r["drv"]["kl"] <= B:
                    ok.append(tot)
            if drv_cost is None:
                continue
            a = acc[(dn, m)]
            a["n"] += 1
            a["drv_rounds"] += drv_cost[0]
            a["drv_ok"] += drv_cost[1] <= B
            if ok:
                a["feasible"] += 1
                a["orc_rounds"] += min(ok)
            else:
                a["orc_rounds"] += drv_cost[0]
        orc[str(B)] = {f"{k[0]}|{k[1]}": {**v, "drv_rounds": v["drv_rounds"] / max(v["n"], 1),
                                          "orc_rounds": v["orc_rounds"] / max(v["n"], 1),
                                          "saving": 1 - v["orc_rounds"] / max(v["drv_rounds"], 1e-9)}
                       for k, v in acc.items()}
    out["oracle_one_step"] = orc
    out["driver_end"] = {}
    for (dn, m), _ in {(r["driver"], r["method"]): 1 for r in ends}.items():
        es = [r for r in ends if r["driver"] == dn and r["method"] == m]
        out["driver_end"][f"{dn}|{m}"] = {"n": len(es), "kl": float(np.mean([r["kl"] for r in es])),
                                          "dnll": float(np.mean([r["nll"] - r["nll_nat"] for r in es])),
                                          "rounds": float(np.mean([r["rounds"] for r in es]))}
    # (v) risk-model fit: label = log10 final KL after commit S with DRIVER continuation (realistic) and with native
    data = defaultdict(lambda: ([], [], []))
    for r in pr + xw:
        for lab in ("nat", "drv"):
            if lab not in r:
                continue
            fv = feat_vec({**r, "D": D}, r["S"])
            X, y, g = data[(r.get("method"), lab)]
            X.append([fv[c] for c in FEATS])
            y.append(lg(r[lab]["kl"]))
            g.append(r["uid"])
    fits = {}
    for (m, lab), (X, y, g) in data.items():
        if len(y) < 50 or len(set(g)) < 8:  # need >= 8 documents for 4-fold document-grouped CV
            continue
        X, y, g = np.array(X), np.array(y), np.array(g)
        docs = sorted(set(g))
        folds = [set(docs[i::4]) for i in range(4)]
        pred = np.zeros_like(y)
        for f in folds:
            te = np.array([u in f for u in g])
            w = ridge(X[~te], y[~te])
            pred[te] = X[te] @ w
        w = ridge(X, y)
        abl = {}
        for drop in ("lv_bnd", "dep", "k", "lv_pre"):
            keep = [i for i, c in enumerate(FEATS) if c != drop]
            pr2 = np.zeros_like(y)
            for f in folds:
                te = np.array([u in f for u in g])
                ww = ridge(X[~te][:, keep], y[~te])
                pr2[te] = X[te][:, keep] @ ww
            abl[drop] = float(np.mean((pr2 - y) ** 2))
        only = {}
        for keepset in (("one", "lv_bnd"), ("one", "dep"), ("one", "lv_bnd", "dep")):
            keep = [FEATS.index(c) for c in keepset]
            pr3 = np.zeros_like(y)
            for f in folds:
                te = np.array([u in f for u in g])
                ww = ridge(X[~te][:, keep], y[~te])
                pr3[te] = X[te][:, keep] @ ww
            only["+".join(keepset)] = float(np.mean((pr3 - y) ** 2))
        fits[f"{m}|{lab}"] = {"n": int(len(y)), "coef": dict(zip(FEATS, map(float, w))),
                              "cv_mse": float(np.mean((pred - y) ** 2)), "var_y": float(np.var(y)),
                              "cv_spearman": spearman(pred, y), "cv_mse_drop_feature": abl, "cv_mse_subsets": only}
    out["risk_fits"] = fits
    return out, fits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    D = {"huginn": 32}.get(a.model, 4)
    res = {"model": a.model}
    inj = analyse_inject(a.model, D)
    gk = {}
    if inj:
        res["inject"], gk = inj
    pb, fits = analyse_probe(a.model, D)
    if pb:
        res["probe"] = pb
    os.makedirs(f"{ROOT}/results/policy_v1/P3", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/policy_v1/P3/{a.model}_p3.json", "w"), indent=1, sort_keys=True)
    os.makedirs(f"{ROOT}/configs/policy_v1_fitted", exist_ok=True)
    if fits:
        json.dump({k: {"coef": v["coef"], "n": v["n"], "cv_spearman": v["cv_spearman"]} for k, v in fits.items()},
                  open(f"{ROOT}/configs/policy_v1_fitted/{a.model}_riskfits.json", "w"), indent=1, sort_keys=True)
    if gk:
        # depth multiplier for tolerance: tau_i = tau * (median sensitivity / sensitivity_i)^(1/2)  (KL ~ err^2)
        med = float(np.median(list(gk.values())))
        dep = [1.0] * (D + 1)
        for i in range(D + 1):
            b = min(max(i, min(gk)), max(gk))
            near = min(gk, key=lambda x: abs(x - b))
            dep[i] = float(min(1e3, max(1e-3, math.sqrt(med / gk[near]))))
        json.dump({"dep": dep, "sens": {str(k): v for k, v in gk.items()}},
                  open(f"{ROOT}/configs/policy_v1_fitted/{a.model}_dep.json", "w"), indent=1)
    print(json.dumps({k: (v if k != "probe" else {kk: vv for kk, vv in v.items() if kk in ("calibration", "counterexamples", "oracle_one_step", "driver_end")}) for k, v in res.items() if k != "inject"}, indent=1)[:6000])
    if inj:
        for b, e in res["inject"]["by_depth"].items():
            print("inject b", b, {ep: (round(x["gain_med"], 4), f"{x['kl_mean']:.1e}") for ep, x in e.items()})
