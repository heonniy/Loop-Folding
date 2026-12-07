"""C1F Phase A aggregation (F1, F4, F7, F8 + precision audit, bf16 confirmation, Krylov): one model per call.

Unit of inference = problem; uncertainty = cluster (C1F group) bootstrap 95% CI over per-problem means (GSM-Sym
family = group, so GSM-Sym CIs are family-level). Paired comparisons are formed inside the same uid/position/anchor/
magnitude/scale before averaging. Reported per dataset (GSM-P and GSM-Sym separately) and with a de-duplication
sensitivity (drop every problem whose group contains a cross-dataset near-duplicate pair).
Numerical floor: KL < KL_FLOOR is reported but never interpreted as a difference.

python analysis/c1f_phaseA.py --model ouro14t --outdir results/category1f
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
from loopfold.c1f import UidStore  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--mech_tag", default="mech")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--outdir", required=True)
args = ap.parse_args()
M = args.model
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{M}.json"))
D = SPLIT["D"]
GROUP = SPLIT["group"]
DS = {u: SPLIT["meta"][u]["ds"] for u in GROUP}
MASS = SPLIT["massive_coords"]["coords"]
PRIM = "nonmassive" if MASS else "full"
KL_FLOOR = 1e-6
DSETS = PLAN["datasets"]
cross = SPLIT["grouping"]["cross_dataset_pairs"]
DUP_GROUPS = {GROUP[u] for a, b, _ in cross for u in (a, b) if u in GROUP}
RNG = np.random.default_rng(PLAN["seeds"]["bootstrap"])
BOOT_IDX = {}


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def load_store(sub):
    root = f"{args.raw}/c1f/c1f-v1/fit/{M}/{sub}"
    cfgs = sorted(glob.glob(f"{root}/config_*.json"), key=os.path.getmtime)
    if not cfgs:
        return None, []
    st = UidStore(root, cfgs[-1].split("config_")[1][:-5])
    uids = [json.load(open(f))["uid"] for f in glob.glob(f"{root}/done/*.json")]
    val = st.validate(uids)
    return st, val


# ------------------------------------------------------------------------------------------------ aggregation
class Agg:
    """key -> uid -> metric -> [values over positions/rows]; summaries are means of per-problem means"""

    def __init__(self):
        self.d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def add(self, key, uid, **mets):
        for m, v in mets.items():
            if fin(v):
                self.d[key][uid][m].append(float(v))

    def per_problem(self, key, metric, uids=None):
        out = {}
        for u, mm in self.d.get(key, {}).items():
            if uids is not None and u not in uids:
                continue
            v = mm.get(metric)
            if v:
                out[u] = sum(v) / len(v)
        return out

    def pooled(self, key, metric):
        return [v for mm in self.d.get(key, {}).values() for v in mm.get(metric, [])]


def boot_ci(pp):
    """cluster bootstrap over groups of the mean of per-problem values pp {uid: value}"""
    if len(pp) < 2:
        return None
    G = defaultdict(list)
    for u, v in pp.items():
        G[GROUP[u]].append(v)
    sums = np.array([sum(x) for x in G.values()])
    cnts = np.array([len(x) for x in G.values()])
    ng = len(G)
    if ng not in BOOT_IDX:
        BOOT_IDX[ng] = RNG.integers(0, ng, size=(args.boot, ng))
    idx = BOOT_IDX[ng]
    st = sums[idx].sum(1) / cnts[idx].sum(1)
    return [round(float(np.quantile(st, 0.025)), 6), round(float(np.quantile(st, 0.975)), 6)]


def q(x, p):
    return round(float(np.quantile(np.array(x), p)), 6) if x else None


def summ(agg, key, metric, by_ds=False, dedup=False, quant=True):
    pp = agg.per_problem(key, metric)
    if not pp:
        return None
    out = {"mean": round(sum(pp.values()) / len(pp), 6), "ci95": boot_ci(pp), "n_problems": len(pp),
           "n_groups": len({GROUP[u] for u in pp})}
    if quant:
        pool = agg.pooled(key, metric)
        out.update({"n_rows": len(pool), "p10": q(pool, .1), "p50": q(pool, .5), "p90": q(pool, .9),
                    "p95": q(pool, .95), "p99": q(pool, .99)})
    if by_ds:
        out["by_ds"] = {}
        for d in DSETS:
            sub = {u: v for u, v in pp.items() if DS[u] == d}
            if sub:
                out["by_ds"][d] = {"mean": round(sum(sub.values()) / len(sub), 6), "ci95": boot_ci(sub),
                                   "n_problems": len(sub), "n_groups": len({GROUP[u] for u in sub})}
    if dedup:
        sub = {u: v for u, v in pp.items() if GROUP[u] not in DUP_GROUPS}
        out["dedup"] = {"mean": round(sum(sub.values()) / max(1, len(sub)), 6), "ci95": boot_ci(sub),
                        "n_problems": len(sub)}
    return out


def lg(x, floor=1e-12):
    return math.log(max(x, floor)) if fin(x) else None


# ------------------------------------------------------------------------------------------------ main pass
st, val = load_store(f"f1-f4-f7_{args.mech_tag}")
assert st is not None, "no mechanism store"
A1, A4, A7, A8, AP = Agg(), Agg(), Agg(), Agg(), Agg()
counts = defaultdict(int)
neg = defaultdict(int)
kl_pairs = []  # (kl32, kl64) on fp64 positions
f8_rows = []  # compact per-row records for the F8 conditional-power regression
for u in val["complete"]:
    rows = st.load_rows(u)
    by_pos = defaultdict(list)
    for r in rows:
        by_pos[r["pos"]].append(r)
        counts[r["exp"]] += 1
    for t, rr in by_pos.items():
        prow = [r for r in rr if r["exp"] == "pos"][0]
        AP.add("pos", u, zero_ctrl_max=max(prow["zero_ctrl_rel"]), margin=prow["ref_margin0"])
        for i, v in enumerate(prow["truth_kl_by_depth"]):
            AP.add(("truth_kl", i), u, kl=v, agree=float(prow["truth_agree_by_depth"][i]))
        for i, v in enumerate(prow["upd_norm_by_depth"]):
            AP.add(("upd_rel", i), u, rel=v / max(prow["h_norm_by_depth"][i], 1e-30))
            if MASS:
                AP.add(("upd_rel_nm", i), u, rel=prow["upd_nm_norm_by_depth"][i] / max(prow["h_nm_norm_by_depth"][i],
                                                                                        1e-30))
        margin = prow["ref_margin0"]
        # ---------------- F1
        f1 = [r for r in rr if r["exp"] == "f1"]
        const = {(r["anchor"], r["horizon"]): r for r in f1 if r["predictor"] == "const"}
        for r in f1:
            key = (r["anchor"], r["horizon"], r["predictor"], r["variant"])
            c = const.get((r["anchor"], r["horizon"]))
            A1.add(key, u, rel_err=r["rel_err"], cos=r["cos"],
                   log_mag_ratio=lg(r["mag_ratio"]) if r["predictor"] != "const" else None,
                   corr1=r["corr1_rel_err"], final_rel=r["final_rel_err"], fin_kl=r["fin_kl"],
                   flip=1.0 - float(r["fin_agree"]),
                   beat_hidden=float(r["rel_err"] < c["rel_err"]) if c and r is not c else None,
                   beat_corr=(float(r["corr1_rel_err"] < c["corr1_rel_err"]) if c and r is not c and
                              fin(r["corr1_rel_err"]) and fin(c["corr1_rel_err"]) else None),
                   beat_out=float(r["fin_kl"] < c["fin_kl"]) if c and r is not c else None,
                   log_kl_vs_rand=(lg(r["fin_kl"]) - lg(r["fin_kl_rand_matched"])
                                   if r["fin_kl"] > KL_FLOOR and r["fin_kl_rand_matched"] > KL_FLOOR else None),
                   cos_g2=r["cos_eD_margin_grad"] ** 2 if fin(r.get("cos_eD_margin_grad")) else None)
            if r["fin_kl"] < 0:
                neg["f1"] += 1
            if fin(r.get("fin_kl64")):
                kl_pairs.append((r["fin_kl"], r["fin_kl64"]))
        # ---------------- F4
        f4 = [r for r in rr if r["exp"] == "f4"]
        for i in sorted({r["anchor"] for r in f4}):
            fa = [r for r in f4 if r["anchor"] == i]
            rand = defaultdict(list)
            for r in fa:
                if r["cond"].startswith("rand_s") and fin(r["gain"]):
                    rand[(r["mag"], r["mag_scale"])].append(r)
            for r in fa:
                if r["fin_kl"] < 0:
                    neg["f4"] += 1
                if fin(r.get("fin_kl64")):
                    kl_pairs.append((r["fin_kl"], r["fin_kl64"]))
                if r["cond"] == "zero":
                    A4.add(("zero", i), u, fin_kl=abs(r["fin_kl"]))
                    continue
                sc = r["mag_scale"]
                mg = round(r["mag"], 6) if sc != "actual" else "actual"
                key = (i, r["cond"], mg, sc)
                rr_ = rand.get((r["mag"], sc), [])
                rg = [x["gain"] for x in rr_]
                rk = [x["fin_kl"] for x in rr_]
                amp = r["final_err_abs"] / r["E_in"] if r["E_in"] > 0 else None
                A4.add(key, u, gain=r["gain"], log_gain=lg(r["gain"]), gain_rel=r["gain_rel"], gain_nm=r.get("gain_nm"),
                       cos_e_T=r["cos_e_T"], drift=r["drift_ratio"], antisym=r["antisym"], amp_D=amp,
                       log_amp_D=lg(amp), gain_gt1=float(r["gain"] > 1) if fin(r["gain"]) else None,
                       fin_kl=r["fin_kl"], log_fin_kl=lg(r["fin_kl"]) if r["fin_kl"] > KL_FLOOR else None,
                       flip=1.0 - float(r["fin_agree"]), span_past_T=r["span_past_T"], span_full_T=r["span_full_T"],
                       span_full_e=r["span_full_e"], mass_e=r.get("mass_share_e"), mass_T=r.get("mass_share_T"),
                       mass_eD=r.get("mass_share_eD"), rel_in=r["rel_in"], rel_in_nm=r.get("rel_in_nm"),
                       cos_updnext=r.get("cos_e_updnext"),
                       dlog_gain_vs_rand=(lg(r["gain"]) - sum(lg(x) for x in rg) / len(rg) if rg and fin(r["gain"])
                                          else None),
                       dlog_kl_vs_rand=(lg(r["fin_kl"]) - sum(lg(x) for x in rk) / len(rk)
                                        if rk and r["fin_kl"] > KL_FLOOR and min(rk) > KL_FLOOR else None),
                       log_kl_vs_matched=(lg(r["fin_kl"]) - lg(r["fin_kl_rand_matched"])
                                          if r["fin_kl"] > KL_FLOOR and r["fin_kl_rand_matched"] > KL_FLOOR else None))
                if r.get("krylov"):
                    A4.add(("krylov", i), u, sigma_hi=r["krylov"]["sigma_hi"], sigma_lo=r["krylov"]["sigma_lo"])
                # F8 compact record (one per live row with a defined output)
                if r["E_in"] > 0 and fin(r["final_err_abs"]) and r["final_err_abs"] > 0:
                    f8_rows.append((u, t, i, r["cond"], r["kind"], sc, r["mag"], r["E_in"] / r["h_norm"],
                                    r["final_err_abs"], r["fin_kl"], r["fin_kl_rand_matched"],
                                    r.get("cos_eD_margin_grad"), r["span_full_eD"], r.get("mass_share_eD"), margin,
                                    r["gain"], amp, float(r["fin_agree"])))
        # ---------------- F7
        f7 = [r for r in rr if r["exp"] == "f7"]
        rand7 = defaultdict(list)
        for r in f7:
            if r["cond"].startswith("rand_s"):
                rand7[(r["mag"], r["mag_scale"])].append(r["kl"])
        mb = "m<1" if margin < 1 else ("m1-3" if margin < 3 else "m>=3")
        for r in f7:
            if r["kl"] < 0:
                neg["f7"] += 1
            if fin(r.get("kl64")):
                kl_pairs.append((r["kl"], r["kl64"]))
            if r["cond"] == "zero":
                A7.add("zero", u, kl=abs(r["kl"]))
                continue
            rk = rand7.get((r["mag"], r["mag_scale"]), [])
            cn = r["cond"].rsplit("_a", 1)[0] if r["kind"] == "propagated" else r["cond"]
            key = (cn, round(r["mag"], 6), r["mag_scale"])
            vals = dict(kl=r["kl"], log_kl=lg(r["kl"]) if r["kl"] > KL_FLOOR else None, flip=1.0 - float(r["agree"]),
                        logit_rms=r["logit_rms"], cos_g2=r["cos_margin_grad"] ** 2 if fin(r.get("cos_margin_grad")) else None,
                        dlog_kl_vs_rand=(lg(r["kl"]) - sum(lg(x) for x in rk) / len(rk)
                                         if rk and r["kl"] > KL_FLOOR and min(rk) > KL_FLOOR else None),
                        above_floor=float(r["kl"] > KL_FLOOR))
            A7.add(key, u, **vals)
            A7.add(key + (mb,), u, **vals)

# ------------------------------------------------------------------------------------------------ F8 regression
def f8_analysis(rows):
    """Does the final-error direction add conditional predictive power for log final KL beyond magnitude, depth,
    margin? Group-5-fold CV R^2 of nested OLS models + cluster bootstrap of the paired R^2 gain. Rows: actual
    prediction errors and matched-norm directions at the primary scale, KL above floor."""
    sel = [r for r in rows if r[5] in (PRIM, "actual") and r[9] > KL_FLOOR and fin(r[11])]
    if len(sel) < 200:
        return {"n": len(sel), "note": "too few rows above floor"}
    y = np.array([math.log(r[9]) for r in sel])
    lin = np.array([math.log(r[8]) for r in sel])  # final error norm
    lein = np.array([math.log(max(r[7], 1e-12)) for r in sel])  # input relative magnitude
    anc = np.array([r[2] for r in sel])
    lm = np.array([math.log(max(r[14], 1e-3)) for r in sel])
    cg2 = np.array([r[11] ** 2 for r in sel])
    spn = np.array([r[12] for r in sel])
    ms = np.array([r[13] if fin(r[13]) else 0.0 for r in sel])
    A = np.stack([anc == a for a in sorted(set(anc.tolist()))], 1).astype(float)
    base_in = np.column_stack([np.ones(len(y)), lein, lm, A])
    base_D = np.column_stack([np.ones(len(y)), lin, lm, A])
    dirf = np.column_stack([cg2, spn] + ([ms] if MASS else []))
    models = {"input_mag+depth+margin": base_in, "final_mag+depth+margin": base_D,
              "final_mag+depth+margin+direction": np.column_stack([base_D, dirf]),
              "input_mag+depth+margin+direction": np.column_stack([base_in, dirf])}
    grp = np.array([hash(GROUP[r[0]]) % 5 for r in sel])
    res = {}
    preds = {}
    for name, X in models.items():
        P = np.zeros(len(y))
        for f in range(5):
            tr, te = grp != f, grp == f
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            P[te] = X[te] @ beta
        preds[name] = P
        res[name] = {"cv_r2": round(1 - float(((y - P) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4)}
    # cluster bootstrap of the CV R^2 gain from direction features (final-magnitude model)
    gids = np.array([GROUP[r[0]] for r in sel])
    ug = np.unique(gids)
    pos = {g: np.nonzero(gids == g)[0] for g in ug}
    gains = []
    rng = np.random.default_rng(PLAN["seeds"]["bootstrap"])
    for _ in range(min(args.boot, 500)):
        idx = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        yy = y[idx]
        sst = ((yy - yy.mean()) ** 2).sum()
        r_a = 1 - ((yy - preds["final_mag+depth+margin"][idx]) ** 2).sum() / sst
        r_b = 1 - ((yy - preds["final_mag+depth+margin+direction"][idx]) ** 2).sum() / sst
        gains.append(r_b - r_a)
    res["direction_gain_cv_r2"] = {"mean": round(float(np.mean(gains)), 4),
                                   "ci95": [round(float(np.quantile(gains, .025)), 4),
                                            round(float(np.quantile(gains, .975)), 4)]}
    beta, *_ = np.linalg.lstsq(models["final_mag+depth+margin+direction"], y, rcond=None)
    res["coef_full_fit"] = {"log_final_err": round(float(beta[1]), 3), "log_margin": round(float(beta[2]), 3),
                            "cos2_margin_grad": round(float(beta[-dirf.shape[1]]), 3),
                            "span_energy_eD": round(float(beta[-dirf.shape[1] + 1]), 3)}
    res["n_rows"] = len(sel)
    res["n_problems"] = len({r[0] for r in sel})
    # matched-norm direction effect at the output: actual eD direction vs random at the same final norm
    d = np.array([math.log(r[9]) - math.log(r[10]) for r in sel if r[10] > KL_FLOOR])
    res["log_kl_actual_over_matched_random"] = {"median": round(float(np.median(d)), 3),
                                                "p10": round(float(np.quantile(d, .1)), 3),
                                                "p90": round(float(np.quantile(d, .9)), 3), "n": int(d.size)}
    # descriptive quadrants: backbone amplification to D (amp_D) x output sensitivity per unit relative final error
    amp = np.array([r[16] for r in sel])
    hn_rel = np.array([r[8] for r in sel])
    sens = np.array([r[9] for r in sel]) / np.maximum(hn_rel ** 2, 1e-30)
    ta, ts = float(np.median(amp)), float(np.median(sens))
    kinds = defaultdict(lambda: np.zeros(4))
    for r, a_, s_ in zip(sel, amp, sens):
        kinds[r[4]][(a_ > ta) * 2 + (s_ > ts)] += 1
    res["quadrants"] = {"thresholds_fit_median": {"amp_D": round(ta, 4), "kl_per_err2": ts},
                        "labels": ["low-amp/low-sens", "low-amp/high-sens", "high-amp/low-sens", "high-amp/high-sens"],
                        "share_by_kind": {k: [round(float(x / v.sum()), 3) for x in v] for k, v in kinds.items()}}
    # rank reversals at a FIXED input magnitude: same (uid, pos, anchor, mag, scale), different injected directions.
    # A pair is discordant when the direction with the larger final hidden error has the smaller final KL.
    # Only pairs whose final errors differ by >=10% are counted; "strong" = final error >=2x larger but KL >=2x smaller.
    blk = defaultdict(list)
    for r in sel:
        if r[4] != "actual":
            blk[(r[0], r[1], r[2], r[6], r[5])].append((r[8], r[9]))
    per_u = defaultdict(lambda: [0, 0, 0])
    by_anchor = defaultdict(lambda: [0, 0, 0])
    for (u, _, i, _, _), lst in blk.items():
        if len(lst) < 2:
            continue
        a = np.array(lst)
        fe, kl = a[:, 0][:, None], a[:, 1][:, None]
        rf, rk = fe / fe.T, kl / kl.T
        iu = np.triu_indices(len(lst), 1)
        rf, rk = rf[iu], rk[iu]
        valid = (rf >= 1.1) | (rf <= 1 / 1.1)
        disc = valid & (np.log(rf) * np.log(rk) < 0)
        strong = ((rf >= 2) & (rk <= 0.5)) | ((rf <= 0.5) & (rk >= 2))
        for acc in (per_u[u], by_anchor[i]):
            acc[0] += int(valid.sum())
            acc[1] += int(disc.sum())
            acc[2] += int(strong.sum())
    us = [u for u, v in per_u.items() if v[0] > 0]
    if us:
        fr = {u: per_u[u][1] / per_u[u][0] for u in us}
        st_ = {u: per_u[u][2] / per_u[u][0] for u in us}
        res["rank_reversal_fixed_input_mag"] = {
            "n_pairs": int(sum(per_u[u][0] for u in us)), "n_problems": len(us),
            "discordant_frac": {"mean": round(sum(fr.values()) / len(fr), 4), "ci95": boot_ci(fr)},
            "strong_reversal_frac": {"mean": round(sum(st_.values()) / len(st_), 4), "ci95": boot_ci(st_)},
            "by_anchor": {str(i): {"n_pairs": v[0], "discordant_frac": round(v[1] / max(1, v[0]), 4),
                                   "strong_frac": round(v[2] / max(1, v[0]), 4)} for i, v in sorted(by_anchor.items())},
            "note": "pairs of different injected directions at the same uid/pos/anchor/input magnitude/scale, KL above "
                    "floor, final hidden errors differing by >=10%"}
    return res


# ------------------------------------------------------------------------------------------------ outputs
def keys_of(agg):
    return sorted(agg.d.keys(), key=str)


out = {"model": M, "D": D, "primary_scale": PRIM, "kl_floor": KL_FLOOR, "store_validation":
       {k: (len(v) if isinstance(v, list) else v) for k, v in val.items()}, "row_counts": dict(counts), "negative_kl_rows": dict(neg),
       "n_dup_groups_in_split": len(DUP_GROUPS)}
if kl_pairs:
    a = np.array(kl_pairs)
    out["kl_fp32_vs_fp64"] = {"n": len(a), "max_abs_diff": float(np.abs(a[:, 0] - a[:, 1]).max()),
                              "p99_abs_diff": float(np.quantile(np.abs(a[:, 0] - a[:, 1]), .99)),
                              "neg_fp32": int((a[:, 0] < 0).sum()), "neg_fp64": int((a[:, 1] < 0).sum()),
                              "min_fp64": float(a[:, 1].min())}
out["pos"] = {"zero_ctrl_max": summ(AP, "pos", "zero_ctrl_max"),
              "truth_kl_by_depth": {i: summ(AP, ("truth_kl", i), "kl", quant=False) for i in range(D + 1)},
              "truth_agree_by_depth": {i: summ(AP, ("truth_kl", i), "agree", quant=False) for i in range(D + 1)},
              "upd_rel_by_depth": {i: summ(AP, ("upd_rel", i), "rel") for i in range(D)},
              "upd_rel_nm_by_depth": {i: summ(AP, ("upd_rel_nm", i), "rel") for i in range(D)} if MASS else None}
F1 = {}
for key in keys_of(A1):
    a, k, p, var = key
    F1[f"a{a}|k{k}|{p}|{var}"] = {m: summ(A1, key, m, by_ds=(var == "est" and k == 1), dedup=(var == "est" and k == 1),
                                         quant=m in ("rel_err", "fin_kl"))
                                  for m in ("rel_err", "cos", "log_mag_ratio", "corr1", "final_rel", "fin_kl", "flip",
                                            "beat_hidden", "beat_corr", "beat_out", "log_kl_vs_rand", "cos_g2")}
out["F1"] = F1
F4 = {}
for key in keys_of(A4):
    if key[0] in ("zero", "krylov"):
        F4[str(key)] = {m: summ(A4, key, m) for m in ("fin_kl", "sigma_hi", "sigma_lo")}
        continue
    i, c, mg, sc = key
    main = sc in (PRIM, "actual") and (mg in (0.01, 0.1, "actual"))
    F4[f"a{i}|{c}|{mg}|{sc}"] = {m: summ(A4, key, m, by_ds=main and m in ("log_gain", "dlog_gain_vs_rand"),
                                         dedup=main and m == "log_gain",
                                         quant=m in ("gain", "fin_kl", "amp_D", "gain_rel", "gain_nm"))
                                 for m in ("gain", "log_gain", "gain_rel", "gain_nm", "gain_gt1", "cos_e_T", "drift",
                                           "antisym", "amp_D", "log_amp_D", "fin_kl", "log_fin_kl", "flip",
                                           "span_past_T", "span_full_T", "span_full_e", "mass_e", "mass_T", "mass_eD",
                                           "rel_in", "rel_in_nm", "cos_updnext", "dlog_gain_vs_rand",
                                           "dlog_kl_vs_rand", "log_kl_vs_matched")}
out["F4"] = F4
F7 = {}
for key in keys_of(A7):
    if key == "zero":
        F7["zero"] = summ(A7, key, "kl")
        continue
    name = "|".join(str(x) for x in key)
    main = len(key) == 3 and key[2] == PRIM and key[1] in (0.01, 0.1)
    F7[name] = {m: summ(A7, key, m, by_ds=main and m in ("log_kl", "flip"), dedup=main and m == "log_kl",
                        quant=m in ("kl", "logit_rms"))
                for m in ("kl", "log_kl", "flip", "logit_rms", "cos_g2", "dlog_kl_vs_rand", "above_floor")}
out["F7"] = F7
out["F8"] = f8_analysis(f8_rows)


# ------------------------------------------------------------------------------------------------ Krylov (jacobian tier)
stj, valj = load_store("f4-f7_jac")
if stj is not None:
    K = Agg()
    for u in valj["complete"]:
        for r in stj.load_rows(u):
            if r["exp"] == "f4" and r["cond"] in ("kry_hi", "kry_lo") and r["mag_scale"] == PRIM:
                kr = r["krylov"]
                K.add((r["anchor"], r["cond"], round(r["mag"], 6)), u, sigma_hi=kr["sigma_hi"], sigma_lo=kr["sigma_lo"],
                      adjoint=kr["adjoint_rel_err"], gain=r["gain"], amp_D=r["final_err_abs"] / r["E_in"],
                      fin_kl=r["fin_kl"], cos_updnext=r["cos_e_updnext"], span_full_e=r["span_full_e"],
                      mass_e=r.get("mass_share_e"), cos_g_D=r.get("cos_eD_margin_grad"))
            if r["exp"] == "f4" and r["cond"].startswith("rand_s") and r["mag_scale"] == PRIM:
                K.add((r["anchor"], "rand", round(r["mag"], 6)), u, gain=r["gain"], amp_D=r["final_err_abs"] / r["E_in"],
                      fin_kl=r["fin_kl"], cos_updnext=r["cos_e_updnext"], span_full_e=r["span_full_e"],
                      mass_e=r.get("mass_share_e"))
            if r["exp"] == "f7" and r["mag_scale"] == PRIM and r["cond"] != "zero":
                cn = r["cond"].rsplit("_a", 1)[0] if r["kind"] == "propagated" else r["cond"]
                K.add(("f7", cn, round(r["mag"], 6)), u, kl=r["kl"], flip=1.0 - float(r["agree"]))
    out["krylov"] = {"|".join(str(x) for x in key): {m: summ(K, key, m, quant=m in ("gain", "sigma_hi", "fin_kl", "kl"))
                                                     for m in ("sigma_hi", "sigma_lo", "adjoint", "gain", "amp_D",
                                                               "fin_kl", "cos_updnext", "span_full_e", "mass_e",
                                                               "cos_g_D", "kl", "flip")}
                     for key in keys_of(K)}
    out["krylov_validation"] = {k: (len(v) if isinstance(v, list) else v) for k, v in valj.items()}
    # stability of the high-gain direction across contexts (saved vectors): |cos| between kry_hi of different
    # positions (same anchor), within vs across problems, vs the random-direction baseline 1/sqrt(H)
    try:
        from safetensors.torch import load_file
        import torch
        V = defaultdict(list)
        for u in valj["complete"]:
            rows = stj.load_rows(u)
            _, vp, _ = stj.paths(u)
            if not os.path.exists(vp):
                continue
            vec = load_file(vp)
            blk = defaultdict(list)
            for r in rows:
                if r["exp"] == "f4":
                    blk[(r["pos"], r["anchor"])].append(r)
            for (t, i), rr in blk.items():
                kk = f"f4/{t}/{i}/E_in"
                if kk not in vec:
                    continue
                for qi, r in enumerate(rr):
                    if r["cond"] in ("kry_hi", "kry_lo") and abs(r["mag"] - 0.1) < 1e-9 and r["mag_scale"] == PRIM:
                        v = vec[kk][qi].float()
                        V[(i, r["cond"])].append((u, t, v / v.norm()))
        stab = {}
        for (i, c), lst in V.items():
            X = torch.stack([v for _, _, v in lst])
            C = (X @ X.T).abs()
            us = [u for u, _, _ in lst]
            same = [float(C[a, b]) for a in range(len(us)) for b in range(a + 1, len(us)) if us[a] == us[b]]
            diff = [float(C[a, b]) for a in range(len(us)) for b in range(a + 1, len(us)) if us[a] != us[b]]
            stab[f"a{i}|{c}"] = {"n_vectors": len(lst), "abs_cos_same_problem_median": q(same, .5),
                                 "abs_cos_cross_problem_median": q(diff, .5), "abs_cos_cross_p90": q(diff, .9),
                                 "random_baseline": round(math.sqrt(2 / math.pi) / math.sqrt(X.shape[1]), 5)}
        out["krylov_stability"] = stab
    except Exception as ex:  # vectors are optional
        out["krylov_stability"] = {"error": repr(ex)}

# ------------------------------------------------------------------------------------------------ precision audit
stp, valp = load_store("precision_prec")
if stp is not None:
    P = Agg()
    for u in valp["complete"]:
        for r in stp.load_rows(u):
            cb = "ctx<512" if r["ctx_len"] < 512 else ("ctx512-2048" if r["ctx_len"] < 2048 else "ctx>=2048")
            for i in range(D + 1):
                for key in ((i,), (i, cb)):
                    P.add(("acc",) + key, u, state_rel=r["acc_state_rel"][i], kl64=r["acc_kl64"][i],
                          agree=float(r["acc_agree"][i]), cast=r["cast_rel"][i],
                          kl_absdiff=abs(r["acc_kl32"][i] - r["acc_kl64"][i]))
            for i in range(D):
                for key in ((i,), (i, cb)):
                    P.add(("local",) + key, u, local=r["local_rel"][i], ctx_local=r["ctx_local_rel"][i],
                          upd=r["upd32_rel"][i], **{f"zero_R{R}": v[i] for R, v in r["zero_ctrl_bf16"].items()})
            P.add(("readout",), u, local_kl64=r["local_readout_kl64"], local_agree=float(r["local_readout_agree"]),
                  acc_kl64=r["acc_kl64"][D], acc_agree=float(r["acc_agree"][D]))
    out["precision"] = {"|".join(str(x) for x in key): {m: summ(P, key, m) for m in
                                                       ("state_rel", "kl64", "agree", "cast", "kl_absdiff", "local",
                                                        "ctx_local", "upd", "zero_R1", "zero_R64", "zero_R256",
                                                        "local_kl64", "local_agree", "acc_kl64", "acc_agree")
                                                       if P.per_problem(key, m)}
                        for key in keys_of(P)}
    out["precision_validation"] = {k: (len(v) if isinstance(v, list) else v) for k, v in valp.items()}

# ------------------------------------------------------------------------------------------------ bf16 confirmation
sb, vb = load_store("f4-f7_bf16conf")
sf, vf = load_store("f4-f7_fp32conf")
if sb is not None and sf is not None:
    KEYS = ("pos", "exp", "anchor", "cond", "mag", "mag_scale")
    B = Agg()
    nb = nf = nm = 0
    for u in set(vb["complete"]) & set(vf["complete"]):
        rb, rf = sb.load_rows(u), sf.load_rows(u)
        nb += len(rb)
        nf += len(rf)
        fi = {tuple(r.get(k) for k in KEYS): r for r in rf if not str(r.get("cond", "")).startswith("prederr")}
        for r in rb:
            if str(r.get("cond", "")).startswith("prederr") or r["exp"] == "pos":
                continue
            g = fi.get(tuple(r.get(k) for k in KEYS))
            if g is None:
                continue
            nm += 1
            if r["cond"] == "zero":
                B.add((r["exp"], "zero"), u, kl=abs(r["fin_kl"] if r["exp"] == "f4" else r["kl"]))
                continue
            key = (r["exp"], r.get("anchor", D), round(r["mag"], 6), r["mag_scale"])
            if r["exp"] == "f4":
                B.add(key, u, log_gain_ratio=lg(r["gain"]) - lg(g["gain"]) if fin(r["gain"]) and fin(g["gain"]) else None,
                      cast_cos=r["cast_cos"], cast_rel=r["cast_rel_err"], rel_in_post=r["rel_in"],
                      flip_mismatch=float(r["fin_agree"] != g["fin_agree"]),
                      log_kl_ratio=(lg(r["fin_kl"]) - lg(g["fin_kl"]) if r["fin_kl"] > KL_FLOOR and g["fin_kl"] > KL_FLOOR
                                    else None))
            else:
                B.add(key, u, log_kl_ratio=(lg(r["kl"]) - lg(g["kl"]) if r["kl"] > KL_FLOOR and g["kl"] > KL_FLOOR
                                            else None), flip_mismatch=float(r["agree"] != g["agree"]),
                      cast_cos=r["cast_cos"])
    out["bf16_confirmation"] = {"rows_bf16": nb, "rows_fp32": nf, "matched": nm,
                                "cells": {"|".join(str(x) for x in key): {m: summ(B, key, m) for m in
                                                                         ("log_gain_ratio", "log_kl_ratio", "flip_mismatch",
                                                                          "cast_cos", "cast_rel", "rel_in_post", "kl")
                                                                         if B.per_problem(key, m)}
                                          for key in keys_of(B)}}

os.makedirs(f"{args.outdir}/F1", exist_ok=True)
fn = f"{args.outdir}/phaseA_{M}.json"
json.dump(out, open(fn, "w"), indent=1, default=str)
print("wrote", fn, "rows", dict(counts), "F8 rows", len(f8_rows))
