"""corrop-v2 aggregation of window-rollout rows (scripts/corrop_window.py stores) into compact public JSON.

  win     per (model, split, window a:W, method, K): KL mean/median/P90/P95/P99, top1 mismatch, threshold
          violation rates, end hidden error, observable residual, rounds-to-quality per position, cost, context buckets
          (K rounds, C = K*W + extra calls); paired group-bootstrap of (method - reference) mean KL and mismatch.
  nonlin  nonlinearity / state-dependence diagnostics of the actual corrections T(x,c) by depth bin and round.
  stride  sliding-commit schedules (C5): per (schedule, method) rounds (latency proxy), backbone evals (incl. extra
          calls), KL / mismatch / violation rates, per-segment committed hidden error, adaptive rounds histogram;
          paired group-bootstrap vs --ref method on the same schedule and vs --ref_sched schedule of the same method.
  pair    C6 LODO: same method name, --exp (e.g. leave-dataset-out profile) vs --exp_ref (in-distribution profile) on the
          identical positions; paired group-bootstrap of mean KL / mismatch differences (windows per K; stride final).
  check   C0 correctness: grouped-vs-serial relative error, same-batch zero control, finite-prefix violations and
          method errors per model (rows written by scripts/corrop_window.py --check).

python analysis/corrop_report.py win --exp c1_main --split cal --out results/corrop/C1/win_cal.json
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["win", "nonlin", "stride", "check", "pair"])
ap.add_argument("--exp", required=True, help="store name(s) <exp>_<tag> (comma) merged")
ap.add_argument("--split", default="cal")
ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory")
ap.add_argument("--ref", default="jac", help="paired reference method")
ap.add_argument("--ref_sched", default="", help="stride: paired reference schedule (same method)")
ap.add_argument("--methods", default="", help="restrict methods")
ap.add_argument("--exp_ref", default="", help="pair: reference store(s) (e.g. in-distribution profile run) compared with --exp "
                "on identical (uid,pos[,window|schedule],method)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--ns", default="v2", help="store namespace under $LF_RAW/corrop (v3: --split is <data>_<split>, e.g. old_cal)")
ap.add_argument("--taus", default="1e-4,1e-3,1e-2")
ap.add_argument("--floor", type=float, default=1e-4, help="nonlin: drop samples with ||c||/||x|| below")
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
TAUS = [float(x) for x in args.taus.split(",")]


def rows(model, kind):
    out = []
    for e in args.exp.split(","):
        root = f"{RAW}/corrop/{args.ns}/{args.split}/{model}/{e}"
        for mf in glob.glob(f"{root}/done/*.json"):
            rp = f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"
            for l in open(rp):
                r = json.loads(l)
                if r["exp"] == kind:
                    out.append(r)
    return out


def q(v, p):
    return float(np.quantile(v, p)) if len(v) else None


def boot_mean_diff(groups, vals_m, vals_r, B, seed):
    """paired cluster bootstrap over problem groups of mean(m - r); vals indexed like groups"""
    G = defaultdict(list)
    for g, a, b in zip(groups, vals_m, vals_r):
        G[g].append(a - b)
    keys = sorted(G)
    sums = np.array([sum(G[k]) for k in keys])
    cnts = np.array([len(G[k]) for k in keys])
    rng = np.random.default_rng(seed)
    est = sums.sum() / cnts.sum()
    bs = []
    for _ in range(B):
        idx = rng.integers(0, len(keys), len(keys))
        bs.append(sums[idx].sum() / cnts[idx].sum())
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else None
    return {"mean": float(est), "ci95": ci,
            "n_groups": len(keys), "n": int(cnts.sum())}


def win_report(model):
    R = rows(model, "win")
    if not R:
        return None
    meths = sorted({r["method"] for r in R})
    if args.methods:
        meths = [m for m in meths if m in args.methods.split(",")]
    by = defaultdict(dict)  # (a,W) -> method -> {(uid,pos): row}
    for r in R:
        if r["method"] in meths:
            by[(r["a"], r["W"])].setdefault(r["method"], {})[(r["uid"], r["pos"])] = r
    out = {}
    for (a, W), mm in sorted(by.items()):
        wk = f"a{a}w{W}"
        out[wk] = {}
        ref = mm.get(args.ref, {})
        for m, rr in sorted(mm.items()):
            keys = sorted(rr)
            K1 = len(rr[keys[0]]["kl"])
            ent = {"n": len(keys), "kind": rr[keys[0]].get("kind"), "online": rr[keys[0]].get("online"),
                   "errors": sum(1 for k in keys if rr[k]["errors"]), "K": {}}
            xc = np.mean([rr[k]["extra_calls"] for k in keys])
            for K in range(K1):
                kl = np.array([max(rr[k]["kl"][K], 0.0) for k in keys])
                ag = np.array([rr[k]["agree"][K] for k in keys], dtype=float)
                ee = np.array([rr[k]["end_err"][K] for k in keys])
                d = {"kl_mean": float(kl.mean()), "kl_med": q(kl, .5), "kl_p90": q(kl, .9), "kl_p95": q(kl, .95),
                     "kl_p99": q(kl, .99), "mismatch": float(1 - ag.mean()),
                     "viol": {f"{t:g}": float((kl > t).mean()) for t in TAUS},
                     "end_err_med": q(ee, .5), "end_err_p90": q(ee, .9),
                     "prefix_mean": float(np.mean([rr[k]["prefix"][K] for k in keys])),
                     "evals": K * W + (xc * K / max(K1 - 1, 1) if K else 0)}
                if K < K1 - 1 and rr[keys[0]].get("res_max"):
                    d["res_max_med"] = q([rr[k]["res_max"][K] for k in keys], .5)
                if ref and m != args.ref and K > 0:
                    common = [k for k in keys if k in ref]
                    grp = [rr[k]["group"] for k in common]
                    d["vs_ref_kl"] = boot_mean_diff(grp, [max(rr[k]["kl"][K], 0) for k in common],
                                                    [max(ref[k]["kl"][K], 0) for k in common], args.boot, K)
                    d["vs_ref_mismatch"] = boot_mean_diff(grp, [1 - rr[k]["agree"][K] for k in common],
                                                          [1 - ref[k]["agree"][K] for k in common], args.boot, K + 7)
                ent["K"][K] = d
            # rounds to quality: first K with KL<=tau and agree, per position (K1 = not reached within budget)
            for t in TAUS:
                need = []
                for k in keys:
                    r = rr[k]
                    kk = next((K for K in range(K1) if max(r["kl"][K], 0) <= t and r["agree"][K]), K1)
                    need.append(kk)
                need = np.array(need)
                ent[f"rounds_to_{t:g}"] = {"mean_capped": float(need.mean()), "med": float(np.median(need)),
                                           "reached_frac": float((need < K1).mean()),
                                           "hist": np.bincount(need, minlength=K1 + 1).tolist()}
            # context buckets (plan: <512, 512-2047, >=2048): rounds-to-1e-3 and mean KL per round
            bk = defaultdict(list)
            for k in keys:
                c = rr[k].get("ctx")
                if c is not None:
                    bk["<512" if c < 512 else ("512-2047" if c < 2048 else ">=2048")].append(k)
            ent["by_ctx"] = {}
            for b, kk in sorted(bk.items()):
                need = [next((K for K in range(K1) if max(rr[k]["kl"][K], 0) <= 1e-3 and rr[k]["agree"][K]), K1)
                        for k in kk]
                ent["by_ctx"][b] = {"n": len(kk), "rounds_to_0.001": float(np.mean(need)),
                                    "kl_mean": [float(np.mean([max(rr[k]["kl"][K], 0) for k in kk])) for K in range(K1)],
                                    "mismatch": [float(1 - np.mean([rr[k]["agree"][K] for k in kk])) for K in range(K1)]}
            out[wk][m] = ent
    return out


def nonlin_report(model):
    R0 = rows(model, "nonlin")
    if not R0:
        return None
    R = [r for r in R0 if r["c_rel"] > args.floor]  # corrections at the fp32 roundoff floor are noise
    D = max(r["depth"] for r in R) + 1
    bins = {"early": lambda i: i < max(2, D // 3), "mid": lambda i: max(2, D // 3) <= i < 2 * D // 3,
            "late": lambda i: i >= 2 * D // 3}
    fields = ["c_rel", "T_over_c", "cos_T_c", "alpha_T_c", "perp_T_c", "lin_err_x", "lin_err_h", "lin_err_mid",
              "fd_eps_disc", "Jx_over_c", "cos_Jx_T", "state_dep", "rand_gain", "rand_vs_actual_gain",
              "cos_T_step", "cos_c_step"]
    out = {"n_total": len(R0), "n_floor_dropped": len(R0) - len(R)}
    for k in (0, 1):
        for bn, f in bins.items():
            sub = [r for r in R if r["k"] == k and f(r["depth"])]
            if not sub:
                continue
            e = {"n": len(sub)}
            for fl in fields:
                v = np.array([r[fl] for r in sub], dtype=float)
                e[fl] = [q(v, .1), q(v, .5), q(v, .9)]
            for s in ("0.25", "0.5", "2.0", "-1.0"):
                for fl in ("gain_ratio", "cos", "lin_err"):
                    v = np.array([r["scale"][s][fl] for r in sub], dtype=float)
                    e[f"scale{s}_{fl}"] = [q(v, .1), q(v, .5), q(v, .9)]
            e["frac_alpha_neg"] = float(np.mean([r["alpha_T_c"] < 0 for r in sub]))
            out[f"k{k}|{bn}"] = e
    return out


def stride_report(model):
    R = rows(model, "stride")
    if not R:
        return None
    by = defaultdict(dict)  # (sched, method) -> {(uid,pos): row}
    for r in R:
        by[(r["schedule"], r["method"])][(r["uid"], r["pos"])] = r
    out = {}
    for (sc, m), rr in sorted(by.items()):
        keys = sorted(rr)
        kl = np.array([max(rr[k]["kl"], 0.0) for k in keys])
        ag = np.array([rr[k]["agree"] for k in keys], dtype=float)
        rd = np.array([rr[k]["rounds"] for k in keys], dtype=float)
        ev = np.array([rr[k]["evals"] for k in keys], dtype=float)
        se = np.array([rr[k]["seg_err"] for k in keys])
        d = {"n": len(keys), "segs": rr[keys[0]]["segs"], "rounds_mean": float(rd.mean()), "rounds_p90": q(rd, .9),
             "evals_mean": float(ev.mean()), "kl_mean": float(kl.mean()), "kl_med": q(kl, .5), "kl_p90": q(kl, .9),
             "kl_p99": q(kl, .99), "mismatch": float(1 - ag.mean()),
             "viol": {f"{t:g}": float((kl > t).mean()) for t in TAUS},
             "seg_err_med": [q(se[:, j], .5) for j in range(se.shape[1])],
             "seg_err_p90": [q(se[:, j], .9) for j in range(se.shape[1])],
             "eD_med": q([rr[k]["eD"] for k in keys], .5)}
        if any(sg[2] is not None for sg in rr[keys[0]]["segs"]):
            sk = np.array([rr[k]["seg_k"] for k in keys])
            d["seg_k_mean"] = sk.mean(0).tolist()
        for lab, refkey in (("vs_ref_method", (sc, args.ref)), ("vs_ref_sched", (args.ref_sched, m))):
            ref = by.get(refkey)
            if ref and refkey != (sc, m):
                common = [k for k in keys if k in ref]
                grp = [rr[k]["group"] for k in common]
                d[lab + "_kl"] = boot_mean_diff(grp, [max(rr[k]["kl"], 0) for k in common],
                                                [max(ref[k]["kl"], 0) for k in common], args.boot, 3)
                d[lab + "_mismatch"] = boot_mean_diff(grp, [1 - rr[k]["agree"] for k in common],
                                                      [1 - ref[k]["agree"] for k in common], args.boot, 5)
        out[f"{sc}|{m}"] = d
    return out


def pair_report(model):
    def load(exps, kind):
        out = {}
        for e in exps.split(","):
            root = f"{RAW}/corrop/{args.ns}/{args.split}/{model}/{e}"
            for mf in glob.glob(f"{root}/done/*.json"):
                for l in open(f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"):
                    r = json.loads(l)
                    if r["exp"] == kind and (not args.methods or r["method"] in args.methods.split(",")):
                        key = (f"a{r['a']}w{r['W']}" if kind == "win" else r["schedule"], r["method"], r["uid"], r["pos"])
                        out[key] = r
        return out
    res = {}
    for kind in ("win", "stride"):
        A, B = load(args.exp, kind), load(args.exp_ref, kind)
        cells = sorted({k[:2] for k in A if k in B})
        for cell in cells:
            ks = [k for k in A if k[:2] == cell and k in B]
            grp = [A[k]["group"] for k in ks]
            if kind == "win":
                ent = {"n": len(ks), "K": {}}
                for K in range(1, len(A[ks[0]]["kl"])):
                    a = [max(A[k]["kl"][K], 0) for k in ks]
                    b = [max(B[k]["kl"][K], 0) for k in ks]
                    ent["K"][K] = {"kl_lodo": float(np.mean(a)), "kl_ref": float(np.mean(b)),
                                   "d_kl": boot_mean_diff(grp, a, b, args.boot, K),
                                   "d_mismatch": boot_mean_diff(grp, [1 - A[k]["agree"][K] for k in ks],
                                                                [1 - B[k]["agree"][K] for k in ks], args.boot, K + 7)}
            else:
                a = [max(A[k]["kl"], 0) for k in ks]
                b = [max(B[k]["kl"], 0) for k in ks]
                ent = {"n": len(ks), "kl_lodo": float(np.mean(a)), "kl_ref": float(np.mean(b)),
                       "d_kl": boot_mean_diff(grp, a, b, args.boot, 3),
                       "d_mismatch": boot_mean_diff(grp, [1 - A[k]["agree"] for k in ks],
                                                    [1 - B[k]["agree"] for k in ks], args.boot, 5)}
            res[f"{kind}|{cell[0]}|{cell[1]}"] = ent
    return res or None


def check_report(model):
    P, C = rows(model, "pos"), rows(model, "check")
    if not P and not C:
        return None
    gs = [v for r in P for v in r.get("group_vs_serial_rel", [])]
    zc = [v for r in P for v in r.get("zero_ctrl_rel", [])]
    pv = defaultdict(int)
    er = defaultdict(int)
    for r in C:
        for m, v in (r.get("prefix_violations") or {}).items():
            pv[m] += 1 if v else 0
        for m, v in (r.get("errors") or {}).items():
            er[m] += 1 if v else 0
    return {"n_positions": len(P), "n_check_windows": len(C),
            "group_vs_serial_rel": {"max": max(gs) if gs else None, "med": q(gs, .5)},
            "zero_ctrl_rel": {"max": max(zc) if zc else None, "med": q(zc, .5)},
            "prefix_violation_windows": dict(pv), "error_windows": dict(er)}


res = {"what": args.what, "exp": args.exp, "exp_ref": args.exp_ref, "split": args.split, "ref": args.ref, "boot": args.boot, "models": {}}
for m in args.models.split(","):
    rep = {"win": win_report, "nonlin": nonlin_report, "stride": stride_report, "check": check_report, "pair": pair_report}[args.what](m)
    if rep is not None:
        res["models"][m] = rep
        print(m, "ok", len(rep))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print("wrote", args.out)
