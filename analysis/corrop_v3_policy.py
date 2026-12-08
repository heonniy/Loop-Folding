"""corrop-v3 V4/V5: static Pareto menu, oracle per-position headroom and real (observable) adaptive policies.

Input: stride rows (exp=stride) of scripts/corrop_v3_window.py runs (schedules incl. selected-depth paths and online
adaptive '~t' schedules). Every (schedule, method) pair is a menu item with per-position rounds (latency proxy), evals
and KL / top-1 agreement vs native depth D.
  static   per item: mean rounds / evals, KL mean / P90, mismatch, violation rate KL > tau; Pareto set over (rounds, KL)
  oracle   per position: the cheapest item (rounds, then evals) with KL <= tau (fallback: lowest-KL item) — NOT
           deployable (uses the reference); headroom = oracle mean rounds vs the cheapest static item with viol <= v
  adaptive items whose schedule name starts with 'a' (online residual stopping, observable only) are reported as real
           policies on the same footing.
Paired group bootstrap (problem group) for mean KL / rounds differences of chosen items vs a reference item.

python analysis/corrop_v3_policy.py --split fresh_policy --exp v4_policy --out results/corrop_v3/V4/policy_fresh_policy.json
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--exp", required=True)
ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory")
ap.add_argument("--taus", default="1e-3,3e-3,1e-2")
ap.add_argument("--viol", type=float, default=0.05)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--pairs", default="", help="model=item=refItem;... paired bootstrap rows (items are schedule|method; '=' separator because methods contain ':')")
ap.add_argument("--cascades", default="", help="model=A>B=mode[=theta];...  confidence cascade on A's OBSERVABLE own "
                "top-1/top-2 log-prob margin (self_margin): keep A if self_margin >= theta else B. mode 'cont' = B continues "
                "A's computation (fallback cost = B), 'restart' = fallback cost A + B. Without theta: curve over A's margin "
                "quantiles and the frozen choice theta* = largest exit fraction with mean KL <= --cas_slack x KL(B).")
ap.add_argument("--cas_slack", type=float, default=1.25)
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
TAUS = [float(t) for t in args.taus.split(",")]


def load(model):
    rows = []
    for e in args.exp.split(","):
        root = f"{RAW}/corrop/v3/{args.split}/{model}/{e}"
        for mf in glob.glob(f"{root}/done/*.json"):
            for l in open(f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"):
                if '"exp": "stride"' in l:
                    rows.append(json.loads(l))
    return rows


def boot(groups, diffs, B):
    g2 = defaultdict(list)
    for g, d in zip(groups, diffs):
        g2[g].append(d)
    keys = list(g2)
    rng = random.Random(0)
    ms = []
    for _ in range(B):
        s = [rng.choice(keys) for _ in keys]
        v = [x for k in s for x in g2[k]]
        ms.append(float(np.mean(v)))
    return [float(np.quantile(ms, .025)), float(np.quantile(ms, .975))]


out = {"split": args.split, "exp": args.exp, "taus": TAUS, "viol": args.viol, "models": {}}
for model in args.models.split(","):
    R = load(model)
    if not R:
        continue
    by = defaultdict(dict)  # (uid,pos) -> item -> row
    grp = {}
    for r in R:
        key = (r["uid"], r["pos"])
        item = f"{r['schedule']}|{r['method']}"
        by[key][item] = r
        grp[key] = r.get("group", r["uid"])
    items = sorted({i for v in by.values() for i in v})
    keys = [k for k in by if all(i in by[k] for i in items)]
    M = {"n_positions": len(keys), "n_groups": len({grp[k] for k in keys}), "items": {}}
    for it in items:
        kl = np.array([by[k][it]["kl"] for k in keys])
        ag = np.array([by[k][it]["agree"] for k in keys], dtype=float)
        ro = np.array([by[k][it]["rounds"] for k in keys], dtype=float)
        ev = np.array([by[k][it]["evals"] for k in keys], dtype=float)
        M["items"][it] = {"rounds": float(ro.mean()), "rounds_p90": float(np.quantile(ro, .9)), "evals": float(ev.mean()),
                          "kl_mean": float(kl.mean()), "kl_p90": float(np.quantile(kl, .9)), "mismatch": float(1 - ag.mean()),
                          "viol": {str(t): float((kl > t).mean()) for t in TAUS},
                          "adaptive": it.split("|")[0].startswith("a")}
    # Pareto over (rounds, kl_mean)
    pts = sorted(M["items"].items(), key=lambda kv: (kv[1]["rounds"], kv[1]["kl_mean"]))
    par, best = [], float("inf")
    for it, e in pts:
        if e["kl_mean"] < best - 1e-15:
            par.append(it)
            best = e["kl_mean"]
    M["pareto_rounds_kl"] = par
    # oracle headroom (static, non-adaptive items only)
    stat = [i for i in items if not M["items"][i]["adaptive"]]
    M["oracle"] = {}
    for t in TAUS:
        ro, ev, kl, chosen = [], [], [], defaultdict(int)
        for k in keys:
            ok = [i for i in stat if by[k][i]["kl"] <= t]
            if ok:
                c = min(ok, key=lambda i: (by[k][i]["rounds"], by[k][i]["evals"]))
            else:
                c = min(stat, key=lambda i: by[k][i]["kl"])
            chosen[c] += 1
            ro.append(by[k][c]["rounds"]); ev.append(by[k][c]["evals"]); kl.append(by[k][c]["kl"])
        feas = [i for i in stat if M["items"][i]["viol"][str(t)] <= args.viol]
        bs = min(feas, key=lambda i: (M["items"][i]["rounds"], M["items"][i]["evals"])) if feas else None
        ad = [i for i in items if M["items"][i]["adaptive"] and M["items"][i]["viol"][str(t)] <= args.viol]
        ba = min(ad, key=lambda i: (M["items"][i]["rounds"], M["items"][i]["evals"])) if ad else None
        M["oracle"][str(t)] = {"oracle_rounds": float(np.mean(ro)), "oracle_evals": float(np.mean(ev)),
                               "oracle_kl_mean": float(np.mean(kl)), "oracle_viol": float(np.mean(np.array(kl) > t)),
                               "oracle_choice": dict(sorted(chosen.items(), key=lambda kv: -kv[1])[:8]),
                               "best_static_viol_le": bs, "best_static_rounds": M["items"][bs]["rounds"] if bs else None,
                               "best_adaptive_viol_le": ba, "best_adaptive_rounds": M["items"][ba]["rounds"] if ba else None}
    out["models"][model] = M
for part in [p for p in args.pairs.split(";") if p.strip()]:
    model, a, ref = part.split("=", 2)
    R = load(model)
    by = defaultdict(dict)
    grp = {}
    for r in R:
        by[(r["uid"], r["pos"])][f"{r['schedule']}|{r['method']}"] = r
        grp[(r["uid"], r["pos"])] = r.get("group", r["uid"])
    ks = [k for k in by if a in by[k] and ref in by[k]]
    g = [grp[k] for k in ks]
    dk = [by[k][a]["kl"] - by[k][ref]["kl"] for k in ks]
    dr = [by[k][a]["rounds"] - by[k][ref]["rounds"] for k in ks]
    out.setdefault("paired", []).append({"model": model, "item": a, "ref": ref, "n": len(ks),
                                         "d_kl": float(np.mean(dk)), "d_kl_ci95": boot(g, dk, args.boot),
                                         "d_rounds": float(np.mean(dr)), "d_rounds_ci95": boot(g, dr, args.boot)})
for part in [p for p in args.cascades.split(";") if p.strip()]:
    fs = part.split("=")
    model, ab, mode = fs[0], fs[1], fs[2]
    theta_fixed = float(fs[3]) if len(fs) > 3 else None
    A, B = ab.split(">")
    by = defaultdict(dict)
    grp = {}
    for r in load(model):
        by[(r["uid"], r["pos"])][f"{r['schedule']}|{r['method']}"] = r
        grp[(r["uid"], r["pos"])] = r.get("group", r["uid"])
    ks = [k for k in by if A in by[k] and B in by[k] and by[k][A].get("self_margin") is not None]
    if not ks:
        continue
    sm = np.array([by[k][A]["self_margin"] for k in ks])
    klA = np.array([by[k][A]["kl"] for k in ks]); klB = np.array([by[k][B]["kl"] for k in ks])
    agA = np.array([by[k][A]["agree"] for k in ks], float); agB = np.array([by[k][B]["agree"] for k in ks], float)
    rA, rB = by[ks[0]][A]["rounds"], by[ks[0]][B]["rounds"]
    eA, eB = by[ks[0]][A]["evals"], by[ks[0]][B]["evals"]
    fr, fe = (rB, eB) if mode == "cont" else (rA + rB, eA + eB)

    def ev(th):
        keep = sm >= th
        kl = np.where(keep, klA, klB)
        ag = np.where(keep, agA, agB)
        return {"theta": float(th), "exit_frac": float(keep.mean()), "rounds": float(np.where(keep, rA, fr).mean()),
                "evals": float(np.where(keep, eA, fe).mean()), "kl_mean": float(kl.mean()),
                "kl_p90": float(np.quantile(kl, .9)), "mismatch": float(1 - ag.mean()),
                "viol": {str(t): float((kl > t).mean()) for t in TAUS}}
    rec = {"model": model, "A": A, "B": B, "mode": mode, "n": len(ks), "B_kl_mean": float(klB.mean()),
           "B_rounds": float(fr if mode == "cont" else rA + rB), "feature": "self_margin (observable)"}
    if theta_fixed is not None:
        rec["fixed"] = ev(theta_fixed)
    else:
        grid = sorted(set(np.quantile(sm, np.linspace(0, 1, 21)).tolist() + [float("inf")]))
        curve = [ev(t) for t in grid]
        rec["curve"] = curve
        ok = [c for c in curve if c["kl_mean"] <= args.cas_slack * float(klB.mean())]
        rec["theta_star"] = max(ok, key=lambda c: c["exit_frac"]) if ok else None
    out.setdefault("cascades", []).append(rec)
    c = rec.get("fixed") or rec.get("theta_star")
    print(f"  cascade {model} {A} > {B} ({mode}): " + (f"theta {c['theta']:.3g} exit {c['exit_frac']:.2f} rounds "
          f"{c['rounds']:.2f} kl {c['kl_mean']:.2e} (B {klB.mean():.2e}, {rec['B_rounds']} rounds)" if c else "none"))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
for m, M in out["models"].items():
    print(f"== {m} positions {M['n_positions']} groups {M['n_groups']}")
    print("  pareto:", M["pareto_rounds_kl"])
    for t, o in M["oracle"].items():
        print(f"  tau {t}: oracle rounds {o['oracle_rounds']:.2f} (kl {o['oracle_kl_mean']:.2e}) | best static "
              f"{o['best_static_viol_le']} {o['best_static_rounds']} | best adaptive {o['best_adaptive_viol_le']} {o['best_adaptive_rounds']}")
for p in out.get("paired", []):
    print("  paired", p)
