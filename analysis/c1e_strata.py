"""C1-E / E1-17: do predictability and error propagation depend on difficulty, correctness, token type or margin?

Streams the probe rows (scripts/c1_probe.py) and, at one middle anchor per model, compares per stratum:
  const_rel   : constant-predictor rel_err at horizon 1 (how far the state still moves)
  p_geom_win  : fraction of positions where the geometric predictor beats constant (horizon 1)
  R_out_pred  : R_out of the realistic constant-predictor error (pred_const_k1)
  fin_pred    : final top-1 agreement after that error is injected and the exact recurrence continues
  R_out_rand  : R_out of random directions at relative magnitude 0.1
  fin_rand03  : final top-1 agreement for random directions at relative magnitude 0.3
CI: problem-cluster bootstrap of the median const_rel (and of mean fin_pred) per stratum.

python analysis/c1e_strata.py --model ouro14t
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="probe_disc")
ap.add_argument("--anchor", type=int, default=None)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--nboot", type=int, default=1000)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
A = args.anchor if args.anchor is not None else {"huginn": 8}.get(args.model, 2)
rng = np.random.default_rng(0)

# per position key -> metrics
P = defaultdict(dict)
meta = {}
for f in glob.glob(f"{args.raw}/c1/{args.tag}/{args.model}/rows_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r.get("anchor") != A:
            continue
        k = (r["uid"], r["pos"])
        if k not in meta:
            meta[k] = {x: r.get(x) for x in ("uid", "ds", "stratum", "correct", "region", "ttype", "ref_margin", "ref_entropy")}
        d = P[k]
        if r["kind"] == "pred" and r["horizon"] == 1:
            d[f"pred_{r['predictor']}"] = r["rel_err"]
        elif r["kind"] == "pert":
            c = r["cond"]
            if c == "pred_const_k1":
                d["R_out_pred"] = r["R_out"]; d["fin_pred"] = float(r["fin"]["agree_ref"])
            elif c.startswith("sweep_rand"):
                if abs(r["mag"] - 0.1) < 1e-9:
                    d.setdefault("R_out_rand", []).append(r["R_out"])
                if abs(r["mag"] - 0.3) < 1e-9:
                    d.setdefault("fin_rand03", []).append(float(r["fin"]["agree_ref"]))

rows = []
for k, d in P.items():
    m = dict(meta[k])
    m["const_rel"] = d.get("pred_const")
    m["geom_win"] = (d["pred_geom"] < d["pred_const"]) if "pred_geom" in d and "pred_const" in d else None
    m["R_out_pred"] = d.get("R_out_pred"); m["fin_pred"] = d.get("fin_pred")
    m["R_out_rand"] = float(np.median(d["R_out_rand"])) if d.get("R_out_rand") else None
    m["fin_rand03"] = float(np.mean(d["fin_rand03"])) if d.get("fin_rand03") else None
    rows.append(m)
marg = np.array([r["ref_margin"] for r in rows], float)
t1, t2 = np.nanquantile(marg, [1 / 3, 2 / 3])
for r in rows:
    r["margin_bin"] = "low" if r["ref_margin"] < t1 else ("mid" if r["ref_margin"] < t2 else "high")
    r["ds_stratum"] = f"{r['ds']}:{r['stratum']}"


def boot(R, key, stat):
    by = defaultdict(list)
    for r in R:
        if r[key] is not None:
            by[r["uid"]].append(float(r[key]))
    us = list(by)
    if len(us) < 5:
        return None
    out = []
    for _ in range(args.nboot):
        pick = rng.integers(0, len(us), len(us))
        out.append(stat(np.concatenate([by[us[i]] for i in pick])))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def summ(R):
    def med(k):
        v = [r[k] for r in R if r[k] is not None]
        return float(np.median(v)) if v else None

    def mean(k):
        v = [float(r[k]) for r in R if r[k] is not None]
        return float(np.mean(v)) if v else None
    return {"n_pos": len(R), "n_prob": len({r["uid"] for r in R}), "const_rel": med("const_rel"),
            "ci_const_rel": boot(R, "const_rel", np.median), "p_geom_win": mean("geom_win"),
            "R_out_pred": med("R_out_pred"), "fin_pred": mean("fin_pred"), "ci_fin_pred": boot(R, "fin_pred", np.mean),
            "R_out_rand": med("R_out_rand"), "fin_rand03": mean("fin_rand03")}


res = {"model": args.model, "anchor": A, "all": summ(rows), "by": {}}
for key in ("correct", "ds", "ds_stratum", "region", "ttype", "margin_bin"):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    res["by"][key] = {v: summ(G) for v, G in sorted(groups.items()) if len(G) >= 40}
out = f"{ROOT}/results/category1/strata_{args.model}_{args.tag}" + (f"_a{A}" if args.anchor is not None else "") + ".json"
json.dump(res, open(out, "w"), indent=1)
a = res["all"]
print(f"{args.model} a{A}: n_pos {a['n_pos']} const_rel {a['const_rel']:.4f} geom_win {a['p_geom_win']:.2f} "
      f"R_out_pred {a['R_out_pred']:.3f} fin_pred {a['fin_pred']:.4f} R_out_rand {a['R_out_rand']:.3f} fin_rand03 {a['fin_rand03']:.3f}")
for key, D_ in res["by"].items():
    for v, s in D_.items():
        f = lambda x, p=3: "  -  " if x is None else f"{x:.{p}f}"
        print(f"  {key:10s} {v:22s} n={s['n_pos']:5d}/{s['n_prob']:3d} const_rel {f(s['const_rel'], 4)} {s['ci_const_rel']}"
              f" geom_win {f(s['p_geom_win'], 2)} Rp {f(s['R_out_pred'])} fin_pred {f(s['fin_pred'], 4)} Rr {f(s['R_out_rand'])} fr03 {f(s['fin_rand03'])}")
print("wrote", out)
