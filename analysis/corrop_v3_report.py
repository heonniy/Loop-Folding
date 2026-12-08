"""corrop-v3 aggregation of mechanism rows (scripts/corrop_v3_window.py --mech) into public JSON.

  mech   V1-A/B: per model x method x depth band x correction-magnitude bin (m = ||d||/||x||): medians / IQR of the
         sign-reversal and scale probes (odd/even ratio, symmetry defect, linearization error, signed alpha, gamma_u and
         its g-metric radial / tangential split, radial share, sphere invariance), superposition error, random- and
         u-direction gains, oracle projection energies of T(x,d) onto observable bases (means).
  hook   V1-C: per module (layer index kept) x depth band: median relative output change, cosines with d, q_u, final T.
Window / stride rows use analysis/corrop_report.py --ns v3 --split <data>_<split>.

python analysis/corrop_v3_report.py mech --exp v1_main --split old_fit --out results/corrop_v3/V1/mech_old_fit.json
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["mech", "hook"])
ap.add_argument("--exp", required=True)
ap.add_argument("--split", default="old_fit")
ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory")
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
DEPTH = {"huginn": 32, "ouro14t": 4, "ouro26t": 4, "dory": 4}
MB = [1e-6, 1e-3, 1e-2, 1e-1, 1.0, 1e9]
MBN = ["1e-6..1e-3", "1e-3..1e-2", "1e-2..0.1", "0.1..1", ">1"]


def rows(model, kind):
    out = []
    for e in args.exp.split(","):
        root = f"{RAW}/corrop/v3/{args.split}/{model}/{e}"
        for mf in glob.glob(f"{root}/done/*.json"):
            for l in open(f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"):
                if f'"exp": "{kind}"' in l:
                    out.append(json.loads(l))
    return out


def band(model, i):
    D = DEPTH[model]
    return f"d{i}" if D <= 4 else ["0-7", "8-15", "16-23", "24-31"][min(3, i * 4 // D)]


def stat(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not v.size:
        return None
    return {"n": int(v.size), "med": float(np.median(v)), "q25": float(np.quantile(v, .25)),
            "q75": float(np.quantile(v, .75)), "mean": float(v.mean())}


out = {"what": args.what, "exp": args.exp, "split": args.split, "models": {}}
for model in args.models.split(","):
    R = rows(model, args.what)
    if not R:
        continue
    if args.what == "mech":
        g = defaultdict(list)
        for r in R:
            if r["m"] <= 1e-6:
                continue
            mb = next(q for q in range(len(MBN)) if r["m"] <= MB[q + 1])
            g[(r["method"], band(model, r["depth"]), MBN[mb])].append(r)
            g[(r["method"], band(model, r["depth"]), "all")].append(r)
        res = {}
        for (meth, b, mb), rr in sorted(g.items()):
            e = {k: stat([r[k] for r in rr]) for k in ("m", "lin_err", "T_over_d", "Jd_over_d", "cos_d_u", "cos_T_d",
                                                       "superpos_err", "gain_rand", "gain_u", "u_odd_even", "sphere_dev")}
            e["scale"] = {}
            for s in rr[0]["scale"]:
                e["scale"][s] = {k: stat([r["scale"][s][k] for r in rr]) for k in rr[0]["scale"][s]}
            e["proj_mean"] = {k: float(np.mean([r["proj"][k] for r in rr])) for k in rr[0]["proj"]}
            res.setdefault(meth, {}).setdefault(b, {})[mb] = e
        out["models"][model] = res
    else:
        g = defaultdict(list)
        for r in R:
            for mo in r["modules"]:
                g[(r["method"], band(model, r["depth"]), mo["module"])].append(mo)
        res = {}
        for (meth, b, mod), mm in sorted(g.items()):
            res.setdefault(meth, {}).setdefault(b, {})[mod] = {
                k: (stat([x.get(k) for x in mm]) or {}).get("med") for k in ("rel", "cos_d", "cos_qu", "cos_T", "cos_u", "cos_out")}
            res[meth][b][mod]["n"] = len(mm)
        out["models"][model] = res
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
print("wrote", args.out, {m: len(v) for m, v in out["models"].items()})
