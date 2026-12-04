"""Aggregate E1-13 local Jacobian rows (scripts/c1_jacobian.py) per model x anchor.

python analysis/c1_jacobian_report.py --model ouro14t --tag jac_disc
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="jac_disc")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
rows = [json.loads(l) for l in open(f"{args.raw}/c1/{args.tag}/{args.model}/rows.jsonl")]
rng = np.random.default_rng(0)


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), **{f"p{p}": float(np.quantile(x, p / 100)) for p in (10, 50, 90)}} if len(x) else None


def boot(vals, uids, n=1000):
    us = sorted(set(uids))
    by = {u: [v for v, uu in zip(vals, uids) if uu == u] for u in us}
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(us), len(us))
        out.append(np.median(np.concatenate([by[us[i]] for i in pick])))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


res = {"model": args.model, "n_rows": len(rows), "n_problems": len({r["uid"] for r in rows}), "anchors": {}}
fams = ["rand", "update", "update_orth", "pred_const_err", "pred_linear_err"]
for a in sorted({r["anchor"] for r in rows}):
    R = [r for r in rows if r["anchor"] == a]
    ent = {"n": len(R)}
    for suffix in ([""] + (["_nm"] if R[0]["massive"] else [])):
        for fam in fams:
            gJ, gD, us, fd = [], [], [], []
            for r in R:
                for k, name in enumerate(r["dir"]):
                    base = name[:-3] if name.endswith("_nm") else name
                    if (name.endswith("_nm") != bool(suffix)):
                        continue
                    if (fam == "rand" and base.startswith("rand")) or base == fam:
                        gJ.append(r["gain_J"][k]); gD.append(r["gain_JmI"][k]); us.append(r["uid"])
                        fd.append(r["fd_rel_diff_1e-3_vs_1e-2"][k])
            if gJ:
                ent[f"{fam}{suffix}"] = {"gain_J": q(gJ), "gain_JmI": q(gD), "ci_gain_J_med": boot(gJ, us),
                                         "p_JmI_lt_J": float(np.mean(np.array(gD) < np.array(gJ))),
                                         "fd_diff_p90": float(np.quantile(fd, .9))}
    for key in [k for k in R[0] if k.startswith("sigma_") and not k.endswith(("_trace", "_conv"))]:
        ent[key] = q([r[key] for r in R])
        ent[key + "_conv_p90"] = float(np.quantile([r[key + "_conv"] for r in R], .9))
    res["anchors"][str(a)] = ent
    line = f"a{a:2d} n={len(R):3d} "
    for fam in fams:
        if fam in ent:
            line += f"| {fam} J {ent[fam]['gain_J']['p50']:.3f} J-I {ent[fam]['gain_JmI']['p50']:.3f} "
    line += f"| sJ {ent['sigma_J_full']['p50']:.2f} [{ent['sigma_J_full']['p10']:.2f},{ent['sigma_J_full']['p90']:.2f}] " \
            f"sJ-I {ent['sigma_JmI_full']['p50']:.2f} conv90 {ent['sigma_J_full_conv_p90']:.3f}"
    if "sigma_J_nm" in ent:
        line += f" | nm sJ {ent['sigma_J_nm']['p50']:.2f} sJ-I {ent['sigma_JmI_nm']['p50']:.2f}"
        line += f" | rand_nm J {ent['rand_nm']['gain_J']['p50']:.3f}"
    print(line)
out = f"{ROOT}/results/category1/jacobian_{args.model}_{args.tag}.json"
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
