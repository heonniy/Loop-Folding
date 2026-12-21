"""lf_v6 O1 (copy of lf_v4_recagg; + acos: cos of the actual / evaluated-input error with tangent, radial, dominant-response
directions, and the eps-0.05 / 0.2 variant print): aggregate lf_v6_recover outputs into recovery tables.

For every job store (model / panel / tag), every perturbation depth d, every direction variant v and remaining loops r:
  G     median over analysed (doc, token) rows of ||h~_{d+r} - h_{d+r}|| / ||delta||            (absolute gain)
  Gq    25% / 75% quantiles
  rho   per-loop contraction  G(d, r)^(1/r) at the final depth (geometric mean rate)
  kl    mean final KL(ref || perturbed), flip rate of the top-1, mean dNLL
  cos   median cos(h~_D - h_D, delta) at the final depth (does the surviving error keep the injected direction?)
the numerical floor (variant 'floor' and reference row spread) is reported alongside, rows whose delta is zero (actual
error 0 at depth 0) are dropped for that variant. Also per store: arm KL and the actual arm error profile ||x_arm,d - h_d||
relative to ||h_d||. Trace stores add a component attribution: median perturbation norm after every submodule of the
first continuation loop, relative to the injected norm.
python scripts/lf_v6_recagg.py --exp o1 --out analysis/lf_v6/o1_recovery.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="o1")
ap.add_argument("--out", required=True)
ap.add_argument("--only", default="")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


res = {}
for store in sorted(glob.glob(f"{RAW}/lf_v6/{args.exp}/*/*/*")):
    if not os.path.isdir(store) or (args.only and not re.search(args.only, store)):
        continue
    files = sorted(glob.glob(f"{store}/b*.npz"))
    if not files:
        continue
    model, pr, tag = store.split("/")[-3:]
    recs, VAR, DEP = [], None, None
    for fn in files:
        try:
            z = torch.load(fn, map_location="cpu", weights_only=False)
        except RuntimeError:  # a kv2x2 store (plain npz), not a recovery store
            recs = []
            break
        recs += z["recs"]
        VAR, DEP = z["variants"], z["depths"]
    if not recs or "diff" not in recs[0]:
        continue
    W = np.concatenate([r["w"] for r in recs]).astype(bool)
    diff = np.concatenate([r["diff"] for r in recs])[W]  # [n,nd,V,D+1]
    dn = np.concatenate([r["dnorm"] for r in recs])[W]
    cosd = np.concatenate([r["cosd"] for r in recs])[W]
    kl = np.concatenate([r["kl"] for r in recs])[W]
    flip = np.concatenate([r["flip"] for r in recs])[W]
    dnll = np.concatenate([r["dnll"] for r in recs])[W]
    href = np.concatenate([r["href"] for r in recs])[W]
    dact = np.concatenate([r["dact"] for r in recs])[W]
    D = diff.shape[-1] - 1
    out = {"model": model, "panel_role": pr, "tag": tag, "rows": int(W.sum()), "depths": DEP,
           "variants": [f"{n}{e:g}" if n not in ("ref", "actS") else n for n, e in VAR],
           "arm_kl": float(np.concatenate([r["arm_kl"] for r in recs])[W].mean()),
           "ref_kl": float(np.concatenate([r["ref_kl"] for r in recs])[W].mean()),
           "act_rel_err": [float(np.median(dact[:, k] / np.maximum(href[:, k], 1e-12))) for k in range(D + 1)],
           "floor_rows": float(max(r["floor_rows"] for r in recs)), "G": {}}
    for di, d in enumerate(DEP):
        for vi, vn in enumerate(out["variants"]):
            if vn == "ref":
                continue
            ok = dn[:, di, vi] > 0
            if ok.sum() < 4:
                continue
            g = diff[ok, di, vi, :] / dn[ok, di, vi, None]  # [n,D+1]
            rmax = D - d
            ent = {"n": int(ok.sum()),
                   "G": [float(np.median(g[:, d + r])) for r in range(rmax + 1)],
                   "G25": [q(g[:, d + r], .25) for r in range(rmax + 1)],
                   "G75": [q(g[:, d + r], .75) for r in range(rmax + 1)],
                   "rho": float(np.median(g[:, D]) ** (1.0 / max(rmax, 1))),
                   "rel_final": float(np.median(diff[ok, di, vi, D] / np.maximum(href[ok, D], 1e-12))),
                   "cos_final": float(np.median(cosd[ok, di, vi, D])),
                   "kl": float(kl[ok, di, vi].mean()), "flip": float(flip[ok, di, vi].mean()),
                   "dnll": float(dnll[ok, di, vi].mean())}
            out["G"][f"{d}|{vn}"] = ent
    if "acos" in recs[0]:
        ac = np.concatenate([r["acos"] for r in recs])[W]  # [n,nd,6]
        out["acos"] = {str(d): dict(zip(("act_tan", "act_rad", "act_dom", "inp_tan", "inp_rad", "inp_dom"),
                                        [float(np.median(ac[:, di, k])) for k in range(6)])) for di, d in enumerate(DEP)}
    tr = [r["traces"] for r in recs if r.get("traces")]
    if tr:
        att = {}
        for t in tr:
            for d, lst in t.items():
                for nm, dv, _ in lst:
                    att.setdefault(int(d), {}).setdefault(nm, []).append(dv)
        out["trace"] = {}
        for d, comp in att.items():
            di = DEP.index(d)
            out["trace"][d] = {}
            for nm, arrs in comp.items():
                a = np.concatenate(arrs)  # [rows,V] (rows in the same order as the recs -> unmasked; use all)
                out["trace"][d][nm] = [float(np.median(a[:, vi])) for vi in range(a.shape[1])]
    res[f"{model}/{pr}/{tag}"] = out
    best = [f"d{d}:" + ",".join(f"{out['G'][f'{d}|{v}']['G'][-1]:.2f}" for v in ("act0.2", "inp0.2", "rnd0.2", "tan0.2", "dom0.2", "orth0.2")
                                if f"{d}|{v}" in out["G"]) for d in DEP]
    print(f"{model:8s} {pr:9s} {tag:14s} rows={out['rows']:5d} armKL={out['arm_kl']:.2e}  G_final act/inp/rnd/tan/dom/orth (eps .2)  " + " ".join(best), flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print("wrote", args.out, len(res), "stores")
