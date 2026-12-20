"""lf_v5 Q1 aggregation of lf_v5_htrace stores: e-mode attraction / drift / KL, late sensitivity, update geometry, adapter.

python scripts/lf_v5_q1_agg.py --exp q1 --out analysis/lf_v5/q1_fit.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="q1")
ap.add_argument("--out", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
a = ap.parse_args()
DEP = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)
GEO = ("n_Whh", "n_Wee", "n_ad", "n_h", "cos_Whh_Wee", "u_e", "u_Wee", "u_Whh", "u_h", "u_Weep", "u_rnd", "Eu_Wee", "Eu_e",
       "r_e", "r_Wee", "r_Whh", "r_rnd", "r_Weep")
out = {}
for cf in sorted(glob.glob(f"{a.raw}/lf_v5/{a.exp}/*/*/*/config_*.json")):
    d = os.path.dirname(cf)
    ch = os.path.basename(cf)[7:-5]
    cfg = json.load(open(cf))
    recs = []
    for f in sorted(glob.glob(f"{d}/b*_{ch}.pt")):
        recs += torch.load(f, weights_only=False)["recs"]
    if not recs:
        continue
    cat = lambda fn: np.concatenate([np.asarray(fn(r)) for r in recs])  # noqa: E731
    R = {"n_tok": int(sum(len(r["w"]) for r in recs)), "floor": float(max(r["floor"] for r in recs)), "cfg": {k: cfg.get(k) for k in ("panel", "hist", "dtype", "emodes", "leps")}}
    keys = list(recs[0]["kl_nat"].keys())
    R["T"] = {k: {"kl_nat": float(cat(lambda r: r["kl_nat"][k]).mean()), "kl_ref": float(cat(lambda r: r["kl_ref"][k]).mean()),
                  "top1_ref": float(cat(lambda r: r["top1_ref"][k]).mean())} for k in keys}
    R["att"] = {k: {str(t): float(np.median(cat(lambda r: r["att"][k])[:, t])) for t in DEP} for k in recs[0]["att"]}
    R["drift"] = {k: {str(t): float(np.median(cat(lambda r: r["drift"][k])[:, t])) for t in DEP} for k in recs[0]["drift"]}
    R["late"] = {}
    for dd in recs[0]["late"]:
        L = {}
        for q in recs[0]["late"][dd]:
            x = cat(lambda r: r["late"][dd][q])
            L[q] = float(np.median(x)) if q in ("g", "g_rel", "cos_delta", "cos_u_last", "rel") else float(x.mean())
        R["late"][str(dd)] = L
    R["geo"] = {}
    for g in GEO:
        x = cat(lambda r: r["geo"][g])  # [n,D+1]
        R["geo"][g] = {str(t): float(np.median(x[:, t])) for t in (0, 1, 2, 4, 8, 16, 24, 31) if t < x.shape[1]}
        R["geo"][g + "_absmean"] = {str(t): float(np.abs(x[:, t]).mean()) for t in (0, 1, 2, 4, 8, 16, 24, 31) if t < x.shape[1]}
    ad = glob.glob(f"{d}/adapter_{ch}.npz")
    if ad:
        z = np.load(ad[0])
        R["adapter"] = {"sv_h_top": z["sv_h"][:5].tolist(), "sv_e_top": z["sv_e"][:5].tolist(),
                        "fro_h": float(np.sqrt((z["sv_h"] ** 2).sum())), "fro_e": float(np.sqrt((z["sv_e"] ** 2).sum()))}
    out[os.path.basename(d)] = R
    T = R["T"]
    print(f"== {os.path.basename(d)} tok={R['n_tok']} floor={R['floor']:.1e}")
    for k in keys:
        if k.endswith("|s0"):
            m = k[:-3]
            print(f"  {m:6s} KLnat={T[k]['kl_nat']:.2e} KLref={T[k]['kl_ref']:.2e} top1={T[k]['top1_ref']:.3f} "
                  f"att(s0b)8/16/32={R['att'][m + '|s0b']['8']:.3f}/{R['att'][m + '|s0b']['16']:.4f}/{R['att'][m + '|s0b']['32']:.4f} "
                  f"att(pf)8/16={R['att'][m + '|pf']['8']:.3f}/{R['att'][m + '|pf']['16']:.4f} drift32={R['drift'][m]['32']:.3f}")
    for dd, L in R["late"].items():
        print(f"  late d{dd}: g_rel={L['g_rel']:.2f} rel={L['rel']:.1e} klP={L['kl_prop']:.1e} klR={L['kl_rand']:.1e} "
              f"flipP={L['flip_prop']:.4f} flipR={L['flip_rand']:.4f} cosd={L['cos_delta']:.2f} cosu={L['cos_u_last']:.2f}")
    for g in ("u_Wee", "u_e", "u_Whh", "u_h", "u_rnd", "r_Wee", "r_Whh", "cos_Whh_Wee", "n_Whh", "n_ad"):
        print(f"  {g:12s} " + " ".join(f"{t}:{v:+.3f}" for t, v in R["geo"][g].items()) + "  |abs| " +
              " ".join(f"{v:.3f}" for v in R["geo"][g + "_absmean"].values()))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
