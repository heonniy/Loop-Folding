"""lf_v4 Phase 1: aggregate lf_v4_kv2x2 stores (hidden x KV matched counterfactuals).

Per store and cell: mean KL vs native [doc bootstrap 95% CI], top-1 agreement, final hidden error relative to the exact
same-map path (hidf), and dNLL vs native. 'sw' (exact history except a single stale position every --swap tokens) is
also reported as a persistence curve: mean KL of the exact hidden path by scored positions since the last stale one.
python scripts/lf_v4_kvagg.py --out analysis/lf_v4/p1_kv2x2.json
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="p1")
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=500)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
rng = np.random.default_rng(0)
res = {}
for store in sorted(glob.glob(f"{RAW}/lf_v4/{args.exp}/*/*/p1kv_*")):
    files = sorted(glob.glob(f"{store}/b*.npz"))
    if not files:
        continue
    Z = [np.load(f) for f in files]
    cells = [str(c) for c in Z[0]["cells"]]
    model, pr, tag = store.split("/")[-3:]
    ent = {"model": model, "panel_role": pr, "tag": tag, "docs": int(sum(len(z["uids"]) for z in Z)), "cells": {}}
    for c in cells:
        kl_doc, ag, hf, dn = [], [], [], []
        for z in Z:
            v = z["valid"]
            for i in range(v.shape[0]):
                if v[i].any():
                    kl_doc.append(z[f"{c}_kl"][i][v[i]].mean())
                    ag.append(z[f"{c}_agree"][i][v[i]].mean())
                    hf.append(z[f"{c}_hidf"][i][v[i]].mean())
                    dn.append((z[f"{c}_nll"][i] - z["nat_nll"][i])[v[i]].mean())
        kl_doc = np.array(kl_doc)
        bs = [kl_doc[rng.integers(0, len(kl_doc), len(kl_doc))].mean() for _ in range(args.boot)]
        ent["cells"][c] = {"kl": float(kl_doc.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                           "top1": float(np.mean(ag)), "hidf": float(np.mean(hf)), "dnll": float(np.mean(dn))}
    if "sw" in cells:
        curve = {}
        for z in Z:
            v, d = z["valid"], z["dsw"]
            for k in range(0, 33):
                m = v & (d == k)
                if m.any():
                    curve.setdefault(k, []).append(z["sw_kl"][m])
        ent["sw_curve"] = {k: float(np.concatenate(x).mean()) for k, x in sorted(curve.items())}
    res[f"{model}/{pr}/{tag}"] = ent
    print(f"{model:8s} {pr:8s} {tag:24s} " + " ".join(f"{c}={e['kl']:.2e}" for c, e in ent["cells"].items()), flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print("wrote", args.out, len(res))
