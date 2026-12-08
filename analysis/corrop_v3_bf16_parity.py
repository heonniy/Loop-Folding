"""corrop-v3 V5: paired FP32 vs BF16 quality on the shared fresh-test positions (stride rows of exp v5_test vs v5_bf16;
the BF16 run uses the first 100 problems x 4 positions, a subset of the FP32 positions). Each run is scored against its
own-dtype native depth-D reference, so BF16 numbers include the BF16 noise floor.

python analysis/corrop_v3_bf16_parity.py --out results/corrop_v3/V5/bf16_parity_test.json
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="fresh_test")
ap.add_argument("--fp32", default="v5_test")
ap.add_argument("--bf16", default="v5_bf16")
ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory")
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def load(m, e):
    R = {}
    root = f"{RAW}/corrop/v3/{args.split}/{m}/{e}"
    for mf in glob.glob(f"{root}/done/*.json"):
        for l in open(f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"):
            if '"exp": "stride"' in l:
                r = json.loads(l)
                R[(r["uid"], r["pos"], r["schedule"] + "|" + r["method"])] = r
    return R


out = {}
for m in args.models.split(","):
    a, b = load(m, args.fp32), load(m, args.bf16)
    byit = {}
    for k in b:
        if k in a:
            byit.setdefault(k[2], []).append(k)
    out[m] = {}
    for it, ks in sorted(byit.items()):
        fa = np.array([a[k]["kl"] for k in ks]); fb = np.array([b[k]["kl"] for k in ks])
        ga = np.array([a[k]["agree"] for k in ks], float); gb = np.array([b[k]["agree"] for k in ks], float)
        out[m][it] = {"n": len(ks), "kl_fp32": float(fa.mean()), "kl_bf16": float(fb.mean()),
                      "kl_median_fp32": float(np.median(fa)), "kl_median_bf16": float(np.median(fb)),
                      "mm_fp32": float(1 - ga.mean()), "mm_bf16": float(1 - gb.mean())}
        print(f"{m:8s} {it:30s} n {len(ks):4d} KL fp32 {fa.mean():.2e} bf16 {fb.mean():.2e} | median {np.median(fa):.1e} "
              f"{np.median(fb):.1e} | mm {1 - ga.mean():.3f} {1 - gb.mean():.3f}")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
