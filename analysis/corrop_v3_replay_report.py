"""corrop-v3 V5: aggregate approximate-cache replay rows (scripts/corrop_v3_replay.py).

Per model / item: mean KL and top-1 mismatch vs native with the APPROXIMATE committed cache and with the EXACT native
prefix (paired control, same tokens), the paired difference approx - exact (problem-group bootstrap 95% CI), the same
split by replay distance k (tokens since the first approximate token), final-hidden error, last-layer KV drift of the
committed depths and mean rounds (cascades: exit fraction = share of tokens that kept the cheap path).

python analysis/corrop_v3_replay_report.py --split fresh_test --exp v5_replay --out results/corrop_v3/V5/replay_test.json
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="fresh_test")
ap.add_argument("--exp", default="v5_replay")
ap.add_argument("--models", default="ouro14t,ouro26t,huginn,dory")
ap.add_argument("--bins", default="0,16,64,128")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
BINS = [int(x) for x in args.bins.split(",")]


def boot(groups, vals, B):
    g2 = defaultdict(list)
    for g, v in zip(groups, vals):
        g2[g].append(v)
    keys = list(g2)
    rng = random.Random(0)
    ms = [float(np.mean([x for k in (rng.choice(keys) for _ in keys) for x in g2[k]])) for _ in range(B)]
    return [float(np.quantile(ms, .025)), float(np.quantile(ms, .975))]


out = {"split": args.split, "exp": args.exp, "bins": BINS, "models": {}}
for model in args.models.split(","):
    root = f"{RAW}/corrop/v3/{args.split}/{model}/{args.exp}"
    rows = []
    for mf in glob.glob(f"{root}/done/*.json"):
        rp = f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"
        if os.path.exists(rp):
            rows += [json.loads(l) for l in open(rp)]
    if not rows:
        continue
    by = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    M = {"n_problems": len({r["uid"] for r in rows}), "n_groups": len({r["group"] for r in rows}), "items": {}}
    for it, R in by.items():
        g = [r["group"] for r in R]
        ka = np.array([r["kl_approx"] for r in R]); ke = np.array([r["kl_exact"] for r in R])
        aa = np.array([r["agree_approx"] for r in R], float); ae = np.array([r["agree_exact"] for r in R], float)
        kk = np.array([r["k"] for r in R])
        e = {"n_tokens": len(R), "rounds": float(np.mean([r["rounds"] for r in R])),
             "kl_approx": float(ka.mean()), "kl_exact": float(ke.mean()),
             "kl_approx_p90": float(np.quantile(ka, .9)), "kl_exact_p90": float(np.quantile(ke, .9)),
             "mm_approx": float(1 - aa.mean()), "mm_exact": float(1 - ae.mean()),
             "d_kl": float((ka - ke).mean()), "d_kl_ci95": boot(g, (ka - ke).tolist(), args.boot),
             "d_mm": float((ae - aa).mean()), "d_mm_ci95": boot(g, (ae - aa).tolist(), args.boot),
             "ratio_kl": float(ka.mean() / max(ke.mean(), 1e-30)),
             "hid_err_approx": float(np.mean([r["hid_err_approx"] for r in R])),
             "hid_err_exact": float(np.mean([r["hid_err_exact"] for r in R])),
             "kv_drift_lastlayer": float(np.mean([r["kv_drift_lastlayer"] for r in R
                                                  if r["kv_drift_lastlayer"] is not None] or [float("nan")])),
             "by_k": {}}
        if it.startswith("cas"):
            mn = min(r["rounds"] for r in R)
            e["exit_frac"] = float(np.mean([r["rounds"] == mn for r in R]))
        for lo, hi in zip(BINS, BINS[1:] + [10 ** 9]):
            m = (kk >= lo) & (kk < hi)
            if m.any():
                e["by_k"][f"{lo}-{hi if hi < 10 ** 9 else ''}"] = {
                    "n": int(m.sum()), "kl_approx": float(ka[m].mean()), "kl_exact": float(ke[m].mean()),
                    "mm_approx": float(1 - aa[m].mean()), "mm_exact": float(1 - ae[m].mean())}
        M["items"][it] = e
    out["models"][model] = M
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
for m, M in out["models"].items():
    print(f"== {m} problems {M['n_problems']} groups {M['n_groups']}")
    for it, e in sorted(M["items"].items(), key=lambda kv: kv[1]["rounds"]):
        bk = " | ".join(f"{k}: {v['kl_approx']:.2e}/{v['kl_exact']:.2e}" for k, v in e["by_k"].items())
        print(f"  {it:42s} r {e['rounds']:5.2f} KL approx {e['kl_approx']:.2e} exact {e['kl_exact']:.2e} "
              f"(x{e['ratio_kl']:.2f}, d {e['d_kl']:+.1e} [{e['d_kl_ci95'][0]:+.1e},{e['d_kl_ci95'][1]:+.1e}]) "
              f"mm {e['mm_approx']:.4f}/{e['mm_exact']:.4f} kv {e['kv_drift_lastlayer']:.2e}"
              + (f" exit {e['exit_frac']:.2f}" if "exit_frac" in e else "") + f" || {bk}")
