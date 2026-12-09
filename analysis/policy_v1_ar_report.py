"""policy-v1 bounded free-running AR pilot report (gsm ar role). Per arm: accuracy, format validity, truncation,
length, realised rounds/token, agreement with the native arm (identical output, same prediction, first divergence).
Pilot only (<=16 problems/model, max_new 256): wide uncertainty, not an equivalence test.
python analysis/policy_v1_ar_report.py --model huginn --store p5_ar_pilot --out results/policy_v1/P5/huginn_ar_pilot.json
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", default="p5_ar_pilot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for f in glob.glob(f"{RAW}/policy_v1/gsm_ar_ar/{a.model}/{a.store}/rows/*.jsonl"):
        rows += [json.loads(l) for l in open(f)]
    by = defaultdict(dict)
    for r in rows:
        by[r["arm"]][r["uid"]] = r
    uids = sorted(set.intersection(*[set(v) for v in by.values()])) if by else []
    res = {"model": a.model, "n_problems_complete_all_arms": len(uids), "max_new": None, "arms": {}}
    nat = by.get("native", {})
    for arm, d in by.items():
        rs = [d[u] for u in uids]
        if not rs:
            continue
        acc = np.array([r["grade"]["correct"] for r in rs], float)
        rec = {"n": len(rs), "acc": float(acc.mean()),
               "invalid": float(np.mean([str(r["grade"]["status"]).startswith("invalid") for r in rs])),
               "truncated": float(np.mean([r.get("finish") == "length" for r in rs])),
               "n_gen_mean": float(np.mean([r["n_gen"] for r in rs])),
               "rounds_per_token": float(np.mean([r["rounds_per_token"] for r in rs])),
               "sec_mean": float(np.mean([r["sec"] for r in rs]))}
        if arm != "native":
            na = np.array([nat[u]["grade"]["correct"] for u in uids], float)
            diff = acc - na
            rng = np.random.default_rng(0)
            bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
            rec.update({"acc_minus_native": float(diff.mean()), "acc_minus_native_ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                        "identical_to_native": float(np.mean([r.get("identical_to_native", False) for r in rs])),
                        "same_pred_as_native": float(np.mean([r.get("same_pred_as_native", False) for r in rs])),
                        "first_div_median": float(np.median([r["first_div_vs_native"] for r in rs if r.get("first_div_vs_native") is not None] or [np.nan]))})
        res["arms"][arm] = rec
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    print(a.model, "problems", len(uids))
    for arm, r in res["arms"].items():
        print(f"  {arm:10s} acc {r['acc']:.3f} inv {r['invalid']:.2f} trunc {r['truncated']:.2f} len {r['n_gen_mean']:.0f} "
              f"r/tok {r['rounds_per_token']:.2f} " + (f"dAcc {r['acc_minus_native']:+.3f} [{r['acc_minus_native_ci'][0]:+.2f},{r['acc_minus_native_ci'][1]:+.2f}] "
              f"ident {r['identical_to_native']:.2f} samepred {r['same_pred_as_native']:.2f} div {r['first_div_median']:.0f}" if arm != "native" else ""))


if __name__ == "__main__":
    main()
