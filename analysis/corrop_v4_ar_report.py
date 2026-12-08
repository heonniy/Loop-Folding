"""corrop-v4 A1 free-running AR pilot aggregation (scripts/corrop_v4_ar.py stores).

Per (model, arm): problems, accuracy, paired accuracy delta vs the native arm of the same engine (exact sign-flip CI is
not meaningful at pilot scale: report counts of flips), identical-generation fraction, first divergence token (median),
same-prediction fraction, mean generated length and finish=length fraction, F calls per token, seconds per token
(eager per-row loop on a shared GPU: NOT a latency measurement; see the BF16 benchmark), native-vs-reference prefix
agreement (sanity of the native arm).

python analysis/corrop_v4_ar_report.py --store DIR [DIR ...] --out results/corrop_v4/A/a1_ar_pilot.json
"""
import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
rows = []
for s in args.store:
    for f in sorted(glob.glob(f"{s}/rows/*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
by = defaultdict(dict)
for r in rows:
    by[(r["model"], r["arm"])][r["uid"]] = r
out = {"n_rows": len(rows), "arms": {}}
for (m, a), d in sorted(by.items()):
    nat = by.get((m, "native"), {})
    common = sorted(set(d) & set(nat))
    acc = lambda rs: sum(bool(x["grade"].get("correct")) for x in rs) / len(rs) if rs else None  # noqa: E731
    o = {"model": m, "arm": a, "body": next(iter(d.values()))["body"], "method": next(iter(d.values()))["method"],
         "policy": next(iter(d.values()))["policy"], "n": len(d), "acc": acc(list(d.values())),
         "mean_n_gen": st.mean(x["n_gen"] for x in d.values()),
         "frac_length_cap": sum(x["finish"] == "length" for x in d.values()) / len(d),
         "calls_per_token": st.mean(x["calls_per_token"] for x in d.values()),
         "sec_per_token_eager_shared": sum(x["sec"] for x in d.values()) / max(1, sum(x["n_gen"] for x in d.values()))}
    if a != "native" and common:
        A = [d[u] for u in common]
        N = [nat[u] for u in common]
        o["paired_n"] = len(common)
        o["acc_native_paired"] = acc(N)
        o["dacc_vs_native"] = acc(A) - acc(N)
        o["flips_correct_to_wrong"] = sum(bool(n["grade"].get("correct")) and not bool(x["grade"].get("correct"))
                                          for x, n in zip(A, N))
        o["flips_wrong_to_correct"] = sum(not bool(n["grade"].get("correct")) and bool(x["grade"].get("correct"))
                                          for x, n in zip(A, N))
        if "identical_to_native" in A[0]:
            o["identical_frac"] = sum(x["identical_to_native"] for x in A) / len(A)
            o["same_pred_frac"] = sum(x["same_pred_as_native"] for x in A) / len(A)
            o["first_div_median"] = st.median(x["first_div_vs_native"] for x in A)
    if a == "native":
        pm = [x["native_vs_ref_prefix_match"] for x in d.values() if "native_vs_ref_prefix_match" in x]
        if pm:
            o["native_ref_prefix_match_median"] = st.median(pm)
            o["native_ref_full_match_frac"] = sum(x["native_vs_ref_prefix_match"] >= min(x["n_gen"], x["ref_n_gen"])
                                                  for x in d.values() if "ref_n_gen" in x) / len(pm)
            o["ref_acc"] = sum(bool(x["ref_correct"]) for x in d.values()) / len(d)
    out["arms"][f"{m}|{a}"] = o
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
for k, o in out["arms"].items():
    print(f"{k:24s} n={o['n']:3d} acc={o['acc']:.3f} dacc={o.get('dacc_vs_native', 0):+.3f} "
          f"flips -{o.get('flips_correct_to_wrong', 0)}/+{o.get('flips_wrong_to_correct', 0)} "
          f"ident={o.get('identical_frac', float('nan')):.2f} samepred={o.get('same_pred_frac', float('nan')):.2f} "
          f"div_med={o.get('first_div_median', '-')} len={o['mean_n_gen']:.0f} cap={o['frac_length_cap']:.2f} "
          f"calls/tok={o['calls_per_token']:.1f}")
