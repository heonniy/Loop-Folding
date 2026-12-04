"""E0-1 summary: accuracy per model x dataset x stratum x depth,
Primary (strict) accuracy: a problem counts as correct only if generation ended on its own (finish == "stop") and
the extracted final answer is right; truncated outputs (finish len/ctx) are a separate category, never "correct".
Lenient accuracy (answer already committed before truncation) is reported alongside for cap sensitivity.
 paired problem-level bootstrap CIs for the
loss relative to the reference depth, discordant counts, invalid / truncated rates, generation length.
Only aggregate numbers are written (no benchmark text).

python analysis/e01_summary.py --tag pilot --split discovery --out results/category0/e01_pilot.json
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="pilot")
ap.add_argument("--split", default=None)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", required=True)
ap.add_argument("--nboot", type=int, default=4000)
args = ap.parse_args()

CHANCE = {"mmlupro": 0.1}
recs = defaultdict(dict)  # (model, ds) -> {depth: {uid: rec}}
for f in glob.glob(f"{args.raw}/e01/{args.tag}/*/d*/*.jsonl"):
    for l in open(f):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:  # partial last line of a stopped helper worker
            continue
        r["lenient"] = bool(r["grade"]["correct"])
        r["grade"]["correct"] = bool(r["grade"]["correct"]) and r["finish"] == "stop"
        if args.split and r["split"] != args.split:
            continue
        recs[(r["model"], r["ds"])].setdefault(r["depth"], {})[r["uid"]] = r


def boot_ci(pairs, n=args.nboot, seed=0):
    """pairs: list of (ref_correct, short_correct) per problem -> CI of mean(ref - short) in pp"""
    rng = random.Random(seed)
    m = len(pairs)
    if m == 0:
        return None
    diffs = [a - b for a, b in pairs]
    stats = []
    for _ in range(n):
        s = sum(diffs[rng.randrange(m)] for _ in range(m))
        stats.append(100 * s / m)
    stats.sort()
    return [stats[int(0.025 * n)], stats[int(0.975 * n) - 1]]


def summarize(model, ds, by_depth, stratum=None):
    spec = MODELS[model]
    dref = spec.d_ref
    if dref not in by_depth:
        return None
    ref = by_depth[dref]
    out = {"model": model, "ds": ds, "stratum": stratum or "ALL", "d_ref": dref, "depths": {}}
    for d in sorted(by_depth):
        rows = by_depth[d]
        common = [u for u in ref if u in rows and (stratum is None or rows[u]["stratum"] == stratum)]
        if not common:
            continue
        acc = sum(rows[u]["grade"]["correct"] for u in common) / len(common)
        st = defaultdict(int)
        for u in common:
            st[rows[u]["grade"]["status"] if rows[u]["finish"] == "stop" else "truncated"] += 1
        trunc = sum(rows[u]["finish"] in ("len", "ctx") for u in common) / len(common)
        gl = sorted(rows[u]["n_gen"] for u in common)
        e = {"n": len(common), "acc": acc, "acc_lenient": sum(rows[u]["lenient"] for u in common) / len(common),
             "status": dict(st), "trunc_rate": trunc,
             "invalid_rate": sum(rows[u]["grade"]["status"].startswith("invalid") for u in common) / len(common),
             "gen_len_median": gl[len(gl) // 2], "gen_len_p90": gl[int(0.9 * (len(gl) - 1))],
             "max_new": rows[common[0]]["max_new"]}
        if d != dref:
            pairs = [(int(ref[u]["grade"]["correct"]), int(rows[u]["grade"]["correct"])) for u in common]
            e["loss_pp"] = 100 * sum(a - b for a, b in pairs) / len(pairs)
            e["loss_ci95"] = boot_ci(pairs)
            e["ref_right_short_wrong"] = sum(a == 1 and b == 0 for a, b in pairs)
            e["ref_wrong_short_right"] = sum(a == 0 and b == 1 for a, b in pairs)
        out["depths"][d] = e
    r = out["depths"].get(dref)
    if r:
        ch = CHANCE.get(ds, 0.0)
        out["flag"] = ("floor" if r["acc"] < max(0.15, ch + 0.05) else "ceiling" if r["acc"] > 0.95 else "ok")
    return out


table = []
for (model, ds), by_depth in sorted(recs.items()):
    table.append(summarize(model, ds, by_depth))
    strata = sorted({r["stratum"] for d in by_depth.values() for r in d.values()})
    if len(strata) > 1:
        for s in strata:
            table.append(summarize(model, ds, by_depth, s))
table = [t for t in table if t]
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump({"tag": args.tag, "split": args.split, "rows": table}, open(args.out, "w"), indent=1)
for t in table:
    line = f"{t['model']:8s} {t['ds']:9s} {t['stratum']:11s} {t.get('flag','?'):7s} "
    for d, e in t["depths"].items():
        line += f"| d{d}: {100*e['acc']:5.1f}% ({100*e['acc_lenient']:4.1f}) n={e['n']:3d} tr={100*e['trunc_rate']:4.1f}% L={e['gen_len_median']:5d} "
        if "loss_pp" in e:
            ci = e["loss_ci95"]
            line += f"loss={e['loss_pp']:+5.1f} [{ci[0]:+.1f},{ci[1]:+.1f}] ({e['ref_right_short_wrong']}/{e['ref_wrong_short_right']}) "
    print(line)
