"""corrop-v5 tournament aggregation (scripts/corrop_v5_sched.py stores, item rows only).

Per item|method: n, mean / median / p95 KL vs native, top-1 mismatch, hidden error, rounds, evals, operator calls.
Paired (same uid, pos) ratio of mean KL vs the SAME item (same W/K/S) under the baseline method (default jac) with a
problem-group bootstrap 95% CI (2000), and MM difference (pp) with CI. Optional per depth-of-window stratification is
carried by the item names (x<a>w<W>k<K> = exact anchor a).

python analysis/corrop_v5_sched_report.py --store DIR [DIR..] --out results/corrop_v5/H2/x.json [--base jac]
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="jac")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--quiet", type=int, default=0)
args = ap.parse_args()
rows = []
for st in args.store:
    for f in sorted(glob.glob(f"{st}/rows/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("type", "item") == "item":
                rows.append(r)
cell = defaultdict(dict)
for r in rows:
    cell[r["item"]][(r["uid"], r["pos"])] = r


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def boot_ratio(a, b, keys, rng):
    """mean(a)/mean(b) over keys, group bootstrap by uid"""
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(k)
    us = sorted(by)
    out = []
    for _ in range(args.boot):
        s = [k for _u in (rng.choice(us) for _ in us) for k in by[_u]]
        den = sum(b[k] for k in s)
        out.append(sum(a[k] for k in s) / den if den > 0 else float("nan"))
    out = sorted(x for x in out if x == x)
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def boot_diff(a, b, keys, rng):
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(k)
    us = sorted(by)
    out = []
    for _ in range(args.boot):
        s = [k for _u in (rng.choice(us) for _ in us) for k in by[_u]]
        out.append(sum(a[k] - b[k] for k in s) / len(s))
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


rng = random.Random(20261209)
res = {"n_rows": len(rows), "base": args.base, "items": {}}
for it, c in sorted(cell.items()):
    kl = [r["kl"] for r in c.values()]
    mm = [1 - r["agree"] for r in c.values()]
    e = {"n": len(c), "kl_mean": sum(kl) / len(kl), "kl_med": q(kl, 0.5), "kl_p95": q(kl, 0.95),
         "mm": sum(mm) / len(mm), "hid_err": sum(r["hid_err"] for r in c.values()) / len(c),
         "rounds": sum(r["rounds"] for r in c.values()) / len(c), "evals": sum(r["evals"] for r in c.values()) / len(c),
         "op_calls": sum((r.get("matvecs") or 0) for r in c.values()) / len(c)}
    name, meth = it.split("|", 1)
    bk = f"{name}|{args.base}"
    if meth != args.base and bk in cell:
        keys = sorted(set(c) & set(cell[bk]))
        a = {k: c[k]["kl"] for k in keys}
        b = {k: cell[bk][k]["kl"] for k in keys}
        if keys and sum(b.values()) > 0:
            e["ratio_vs_base"] = sum(a.values()) / sum(b.values())
            e["ratio_ci"] = boot_ratio(a, b, keys, rng)
            am = {k: 1 - c[k]["agree"] for k in keys}
            bm = {k: 1 - cell[bk][k]["agree"] for k in keys}
            e["dmm_pp"] = 100 * sum(am[k] - bm[k] for k in keys) / len(keys)
            e["dmm_ci_pp"] = [100 * x for x in boot_diff(am, bm, keys, rng)]
    res["items"][it] = e
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
if not args.quiet:
    for it, e in res["items"].items():
        rr = f" ratio {e['ratio_vs_base']:.3f} [{e['ratio_ci'][0]:.3f},{e['ratio_ci'][1]:.3f}] dMM {e['dmm_pp']:+.2f}pp" \
            if "ratio_vs_base" in e else ""
        print(f"{it:42s} n {e['n']:4d} KL {e['kl_mean']:.3e} med {e['kl_med']:.2e} p95 {e['kl_p95']:.2e} "
              f"MM {100 * e['mm']:.2f}% ev {e['evals']:.0f}{rr}")
