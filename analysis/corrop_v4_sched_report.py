"""corrop-v4 A2 exact-prefix schedule screen aggregation (scripts/corrop_v4_sched.py stores).

Per item|method: mean KL, top-1 mismatch, rounds, evals, hidden error, KL p95; paired ratio of every method to Jacobi
on the same schedule (group bootstrap 2000, problem groups).

python analysis/corrop_v4_sched_report.py --store DIR --out results/corrop_v4/A/a2_screen_dev.json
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
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
rows = [json.loads(l) for s in args.store for f in sorted(glob.glob(f"{s}/rows/*.jsonl")) for l in open(f)]
cell = defaultdict(dict)
for r in rows:
    cell[r["item"]][(r["uid"], r["pos"])] = r
out = {"n_rows": len(rows), "problems": len({r["uid"] for r in rows}), "cells": {}, "vs_jac": {}}
for k, d in sorted(cell.items()):
    v = list(d.values())
    kl = sorted(x["kl"] for x in v)
    out["cells"][k] = {"n": len(v), "kl": sum(kl) / len(kl), "kl_p95": kl[int(.95 * (len(kl) - 1))],
                       "mm": 1 - sum(x["agree"] for x in v) / len(v), "rounds": v[0]["rounds"],
                       "evals": sum(x["evals"] for x in v) / len(v), "hid_err": sum(x["hid_err"] for x in v) / len(v)}
for k in out["cells"]:
    it, m = k.split("|", 1)
    j = f"{it}|jac"
    if m == "jac" or j not in cell:
        continue
    A, B = cell[k], cell[j]
    common = sorted(set(A) & set(B))
    grp = defaultdict(list)
    for c in common:
        grp[A[c]["group"]].append(c)
    gs = sorted(grp)

    def st(gl):
        cs = [c for g in gl for c in grp[g]]
        return sum(A[c]["kl"] for c in cs) / max(1e-30, sum(B[c]["kl"] for c in cs))
    rng = random.Random(0)
    bs = sorted(st([rng.choice(gs) for _ in gs]) for _ in range(args.boot))
    out["vs_jac"][k] = {"n": len(common), "groups": len(gs), "kl_ratio": st(gs),
                        "ci": [bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]]}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
items = sorted({k.split("|")[0] for k in out["cells"]})
meths = sorted({k.split("|", 1)[1] for k in out["cells"]}, key=lambda m: (m != "jac", m))
print("| item | " + " | ".join(meths) + " |\n|---|" + "---|" * len(meths))
for it in items:
    print(f"| {it} | " + " | ".join(f"{out['cells'][f'{it}|{m}']['kl']:.2e}" if f"{it}|{m}" in out["cells"] else "-"
                                     for m in meths) + " |")
print()
for k, c in out["vs_jac"].items():
    print(f"{k:28s} ratio {c['kl_ratio']:.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}] n={c['n']}")
