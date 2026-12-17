"""lf_v3 S4: batch-aware execution policy from MEASURED tables.

Inputs: bench rows (lf_v3_bench JSON: model, item, kind, sched, map, impl, B, ctx, ms, kv_bytes, oom) and the dev quality
table (lf_v3_agg JSON rows: model, sched, map, arm, kl). Every executable configuration = (schedule, map, kind, impl);
its quality is the dev KL of the same schedule under the same map (fold and pruned fold of a cold arm are the same
function, verified exactly), its cost the measured whole-token latency at (B, ctx).
Policy: for each (B, ctx) and quality budget tau (KL vs native full), run the fastest configuration with KL <= tau that
fits in memory. Reported against static choices (one configuration for every batch / context): regret = latency of the
static choice / latency of the batch-aware choice at the same quality budget (inf where the static choice OOMs).
python analysis/lf_v3_select.py --bench $LF_RAW/lf_v3/bench --quality analysis/lf_v3/k1_dev.json --out analysis/lf_v3/s4_policy.json
"""
import argparse
import glob
import json
import os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True)
ap.add_argument("--quality", required=True, help="comma-separated lf_v3_agg JSON files")
ap.add_argument("--panel", default="nat_dev")
ap.add_argument("--taus", default="0.005,0.01,0.02,0.05")
ap.add_argument("--out", required=True)
a = ap.parse_args()

Q = defaultdict(list)
MK = defaultdict(list)
for f in a.quality.split(","):
    for r in json.load(open(f)):
        if r["set"] != a.panel or r["arm"] not in ("jac", "pfs") or not r.get("done", True):
            continue
        Q[(r["model"], r["sched"], tuple(r["map"]), r["arm"])].append(r["kl"])
        if r["arm"] == "jac":
            MK[(r["model"], tuple(r["map"]))].append(r["map_kl"])  # same-map sequential (D loops) vs native full
Q = {k: sum(v) / len(v) for k, v in Q.items()}
MK = {k: sum(v) / len(v) for k, v in MK.items()}
CORR = {"jac": "jac", "ps.pf.sec.first": "pfs"}

rows = []
for f in sorted(glob.glob(f"{a.bench}/s*.json")):
    rows += json.load(open(f))
D = {"huginn": 32, "ouro14t": 4, "ouro26t": 4, "dory": 4}


def quality(r):
    m = r["model"]
    if r["kind"] == "native":
        return 0.0
    arm = CORR.get(r.get("corr", "jac"))
    if arm is None:
        return None
    mp = tuple(r["map"])
    if r["sched"] in ("1:1+", "1:1") and arm == "jac" and (m, mp) in MK:  # same-map sequential (incl. full map = no sharing)
        return MK[(m, mp)]
    return Q.get((m, r["sched"], mp, arm))


out = {}
for m in sorted({r["model"] for r in rows}):
    R = [r for r in rows if r["model"] == m and not r.get("oom")]
    oom = {(r["item"], r["B"], r["ctx"]) for r in rows if r["model"] == m and r.get("oom")}
    items = sorted({r["item"] for r in R})
    qi = {}
    for it in items:
        rr = next(r for r in R if r["item"] == it)
        qi[it] = quality(rr)
    grid = sorted({(r["B"], r["ctx"]) for r in rows if r["model"] == m})
    lat = {(r["item"], r["B"], r["ctx"]): r["ms"] for r in R}
    res = {"quality": qi, "policy": {}, "regret": {}}
    for tau in [float(x) for x in a.taus.split(",")]:
        ok = [it for it in items if qi[it] is not None and qi[it] <= tau]
        pol = {}
        for B, c in grid:
            cand = [(lat[(it, B, c)], it) for it in ok if (it, B, c) in lat]
            pol[f"B{B}_c{c}"] = min(cand)[1] if cand else None
        res["policy"][str(tau)] = pol
        reg = {}
        for it in ok:
            vals = []
            for B, c in grid:
                best = pol[f"B{B}_c{c}"]
                if best is None:
                    continue
                vals.append(float("inf") if (it, B, c) in oom or (it, B, c) not in lat else lat[(it, B, c)] / lat[(best, B, c)])
            reg[it] = {"max": max(vals) if vals else None, "mean": sum(v for v in vals if v != float("inf")) / max(1, sum(v != float("inf") for v in vals)),
                       "oom_cells": sum(v == float("inf") for v in vals)}
        res["regret"][str(tau)] = reg
    out[m] = res
    print(m, json.dumps({t: sorted(set(p.values()), key=str) for t, p in res["policy"].items()}))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
