"""lf_v5 equal-latency frontier: lane methods vs the serial-round frontier at the same measured latency.
Serial frontier per (B, ctx): log KL interpolated linearly in latency between measured serial points r8..r13 (r9/r11/r13
quality from the sv serial arms). For each lane method: KL_serial(t_method) / KL_method (> 1: the method is better than
serial depth reduction at equal latency). Quality from one aggregate JSON (dev or test), latency from bench JSONs.
python scripts/lf_v5_frontier.py --quality analysis/lf_v5/q4s_dev.json,analysis/lf_v5/s0_dev.json --bench results/lf_v5/bench/bench_hser.json,results/lf_v5/bench/bench_hlane.json --out analysis/lf_v5/frontier_dev.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quality", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="huginn")
a = ap.parse_args()
Q = {}
for f in a.quality.split(","):
    for r in json.load(open(f)):
        if r["model"] != a.model or not r.get("done", True):
            continue
        Q[(r["panel"], r["arm"], r["tag"].split("_")[-2] if r["arm"] in ("jac", "lxe") else r["arm"])] = r["kl"]
# map quality keys to bench item names
def qual(panel, item):
    if item.startswith("r") and item[1:].isdigit():
        return Q.get((panel, "jac", item)) or Q.get((panel, item, item))
    if item.endswith("lxe") and item.startswith("r"):
        return Q.get((panel, "lxe", item[:-3]))
    return Q.get((panel, item, item))
B = [r for f in a.bench.split(",") for r in json.load(open(f))]
lat = {(r["B"], r["ctx"], r["item"]): r["ms"] for r in B if "ms" in r}  # rows without ms: OOM or skipped
SER = ["r8", "r9", "r10", "r11", "r12", "r13"]
LANE = sorted({r["item"] for r in B if r["item"][:2] in ("l2", "l3")} | {"r8lxe", "r10lxe"})
out = []
for panel in ("nat", "sol"):
    for (b, c) in sorted({(k[0], k[1]) for k in lat}):
        pts = [(lat[(b, c, s)], np.log(qual(panel, s))) for s in SER if (b, c, s) in lat and qual(panel, s)]
        if len(pts) < 3:
            continue
        pts.sort()
        xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        for m in LANE:
            if (b, c, m) not in lat or not qual(panel, m):
                continue
            t = lat[(b, c, m)]
            ks = float(np.exp(np.interp(t, xs, ys))) if xs[0] <= t <= xs[-1] else None
            out.append(dict(panel=panel, B=b, ctx=c, item=m, ms=t, kl=qual(panel, m), kl_serial_eq=ks,
                            gain=(ks / qual(panel, m)) if ks else None))
json.dump(out, open(a.out, "w"), indent=1)
for panel in ("nat", "sol"):
    for c in sorted({o["ctx"] for o in out}):
        print(f"== {panel} ctx{c}: KL_serial_at_equal_latency / KL_method (>1 = lanes beat serial depth reduction)")
        items = sorted({o["item"] for o in out if o["panel"] == panel})
        print("item     " + " ".join(f"B{b:<6d}" for b in sorted({o['B'] for o in out})))
        for m in items:
            row = {o["B"]: o for o in out if o["panel"] == panel and o["ctx"] == c and o["item"] == m}
            print(f"{m:8s} " + " ".join((f"{row[b]['gain']:.3f}  " if b in row and row[b]["gain"] else "  -     ") for b in sorted({o['B'] for o in out})))
