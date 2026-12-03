"""E0-2 timeline analysis of an Nsight Systems trace (exported to SQLite).

For every NVTX range (decode_{eager,graph}_B*_c*_d*) we map the CUDA runtime API calls issued inside the range to
their GPU kernels (correlationId; graph replays traced with --cuda-graph-trace=node) and report:
  GPU span, busy time (union of kernel intervals), idle gap fraction, kernels per step, median kernel duration,
  and the top kernel classes by GPU time.

nsys export --type sqlite -o X.sqlite X.nsys-rep
python analysis/e02_nsys.py X.sqlite --steps 32 --out results/category0/e02_nsys_X.json
"""
import argparse
import json
import re
import sqlite3
import statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--out", required=True)
args = ap.parse_args()

con = sqlite3.connect(args.db)
cur = con.cursor()
tables = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
strings = dict(cur.execute("select id, value from StringIds"))

nv = cur.execute("select start, end, text, textId from NVTX_EVENTS where end is not null").fetchall()
ranges = []
for s, e, text, tid in nv:
    name = text if text else strings.get(tid, "")
    if name and name.startswith("decode_"):
        ranges.append((s, e, name))
ranges.sort()

api = cur.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
api.sort()
kern = cur.execute("select start, end, correlationId, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
by_corr = defaultdict(list)
for s, e, c, sn, dn in kern:
    by_corr[c].append((s, e, strings.get(sn, str(sn))))


def kclass(n):
    n = n.lower()
    for k, pat in [("gemm", r"gemm|cutlass|cublas|sm90_xmma|nvjet"), ("attention", r"flash|fmha|attention|efficient"),
                   ("norm", r"norm"), ("softmax", r"softmax"), ("reduce", r"reduce"),
                   ("copy/index", r"copy|index|scatter|gather|cat"), ("elementwise", r"elementwise|vectorized|unrolled")]:
        if re.search(pat, n):
            return k
    return "other"


out = []
for s, e, name in ranges:
    corr = [c for a, b, c in api if a >= s and b <= e]
    ks = sorted(k for c in corr for k in by_corr.get(c, []))
    if not ks:
        continue
    span = ks[-1][1] - ks[0][0]
    busy, cs, ce = 0, ks[0][0], ks[0][1]
    for a, b, _ in ks[1:]:
        if a > ce:
            busy += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    busy += ce - cs
    durs = [b - a for a, b, _ in ks]
    cls = defaultdict(int)
    names = defaultdict(int)
    for a, b, n in ks:
        cls[kclass(n)] += b - a
        names[n] += b - a
    tot = sum(durs)
    row = {"range": name, "n_api": len(corr), "n_kernels": len(ks), "kernels_per_step": len(ks) / args.steps,
           "gpu_span_ms": span / 1e6, "gpu_busy_ms": busy / 1e6, "idle_frac": 1 - busy / span,
           "cpu_range_ms": (e - s) / 1e6, "per_step_span_ms": span / 1e6 / args.steps,
           "kernel_dur_median_us": st.median(durs) / 1e3, "kernel_dur_p90_us": sorted(durs)[int(0.9 * len(durs))] / 1e3,
           "frac_kernels_under_10us": sum(d < 10_000 for d in durs) / len(durs),
           "class_time_frac": {k: v / tot for k, v in sorted(cls.items(), key=lambda x: -x[1])},
           "top_kernels": [(n[:80], v / tot) for n, v in sorted(names.items(), key=lambda x: -x[1])[:8]]}
    out.append(row)
    print(f"{name:32s} k/step {row['kernels_per_step']:7.1f} step {row['per_step_span_ms']:7.2f}ms "
          f"idle {100 * row['idle_frac']:5.1f}% kmed {row['kernel_dur_median_us']:6.1f}us "
          f"<10us {100 * row['frac_kernels_under_10us']:4.0f}% " +
          " ".join(f"{k}:{100 * v:.0f}%" for k, v in list(row["class_time_frac"].items())[:4]))
json.dump(out, open(args.out, "w"), indent=1)
