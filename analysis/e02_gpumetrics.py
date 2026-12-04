"""E0-2 in-kernel resource utilization from Nsight Systems GPU-metrics sampling (exported SQLite).

For each NVTX range (decode_* / group_*), averages every sampled GPU metric (SM Active, SM Issue, Tensor Active,
DRAM read/write bandwidth, ...) over the samples whose timestamps fall inside the GPU-side window of that range
(first..last kernel launched from the range). Sampling is device-wide, so the GPU must be otherwise idle.

nsys profile --gpu-metrics-devices=cuda-visible -t cuda,nvtx ...; nsys export --type sqlite ...
python analysis/e02_gpumetrics.py X.sqlite --out results/category0/e02_gpumetrics_X.json
"""
import argparse
import json
import sqlite3
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--out", required=True)
args = ap.parse_args()
cur = sqlite3.connect(args.db).cursor()
tables = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
strings = dict(cur.execute("select id, value from StringIds")) if "StringIds" in tables else {}
if "StringIds" not in tables and "GPU_METRICS" not in tables:
    raise SystemExit(f"empty or failed export (tables: {sorted(tables)[:8]})")
names = {}
if "TARGET_INFO_GPU_METRICS" in tables:
    for row in cur.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS"):
        names[row[0]] = row[1]
samples = cur.execute("select timestamp, metricId, value from GPU_METRICS").fetchall() if "GPU_METRICS" in tables else []
samples.sort()
nv = [(s, e, t if t else strings.get(tid, "")) for s, e, t, tid in
      cur.execute("select start, end, text, textId from NVTX_EVENTS where end is not null")]
api = cur.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
kern = defaultdict(list)
for s, e, c in cur.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
    kern[c].append((s, e))
import bisect  # noqa: E402
ts = [x[0] for x in samples]
out = []
for s, e, name in sorted(nv):
    if not name.startswith(("decode_", "group_")):
        continue
    ks = [k for a, b, c in api if a >= s and b <= e for k in kern.get(c, [])]
    if not ks:
        continue
    g0, g1 = min(k[0] for k in ks), max(k[1] for k in ks)
    i0, i1 = bisect.bisect_left(ts, g0), bisect.bisect_right(ts, g1)
    acc = defaultdict(list)
    for _, mid, v in samples[i0:i1]:
        acc[names.get(mid, str(mid))].append(v)
    row = {"range": name, "gpu_window_ms": (g1 - g0) / 1e6, "n_samples": i1 - i0,
           "metrics_mean": {k: sum(v) / len(v) for k, v in acc.items()}}
    out.append(row)
    keys = [k for k in row["metrics_mean"] if any(w in k for w in ("SM Active", "SM Issue", "Tensor Active",
                                                                   "DRAM Read", "DRAM Write", "SM Occupancy"))]
    print(f"{name:34s} {row['gpu_window_ms']:8.1f}ms n={row['n_samples']:5d} " +
          " ".join(f"{k.split(' [')[0]}={row['metrics_mean'][k]:.1f}" for k in sorted(keys)))
json.dump({"metric_names": sorted(set(names.values())), "ranges": out}, open(args.out, "w"), indent=1)
