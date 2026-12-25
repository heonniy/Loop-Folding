"""python scripts/lf_v11_benchagg.py <tag> [--json out] : median over independent processes of p50 / p95, range over processes, ratio to Full (nat) of the SAME process, tokens/s, memory"""
import glob, json, os, sys
import numpy as np
t = sys.argv[1]; D = {}; out = {}
for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v11/bench/{t}_r*.json")):
    R = json.load(open(f)); nat = {(r["B"], r["ctx"]): r.get("p50") for r in R if r["item"] == "nat"}
    for r in R: D.setdefault((r["model"], r["B"], r["ctx"], r["item"]), []).append({**r, "x": nat.get((r["B"], r["ctx"])) and r.get("p50") and r["p50"] / nat[(r["B"], r["ctx"])]})
last = None
for k in sorted(D, key=lambda k: (k[0], k[1], k[2], np.median([r.get("p50", 1e9) for r in D[k]]))):
    q = [r for r in D[k] if "p50" in r]
    if k[:3] != last: print(f"\n## {k[0]} B={k[1]} ctx={k[2]}"); last = k[:3]
    if not q: print(f"  {k[3]:16s} OOM ({len(D[k])} processes)"); out["|".join(map(str, k))] = dict(oom=True); continue
    p = [r["p50"] for r in q]; x = [r["x"] for r in q if r["x"]]; o = dict(n=len(q), p50=float(np.median(p)), lo=min(p), hi=max(p), p95=float(np.median([r["p95"] for r in q])), x_full=float(np.median(x)) if x else None, tok_s=float(np.median([r["tok_s"] for r in q])), kv_gb=q[0]["kv_bytes"] / 2 ** 30, state_mb=q[0].get("state_bytes", 0) / 2 ** 20, peak_gb=max(r["peak"] for r in q) / 2 ** 30, calls=q[0].get("F_calls"), lanes=q[0].get("lane_evals")); out["|".join(map(str, k))] = o
    print(f"  {k[3]:16s} p50 {o['p50']:.3f} [{o['lo']:.3f},{o['hi']:.3f}] p95 {o['p95']:.3f}  xFull {o['x_full'] or 0:.3f}  tok/s {o['tok_s']:.0f}  KV {o['kv_gb']:.2f}G state {o['state_mb']:.0f}M peak {o['peak_gb']:.1f}G  calls {o['calls']} lanes {o['lanes']}  n={o['n']}")
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
