"""lf_v12 timing tables: ratios are taken inside one process (same warm GPU, shuffled order) and then the median over processes. python scripts/lf_v12_lat.py <tag> <config> <out.json>
refs: seq = Full on this engine (main), nat = original engine, R11, and the fastest arm of the sequential alternatives. Also the cost split: S - N (update), N - N_P (V11 H), N_P - off (P), dxk - dx0-free arm (delayed KV)."""
import glob, json, os, sys
import numpy as np
t, c, dst = sys.argv[1:4]; MAP = json.load(open("configs/lf_v12/waves/test.json"))["map"]; D = {}
for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v12/bench/{t}_r*.json")):
    for r in json.load(open(f)): D.setdefault((r["model"], r["B"], r["ctx"]), {}).setdefault(os.path.basename(f), {})[r["item"]] = r
med = lambda v: [float(np.median(v)), float(min(v)), float(max(v)), len(v)]; out = {}
for (m, B, x), P in sorted(D.items()):
    items = sorted({i for r in P.values() for i in r}); o = out[f"{m}|{B}|{x}"] = {}
    for i in items:
        q = [r for r in P.values() if i in r]; ok = [r for r in q if "p50" in r[i]]; e = o[i] = dict(processes=len(q), oom=len(q) - len(ok))
        if not ok: continue
        e.update(p50=med([r[i]["p50"] for r in ok]), p95=med([r[i]["p95"] for r in ok]), tok_s=med([r[i]["tok_s"] for r in ok]), state_mb=ok[0][i].get("state_bytes", 0) / 2 ** 20, kv_gb=ok[0][i]["kv_bytes"] / 2 ** 30, peak_gb=max(r[i]["peak"] for r in ok) / 2 ** 30, calls=ok[0][i].get("F_calls"), lanes=ok[0][i].get("lane_evals"))
        for ref in ("seq", "nat", "R11", "p03", "p013", "mix8", "mix13", "mix20", "mix32"):
            z = [r[i]["p50"] / r[ref]["p50"] for r in ok if ref in r and "p50" in r[ref]]
            if z: e["x_" + ref] = med(z)
    S = MAP[m]["S"]
    for n, a, b in (("update S - N", S, "N"), ("V11 H: N - N_P", "N", "N_P"), ("P: N_P - off", "N_P", "off"), ("delayed KV: S_dxk - S", "S_dxk", S), ("S - R11", S, "R11"), ("S - I", S, MAP[m]["I"])):
        z = [r[a]["p50"] - r[b]["p50"] for r in P.values() if a in r and b in r and "p50" in r[a] and "p50" in r[b]]
        if z: o["[" + n + "] ms"] = med(z)
json.dump(out, open(dst, "w"), indent=1)
for k, o in out.items():
    print("\n##", k)
    for i, e in sorted(o.items(), key=lambda q: q[1]["p50"][0] if isinstance(q[1], dict) and "p50" in q[1] else 1e9):
        if isinstance(e, list): print(f"  {i:26s} {e[0]:+.2f} [{e[1]:+.2f},{e[2]:+.2f}]"); continue
        if "p50" not in e: print(f"  {i:10s} OOM {e['oom']}/{e['processes']}"); continue
        print(f"  {i:10s} p50 {e['p50'][0]:7.2f} [{e['p50'][1]:.2f},{e['p50'][2]:.2f}] p95 {e['p95'][0]:7.2f} tok/s {e['tok_s'][0]:6.0f} peak {e['peak_gb']:.1f}G state {e['state_mb']:.1f}M calls {e['calls']} lanes {e['lanes']} oom {e['oom']} n {e['p50'][3]} | " + " ".join(f"{r[2:]} {e[r][0]:.3f}" for r in e if r.startswith("x_")))
