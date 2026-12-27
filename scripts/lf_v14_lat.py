"""lf_v14 final timing tables. python scripts/lf_v14_lat.py
Every ratio is formed inside one process, then the median over the independent processes is taken. seq = Full on the same runner (main reference), nat = Full on the original runner."""
import glob, json, os
import numpy as np
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; D = {}; out = {}
for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v14/bench/fin_r*.json")):
    for r in json.load(open(f)): D.setdefault((r["model"], r["B"], r["ctx"]), {}).setdefault(f, {})[r["item"]] = r
md = lambda v: float(np.median(v))  # noqa
for m in ("ouro14t", "ouro26t", "huginn"):
    S = Z[m]["pick"]; q = ["p013"] if m != "huginn" else ["mix13", "mix20"]; F_ = Z[m]; cols = list(dict.fromkeys(x for x in [S, F_["r_pick"], F_["r_partner"], F_["pick5"], "B13", "N", "N_P", "base", *q, "seq", "nat"] if x))
    print(f"\n### {m}: p50 / p95 ms\n| B x ctx | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
    K = [(B, c) for B in (1, 8, 32) for c in (512, 2048)]
    for B, c in K:
        P = D.get((m, B, c), {}); g = lambda n: [p[n] for p in P.values() if n in p and "p50" in p[n]]  # noqa
        print(f"| {B} x {c} | " + " | ".join(f"{md([r['p50'] for r in g(n)]):.2f} / {md([r['p95'] for r in g(n)]):.2f}" if g(n) else "OOM" for n in cols) + " |")
        out[f"{m}|{B}|{c}"] = {n: dict(n=len(g(n)), p50=md([r["p50"] for r in g(n)]), p95=md([r["p95"] for r in g(n)]), lo=min(r["p50"] for r in g(n)), hi=max(r["p50"] for r in g(n)), tok_s=md([r["tok_s"] for r in g(n)]), state_mb=g(n)[0]["state_bytes"] / 2 ** 20 if g(n)[0].get("state_bytes") else 0, peak_gb=max(r["peak"] for r in g(n)) / 2 ** 30) if g(n) else dict(oom=len(P)) for n in cols + ["off"]}
    print(f"\n### {m}: {S} divided by ... [min, max over processes]\n| B x ctx | seq | nat | B13 | " + " | ".join(q) + " |\n|" + "---|" * (4 + len(q)))
    for B, c in K:
        P = D.get((m, B, c), {}); row = []
        for n in ["seq", "nat", "B13", *q]:
            x = [p[S]["p50"] / p[n]["p50"] for p in P.values() if S in p and n in p and "p50" in p[S] and "p50" in p[n]]; row.append(f"{md(x):.3f} [{min(x):.2f}, {max(x):.2f}]" if x else "OOM")
            if x: out[f"{m}|{B}|{c}"][f"{S}/{n}"] = [md(x), min(x), max(x)]
        print(f"| {B} x {c} | " + " | ".join(row) + " |")
    print(f"\n### {m}: ms added by each part (difference inside a process)\n| B x ctx | folded backbone only | + V12 predictor | + V11 H | V13 H instead | V14 pick instead (H, K, R) | processes |\n|---|---|---|---|---|---|---|")
    for B, c in K:
        P = [p for p in D.get((m, B, c), {}).values() if all("p50" in p.get(n, {}) for n in ("off", "N_P", "N", "B13", S))]
        if not P: print(f"| {B} x {c} | OOM | | | | | |"); continue
        d = lambda a, b: md([p[a]["p50"] - p[b]["p50"] for p in P])  # noqa
        v = [md([p["off"]["p50"] for p in P]), d("N_P", "off"), d("N", "N_P"), d("B13", "N_P"), d(S, "N_P")]; out[f"{m}|{B}|{c}"]["parts"] = v; print(f"| {B} x {c} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {len(P)} |")
for m, z in Z.items():      # saving target of R: both main conditions at least 5% faster than the same maps applied everywhere
    if not z["r_pick"]: print(f"\nR {m}: no arm qualified on validation"); continue
    v = {f"{B}x2048": md([p[z["r_pick"]]["p50"] / p[z["r_partner"]]["p50"] for p in D[m, B, 2048].values() if "p50" in p.get(z["r_pick"], {}) and "p50" in p.get(z["r_partner"], {})]) for B in (1, 8)}; out[f"{m}|R"] = dict(arm=z["r_pick"], partner=z["r_partner"], ratio=v, time_ok=max(v.values()) <= .95); print(f"\nR {m}: {z['r_pick']} / {z['r_partner']}", v, "time part met" if max(v.values()) <= .95 else "time part NOT met")
json.dump(out, open("analysis/lf_v14/latency.json", "w"), indent=1)
