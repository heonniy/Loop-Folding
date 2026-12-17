"""lf_v3 markdown tables for the reports, generated from the aggregate JSON files (no hand-copied numbers).
python analysis/lf_v3_tables.py --dir analysis/lf_v3 --bench results/lf_v3/bench > analysis/lf_v3/tables.md"""
import argparse
import glob
import json
import os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="analysis/lf_v3")
ap.add_argument("--bench", default="results/lf_v3/bench")
a = ap.parse_args()
MODELS = ["huginn", "ouro14t", "ouro26t", "dory"]
PRIMARY = {"huginn": [31] * 32, "ouro14t": [0, 3, 3, 3], "ouro26t": [0, 3, 3, 3], "dory": [3, 3, 3, 3]}


def load(n):
    p = f"{a.dir}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else []


def mname(mp, m):
    D = len(PRIMARY[m])
    if mp == PRIMARY[m]:
        return "primary"
    if mp == list(range(D)):
        return "full"
    return "_".join(map(str, mp)) if D <= 4 else "other"


def pool(rows, key):
    """token-weighted pooling of rows sharing key(r) over panels"""
    g = defaultdict(lambda: defaultdict(float))
    for r in rows:
        k = key(r)
        t = r["tokens"]
        for q in ("kl", "klm", "dnll", "agree", "agreem", "hidf", "hidmf", "map_kl", "map_dnll"):
            g[k][q] += r[q] * t
        g[k]["tok"] += t
        g[k]["F"] = r["F_per_tok"]
        g[k]["done"] = g[k].get("done", 1) and r["done"]
    out = {}
    for k, v in g.items():
        t = v["tok"]
        out[k] = {q: v[q] / t for q in v if q not in ("tok", "F", "done")} | {"tok": t, "F": v["F"], "done": v["done"]}
    return out


def ppl(d):
    import math
    return math.exp(d)


print("## K1/K2: KV map, primary protocol (mapseq prefill, physical banks), dev 32 docs/panel, cold arm\n")
k = [r for r in load("k1_dev") + load("k2_dev") if r["arm"] == "jac" and r["prefill"] == "mapseq"]
for panel in ("nat_dev", "sol_dev"):
    print(f"### {panel}\n")
    print("| model | map | schedule | F/tok | KL vs full | KL vs same-map seq | PPL ratio | top-1 agree | hidden err (final) | same-map seq KL (sharing-only loss) |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    P = pool([r for r in k if r["set"] == panel], lambda r: (r["model"], mname(r["map"], r["model"]), r["sched"]))
    for (m, mp, s), v in sorted(P.items(), key=lambda x: (MODELS.index(x[0][0]), x[0][1], x[1]["F"])):
        print(f"| {m} | {mp} | `{s}` | {v['F']} | {v['kl']:.2e} | {v['klm']:.2e} | {ppl(v['dnll']):.4f} | {v['agree']:.3f} | {v['hidf']:.3f} | "
              f"{v['map_kl']:.2e} (x{ppl(v['map_dnll']):.4f}){'' if v['done'] else ' *'} |")
    print()

print("## C1/C4: correctors, oracles and informative lanes, primary map, dev (nat + sol pooled)\n")
c = load("c1_dev")
P = pool([r for r in c if r["done"]], lambda r: (r["model"], r["sched"], r["arm"]))
cur = None
for (m, s, arm), v in sorted(P.items(), key=lambda x: (MODELS.index(x[0][0]), x[0][1], x[1]["kl"])):
    if (m, s) != cur:
        print(f"\n**{m} `{s}`**\n\n| arm | KL vs full | KL vs same-map seq | PPL ratio | agree | hidden err |\n|---|---:|---:|---:|---:|---:|")
        cur = (m, s)
    print(f"| {arm} | {v['kl']:.2e} | {v['klm']:.2e} | {ppl(v['dnll']):.4f} | {v['agree']:.3f} | {v['hidf']:.3f} |")
print()

c2 = load("c2_ceiling")
if c2:
    print("## C2: span ceiling of deployable correction features (median over lanes x rounds x tokens)\n")
    print("| run | input err | rho (error transmission / loop) | eta this round | eta + prev round | eta all | eta random |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for kk, v in sorted(c2.items()):
        s = v["summary"]
        print(f"| {kk.split('/')[-1][3:]} | {s.get('err_in/ALL', 0):.3f} | {s.get('rho/ALL', 0):.3f} | {s.get('eta_cur/ALL', 0):.3f} | "
              f"{s.get('eta_prev/ALL', 0):.3f} | {s.get('eta_all/ALL', 0):.3f} | {s.get('eta_rand/ALL', 0):.4f} |")
    print()

t = load("test")
if t:
    print("## C6: fresh test of the frozen finalists\n")
    for panel in ("nat_test", "sol_test", "nat_long"):
        rows = [r for r in t if r["set"] == panel]
        if not rows:
            continue
        print(f"### {panel}\n")
        print("| model | job | map | arm | F/tok | KL vs full | PPL ratio | top-1 agree | hidden err | same-map seq KL | tokens |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(rows, key=lambda r: (MODELS.index(r["model"]), r["F_per_tok"], r["tag"], r["arm"])):
            print(f"| {r['model']} | {r['tag'].split('_', 2)[2].rsplit('_', 1)[0]} | {mname(r['map'], r['model'])} | {r['arm']} | {r['F_per_tok']} | "
                  f"{r['kl']:.2e} | {r['ppl_ratio']:.4f} | {r['agree']:.3f} | {r['hidf']:.3f} | {r['map_kl']:.2e} | {r['tokens']}{'' if r['done'] else '*'} |")
        print()

bench = []
for f in sorted(glob.glob(f"{a.bench}/s[01]_*.json") + glob.glob(f"{a.bench}/s0[bcd]_*.json")):
    bench += json.load(open(f))
if bench:
    print("## S0/S1: measured whole-token latency (CUDA graph, exclusive H200, BF16), ms; speedup vs native in ()\n")
    for m in MODELS:
        R = [r for r in bench if r["model"] == m]
        if not R:
            continue
        cells = sorted({(r["B"], r["ctx"]) for r in R})
        items = []
        for r in R:
            if r["item"] not in items:
                items.append(r["item"])
        print(f"### {m}\n")
        print("| item | kind | impl | " + " | ".join(f"B{b} c{c}" for b, c in cells) + " |")
        print("|---|---|---|" + "---:|" * len(cells))
        for it in items:
            rr = {(r["B"], r["ctx"]): r for r in R if r["item"] == it}
            first = next(iter(rr.values()))
            vals = []
            for cell in cells:
                r = rr.get(cell)
                nat = next((x for x in R if x["item"] == "nat" and (x["B"], x["ctx"]) == cell and not x.get("oom")), None)
                if r is None:
                    vals.append("")
                elif r.get("oom"):
                    vals.append("OOM")
                else:
                    vals.append(f"{r['ms']:.1f}" + (f" ({nat['ms'] / r['ms']:.2f}x)" if nat else ""))
            print(f"| {it} | {first.get('kind', '')} | {first.get('impl', '')} | " + " | ".join(vals) + " |")
        print()
        print("KV bytes allocated (GiB) at the largest measured context and B=8 (or smallest B):\n")
        cmax = max(r["ctx"] for r in R)
        bsel = 8 if any(r["B"] == 8 for r in R) else min(r["B"] for r in R)
        print("| item | KV GiB | peak GiB |\n|---|---:|---:|")
        for it in items:
            r = next((x for x in R if x["item"] == it and x["B"] == bsel and x["ctx"] == cmax and not x.get("oom")), None)
            if r:
                print(f"| {it} | {r['kv_bytes'] / 2 ** 30:.2f} | {r['peak_bytes'] / 2 ** 30:.2f} |")
        print()
