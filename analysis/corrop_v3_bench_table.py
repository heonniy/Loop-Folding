"""corrop-v3 V5: H200 bf16 recurrent-core latency summary (scripts/corrop_v3_benchmark.py outputs).

Per model / (B, ctx): CUDA-graph median ms per decode step of the recurrent core for native depth D (sequential) and
every schedule|kernel, speedup = native / item, P95 and the grouped-call correctness check. Paths: '|path'.

python analysis/corrop_v3_bench_table.py results/corrop_v3/V5/bench_*.json --out results/corrop_v3/V5/bench_summary.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = {}
for fn in args.files:
    b = json.load(open(fn))
    M = out.setdefault(b["model"], {"device": b.get("device"), "D": b.get("D"), "rows": {}})
    for row in b["rows"]:
        if "sched" not in row:
            M["rows"][f"B{row['B']}_ctx{row['ctx']}"] = {"skipped": row.get("skipped")}
            continue
        nat = row["seq_graph"]["med"]
        e = {"native_ms": nat, "native_eager_ms": row["seq_eager"]["med"],
             "group_check_max_rel": max(row.get("group_check_max_rel", {}).values() or [0.0]), "items": {}}
        for k, v in row["sched"].items():
            if "graph" in v:
                e["items"][k] = {"ms": v["graph"]["med"], "p95": v["graph"].get("p95"), "rounds": v["rounds"],
                                 "evals": v["evals"], "speedup": nat / v["graph"]["med"]}
            else:
                e["items"][k] = {"failed": v.get("failed")}
        M["rows"][f"B{row['B']}_ctx{row['ctx']}"] = e
json.dump(out, open(args.out, "w"), indent=1)
for m, M in out.items():
    keys = [k for k, r in M["rows"].items() if "items" in r]
    items = sorted({i for k in keys for i in M["rows"][k]["items"]})
    print(f"\n### {m} ({M['device']}, D={M['D']}) — speedup vs native (CUDA graph, median); native ms in header\n")
    print("| item | rounds | evals | " + " | ".join(f"{k} ({M['rows'][k]['native_ms']:.1f} ms)" for k in keys) + " |")
    print("|---|---|---|" + "---|" * len(keys))
    for it in items:
        c = [M["rows"][k]["items"].get(it, {}) for k in keys]
        r0 = next((x for x in c if "rounds" in x), {})
        print(f"| {it} | {r0.get('rounds', '–')} | {r0.get('evals', '–')} | " +
              " | ".join(f"{x['speedup']:.2f}×" if "speedup" in x else "–" for x in c) + " |")
