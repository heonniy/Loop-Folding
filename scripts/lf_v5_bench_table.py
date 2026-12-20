"""print a latency table (ms, peak memory at the largest B) from lf_v5 bench JSONs
python scripts/lf_v5_bench_table.py results/lf_v5/bench/bench_ouro.json,results/lf_v5/bench/bench_ouro2.json item1,item2,...
"""
import json
import sys

d = [r for f in sys.argv[1].split(",") for r in json.load(open(f))]
L = {(r["B"], r["ctx"], r["item"]): r for r in d if "ms" in r}
its = sys.argv[2].split(",")
Bs = sorted({r["B"] for r in d})
for c in sorted({r["ctx"] for r in d}):
    print(f"ctx {c}: ms per token (tok/s at B{Bs[-1]}, peak GB at B{Bs[-1]})")
    print("item          " + " ".join(f"B{b:<7d}" for b in Bs))
    for i in its:
        cells = [f"{L[(b, c, i)]['ms']:8.2f}" if (b, c, i) in L else "     oom" for b in Bs]
        t = L.get((Bs[-1], c, i))
        print(f"{i:13s} " + " ".join(cells) + (f"   {t['tok_s']:7.0f} tok/s {t['peak_bytes'] / 1e9:5.1f}G" if t else ""))
