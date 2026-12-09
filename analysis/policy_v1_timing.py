"""policy-v1 P5 timing summary: per model x batch x context, native (CUDA graph) vs each item's best measured mode
(static: CUDA graph; policy: eager with one host sync per round), speedup and realized policy actions.
python analysis/policy_v1_timing.py --files results/policy_v1/P5/bench*.json --out results/policy_v1/P5/timing_summary.json
"""
import argparse
import glob
import json
import os


def best(t):
    if not t:
        return None, None
    if "graph" in t:
        return t["graph"]["med"], "graph"
    return t["eager"]["med"], "eager"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted({f for p in a.files for f in glob.glob(p)})
    out = {}
    for f in files:
        d = json.load(open(f))
        key = os.path.basename(f)[:-5]
        rows = []
        for r in d["rows"]:
            if "skipped" in r:
                rows.append({"B": r["B"], "ctx": r["ctx"], "skipped": r["skipped"]})
                continue
            nat_g = r["native_total"].get("graph", {}).get("med")
            nat_e = r["native_total"]["eager"]["med"]
            items = {}
            for nm, it in r["items"].items():
                ms, mode = best(it.get("total"))
                rec = {"ms": ms, "mode": mode, "speedup_vs_native_graph": (nat_g / ms) if (ms and nat_g) else None,
                       "speedup_vs_native_eager": (nat_e / ms) if ms else None}
                for k in ("core_calls_per_token", "core_calls_per_token_first", "method", "policy", "policy_spec", "realised"):
                    if k in it:
                        rec[k] = it[k]
                items[nm] = rec
            rows.append({"B": r["B"], "ctx": r["ctx"], "native_graph_ms": nat_g, "native_eager_ms": nat_e, "items": items})
        out[key] = {"model": d.get("model"), "device": d.get("device"), "dtype": d.get("dtype"), "n": d.get("n"),
                    "reps": d.get("reps"), "note": d.get("note"), "rows": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    for k, v in out.items():
        print(f"== {k} ({v['model']}, {v['dtype']})")
        for r in v["rows"]:
            if "skipped" in r:
                print(f"  B{r['B']} ctx{r['ctx']}: skipped ({r['skipped']})")
                continue
            s = " ".join(f"{n}:{i['ms']:.1f}{'e' if i['mode'] == 'eager' else ''}"
                         + (f"(r{i['realised']['rounds_mean']:.1f})" if i.get("realised") else "")
                         for n, i in r["items"].items() if i["ms"])
            print(f"  B{r['B']} ctx{r['ctx']} native {r['native_graph_ms']:.1f}g/{r['native_eager_ms']:.1f}e | {s}")


if __name__ == "__main__":
    main()
