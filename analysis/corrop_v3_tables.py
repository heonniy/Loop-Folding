"""corrop-v3: markdown tables from analysis/corrop_report.py outputs (win / stride) and scripts/corrop_v3_paths.py.

python analysis/corrop_v3_tables.py win results/corrop_v3/V2/win_ouro14t_cal_a.json [--K 1,2,4] [--methods a,b]
python analysis/corrop_v3_tables.py stride results/corrop_v3/V2/stride_ouro14t_cal_a.json [--sort kl]
python analysis/corrop_v3_tables.py paths results/corrop_v3/V3/paths_huginn_oldcal.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["win", "stride", "paths"])
ap.add_argument("files", nargs="+")
ap.add_argument("--K", default="1,2,4")
ap.add_argument("--methods", default="")
ap.add_argument("--windows", default="")
ap.add_argument("--sort", default="")
ap.add_argument("--tau", default="0.001")
args = ap.parse_args()
keep = set(args.methods.split(",")) if args.methods else None


def f(x, n=3):
    if x is None:
        return "–"
    if isinstance(x, float) and (abs(x) < 1e-2 or abs(x) >= 1e3) and x != 0:
        return f"{x:.{n - 1}e}"
    return f"{x:.{n}g}" if isinstance(x, float) else str(x)


def ci(v):
    if not isinstance(v, dict):
        return "–"
    d = v.get("diff", v.get("mean"))
    lo, hi = v.get("lo"), v.get("hi")
    for k in ("ci95", "ci"):
        if lo is None and k in v:
            lo, hi = v[k]
    return f"{f(d)} [{f(lo)}, {f(hi)}]"


for fn in args.files:
    R = json.load(open(fn))
    if args.what == "paths":
        print(f"\n### {fn} ({R['model']}, {R['n_problems']}x{R['npos']}, D={R['D']})\n")
        print("| path | size | KL mean | mismatch |\n|---|---|---|---|")
        rows = list(R["reference_paths"].values()) + R.get("all_subsets", []) + R.get("greedy", [])
        rows.sort(key=lambda v: (v["size"], v["kl_mean"]))
        for v in rows:
            print(f"| {','.join(map(str, v['path'])) if v['size'] <= 12 else '…' + ','.join(map(str, v['path'][-6:]))} | {v['size']} | {f(v['kl_mean'])} | {f(v['mismatch'])} |")
        continue
    for model, M in R["models"].items():
        if args.what == "win":
            for w, W in M.items():
                if args.windows and w not in args.windows.split(","):
                    continue
                Ks = args.K.split(",")
                print(f"\n### {model} {w} ({fn})\n")
                print("| method | " + " | ".join(f"K{k} KL / mm" for k in Ks) + f" | rounds→{args.tau} | ΔKL vs ref K{Ks[-1]} (95% CI) |")
                print("|---|" + "---|" * (len(Ks) + 2))
                for meth, e in W.items():
                    if keep and meth not in keep:
                        continue
                    cells = []
                    for k in Ks:
                        q = e["K"].get(k)
                        cells.append("–" if not q else f"{f(q['kl_mean'])} / {f(q['mismatch'])}")
                    rt = e.get(f"rounds_to_{args.tau}", {})
                    rts = f"{f(rt.get('mean_capped'))} ({f(rt.get('reached_frac'))})" if rt else "–"
                    q = e["K"].get(Ks[-1]) or {}
                    print(f"| {meth} | " + " | ".join(cells) + f" | {rts} | {ci(q.get('vs_ref_kl'))} |")
        else:
            print(f"\n### {model} ({fn})\n")
            print("| schedule | method | rounds | evals | KL mean | KL p90 | mismatch | ΔKL vs ref (95% CI) |")
            print("|---|---|---|---|---|---|---|---|")
            items = list(M.items())
            if args.sort == "kl":
                items.sort(key=lambda kv: kv[1].get("kl_mean", 9e9))
            for key, e in items:
                s, meth = key.split("|", 1)
                if keep and meth not in keep:
                    continue
                print(f"| {s} | {meth} | {f(e.get('rounds_mean'))} | {f(e.get('evals_mean'))} | {f(e.get('kl_mean'))} | "
                      f"{f(e.get('kl_p90'))} | {f(e.get('mismatch'))} | {ci(e.get('vs_ref_kl'))} |")
