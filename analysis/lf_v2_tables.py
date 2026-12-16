"""markdown tables from committed aggregates: python analysis/lf_v2_tables.py results/lf_v2/phase1/test1.json [more.json] > tables.md"""
import json
import sys

D = {"nat", "ref", "h2n", "T", "Tn", "hnat"}
for p in sys.argv[1:]:
    R = json.load(open(p))
    print(f"\n# {p}\n")
    for m in ("huginn", "ouro14t", "ouro26t", "dory"):
        q = [r for r in R if r["model"] == m]
        if not q:
            continue
        print(f"\n## {m}\n\n| schedule | rounds | N | docs | arm | KL [95% CI] | KL / stale [95% CI] | relPPL [95% CI] | top-1 mismatch | final hidden err | K err | V err |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(q, key=lambda r: (r["rounds"], r["sched"], r["N"])):
            o = " (oracle)" if r.get("oracle") or r["arm"] in D - {"ref"} else " (refresh)" if r["arm"] == "ref" else ""
            f = lambda c, k: f"[{c[0]:{k}}, {c[1]:{k}}]"  # noqa: E731
            print(f"| {r['sched']} | {r['rounds']} | {r['N']} | {r['docs']} | {r['arm']}{o} | {r['kl']:.2e} {f(r['kl_ci'], '.1e')} | {r['kl_ratio']:.3f} {f(r['kl_ratio_ci'], '.2f')} | {r['relppl']:.4f} {f(r['relppl_ci'], '.3f')} | {100 * r['mm']:.2f}% | {r['hid']:.3f} | {r['K_err']:.3f} | {r['V_err']:.3f} |")
