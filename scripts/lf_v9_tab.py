"""python scripts/lf_v9_tab.py <wave> [models] : dNLL against the declared control, both panels side by side (* = 95% CI excludes 0), sorted by mean."""
import json, sys
d = json.load(open(f"analysis/lf_v9/{sys.argv[1]}.json")); ms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ouro14t", "ouro26t", "huginn"]
for m in ms:
    a, b = d.get(f"{m}/nat", {}), d.get(f"{m}/sol", {}); N = [n for n in (a or b) if not a or not b or (n in a and n in b)]
    ds = {p: v for p, v in (("nat", a), ("sol", b)) if v}
    if not N: continue
    key = lambda n: sum(v[n]["vs"][0] for v in ds.values() if v[n].get("vs")) / len(ds)  # noqa
    print(f"\n## {m} docs " + " ".join(f"{p}:{v[N[0]]['docs']}" for p, v in ds.items()) + "  | arm  control | nat dNLL [CI] PPLx KLx | sol ...")
    for n in sorted((n for n in N if all(v[n].get("vs") for v in ds.values())), key=key):
        s = f"{n[:-4] if n.endswith('_own') else n:10s} {str(next(iter(ds.values()))[n].get('ctrl'))[:8]:8s}"
        for v in ds.values(): q = v[n]; x = q["vs"]; s += f" | {x[0]:+.4f}{'*' if x[1] * x[2] > 0 else ' '} [{x[1]:+.4f},{x[2]:+.4f}] {q['ppl'][0]:.4f} {q['klx'][0]:.2f}"
        print(s)
