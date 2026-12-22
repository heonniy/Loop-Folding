"""V6 dev tuning tables: h2d (mix weight per R), h4 (lxe K/V gain), o4 (Ouro path choice). Reads agg_h2c.json/agg_s0.json."""
import json, re, collections
H = json.load(open("analysis/lf_v6/agg_h2c.json")); S = json.load(open("analysis/lf_v6/agg_s0.json"))
kl = {(r["model"], r["panel"], r["tag"]): r["kl"] for r in H + S}
P = ["nat", "sol", "long"]
def g(m, t, p):
    for k in (f"{t}_{p}",):
        v = kl.get((m, p, k))
        if v is not None: return v
    return None
print("== h2d: KL by mix weight (mw .5 = h2c mix, ser = serial+lxe)")
for p in P:
    for R in [8, 10, 11, 12, 13, 14, 16]:
        row = [g("huginn", f"h2c_huginn_ser{R}", p), g("huginn", f"h2c_huginn_mix4{R}", p), g("huginn", f"h2c_huginn_mix{R}", p)] + [g("huginn", f"h2d_huginn_mw{w}_{R}", p) for w in (6, 7, 8)]
        if all(x is None for x in row): continue
        s = row[0]
        print(p, R, " ".join("   -   " if x is None else f"{x/s:.3f}" for x in row[1:]), f" ser={s:.3e}" if s else "")
print("== h4: KL ratio vs mix (gain 1,1); cols gK_gV")
GS = ["0.75_0.75", "1.25_1.25", "1.5_1.5", "1_1.5", "1_2", "1.5_1"]
print("      ", " ".join(f"{x:>9s}" for x in GS))
for p in P:
    for R in [6, 8, 10, 12]:
        b = g("huginn", f"h2c_huginn_mix{R}", p)
        if b is None: continue
        row = [g("huginn", f"h4_huginn_mix{R}_g{x}", p) for x in GS]
        print(p, f"{R:2d}", " ".join("      -  " if x is None else f"{x/b:9.3f}" for x in row))
print("== o4: Ouro path KL")
for m in ["ouro14t", "ouro26t"]:
    for p in P:
        ks = sorted({t for (mm, pp, t) in kl if mm == m and pp == p and (t.startswith("o4_") or re.match(r"s0_.*_(path0?1?3|fullt|seq|path03|path013)_", t))})
        if ks: print(m, p, " ".join(f"{t.replace('o4_'+m+'_','').replace('s0_'+m+'_','').rsplit('_',1)[0]}={kl[(m,p,t)]:.3e}" for t in ks))
