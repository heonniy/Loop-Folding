"""writes configs/lf_v13/waves/<name>.json. Arms are derived from the frozen lf_v12 strings only. python scripts/lf_v13_waves.py <name> [model,..]"""
import json, sys
T = json.load(open("configs/lf_v12/waves/test.json"))["models"]; w = sys.argv[1]; only = sys.argv[2].split(",") if len(sys.argv) > 2 else None; M = {}; opt = dict(role="dev", n_docs=64)
B0 = dict(ouro14t=("b=.25", .25), ouro26t=("b=.5", .5))


def new(m, add="", beta=None):      # N with its last orthogonal gain x beta and new keys after '~'
    f = T[m]["N"].split("|")
    if beta: f[1] = f[1].replace(B0[m][0], f"b={B0[m][1] * beta:g}"); assert f"b={B0[m][1] * beta:g}" in f[1]
    f[1] += "~" + add if add else ""; return "|".join(f)


fk = "@fork:N_own"
if w == "o1":      # S1 four rows (same state) + the chain under its own history
    for m in only or ("ouro14t", "ouro26t"):
        M[m] = dict(arms={"N": T[m]["N"], "N_P": T[m]["N_P"], "f_blk": new(m, "md=C2+1:lk=0") + fk, "f_pass": new(m, "md=C2+1") + fk, "f_exact": new(m, "md=x") + fk, "f_b15": new(m, "", 1.5) + fk, "f_pass15": new(m, "md=C2+1", 1.5) + fk, "f_exact2": new(m, "md=x", 2) + fk, "f_K15": new(m, "md=C2+1:nx=K3_150+1", 1.5) + fk,
                         "b15": new(m, "", 1.5), "pass": new(m, "md=C2+1"), "pass15": new(m, "md=C2+1", 1.5), "pass15w": new(m, "md=C2+1:mw=1", 1.5), "K15": new(m, "md=C2+1:nx=K3_150+1", 1.5), "K15w": new(m, "md=C2+1:mw=1:nx=K3_150+1", 1.5), "Konly": new(m, "nx=K3_100+1")})
    opt.update(chunk=dict(ouro14t=17, ouro26t=17), shard=dict(ouro14t=32, ouro26t=32), bd=dict(ouro14t=16, ouro26t=8))
if w == "o2":      # observable-dependent gain and maps, own history
    for m in only or ("ouro14t", "ouro26t"): M[m] = dict(arms={"N": T[m]["N"], **{f: new(m, f"md=C2+1:fl={f}") for f in ("F3", "F11")}, "F3_m": new(m, "md=C2+1:fl=F3:fz=1.5"), "F3_b": new(m, "md=C2+1:fl=F3:fm=0"), "F3_raw": new(m, "fl=F3"), "F3_mw": new(m, "md=C2+1:mw=1:fl=F3")})
    opt.update(chunk=dict(ouro14t=9, ouro26t=9), shard=dict(ouro14t=32, ouro26t=32), bd=dict(ouro14t=16, ouro26t=8))
if w == "h1":      # Huginn: window-wise additive maps, one step at the history of N, then own history
    A = {"N": T["huginn"]["N"], "N_P": T["huginn"]["N_P"]}
    for k in ("kl3", "nl3", "l23", "kl3w", "kl6", "kl1"):
        for g in (1, 2) if k != "kl3" else (.5, 1, 2, -1): A[f"f_{k}_{g}"] = new("huginn", f"nx={k}+{g}") + fk
    A["f_kl3_T"] = new("huginn", "nx=kl3+1:ct=tok") + fk
    A.update({f"{k}_1": new("huginn", f"nx={k}+1") for k in ("kl3", "kl6")}); M["huginn"] = dict(arms=A); opt.update(chunk=dict(huginn=20), shard=dict(huginn=16), bd=dict(huginn=8))
if w in ("s4o", "s4h"):      # S4: one place, one token; same norm random control; the real remaining schedule
    for m in (("ouro14t", "ouro26t") if w == "s4o" else ("huginn",)):
        P = ["1.1", "1.2"] if w == "s4o" else [f"{a}.{b}" for a in (1, 3, 5, 6, 7) for b in ((3, 5, 7) if a < 7 else (3, 6))]; K = ("T:.25", "T:-.25", "R:.25", "E:.25", "E:-.25", "Q:.25", "T:1", "R:1", "E:1", "Q:1") if w == "s4o" else ("E:.25", "Q:.25")
        M[m] = dict(arms={"N": T[m]["N"], **{f"f_{q}_{k.replace(':', '')}": new(m, f"iv={q}:{k}") + fk for q in P for k in K}})
    opt.update(role="act", n_docs=32, chunk=dict(ouro14t=21, ouro26t=21, huginn=15), shard=dict(ouro14t=32, ouro26t=32, huginn=16), bd=dict(ouro14t=16, ouro26t=8, huginn=8))
if w == "o3":      # 2.6B: S1 four rows + the converged chain, own history
    m = "ouro26t"; b = lambda k, g=None: new(m, k, g)  # noqa
    M[m] = dict(arms={"N": T[m]["N"], "N_P": T[m]["N_P"], "f_blk": b("md=C2F3+1:lk=0") + fk, "f_pass": b("md=C2F3+1") + fk, "f_exact": b("md=x") + fk, "f_b15": b("", 1.5) + fk, "f_pass15": b("md=C2F3+1", 1.5) + fk, "f_exact2": b("md=x", 2) + fk, "f_F3": b("md=C2F3+1:fl=F3") + fk, "f_F3raw": b("fl=F3") + fk,
                         "pass": b("md=C2F3+1"), **{f: b(f"md=C2F3+1:fl={f}") for f in ("F3", "F11", "FY")}, "F3_m": b("md=C2F3+1:fl=F3:fz=1.5"), "F3_b": b("md=C2F3+1:fl=F3:fm=0"), "F3_mw": b("md=C2F3+1:mw=1:fl=F3")})
    opt.update(chunk=dict(ouro26t=18), shard=dict(ouro26t=32), bd=dict(ouro26t=8))
json.dump({**opt, "models": M}, open(f"configs/lf_v13/waves/{w}.json", "w"), indent=1); print(w, {m: len(v["arms"]) for m, v in M.items()})
