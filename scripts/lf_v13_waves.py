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
    A.update({f"{k}_1": new("huginn", f"nx={k}+1") for k in ("kl3", "kl6")}); M["huginn"] = dict(arms=A); opt.update(chunk=dict(huginn=18), shard=dict(huginn=16), bd=dict(huginn=8))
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
if w == "h2":      # Huginn: maps of the last lanes with a line-searched size per lane (hfit2), one step at the history of N; own history for the L2 map and the uncorrected window start
    A = {"N": T["huginn"]["N"], "N_P": T["huginn"]["N_P"]}
    for k in ("g3", "g3d", "n10", "n100", "n1000"):
        for g in (.15, .4, 1): A[f"f_{k}_{g}"] = new("huginn", f"nx={k}+{g}") + fk
    A["f_n100_-0.4"] = new("huginn", "nx=n100+-0.4") + fk; A["f_n100_T"] = new("huginn", "nx=n100+0.4:ct=tok") + fk
    A.update({"l23_0.5": new("huginn", "nx=l23+0.5"), "l23_1": new("huginn", "nx=l23+1"), "ru_s": new("huginn", "ru=s"), "l23_s": new("huginn", "nx=l23+0.5:ru=s")}); M["huginn"] = dict(arms=A); opt.update(chunk=dict(huginn=19), shard=dict(huginn=8), bd=dict(huginn=4))
if w == "o4":      # 1.4B, extended dev: refit on 1,024 documents of the new policy's own history, structure / control / feature comparisons
    m = "ouro14t"; c = "md=C2_R11024+1"; b = lambda k, g=None: new(m, k, g)  # noqa
    M[m] = dict(arms={"N": T[m]["N"], "N_P": T[m]["N_P"], "G1": b(f"{c}:fl=G1"), "G1d": b(f"{c}:fl=G1d"), "G1d3": b(f"{c}:fl=G1d3"), "G1x": b("fl=G1x"), "F3": b("md=C2F3+1:fl=F3"), "G1b": b(f"{c}:fl=G1:fm=0"), "G1m": b(f"{c}:fl=G1:fz=1"), "G1w": b(f"{c}:mw=1:fl=G1"),
                         "neg": b(f"{c}:fl=G1:ct=neg"), "rnd": b(f"{c}:fl=G1:ct=rnd"), "tok": b(f"{c}:fl=G1:ct=tok"), "f_G1": b(f"{c}:fl=G1") + fk, "f_G1r": b("fl=G1") + fk, "f_blk": b(f"{c}:lk=0:fl=G1x") + fk, "f_G1x": b("fl=G1x") + fk, "f_exa": b("md=x:fl=G1") + fk})
    opt.update(role="ext", n_docs=128, chunk=dict(ouro14t=19), shard=dict(ouro14t=32), bd=dict(ouro14t=16))
if w == "o5":      # 2.6B, extended dev: the same comparison
    m = "ouro26t"; c = "md=C2_R11024+1"; b = lambda k, g=None: new(m, k, g)  # noqa
    M[m] = dict(arms={"N": T[m]["N"], "N_P": T[m]["N_P"], **{k: b(f"{c}:fl={k}") for k in ("G1p", "G1pd", "G1p3", "G1")}, "G1px": b("fl=G1px"), "G1pb": b(f"{c}:fl=G1p:fm=0"), "G1pm": b(f"{c}:fl=G1p:fz=1"), "G1pw": b(f"{c}:mw=1:fl=G1p"), "F3_mw": b("md=C2F3+1:mw=1:fl=F3"),
                         "neg": b(f"{c}:fl=G1p:ct=neg"), "rnd": b(f"{c}:fl=G1p:ct=rnd"), "tok": b(f"{c}:fl=G1p:ct=tok"), "f_G1p": b(f"{c}:fl=G1p") + fk, "f_G1px": b("fl=G1px") + fk, "f_blk": b(f"{c}:lk=0:fl=G1px") + fk, "f_exa": b("md=x:fl=G1p") + fk})
    opt.update(role="ext", n_docs=128, chunk=dict(ouro26t=19), shard=dict(ouro26t=16), bd=dict(ouro26t=4))
if w == "p1":      # S6: the predictor changed one setting at a time under one fixed new H (transplanted, not refitted)
    import re
    H = dict(ouro14t="md=C2_R11024+1:fl=G1", ouro26t="md=C2_R11024+1:fl=G1p"); sw = lambda s, a, b: (lambda t, n: t if n else 1 / 0)(*re.subn(a, b, s, count=1))  # noqa
    for m in ("ouro14t", "ouro26t"):
        h = new(m, H[m]); V = {"P_M64": (r"m:M=32", "m:M=64"), "P_M16": (r"m:M=32", "m:M=16"), "P_c75": (r"cg=1\+1", "cg=.75+.75"), "P_c125": (r"cg=1\+1", "cg=1.25+1.25"), "P_nogate": (r":sg=[^:|]*", ""), "P_tp": (r"tp=9\+[.0-9]*", "tp=9+9"), "P_b1": (r"f=kv:b=\.5", "f=kv:b=1"), "P_n16": ((r":n=8", ":n=16") if ":n=8" in h else (r"m:M=32", "m:M=32:n=8"))}
        M[m] = dict(arms={"N": T[m]["N"], "H": h, **{k: sw(h, *v) for k, v in V.items()}})
    opt.update(role="dev", n_docs=64, chunk=dict(ouro14t=12, ouro26t=12), shard=dict(ouro14t=32, ouro26t=16), bd=dict(ouro14t=8, ouro26t=8))
if w == "p2":      # S6, 1.4B only, after the freeze and never used for selection: {old P, new P = 64 past tokens + scale .75} x {V11 H, new H fitted under the old P (transplant), new H refitted on states of the new P}
    nP = lambda q: q.replace("m:M=32", "m:M=64").replace("cg=1+1", "cg=.75+.75"); H = "md=C2_R11024+1:fl="  # noqa
    A = {"N": T["ouro14t"]["N"], "H": new("ouro14t", H + "G1d")}; A.update({"P2_N": nP(A["N"]), "P2_H": nP(A["H"]), "P2_R": nP(new("ouro14t", H + "GP2"))}); M["ouro14t"] = dict(arms=A)
    opt.update(role="ext", n_docs=128, chunk=dict(ouro14t=6), shard=dict(ouro14t=64), bd=dict(ouro14t=8))
if w == "val":      # validation; candidates = every new H with the V12 predictor fixed that passed the exclusion rules of lf_v13_select.py on dev. A model is added (and committed) before its validation documents are run
    G = json.load(open("configs/lf_v13/val_cand.json"))
    for m, c in G.items(): M[m] = dict(arms={"N": T[m]["N"], "N_P": T[m]["N_P"], **{k: new(m, v) for k, v in c.items()}}, cand=list(c))
    opt.update(role="validation", n_docs=128, chunk=dict(ouro14t=12, ouro26t=12, huginn=12), shard=dict(ouro14t=32, ouro26t=16, huginn=8), bd=dict(ouro14t=8, ouro26t=8, huginn=4))
json.dump({**opt, "models": M}, open(f"configs/lf_v13/waves/{w}.json", "w"), indent=1); print(w, {m: len(v["arms"]) for m, v in M.items()})
