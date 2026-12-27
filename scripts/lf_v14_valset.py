"""validation arms and candidate lists, written and committed before the validation split is opened. python scripts/lf_v14_valset.py [smk]   -> configs/lf_v14/waves/val.json (smk: the strings no earlier wave has run, 8 dev documents)
From the on/off grid and the refits on extended dev (waves s6, s6r). x<PHKR> = grid cell, 1 = new element. Kept next to the best cells: their one-element neighbours, the static (really skipped) variants with their fully corrected partners,
the best single elements, the frozen lf_v13 references. L_* = maps fitted on the correct token: controls, never candidates. five_* = one delayed lane more: own list."""
import json, sys
G, X = (json.load(open(f"configs/lf_v14/waves/{w}.json"))["models"] for w in ("s6", "s6r")); W13 = json.load(open("configs/lf_v13/waves/test.json"))["models"]; M = {}


def ed(s, add="", mod="", k=None, r=()):
    for o, n in r: assert o in s, (o, s); s = s.replace(o, n)
    p = s.split("|"); p[1] += (":" if "~" in p[1] else "~") + add if add else ""; p[3] = p[3] if k is None else k; p[4] = ",".join(t for t in (p[4], mod) if t); return "|".join(p)


for m in G:
    g, x = G[m]["arms"], X[m]["arms"]; A = {k: W13[m]["arms"][k] for k in ("N", "N_P")}; A.update({k: g[k] for k in ("B13", "x1000", "x0100", "x0010")}); no = set(A)
    if m == "ouro14t":
        q, q2 = "kq=kvl21024+1+1", "kq=kvl22048+1+1"; A.update({k: g[k] for k in ("x1110", "x1010", "x1011")}); A.update({k: x[k] for k in ("Wm_K", "lo11", "HK_lo11")})
        A["K2k"] = ed(g["x1010"], r=[(q, q2)]); A["lo8"] = ed(x["lo11"], r=[("kl=0-11", "kl=0-7")]); A["Wm_lo11"] = ed(x["lo11"], r=[("M=16", "M=32")]); C = [k for k in A if k not in no]
        rp = dict(lo11="K2k", lo8="K2k", x1011="x1010"); L = {"L_ex01": x["L_ex01"]}; b5 = ed(g["x1000"], "sk=y:sp=y", "dx=k"); z5 = ed(g["x1000"], "sk=z:sp=y", "dx=k")
    elif m == "ouro26t":
        q = "kq=kvl21024+1+1"; A.update({k: g[k] for k in ("x1110", "x1010", "x1111")}); A.update({k: x[k] for k in ("g13", "HK", "H_RK")}); A["H_g13"] = ed(g["x1110"], r=[("+1+1:kd=2", "+1.3+1.3:kd=2")]); A["H_lo15"] = ed(g["x1110"], "kl=0-15")
        C = [k for k in A if k not in no]; rp = dict(H_lo15="x1110", x1111="x1110", H_RK="x1110"); L = {"L_ex": x["L_ex"]}; b5 = ed(g["x1100"], "sk=y:sp=y", "dx=k", k=""); z5 = ed(g["x1100"], "sk=z:sp=y", "dx=k", k="")
    else:
        A.update({k: g[k] for k in ("x1100", "x1110")}); A.update({k: x[k] for k in ("M64", "l2_1k", "noru", "hm1", "last1")}); s = [("M=32", "M=64")]; A["M64_l2"] = ed(x["l2_1k"], r=s); A["M64_nr"] = ed(x["noru"], r=s); A["M64_h1"] = ed(x["hm1"], r=s); A["M64_nl"] = ed(A["M64_l2"], r=[(":ru=s", "")])
        C = [k for k in A if k not in no]; rp = dict(hm1="x1100", last1="x1100", M64_h1="M64"); L = {}
    F = {} if m == "huginn" else dict(five_y=b5, five_yq=ed(b5, q + ":kd=2"), five_zq=ed(z5, q + ":kd=2")); A.update(L); A.update(F); d = [k for k in A if list(A.values()).count(A[k]) > 1]; assert not d, (m, d); M[m] = dict(arms=A, cand=C, cand5=list(F) or None, rpairs=rp)
if "smk" in sys.argv:
    M = {m: dict(arms={k: v for k, v in q["arms"].items() if k == "B13" or v not in [*G[m]["arms"].values(), *X[m]["arms"].values(), *W13[m]["arms"].values()]}) for m, q in M.items()}; json.dump(dict(role="dev", n_docs=8, models=M), open("configs/lf_v14/waves/smk5.json", "w"), indent=1)
else: json.dump(dict(role="validation", n_docs=128, question=__doc__, falsify="lf_v14_select.py: lowest max(dNLL nat, sol) against B13", models=M), open("configs/lf_v14/waves/val.json", "w"), indent=1)
print({m: (len(q["arms"]), list(q["arms"]), q.get("cand")) for m, q in M.items()})
