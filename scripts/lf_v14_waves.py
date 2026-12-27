"""writes configs/lf_v14/waves/<name>.json. Arms are derived from the frozen lf_v13 strings only. python scripts/lf_v14_waves.py <name>"""
import json, sys
W13 = json.load(open("configs/lf_v13/waves/test.json"))["models"]; W2 = json.load(open("configs/lf_v13/waves/val.json"))["models"]; w = sys.argv[1]; M = {}; opt = dict(role="dev", n_docs=64); N = {m: W13[m]["arms"]["N"] for m in W13}; B13 = {m: W13[m]["arms"][W13[m]["pick"]] for m in W13}; CH = dict(ouro14t=B13["ouro14t"], ouro26t=W2["ouro26t"]["arms"]["G1p"], huginn=B13["huginn"]); O2 = ("ouro14t", "ouro26t")


def key(s, add="", mod="", k=None):
    """append '~' keys, replace the K field, add a modifier"""
    p = s.split("|"); p[1] += (":" if "~" in p[1] else "~") + add if add else ""; p[3] = p[3] if k is None else k; p[4] = ",".join(t for t in (p[4], mod) if t); return "|".join(p)


if w == "rp":      # S0: the frozen lf_v13 strings on the first lf_v13 test documents (exposed: replay only), compared with the stored rows by lf_v14_replay.py
    for m in W13: M[m] = dict(arms={k: v for k, v in W13[m]["arms"].items() if k in ("N", "N_P", "seq", W13[m]["pick"])})
    opt.update(role="test", split="lf_v13", n_docs=32, bd=dict(ouro14t=8, ouro26t=8, huginn=4), shard=dict(ouro14t=32, ouro26t=32, huginn=16))
if w == "s1":      # S1: K0 W0 K1 K2 K3 K4, 2x2 (what the last corrector reads x what bank 3 is rebuilt from), P's state separated, exact rewrites as diagnostics
    for m in O2:
        c = CH[m]; A = dict(N=N[m], K0=c, W0=key(c, "", "dx=0"), K1=key(c, "sk=y:sp=y", "dx=k"), K2=key(c, "sk=z:sp=y", "dx=k"), K3=key(c, "sk=x:sp=y", "dx=k"), K4=key(N[m], "", "dx=k"), yy=key(c, "lk=0:sk=y:sp=y", "dx=k"), yz=key(c, "lk=0:sk=z:sp=y", "dx=k"), zzP=key(c, "sk=z:sp=z", "dx=k"), h_y=key(c, "lk=0"),
                            X2=key(c, "sk=y", k="kx:ex=z/d2"), X3=key(c, "sk=z", k="kx:ex=z/d3"), X23=key(c, "sk=z", k="kx:ex=z/d2,3"), X23h=key(c, "sk=x", k="kx:ex=z/d2,3"), Xhs=key(c, "", k="kx:ex=hs"), Xno=key(c, "", k=""), seq=W13[m]["arms"]["seq"], p013=W13[m]["arms"]["p013"])
        if m == "ouro26t": A.update(B13=B13[m], B13_W0=key(B13[m], "", "dx=0"), B13_K1=key(B13[m], "", "dx=k"))
        M[m] = dict(arms=A)
    c = CH["huginn"]; M["huginn"] = dict(arms=dict(N=N["huginn"], K0=c, Kno=key(c, "", k=""), Kd1=key(c, "", k="dl:1"), Xz=key(c, "", k="kx:ex=z"), Xhs=key(c, "", k="kx:ex=hs"), seq=W13["huginn"]["arms"]["seq"], mix20=W13["huginn"]["arms"]["mix20"], mix13=W13["huginn"]["arms"]["mix13"])); opt.update(chunk=dict(ouro14t=5, ouro26t=4, huginn=3))
NX = lambda s: key(s, "", k="")  # noqa   K operator off
if w in ("k1", "k1b", "k1c"):      # S3: K/V corrector without an extra lane on the frozen correctors (P, H of lf_v13). metric of the rank cut, rank, K only / V only, depths, gains
    for m in (O2[1:] if w == "k1b" else O2[:1]):
        c = NX(B13[m]); q = lambda k, gk=1, gv=1, x="": key(c, f"kq={k}+{gk}+{gv}{x}")  # noqa
        M[m] = dict(arms=dict(B13=B13[m], Kno=c, dl25=key(B13[m], "", k="dl:.25"), dl50=key(B13[m], "", k="dl:.5"), l0=key(B13[m], "", k="l0"), l2_256=q("kvl2256"), l2_64=q("kvl264"), l2_1k=q("kvl21024"), l2_1kh=q("kvl21024", .5, .5), q256=q("kvq256"), d2=q("kvl21024", x=":kd=2"), d3=q("kvl21024", x=":kd=3"), Kon=q("kvl21024", 1, 0), Von=q("kvl21024", 0, 1),
                                X2=key(B13[m], "", k="kx:ex=z/d2"), X23=key(B13[m], "sk=z" if "md=" in B13[m] else "", k="kx:ex=z/d2,3"), X2K=key(B13[m], "", k="kx:ex=z/d2/K"), X2V=key(B13[m], "", k="kx:ex=z/d2/V"), seq=W13[m]["arms"]["seq"]))
OB = ("l2", "kl", "nll", "ex", "ex0.01", "ex0.1", "ex1")
if w == "h1":      # S2: the same corrector structure fitted with seven losses, real rollouts, K operator as in B13
    for m, f in (("ouro14t", "G1d3"), ("ouro26t", "G1px")):
        M[m] = dict(arms=dict(B13=B13[m], N=N[m], N_P=W13[m]["arms"]["N_P"], **{f"O_{l}": B13[m].replace(f"fl={f}", f"fl=O_{l}") for l in OB}, seq=W13[m]["arms"]["seq"]))
if w == "hh1":     # S2 on Huginn: five losses with a step per lane from held-out curvature, rank, features; gain as frozen (.5) and 1 for the gradient maps
    m = "huginn"; b = B13[m]; r = lambda k, g: b.replace("nx=l23+0.5", f"nx={k}+{g}")  # noqa
    M[m] = dict(arms=dict(B13=b, N=N[m], N_P=W13[m]["arms"]["N_P"], **{k: r(k, .5) for k in ("hl", "hl16", "hl256", "hl6", "hld", "hl01")}, hl_1=r("hl", 1), **{k: r(k, 1) for k in ("hk", "hn", "hx", "hxk", "hx1")}, hn_h=r("hn", .5), hk_h=r("hk", .5), seq=W13[m]["arms"]["seq"]))
if w in ("p1", "p1h"):      # S5: P refitted on lf_v14 documents (same formula), the old corrector carried over and no corrector
    for m in (O2 if w == "p1" else ("huginn",)):
        A = dict(B13=B13[m], N_P=W13[m]["arms"]["N_P"])
        for c in ("new", "mix", "old"):
            t = (lambda x: x.replace("cal=Qrxg", f"cal=W{c}")) if m[0] == "o" else (lambda x: x.replace("cal=Qax", f"cal=W{c}").replace("cal=QLx", f"cal=WL{c}"))
            A[f"P{c}"] = t(B13[m]); A[f"P{c}_0"] = t(W13[m]["arms"]["N_P"])
        M[m] = dict(arms=A)
if w == "m1":      # S4 Huginn: which lanes of which windows need the correction. The same mask on both maps of B13; counts matched controls (random, first lanes)
    import random
    m = "huginn"; b = B13[m]; W = {i: 8 for i in range(1, 7)}; W[7] = 7; al = [(i, j) for i in W for j in range(1, W[i])]; S = lambda q: "+".join(f"{i}.{j}" for i, j in q)  # noqa
    K = lambda q: key(b, f"hm={q}:bm={q}")  # noqa
    L2 = [(i, j) for i, j in al if j >= W[i] - 2]; A = dict(B13=b, seq=W13[m]["arms"]["seq"], N_P=W13[m]["arms"]["N_P"], last1=K("last1"), last2=K("last2"), last4=K("last4"), first2=K(S([(i, j) for i, j in al if j <= 2])), w67=K(S([q for q in al if q[0] >= 6])), w567=K(S([q for q in al if q[0] >= 5])), w7=K(S([q for q in al if q[0] == 7])), w1_5=K(S([q for q in al if q[0] <= 5])), w1_3=K(S([q for q in al if q[0] <= 3])))
    for sd in (0, 1): A[f"rnd{sd}"] = K(S(sorted(random.Random(sd).sample(al, len(L2)))))
    A["last2_w7"] = K(S(sorted(set(L2) | {q for q in al if q[0] == 7}))); A["hm_last2"] = key(b, "hm=last2"); A["noru"] = b.replace(":ru=s", "").replace("~ru=s:", "~"); A["last2_noru"] = K("last2").replace(":ru=s", "").replace("~ru=s:", "~"); assert A["noru"] != b
    M[m] = dict(arms=A)
if w == "p2":      # S5: direction source, history length, projection length; the corrector of B13 on (name) and off (name_0). B13's own P = online trajectory + calibrated map
    import re
    for m in O2 + ("huginn",):
        A = dict(B13=B13[m], N_P=W13[m]["arms"]["N_P"])
        def P_(b, f): q = b.split("|"); q[2] = f(q[2]); return "|".join(q)      # noqa
        V = dict(copy=lambda p: "", M16=lambda p: p.replace("M=32", "M=16"), M64=lambda p: p.replace("M=32", "M=64"), fh1=lambda p: p.replace("f=kv", "f=h1"), nocal=lambda p: re.sub(r":(cal|cg|sg|cp|tp)=[^:&|]*", "", p.split("&")[0]), nosg=lambda p: re.sub(r":sg=[^:&|]*", "", p), cg75=lambda p: re.sub(r"cg=[^:&|]*", "cg=.75" if m[0] == "o" else "cg=.5", p))
        for n, f in V.items():
            for t, b in (("", B13[m]), ("_0", W13[m]["arms"]["N_P"])):
                x = P_(b, f)
                if x not in A.values(): A[n + t] = x
        M[m] = dict(arms=A)
if w == "k2":      # S3, second round on 1.4B: rank 2048, separate gains, layer thirds, features
    m = "ouro14t"; c = NX(B13[m]); q = lambda k, gk=1, gv=1, x="": key(c, f"kq={k}+{gk}+{gv}{x}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], l2_1k=q("kvl21024"), l2_2k=q("kvl22048"), l2_2kV=q("kvl22048", 0, 1), K5V1=q("kvl22048", .5, 1), K5V13=q("kvl22048", .5, 1.3), K25V1=q("kvl22048", .25, 1), V75=q("kvl22048", 0, .75), lo=q("kvl22048", 1, 1, ":kl=0-7"), mid=q("kvl22048", 1, 1, ":kl=8-15"), hi=q("kvl22048", 1, 1, ":kl=16-23"), fd=q("kfdl21024"), fdud=q("kfal21024"), k0=q("kvl22048", 1, 1, ":k0=1")))
if w == "h2":      # S2: neighbour response as an observable. md names the C2 the map was fitted behind
    c = B13["ouro14t"]; g = N["ouro26t"]; n2 = "md=C2_R11024nb2+1"
    M["ouro14t"] = dict(arms=dict(B13=c, G2n=c.replace("fl=G1d3", "fl=G2n"), G2m=c.replace("md=C2_R11024+1", n2).replace("fl=G1d3", "fl=G2m"), G2mn=c.replace("md=C2_R11024+1", n2).replace("fl=G1d3", "fl=G2mn"), G2x=c.replace("md=C2_R11024+1:", "").replace("fl=G1d3", "fl=G2x")))
    c = B13["ouro26t"]; M["ouro26t"] = dict(arms=dict(B13=c, G1p=c.replace("fl=G1px", "md=C2_R11024+1:fl=G1p"), G2xn=c.replace("fl=G1px", "fl=G2xn"), G2pn=c.replace("fl=G1px", n2 + ":fl=G2pn"), G2pm=c.replace("fl=G1px", n2 + ":fl=G2pm")))
if w in ("r1", "r1b"):      # S4 Ouro: corrections of H and of K only where the rule fires. partner = the same maps everywhere (A1). sh / rnd / per spend the same share without the observables; the share is set on fit documents
    m = "ouro14t" if w == "r1" else "ouro26t"; c = key(NX(B13[m]), "kq=kvl21024+1+1"); r = lambda k, v="": key(c, f"rt={k}{v}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], A1=c, **{k: r(k) for k in ("RHK25", "RHK50", "RHK75", "RK25", "RK50", "RK75", "RH50", "RH75")}, **{f"{k}_{v}": r(k, f":rv={v}") for k in ("RHK50", "RK50") for v in ("sh", "rnd", "per")}))
if w == "c14":      # second round on 1.4B: the objective of H, the K map and the rule together; rank cut in the gradient metric; descent maps without a K/V target (gn is fitted on correct tokens)
    m = "ouro14t"; H = lambda l: NX(B13[m]).replace("fl=G1d3", f"fl=O_{l}"); q = lambda b, k, gk=1, gv=1, x="": key(b, f"kq={k}+{gk}+{gv}{x}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], K1=q(NX(B13[m]), "kvl21024"), H1=H("ex1"), H01=H("ex0.1"), H1K=q(H("ex1"), "kvl21024"), H01K=q(H("ex0.1"), "kvl21024"), H1K2=q(H("ex1"), "kvl22048"), H1Klo=q(H("ex1"), "kvl22048", 1, 1, ":kl=0-7"), H1K5=q(H("ex1"), "kvl22048", .5, 1),
                            H1KR=q(H("ex1"), "kvl21024", 1, 1, ":rt=RHK75"), H1KRK=q(H("ex1"), "kvl21024", 1, 1, ":rt=RK75"), H1K_M16=q(H("ex1"), "kvl21024").replace("M=32", "M=16"), H1K_cg75=q(H("ex1"), "kvl21024").replace("cg=1+1", "cg=.75"),
                            Kwl2=q(NX(B13[m]), "kwl2256"), Kwg=q(NX(B13[m]), "kwg256"), Kgk5=q(NX(B13[m]), "kwgk256", .5, .5), Kgk1=q(NX(B13[m]), "kwgk256"), Kgn5=q(NX(B13[m]), "kwgn256", .5, .5)))
if w == "k1h":      # S3 on Huginn: the same K/V maps, without and on top of the delta rewrite dl:.5 of B13
    m = "huginn"; c = NX(B13[m]); q = lambda b, k, gk=1, gv=1, x="": key(b, f"kq={k}+{gk}+{gv}{x}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], Kno=c, l2_256=q(c, "kvl2256"), l2_1k=q(c, "kvl21024"), l2_1kh=q(c, "kvl21024", .5, .5), l2_1kV=q(c, "kvl21024", 0, 1), q256=q(c, "kvq256"), l2_256h=q(c, "kvl2256", .5, .5), wg=q(c, "kwg256"), wgk5=q(c, "kwgk256", .5, .5), dl_256h=q(B13[m], "kvl2256", .5, .5)))
if w == "c26":      # second round on 2.6B: without dl:.25 general text gains and MATH loses, the excess-loss H does the opposite; K maps on depth 2, half gains, on top of dl
    m = "ouro26t"; H = lambda l: B13[m].replace("fl=G1px", f"fl=O_{l}"); n = NX(H("ex")); q = lambda b, k, gk=1, gv=1, x="": key(b, f"kq={k}+{gk}+{gv}{x}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], H=H("ex"), H1=H("ex1"), Hno=n, H1no=NX(H("ex1")), Hdl12=key(H("ex"), "", k="dl:.125"), Hd2=q(n, "kvl21024", x=":kd=2"), Hd2h=q(n, "kvl21024", .5, .5, ":kd=2"), Hh=q(n, "kvl21024", .5, .5), HV=q(n, "kvl21024", 0, 1), HK=q(n, "kvl21024", 1, 0), Hdl_d2h=q(H("ex"), "kvl21024", .5, .5, ":kd=2"),
                            H1d2=q(NX(H("ex1")), "kvl21024", x=":kd=2"), Hd2_M16=q(n, "kvl21024", x=":kd=2").replace("M=32", "M=16"), Hd2_cg75=q(n, "kvl21024", x=":kd=2").replace("cg=1+1", "cg=.75"), Hlo=q(n, "kvl21024", x=":kl=0-15")))
if w in ("s6", "s6r"):      # S6: every on/off combination of the new P, H, K and the selection rule R around B13 on ext. configs/lf_v14/picks.json: model -> {P: [[old, new]..], H: [..], K: {field, add}, R: {add}, extra: {name: string}}
    J = json.load(open("configs/lf_v14/picks.json")); opt.update(role="ext", n_docs=128)

    def combo(m, bits):
        b, c = B13[m], J[m]
        for on, k in zip(bits[:2], "PH"):
            for o, n in c[k] if on == "1" else []: assert o in b, (m, k, o); b = b.replace(o, n)
        if bits[2] == "1": b = key(b, c["K"].get("add", ""), k=c["K"].get("field"))
        return key(b, c["R"]["add"]) if bits[3] == "1" else b
    for m in J:
        A = {"B13" if i == 0 else f"x{i:04b}": combo(m, f"{i:04b}") for i in range(16)} if w == "s6" else dict(B13=B13[m])      # bits P H K R
        A.update(J[m].get("extra", {}) if w == "s6r" else {k: W13[m]["arms"][k] for k in ("seq", "p013", "mix20", "mix13") if k in W13[m]["arms"]}); M[m] = dict(arms=A); d = [k for k in A if list(A.values()).count(A[k]) > 1]; assert not d, (m, "same string twice", d)
if w == "d26":      # 2.6B with the label-free H of B13 (the extra gain of the excess-loss H is adaptation to the text: it appears on Full as well): which part of dl:.25 protects MATH, and the depth-2 map next to it
    m = "ouro26t"; k_ = lambda f: key(B13[m], "", k=f); q = lambda b, gk=1, gv=1, x=":kd=2": key(b, f"kq=kvl21024+{gk}+{gv}{x}")  # noqa
    d3 = k_("dl:.25/d3"); M[m] = dict(arms=dict(B13=B13[m], dl3=d3, dl2=k_("dl:.25/d2"), dlV=k_("dl:.25/V"), dlK=k_("dl:.25/K"), dl3_d2=q(d3), dl3_d2h=q(d3, .5, .5), dl3_d2V=q(d3, 0, 1), dl_d2h=q(B13[m], .5, .5), dl_d2q=q(B13[m], .25, .25), dl_d2V=q(B13[m], 0, .5), dl_h=q(B13[m], .5, .5, ""), dl3_d2lo=q(d3, 1, 1, ":kd=2:kl=0-15"), dl3_d2_M16=q(d3).replace("M=32", "M=16"), Hex_dl3_d2=q(d3).replace("fl=G1px", "fl=O_ex")))
if w == "d14":      # 1.4B, label-free H of B13: K map x rule x history length
    m = "ouro14t"; q = lambda k, gk=1, gv=1, x="": key(NX(B13[m]), f"kq={k}+{gk}+{gv}{x}"); S16 = lambda b: b.replace("M=32", "M=16")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], K1=q("kvl21024"), K1_M16=S16(q("kvl21024")), K1_cg75=q("kvl21024").replace("cg=1+1", "cg=.75"), K1R=q("kvl21024", x=":rt=RHK75"), K1R_M16=S16(q("kvl21024", x=":rt=RHK75")), K2R=q("kvl22048", x=":rt=RHK75"), lo1k=q("kvl21024", x=":kl=0-7"), loR=q("kvl22048", x=":kl=0-7:rt=RHK75"), lo13=q("kvl22048", 1.3, 1.3, ":kl=0-7"), lo11=q("kvl22048", x=":kl=0-11"), K1RK_M16=S16(q("kvl21024", x=":rt=RK75"))))
if w == "r26":      # S4 on 2.6B behind the K policy of d26 (dl:.25 on depth 3, map on depth 2): the rule against the same maps everywhere, controls of the same share, size and rank of the map
    m = "ouro26t"; d3 = key(B13[m], "", k="dl:.25/d3"); q = lambda k="kvl21024", g=1, x="": key(d3, f"kq={k}+{g}+{g}:kd=2{x}")  # noqa
    M[m] = dict(arms=dict(B13=B13[m], A1=q(), **{k: q(x=f":rt={k}") for k in ("RHK50", "RHK75", "RK50", "RK75", "RH75")}, **{f"RK50_{v}": q(x=f":rt=RK50:rv={v}") for v in ("sh", "rnd", "per")}, g13=q(g=1.3), g16=q(g=1.6), r256=q("kvl2256"), q1k=q("kvq1024"), RHK75_M16=q(x=":rt=RHK75").replace("M=32", "M=16")))
assert M, w
json.dump(dict(opt, models=M), open(f"configs/lf_v14/waves/{w}.json", "w"), indent=1); print(w, {m: len(x["arms"]) for m, x in M.items()})
