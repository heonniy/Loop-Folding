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
assert M, w
json.dump(dict(opt, models=M), open(f"configs/lf_v14/waves/{w}.json", "w"), indent=1); print(w, {m: len(x["arms"]) for m, x in M.items()})
