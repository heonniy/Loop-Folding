import json
W13 = json.load(open("configs/lf_v13/waves/test.json"))["models"]; B = {m: W13[m]["arms"][W13[m]["pick"]] for m in W13}
def key(s, add="", k=None):
    p = s.split("|"); p[1] += (":" if "~" in p[1] else "~") + add if add else ""; p[3] = p[3] if k is None else k; return "|".join(p)
def rp(b, L):
    for o, n in L: assert o in b, (o, b); b = b.replace(o, n)
    return b
n2 = "md=C2_R11024nb2+1"; W = ["cal=Qrxg", "cal=Wmix"]; M16 = ["M=32", "M=16"]; J = {}
b = B["ouro14t"]; K = "kq=kvl21024+1+1"; PP = [W, M16]; H = [["md=C2_R11024+1", n2], ["fl=G1d3", "fl=G2m"]]; HK = [["fl=G1d3", "fl=HK"]]
k = lambda P, H_, a=K: key(rp(b, P + H_), a, "")  # noqa
J["ouro14t"] = dict(P=PP, H=H, K=dict(field="", add=K), R=dict(add="rt=RHK75"), extra=dict(
    HK=k(PP, HK), HK_R=k(PP, HK, K + ":rt=RHK75"), HK_RK=k(PP, HK, K + ":rt=RK75"), Wm_K=k([W], []), M16_K=k([M16], []), Wm_HK=k([W], HK), HK_P0=k([], HK),
    lo11=k(PP, [], "kq=kvl22048+1+1:kl=0-11"), HK_lo11=k(PP, HK, "kq=kvl22048+1+1:kl=0-11"), HK_lo8=k(PP, HK, "kq=kvl22048+1+1:kl=0-7"), HK_2k=k(PP, HK, "kq=kvl22048+1+1"), L_ex1=k(PP, [["fl=G1d3", "fl=O_ex1"]]), L_ex01=k(PP, [["fl=G1d3", "fl=O_ex0.1"]])))
b2 = B["ouro26t"]; F = "dl:.25/d3"; K2 = "kq=kvl21024+1+1:kd=2"; H2 = [["fl=G1px", n2 + ":fl=G2pm"]]; HK2 = [["fl=G1px", "fl=HK"]]
k = lambda P, H_, a=K2: key(rp(b2, P + H_), a, F)  # noqa
J["ouro26t"] = dict(P=PP, H=H2, K=dict(field=F, add=K2), R=dict(add="rt=RH75"), extra=dict(
    HK=k(PP, HK2), HK_RK=k(PP, HK2, K2 + ":rt=RK50"), Wm_K=k([W], []), M16_K=k([M16], []), Wm_HK=k([W], HK2), HK_P0=k([], HK2), Wm_H_K=k([W], H2), g13=k(PP, [], "kq=kvl21024+1.3+1.3:kd=2"), HK_g13=k(PP, HK2, "kq=kvl21024+1.3+1.3:kd=2"),
    lo15=k(PP, HK2, K2 + ":kl=0-15"), H_RK=k(PP, H2, K2 + ":rt=RK50"), L_ex=k(PP, [["fl=G1px", "fl=O_ex"]])))
b3 = B["huginn"]; PH = [["cal=Qax", "cal=Wmix"], ["cal=QLx", "cal=WLmix"]]; HH = [["nx=l23+0.5", "nx=hl256+0.5"]]; K3 = "kq=kvl2256+.5+.5"; f = lambda P, H_, a="", fd=None: key(rp(b3, P + H_), a, fd)  # noqa
J["huginn"] = dict(P=PH, H=HH, K=dict(field=None, add=K3), R=dict(add="hm=last2"), extra=dict(
    l2_1k=f(PH, HH, "kq=kvl21024+1+1", ""), l2_1k_H0=f(PH, [], "kq=kvl21024+1+1", ""), last2=f(PH, HH, "hm=last2:bm=last2"), last1=f(PH, HH, "hm=last1:bm=last1"), hm1=f(PH, HH, "hm=last1"), hl01=f(PH, [["nx=l23+0.5", "nx=hl01+0.5"]]), M64=f(PH + [["M=32", "M=64"]], HH),
    noru=rp(b3, PH + HH + [[":ru=s", ""]]), M16=f(PH + [["M=32", "M=16"]], HH)))
json.dump(J, open("configs/lf_v14/picks.json", "w"), indent=1)
