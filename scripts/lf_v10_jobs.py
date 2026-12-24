"""lf_v10 candidate registry, declared controls and job lists. python scripts/lf_v10_jobs.py <wave> -> queue job lines; 'registry' -> configs/lf_v10/registry.json
base = B, the frozen lf_v9 primary. An arm of wave P / H / K replaces ONE field of B. Every arm is (string, row, class):
row   T same-token observation | X cross-token trajectory | I model-internal signal | D direction, size, confidence | C two paths combined | R reference, control | O oracle
class c the identical string (operator, signals, coefficients, mask) runs on all three models | s uses a model-specific signal, mask or window | = equals another arm there"""
import json
import os
import sys
M = ["ouro14t", "ouro26t", "huginn"]
F9 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs/lf_v9/freeze.json")))["models"]
SEQ = {"o": "path:0,1,2,3", "h": "path:" + ",".join(map(str, range(32)))}
last = lambda n: "path:" + ",".join(map(str, range(32 - n, 32)))  # noqa
f_ = lambda m: "o" if m[0] == "o" else "h"  # noqa
B = {"ouro14t": ("p1:e:32:nn:y/d3", "", ""), "ouro26t": ("p1:e:32:nn/d3", "pp:c:0:.5/d3", "dl:.25"), "huginn": ("ex:.25&p1:.25:8:nn", "", "dl:.5")}     # P, H, K
V8 = {"ouro14t": ("", "", "l0/V"), "ouro26t": ("", "pp:c:0:.5", "dl:.25"), "huginn": ("ex:.25", "", "dl:.5")}
# B's predictor written in the lf_v10 grammar (same numbers, gives access to agreement and slots)
BM = {"ouro14t": "m:M=32:g=e:t=tr/d3", "ouro26t": "m:M=32:g=e:t=o/d3", "huginn": "ex:.25&m:t=o"}


def body(m, P=None, H=None, K=None, X=None, s=None, mix=.5):
    f = f_(m); P, H, K = (d if v is None else v for v, d in zip((P, H, K), B[m]))
    return f"{s or ('O13' if f == 'o' else 'w8s4')}|{H}|{P}|{K}|" + ",".join(([f"mix{mix}"] if f == "h" else []) + ([X] if X else []))


for m_ in M: assert body(m_).replace("mix0.5", "mix.5") == F9[m_]["arms"][F9[m_]["primary"]].replace("mix0.5", "mix.5"), m_


def refs(m):
    if m[0] == "o":
        r = {"seq": SEQ["o"] + "||||", "p03": "path:0,3||||", "p013": "path:0,1,3||||"}
    else:
        r = {"seq": SEQ["h"] + "||||", **{f"mix{n}": last(n) + "||||mix.5" for n in (8, 13, 20)}}
    r.update(off=body(m, "", "", ""), v8=body(m, *V8[m]))
    if m == "ouro26t": r["v9ph"] = body(m, None, None, "")
    return r


G4 = {"12": ".125", "25": ".25", "50": ".5", "100": "1"}
FC = ("h1", "e0", "at", "ml", "kv")


def P_(m):
    o = m[0] == "o"; D = {}
    D.update({"const": ("", "R", "c"), "va25": ("va:.25", "T", "c"), "va50": ("va:.5", "T", "c")})
    D.update({f"t8g{k}": (f"m:M=8:g={g}", "X", "c") for k, g in G4.items()}); D["t8ge"] = ("m:M=8:g=e", "X", "c")
    D.update({f"t32g{k}": (f"m:M=32:g={g}", "X", "c") for k, g in G4.items()}); D["t32ge"] = ("m:M=32:g=e", "X", "c"); D["t32gea"] = ("m:M=32:g=ea", "D", "c"); D["t32th"] = ("m:M=32:g=e:th=.6", "D", "c")
    D.update(o8=("m:t=o", "X", "c"), o32ge=("m:t=o:M=32:g=e", "X", "c"), tc32=("m:t=tc:M=32:g=e", "X", "c"), rp8=("m:t=rp", "C", "c"), rp32=("m:t=rp:M=32:g=e", "C", "c"), rx8=("m:t=rx", "C", "=" if o else "c"), rx32=("m:t=rx:M=32:g=e", "C", "=" if o else "c"))
    # controls of the 32-token trajectory predictor
    D.update({k: (f"m:M=32:g=e:{x}", "R", "c") for k, x in {"sh": "sh=1", "ks": "ks=1", "cp": "cp=1", "rnd": "rnd=1", "sep": "sep=1"}.items()}); D["last"] = ("m:M=32:g=.25:m=last", "R", "c"); D["nb"] = ("m:M=32:g=.25:m=nb", "R", "c")
    # P-A mean and residual
    D.update(mn25=("m:M=32:g=.25:m=mean", "D", "c"), mn50=("m:M=32:g=.5:m=mean", "D", "c"), **{f"cen{k}": (f"m:M=32:m=cen:g0={g}:g=e", "D", "c") for k, g in (("0", "0"), ("25", ".25"), ("50", ".5"))}, nc25=("m:M=32:m=nc:g0=.25:g=e", "R", "c"), nc50=("m:M=32:m=nc:g0=.5:g=e", "R", "c"))
    # P-B extra signals: search only (b = .25, .5), then joint regression
    fs = FC + (() if o else ("ah", "ae"))
    for f in fs:
        c = "c" if f in FC else "s"
        D.update({f"{f}s25": (f"m:M=32:g=e:f={f}:b=.25", "I", c), f"{f}s50": (f"m:M=32:g=e:f={f}:b=.5", "I", c), f"{f}f50": (f"m:M=32:g=e:f={f}:b=.5:fit=1", "I", c)})
    # P-C increments, their orthogonal part, separate gains
    D.update({f"inc{k}": (f"m:M=32:g=e:gb=e:o={k_}", "D", "c") for k, k_ in (("0", "0"), ("25", ".25"), ("50", ".5"), ("100", "1"))}); D["inca"] = ("m:M=32:g=e:gb=0", "D", "c"); D["incb"] = ("m:M=32:g=0:gb=e", "D", "c")
    if o:
        D.update(d3y=("m:M=32:g=e/d3", "X", "s"), d3o=("m:t=o:M=32:g=e/d3", "X", "s"), d3y25=("m:M=32:g=.25/d3", "X", "s"), d2=("m:M=32:g=e/d2", "X", "s"), e1=("p2e:.25:e0/d3", "O", "s"), e2=("p2e:.25:0e/d3", "O", "s"), e12=("p2e:.25:ee/d3", "O", "s"), a12=("p2e:.25:aa/d3", "R", "s"), ea12=("p2e:.25:ea/d3", "O", "s"), ae12=("p2e:.25:ae/d3", "O", "s"), oh=("or:h", "O", "c"))
    else:
        E = "ex:.25"
        D.update(ex=(E, "T", "s"), L8=(f"{E}&m:M=8", "X", "s"), L32=(f"{E}&m:M=32:g=e", "X", "s"), F8=(f"m:M=8&{E}", "X", "s"), F32=(f"m:M=32:g=e&{E}", "X", "s"), Frx=(f"m:t=rx&{E}", "C", "s"), Lrx=(f"{E}&m:t=rx", "C", "s"), Lrx32=(f"{E}&m:t=rx:M=32:g=e", "C", "s"), Lrxcp=(f"{E}&m:t=rx:cp=1", "R", "s"), F8Lo=("m:M=8&m:t=o", "X", "s"), F32Lo=("m:M=32:g=e&m:t=o", "X", "s"), Lcd=(f"{E}&m:M=32:g=e:f=cd:b=.5", "I", "s"), Lcdf=(f"{E}&m:M=32:g=e:f=cd:b=.5:fit=1", "I", "s"), LB8=("ex:.25&m:t=o:sep=1", "R", "s"), oh=("or:h", "O", "c"))
    return D


def H_(m):
    o = m[0] == "o"; D = {"none": ("", "R", "c"), "id50": ("hx:A=id:g=.5", "R", "c"), "fx50": ("hx:A=fx:g=.5", "I", "c"), "fx25": ("hx:A=fx:g=.25", "I", "c")}
    for a, b in ((0, .5), (0, .25), (0, 1), (.25, .5), (.5, .25), (-.25, .5), (.5, .5), (1, 0), (.25, 0), (-.25, 0), (0, -.25)): D[f"ab{a}_{b}".replace("0.", ".")] = (f"hx:A=ab:a={a}:b={b}", "D" if a else "T", "c")
    D.update(abla=("hx:A=ab:b=.5/la", "D", "c"), abr=("hx:A=ab:b=.5:z=r", "T", "c"), abm=("hx:A=ab:b=.5:z=m", "T", "c"), idr=("hx:A=id:g=.25:z=r", "T", "c"))
    for u in ("dp", "dd", "la", "lm", "rn") + (() if o else ("ad", "cy", "re")):
        for k, g in (("p25", ".25"), ("p12", ".125"), ("n12", "-.125"), ("n25", "-.25")): D[f"{u}{k}"] = (f"hx:u={u}:gm={g}", "R" if u == "rn" else "I" if u in ("la", "lm", "ad") else "T", "c" if u in ("dp", "dd", "la", "lm", "rn") else "s")
    D.update({f"{u}cs": (f"hx:u={u}:gm=.25:cs=1", "I", "c") for u in ("la", "lm", "dd")})
    D.update({"T": ("hx:A=T", "O", "c"), "Tla": ("hx:A=T/la", "O", "c"), **{f"Tr{k}": (f"hx:A=T:rho={g}", "O", "c") for k, g in (("25", ".25"), ("50", ".5"))}, **{f"Tg{k}": (f"hx:A=T:g={g}", "O", "c") for k, g in (("25", ".25"), ("50", ".5"))}, "Tz": ("hx:A=T:z=r", "O", "c"), "swd": ("hx:A=ab:b=.5:sw=d", "O", "c"), "swm": ("hx:A=ab:b=.5:sw=m", "O", "c"), "neg": ("hx:A=ab:a=-.5:b=-.5", "R", "c")})
    if o: D.update(Th2=("hx:A=T:z=h2/d3", "O", "s"), Thm=("hx:A=T:z=hm/d3", "O", "s"), T3=("hx:A=T/d3", "O", "s"), abh2=("hx:A=ab:b=.5:z=h2/d3", "T", "s"), abhm=("hx:A=ab:b=.5:z=hm/d3", "T", "s"), ab3=("hx:A=ab:b=.5/d3", "T", "s"), fxh2=("hx:A=fx:g=.5:z=h2/d3", "I", "s"), m0=("fx:.5:m0", "I", "s"), a0=("fx:.5:a0", "I", "s"))
    else: D.update(rc=("hx:rs=cur", "X", "s"), rcab=("hx:A=ab:b=.5:rs=cur", "C", "s"), rt8=("hx:rs=tok:M=8", "X", "s"), rt32=("hx:rs=tok:M=32", "X", "s"), rtab=("hx:A=ab:b=.5:rs=tok:M=32", "C", "s"), rb32=("hx:rs=both:M=32", "X", "s"), rnb=("hx:rs=nb", "X", "s"), rtsh=("hx:rs=tok:M=32:sh=1", "R", "s"), rt25=("hx:rs=tok:M=32:cap=.25", "D", "s"), rtid=("hx:rs=tok:M=8:id=1", "X", "s"), m0=("fx:.5:m0", "I", "s"), a0=("fx:.5:a0", "I", "s"), adj=("ad:.5", "I", "s"))
    D["ag"] = ("hx:A=ab:b=.5:ag=1", "D", "c")
    return D


def K_(m, L):
    o = m[0] == "o"; D = {"none": ("", "R", "c")}; t = [1 + round(k * (L - 1) / 3) for k in range(4)]; g = [("l0", "0-0")] + [(f"t{k}", f"{t[k]}-{t[k + 1] - 1}") for k in range(3)]
    n = {"0": "0", "25": ".25", "50": ".5", "100": "1"}
    D.update({f"k{a}v{b}": (f"kx:gk={x}:gv={y}", "D" if a != b else "T", "c") for a, x in n.items() for b, y in n.items()})
    D.update(n0=("kx:l0=0", "R", "c"), n0z=("kx:l0=0:gk=0:gv=0", "R", "c"), l0V=("kx:gk=0:gv=0/V", "T", "c"), l0K=("kx:gk=0:gv=0/K", "T", "c"), tin=("kx:tr=in", "I", "c"), tsk=("kx:tr=sk", "I", "c"), tfx=("kx:tr=fx", "I", "c"), tfm=("kx:tr=fx+m0", "I", "c"), tfa=("kx:tr=fx+a0", "I", "c"), tinV=("kx:tr=in:gk=0", "I", "c"), tskV=("kx:tr=sk:gk=0", "I", "c"), tfxV=("kx:tr=fx:gk=0", "I", "c"), zr=("kx:zk=r", "T", "c"), zh=("kx:zk=h", "T", "c"))
    D.update({f"g{k}v": (f"kx:gk=0:gv=0:LG={r}:g2v=.5:g2k=0", "I", "c" if k != "l0" else "c") for k, r in g[1:]}); D.update({f"g{k}k": (f"kx:gk=0:gv=0:LG={r}:g2k=.5:g2v=0", "I", "c") for k, r in g[1:]})
    D.update(ex=("kx:ex=z", "O", "c"), exK=("kx:ex=z/K", "O", "c"), exV=("kx:ex=z/V", "O", "c"), exKd=("kx:sw=bK", "O", "c"), exVd=("kx:sw=bV", "O", "c"), exr=("kx:ex=z:zk=r", "O", "c"), exh=("kx:ex=z:zk=h", "O", "c"), hs=("kx:ex=hs", "O", "c"), hsK=("kx:ex=hs/K", "O", "c"), hsV=("kx:ex=hs/V", "O", "c"), swd=("kx:sw=d", "O", "c"), swm=("kx:sw=m", "O", "c"))
    D.update({f"ex_{k}": (f"kx:ex=z/L{r}", "O", "c") for k, r in g}); D.update({f"exx{k}": (f"kx:ex=z:LX={r}", "O", "c") for k, r in g})
    if o: D.update(zh2=("kx:zk=h2", "T", "s"), exh2=("kx:ex=z:zk=h2", "O", "s"))
    else: D.update(rc=("kx:rs=cur:gk=0:gv=0", "X", "s"), rcd=("kx:rs=cur", "C", "s"), rt=("kx:rs=tok:gk=0:gv=0", "X", "s"), rtd=("kx:rs=tok", "C", "s"), rb=("kx:rs=both", "C", "s"), rcV=("kx:rs=cur:rk=0", "C", "s"), rcK=("kx:rs=cur:rv=0", "C", "s"), rcsh=("kx:rs=tok:sh=1", "R", "s"), rtid=("kx:rs=tok:id=1", "X", "s"))
    D["ag"] = ("kx:ag=1", "D", "c")
    return D


def W_(m):
    """one extra lane, the same definition on all three models"""
    X = {"X": "pb=ext:.5"}; Y = {"X": "pb=anc"}; z = {"gk": 0}
    return {"w0": (X, "R", "c"), "w0a": (Y, "R", "c"), "wH": (dict(H="hx:rs=cur", **X), "X", "c"), "wHa": (dict(H="hx:rs=cur", **Y), "X", "c"), "wHt": (dict(H="hx:rs=tok:M=32", **X), "X", "c"), "wHb": (dict(H="hx:rs=both:M=32", **X), "X", "c"), "wHab": (dict(H="hx:A=ab:b=.5:rs=cur", **X), "C", "c"), "wHm": (dict(H="hx:pm=1", **X), "R", "c"), "wHsh": (dict(H="hx:rs=cur:sh=1", **X), "R", "c"),
            "wK": (dict(K="kx:rs=cur", **X), "C", "c"), "wKo": (dict(K="kx:rs=cur:gk=0:gv=0", **X), "X", "c"), "wKt": (dict(K="kx:rs=tok:M=8", **X), "C", "c"), "wKb": (dict(K="kx:rs=both:M=8", **X), "C", "c"), "wKm": (dict(K="kx:pm=1", **X), "R", "c"), "wKV": (dict(K="kx:rs=cur:rk=0", **X), "C", "c"), "wHK": (dict(H="hx:rs=cur", K="kx:rs=cur", **X), "C", "c"), "wHKa": (dict(H="hx:rs=cur", K="kx:rs=cur", **Y), "C", "c"), "wHKm": (dict(H="hx:pm=1", K="kx:pm=1", **X), "R", "c")}


LAY = {"ouro14t": 24, "ouro26t": 48, "huginn": 4}
AX = {"P": P_, "H": H_, "K": lambda m: K_(m, LAY[m]), "W": W_}


def one(m, ax, v):
    if isinstance(v, dict): return body(m, **v)
    if ax in "HK" and "ag=1" in v or "id=1" in v: return body(m, P=BM[m], **{ax: v})      # agreement / slots come from B's predictor in the lf_v10 grammar
    return body(m, **{ax: v})


def arms(m, ax):
    A = {"base": body(m), **refs(m)}
    A.update({n: one(m, ax, v) for n, (v, r, c) in AX[ax](m).items() if c != "="})
    return A


def control(n, names):
    b = n[:-4]
    x = {"seq": "base", "p03": "base", "p013": "base", "off": "base", "v8": "base", "v9ph": "base"}.get(b)
    if x or b.startswith("mix"): return (x or "base") + "_own", "ref" if b[0] in "spm" else "calls"
    if b in ("oP", "oH", "oK", "oPHK"): return "off_own", "calls"
    if b == "base": return next(((y, "ref") for y in ("off_own",) if y in names), None)
    if b[0] == "w" and b != "w0": return "w0_own", "calls"
    if b == "w0": return "base_own", "ref"
    return "base_own", "calls"


CFG = lambda f: json.load(open(f"configs/lf_v10/{f}.json"))["models"]  # noqa
CAP = {"ouro14t": 24, "ouro26t": 20, "huginn": 22}


def lines(w):
    J = []
    for m in M:
        o = m[0] == "o"; bd = {"ouro14t": 8, "ouro26t": 4, "huginn": 4}[m]

        def r(t, A, x="", nd=16, sh=None, bd=bd, k0=0):
            sh = sh or (16 if o else 8)
            for p in ("nat", "sol"):
                for k in range(k0, k0 + nd, sh):
                    J.append((f"{t}_{m}_{p}_{k}", f"scripts/lf_v10_roll.py --model {m} --panel {p} --exp {w} --tag {t} --arms '{';'.join(A)}' --bd {bd} --skip_docs {k} --n_docs {sh} {x}", A))

        def split(t, A, **k):       # every shard carries the base, the off state and lf_v8; the references run once
            keep = [n for n in ("base", "off", "v8", "w0") if n in A]; q = [n for n in A if n not in keep]; c = CAP[m] - len(keep); N = -(-len(q) // c)
            for i in range(N): r(f"{t}{i}", [f"{n}_own={A[n]}" for n in keep + q[i::N]], **k)
        if w in AX: split(w, arms(m, w))
        if os.path.exists(f"configs/lf_v10/{w}.json") and w not in ("test", "val", "registry"): split(w, CFG(w)[m]["arms"], nd=48)
        if w in ("val", "test") and os.path.exists("configs/lf_v10/" + {"val": "val", "test": "freeze"}[w] + ".json"):
            split(w, CFG({"val": "val", "test": "freeze"}[w])[m]["arms"], x=f"--role {'validation' if w == 'val' else 'test'} --split lf_v10 --N 256", nd=48 if w == "val" else 96, bd=bd if o else 2)
    return J


if __name__ == "__main__":
    if sys.argv[1] == "registry":
        R = {m: {ax: {n: dict(op=v, row=r, cls=c, arm=None if c == "=" else one(m, ax, v)) for n, (v, r, c) in AX[ax](m).items()} for ax in AX} for m in M}
        json.dump(dict(doc=__doc__, base={m: body(m) for m in M}, refs={m: refs(m) for m in M}, candidates=R), open("configs/lf_v10/registry.json", "w"), indent=1)
        print({m: {ax: len(v) for ax, v in q.items()} for m, q in R.items()})
    else:
        for n, c, _ in lines(sys.argv[1]): print(json.dumps({"name": n, "cmd": "$LF_PY_KVP " + c}))
