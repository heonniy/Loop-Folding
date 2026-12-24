"""lf_v9 arms, declared controls and job lists. python scripts/lf_v9_jobs.py <wave> -> c1f_queue job lines.
base = the off state 000: Ouro constant / Jacobi / latest write; Huginn = the best lf_v8 combination (ex:.25 / Jacobi / dl:.5, mix 0.5).
plain = uncorrected schedule. v8 = the lf_v8 frozen combination of the Ouro models. control() -> (control, kind): calls = same rounds and lanes;
ref = a deliberately different schedule. Ouro 5-lane arms (w..) are compared with w5 (probe evaluated, ignored) and reported against base."""
import json
import os
import sys
M = ["ouro14t", "ouro26t", "huginn"]
SEQ = {"o": "path:0,1,2,3", "h": "path:" + ",".join(map(str, range(32)))}
last = lambda n: "path:" + ",".join(map(str, range(32 - n, 32)))  # noqa
OFF = {"o": ("", "", ""), "h": ("ex:.25", "", "dl:.5")}      # P, H, K
V8 = {"ouro14t": ("", "", "l0/V"), "ouro26t": ("", "pp:c:0:.5", "dl:.25")}
f_ = lambda m: "o" if m[0] == "o" else "h"  # noqa


def body(m, P=None, H=None, K=None, X=None, s=None, mix=.5):
    f = f_(m); o = OFF[f]; P, H, K = (d if v is None else v for v, d in zip((P, H, K), o))
    return f"{s or ('O13' if f == 'o' else 'w8s4')}|{H}|{P}|{K}|" + ",".join(([f"mix{mix}"] if f == "h" else []) + ([X] if X else []))


def refs(m, h="own"):
    x = "" if h == "own" else "@" + h
    if m[0] == "o": return [f"seq_{h}={SEQ['o']}||||{x}", f"p03_{h}=path:0,3||||{x}", f"p013_{h}=path:0,1,3||||{x}", f"v8_{h}=" + body(m, *V8[m]) + x]
    return [f"seq_{h}={SEQ['h']}||||{x}", f"mix8_{h}={last(8)}||||mix.5{x}", f"mix13_{h}={last(13)}||||mix.5{x}", f"plain_{h}=" + body(m, "", "", "") + x]


G = {"25": ".25", "50": ".5", "100": "1"}
P_O = {**{f"n{M_}g{k}": f"p1:{g}:{M_}:nn/d3" for M_ in (8, 32) for k, g in {**G, "e": "e"}.items()}, **{f"y{M_}g{k}": f"p1:{g}:{M_}:nn:y/d3" for M_ in (8, 32) for k, g in (("50", ".5"), ("e", "e"))}, "mean50": "p1:.5:32:mean/d3", "last50": "p1:.5:32:last/d3", "shuf50": "p1:.5:32:shuf/d3"}
P_O2 = {**{f"x{k}": f"p2:{g}:x/d3" for k, g in G.items()}, **{f"{t}{k}": f"p2:{g}:{t}/d3" for t in ("xb1", "xb2", "r2") for k, g in G.items()}, "b250": "p2:.5:b2/d3", "va50": "va:.5/d3", "at50": "at:.5/d3", "pt50": "pt:.5/d3"}
P_OO = {"oh2": "or:h2/d3", "oF2": "or:F2/d3", "oh3": "or:h/d3"}
E = "&ex:.25"
P_H = {"constE": "c" + E, "cl": "cl", **{f"n32g{k}": f"p1:{g}:32:nn{E}" for k, g in {**G, "e": "e"}.items()}, "n8g50": "p1:.5:8:nn" + E, "n32g50d2": "p1:.5:32:nn/d2" + E, "n32g50hz": "p1:.5:32:nn/hz" + E, "mean50": "p1:.5:32:mean" + E, "last50": "p1:.5:32:last" + E, "shuf50": "p1:.5:32:shuf" + E, "va25": "va:.25" + E}
P_H2 = {**{f"{t}{k}": f"p2:{g}:{t}{E}" for t in ("x", "xb1", "r1") for k, g in G.items()}, "xb150d2": "p2:.5:xb1/d2" + E, "b150": "p2:.5:b1" + E, "oh2": "or:h/d2" + E, "oE": "or:h/d2-8" + E}
P_HL = {**{f"L{M_}g{k}": f"ex:.25&p1:{g}:{M_}:nn" for M_ in (8, 32) for k, g in (("25", ".25"), ("50", ".5"), ("e", "e"))}, "Lhz50": "ex:.25&p1:.5:32:nn/hz", "Lmean50": "ex:.25&p1:.5:32:mean", "Llast50": "ex:.25&p1:.5:32:last", "Lshuf50": "ex:.25&p1:.5:32:shuf", "Lcl": "ex:.25&cl", "LB50": "p1:.5:32:nn&p1:.5:32:nn", "oL": "ex:.25&or:h"}


def H_O(L):
    r = {"a0": "a0", "m0": "m0", "aM": f"a{L // 2}", "mM": f"m{L // 2}", "aL": f"a{L - 1}", "mL": f"m{L - 1}"}
    return {**{f"f{k}": f"fx:{g}/d3" for k, g in G.items()}, **{f"f{k}h2": f"fx:{g}/d3/zh" for k, g in (("25", ".25"), ("50", ".5"))}, "s50": "sk:.5/d3", **{f"r{k}": f"fx:.5:{v}/d3" for k, v in r.items()}, "rm0L": f"fx:.5:m0+m{L - 1}/d3", "ram0": "fx:.5:a0+m0/d3",
            "f50d2": "fx:.5/d2", "f50all": "fx:.5", "a50": "a:.5/d3", "pp": "pp:c:0:.5", "ppd3": "pp:c:0:.5/d3", "T3": "T/d3", "T3h2": "T/d3/zh", "T": "T"}


H_H = {**{f"f{k}": f"fx:{g}" for k, g in G.items()}, "nc50": "fx:.5/nc", "s50": "sk:.5", "ad50": "ad:.5", "a50": "a:.5", "pp": "pp:c:0:.5", "f50r1": "fx:.5/r1", "f50r7": "fx:.5/r7", "f50tl": "fx:.5/tl", "f50cm": "fx:.5/cm", "f50cb": "fx:.5/cb", **{f"r{t}": f"fx:.5:{t}" for t in ("a0", "m0", "m1", "a3", "m3")}, "ram0": "fx:.5:a0+m0", "ram0g1": "fx:1:a0+m0"}
H_H2 = {**{f"c{g}": f"sc:1:0:{g}" for g in ("raw", "clip", "cos")}, "c50": "sc:.5:0:clip", "cf": "sc:1:fx:clip", "cf50": "sc:.5:fx:clip", "cs50": "sc:.5:sk:clip", "ccm": "sc:1:0:clip/cm", "Tr1": "T/r1", "Tr7": "T/r7", "Ttl": "T/tl", "Tcb": "T/cb", "Tcm": "T/cm", "Tre": "T/d5-8,9-12,13-16,17-20,21-24,25-28", "T": "T/r0-99"}


def K_O(L):
    t = [1 + round(k * (L - 1) / 3) for k in range(4)]
    return {"l0": "l0", "l0V": "l0/V", "dl25": "dl:.25", "dl50": "dl:.5", **{f"f{k}": f"fx:{g}" for k, g in G.items()}, "f50V": "fx:.5/V", "f50K": "fx:.5/K", "f50d3": "fx:.5/d3", "f50d2": "fx:.5/d2", "s50": "sk:.5", "rm0": "fx:.5:m0", "ra0": "fx:.5:a0", "rmM": f"fx:.5:m{L // 2}", "f50h2": "fx:.5/d3/zh",
            "cond": "cond", "condd3": "cond/d3", "condV": "cond/V", "condK": "cond/K", **{f"condt{k}": f"cond/L{t[k]}-{t[k + 1] - 1}" for k in range(3)}}


K_H = {"none": "", "l0": "l0", "l0V": "l0/V", "dl50V": "dl:.5/V", "dl50K": "dl:.5/K", "dl100": "dl:1", **{f"f{k}": f"fx:{g}" for k, g in G.items()}, "f50V": "fx:.5/V", "f50K": "fx:.5/K", "s50": "sk:.5", "s100": "sk:1", "rm0": "fx:1:m0", "ra0": "fx:1:a0", "ram0": "fx:1:a0+m0"}
K_H2 = {**{f"c{g}": f"sc:1:0:{g}" for g in ("raw", "clip", "cos")}, "cn0": "sc:1:0:clip/n0", "cdl": "sc:1:dl*.5:clip", "cdlcos": "sc:1:dl*.5:cos", "cfx": "sc:1:fx*.5:clip", "cfx1": "sc:1:fx:clip", "cfxcos": "sc:1:fx:cos", "cdlV": "sc:1:dl*.5:clip/V", "cond": "cond", "condV": "cond/V", "condK": "cond/K", **{f"condL{l}": f"cond/L{l}" for l in range(4)}}


def W_O():
    """5 lanes: what is the extra lane worth? src -> uses"""
    D = {}
    for n, s in (("n", "p1:.5:32:nn"), ("x", "p2:.5:xb2"), ("r", "~p2:.5:xb2")):
        for u, (h, k) in {"2": ("pr2/d3", "pr2/d3"), "m": ("prm/d3", "prm/d3"), "H": ("pr:1:0:clip/d3", None), "K": (None, "pr:1:0:clip/d3"), "HK": ("pr:1:0:clip/d3",) * 2, "HKr": ("pr:1:0:raw/d3",) * 2, "HKc": ("pr:1:0:cos/d3",) * 2, "HKf": ("pr:1:fx*.5:clip/d3",) * 2}.items():
            D[f"w{n}{u}"] = dict(H=h, K=k, X="pb=" + s)
    D["wvHK"] = dict(H="pr:1:0:clip/d3", K="pr:1:0:clip/d3", X="pb=va:.5"); D["wnHKh2"] = dict(H="pr:1:0:clip/d3/zh", K="pr:1:0:clip/d3/zh", X="pb=p1:.5:32:nn")
    D["wP1"] = dict(P="p1:.5:32:nn/d3", H="pr:1:0:clip/d3", K="pr:1:0:clip/d3", X="pb=h1"); D["wP2"] = dict(P="p2:.5:xb2/d3", H="pr:1:0:clip/d3", K="pr:1:0:clip/d3", X="pb=h1")
    return D


def arms(m, axis, D, hist=("own",), ref=True):
    out = []
    for h in hist:
        x = "" if h == "own" else "@" + h
        out += [f"base_{h}=" + body(m) + x] + (refs(m, h) if ref else [])
        out += [f"{n}_{h}=" + body(m, **(v if isinstance(v, dict) else {axis: v})) + x for n, v in D.items()]
    return out


def control(n, names):
    b, _, h = n.rpartition("_")
    if b == "base": return next(((x, "ref") for x in (f"p03_{h}", f"mix8_{h}") if x in names), None)
    if b in ("seq", "p03", "p013") or b.startswith("mix"): return f"base_{h}", "ref"
    if b.startswith("t4"): return (f"t4s16_{h}", "ref") if b == "t4base" else (f"t4base_{h}", "ref" if b.startswith("t4s") else "calls")
    if b[0] == "w": return (f"base_{h}", "ref") if b == "w5" else (f"w5_{h}", "calls")
    return (f"base_{h}", "calls") if f"base_{h}" in names else None


CFG = lambda f: json.load(open(f"configs/lf_v9/{f}.json"))["models"]  # noqa
OG = {"0": "0", "12": ".125", "25": ".25", "50": ".5", "100": "1"}


def lines(w):
    J = []
    for m in M:
        o = m[0] == "o"; L = {"ouro14t": 24, "ouro26t": 48}.get(m, 4); bd = {"ouro14t": 8, "ouro26t": 4, "huginn": 4}[m]

        def r(t, A, x="", nd=16, sh=None, bd=bd, k0=0):
            sh = sh or (16 if o else 8)
            for p in ("nat", "sol"):
                for k in range(k0, k0 + nd, sh):
                    J.append((f"{t}_{m}_{p}_{k}", f"scripts/lf_v9_roll.py --model {m} --panel {p} --exp {w} --tag {t} --arms '{';'.join(A)}' --bd {bd} --skip_docs {k} --n_docs {sh} {x}", A))
        if w == "P":
            if o: r("P1", arms(m, "P", P_O)); r("P2", arms(m, "P", P_O2)); r("Po", arms(m, "P", P_OO))
            else: r("P1", arms(m, "P", P_H)); r("P2", arms(m, "P", P_H2)); r("PL", arms(m, "P", P_HL))
        if w == "H":
            if o: r("H1", arms(m, "H", H_O(L)))
            else: r("H1", arms(m, "H", H_H)); r("H2", arms(m, "H", H_H2))
        if w == "K":
            if o: r("K1", arms(m, "K", K_O(L)))
            else: r("K1", arms(m, "K", K_H)); r("K2", arms(m, "K", K_H2))
        if w == "W" and o:
            D = W_O(); q = list(D.items()); w5 = {"w5": dict(X="pb=va:.5")}
            for i in range(2): r(f"W{i + 1}", arms(m, "", {**w5, **dict(q[i::2])}))
        if w == "G":      # token-wise damping sets, one-token interventions under the common native history + per-lane errors
            S = {"n": "p1:{}:32:nn", "x": "p2:{}:xb2" if o else "p2:{}:xb1"}
            r("G", arms(m, "P", {f"{k}{n}": s.format(g) + ("/d3" if o else E) for k, s in S.items() for n, g in OG.items()}, ("nat",)), "--diag", bd=min(bd, 4))
        if w == "fork":
            for p in ("nat", "sol"):
                for n in (1, 32):
                    for k in ((0,) if o else (0, 4, 8, 12)): J.append((f"fork_{m}_{p}_{n}_{k}", f"scripts/lf_v9_fork.py --model {m} --panel {p} --m {n} --skip_docs {k} --n_docs {16 if o else 4} --bd 4 --dtype {'fp32' if o else 'bf16'}", []))
        if w == "C8": r("C8", [f"{n}={b}" for n, b in CFG("select")[m]["arms"].items()], nd=48, sh=16 if o else 8)
        if w == "test": r("test", [f"{n}={b}" for n, b in CFG("freeze")[m]["arms"].items()], "--role test --split lf_v9 --N 256", nd=96, sh=16 if o else 8, bd=bd if o else 2)
    return J


if __name__ == "__main__":
    for n, c, _ in lines(sys.argv[1]):
        print(json.dumps({"name": n, "cmd": "$LF_PY_KVP " + c}))
