"""lf_v8 arms, controls and job lists. python scripts/lf_v8_jobs.py <wave> -> c1f_queue job lines.
Every arm has a declared control in the SAME job (same documents, tokens, history rule). control() returns (name, kind):
  calls  same rounds AND lanes as the arm (P / H / K comparisons)      time / skip / ref  a deliberately different schedule
scripts/lf_v8_preflight.py verifies this table and the measured backbone calls before a wave may start."""
import json
import sys
M = ["ouro14t", "ouro26t", "huginn"]
SCH = {"o": "O13", "h": "w8s4"}
SEQ = {"o": "path:0,1,2,3", "h": "path:" + ",".join(map(str, range(32)))}
last = lambda n: "path:" + ",".join(map(str, range(32 - n, 32)))  # noqa
GR = {"c1": "pp:c:.5:0", "c2": "pp:c:0:.5", "c3": "pp:c:.5:.25", "c4": "pp:c:.25:.5", "p1": "pp:p:.5:0", "p2": "pp:p:0:.5", "p3": "pp:p:.5:.25", "p4": "pp:p:.25:.5"}
P_O = {"geo": "geo", "va25": "va:.25/d3", "va50": "va:.5/d3", "vn100": "vn:1/d3", "at50": "at:.5/d3", "ml50": "ml:.5/d3", "pt50": "pt:.5/d3", "pt100": "pt:1/d3",
       "ptn100": "ptn:1/d3", "ptx50": "ptx:.5/d3", "pw50": "pw:.5/d3", "va25p2": "va:.25/d2", "pt50p2": "pt:.5/d2", "va25b": "va:.25", "pt50b": "pt:.5", "ptn100b": "ptn:1", "ptx50b": "ptx:.5"}
P_OO = {"oh2": "or:h2/d3", "oF2": "or:F2/d3", "oh3": "or:h/d3", "op2": "or:h/d2", "oall": "or:h", "pjv": "proj:v", "pjp": "proj:p", "pjvam": "proj:vam", "pjvamp": "proj:vamp", "pjvamx": "proj:vamx"}
P_ER = {f"er{n}{int(100 * e)}": f"er:{k}:{e}/d3" for n, k in (("p", "+"), ("m", "-"), ("o", "o")) for e in (.25, .5, 1.)}
P_H = {"geo": "geo", "cl": "cl", "ex25": "ex:.25", "ex50": "ex:.5", "pt50": "pt:.5", "pt100": "pt:1", "ptc50": "ptc:.5", "ptc100": "ptc:1", "ptxc50": "ptxc:.5", "va25": "va:.25", "ptn50": "ptn:.5"}
P_HO = {"oall": "or:h", "oE": "or:h/d1-8", "oM": "or:h/d9-20", "oL": "or:h/d21-31", "pjd": "proj:d", "pjdg": "proj:dg", "pjdp": "proj:dp", "pjdgp": "proj:dgp", "pjdgx": "proj:dgx"}
H_O = {"ret": "ret", "a25": "a:.25", "a50": "a:.5", "a100": "a:1", "am50": "a:-.5", **GR, "a50d2": "a:.5/d2", "a50d3": "a:.5/d3", "retd2": "ret.d2", "retd3": "ret.d3", "c3d2": "pp:c:.5:.25/d2", "c3d3": "pp:c:.5:.25/d3"}
H_OO = {"T": "T", "Td2": "T/d2", "Td3": "T/d3"}
H_H = {"ret": "ret", "a25": "a:.25", "a50": "a:.5", "a100": "a:1", "am50": "a:-.5", **GR}
H_HM = {"a50cm": "a:.5/cm", "a50tl": "a:.5/tl", "a50r1": "a:.5/r1", "a50r4": "a:.5/r4", "a50r7": "a:.5/r7"}
H_HO = {"T": "T/r0-99", "Tcm": "T/cm", "Ttl": "T/tl", "Tr1": "T/r1", "Tr4": "T/r4", "Tr7": "T/r7"}
K_D = {"l0": "l0", "l0V": "l0/V", "l0K": "l0/K", "dl25": "dl:.25", "dl50": "dl:.5", "dl100": "dl:1", "dl50V": "dl:.5/V"}
K_O = {"l0d3": "l0/d3", "l0Vd3": "l0/V/d3", "l0Kd3": "l0/K/d3", "l0d2": "l0/d2", "dl50d3": "dl:.5/d3"}
K_OO = {"cond": "cond", "condV": "cond/V", "condK": "cond/K", "condd2": "cond/d2", "condd3": "cond/d3", "condVd3": "cond/V/d3", "condKd3": "cond/K/d3", "condl0": "cond/l0", "condlp": "cond/l+"}
K_HO = {"cond": "cond", "condV": "cond/V", "condK": "cond/K", "condE": "cond/d0-7", "condM": "cond/d8-23", "condL": "cond/d24-31", "condl0": "cond/l0", "condlp": "cond/l+"}


def body(m, H="", P="", K="", s=None, mix=None):
    f = "o" if m[0] == "o" else "h"
    return f"{s or SCH[f]}|{H}|{P}|{K}|{('mix' + str(mix if mix is not None else .5)) if f == 'h' and mix != 0 else ''}"


def arms(m, axis, D, hist=("nat", "own")):
    """name -> 'x_hist'; the base of every history rule comes first"""
    out = []
    for h in hist:
        sfx = {"own": "", "nat": "@nat", "fk": "@fork:base_own"}[h]
        if h == "fk" and "own" not in hist:
            out += ["base_own=" + body(m), "p03_own=path:0,3||||" if m[0] == "o" else "mix8_own=" + last(8) + "||||mix.5"]
        out.append(f"base_{h}=" + body(m) + sfx)
        if h != "fk":   # the sequential reference with the same history rule (Ouro: 2 calls, Huginn: 8 calls)
            out.append((f"p03_{h}=path:0,3||||" if m[0] == "o" else f"mix8_{h}=" + last(8) + "||||mix.5") + sfx)
        for n, x in D.items():
            out.append(f"{n}_{h}=" + body(m, **{axis: x}) + sfx)
    return list(dict.fromkeys(out))


def refs(m):
    if m[0] == "o":
        return ["seq_own=" + SEQ["o"] + "||||", "p03_own=path:0,3||||", "O13r_own=O13|ret|||"]
    return ["seq_own=" + SEQ["h"] + "||||", "mix8_own=" + last(8) + "||||mix.5", "nomix_own=w8s4||||"]


def R(m):   # references that arms() does not add itself
    return [x for x in refs(m) if not x.startswith(("p03_own", "mix8_own"))]


def control(n, names):
    b, _, h = n.rpartition("_")
    if b == "base":
        if h == "fk":
            return "base_own", "calls"
        return next(((x, "skip") for x in (f"p03_{h}", f"mix8_{h}") if x in names), None)
    if b in ("seq", "p03", "p013", "mix8", "mix12", "mix13", "mix16", "mix20", "last8", "last12"):
        return (f"base_{h}", "ref")
    if b.startswith("t4"):                 # W4/S2 transfer family
        return (f"t4s16_{h}", "skip") if b == "t4base" else ((f"t4base_{h}", "ref") if b.startswith("t4s") else (f"t4base_{h}", "calls"))
    c = f"base_{h}"
    return (c, "calls") if c in names else None


def lines(w):
    J = []
    for m in M:
        o = m[0] == "o"
        bd = {"ouro14t": 8, "ouro26t": 4, "huginn": 4}[m]
        sh = [(0, 16)] if o else [(k, 4) for k in range(0, 16, 4)]

        def r(t, A, x="", shards=sh, bd=bd):
            for p in ("nat", "sol"):
                for k, n in shards:
                    J.append((f"{t}_{m}_{p}" + (f"_{k}" if len(shards) > 1 else ""), f"scripts/lf_v8_roll.py --model {m} --panel {p} --exp {w} --tag {t} --arms '{';'.join(A)}' --bd {bd} --skip_docs {k} --n_docs {n} {x}", A))
        if w == "P":
            if o: r("Pd", R(m) + arms(m, "P", P_O)); r("Po", arms(m, "P", P_OO)); r("Pe", arms(m, "P", P_ER, ("nat",)))
            else: r("Pd", R(m) + arms(m, "P", P_H, ("own",))); r("Pdn", arms(m, "P", P_H, ("nat",))); r("Po", arms(m, "P", P_HO, ("own",))); r("Pon", arms(m, "P", P_HO, ("nat",)))
        if w == "H":
            if o: r("Hd", R(m) + arms(m, "H", H_O, ("own",))); r("Hf", arms(m, "H", {**H_O, **H_OO}, ("nat", "fk"))); r("Ho", arms(m, "H", H_OO, ("own",)))
            else:
                r("Hd", R(m) + arms(m, "H", {**H_H}, ("own",))); r("Hm", arms(m, "H", {**H_HM, **H_HO}, ("own",))); r("Hf", arms(m, "H", {**H_H, **H_HM, **H_HO}, ("nat", "fk")))
        if w == "K":
            r("Kd", R(m) + arms(m, "K", {**K_D, **(K_O if o else {})}, ("own",))); r("Ko", arms(m, "K", K_OO if o else K_HO, ("own",)))
        if w == "kvf":
            for p in ("nat", "sol"):
                for s in (1, 32):
                    for g in ((0,) if o else (0, 1)):
                        for k in ((0,) if o else (0, 4)):
                            n = 16 if o else 4
                            J.append((f"kvf_{m}_{p}_{s}_{g}_{k}", f"scripts/lf_v8_kvfork.py --model {m} --panel {p} --m {s} --set {g} --npos 3 --skip_docs {k} --n_docs {n} --bd {4 if o else 2} --dtype {'fp32' if o else 'bf16'}", []))
        if w == "dg":
            if o:
                A = arms(m, "P", {k: P_O[k] for k in ("geo", "va25b", "pt50b", "ptn100b", "ptx50b")} | {k: P_OO[k] for k in ("pjv", "pjp", "pjvam", "pjvamp", "pjvamx")}, ("nat", "own"))
                B = arms(m, "H", {k: H_O[k] for k in ("ret", "a50", "am50", *GR)}, ("nat", "own"))
            else:
                A = arms(m, "P", {k: P_H[k] for k in ("geo", "cl", "ex50", "pt50", "ptc50", "ptxc50")} | {k: P_HO[k] for k in ("pjd", "pjdg", "pjdp", "pjdgp", "pjdgx")}, ("own",))
                B = arms(m, "H", {k: H_H[k] for k in ("ret", "a50", "am50", *GR)}, ("own",))
            for t, z in (("dgP", A), ("dgH", B)):
                r(t, z, f"--diag --N {96 if o else 48} " + ("--dtype fp32" if o else ""), bd=min(bd, 4))
        if w in ("C8", "test"):
            F = json.load(open("configs/lf_v8/select.json" if w != "test" else "configs/lf_v8/freeze.json"))["models"][m]
            A = [f"{n}={b}" for n, b in F["arms"].items()]
            if w == "C8": r("C8", A, shards=[(0, 16), (16, 16), (32, 16)] if o else [(k, 4) for k in range(0, 48, 4)])   # all 8 combinations on the 48-document set
            if w == "test": r("test", A, "--role test --split lf_v8 --N 256", shards=[(k, 16) for k in range(0, 96, 16)], bd=bd if o else 2)   # 14 Huginn arms x 4 documents x 256 tokens do not fit on one GPU
    return J


if __name__ == "__main__":
    for n, c, _ in lines(sys.argv[1]):
        print(json.dumps({"name": n, "cmd": "$LF_PY_KVP " + c}))
