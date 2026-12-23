"""lf_v7 arms and job lists. python scripts/lf_v7_jobs.py <wave> -> c1f_queue job lines (json per line) on stdout"""
import json
import sys
KV = "$LF_PY_KVP"; M = ["ouro14t", "ouro26t", "huginn", "dory"]
P = lambda *d: "path:" + ",".join(map(str, d))  # noqa
R = lambda n, D=32: P(*range(D - n, D))  # noqa
E1D4 = ["seq=" + P(0, 1, 2, 3), "d2=" + P(0, 1), "d3=" + P(0, 1, 2), "p03=" + P(0, 3), "p013=" + P(0, 1, 3)]
for s in ("O13", "O23", "O33"):
    for c in ("jac", "ret"):
        E1D4 += [f"{s}{c[0]}={s}|{c}|c"] + ([] if s == "O13" else [f"{s}{c[0]}_cold={s}|{c}|c|cold"])
E1D4 += [f"O13{c[0]}_{p}=O13|{c}|{p}" for c in ("jac", "ret") for p in ("lin", "geo")] + ["O23r_cl=O23|ret|cl", "O23r_geo=O23|ret|geo"]
E1D4 += ["O122j=O122|jac|c", "O122r=O122|ret|c", "O122r_cold=O122|ret|c|cold", "O122r_noA3=O122|ret.w1|c", "O122r_kf2=O122|ret|c|kf2", "O122r_noA3_kf2=O122|ret.w1|c|kf2", "O121j=O121|jac|c", "O121r=O121|ret|c"]
one = lambda a, W: "seg:" + ",".join([f"{i}.1.1" for i in range(a)] + [f"{a}.{W}.{W}"] + [f"{i}.1.1" for i in range(a + W, 32)])  # noqa
E1H_A = ["seq=" + P(*range(32))] + [f"w{w}s{s}=w{w}s{s}|jac|c" for w, s in ((4, 1), (4, 2), (4, 4), (8, 4))] + ["w8s4_cold=w8s4|jac|c|cold", "w4s2_cold=w4s2|jac|c|cold", "w8s4_lin=w8s4|jac|lin", "w8s4_geo=w8s4|jac|geo", "w8s4_ret=w8s4|ret|c"]
E1H_B = [f"last{n}={R(n)}" for n in (8, 9, 16)] + [f"mix{n}={R(n)}|jac|c|mix{w}" for n, w in ((8, .5), (9, .5), (16, .8))] + ["first8=" + P(*range(8)), "first16=" + P(*range(16)), "w8s4_mix=w8s4|jac|c|mix.5"] + [f"one{a}={one(a, 8)}|jac|c" for a in (1, 12, 24)]


def e2(s, base_c, dep):
    """2 x 2 of the predicted update under native / forked / own history, + corrector operator diagnostics"""
    out = [f"base={s}|{base_c}|c"]  # history owner = the deployable candidate
    A = [("geo_c", f"{s}|{base_c}|geo")]
    for p in ("geo", "lin"):
        A += [(f"{p}_c", f"{s}|{base_c}|{p}")] if p == "lin" else []
        for d in ([dep] if dep == "A" or p == "lin" else [dep] + list(dep)):
            A += [(f"{p}_{k}{d}", f"{s}|{base_c}|{p}|o{k}{d}") for k in "dmb" if k != "b" or p == "geo"]
    if dep != "A":
        A += [(f"{k}", f"{s}|{k}|c") for k in ("T", "Tu", "Tm")] + [("jac", f"{s}|jac|c")]
    out += [f"base_nat={s}|{base_c}|c@nat"]
    q = "w1s1" if dep == "A" else P(0, 1, 2, 3)
    out += [f"seq_nat={q}@nat", f"seq_fork={q}@fork:base", f"seq_own={q}"]
    for n, b in A:
        out += [f"{n}_nat={b}@nat", f"{n}_fork={b}@fork:base", f"{n}_own={b}"]
    return out


# dev expansion (documents 16..47), fixed after the 16-document E1 pilot and before any test document is read
EXP = {"o": ["seq", "d2", "d3", "p03", "p013", "O13j", "O13r", "O23j", "O23r", "O33r", "O122j", "O122r", "O122r_cold", "O122r_noA3", "O121r"],
       "d": ["seq", "d2", "d3", "p03", "p013", "O13j", "O13r", "O13j_lin", "O23j", "O33j", "O122j", "O121j"],
       "h": ["seq", "w4s1", "w4s2", "w4s4", "w8s4", "w8s4_cold", "last8", "last16", "mix8", "mix16", "w8s4_mix"]}
E1H_C = ["seq=" + P(*range(32)), "w8s4=w8s4|jac|c", "w4s2=w4s2|jac|c", f"last7={R(7)}", f"last15={R(15)}", f"mix7={R(7)}|jac|c|mix.5", f"mix15={R(15)}|jac|c|mix.8", "w4s2_mix=w4s2|jac|c|mix.8", "w4s4_mix=w4s4|jac|c|mix.5"]
# post-freeze amendment (2026-12-23): w8s4 = 8 calls and w4s2 = 16 (round 0 is separate), so last7/mix7/last15/mix15 have ONE CALL FEWER.
# These add sequential controls at the same call count (8, 16) and near the same B1 latency (12, 20). Candidates are unchanged.
E1H_X = [f"last{n}={R(n)}" for n in (8, 12, 16, 20)] + [f"mix{n}{t}={R(n)}|jac|c|mix{w}" for n, w, t in ((8, .5, ""), (12, .5, ""), (12, .8, "b"), (16, .8, ""), (20, .8, ""))]
pick = lambda L, k: [x for x in L if x.split("=")[0] in k]  # noqa


def lines(w):
    J = []

    def add(n, m, cmd): J.append((n, m, cmd))
    for m in M:
        for p in ("nat", "sol"):
            def r(t, arms, x="", lo=0, hi=16):
                sh = [(k, 4) for k in range(lo, hi, 4)] if m == "huginn" else [(k, 16) for k in range(lo, hi, 16)]  # 32 banks per engine: 4-document shards
                for k, n in sh:
                    add(f"{t}_{m}_{p}" + (f"_{k}" if len(sh) > 1 else ""), m, f"scripts/lf_v7_roll.py --model {m} --panel {p} --tag {t} --arms '{';'.join(arms)}' {'--bd 4 ' if m == 'huginn' and '--bd' not in x else ''}--skip_docs {k} --n_docs {n} {x}")
            if w == "e1":
                if m == "huginn": r("e1A", E1H_A); r("e1B", E1H_B)
                else: r("e1", E1D4, f"--bd {4 if m == 'ouro26t' else 8}")
            if w == "d48":
                if m == "huginn": r("d48", pick(E1H_A + E1H_B, EXP["h"]), lo=16, hi=48); r("d48C", E1H_C, lo=0, hi=48)
                else: r("d48", pick(E1D4, EXP[m[0]]), f"--bd {4 if m == 'ouro26t' else 8}", lo=16, hi=48)
            if w == "test":
                F = json.load(open("configs/lf_v7/freeze.json"))["models"][m]
                arms = pick(E1H_A + E1H_B + E1H_C if m == "huginn" else E1D4, F["candidates"] + F["controls"] + F["diagnostic"]); arms = list(dict.fromkeys(arms))
                for k in range(0, 96, 16): add(f"test_{m}_{p}_{k}", m, f"scripts/lf_v7_roll.py --model {m} --panel {p} --role test --N 256 --tag test --arms '{';'.join(arms)}' --skip_docs {k} --n_docs 16 --bd {4 if m in ('huginn', 'ouro26t') else 8}")
            if w == "testX" and m == "huginn":
                for k in range(0, 96, 16): add(f"testX_{m}_{p}_{k}", m, f"scripts/lf_v7_roll.py --model {m} --panel {p} --role test --N 256 --tag testX --arms '{';'.join(E1H_X)}' --skip_docs {k} --n_docs 16 --bd 4")
            if w == "e2":
                if m == "huginn":
                    z = e2("w8s4", "jac", "A"); own = [x for x in z if "@" not in x]; r("e2o", own, "--exp e2 --bd 4"); r("e2f", ["base=w8s4|jac|c"] + [x for x in z if "@" in x], "--exp e2 --bd 4")
                else:
                    z = e2("O13", "ret" if m != "dory" else "jac", "23"); own = [x for x in z if "@" not in x]
                    r("e2o", own, f"--exp e2 --dtype fp32 --bd {2 if m == 'ouro26t' else 4}"); r("e2f", ["base=" + z[0].split("=")[1]] + [x for x in z if "@" in x], "--exp e2 --dtype fp32 --bd 8")
            if w == "e3": add(f"e3_{m}_{p}", m, f"scripts/lf_v7_rer.py --model {m} --panel {p}")
            if w == "kv":
                c = "ret" if m[0] == "o" else "jac"
                for s in (("O13", "O33") if m != "huginn" else ("w8s4",)):
                    for k in (1, 32): add(f"kv_{m}_{p}_{s}_{k}", m, f"scripts/lf_v7_kvfork.py --model {m} --panel {p} --arm '{s}|{c}|c' --tag {s} --m {k}" + (" --dtype bf16 --n_docs 8" if m == "huginn" else ""))
    return J


def bench(m):
    """latency arms = exactly the frozen test arms, plus the original engine"""
    F = json.load(open("configs/lf_v7/freeze.json"))["models"][m]
    return ";".join(["nat"] + list(dict.fromkeys(pick(E1H_A + E1H_B + E1H_C if m == "huginn" else E1D4, F["candidates"] + F["controls"] + F["diagnostic"]))))


if __name__ == "__main__":
    if sys.argv[1] == "benchX": print(";".join(["nat"] + pick(E1H_A + E1H_B + E1H_C, ["seq"])[:1] + pick(E1H_B, ["w8s4_mix"]) + pick(E1H_C, ["w4s2_mix"]) + E1H_X)); sys.exit()
    if sys.argv[1] == "bench": print(bench(sys.argv[2])); sys.exit()
    for n, m, c in lines(sys.argv[1]):
        print(json.dumps({"name": n, "cmd": f"{'$LF_PY_LF' if m == 'dory' else KV} {c}"}))
