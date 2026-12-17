"""lf_v3 job-file generator (configs/lf_v3/jobs/<wave>.jobs for scripts/c1f_queue.py). python scripts/lf_v3_jobs.py waveK0

Primary KV maps (docs/LF_V3_INFORMATION_AWARE_CORRECTION_SYSTEM_H200.md section 2): Huginn m(d)=31 for every d, Ouro
m=[0,3,3,3] (first + last), Dory m=[3,3,3,3]. In the logical implementation (lf_v2 Rig) a map is the commit-time KV arm
'share:<m>' ('last' for Huginn); 'stale' keeps one bank per loop (= full KV)."""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
MODELS = ["huginn", "ouro26t", "ouro14t", "dory"]
MAP = {"huginn": "last", "ouro14t": "share:0_3_3_3", "ouro26t": "share:0_3_3_3", "dory": "share:3_3_3_3"}
V2P = "$LF_RAW/lf_v2"
HPROF = f"{V2P}/profx/uni_huginn.pt,{V2P}/proff/unilast_huginn.pt"


def fam(m):
    return "ouro" if m.startswith("ouro") else m


def job(name, m, sched, panel, role, n, arms, exp, bd, N=256, extra="", skip=0, script="lf_v2_kv.py"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/{script} --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --skip_docs {skip} --N {N} --sched '{sched}' --bd {bd} --arms '{arms}' --split lf_v3 --ns lf_v3 "
            f"--exp {exp} --tag {name} {extra}"}


K0S = {"huginn": {"seq": "1:1+", "p8": "s24/1:1+", "p11": "s21/1:1+", "p16": "s16/1:1+", "w8k2": "8:2+", "w8k3": "8:3+"},
       "ouro": {"seq": "1:1+", "s13_12": "1:1/3:2", "s13_11": "1:1/3:1", "s121_111": "1:1/2:1/1:1"},
       "dory": {"seq": "1:1+", "w4k2": "4:2", "w4k1": "4:1", "p2": "s2/1:1+", "p3": "s1/1:1+"}}


def k0arms(m, sn):
    f = fam(m)
    if f == "huginn":
        return "full=none|stale;last=none|last;lx=none|lastx:lx_uni", f"--profile {HPROF}"
    if f == "dory":
        return "full=none|stale;last=none|share:3_3_3_3", ""
    a = ["full=none|stale", "fl=none|share:0_3_3_3", "last=none|share:3_3_3_3", "f2l=none|share:0_1_3_3"]
    if sn == "seq":
        return ";".join(a), ""
    a += ["full_ret=none|stale|ret", "fl_ret=none|share:0_3_3_3|ret", "full_h2=hm:all_layer_2.ret|stale", "fl_h2=hm:all_layer_2.ret|share:0_3_3_3"]
    return ";".join(a), f"--profile {V2P}/profx2/{m}_{sn}.pt"


def waveK0():
    """K0: requested map vs full KV on fresh dev docs, every relevant schedule (sharing-only loss = 'seq' rows)"""
    J = []
    for m in MODELS:
        f = fam(m)
        for sn, s in K0S[f].items():
            arms, extra = k0arms(m, sn)
            for p in ("nat", "sol"):
                bd = {"huginn": 12, "dory": 16}.get(f, 16)
                J.append(job(f"k0_{m}_{sn}_{p}", m, s, p, "dev", 32, arms, "k0", bd, extra=extra))
    return J


def job3(name, m, sched, panel, role, n, arms, exp, bd, N=256, extra="", skip=0, mp="primary"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v3_roll.py --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --skip_docs {skip} --N {N} --sched '{sched}' --map {mp} --bd {bd} --arms '{arms}' --exp {exp} --tag {name} {extra}"}


K1S = {"huginn": {"seq": "1:1+", "p8": "s24/1:1+", "p11": "s21/1:1+", "p16": "s16/1:1+", "w8k2": "8:2+", "w8k3": "8:3+",
                  "w4k2": "4:2+", "a42": "s16/4:2+"},
       "ouro": {"seq": "1:1+", "s13_12": "1:1/3:2", "s13_11": "1:1/3:1", "s121_111": "1:1/2:1/1:1", "w2k1": "2:1/2:1"},
       "dory": {"seq": "1:1+", "w4k2": "4:2", "w4k1": "4:1", "p2": "s2/1:1+", "p3": "s1/1:1+", "w2k1": "2:1/2:1"}}
HPROF2 = {"s13_12", "s13_11", "s121_111", "w2k1"}


def k1arms(m, sn, mp):
    f = fam(m)
    if f == "huginn":
        return ("jac=jac;lx=jac||lx:lx_uni", f"--profile {HPROF}") if mp == "primary" else ("jac=jac", "")
    if f == "dory" or sn == "seq":
        return "jac=jac", ""
    a = "jac=jac;ret=ret"
    if sn in HPROF2:
        a += ";h2=jac|hm:all_layer_2.ret"
        return a, f"--profile {V2P}/profx2/{m}_{sn}.pt"
    return a, ""


def waveK1():
    """K0 primary protocol (lf_v3_roll, same-map sequential prefill, physical banks): requested map vs full KV per schedule;
    the native same-map model M is the reference of every job (map_kl = sharing-only loss). Ouro also last-only and
    first-two+last diagnostics; one natx-prefill control per model."""
    J = []
    for m in MODELS:
        f = fam(m)
        maps = ["primary", "full"] + (["3_3_3_3", "0_1_3_3"] if f == "ouro" else [])
        for mp in maps:
            for sn, s in K1S[f].items():
                if mp in ("3_3_3_3", "0_1_3_3") and sn not in ("seq", "s13_12", "s13_11"):
                    continue
                if mp == "full" and sn == "seq":
                    continue
                arms, extra = k1arms(m, sn, mp)
                for p in ("nat", "sol"):
                    bd = {"huginn": 8, "dory": 8}.get(f, 16)
                    J.append(job3(f"k1_{m}_{mp}_{sn}_{p}", m, s, p, "dev", 32, arms, "k1", bd, extra=extra, mp=mp))
        sn = {"huginn": "w8k2", "dory": "w4k2"}.get(f, "s13_12")
        for p in ("nat", "sol"):
            J.append(job3(f"k1_{m}_natx_{sn}_{p}", m, K1S[f][sn], p, "dev", 32, "jac=jac", "k1", 8, extra="--prefill natx"))
    return J


CARMS = {"huginn": "jac=jac;lin=lin;T=T;Tw0=T.w0;extj=ps.ext.jac.b0.75;ext5=ps.ext.jac.b0.5;ext2=ps.ext.jac.b0.25;exts=ps.ext.sec.b0.75;exts5=ps.ext.sec.b0.5;cs=ps.c.sec",
         "ouro": "jac=jac;ret=ret;T=T;Tw0=T.w0;extj=ps.ext.jac;ext5=ps.ext.jac.b0.5;exts=ps.ext.sec;exts5=ps.ext.sec.b0.5;ptj=ps.pt.jac;cs=ps.c.sec",
         "dory": "jac=jac;ret=ret;T=T;Tw0=T.w0;extj=ps.ext.jac;ext5=ps.ext.jac.b0.5;exts=ps.ext.sec;exts5=ps.ext.sec.b0.5;ptj=ps.pt.jac;cs=ps.c.sec"}
CS = {"huginn": ["w8k2", "w8k3", "w4k2", "a42"], "ouro": ["s13_12", "s13_11", "w2k1"], "dory": ["w4k2", "w4k1", "w2k1"]}


def waveC1():
    """C1 oracle headroom + C4 informative-lane pilot, primary map, dev 32 docs/panel, traces of jac/exts for C0/C2"""
    J = []
    for m in MODELS:
        f = fam(m)
        for sn in CS[f]:
            for p in ("nat", "sol"):
                bd = {"huginn": 4, "dory": 4}.get(f, 8)
                J.append(job3(f"c1_{m}_{sn}_{p}", m, K1S[f][sn], p, "dev", 32, CARMS[f], "c1", bd,
                              extra="--trace 16 --trace_docs 4 --trace_arms 0"))
    return J


def bench(name, m, items, Bs, ctxs, extra=""):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v3_bench.py --model {m} --items '{items}' "
            f"--Bs {Bs} --ctxs {ctxs} --n 30 --reps 2 --out $LF_RAW/lf_v3/bench/{name}.json {extra}"}


def s0items(f):
    if f == "huginn":
        v = ["nat=native", "v2w8k2=logical|8:2+|full||jac", "seqf=phys|1:1+|last|fused|jac", "seqt=phys|1:1+|last|triton|jac",
             "p8=phys|s24/1:1+|last|triton|jac"]
        for sn, s in (("w8k2", "8:2+"), ("w4k2", "4:2+")):
            v += [f"{sn}l=logical|{s}|last||jac", f"{sn}g=phys|{s}|last|gather|jac", f"{sn}f=phys|{s}|last|fused|jac",
                  f"{sn}t=phys|{s}|last|triton|jac", f"{sn}p=pruned|{s}|last|triton|jac"]
        v += ["w8k2s=phys|8:2+|last|triton|ps.ext.sec.b0.75"]
    else:
        s, sn = ("1:1/3:2", "s13_12") if f == "ouro" else ("4:2", "w4k2")
        v = ["nat=native", f"v2{sn}=logical|{s}|full||jac", "seqf=phys|1:1+|primary|fused|jac", "seqt=phys|1:1+|primary|triton|jac",
             f"{sn}l=logical|{s}|primary||jac", f"{sn}g=phys|{s}|primary|gather|jac", f"{sn}f=phys|{s}|primary|fused|jac",
             f"{sn}t=phys|{s}|primary|triton|jac", f"{sn}p=pruned|{s}|primary|triton|jac", f"{sn}s=phys|{s}|primary|triton|ps.ext.sec"]
    return ";".join(v)


def waveS0():
    """S0-S3 latency / memory surface on an exclusive GPU (B x context x item), with a kernel breakdown at small grids"""
    J = []
    for m in MODELS:
        f = fam(m)
        Bs = "1,8,32" if f == "huginn" else "1,8,32,128"
        cl = "3072" if f == "huginn" else "4096"  # Huginn's native engine is limited to 4096 positions
        J.append(bench(f"s0_{m}", m, s0items(f), Bs, f"1024,{cl}"))
        J.append(bench(f"s0k_{m}", m, s0items(f), "1,32", cl, extra="--kernels 1 --n 10 --reps 1"))
    return J


def waveK2():
    """Ouro read assignment under the SAME stored banks: P = 2 maps whose middle loops read the first bank instead of
    the last one (memory identical to first+last), plus a {1, 3} store; one deployable arm"""
    J = []
    for m in ("ouro14t", "ouro26t"):
        for mp in ("0_0_3_3", "0_0_0_3", "1_1_3_3"):
            for sn in ("seq", "s13_12", "s121_111"):
                for p in ("nat", "sol"):
                    J.append(job3(f"k2_{m}_{mp}_{sn}_{p}", m, K1S["ouro"][sn], p, "dev", 32, "jac=jac", "k2", 16, mp=mp))
    return J


def waveS1():
    """S1 capacity: largest batch that fits and its throughput at the longest context, native vs V2 vs V3 paths"""
    J = []
    for m in MODELS:
        f = fam(m)
        if f == "huginn":
            it = "nat=native;v2w8k2=logical|8:2+|full||jac;seqt=phys|1:1+|last|triton|jac;w8k2p=pruned|8:2+|last|triton|jac"
            Bs, c = "8,16,32,64,128,256", "3072"
        elif f == "ouro":
            it = "nat=native;v2s13_12=logical|1:1/3:2|full||jac;seqt=phys|1:1+|primary|triton|jac;s13_12p=pruned|1:1/3:2|primary|triton|jac"
            Bs, c = "16,32,48,64,96,128", "4096"
        else:
            it = "nat=native;v2w4k2=logical|4:2|full||jac;seqt=phys|1:1+|primary|triton|jac;w4k2p=pruned|4:2|primary|triton|jac"
            Bs, c = "16,32,64,128,256", "4096"
        J.append(bench(f"s1_{m}", m, it, Bs, c, extra="--parity 0").copy())
        J[-1]["cmd"] = J[-1]["cmd"].replace("--n 30 --reps 2", "--n 20 --reps 1")
    return J


def waveS0k():
    """kernel-category breakdown rerun (Triton kernels classified as attention_triton)"""
    return [dict(j, name=j["name"].replace("s0k_", "s0k2_"), cmd=j["cmd"].replace("/s0k_", "/s0k2_"))
            for j in waveS0() if j["name"].startswith("s0k_") and "dory" not in j["name"]]


def waveC4b():
    """C4 pilots at full dev size: warm-start lanes (previous token's committed states), Anderson mixing of the token's
    own measured responses, Ouro bank adapter (lf_v3_fit_bank, KV and V-only)"""
    J = []
    H = "huginn"
    for p in ("nat", "sol"):
        J.append(job3(f"c4b_huginn_p8_and_{p}", H, "s24/1:1+", p, "dev", 32,
                      "jac=jac;a2=and.m2.s1;a3=and.m3.s4;a3b=and.m3.s4.b0.5", "c4b", 4))
        J.append(job3(f"c4b_huginn_w8k2_warm_{p}", H, "8:2+", p, "dev", 32,
                      "jac=jac;pf0=ps.pf.jac.first;pw0=ps.pw.jac.first;pf=ps.pf.jac;pfs=ps.pf.sec.first", "c4b", 4))
        for m in ("ouro14t", "ouro26t"):
            J.append(job3(f"c4b_{m}_s13_12_warm_{p}", m, "1:1/3:2", p, "dev", 32,
                          "jac=jac;pf0=ps.pf.jac.first;pw0=ps.pw.jac.first;pw=ps.pw.jac;a2=and.m2.s1", "c4b", 8))
        for kv in ("KV", "V"):
            J.append(job3(f"c4b_ouro14t_seq_adapt{kv}_{p}", "ouro14t", "1:1+", p, "dev", 32, "jac=jac", "c4b", 16,
                          extra=f"--adapt $LF_RAW/lf_v3/adapters/ouro14t_primary.pt --adapt_kv {kv}"))
            J.append(job3(f"c4b_ouro14t_s13_12_adapt{kv}_{p}", "ouro14t", "1:1/3:2", p, "dev", 32, "jac=jac", "c4b", 16,
                          extra=f"--adapt $LF_RAW/lf_v3/adapters/ouro14t_primary.pt --adapt_kv {kv}"))
    return J


def waveT(fn="finalists.json", pre="t_"):
    """C6 fresh test of the frozen finalists (configs/lf_v3/finalists/finalists.json): test role 64 docs per panel and
    the nat long role (32 docs, 2048-token prompts). Nothing here is tuned on test."""
    F = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs/lf_v3/finalists", fn)))
    J = []
    for m, spec in F["models"].items():
        for e in spec["jobs"]:
            for p, role, n, extra in (("nat", "test", 64, ""), ("sol", "test", 64, ""), ("nat", "long", 32, " --P 2048")):
                bd = e.get("bd", 8) if role != "long" else max(2, e.get("bd", 8) // 4)
                J.append(job3(f"{pre}{m}_{e['name']}_{p}{'L' if role == 'long' else ''}", m, e["sched"], p, role, n, e["arms"], "test", bd,
                              extra=(e.get("extra", "") + extra).strip(), mp=e["map"]))
    return J


def waveT2():
    """C6 fresh test of the supplementary finalist (finalists_supp.json) plus its latency (exclusive GPU 7 wave is separate)"""
    return waveT("finalists_supp.json", "t2_")


def waveS0d():
    """latency points needed by the integrated frontier: Ouro P=3 reference map (seq), Dory at B8 with w4k1"""
    J = [bench(f"s0d_{m}", m, "nat=native;seqt=phys|1:1+|primary|triton|jac;seqP3t=phys|1:1+|0_1_3_3|triton|jac;"
               "s13_12p=pruned|1:1/3:2|primary|triton|jac", "1,8,32", "1024,4096") for m in ("ouro14t", "ouro26t")]
    J.append(bench("s0d_dory", "dory", "nat=native;v2w4k2=logical|4:2|full||jac;seqt=phys|1:1+|primary|triton|jac;"
                   "w4k2p=pruned|4:2|primary|triton|jac;w4k1p=pruned|4:1|primary|triton|jac", "1,8,32", "1024,4096"))
    return J


def waveT3():
    """C6 fresh test of the Ouro P=3 reference map (finalists_supp2.json)"""
    return waveT("finalists_supp2.json", "t3_")


def waveS0b():
    return [bench("s0b_huginn", "huginn", "p8=pruned|s24/1:1+|primary|triton|jac;w8k2pfsp=pruned|8:2+|primary|triton|ps.pf.sec.first;"
                  "w8k2pfst=phys|8:2+|primary|triton|ps.pf.sec.first", "1,8,32", "1024,3072")]


def waveS0c():
    """implementation-matched baseline: the same PhysEngine with the FULL map (no sharing, every loop keeps its bank,
    preallocated, triton/fused attention) - separates the gain of KV sharing from the gain of the engine/kernel"""
    J = []
    for m, ctx, Bs in (("huginn", "1024,3072", "1,8,32"), ("ouro14t", "1024,4096", "1,8,32"), ("ouro26t", "1024,4096", "1,8,32"),
                       ("dory", "1024,4096", "1,8,32")):
        it = ["nat=native", "fullf=phys|1:1+|full|fused|jac", "fullt=phys|1:1+|full|triton|jac", "seqt=phys|1:1+|primary|triton|jac"]
        J.append(bench(f"s0c_{m}", m, ";".join(it), Bs, ctx))
    return J


if __name__ == "__main__":
    w = sys.argv[1]
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v3/jobs", exist_ok=True)
    open(f"{ROOT}/configs/lf_v3/jobs/{w}.jobs", "w").write("".join(json.dumps(j) + "\n" for j in J))
    print(w, len(J))
