"""lf_v4 job-file generator (configs/lf_v4/jobs/<wave>.jobs for scripts/c1f_queue.py). python scripts/lf_v4_jobs.py waveP0

V4 primary KV maps: Huginn last [31]*32, Ouro first two + last [0,1,3,3], Dory last [3]*4. Old engines and the V2 logical
fold are reproduced on the physical engine with map 'full' (every loop reads its own bank = V2 full-KV semantics).
GPU policy: physical GPUs 0-5 only (the queue driver is started with --gpus inside that set)."""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
V2P = "$LF_RAW/lf_v2"
HPROF = f"{V2P}/profx/uni_huginn.pt,{V2P}/proff/unilast_huginn.pt"


def fam(m):
    return "ouro" if m.startswith("ouro") else m


def job(name, m, sched, panel, role, n, arms, exp, bd, N=256, extra="", skip=0, mp="primary", depth=0, ex="full", P=256):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v4_roll.py --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --skip_docs {skip} --N {N} --P {P} --sched '{sched}' --map {mp} --depth {depth} --exec {ex} --bd {bd} "
            f"--arms '{arms}' --exp {exp} --tag {name} {extra}".rstrip()}


def p0_specs(m):
    """(tag, sched, map, depth, arms, extra) of the Phase-0 dev frontier"""
    f = fam(m)
    if f == "huginn":
        lx = "jac=jac;lxe=jac||lxe:lx_uni"
        hp = f"--profile {HPROF}"
        S = [("seq", "1:1+", "last", 0, lx, hp), ("fullt", "1:1+", "full", 0, "jac=jac", "")]
        for R in (8, 9, 10, 11, 16):
            S.append((f"r{R}", f"s{32 - R}/1:1+", "last", 0, lx, hp))
        S.append(("w8k2", "8:2+", "last", 0, "jac=jac;pP=ps.pf.sec.first;pPC=ps.pf.sec.fc;pfj=ps.pf.jac.fc;lx=jac||lx:lx_uni;lxe=jac||lxe:lx_uni", hp))
        S.append(("v2w8k2", "8:2+", "full", 0, "jac=jac", ""))
        S.append(("v2w4k2", "4:2+", "full", 0, "jac=jac", ""))
        for R in (8, 16):
            S.append((f"nat{R}", "1:1+", "full", R, "jac=jac", ""))
        return S
    if f == "ouro":
        h12 = f"--profile {V2P}/profx2/{m}_s13_12.pt"
        h11 = f"--profile {V2P}/profx2/{m}_s13_11.pt"
        return [("seq", "1:1+", "0_1_3_3", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
                ("seqP2", "1:1+", "0_3_3_3", 0, "jac=jac", ""),
                ("nat2", "1:1+", "full", 2, "jac=jac", ""), ("nat3", "1:1+", "full", 3, "jac=jac", ""),
                ("path03", "path:0,3", "0_3_3_3", 0, "jac=jac", ""), ("path013", "path:0,1,3", "0_1_3_3", 0, "jac=jac", ""),
                ("s13_11", "1:1/3:1", "0_1_3_3", 0, "jac=jac;h2=jac|hm:all_layer_2.ret", h11),
                ("w4k2", "4:2", "0_1_3_3", 0, "jac=jac", ""),
                ("s13_12", "1:1/3:2", "0_1_3_3", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("v2s13_12", "1:1/3:2", "full", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("v2s13_11", "1:1/3:1", "full", 0, "jac=jac;h2=jac|hm:all_layer_2.ret", h11),
                ("v2w4k2", "4:2", "full", 0, "jac=jac", "")]
    return [("seq", "1:1+", "last", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
            ("nat2", "1:1+", "full", 2, "jac=jac", ""), ("nat3", "1:1+", "full", 3, "jac=jac", ""),
            ("w4k2", "4:2", "last", 0, "jac=jac", ""), ("p3", "s1/1:1+", "last", 0, "jac=jac", ""),
            ("v2w4k2", "4:2", "full", 0, "jac=jac", ""), ("v2w4k1", "4:1", "full", 0, "jac=jac", "")]


BD = {"huginn": 8, "ouro": 16, "dory": 16}


def waveP0():
    """Phase-0 dev frontier: every model, nat + sol dev (48 docs each), N=256"""
    J = []
    for m in ["huginn", "ouro26t", "ouro14t", "dory"]:
        for tag, sched, mp, depth, arms, extra in p0_specs(m):
            for p in ("nat", "sol"):
                na = arms.count("=")
                bd = max(4, BD[fam(m)] * (2 if na <= 2 else 1) // (2 if na >= 5 else 1))
                J.append(job(f"p0_{m}_{tag}_{p}", m, sched, p, "dev", 48, arms, "p0", bd, extra=extra, mp=mp, depth=depth))
    return J


def bench_items(m):
    f = fam(m)
    if f == "huginn":
        it = ["nat=native", "nat8=native||||||8", "nat16=native||||||16", "fullt=pruned|1:1+|full|triton|jac",
              "seq=pruned|1:1+|last|triton|jac"]
        it += [f"r{R}=pruned|s{32 - R}/1:1+|last|triton|jac" for R in (8, 9, 10, 11, 16)]
        it += ["r8lxe=pruned|s24/1:1+|last|triton|jac|lxe:lx_uni", "pPC=pruned|8:2+|last|triton|ps.pf.sec.fc",
               "pP=phys|8:2+|last|triton|ps.pf.sec.first", "v2w8k2=logical|8:2+|full|fused|jac", "v2w8k2p=phys|8:2+|full|triton|jac",
               "v2w4k2=logical|4:2+|full|fused|jac"]
        return it
    if f == "ouro":
        return ["nat=native", "nat2=native||||||2", "nat3=native||||||3", "fullt=pruned|1:1+|full|triton|jac",
                "seq=pruned|1:1+|0_1_3_3|triton|jac", "seqP2=pruned|1:1+|0_3_3_3|triton|jac",
                "path03=pruned|path:0,3|0_3_3_3|triton|jac", "path013=pruned|path:0,1,3|0_1_3_3|triton|jac",
                "s13_11=pruned|1:1/3:1|0_1_3_3|triton|jac", "w4k2=pruned|4:2|0_1_3_3|triton|jac",
                "s13_12=pruned|1:1/3:2|0_1_3_3|triton|jac", "s13_12h2=phys|1:1/3:2|0_1_3_3|triton|jac>hm:all_layer_2.ret",
                "v2s13_12h2=logical|1:1/3:2|full|fused|jac>hm:all_layer_2.ret", "v2s13_12h2p=phys|1:1/3:2|full|triton|jac>hm:all_layer_2.ret",
                "v2s13_12=logical|1:1/3:2|full|fused|jac", "v2s13_12p=phys|1:1/3:2|full|triton|jac", "v2w4k2=logical|4:2|full|fused|jac"]
    return ["nat=native", "nat2=native||||||2", "nat3=native||||||3", "fullt=pruned|1:1+|full|triton|jac",
            "seq=pruned|1:1+|last|triton|jac", "w4k2=pruned|4:2|last|triton|jac", "p3=pruned|s1/1:1+|last|triton|jac",
            "v2w4k2=logical|4:2|full|fused|jac", "v2w4k2p=phys|4:2|full|triton|jac"]


def rjob(name, m, panel, arm_sched, extra, role="fit", n=16, N=128, bd=4, exp="p1"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v4_recover.py --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --N {N} --every 8 --arm_sched '{arm_sched}' --bd {bd} --exp {exp} --tag {name} {extra}".rstrip()}


ARM1 = {"huginn": "8:2+", "ouro": "1:1/3:1", "dory": "4:2"}


def waveP1():
    """Phase-1 recovery characterisation (fit role, 16 docs x 2 panels, every 8th of 128 scored tokens)"""
    J = []
    for m in ["huginn", "ouro14t", "ouro26t", "dory"]:
        f = fam(m)
        for p in ("nat", "sol"):
            a = ARM1[f]
            J.append(rjob(f"p1_{m}_apx32_{p}", m, p, a, "--hist apx --dtype fp32 --trace 1"))
            J.append(rjob(f"p1_{m}_exa32_{p}", m, p, a, "--hist exact --dtype fp32"))
            J.append(rjob(f"p1_{m}_apx16_{p}", m, p, a, "--hist apx --dtype bf16"))
            J.append(rjob(f"p1_{m}_nohist_{p}", m, p, a, "--hist apx --dtype fp32 --inter nohist --dirs act,rnd,tan,rad --eps 0.1"))
            if f != "ouro":
                for g in ("0.5", "0"):
                    J.append(rjob(f"p1_{m}_inj{g}_{p}", m, p, a, f"--hist apx --dtype fp32 --inter inj{g} --dirs act,rnd,tan,rad --eps 0.1"))
        if f == "ouro":
            J.append(rjob(f"p1_{m}_w4k2apx32_nat", m, "nat", "4:2", "--hist apx --dtype fp32"))
        if f == "huginn":
            J.append(rjob(f"p1_{m}_pfsapx32_nat", m, "nat", "8:2+", "--hist apx --dtype fp32 --arm pfs=ps.pf.sec.fc"))
    return J


def kjob(name, m, panel, arm_sched, extra="", role="fit", n=16, N=256, bd=8, exp="p1"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v4_kv2x2.py --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --N {N} --arm_sched '{arm_sched}' --bd {bd} --exp {exp} --tag {name} {extra}".rstrip()}


def waveP1kv():
    """Phase-1 hidden x KV counterfactuals (fit role, 16 docs x 2 panels)"""
    J = []
    for m in ["huginn", "ouro14t", "ouro26t", "dory"]:
        f = fam(m)
        for p in ("nat", "sol"):
            J.append(kjob(f"p1kv_{m}_{p}", m, p, ARM1[f], bd=4 if f == "huginn" else 8))
        if f == "ouro":
            J.append(kjob(f"p1kv_{m}_w4k2_nat", m, "nat", "4:2"))
        if f == "huginn":
            J.append(kjob(f"p1kv_{m}_pfs_nat", m, "nat", "8:2+", "--arm pfs=ps.pf.sec.fc", bd=4))
            J.append(kjob(f"p1kv_{m}_r8_nat", m, "nat", "s24/1:1+", bd=4))
    return J


def waveP0r():
    """Phase-0 jobs that ran out of memory with two jobs per GPU (re-run with half the batch; finished batches are kept)"""
    J = []
    for j in waveP0():
        if j["name"] in ("p0_huginn_fullt_nat", "p0_huginn_v2w4k2_sol", "p0_huginn_v2w8k2_sol", "p0_ouro26t_w4k2_nat", "p0_ouro26t_v2w4k2_nat"):
            j["cmd"] = j["cmd"].replace("--bd 16", "--bd 8").replace("--bd 8 ", "--bd 6 ") if "--bd 16" not in j["cmd"] else j["cmd"].replace("--bd 16", "--bd 8")
            J.append(j)
    return J


def waveP3c():
    """Phase 3 (D4): on-policy traces of the two-round executor (zero profile = 1:1/3:1) for predictor/combiner fitting;
    fit split only (dev stays for selection)"""
    J = []
    for m in ("ouro14t", "ouro26t", "dory"):
        py = "$LF_PY_LF" if m == "dory" else "$LF_PY_KVP"
        for p in ("nat", "sol"):
            J.append({"name": f"p3c_{m}_{p}", "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {py} scripts/lf_v4_r2collect.py --model {m} --panel {p} --role fit "
                      f"--n_docs 48 --N 256 --every 4 --bd 8 --exp p3 --tag c0"})
    return J


def waveP3d():
    """Phase 3 dev rollouts of the model-specific candidates (fixed before dev: fitted keys come from the fit split)"""
    J = []
    for m in ("ouro14t", "ouro26t"):
        prof = f"--profile $LF_RAW/lf_v4/p3/profiles/{m}_r2.pt"
        for key in (("Tc", "Hc", "ALLc") if m == "ouro14t" else ("ALLc",)):  # confirmation of a smoke negative (4 docs)
            arm = "r2=r2" + (":" + key if key else "")
            for p in ("nat",):
                J.append(job(f"p3_{m}_r2{key}_{p}", m, "1:1/3:1", p, "dev", 48, arm, "p3", 16, extra=prof, mp="0_1_3_3"))
    for p in ("nat", "sol"):
        J.append(job(f"p3_dory_r1_{p}", "dory", "s3/1:1+", p, "dev", 48, "jac=jac", "p3", 16, mp="last"))
        J.append(job(f"p3_dory_r2_{p}", "dory", "s2/1:1+", p, "dev", 48, "jac=jac", "p3", 16, mp="last"))
        for R in (12, 14):
            J.append(job(f"p3_huginn_r{R}_{p}", "huginn", f"s{32 - R}/1:1+", p, "dev", 48, "jac=jac;lxe=jac||lxe:lx_uni", "p3", 8,
                         extra=f"--profile {HPROF}", mp="last"))
    return J


# ---------------------------------------------------------------- frozen finalists (Phase 4)
# (tag, sched, map, depth, arms, extra, bench item). 'final' = V4 method candidates chosen on dev; 'base' = native and strong
# baselines. Written to configs/lf_v4/finalists/finalists.json (hashed) BEFORE any test-role run.
def finalists():
    hp = f"--profile {HPROF}"
    H = [("final", "r16", "s16/1:1+", "last", 0, "jac=jac", "", "r16=gpruned|s16/1:1+|last|triton|jac"),
         ("final", "r12", "s20/1:1+", "last", 0, "jac=jac;lxe=jac||lxe:lx_uni", hp, "r12lxe=gpruned|s20/1:1+|last|triton|jac|lxe:lx_uni"),
         ("final", "r10", "s22/1:1+", "last", 0, "jac=jac;lxe=jac||lxe:lx_uni", hp, "r10lxe=gpruned|s22/1:1+|last|triton|jac|lxe:lx_uni"),
         ("base", "seq", "1:1+", "last", 0, "jac=jac", "", "seq=gpruned|1:1+|last|triton|jac"),
         ("base", "pfs", "8:2+", "last", 0, "pPC=ps.pf.sec.fc", hp, "pPC=pruned|8:2+|last|triton|ps.pf.sec.fc"),
         ("base", "v2w4k2", "4:2+", "full", 0, "jac=jac", "", "v2w4k2=logical|4:2+|full|fused|jac"),
         ("base", "nat16", "1:1+", "full", 16, "jac=jac", "", "nat16=native||||||16"),
         ("base", "nat8", "1:1+", "full", 8, "jac=jac", "", "nat8=native||||||8")]
    O = [("final", "seq", "1:1+", "0_1_3_3", 0, "jac=jac", "", "seq=gpruned|1:1+|0_1_3_3|triton|jac"),
         ("final", "path013", "path:0,1,3", "0_1_3_3", 0, "jac=jac", "", "path013=gpruned|path:0,1,3|0_1_3_3|triton|jac"),
         ("final", "path03", "path:0,3", "0_3_3_3", 0, "jac=jac", "", "path03=gpruned|path:0,3|0_3_3_3|triton|jac"),
         ("base", "nat3", "1:1+", "full", 3, "jac=jac", "", "nat3=native||||||3"),
         ("base", "nat2", "1:1+", "full", 2, "jac=jac", "", "nat2=native||||||2"),
         ("base", "v2s13_12h2", "1:1/3:2", "full", 0, "h2=jac|hm:all_layer_2.ret", "PROF12",
          "v2s13_12h2p=phys|1:1/3:2|full|triton|jac>hm:all_layer_2.ret")]
    Dr = [("final", "r2", "s2/1:1+", "last", 0, "jac=jac", "", "r2=gpruned|s2/1:1+|last|triton|jac"),
          ("final", "seq", "1:1+", "last", 0, "jac=jac", "", "seq=gpruned|1:1+|last|triton|jac"),
          ("base", "nat2", "1:1+", "full", 2, "jac=jac", "", "nat2=native||||||2"),
          ("base", "v2w4k2", "4:2", "full", 0, "jac=jac", "", "v2w4k2p=phys|4:2|full|triton|jac")]
    return {"huginn": H, "ouro14t": O, "ouro26t": O, "dory": Dr}


def write_finalists():
    import hashlib
    F = {m: [dict(zip(("kind", "tag", "sched", "map", "depth", "arms", "extra", "bench"), r)) for r in rows]
         for m, rows in finalists().items()}
    body = json.dumps(F, sort_keys=True)
    out = {"models": F, "sha256_models": hashlib.sha256(body.encode()).hexdigest(),
           "basis": "dev Phase 0 (p0_dev.json) and Phase 3 (p3_dev.json); fixed before any test-role run",
           "test": {"nat": "test[0:96]", "sol": "gsm test[0:96]", "long": "nat long[8:24], P=2048"}}
    os.makedirs(f"{ROOT}/configs/lf_v4/finalists", exist_ok=True)
    json.dump(out, open(f"{ROOT}/configs/lf_v4/finalists/finalists.json", "w"), indent=1, sort_keys=True)
    return out["sha256_models"]


def waveT():
    """Phase 4 fresh test (finalists frozen first): nat test 96, sol test 96, long composites 16 (P=2048)"""
    J = []
    for m, rows in finalists().items():
        for kind, tag, sched, mp, depth, arms, extra, _ in rows:
            if extra == "PROF12":
                extra = f"--profile {V2P}/profx2/{m}_s13_12.pt"
            bd = {"huginn": 8, "ouro": 16, "dory": 16}[fam(m)]
            for p, role, n, skip, P in (("nat", "test", 96, 0, 256), ("sol", "test", 96, 0, 256), ("nat", "long", 16, 8, 2048)):
                b = bd if P == 256 else max(2, bd // 4)
                J.append(job(f"t_{m}_{tag}_{p}{'L' if role == 'long' else ''}", m, sched, p, role, n, arms, "t", b,
                             extra=extra, mp=mp, depth=depth, skip=skip, P=P))
    return J


CTX = {"huginn": "1024,3072", "ouro": "1024,4096", "dory": "1024,4096"}


def bench_cmd(m, items, out, Bs="1,2,4,8,16,32", ctxs=None, n=50, reps=2, extra=""):
    return (f"{PY[m]} scripts/lf_v4_bench.py --model {m} --items '{';'.join(items)}' --Bs {Bs} --ctxs {ctxs or CTX[fam(m)]} "
            f"--n {n} --reps {reps} --out {out} {extra}".rstrip())


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "finalbench_c":  # the same frozen items with compiled native submodules, all four models on exclusive GPU 5
        cmds = []
        for m in ("dory", "ouro14t", "ouro26t", "huginn"):
            items = ["nat=native"] + [r[-1] for r in finalists()[m]]
            prof = f"--profile {HPROF}" if m == "huginn" else (f"--profile {V2P}/profx2/{m}_s13_12.pt" if m.startswith("ouro") else "")
            cmds.append("CUDA_VISIBLE_DEVICES=5 " + bench_cmd(m, items, f"$LF_RAW/lf_v4/bench/finalc_{m}.json", n=50, reps=3,
                                                              extra=prof + " --compile 1") + f" > $LF_RAW/lf_v4/bench/finalc_{m}.log 2>&1")
        open(f"{ROOT}/scripts/lf_v4_finalbench_c.sh", "w").write(
            "#!/bin/bash\n# generated by lf_v4_jobs.py finalbench_c; compiled MLP/norm submodules for every item\n" + "\n".join(cmds) + "\n")
        print("wrote scripts/lf_v4_finalbench_c.sh")
        sys.exit(0)
    if w == "finalbench":  # exclusive-GPU timing of the frozen finalists: GPU 5 huginn -> dory, GPU 4 ouro14t -> ouro26t
        L = {5: ["huginn", "dory"], 4: ["ouro14t", "ouro26t"]}
        with open(f"{ROOT}/scripts/lf_v4_finalbench.sh", "w") as fh:
            fh.write("#!/bin/bash\n# generated by lf_v4_jobs.py finalbench (frozen finalists); run on the pod from ~/lf_c1f\n")
            fh.write("mkdir -p $LF_RAW/lf_v4/bench\n")
            for g, ms in L.items():
                cmds = []
                for m in ms:
                    items = ["nat=native"] + [r[-1] for r in finalists()[m]]
                    prof = f"--profile {HPROF}" if m == "huginn" else (f"--profile {V2P}/profx2/{m}_s13_12.pt" if m.startswith("ouro") else "")
                    cmds.append(f"CUDA_VISIBLE_DEVICES={g} " + bench_cmd(m, items, f"$LF_RAW/lf_v4/bench/final_{m}.json", n=50, reps=3, extra=prof)
                                + f" > $LF_RAW/lf_v4/bench/final_{m}.log 2>&1")
                fh.write("( " + " ; ".join(cmds) + " ) &\n")
            fh.write("wait\n")
        print("wrote scripts/lf_v4_finalbench.sh")
        sys.exit(0)
    if w == "freeze":
        print("finalists sha256(models)", write_finalists())
        sys.exit(0)
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v4/jobs", exist_ok=True)
    with open(f"{ROOT}/configs/lf_v4/jobs/{w}.jobs", "w") as fh:
        for j in J:
            fh.write(json.dumps(j) + "\n")
    print(w, len(J), "jobs")
