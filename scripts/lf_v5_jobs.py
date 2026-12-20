"""lf_v5 job-file generator (configs/lf_v5/jobs/<wave>.jobs for scripts/c1f_queue.py). python scripts/lf_v5_jobs.py waveS0

Primary maps (unchanged from V4): Huginn last [31]*32, Ouro first two + last [0,1,3,3], Dory last [3]*4; 'full' = every loop
reads its own bank (engine-matched full-KV control). GPU policy: physical GPUs 0-5 only (the queue driver refuses 6/7).
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
V2P = "$LF_RAW/lf_v2"
HPROF = f"--profile {V2P}/profx/uni_huginn.pt,{V2P}/proff/unilast_huginn.pt"
BD = {"huginn": 8, "ouro": 16, "dory": 16}


def fam(m):
    return "ouro" if m.startswith("ouro") else m


def job(name, m, sched, panel, role, n, arms, exp, bd, N=256, extra="", skip=0, mp="primary", depth=0, ex="full", P=256,
        script="lf_v5_roll.py"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/{script} --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --skip_docs {skip} --N {N} --P {P} --sched '{sched}' --map {mp} --depth {depth} --exec {ex} --bd {bd} "
            f"--arms '{arms}' --exp {exp} --tag {name} {extra}".rstrip()}


def s0_specs(m):
    """(tag, sched, map, depth, arms, extra): compact matched controls of Stage 0 on the V5 dev split"""
    f = fam(m)
    if f == "huginn":
        lx = "jac=jac;lxe=jac||lxe:lx_uni"
        S = [("seq", "1:1+", "last", 0, lx, HPROF), ("fullt", "1:1+", "full", 0, "jac=jac", "")]
        S += [(f"r{R}", f"s{32 - R}/1:1+", "last", 0, lx, HPROF) for R in (8, 10, 12, 16)]
        S.append(("w8k2", "8:2+", "last", 0, "jac=jac;pPC=ps.pf.sec.fc;lxe=jac||lxe:lx_uni", HPROF))
        return S
    if f == "ouro":
        h12 = f"--profile {V2P}/profx2/{m}_s13_12.pt"
        h11 = f"--profile {V2P}/profx2/{m}_s13_11.pt"
        return [("seq", "1:1+", "0_1_3_3", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
                ("path013", "path:0,1,3", "0_1_3_3", 0, "jac=jac", ""), ("path03", "path:0,3", "0_3_3_3", 0, "jac=jac", ""),
                ("s13_12", "1:1/3:2", "0_1_3_3", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("v2s13_12", "1:1/3:2", "full", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("s13_11", "1:1/3:1", "0_1_3_3", 0, "jac=jac;h2=jac|hm:all_layer_2.ret", h11)]
    return [("seq", "1:1+", "last", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
            ("r2", "s2/1:1+", "last", 0, "jac=jac", ""), ("nat2", "1:1+", "full", 2, "jac=jac", "")]


def waveS0():
    """Stage 0: compact matched controls, V5 dev (48 docs per panel), N=256"""
    J = []
    for m in ["huginn", "ouro26t", "ouro14t", "dory"]:
        for tag, sched, mp, depth, arms, extra in s0_specs(m):
            for p in ("nat", "sol"):
                na = arms.count("=")
                bd = max(4, BD[fam(m)] * (2 if na <= 2 else 1))
                J.append(job(f"s0_{m}_{tag}_{p}", m, sched, p, "dev", 48, arms, "s0", bd, extra=extra, mp=mp, depth=depth))
    return J


def hjob(name, panel, extra, role="fit", n=16, N=128, bd=2, exp="q1"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} $LF_PY_KVP scripts/lf_v5_htrace.py --panel {panel} --role {role} "
            f"--n_docs {n} --N {N} --every 8 --bd {bd} --exp {exp} --tag {name} {extra}".rstrip()}


def waveQ1():
    """Q1/Q2/Q4a Huginn traces (fit role, 16 docs x 2 panels): FP32 exact history, FP32 own r10 history, BF16 exact"""
    J = []
    for p in ("nat", "sol"):
        J.append(hjob(f"q1_x32_{p}", p, "--hist exact --dtype fp32"))
        J.append(hjob(f"q1_a32_{p}", p, "--hist apx --dtype fp32 --arm_sched s22/1:1+"))
        J.append(hjob(f"q1_x16_{p}", p, "--hist exact --dtype bf16"))
    return J


if __name__ == "__main__":
    w = sys.argv[1]
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v5/jobs", exist_ok=True)
    with open(f"{ROOT}/configs/lf_v5/jobs/{w}.jobs", "w") as f:
        for j in J:
            f.write(json.dumps(j) + "\n")
    print(w, len(J), "jobs")
