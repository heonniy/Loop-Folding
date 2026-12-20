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


def waveQ4s():
    """Q4 last-map solver arms on V5 dev (48 docs x nat/sol, N=256): warm start, parallel multi-start lanes combined before
    the final real round, serial round controls (one arm per job)"""
    J = []
    for R in (8, 10, 12):
        arms = {f"pf{R}": f"sv:R={R},st=pf", f"l2a{R}": f"sv:R={R},lanes=s0+pf,comb=avg", f"l2q{R}": f"sv:R={R},lanes=s0+pf,comb=aaL",
                f"l3q{R}": f"sv:R={R},lanes=s0+s0b+pf,comb=aaL", f"l3p{R}": f"sv:R={R},lanes=s0+pf+pfb,comb=aaL",
                f"l2qx{R}": f"sv:R={R},lanes=s0+pf,comb=aaL||lxe:lx_uni"}
        for nm, a in arms.items():
            for p in ("nat", "sol"):
                J.append(job(f"q4s_huginn_{nm}_{p}", "huginn", "1:1+", p, "dev", 48, f"{nm}={a}", "q4s", 8, extra=HPROF, mp="last"))
    for R in (9, 11, 13):
        for p in ("nat", "sol"):
            J.append(job(f"q4s_huginn_r{R}_{p}", "huginn", "1:1+", p, "dev", 48, f"r{R}=sv:R={R}", "q4s", 8, mp="last"))
    darms = {"dpf2": "sv:R=2,st=pf", "dl2q2": "sv:R=2,lanes=s0+pf,comb=aaL", "dl2a2": "sv:R=2,lanes=s0+pf,comb=avg", "dr3": "sv:R=3"}
    for nm, a in darms.items():
        for p in ("nat", "sol"):
            J.append(job(f"q4s_dory_{nm}_{p}", "dory", "1:1+", p, "dev", 48, f"{nm}={a}", "q4s", 16, mp="last"))
    return J


def waveQ4a():
    """information-removal ablations of the multi-start lanes (Huginn, V5 dev): no warm-start information (two native-noise
    starts), wrong-token warm start (another row's previous final), and identical lanes (must equal serial)"""
    J = []
    for R in (8, 10):
        arms = {f"l2n{R}": f"sv:R={R},lanes=s0+s0b,comb=aaL", f"l2x{R}": f"sv:R={R},lanes=s0+pfx,comb=aaL",
                f"l2s{R}": f"sv:R={R},lanes=s0+s0,comb=avg"}
        for nm, a in arms.items():
            for p in ("nat", "sol"):
                J.append(job(f"q4a_huginn_{nm}_{p}", "huginn", "1:1+", p, "dev", 48, f"{nm}={a}", "q4s", 8, mp="last"))
    return J


def waveQ2():
    """Q2 placement of the lane correction at equal rounds (Huginn, V5 dev): late only (combine before the last real round,
    = l2q), every 2 / 4 rounds (all strides), terminal only (combine after the last round, no actual F at the result)"""
    J = []
    for R in (8, 10):
        arms = {f"e2_{R}": f"sv:R={R},lanes=s0+pf,comb=aaL,every=2", f"e4_{R}": f"sv:R={R},lanes=s0+pf,comb=aaL,every=4",
                f"tm_{R}": f"sv:R={R},lanes=s0+pf,comb=aaL,term=1"}
        for nm, a in arms.items():
            for p in ("nat", "sol"):
                J.append(job(f"q2_huginn_{nm}_{p}", "huginn", "1:1+", p, "dev", 48, f"{nm}={a}", "q4s", 8, mp="last"))
    return J


# frozen finalists for the fresh test (configs/lf_v5/freeze.json records the arm strings, profiles and code hashes)
HUG_T_SER = [("r8", 8, "jac=jac;lxe=jac||lxe:lx_uni"), ("r10", 10, "jac=jac;lxe=jac||lxe:lx_uni"),
             ("r12", 12, "jac=jac;lxe=jac||lxe:lx_uni"), ("r16", 16, "jac=jac")]
HUG_T_SV = {"r9": "sv:R=9", "r11": "sv:R=11", "r13": "sv:R=13",
            "l2q8": "sv:R=8,lanes=s0+pf,comb=aaL", "l2qx8": "sv:R=8,lanes=s0+pf,comb=aaL||lxe:lx_uni",
            "l3q8": "sv:R=8,lanes=s0+s0b+pf,comb=aaL", "l2q10": "sv:R=10,lanes=s0+pf,comb=aaL",
            "l2qx10": "sv:R=10,lanes=s0+pf,comb=aaL||lxe:lx_uni", "l3q10": "sv:R=10,lanes=s0+s0b+pf,comb=aaL",
            "l2qx12": "sv:R=12,lanes=s0+pf,comb=aaL||lxe:lx_uni", "l3q12": "sv:R=12,lanes=s0+s0b+pf,comb=aaL",
            "l2n8": "sv:R=8,lanes=s0+s0b,comb=aaL", "l2x8": "sv:R=8,lanes=s0+pfx,comb=aaL", "l2s8": "sv:R=8,lanes=s0+s0,comb=avg"}


def waveTa():
    """fresh test (96 docs per panel, never used for any choice): Huginn serial controls and frozen lane methods"""
    J = []
    for p in ("nat", "sol"):
        for tag, R, arms in HUG_T_SER:
            J.append(job(f"t_huginn_{tag}_{p}", "huginn", f"s{32 - R}/1:1+", p, "test", 96, arms, "test", 8, extra=HPROF, mp="last"))
        J.append(job(f"t_huginn_seq_{p}", "huginn", "1:1+", p, "test", 96, "jac=jac", "test", 8, mp="last"))
        for nm, a in HUG_T_SV.items():
            J.append(job(f"t_huginn_{nm}_{p}", "huginn", "1:1+", p, "test", 96, f"{nm}={a}", "test", 8, extra=HPROF if "lxe" in a else "", mp="last"))
    return J


def waveTb():
    """fresh test: Ouro (Full KV -> P3 -> 2-round bridge, frozen V2 corrector) and Dory controls"""
    J = []
    for m in ["ouro14t", "ouro26t", "dory"]:
        for tag, sched, mp, depth, arms, extra in s0_specs(m):
            for p in ("nat", "sol"):
                na = arms.count("=")
                bd = max(4, BD[fam(m)] * (2 if na <= 2 else 1))
                J.append(job(f"t_{m}_{tag}_{p}", m, sched, p, "test", 96, arms, "test", bd, extra=extra, mp=mp, depth=depth))
    return J


def waveQ4o():
    """Ouro serial 4-loop traces under the P3 map (= seq) with native states, fit docs, for offline skip-predictor fits"""
    return [job(f"q4o_{m}_tr_{p}", m, "1:1+", p, "fit", 48, "tr=d4:tr:none:none", "q4o", 8, mp="0_1_3_3")
            for m in ("ouro14t", "ouro26t") for p in ("nat", "sol")]


def waveQ4x():
    """Ouro serial traces plus the extra lane responses of a 2-round executor (F1(h0), F3(h0), F3(h1)), fit docs"""
    return [job(f"q4x_{m}_trx_{p}", m, "1:1+", p, "fit", 48, "trx=d4:trx:none:none", "q4x", 8, mp="0_1_3_3")
            for m in ("ouro14t", "ouro26t") for p in ("nat", "sol")]


def waveQ4h():
    """Q4a e-homotopy lanes: trajectories under scaled e (x1.25..x3) saved for offline extrapolation tests (fit, 8 docs)"""
    em = "orig,x1.25,x1.5,x2,x3,x0.5"
    return [hjob(f"q4h_x32_{p}", p, f"--hist exact --dtype fp32 --emodes {em} --save_modes {em} --save_every 1 --ldep 31",
                 n=8, exp="q4h") for p in ("nat", "sol")]


if __name__ == "__main__":
    w = sys.argv[1]
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v5/jobs", exist_ok=True)
    with open(f"{ROOT}/configs/lf_v5/jobs/{w}.jobs", "w") as f:
        for j in J:
            f.write(json.dumps(j) + "\n")
    print(w, len(J), "jobs")
