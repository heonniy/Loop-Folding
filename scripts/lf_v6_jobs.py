"""lf_v6 job-file generator (configs/lf_v6/jobs/<wave>.jobs for scripts/c1f_queue.py). python scripts/lf_v6_jobs.py waveS0

Primary maps unchanged: Huginn last [31]*32, Ouro first two + last [0,1,3,3] (P3), Dory last [3]*4; 'full' = every loop its own
bank. GPU policy: physical GPUs 0-5 only (the queue driver refuses 6/7). Roles: V6 split (configs/lf_v6/splits/docs.json):
fit 96 / dev 48 / conf 48 / test 96 (+ long 24) per panel.
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
V2P = "$LF_RAW/lf_v2"
HPROF = f"--profile {V2P}/profx/uni_huginn.pt,{V2P}/proff/unilast_huginn.pt"
LX = "||lxe:lx_uni"
BD = {"huginn": 8, "ouro": 16, "dory": 16}
OL = {"ouro14t": 24, "ouro26t": 48}  # decoder layers per loop


def fam(m):
    return "ouro" if m.startswith("ouro") else m


def job(name, m, sched, panel, role, n, arms, exp, bd, N=256, extra="", skip=0, mp="primary", depth=0, ex="full", P=256,
        script="lf_v6_roll.py"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/{script} --model {m} --panel {panel} --role {role} "
            f"--n_docs {n} --skip_docs {skip} --N {N} --P {P} --sched '{sched}' --map {mp} --depth {depth} --exec {ex} --bd {bd} "
            f"--arms '{arms}' --exp {exp} --tag {name} {extra}".rstrip()}


def s0_specs(m):
    """(tag, sched, map, depth, arms, extra): matched controls (V5 Stage-0 set + serial+lxe at every R of the frontier)"""
    f = fam(m)
    lx = "jac=jac;lxe=jac" + LX
    if f == "huginn":
        S = [("seq", "1:1+", "last", 0, lx, HPROF), ("fullt", "1:1+", "full", 0, "jac=jac", "")]
        S += [(f"r{R}", f"s{32 - R}/1:1+", "last", 0, lx, HPROF) for R in (6, 7, 8, 9, 10, 11, 12, 13, 14, 16)]
        return S
    if f == "ouro":
        h12 = f"--profile {V2P}/profx2/{m}_s13_12.pt"
        h11 = f"--profile {V2P}/profx2/{m}_s13_11.pt"
        return [("seq", "1:1+", "0_1_3_3", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
                ("path013", "path:0,1,3", "0_1_3_3", 0, "jac=jac", ""), ("path03", "path:0,3", "0_3_3_3", 0, "jac=jac", ""),
                ("s13_12", "1:1/3:2", "0_1_3_3", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("v2s13_12", "1:1/3:2", "full", 0, "jac=jac;ret=ret;h2=jac|hm:all_layer_2.ret", h12),
                ("s13_11", "1:1/3:1", "0_1_3_3", 0, "jac=jac;h2=jac|hm:all_layer_2.ret", h11),
                ("v2s13_11", "1:1/3:1", "full", 0, "jac=jac;h2=jac|hm:all_layer_2.ret", h11)]
    return [("seq", "1:1+", "last", 0, "jac=jac", ""), ("fullt", "1:1+", "full", 0, "jac=jac", ""),
            ("r2", "s2/1:1+", "last", 0, "jac=jac", ""), ("r3", "s1/1:1+", "last", 0, "jac=jac", ""), ("nat2", "1:1+", "full", 2, "jac=jac", "")]


# Huginn lane methods carried over from V5 (reproduced on V6 dev)
HUG_V5 = {"l2q8": "sv:R=8,lanes=s0+pf,comb=aaL", "l2qx8": "sv:R=8,lanes=s0+pf,comb=aaL" + LX,
          "l3q8": "sv:R=8,lanes=s0+s0b+pf,comb=aaL", "l2q10": "sv:R=10,lanes=s0+pf,comb=aaL",
          "l2qx10": "sv:R=10,lanes=s0+pf,comb=aaL" + LX, "l2qx12": "sv:R=12,lanes=s0+pf,comb=aaL" + LX,
          "l2x8": "sv:R=8,lanes=s0+pfx,comb=aaL", "l2s8": "sv:R=8,lanes=s0+s0,comb=avg"}


def svjob(name, a, panel, role="dev", n=48, N=256, exp="s0", P=256):
    return job(name, "huginn", "1:1+", panel, role, n, f"a={a}", exp, 8 if P == 256 else 2,
               N=N, extra=HPROF if ("lxe" in a or "secx" in a) else "", mp="last", P=P)


def waveS0():
    """Stage 0: matched controls + V5 lane reproduction, V6 dev (48 docs per panel), N=256"""
    J = []
    for m in ["huginn", "ouro14t", "ouro26t", "dory"]:
        for tag, sched, mp, depth, arms, extra in s0_specs(m):
            for p in ("nat", "sol"):
                na = arms.count("=")
                bd = max(4, BD[fam(m)] * (2 if na <= 2 else 1))
                J.append(job(f"s0_{m}_{tag}_{p}", m, sched, p, "dev", 48, arms, "s0", bd, extra=extra, mp=mp, depth=depth))
    for nm, a in HUG_V5.items():
        for p in ("nat", "sol"):
            J.append(svjob(f"s0_huginn_{nm}_{p}", a, p))
    return J


def waveH2():
    """H2 lane refinement screen, V6 dev (48 x nat/sol): combination rules, lane sets, lane lifetime, K/V response repair,
    oracle combination (diagnostic), at R = 8 and 10"""
    J = []
    for R in (8, 10):
        b = f"sv:R={R},lanes=s0+pf"
        A = {f"avg{R}": f"{b},comb=avg", f"aaR2_{R}": f"{b},comb=aaR,lam=1e-2", f"aaR1_{R}": f"{b},comb=aaR,lam=1e-1",
             f"aaC{R}": f"{b},comb=aaC,lam=1e-3,clip=0.5", f"aaH{R}": f"{b},comb=aaH,lam=1e-3", f"best{R}": f"{b},comb=best",
             f"orc{R}": f"{b},comb=orc",
             f"l3f{R}": f"sv:R={R},lanes=s0+pf+pf2,comb=aaL", f"l3m{R}": f"sv:R={R},lanes=s0+pf+pfb,comb=aaL",
             f"lm{R}": f"sv:R={R},lanes=s0+mix,comb=aaL",
             f"life1_{R}": f"{b},comb=aaL,life=1", f"life2_{R}": f"{b},comb=aaL,life=2", f"life4_{R}": f"{b},comb=aaL,life=4",
             f"sec{R}": f"{b},comb=aaL,kvr=sec", f"secx{R}": f"{b},comb=aaL,kvr=secx" + LX}
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(svjob(f"h2_huginn_{nm}_{p}", a, p, exp="h2"))
    return J


def waveH3():
    """H3 K/V mechanism (dev 16 docs, N=128): per-layer committed K/V error vs the exact conditional same-map target, 2x2
    hidden/cache intervention, K-only / V-only / per-layer exact swaps, serial vs lane vs lxe vs lane+lxe vs secant repair"""
    J = []
    for R in (8, 12):
        ser = f"sv:R={R}"
        lan = f"sv:R={R},lanes=s0+pf,comb=aaL"
        A = {f"ser{R}": f"{ser}@km", f"serlx{R}": f"{ser}{LX}@km", f"lan{R}": f"{lan}@km", f"lanlx{R}": f"{lan}{LX}@km",
             f"lansec{R}": f"{lan},kvr=sec@km", f"lansecx{R}": f"{lan},kvr=secx{LX}@km",
             f"serhx{R}": f"{ser}@hx", f"serkx{R}": f"{ser}@kx=KV", f"serK{R}": f"{ser}@kx=K", f"serV{R}": f"{ser}@kx=V",
             f"serhk{R}": f"{ser}@hx@kx=KV", f"lanhx{R}": f"{lan}@hx", f"lankx{R}": f"{lan}@kx=KV"}
        if R == 8:
            A.update({f"serkl{l}_{R}": f"{ser}@kx=KV:{l}-{l}" for l in range(4)})
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(svjob(f"h3_huginn_{nm}_{p}", a, p, n=16, N=128, exp="h3"))
    return J


def waveH1():
    """H1 lane geometry dumps (fit 16 docs, N=128): six starts run as independent lanes (s0, pf, pf2, pfb, s0b, mix), committed
    by their aaL combination, with the same-map sequential reference (@km): offline pair/subset analysis, oracle weights"""
    J = []
    a6 = "lanes=s0+pf+pf2+pfb+s0b+mix,comb=aaL,dump=1"
    for R in (8, 12):
        for p in ("nat", "sol"):
            J.append(svjob(f"h1_huginn_d6_{R}_{p}", f"sv:R={R},{a6}@km", p, role="fit", n=16, N=128, exp="h1"))
    J.append(svjob("h1_huginn_d6_8_long", f"sv:R=8,{a6}@km", "nat", role="long", n=8, N=128, exp="h1", P=2048))
    return J


def rjob(name, m, panel, extra, role="fit", n=16, N=128, bd=2, exp="o1"):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} $LF_PY_KVP scripts/lf_v6_recover.py --model {m} --panel {panel} "
            f"--role {role} --n_docs {n} --N {N} --every 8 --bd {bd} --exp {exp} --tag {name} "
            f"--dirs act,actS,inp,inpS,rnd,tan,rad,orth,dom --eps 0.05,0.2 {extra}".rstrip()}


def waveO1():
    """O1 direction-selective recovery under exact vs approximate history (FP32, fit 16 docs, every 8th token), Ouro 1.4B/2.6B.
    The deployed arm is the 2-round D4 executor 'c' (its displacement p3 - h3 = h1 - h3 is direction 'inp' at depth 3)."""
    J = []
    c2 = "c2=d4:c:none:none"
    C = {"fx": f"--map full --hist exact --arm_sched 1:1+ --arm {c2}",
         "px": f"--map 0_1_3_3 --hist exact --arm_sched 1:1+ --arm {c2}",
         "pa": f"--map 0_1_3_3 --hist apx --arm_sched 1:1+ --arm {c2}",
         "paV": f"--map 0_1_3_3 --hist apx --arm_sched 1:1+ --arm '{c2}@kx=V'",
         "paK": f"--map 0_1_3_3 --hist apx --arm_sched 1:1+ --arm '{c2}@kx=K'",
         "paKV": f"--map 0_1_3_3 --hist apx --arm_sched 1:1+ --arm '{c2}@kx=KV'",
         "pnh": f"--map 0_1_3_3 --hist exact --arm_sched 1:1+ --arm {c2} --inter nohist",
         # V2 ret bridge: 3-round 1:1/3:2 jac vs ret, own history, full and P3
         "b3jF": "--map full --hist apx --arm_sched 1:1/3:2 --arm jac=jac",
         "b3rF": "--map full --hist apx --arm_sched 1:1/3:2 --arm ret=ret",
         "b3jP": "--map 0_1_3_3 --hist apx --arm_sched 1:1/3:2 --arm jac=jac",
         "b3rP": "--map 0_1_3_3 --hist apx --arm_sched 1:1/3:2 --arm ret=ret"}
    for m in ("ouro14t", "ouro26t"):
        for p in ("nat", "sol"):
            for c, ex in C.items():
                J.append(rjob(f"o1_{m}_{c}_{p}", m, p, ex + " --dtype fp32"))
    return J


def waveO3():
    """O3 approximate-KV causality for the 2-round executor (BF16 own history, dev 16 docs, N=128): exact conditional bank
    K / V / both, per layer group, hidden oracle, P3 and full maps; 3-round jac for reference"""
    J = []
    for m in ("ouro14t", "ouro26t"):
        L = OL[m]
        q = L // 4
        A = {"c": "d4:c:none:none", "chx": "d4:c:none:none@hx", "ckx": "d4:c:none:none@kx=KV",
             "cK": "d4:c:none:none@kx=K", "cV": "d4:c:none:none@kx=V", "chk": "d4:c:none:none@hx@kx=KV",
             "ckm": "d4:c:none:none@km"}
        for g in range(4):
            A[f"cg{g}"] = f"d4:c:none:none@kx=KV:{g * q}-{(g + 1) * q - 1}"
            A[f"cVg{g}"] = f"d4:c:none:none@kx=V:{g * q}-{(g + 1) * q - 1}"
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(job(f"o3_{m}_{nm}_{p}", m, "1:1+", p, "dev", 16, f"a={a}", "o3", 16, N=128, mp="0_1_3_3"))
        for nm, a in {"fc": "d4:c:none:none", "fchx": "d4:c:none:none@hx", "fckx": "d4:c:none:none@kx=KV", "fckm": "d4:c:none:none@km"}.items():
            for p in ("nat", "sol"):
                J.append(job(f"o3_{m}_{nm}_{p}", m, "1:1+", p, "dev", 16, f"a={a}", "o3", 16, N=128, mp="full"))
        for nm, a in {"j3": "jac@km", "j3kx": "jac@kx=KV", "j3hx": "jac@hx"}.items():
            for p in ("nat", "sol"):
                J.append(job(f"o3_{m}_{nm}_{p}", m, "1:1/3:2", p, "dev", 16, f"a={a}", "o3", 16, N=128, mp="0_1_3_3"))
    return J


def waveO2s():
    """O1/O2 bridge in the ACTUAL metric (own BF16 history, dev 16 docs, N=128): 2-round executor whose R2 lane inputs are
    moved from the deployed 'c' input h1 toward the exact same-history states x_2, x_3 (diagnostic oracle): along the deployed
    direction (or), same norm random (on), same norm along the trajectory tangent (ot), and c plus random error (oc)"""
    J = []
    P = ["or1", "or0.75", "or0.5", "or0.25", "or0.1", "or0", "on0.5", "on0.25", "on0.1", "ot0.5", "ot0.25", "oc0.25", "oc0.5"]
    for m in ("ouro14t", "ouro26t"):
        for pr in P:
            for p in ("nat", "sol"):
                J.append(job(f"o2s_{m}_{pr}_{p}", m, "1:1+", p, "dev", 16, f"a=d4:{pr}:none:none", "o2s", 16, N=128, mp="0_1_3_3"))
    return J


def waveH2b():
    """H2b start-point mixing (single lane = serial cost): start mw*s0 + (1-mw)*pf, with/without lxe, around the frontier;
    plus two-lane s0+mix and mix with secant K/V (dev 48 x nat/sol)"""
    J = []
    for R in (6, 7, 8, 9, 10, 12):
        A = {f"mx{R}": f"sv:R={R},st=mix", f"mxl{R}": f"sv:R={R},st=mix{LX}", f"mx4l{R}": f"sv:R={R},st=mix,mw=0.4{LX}",
             f"mx3l{R}": f"sv:R={R},st=mix,mw=0.3{LX}"}
        if R in (8, 10):
            A.update({f"mx4{R}": f"sv:R={R},st=mix,mw=0.4", f"mx6{R}": f"sv:R={R},st=mix,mw=0.6",
                      f"l2mxl{R}": f"sv:R={R},lanes=s0+pf+mix,comb=aaL{LX}", f"l2secxl{R}": f"sv:R={R},lanes=s0+pf,comb=aaL,kvr=secx{LX}"})
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(svjob(f"h2b_huginn_{nm}_{p}", a, p, exp="h2"))
    return J


def waveG1():
    """training-gate teacher data (fit role only, 96 docs x nat/sol, N=256): the probe-augmented 2-round executor 'cd'
    (= 'c' + R1 probes F1(h0), F3(h0)) under its own history, with the same-history sequential reference (dumped)"""
    return [job(f"g_cd_{m}_{p}", m, "1:1+", p, "fit", 96, "a=d4:cd:none:none", "gate", 16, mp="0_1_3_3")
            for m in ("ouro14t", "ouro26t") for p in ("nat", "sol")]


GATE_VARIANTS = {"dir": "--loss dir --r 256 --depth 2", "mse": "--loss mse --r 256 --depth 2", "lin": "--loss dir --r 256 --depth 0"}


def waveT1():
    """training gate, round 1 (findings/lf_v6_training_gate.md): fit the Ouro two-round predictor on the G1 teacher dumps
    (fit role, nat+sol pooled; dir loss x3 seeds, mse control, depth-0 linear control), then evaluate each checkpoint
    with the deployable 'nn' executor on dev 48 x nat/sol (N256, same docs as Stage 0), next to c and cd"""
    J = []
    for m in ("ouro14t", "ouro26t"):
        for p in ("nat", "sol"):
            J.append(job(f"e_c_{m}_{p}", m, "1:1+", p, "dev", 48, "a=d4:c:none:none", "gate", 16, mp="0_1_3_3"))
        runs = [("dir", s) for s in (0, 1, 2)] + [("mse", 0), ("lin", 0)]
        for v, sd in runs:
            ck = f"$LF_RAW/lf_v6/gate/ckpt/{m}_{v}_s{sd}.pt"
            t = f"t_{m}_{v}_s{sd}"
            J.append({"name": t, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} $LF_PY_KVP scripts/lf_v6_train_pred.py --model {m} "
                      f"--data '$LF_RAW/lf_v6/gate/{m}/*_fit/g_cd_{m}_*' --out {ck} {GATE_VARIANTS[v]} --seed {sd}"})
            for p in ("nat", "sol"):
                e = job(f"e_nn_{m}_{v}_s{sd}_{p}", m, "1:1+", p, "dev", 48, "a=d4:nn:none:none", "gate", 16, mp="0_1_3_3",
                        extra=f"--net {ck}")
                e["after"] = [t]
                J.append(e)
    return J


def waveH2c():
    """H2c warm-start mixing frontier (one arm per job: Rig6.run_arm executes arms[0] only; pairing is by document, all
    jobs use the same docs and rows): serial+lxe (single sv lane from s0 = serial) vs the mixed start mw*s0 + (1-mw)*pf
    (+lxe), mw 0.5 / 0.4, at R = 6..16; dev 48 x nat/sol, plus the long panel (24 composite docs, P = 2048) at R 6/8/10/12"""
    J = []
    for R in (6, 7, 8, 9, 10, 11, 12, 13, 14, 16):
        A = {"ser": f"sv:R={R}{LX}", "mix": f"sv:R={R},st=mix{LX}", "mix4": f"sv:R={R},st=mix,mw=0.4{LX}"}
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(svjob(f"h2c_huginn_{nm}{R}_{p}", a, p, exp="h2c"))
            if R in (6, 8, 10, 12) and nm != "mix4":
                J.append(svjob(f"h2c_huginn_{nm}{R}_long", a, "nat", role="long", n=24, N=256, exp="h2c", P=2048))
    return J


def waveT1t():
    """training jobs of waveT1 only (small memory; run at a higher free-memory threshold than the rollouts)"""
    return [j for j in waveT1() if j["name"].startswith("t_")]


def waveT1e():
    """evaluation jobs of waveT1 (launched after waveT1t has finished; checkpoints must exist)"""
    J = [j for j in waveT1() if j["name"].startswith("e_")]
    for j in J:
        j.pop("after", None)
    return J


def waveGD():
    """gate diagnosis (dev 16 docs, N128): teacher-style dumps of c ('cd') and of the learned net under its own history
    ('nnd', dir seed 0) for both models on nat/sol"""
    J = []
    for m in ("ouro14t", "ouro26t"):
        for p in ("nat", "sol"):
            J.append(job(f"gd_cd_{m}_{p}", m, "1:1+", p, "dev", 16, "a=d4:cd:none:none", "gdiag", 16, N=128, mp="0_1_3_3"))
            J.append(job(f"gd_nnd_{m}_{p}", m, "1:1+", p, "dev", 16, "a=d4:nnd:none:none", "gdiag", 16, N=128, mp="0_1_3_3",
                         extra=f"--net $LF_RAW/lf_v6/gate/ckpt/{m}_dir_s0.pt"))
    return J


def waveH2d():
    """H2d: mixing weight vs R (the mw=0.5 mix loses its gain at R>=12 on dev H2c): mw 0.6/0.7/0.8 (mw=1 is serial),
    one arm per job, same dev 48 docs x nat/sol as H2c so pairs with h2c_huginn_ser{R} are by document"""
    J = []
    for R in (8, 10, 11, 12, 13, 14, 16):
        for w in ("0.6", "0.7", "0.8"):
            for p in ("nat", "sol"):
                J.append(svjob(f"h2d_huginn_mw{w[2]}_{R}_{p}", f"sv:R={R},st=mix,mw={w}{LX}", p, exp="h2c"))
    return J


def waveO4():
    """O4 Ouro: which loop to skip (3 rounds) / which two to keep (2 rounds); path013 and path03 are in S0.
    map: every executed loop owns its slot, a skipped loop points at the next executed one (as path013 -> 0_1_3_3)"""
    J = []
    P = {"path023": ("path:0,2,3", "0_2_2_3"), "path012": ("path:0,1,2", "0_1_2_2"), "path123": ("path:1,2,3", "1_1_2_3"),
         "path02": ("path:0,2", "0_2_2_2"), "path01": ("path:0,1", "0_1_1_1"), "path13": ("path:1,3", "1_1_3_3")}
    for m in ("ouro14t", "ouro26t"):
        for tag, (sched, mp) in P.items():
            for p in ("nat", "sol"):
                J.append(job(f"o4_{m}_{tag}_{p}", m, sched, p, "dev", 48, "jac=jac", "s0", 16, mp=mp))
    return J


def waveH4():
    """H4: lxe gain on the mixed start (lx_uni coefficients x gK (K), x gV (V)); exact-KV oracles showed lxe recovers
    only ~1/3 of the exact-KV gain and V carries ~70-76% of it. One arm per job; pairs with h2c_huginn_mix{R}"""
    J = []
    for R in (6, 8, 10, 12):
        for gk, gv in (("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("1", "1.5"), ("1", "2"), ("1.5", "1")):
            for p in ("nat", "sol"):
                j = svjob(f"h4_huginn_mix{R}_g{gk}_{gv}_{p}", f"sv:R={R},st=mix{LX}", p, exp="h2c")
                j["cmd"] += f" --lx_gain {gk},{gv}"
                J.append(j)
    return J


def mw_of(R):
    """frozen mixing-weight schedule (dev H2c/H2d, nat-led; configs/lf_v6/freeze.json): mw 0.5 up to R=11, 0.6 at R=12-13,
    0.8 from R=14 (the mix gain is gone there; mw 0.8 is the closest-to-serial safe point)"""
    return "0.5" if R <= 11 else ("0.6" if R <= 13 else "0.8")


def waveTest():
    """fresh held-out test (role test, 96 docs x nat/sol, N=256), frozen finalists + strongest baselines (configs/lf_v6/freeze.json).
    Huginn: serial+lxe vs frozen mix schedule at R 6/8/10/12/14 (one sv arm per job, paired by document), V5 l2qx8,
    V6 l2mxl8, seq/fullt references. Ouro 14t/26t: fullt, seq (P3), path013, path023, path03, V2 s13_12 (jac/ret/h2).
    Dory: seq, fullt, r2, r3."""
    J = []
    for R in (6, 8, 10, 12, 14):
        A = {f"ser{R}": f"sv:R={R}{LX}", f"mixw{R}": f"sv:R={R},st=mix,mw={mw_of(R)}{LX}"}
        for nm, a in A.items():
            for p in ("nat", "sol"):
                J.append(svjob(f"t_huginn_{nm}_{p}", a, p, role="test", n=96, exp="test"))
    for nm, a in (("l2qx8", HUG_V5["l2qx8"]), ("l2mxl8", f"sv:R=8,lanes=s0+pf+mix,comb=aaL{LX}")):
        for p in ("nat", "sol"):
            J.append(svjob(f"t_huginn_{nm}_{p}", a, p, role="test", n=96, exp="test"))
    keep = {"huginn": ("seq", "fullt"), "ouro14t": ("seq", "fullt", "path013", "path03", "s13_12"),
            "ouro26t": ("seq", "fullt", "path013", "path03", "s13_12"), "dory": ("seq", "fullt", "r2", "r3")}
    for m in ("huginn", "ouro14t", "ouro26t", "dory"):
        for tag, sched, mp, depth, arms, extra in s0_specs(m):
            if tag not in keep[m]:
                continue
            for p in ("nat", "sol"):
                na = arms.count("=")
                bd = max(4, BD[fam(m)] * (2 if na <= 2 else 1))
                J.append(job(f"t_{m}_{tag}_{p}", m, sched, p, "test", 96, arms, "test", bd, extra=extra, mp=mp, depth=depth))
        if m.startswith("ouro"):
            for p in ("nat", "sol"):
                J.append(job(f"t_{m}_path023_{p}", m, "path:0,2,3", p, "test", 96, "jac=jac", "test", 16, mp="0_2_2_3"))
    return J


if __name__ == "__main__":
    w = sys.argv[1]
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v6/jobs", exist_ok=True)
    with open(f"{ROOT}/configs/lf_v6/jobs/{w}.jobs", "w") as f:
        for j in J:
            f.write(json.dumps(j) + "\n")
    print(w, len(J), "jobs")
