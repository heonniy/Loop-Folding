"""lf_v2 job-file generator (configs/lf_v2/jobs/<wave>.jobs for scripts/c1f_queue.py). python scripts/lf_v2_jobs.py waveA"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
MODELS = ["huginn", "ouro26t", "ouro14t", "dory"]
SCHED = {"huginn": {"w8k3": "8:3+", "w8k2": "8:2+", "w8k1": "8:1+", "w4k2": "4:2+", "w16k4": "16:4+", "w8k2s4": "8:2:4+"},
         "ouro": {"s13_12": "1:1/3:2", "s13_11": "1:1/3:1", "w4k2": "4:2", "s121_111": "1:1/2:1/1:1", "s112_111": "1:1/1:1/2:1", "w2k1": "2:1/2:1"},
         "dory": {"w4k2": "4:2", "w4k1": "4:1", "w2k1": "2:1/2:1", "s13_11": "1:1/3:1"}}
WARM = {"w8k2s4"}
DGRP = {"huginn": ["0-7", "8-15", "16-23", "24-31"], "ouro": ["0", "1", "2", "3"], "dory": ["0", "1", "2", "3"]}
LGRP = {"huginn": ["0", "1", "2", "3"], "ouro14t": ["0-7", "8-15", "16-23"], "ouro26t": ["0-15", "16-31", "32-47"], "dory": ["0-13", "14-26", "27-39"]}


def fam(m):
    return "ouro" if m.startswith("ouro") else m


def job(name, m, sn, panel, role, n, arms, exp, bd, N=256, extra="", script="lf_v2_kv.py"):
    s = SCHED[fam(m)].get(sn, sn)
    w = "--warm 1 " if sn in WARM else ""
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/{script} --model {m} --panel {panel} --role {role} --n_docs {n} "
            f"--N {N} --sched '{s}' {w}--bd {bd} --arms '{arms}' --exp {exp} --tag {name} {extra}"}


def waveA():
    """headroom + causal K/V, bank, layer sensitivity + analytic prior candidates (dev), and fit / heldout moments"""
    J = []
    for m in MODELS:
        f = fam(m)
        # moments first (the fits depend on them)
        for sn in SCHED[f]:
            for role, n in (("fit", 96), ("dev", 48)):
                for p in ("nat", "sol"):
                    ao = f"--ao $LF_RAW/lf_v2/mom/{m}_{sn}_{p}_{role}_ao.pt" if f != "dory" and sn in ("s13_12", "s13_11", "w4k2", "w8k3", "w8k2", "w8k1") and role == "fit" else ""
                    J.append(job(f"mA_{m}_{sn}_{p}_{role}", m, sn, p, role, n if not ao else 48, "stale=none|stale", "mom", 12 if f == "huginn" or ao else 24,
                                 N=192, extra=f"--moments $LF_RAW/lf_v2/mom/{m}_{sn}_{p}_{role}.pt --decomp 1 {ao}"))
    for m in MODELS:
        f = fam(m)
        for sn in SCHED[f]:
            base = ["stale=none|stale", "nat=none|nat.P", "natC=none|nat", "natK=none|nat.K.P", "natV=none|nat.V.P", "ref=none|ref", "nin=none|nin"]
            base += [f"d{g}=none|nat.d{g}" for g in DGRP[f]] + [f"l{g}=none|nat.l{g}" for g in LGRP.get(m, LGRP.get(f))]
            if f != "dory":
                base += ["post=none|stale.P"] if f == "huginn" else []
            base += ["sec=none|sec", "sec2=none|sec2", "sel=none|sel", "L0x=none|l0"]
            if f != "huginn":
                base += ["f2l=none|share:0_1_3_3", "fl=none|share:0_3_3_3"]
            for p in ("nat", "sol"):
                J.append(job(f"hA_{m}_{sn}_{p}", m, sn, p, "dev", 48, ";".join(base), "headroom", 3 if f == "huginn" else 6, extra="--kvonly 1"))
    return J


def waveA2():
    """Huginn part of waveA's headroom runs (first attempt failed on a duplicate arm name)"""
    return [j for j in waveA() if j["name"].startswith("hA_huginn")]


# ------------------------------------------------------------------------------------------------- Phase 2
def kvec(v, W=8):
    return "/".join(f"{W}:{k}" for k in v)


SEQ4 = "/".join(["1:1"] * 4)
P2S = {"huginn": {**{"k" + v: kvec(v) for v in ("1133", "3311", "1313", "3131", "1331", "3113", "1155", "5511", "2244", "4422", "1333", "3133", "3313", "3331",
                                                "1113", "3111", "1131", "1311")},
                  "w8k3": "8:3+", "w8k2": "8:2+", "w8k1": "8:1+", "w8k4": "8:4+", "w4k1": "4:1+", "w4k2": "4:2+", "w4k3": "4:3+", "w16k2": "16:2+", "w16k3": "16:3+", "w16k4": "16:4+",
                  "w16k6": "16:6+", "w32k6": "32:6", "w32k8": "32:8",
                  "rec4": f"8:1/{SEQ4}/8:1/{SEQ4}/8:1", "rec4b": f"8:2/{SEQ4}/8:2/{SEQ4}/8:2", "prot4": f"{SEQ4}/4:1/8:1/8:1/4:1/{SEQ4}"},
       "d4": {"s13_12": "1:1/3:2", "s31_21": "3:2/1:1", "s112_111": "1:1/1:1/2:1", "s121_111": "1:1/2:1/1:1", "s211_111": "2:1/1:1/1:1", "w4k3": "4:3",
              "w2k1": "2:1/2:1", "s13_11": "1:1/3:1", "s31_11": "3:1/1:1", "w4k2": "4:2", "w4k1": "4:1"},
       "d4w": {"o4122": "4:1:2/2:1", "o4222": "4:2:2/2:1", "o3122": "3:1:2/2:1", "o4113": "4:1:1/3:2", "o4111": "4:1:1/3:1:1/2:1"}}


def p2sched(m):
    return [(n, s, 0) for n, s in P2S["huginn"].items()] if m == "huginn" else [(n, s, 0) for n, s in P2S["d4"].items()] + [(n, s, 1) for n, s in P2S["d4w"].items()]


def cmd(name, m, script, rest):
    return {"name": name, "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/{script} --model {m} {rest} --tag {name}"}


def xsched(m):
    """schedules with own KV / hidden fits (prefix x_: Jacobi trajectories; xr_: frozen prior trajectories, Ouro)"""
    if m == "huginn":
        return [(n, P2S["huginn"][n], 0) for n in ("w8k3", "w8k2", "w8k1", "w4k2", "w16k4", "w16k2", "w32k6", "k1133", "k3311", "k2244", "rec4")] + [("w8k2s4", "8:2:4+", 1)]
    return [(n, s, 0) for n, s in P2S["d4"].items()] + [("o4222", "4:2:2/2:1", 1), ("o4122", "4:1:2/2:1", 1)]


def waveX():
    """moments with the projected unseen-input feature for every schedule and driver corrector"""
    J = []
    for m in MODELS:
        for sn, s, w in xsched(m):
            for pre, c in (("x_", "jac"),) + ((("xr_", "ret"),) if m.startswith("ouro") else ()):
                for role, n in (("fit", 96), ("dev", 48)):
                    for p in ("nat", "sol"):
                        J.append(cmd(f"m{pre}{m}_{sn}_{p}_{role}", m, "lf_v2_kv.py", f"--panel {p} --role {role} --n_docs {n} --N 192 --sched '{s}' --warm {w} --bd {12 if m == 'huginn' else 24} "
                                     f"--arms 's=none|stale|{c}' --xfeats 1 --moments $LF_RAW/lf_v2/mom/{pre}{m}_{sn}_{p}_{role}.pt --exp mom"))
    return J


def waveB():
    """closed-loop dev of the commit-time candidates: round / cross-loop / projected-input KV mixes, hidden and joint corrections"""
    J = []
    for m in MODELS:
        rn = ".rn" if m == "dory" else ""
        rt = "" if m == "dory" else ".ret"
        last = "24-31" if m == "huginn" else "3"
        for sn, s, w in xsched(m):
            a = ["stale=none|stale", "nat=none|nat.P", "L0x=none|l0"]
            a += [f"k_{k}=none|mix:{k}{rn}" for k in ("mu_only", "round_layer", "cross_layer", "full_layer", "xp_layer", "xcross_layer", "xfull_layer", "xfull_layer_mu", "xfull_head", "xfull_chan_mu")]
            a += [f"k_half=none|mix:xfull_layer.g0.5{rn}", f"k_last=none|mix:xfull_layer.d{last}{rn}", f"k_rnd=none|rnd:xcross_layer{rn}"]
            a += [f"h_l=hm:all_layer{rt}|stale", f"h_lm=hm:all_layer_mu{rt}|stale", f"j_l=hm:all_layer{rt}|mix:xfull_layer{rn}", f"j_lm=hm:all_layer_mu{rt}|mix:xfull_layer_mu{rn}", "hnat=hnat|stale.P"]
            pf = f"$LF_RAW/lf_v2/profx/{m}_{sn}.pt"
            if m.startswith("ouro"):
                a += ["pr=none|stale|ret", "pr_n=none|nat.P|ret", "pr_L0x=none|l0|ret", "pr_k=none|mix:xfull_layer_r|ret", "pr_h=hm:all_layer_r.ret|stale|ret", "pr_j=hm:all_layer_r.ret|mix:xfull_layer_r|ret",
                      "pr_jm=hm:all_layer_mu_r.ret|mix:xfull_layer_mu_r|ret"]
                pf += f",$LF_RAW/lf_v2/profxr/{m}_{sn}.pt"
            for p in ("nat", "sol"):
                J.append(cmd(f"cB_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs {32 if m == 'huginn' else 48} --N {192 if m == 'huginn' else 256} --sched '{s}' --warm {w} --bd {3 if m == 'huginn' else 5} "
                             f"--arms '{';'.join(a)}' --profile {pf} --exp closedB"))
    return J


def p2extra(m):
    """Phase 2 schedules that waveX did not cover"""
    have = {x[0] for x in xsched(m)}
    return [x for x in p2sched(m) if x[0] not in have]


def momjobs(pre, m, scheds, arm, prof=""):
    return [cmd(f"m{pre}{m}_{sn}_{p}_{role}", m, "lf_v2_kv.py", f"--panel {p} --role {role} --n_docs {n} --N 192 --sched '{s}' --warm {w} --bd {12 if m == 'huginn' else 24} --arms '{arm}' "
                f"--xfeats 1 {prof.format(m=m, sn=sn)} --moments $LF_RAW/lf_v2/mom/{pre}{m}_{sn}_{p}_{role}.pt --exp mom")
            for sn, s, w in scheds for role, n in (("fit", 96), ("dev", 48)) for p in ("nat", "sol")]


def waveX2():
    return [j for m in MODELS for j in momjobs("x_", m, p2extra(m), "s=none|stale")]


def waveY():
    """second iteration: moments on the OWN trajectories of the first-iteration policy (Huginn: projected KV; D4: hidden commit)"""
    J = []
    for m in MODELS:
        arm = {"huginn": "s=none|mix:xp_layer", "dory": "s=hm:all_layer|stale"}.get(m, "s=hm:all_layer.ret|stale")
        J += momjobs("xh_", m, xsched(m), arm, "--profile $LF_RAW/lf_v2/profx/{m}_{sn}.pt")
    return J


def waveB2():
    """closed-loop dev, second iteration + ablations"""
    J = []
    for m in MODELS:
        rn, rt = (".rn", "") if m == "dory" else ("", ".ret")
        for sn, s, w in xsched(m):
            pf = f"$LF_RAW/lf_v2/profx/{m}_{sn}.pt,$LF_RAW/lf_v2/profx2/{m}_{sn}.pt"
            if m == "huginn":
                pf += f",$LF_RAW/lf_v2/profx/uni_{m}.pt"
                a = ["stale=none|stale", "nat=none|nat.P", "ref=none|ref", "k1=none|mix:xp_layer", "k2=none|mix:xp_layer_2", "kc2=none|mix:xcross_layer_2", "kf2=none|mix:xfull_layer_2", "kh2=none|mix:xfull_head_2",
                     "one=none|mix:xp_one", "one_l0=none|mix:xp_one.l0", "one_l01=none|mix:xp_one.l0-1", "uni=none|mix:xp_uni", f"loo=none|mix:xp_loo_{sn}", "k1K=none|mix:xp_layer.K", "k1V=none|mix:xp_layer.V",
                     "k1g12=none|mix:xp_layer.g1.2", "k1_d0=none|mix:xp_layer.d0-7", "k1_d3=none|mix:xp_layer.d24-31", "hs=hm:all_layer_2.ret.g0.3|mix:xp_layer"]
            else:
                a = ["stale=none|stale", "nat=none|nat.P", f"h1=hm:all_layer{rt}|stale", f"h2=hm:all_layer_2{rt}|stale", f"hm2=hm:all_layer_mu_2{rt}|stale", f"hc2=hm:all_chan_2{rt}|stale", f"hy2=hm:ysec_layer_2{rt}|stale",
                     f"h2n=hm:all_layer_2{rt}|nat.P", f"h2r=hm:all_layer_2{rt}|ref", f"h2k=hm:all_layer_2{rt}|mix:xfull_layer_2{rn}", f"h2k5=hm:all_layer_2{rt}|mix:xfull_layer_2.g0.5{rn}", f"h2kl=hm:all_layer_2{rt}|mix:xfull_layer_2.d3{rn}",
                     f"h2x=hm:all_layer_2{rt}|mix:xp_layer_2{rn}", f"h2L=hm:all_layer_2{rt}|l0", "T=none|stale|T", "Tn=none|nat.P|T"]
                a += ([f"h2g8=hm:all_layer_2{rt}.g0.8|stale", "h2nr=hm:all_layer_2|stale", "pr=none|stale|ret"] if m != "dory" else ["h2g5=hm:all_layer_2.g0.5|stale"])
            for p in ("nat", "sol"):
                J.append(cmd(f"cB2_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs {32 if m == 'huginn' else 48} --N {192 if m == 'huginn' else 256} --sched '{s}' --warm {w} --bd {4 if m == 'huginn' else 6} "
                             f"--arms '{';'.join(a)}' --profile {pf} --exp closedB2"))
    return J


def waveC():
    """SR-01..06: actual repeated trajectories (inherited / new / history decomposition) over regional and recovery schedules"""
    J = []
    for m in MODELS:
        for sn, s, w in p2sched(m):
            for p in ("nat", "sol"):
                best = {"huginn": "none|mix:xp_layer", "dory": "hm:all_layer|stale"}.get(m, "hm:all_layer.ret|stale")
                arms = f"j=none|stale;jn=none|nat.P;b={best};r=none|stale|ret;T=none|stale|T;Tn=none|nat.P|T"
                J.append(cmd(f"tC_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs 32 --N 192 --sched '{s}' --warm {w} --bd {6 if m == 'huginn' else 12} "
                             f"--arms '{arms}' --profile $LF_RAW/lf_v2/profx/{m}_{sn}.pt --traj 1 --exp traj"))
    return J


def waveD():
    """SR-07 real error directions and CW-08 K x S forks from the actual inherited anchors (FP32)"""
    J = []
    for m in MODELS:
        hg = m == "huginn"
        for sn, s in ({"w8k1": "8:1+", "w8k2": "8:2+"} if hg else {"s13_12": "1:1/3:2", "w2k1": "2:1/2:1", "s121_111": "1:1/2:1/1:1"}).items():
            for p in ("nat", "sol"):
                dt = "bf16" if m == "dory" else "fp32"
                J.append(cmd(f"dD_{m}_{sn}_{p}", m, "lf_v2_probe.py", f"--mode dir --panel {p} --role dev --n_docs {16 if hg else 24} --N {64 if hg else 128} --bd {2 if hg else 6} --every 6 "
                             f"--sched '{s}' --arms 'j=none|stale;r=none|stale|ret' --hist native --dtype {dt} --exp dir"))
        for sn, s, W, K in ([("w8k2", "8:2+", 8, 4), ("w8k3", "8:3+", 8, 4), ("w16k4", "16:4+", 16, 6)] if hg else
                            [("s13_12", "1:1/3:2", 4, 4), ("w2k1", "2:1/2:1", 4, 4), ("s121_111", "1:1/2:1/1:1", 4, 4)]):
            for p in ("nat", "sol"):
                dt = "bf16" if m == "dory" else "fp32"
                J.append(cmd(f"fD_{m}_{sn}_{p}", m, "lf_v2_probe.py", f"--mode fork --panel {p} --role dev --n_docs {12 if hg else 24} --N {64 if hg else 128} --bd {(4 if W == 8 else 2) if hg else 8} --every 6 "
                             f"--sched '{s}' --W {W} --Kmax {K} --corr 'jac;ret' --arms 'j=none|stale' --dtype {dt} --exp fork"))
    return J


# ------------------------------------------------------------------------------------------------- Phase 3
def waveE():
    """CW-01..03 lane x round traces; CW-04/05 W / q / S / damping / round and window masks (closed loop, own cache, stale banks)"""
    J = []
    for m in MODELS:
        hg = m == "huginn"
        tr = {"w8k1": "8:1+", "w8k3": "8:3+", "w4k2": "4:2+", "w16k4": "16:4+", "w32k6": "32:6"} if hg else {"w4k3": "4:3", "w4k2": "4:2", "s13_12": "1:1/3:2", "w2k1": "2:1/2:1", "s13_11": "1:1/3:1"}
        for sn, s in tr.items():
            for p in ("nat", "sol"):
                arms = "j=none|stale;r=none|stale|ret;r2=none|stale|ret.q2;g5=none|stale|ret.g0.5;rn=none|nat.P|ret" + (";l=none|stale|lin" if hg else "")
                J.append(cmd(f"eT_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs 16 --N 128 --sched '{s}' --bd {4 if hg else 8} --arms '{arms}' --trace 4 --exp trace"))
        for sn, s, w in p2sched(m):
            segs = [x.rstrip("+").split(":") for x in s.split("/")]
            if max(int(x[0]) for x in segs) == 1 or (hg and sn not in ("k1133", "k3311", "w8k1", "w8k2", "w8k3", "w4k2", "w16k2", "w16k4", "w32k6", "w32k8")) or (not hg and sn not in ("w4k3", "w4k2", "s13_12", "s31_21", "w2k1", "s13_11", "o4122", "o4222")):
                continue
            K, Wm = max(int(x[1]) for x in segs), max(int(x[0]) for x in segs)
            nw = 32 // int(segs[0][0]) if s.endswith("+") else len(segs)
            c = ["ret.q2", "ret.q3"] + (["ret.q4", "ret.q8", "ret.g0.25"] if Wm >= 8 else []) + ["ret.g0.5", "ret.g0.75", "ret.cl0.5", "ret.b2"] + (["lin"] if hg else ["lin", "pic.ret", "s0.5.ret"])
            if K > 1:
                c += ["ret.k0", f"ret.k{K - 1}"]
            if nw > 1 and nw <= 4:
                c += [f"ret.w{i}" for i in range(nw)]
            arms = "j=none|stale;r=none|stale|ret;" + ";".join(f"{x}=none|stale|{x}" for x in c)
            for p in ("nat", "sol"):
                J.append(cmd(f"eG_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs 32 --N 192 --sched '{s}' --warm {w} --bd {3 if hg else 6} --arms '{arms}' --exp grid"))
    return J


def recsched(m):
    return [x for x in xsched(m) if x[0] in (("w8k1", "w8k2", "w8k3", "w4k2", "w16k2", "k1133") if m == "huginn" else
                                             ("s13_12", "s31_21", "s121_111", "s211_111", "w2k1", "s13_11", "s31_11", "o4122", "o4222"))]


def waveF():
    """CW-07 recovery-aware fits: responses of the terminal state / output to the commit features through the actual suffix"""
    return [cmd(f"rF_{m}_{sn}_{p}", m, "lf_v2_probe.py", f"--mode recfit --panel {p} --role fit --n_docs {24 if m == 'huginn' else 64} --N 128 --bd {8 if m == 'huginn' else 16} --every 4 --sched '{s}' --warm {w} "
                f"--arms 'j=none|stale' --out $LF_RAW/lf_v2/mom/rec_{m}_{sn}_{p}.pt --exp recfit") for m in MODELS for sn, s, w in recsched(m) for p in ("nat", "sol")]


def waveG():
    """closed-loop dev of local vs downstream-weighted commit coefficients (same basis and parameter count), with and without the KV fix"""
    J = []
    for m in MODELS:
        rt = "" if m == "dory" else ".ret"
        for sn, s, w in recsched(m):
            pf = f"$LF_RAW/lf_v2/profx/{m}_{sn}.pt,$LF_RAW/lf_v2/profrec/{m}_{sn}.pt"
            a = ["stale=none|stale", f"h1=hm:all_layer{rt}|stale"] + [f"{x}=hm:rec_{x}{rt}|stale" for x in ("local", "down", "logit")] + [f"{x}5=hm:rec_{x}{rt}.g0.5|stale" for x in ("local", "down", "logit")]
            a += [f"{x}n=hm:rec_{x}{rt}|nat.P" for x in ("local", "down", "logit")] + ["nat=none|nat.P"]
            if m == "huginn":
                a += ["k=none|mix:xp_layer"] + [f"{x}k=hm:rec_{x}{rt}|mix:xp_layer" for x in ("local", "down", "logit")]
            nw = len(s.split("/")) if not s.endswith("+") else 32 // int(s.split(":")[0])
            a += [f"h1w{i}=hm:all_layer{rt}.w{i}|stale" for i in range(nw)]
            for p in ("nat", "sol"):
                J.append(cmd(f"cG_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs {32 if m == 'huginn' else 48} --N 192 --sched '{s}' --warm {w} --bd {4 if m == 'huginn' else 6} "
                             f"--arms '{';'.join(a)}' --profile {pf} --exp recfit_cl"))
    return J


def waveH():
    """CW-08/09 observable residual-driven rounds (row-wise stop, evaluated banks kept) vs static schedules at equal mean rounds"""
    J = []
    for m in MODELS:
        hg = m == "huginn"
        kv = "mix:xp_uni" if hg else "stale"
        pf = "--profile $LF_RAW/lf_v2/profx/uni_huginn.pt" if hg else ""
        for sn, s in ({"w8k4": "8:4+", "w4k3": "4:3+"} if hg else {"a13": "1:1/3:3", "a4": "4:4", "a22": "2:2/2:2"}).items():
            nw = {"8:4+": 4, "4:3+": 8, "1:1/3:3": 2, "4:4": 1, "2:2/2:2": 2}[s]
            T = (0.03, 0.05, 0.08, 0.12, 0.2, 0.3) if hg else (0.05, 0.1, 0.15, 0.2, 0.3, 0.45)
            a = [f"t{t}=none|{kv}|jac.tol{t}" for t in T]
            if not hg and m != "dory":
                a += [f"r{t}=none|stale|ret.tol{t}" for t in T]
            if nw >= 4:  # depth-aware tolerances: loose early / tight late, and the reverse
                for nm, f in (("late", lambda i: 2.0 ** (1.5 - 3 * i / (nw - 1))), ("early", lambda i: 2.0 ** (-1.5 + 3 * i / (nw - 1)))):
                    a += [f"{nm}{t}=none|{kv}|jac.tol" + "_".join(f"{t * f(i):.4f}" for i in range(nw)) for t in (0.05, 0.08, 0.12, 0.2)]
            a = ["full=none|stale"] + a
            for p in ("nat", "sol"):
                J.append(cmd(f"aH_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs {32 if hg else 48} --N 192 --sched '{s}' --bd {4 if hg else 8} --arms '{';'.join(a)}' {pf} --ktok 1 --exp adaptive"))
    return J


# ------------------------------------------------------------------------------------------------- frozen finalists: independent test, long, timing
def finalists(ph):
    """configs/lf_v2/finalists/phase<ph>.json: {model: {"profile": [paths], "scheds": {name: [sched, warm]}, "arms": {name: spec}, "bench": [arm names]}}; {sn} is replaced"""
    return json.load(open(f"{ROOT}/configs/lf_v2/finalists/phase{ph}.json"))


def fjobs(ph, pre, role, n, N, skip, exp, scheds=None):
    J = []
    for m, F in finalists(ph).items():
        if m.startswith("_"):
            continue
        for sn, (s, w) in F["scheds"].items():
            if scheds and sn not in F[scheds]:
                continue
            arms = {k: v for k, v in F["arms"].items() if sn in F.get("only", {}).get(k, [sn])}
            pf = ",".join(x.replace("{sn}", sn) for x in F["profile"])
            bd = (3 if m == "huginn" else 6) if N <= 256 else (3 if m == "huginn" else 4 if m == "ouro26t" else 6)
            for p in (("nat",) if role.startswith("long") else ("nat", "sol")):
                J.append(cmd(f"{pre}_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role {role} --n_docs {n} --skip_docs {skip} --N {N} --sched '{s}' --warm {w} --bd {bd} "
                             f"--arms '{';'.join(k + '=' + v.replace('{sn}', sn) for k, v in arms.items())}' --profile {pf} --exp {exp}"))
    return J


def waveT1():
    return fjobs(1, "t1", "test", 64, 256, 0, "test1")


def waveL1():
    return fjobs(1, "l1", "long", 32, 1024, 0, "long1", "long")


def waveM1b():
    """Huginn part of waveM1 (first attempt failed on a missing stream synchronization)"""
    return [j for j in waveM1() if "huginn" in j["name"]]


def waveM1():
    """isolated-GPU latency (one process per GPU, nothing else running): native, baseline and frozen candidates"""
    J = []
    for m, F in finalists(1).items():
        if m.startswith("_"):
            continue
        for sn in F["bench_scheds"]:
            s, w = F["scheds"][sn]
            it = ["native=nat"]
            for k in F["bench"]:
                h, kv, *c = F["arms"][k].replace("{sn}", sn).split("|")
                it.append(f"{k}={s}|{h}|{kv}|{c[0] if c else 'jac'}" + ("|warm" if w else ""))
            J.append({"name": f"b1_{m}_{sn}", "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/lf_v2_bench.py --model {m} --items '{';'.join(it)}' --profile {','.join(x.replace('{sn}', sn) for x in F['profile'])} "
                                                    f"--Bs 1,4,16 --ctxs 512,2048 --n 100 --reps 3 --out $LF_RAW/lf_v2/bench1/{m}_{sn}.json"})
    return J


def waveS():
    """is the fitted hidden commit correction more than loop skipping? (dev; same banks)"""
    J = []
    for m in MODELS[1:]:
        rt = "" if m == "dory" else ".ret"
        for sn, s, w in xsched(m):
            pf = ",".join(f"$LF_RAW/lf_v2/{x}.pt" for x in (f"profx/{m}_{sn}", f"profx2/{m}_{sn}", f"profx/skip_{m}_{sn}"))
            a = ["stale=none|stale", f"h2=hm:all_layer_2{rt}|stale", "skip=hm:skip|stale", "skipl=hm:skip_last|stale", f"hc2=hm:all_chan_2{rt}|stale", "nat=none|nat.P", f"h2n=hm:all_layer_2{rt}|nat.P", "skipn=hm:skip|nat.P"]
            a += ["pr=none|stale|ret"] if m != "dory" else []
            for p in ("nat", "sol"):
                J.append(cmd(f"sS_{m}_{sn}_{p}", m, "lf_v2_kv.py", f"--panel {p} --role dev --n_docs 48 --N 256 --sched '{s}' --warm {w} --bd 12 --arms '{';'.join(a)}' --profile {pf} --exp skipctl"))
    return J


if __name__ == "__main__":
    w = sys.argv[1]
    J = globals()[w]()
    os.makedirs(f"{ROOT}/configs/lf_v2/jobs", exist_ok=True)
    open(f"{ROOT}/configs/lf_v2/jobs/{w}.jobs", "w").write("".join(json.dumps(j) + "\n" for j in J))
    print(w, len(J))
