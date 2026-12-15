"""csr-v1 aggregation: CSR2 (K x S surface, safe stride), CSR3 (recovery of actual commits, matched controls,
fixed-norm injections), KV (CSR3-KV interventions), CSR4 (own-cache reference PPL). Reads raw rows under
$LF_RAW/csr_v1 (never committed); writes aggregate JSON under results/csr_v1/<stage>/.

python analysis/csr_v1_report.py csr2|csr3|kv|csr4 [--models ...]
"""
import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["csr2", "csr3", "kv", "csr4"])
ap.add_argument("--models", default="huginn,ouro14t,ouro26t,dory")
ap.add_argument("--out", default="results/csr_v1")
ap.add_argument("--tags", default="c2_ctl,c2_fit,c2_drv")
ap.add_argument("--kv_tags", default="kv_main")
ap.add_argument("--r4_tags", default="r4_main")
ap.add_argument("--role", default="test")
args = ap.parse_args()
MODELS = args.models.split(",")
D = {"huginn": 32, "ouro14t": 4, "ouro26t": 4, "dory": 4}
BUD = [1e-5, 1e-4, 1e-3, 1e-2]


def rows(model, tag, role=None):
    role = role or args.role
    out = []
    for ds, pn in (("nat", "nat"), ("gsm", "sol")):
        for f in glob.glob(f"{RAW}/csr_v1/{ds}_{pn}_{role}/{model}/{tag}/rows/*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                r["panel"] = ds
                out.append(r)
    return out


def q(v, p):
    if not v:
        return None
    v = sorted(v)
    x = (len(v) - 1) * p
    lo = int(math.floor(x))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


def mean(v):
    return sum(v) / len(v) if v else None


def boot_ci(groups, stat, n=1000, seed=0):
    """doc-cluster bootstrap: groups = {doc: [values]}, stat(list of values) -> float"""
    keys = list(groups)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        vals.append(stat(smp))
    return [q(vals, .025), q(vals, .975)]


def region(model, a):
    return f"a{a}"  # exact window start: arms run on different window sets (c2 ctl vs c2 fit), so never pool over a


def dump(stage, name, obj):
    os.makedirs(f"{args.out}/{stage}", exist_ok=True)
    json.dump(obj, open(f"{args.out}/{stage}/{name}.json", "w"), indent=1)


# ================================================================================================== CSR2
def csr2():
    OUT = {}
    for m in MODELS:
        R = []
        for tg in args.tags.split(","):
            R += [r for r in rows(m, tg) if r["type"] in ("commit", "win", "native", "validate")]
        if not R:
            continue
        nat = {(r["uid"], r["pos"]): r for r in R if r["type"] == "native"}
        com = [r for r in R if r["type"] == "commit"]
        cell = defaultdict(list)
        for r in com:
            cell[(r["src"], r["a"], r["W"], r["m"], r["k"], r["S"])].append(r)
        surf = {}
        for (src, a, W, mth, k, S), rs in cell.items():
            nn = [r["nll"] - nat[(r["uid"], r["pos"])]["nll_nat"] for r in rs if (r["uid"], r["pos"]) in nat]
            surf[f"{src}|{a}|{W}|{mth}|{k}|{S}"] = {
                "n": len(rs), "kl_med": q([r["kl"] for r in rs], .5), "kl_p90": q([r["kl"] for r in rs], .9),
                "kl_mean": mean([r["kl"] for r in rs]), "agree": mean([r["agree"] for r in rs]),
                "dnll_mean": mean(nn), "dnll_pos_mean": mean([max(0.0, v) for v in nn]),
                "Eb_med": q([r["E"][0] for r in rs], .5), "Efin_med": q([r["E"][-1] for r in rs], .5),
                "kl_P_med": q([r["kl_P"] for r in rs if "kl_P" in r], .5)}
        # safe stride per (pos, src, a, W, m, k)
        by = defaultdict(dict)
        for r in com:
            by[(r["uid"], r["pos"], r["src"], r["a"], r["W"], r["m"], r["k"])][r["S"]] = r
        stride = defaultdict(lambda: defaultdict(list))
        for (u, p, src, a, W, mth, k), d in by.items():
            for tau in BUD + ["top1"]:
                feas = sorted(S for S, r in d.items() if (r["agree"] == 1 if tau == "top1" else r["kl"] <= tau))
                smax = max(feas) if feas else 0
                pref = 0
                for S in sorted(d):
                    if S in feas:
                        pref = S
                    else:
                        break
                key = f"{src}|{region(m, a)}|{W}|{mth}|{k}|{tau}"
                stride[key]["smax"].append(smax)
                stride[key]["pref"].append(pref)
                stride[key]["gtK"].append(int(smax > k))
                stride[key]["feasW"].append(int(W in feas))
                stride[key]["nonmono"].append(int(smax != pref))
        ST = {}
        for key, v in stride.items():
            ST[key] = {"n": len(v["smax"]), "smax_med": q(v["smax"], .5), "smax_mean": mean(v["smax"]),
                       "pref_mean": mean(v["pref"]), "frac_smax_gt_K": mean(v["gtK"]), "frac_W_feasible": mean(v["feasW"]),
                       "frac_nonprefix": mean(v["nonmono"])}
        # paired corrected@K vs Jacobi@K (same S) and vs Jacobi@K+1 (same S), final KL ratio (log10) and top-1
        pair = defaultdict(lambda: defaultdict(list))
        for (u, p, src, a, W, mth, k), d in by.items():
            if mth == "jac":
                continue
            for kk, lab in ((k, "sameK"), (k + 1, "Kplus1")):
                j = by.get((u, p, src, a, W, "jac", kk))
                if not j:
                    continue
                for S, r in d.items():
                    if S in j:
                        key = f"{src}|{region(m, a)}|{W}|{mth}|{k}|{lab}"
                        pair[key]["dlogkl"].append(math.log10(max(r["kl"], 1e-12)) - math.log10(max(j[S]["kl"], 1e-12)))
                        pair[key]["dagree"].append(r["agree"] - j[S]["agree"])
                        pair[key]["win"].append(int(r["kl"] < j[S]["kl"]))
                        pair[key]["dEb"].append(r["E"][0] - j[S]["E"][0])
        PR = {key: {"n": len(v["dlogkl"]), "dlog10kl_med": q(v["dlogkl"], .5), "dlog10kl_mean": mean(v["dlogkl"]),
                    "frac_better": mean(v["win"]), "dagree": mean(v["dagree"]), "dEb_med": q(v["dEb"], .5)}
              for key, v in pair.items()}
        # lane raw / post error by round (window rows)
        lane = defaultdict(lambda: defaultdict(list))
        for r in R:
            if r["type"] != "win":
                continue
            for k, (rw, po) in enumerate(zip(r["raw"], r["post"])):
                key = f"{r['src']}|{region(m, r['a'])}|{r['W']}|{r['m']}|{k + 1}"
                lane[key]["raw_max"].append(max(rw))
                lane[key]["post_max"].append(max(po))
                lane[key]["post_end"].append(po[-1])
                lane[key]["fallback"].append(r["fallback"])
        LN = {key: {"n": len(v["raw_max"]), "raw_max_med": q(v["raw_max"], .5), "post_max_med": q(v["post_max"], .5),
                    "post_end_med": q(v["post_end"], .5), "post_end_p90": q(v["post_end"], .9),
                    "fallback_rate": mean([int(x > 0) for x in v["fallback"]])} for key, v in lane.items()}
        val = [r for r in R if r["type"] == "validate"]
        VAL = {"n": len(val), "rel_err_max": max([r["rel_err"] for r in val], default=None),
               "cos_skip_true_med": q([r["cos_skip_true"] for r in val], .5),
               "ratio_skip_true_med": q([r["ratio_skip_true"] for r in val], .5),
               "gain_true_med": q([r["gain_true"] for r in val], .5), "gain_skip_med": q([r["gain_skip"] for r in val], .5)}
        OUT[m] = {"n_pos": len(nat), "n_docs": len({u for u, _ in nat}), "surface": surf, "stride": ST, "paired": PR,
                  "lane": LN, "skip_validation": VAL}
        print(m, "pos", len(nat), "cells", len(surf), "validate", VAL, flush=True)
    dump("CSR2" if args.role == "test" else f"CSR2_{args.role}", "csr2_surface", OUT)


# ================================================================================================== CSR3
def csr3():
    OUT = {}
    for m in MODELS:
        R = []
        for tg in args.tags.split(","):
            R += [r for r in rows(m, tg) if r["type"] in ("commit", "ctl", "inj", "native")]
        if not R:
            continue
        nat = {(r["uid"], r["pos"]): r for r in R if r["type"] == "native"}
        Dm = D[m]
        Ls = [1, 2, 3] + ([4, 8, 16, 24] if Dm == 32 else [])

        def rec(rs, lab):
            o = {"n": len(rs)}
            for l in Ls:
                rr = [r["E"][l] / r["E"][0] for r in rs if len(r["E"]) > l and r["E"][0] > 1e-6]
                ra = []
                for r in rs:
                    hn = nat.get((r["uid"], r["pos"]), {}).get("hnorm")
                    if hn and len(r["E"]) > l and r["E"][0] > 1e-6:
                        ra.append(r["E"][l] * hn[r["b"] + l] / (r["E"][0] * hn[r["b"]]))
                o[f"R{l}_med"] = q(rr, .5)
                o[f"R{l}_p90"] = q(rr, .9)
                o[f"R{l}_frac_att"] = mean([int(v < 1) for v in rr])
                o[f"Rabs{l}_med"] = q(ra, .5)
            sens = [r["kl"] / r["E"][0] ** 2 for r in rs if r["E"][0] > 1e-4]
            o["kl_over_Eb2_med"] = q(sens, .5)
            o["kl_med"] = q([r["kl"] for r in rs], .5)
            o["agree"] = mean([r["agree"] for r in rs])
            o["Eb_med"] = q([r["E"][0] for r in rs], .5)
            o["Efinal_over_Eb_med"] = q([r["E"][-1] / r["E"][0] for r in rs if r["E"][0] > 1e-6], .5)
            return o
        A = {}
        com = [r for r in R if r["type"] == "commit" and r["src"] == "nat" and r["b"] < Dm]
        g = defaultdict(list)
        for r in com:
            g[(r["m"], r["b"])].append(r)
            g[(r["m"], "all")].append(r)
        for (mth, b), rs in g.items():
            A[f"commit|{mth}|b{b}"] = rec(rs, "commit")
        ctl = [r for r in R if r["type"] == "ctl" and r["src"] == "nat" and r["b"] < Dm]
        g = defaultdict(list)
        for r in ctl:
            g[(r["dir"], r["b"])].append(r)
            g[(r["dir"], "all")].append(r)
        for (dn, b), rs in g.items():
            A[f"ctl|{dn}|b{b}"] = rec(rs, "ctl")
        inj = [r for r in R if r["type"] == "inj"]
        g = defaultdict(list)
        for r in inj:
            g[(r["eps"], r["dir"], r["b"])].append(r)
        for (e, dn, b), rs in g.items():
            A[f"inj|{e}|{dn}|b{b}"] = rec(rs, "inj")
        zero = [r["kl"] for r in inj if r["dir"] == "zero"]
        OUT[m] = {"n_pos": len(nat), "floor_kl_max": max(zero, default=None), "recovery": A}
        print(m, "commit rows", len(com), "ctl", len(ctl), "inj", len(inj), flush=True)
    dump("CSR3", "csr3_recovery", OUT)


# ================================================================================================== KV
def kv():
    OUT = {}
    for m in MODELS:
        for tg in args.kv_tags.split(","):
            R = rows(m, tg)
            if not R:
                continue
            nat = {(r["uid"], r["k"]): r for r in R if r["row"] == "NAT"}
            byrow = defaultdict(list)
            for r in R:
                byrow[r["row"]].append(r)
            kfork = None
            for f in glob.glob(f"{RAW}/csr_v1/*_test/{m}/{tg}/done/*.json")[:1]:
                kfork = json.load(open(f)).get("k_fork")
            kfork = (kfork or 48) + 1  # rows use 1-based k
            T = {}
            for name, rs in byrow.items():
                dn = defaultdict(list)
                for r in rs:
                    nr = nat.get((r["uid"], r["k"]))
                    if nr:
                        dn[r["uid"]].append(r["nll"] - nr["nll"])
                alld = [v for vs in dn.values() for v in vs]
                ent = {"n_tok": len(rs), "n_doc": len(dn), "kl_mean": mean([r["kl"] for r in rs]),
                       "kl_med": q([r["kl"] for r in rs], .5), "kl_p99": q([r["kl"] for r in rs], .99),
                       "agree": mean([r["agree"] for r in rs]), "dnll_mean": mean(alld),
                       "relppl": math.exp(mean(alld)) if alld else None,
                       "relppl_ci": [math.exp(x) for x in boot_ci(dn, mean)] if len(dn) > 2 else None,
                       "dnll_pos_mean": mean([max(0.0, v) for v in alld]), "dnll_p99": q(alld, .99),
                       "rounds_mean": mean([r["rounds"] for r in rs if "rounds" in r]),
                       "hid_err_med": q([r["hid_err"] for r in rs if "hid_err" in r], .5)}
                if any("kv_k" in r for r in rs):
                    kk = [r for r in rs if "kv_k" in r and (name.startswith("APX") or r["k"] == kfork)]
                    ent["kv_k_med"] = [q([r["kv_k"][i] for r in kk], .5) for i in range(D[m])]
                    ent["kv_v_med"] = [q([r["kv_v"][i] for r in kk], .5) for i in range(D[m])]
                    ent["stale_med"] = [q([r["stale"][i] for r in kk if r["stale"][i] >= 0], .5) for i in range(D[m])]
                    pk = [r["kv_post_k"] for r in kk if "kv_post_k" in r]
                    ent["kv_post_k_med"] = q(pk, .5)
                # position bins (own-cache drift)
                pb = defaultdict(list)
                for r in rs:
                    pb["0-16" if r["k"] <= 16 else ("17-64" if r["k"] <= 64 else "65-128")].append(r["kl"])
                ent["kl_by_pos"] = {b: mean(v) for b, v in pb.items()}
                # persistence after the fork / switch: KL at offsets
                if name.startswith("FK") or name == "SW":
                    off = defaultdict(list)
                    for r in rs:
                        o = r["k"] - kfork
                        if o in (0, 1, 2, 4, 8, 16, 32, 64):
                            off[o].append(r["kl"])
                    ent["kl_after"] = {str(o): {"mean": mean(v), "med": q(v, .5), "frac_gt_1e-6": mean([int(x > 1e-6) for x in v])}
                                       for o, v in sorted(off.items())}
                T[name] = ent
            # 2x2 interaction on signed NLL and KL (per token, paired)
            cells = {"base": "NAT", "hid": "2x2:hid_only", "kv": "2x2:kv_only_APX", "joint": "APX"}
            idx = {c: {(r["uid"], r["k"]): r for r in byrow.get(n, [])} for c, n in cells.items()}
            keys = set.intersection(*[set(v) for v in idx.values()]) if all(idx.values()) else set()
            inter = [idx["joint"][k_]["nll"] - idx["hid"][k_]["nll"] - idx["kv"][k_]["nll"] + idx["base"][k_]["nll"] for k_ in keys]
            T["_2x2"] = {"n": len(keys), "interaction_nll_mean": mean(inter),
                         "kl_mean": {c: mean([idx[c][k_]["kl"] for k_ in keys]) for c in cells},
                         "dnll_mean": {c: mean([idx[c][k_]["nll"] - idx["base"][k_]["nll"] for k_ in keys]) for c in cells}}
            OUT[f"{m}|{tg}"] = T
            print(m, tg, "rows", len(R), {k: round(v["kl_mean"], 6) for k, v in T.items() if k != "_2x2" and v.get("kl_mean") is not None}, flush=True)
    dump("KV", "kv_mechanism", OUT)


# ================================================================================================== CSR4
def csr4():
    OUT = {}
    for m in MODELS:
        for tg in args.r4_tags.split(","):
            R = rows(m, tg)
            if not R:
                continue
            nat = {(r["uid"], r["k"]): r for r in R if r["item"] == "native" and r["policy"] == "full"}
            g = defaultdict(list)
            for r in R:
                g[(r["item"], r["policy"])].append(r)
            T = {}
            for (it, pol), rs in g.items():
                dn = defaultdict(list)
                for r in rs:
                    nr = nat.get((r["uid"], r["k"]))
                    if nr:
                        dn[r["uid"]].append(r["nll"] - nr["nll"])
                alld = [v for vs in dn.values() for v in vs]
                pb = defaultdict(list)
                for r in rs:
                    pb["0-16" if r["k"] <= 16 else ("17-64" if r["k"] <= 64 else "65-128")].append(r["kl"])
                T[f"{it}|{pol}"] = {"n_tok": len(rs), "n_doc": len(dn), "nll": mean([r["nll"] for r in rs]),
                                    "ppl": math.exp(mean([r["nll"] for r in rs])), "relppl": math.exp(mean(alld)) if alld else None,
                                    "relppl_ci": [math.exp(x) for x in boot_ci(dn, mean)] if len(dn) > 2 else None,
                                    "kl_mean": mean([r["kl"] for r in rs]), "kl_p99": q([r["kl"] for r in rs], .99),
                                    "agree": mean([r["agree"] for r in rs]), "dnll_pos_mean": mean([max(0.0, v) for v in alld]),
                                    "dnll_p99": q(alld, .99), "rounds": mean([r["rounds"] for r in rs]),
                                    "hid_err_med": q([r["hid_err"] for r in rs], .5),
                                    "kl_exact_mean": mean([r["kl_exact"] for r in rs if "kl_exact" in r]),
                                    "kl_by_pos": {b: mean(v) for b, v in pb.items()}}
            OUT[f"{m}|{tg}"] = T
            print(m, tg, {k: (round(v["relppl"], 4) if v["relppl"] else None, round(v["rounds"], 2)) for k, v in T.items()}, flush=True)
    dump("CSR4", "csr4_owncache", OUT)


{"csr2": csr2, "csr3": csr3, "kv": kv, "csr4": csr4}[args.stage]()
