"""corrop-v5 replay aggregation (copy of corrop_v4_replay_report.py for scripts/corrop_v5_replay.py stores).
v5: the cell key is item|policy[+tcorr] (tcorr omitted for 'stale'); extra means for the oracle diagnostics
(kv_err_term = K/V rel. error of the committed terminal bank vs oracle F_{D-1}(x_new), kv_err_stale) and the
per-policy exact-prefix control (kl_exact_pol). Automatic contrasts: every cell vs item|full (stale), and every
terminal candidate vs the same item|policy stale.


Per (item|method, policy): mean KL vs original native, top-1 mismatch, NLL delta vs native on the teacher token,
conditional KL vs the same-policy native row (kl_pol), exact-prefix control KL, rounds/evals, KL quantiles
(p50/p90/p95/p99), per generated-token interval (0-16, 16-64, 64-128, 128-256, 256-512, 512-1024), late/early ratio,
terminal-executed fraction, K/V errors of the terminal bank, coda K error. Paired group bootstrap (2000) for
ratios / differences: every item vs same item under full KV; listed contrasts (--pairs 'A=B;...', keys 'item|policy').

python analysis/corrop_v5_replay_report.py --store DIR [DIR...] --out results/corrop_v4/C/x.json [--pairs ...]
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pairs", default="")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

rows = []
for st in args.store:
    for f in sorted(glob.glob(f"{st}/rows/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            tc = r.get("tcorr", "stale")
            if tc != "stale" and r["item"].endswith("+" + tc):  # replay names the item <name>|<method>+<tcorr>
                r["item"] = r["item"][: -len(tc) - 1]
            rows.append(r)
BINS = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512), (512, 1024)]
key = lambda r: f"{r['item']}|{r['policy']}" + ("" if r.get("tcorr", "stale") == "stale" else f"+{r['tcorr']}")  # noqa: E731
by = defaultdict(list)
for r in rows:
    by[key(r)].append(r)
# native rows from several stores (item groups) are the same reference; keep them separate by store only via uid/pos
cell = defaultdict(dict)  # key -> (uid,pos) -> row
for r in rows:
    cell[key(r)][(r["uid"], r["pos"])] = r


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


out = {"n_rows": len(rows), "cells": {}, "contrasts": {}}
for k, rs in sorted(by.items()):
    kl = [r["kl"] for r in rs]
    o = {"n": len(rs), "problems": len({r["uid"] for r in rs}), "kl": mean(kl), "mm": 1 - mean([r["agree"] for r in rs]),
         "kl_p50": q(kl, .5), "kl_p90": q(kl, .9), "kl_p95": q(kl, .95), "kl_p99": q(kl, .99), "kl_max": max(kl),
         "kl_pol": mean([r["kl_pol"] for r in rs]), "mm_pol": 1 - mean([r["agree_pol"] for r in rs]),
         "rounds": mean([r["rounds"] for r in rs]), "evals": mean([r["evals"] for r in rs]),
         "terminal_executed": mean([float(r["terminal_executed"]) for r in rs]),
         "k_err_term": mean([r.get("k_err_term") for r in rs]), "v_err_term": mean([r.get("v_err_term") for r in rs]),
         "k_err_mean": mean([r.get("k_err_mean") for r in rs]), "post_k_err": mean([r.get("post_k_err") for r in rs]),
         "hid_err": mean([r["hid_err"] for r in rs]),
         "kv_err_term": mean([r.get("kv_err_term") for r in rs]), "kv_err_stale": mean([r.get("kv_err_stale") for r in rs]),
         "kl_exact_pol": mean([r.get("kl_exact_pol") for r in rs])}
    ex = [r["kl_exact"] for r in rs if "kl_exact" in r]
    if ex:
        o["kl_exact_prefix"] = mean(ex)
        o["mm_exact_prefix"] = 1 - mean([r["agree_exact"] for r in rs if "agree_exact" in r])
    nat = cell.get("native|full", {})
    dn = [r["nll"] - nat[(r["uid"], r["pos"])]["nll"] for r in rs
          if r.get("nll") is not None and (r["uid"], r["pos"]) in nat]
    o["dnll"] = mean(dn)
    o["intervals"] = {}
    for a, b in BINS:
        s = [r for r in rs if a <= r["k"] < b]
        if s:
            o["intervals"][f"{a}-{b}"] = {"kl": mean([r["kl"] for r in s]), "mm": 1 - mean([r["agree"] for r in s]),
                                          "n": len(s), "k_err_term": mean([r.get("k_err_term") for r in s])}
            sx = [r["kl_exact"] for r in s if "kl_exact" in r]
            if sx:  # same-body exact-prefix control in the same interval (separates cache drift from position)
                o["intervals"][f"{a}-{b}"]["kl_exact_prefix"] = mean(sx)
    iv = o["intervals"]
    early = iv.get("0-16", {}).get("kl")
    lates = [iv[x]["kl"] for x in ("256-512", "128-256", "64-128", "16-64") if x in iv]
    o["late_over_early"] = (lates[0] / early) if (lates and early) else None
    # alternative early = first 64 generated tokens (the C1/C2 pilot horizon), and late drift relative to the
    # same body's exact-prefix control (>1 = approximate-cache drift beyond position difficulty)
    e64 = [r["kl"] for r in rs if r["k"] < 64]
    o["late_over_early64"] = (lates[0] / mean(e64)) if (lates and e64 and mean(e64)) else None
    lk = next((x for x in ("256-512", "128-256", "64-128") if x in iv), None)
    if lk and iv[lk].get("kl_exact_prefix"):
        o["late_approx_over_exact"] = iv[lk]["kl"] / iv[lk]["kl_exact_prefix"]
        e16 = iv.get("0-16", {})
        if e16.get("kl_exact_prefix"):
            o["early_approx_over_exact"] = e16["kl"] / e16["kl_exact_prefix"]
    out["cells"][k] = o


def boot(ka, kb, stat="ratio"):
    A, B_ = cell.get(ka, {}), cell.get(kb, {})
    common = sorted(set(A) & set(B_))
    if len(common) < 4:
        return None
    grp = defaultdict(list)
    for c in common:
        grp[A[c]["group"]].append(c)
    gs = sorted(grp)

    def st(gl):
        cs = [c for g in gl for c in grp[g]]
        a = sum(A[c]["kl"] for c in cs) / len(cs)
        b = sum(B_[c]["kl"] for c in cs) / len(cs)
        ma = sum(1 - A[c]["agree"] for c in cs) / len(cs)
        mb = sum(1 - B_[c]["agree"] for c in cs) / len(cs)
        return (a / b if b > 0 else float("nan")), a - b, ma - mb
    rng = random.Random(0)
    pt = st(gs)
    bs = [st([rng.choice(gs) for _ in gs]) for _ in range(args.boot)]
    ci = lambda i: (sorted(b[i] for b in bs)[int(.025 * len(bs))], sorted(b[i] for b in bs)[int(.975 * len(bs)) - 1])  # noqa: E731
    return {"n": len(common), "groups": len(gs), "kl_ratio": pt[0], "kl_ratio_ci": ci(0), "dkl": pt[1],
            "dkl_ci": ci(1), "dmm": pt[2], "dmm_ci": ci(2)}


for k in out["cells"]:
    it, pol = k.rsplit("|", 1)
    if it == "native":
        continue
    if pol != "full" and f"{it}|full" in out["cells"]:
        out["contrasts"][f"{k} vs {it}|full"] = boot(k, f"{it}|full")
    if "+" in pol and f"{it}|{pol.split('+')[0]}" in out["cells"] and pol.split("+")[0] != "full":
        out["contrasts"][f"{k} vs {it}|{pol.split('+')[0]}"] = boot(k, f"{it}|{pol.split('+')[0]}")
for p in args.pairs.split(";"):
    if p.strip():
        a, b = p.split("=")
        out["contrasts"][f"{a} vs {b}"] = boot(a, b)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
print(f"{'cell':52s} {'n':>5s} {'rounds':>6s} {'evals':>6s} {'KL':>9s} {'MM':>6s} {'KLpol':>9s} {'KLexact':>9s} {'p95':>9s} {'late/early':>9s} {'Kterm':>6s}")
for k, o in out["cells"].items():
    f = lambda v, s="{:.2e}": (s.format(v) if v is not None else "-")  # noqa: E731
    print(f"{k:52s} {o['n']:5d} {f(o['rounds'], '{:.1f}'):>6s} {f(o['evals'], '{:.1f}'):>6s} {f(o['kl']):>9s} "
          f"{f(o['mm'], '{:.3f}'):>6s} {f(o['kl_pol']):>9s} {f(o.get('kl_exact_prefix')):>9s} {f(o['kl_p95']):>9s} "
          f"{f(o['late_over_early'], '{:.2f}'):>9s} {f(o['k_err_term'], '{:.3f}'):>6s}")
for k, c in out["contrasts"].items():
    if c:
        print(f"{k:70s} ratio {c['kl_ratio']:.3f} [{c['kl_ratio_ci'][0]:.3f},{c['kl_ratio_ci'][1]:.3f}] "
              f"dMM {c['dmm']:+.4f} [{c['dmm_ci'][0]:+.4f},{c['dmm_ci'][1]:+.4f}]")
