"""F1 hidden-level direction-magnitude oracle on the EXISTING C1 native trajectories (CPU; Phase A, parallel to GPU).

Reuses $LF_RAW/c1/native_disc/<model>/*.safetensors (teacher-forced exact boundary states h_0..h_D, saved in bf16,
128 sampled decode positions per problem) restricted to the frozen C1F fit role. Hidden metrics only (no output: the
paired GPU probe c1f_probe.py computes corrected-state / final-readout effects in fp32 on 8 positions).
Caveat recorded in the output: saved states are native bf16, not fp32 truth.

For anchor a, horizon k (a+k<=D; Huginn k in 1,2,4,8,16 and D-a), predictors const/linear/mean2/mean4/second/geom
(same definitions as loopfold.c1f.predictors, vectorized over positions), variants:
  est              predicted displacement as is
  estdir_truemag   predicted direction, true magnitude
  truedir_estmag   true direction, predicted magnitude
  proj_signed      optimal signed scalar along the predicted direction  (= m cos)
  proj_pos         optimal non-negative scalar                         (= m max(cos,0))
Per-problem means over positions (positions are correlated, the problem/group is the unit) + group bootstrap CIs.

python analysis/c1f_f1_native.py --model ouro14t --out results/category1f/F1/f1_native_ouro14t.json
"""
import argparse
import glob
import json
import math
import os
import random
import sys

import torch
from safetensors.torch import load_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--role", default="fit")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", required=True)
args = ap.parse_args()
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
D = SPLIT["D"]
mc = PLAN["models"][args.model]
ANCH = [a for a in mc["anchors"] if a < D]
HOR = mc["horizons"]
uids = SPLIT["roles"][args.role]


def preds(Hs, a, k):
    """Hs [D+1, n, H] float; vectorized copy of loopfold.c1f.predictors (reads Hs[:a+1] only)"""
    h = Hs[a]
    out = {"const": h}
    if a >= 1:
        d1 = Hs[a] - Hs[a - 1]
        out["linear"] = h + k * d1
    if a >= 2:
        d2 = Hs[a - 1] - Hs[a - 2]
        out["mean2"] = h + k * 0.5 * (d1 + d2)
        out["second"] = h + k * d1 + 0.5 * k * (k + 1) * (d1 - d2)
        rho = (d1.norm(dim=-1) / d2.norm(dim=-1).clamp_min(1e-30)).clamp(max=1.0)
        out["geom"] = h + d1 * sum(rho[:, None] ** j for j in range(1, k + 1))
    if a >= 4:
        out["mean4"] = h + k * (Hs[a] - Hs[a - 4]) / 4
    return out


files = {}
for mf in glob.glob(f"{args.raw}/c1/native_disc/{args.model}/meta_*.jsonl"):
    for l in open(mf):
        r = json.loads(l)
        files[r["uid"]] = r["file"]
avail = [u for u in uids if u in files]
per = {}  # (a,k,pred,var) -> list of (uid, group, ds, mean rel_err, mean cos, mean log mag ratio, beats const frac)
ncount = 0
for u in avail:
    t = load_file(f"{args.raw}/c1/native_disc/{args.model}/{files[u]}")
    Hs = t["states"].float()  # [D+1, n, H]
    n = Hs.shape[1]
    ncount += n
    for a in ANCH:
        for k in sorted(set(HOR + [D - a])):
            if a + k > D:
                continue
            truth = Hs[a + k]
            h = Hs[a]
            d = truth - h
            m = d.norm(dim=-1)
            ud = d / m.clamp_min(1e-30)[:, None]
            tn = truth.norm(dim=-1)
            const_err = (h - truth).norm(dim=-1) / tn
            for p, x in preds(Hs, a, k).items():
                dh = x - h
                mh = dh.norm(dim=-1)
                ok = (mh > 1e-30) & (m > 1e-30)
                uh = dh / mh.clamp_min(1e-30)[:, None]
                cos = (uh * ud).sum(-1)
                proj = (d * uh).sum(-1)
                cands = {"est": x} if p != "const" else {"est": h}
                if p != "const":
                    cands.update({"estdir_truemag": h + m[:, None] * uh, "truedir_estmag": h + mh[:, None] * ud,
                                  "proj_signed": h + proj[:, None] * uh, "proj_pos": h + proj.clamp_min(0)[:, None] * uh})
                for var, xx in cands.items():
                    rel = (xx - truth).norm(dim=-1) / tn
                    rec = {"rel_err": float(rel.mean()), "rel_err_p90": float(rel.quantile(0.9)),
                           "beats_const": float((rel < const_err).float().mean()) if p != "const" else None}
                    if p != "const" and bool(ok.any()):
                        rec["cos"] = float(cos[ok].mean())
                        rec["log_mag_ratio"] = float((mh[ok] / m[ok]).log().mean())
                    per.setdefault(f"a{a}|k{k}|{p}|{var}", []).append(
                        (u, SPLIT["group"][u], SPLIT["meta"][u]["ds"], rec))


def boot(vals, groups, B, seed):
    """group (cluster) bootstrap 95% CI of the mean of per-problem values (vectorized)"""
    import numpy as np
    G = {}
    for v, g in zip(vals, groups):
        G.setdefault(g, []).append(v)
    sums = np.array([sum(x) for x in G.values()])
    cnts = np.array([len(x) for x in G.values()])
    idx = np.random.default_rng(seed).integers(0, len(G), size=(B, len(G)))
    st = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.quantile(st, 0.025)), float(np.quantile(st, 0.975))]


summary = {}
for key, lst in per.items():
    out = {"n_problems": len(lst), "n_groups": len({g for _, g, _, _ in lst})}
    for met in ("rel_err", "rel_err_p90", "cos", "log_mag_ratio", "beats_const"):
        vals = [(r[met], g, ds) for _, g, ds, r in lst if r.get(met) is not None]
        if not vals:
            continue
        v = [x for x, _, _ in vals]
        out[met] = {"mean": sum(v) / len(v)}
        if met in ("rel_err", "cos", "beats_const", "log_mag_ratio"):
            out[met]["ci95"] = boot(v, [g for _, g, _ in vals], args.boot, PLAN["seeds"]["bootstrap"])
        out[met]["by_ds"] = {d: sum(x for x, _, dd in vals if dd == d) / max(1, sum(1 for _, _, dd in vals if dd == d))
                             for d in PLAN["datasets"]}
    summary[key] = out
res = {"model": args.model, "role": args.role, "source": "c1/native_disc (bf16 saved native states)",
       "caveat": "hidden-level only; states are native bf16, not fp32 truth; per-problem means over 128 positions; "
                 "group bootstrap over C1F groups (GSM-Sym family = group)",
       "n_problems": len(avail), "n_missing": len(uids) - len(avail), "n_positions": ncount,
       "n_groups": len({SPLIT["group"][u] for u in avail}), "anchors": ANCH, "summary": summary}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print(args.model, "problems", len(avail), "missing", len(uids) - len(avail), "positions", ncount, "keys", len(summary))
