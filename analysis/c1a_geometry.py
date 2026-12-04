"""C1-A native trajectory geometry (E1-1 .. E1-5) for one model from the native-tier collection.

Per position (sampled decode token) with boundary states h_0..h_D (bf16 stored, fp32 math):
  E1-1 norms / RMS / update norm / relative update ||Delta_i||/||h_i||, near-zero updates
  E1-2 cos(Delta_i, Delta_j) full matrix (raw and depth-mean-centered), lag profile, negative cosines
  E1-3 curvature: ||Delta_{i+1}-Delta_i||/(||Delta_i||+||Delta_{i+1}||), magnitude ratio, turning angle,
       straightness chord/path from boundary s in {0,1}
  E1-4 per-token centered PCA (states) / uncentered SVD (updates): effective rank, reconstruction error;
       pooled per-model update subspace fit on fit-problems, evaluated on eval-problems vs random subspace
  E1-5 depth profiles of update size, lag similarity, output change (KL(p_i||p_{i-1}), top-1 flips),
       binary-segmentation change points on the median log-update profile (D>=8 only)
Outputs: per-position parquet (raw, local), aggregate JSON (results/), figure (figures/).

python analysis/c1a_geometry.py --model huginn --tag native_disc [--eval_tag native_held]
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.c1 import METRICS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="native_disc")
ap.add_argument("--eval_tag", default=None, help="held-out collection for pooled-subspace evaluation")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", default=None)
ap.add_argument("--sample_per_file", type=int, default=24)
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--max_files", type=int, default=0)
ap.add_argument("--mask_massive", action="store_true",
                help="zero 'massive activation' coordinates (mean state-energy share > 1%) before all geometry")
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = args.out or f"{ROOT}/results/category1/geometry/{args.model}{'_nomassive' if args.mask_massive else ''}.json"
dev = "cuda" if torch.cuda.is_available() else "cpu"
EPS_NEAR0 = 1e-3  # relative update below this is "near-zero"; cosines involving such updates are excluded
MI = {m: i for i, m in enumerate(METRICS)}


def load_meta(tag):
    rows = {}
    for f in glob.glob(f"{args.raw}/c1/{tag}/{args.model}/meta_shard*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            rows[r["uid"]] = r
    return rows


def cosmat(X):  # X [n, D, H] -> [n, D, D]
    Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return Xn @ Xn.transpose(1, 2)


meta = load_meta(args.tag)
uids = sorted(meta)
if args.max_files:
    uids = uids[: args.max_files]
assert uids, "no collection found"
D = meta[uids[0]]["depth"]
rng = random.Random(0)
# pooled-subspace fit/eval split: by problem (eval_tag held-out if given, else split-half of this collection)
fit_set = set(u for u in uids if (rng.random() < 0.5)) if args.eval_tag is None else set(uids)

MASSIVE = []
if args.mask_massive:
    acc = None
    for u in uids[:30]:
        S0 = load_file(f"{args.raw}/c1/{args.tag}/{args.model}/{meta[u]['file']}")["states"].float()
        e = (S0 ** 2 / (S0 ** 2).sum(-1, keepdim=True)).mean((0, 1))
        acc = e if acc is None else acc + e
    share = acc / acc.sum()
    MASSIVE = torch.nonzero(share > 0.01).flatten().tolist()
    print("massive coords", MASSIVE, [round(float(share[c]), 4) for c in MASSIVE], flush=True)
KEEP = None


def load_states(u, tag=None):
    S_ = load_file(f"{args.raw}/c1/{tag or args.tag}/{args.model}/{(meta if tag is None else emeta)[u]['file']}")["states"]
    S_ = S_.to(dev).float().transpose(0, 1)
    if MASSIVE:
        S_[..., MASSIVE] = 0.0
    return S_


per_pos = defaultdict(list)
sumD = None
sumS = None
cnt = 0
samp_fit, samp_eval_local = [], []
for k, u in enumerate(uids):
    m = meta[u]
    t = load_file(f"{args.raw}/c1/{args.tag}/{args.model}/{m['file']}")
    S = load_states(u)  # [n, D+1, H]
    n, _, H = S.shape
    Dl = S[:, 1:] - S[:, :-1]  # [n, D, H]
    hn = S.norm(dim=-1)  # [n, D+1]
    dn = Dl.norm(dim=-1)  # [n, D]
    rel = dn / hn[:, :-1].clamp_min(1e-30)
    C = cosmat(Dl)
    near0 = rel < EPS_NEAR0
    valid = ~(near0[:, :, None] | near0[:, None, :])
    C = torch.where(valid, C, torch.full_like(C, float("nan")))
    if D >= 2:
        dd = (Dl[:, 1:] - Dl[:, :-1]).norm(dim=-1)
        kappa = dd / (dn[:, 1:] + dn[:, :-1]).clamp_min(1e-30)
        mratio = dn[:, 1:] / dn[:, :-1].clamp_min(1e-30)
        turn = torch.rad2deg(torch.arccos(torch.diagonal(C, 1, 1, 2).clamp(-1, 1)))
    straight = {}
    for s0 in (0, 1):
        if D - s0 >= 2:
            chord = (S[:, D] - S[:, s0]).norm(dim=-1)
            straight[s0] = chord / dn[:, s0:].sum(-1).clamp_min(1e-30)
    # per-token trajectory rank (from boundary 1 for all models; boundary 0 is embedding/noise for Ouro/Huginn)
    Tr = S[:, 1:]
    Trc = Tr - Tr.mean(1, keepdim=True)
    sv = torch.linalg.svdvals(Trc)  # [n, D]
    e2 = sv ** 2
    pr = e2 / e2.sum(-1, keepdim=True).clamp_min(1e-30)
    effr = torch.exp(-(pr * torch.log(pr.clamp_min(1e-30))).sum(-1))
    rec = {kk: torch.sqrt((e2[:, kk:].sum(-1) / e2.sum(-1).clamp_min(1e-30)).clamp_min(0))
           for kk in (1, 2, 4) if kk < Tr.shape[1] - 1}
    svu = torch.linalg.svdvals(Dl[:, 1:]) if D >= 3 else None  # updates from boundary 1, uncentered
    upd_top1 = (svu[:, 0] ** 2 / (svu ** 2).sum(-1).clamp_min(1e-30)) if svu is not None else None
    Mx = t["metrics"]  # [n, D+1, M]
    # accumulate depth means for centered analysis
    sumD = Dl.sum(0) if sumD is None else sumD + Dl.sum(0)
    sumS = S.sum(0) if sumS is None else sumS + S.sum(0)
    cnt += n
    pick = rng.sample(range(n), min(args.sample_per_file, n))
    (samp_fit if u in fit_set else samp_eval_local).append((Dl[pick].half().cpu(), S[pick].half().cpu()))
    G = m["G"]
    for j in range(n):
        r = {"uid": u, "ds": m["ds"], "stratum": m["stratum"], "correct": m["correct"], "finish": m["finish"],
             "region": m["region"][j], "ttype": m["target_type"][j], "pos": m["pos"][j],
             "gen_frac": (m["pos"][j] - (m["P"] - 1)) / max(1, G - 1)}
        for i in range(D + 1):
            r[f"hn{i}"] = float(hn[j, i])
        for i in range(D):
            r[f"rel{i}"] = float(rel[j, i]); r[f"dn{i}"] = float(dn[j, i])
            r[f"klprev{i + 1}"] = float(Mx[j, i + 1, MI["kl_i_to_prev"]])
            r[f"flip{i + 1}"] = 1.0 - float(Mx[j, i + 1, MI["top1_eq_prev"]])
        for i in range(D + 1):
            r[f"klref{i}"] = float(Mx[j, i, MI["kl_ref_to_i"]])
            r[f"agree{i}"] = float(Mx[j, i, MI["top1_eq_ref"]])
        for i in range(D - 1):
            r[f"cos{i}"] = float(C[j, i, i + 1]); r[f"kappa{i}"] = float(kappa[j, i])
            r[f"mratio{i}"] = float(mratio[j, i]); r[f"turn{i}"] = float(turn[j, i])
        for s0, v in straight.items():
            r[f"straight_from{s0}"] = float(v[j])
        r["effrank"] = float(effr[j])
        for kk, v in rec.items():
            r[f"recon{kk}"] = float(v[j])
        if upd_top1 is not None:
            r["upd_top1_energy"] = float(upd_top1[j])
        r["ref_entropy"] = float(Mx[j, D, MI["entropy"]]); r["ref_margin"] = float(Mx[j, D, MI["margin_lp"]])
        for kk, v in r.items():
            per_pos[kk].append(v)
    # full direction matrices (raw) accumulated as nan-aware sums
    if k == 0:
        Csum = torch.zeros(D, D, device=dev); Ccnt = torch.zeros(D, D, device=dev); Cneg = torch.zeros(D, D, device=dev)
    Csum += torch.nan_to_num(C).sum(0); Ccnt += (~torch.isnan(C)).float().sum(0); Cneg += (C < 0).float().sum(0)
    if k % 200 == 0:
        print(f"pass1 {k}/{len(uids)}", flush=True)

muD = sumD / cnt  # [D, H] mean update per depth
muS = sumS / cnt
# pass 2: depth-mean-centered update cosines and mean-update energy share
Csum_c = torch.zeros(D, D, device=dev); Ccnt_c = torch.zeros(D, D, device=dev)
mean_share_num = torch.zeros(D, device=dev); mean_share_den = torch.zeros(D, device=dev)
cos_c_lag1 = []
for k, u in enumerate(uids):
    S = load_states(u)
    Dl = S[:, 1:] - S[:, :-1]
    rel = Dl.norm(dim=-1) / S[:, :-1].norm(dim=-1).clamp_min(1e-30)
    Dc = Dl - muD[None]
    C = cosmat(Dc)
    near0 = rel < EPS_NEAR0
    C = torch.where(~(near0[:, :, None] | near0[:, None, :]), C, torch.full_like(C, float("nan")))
    Csum_c += torch.nan_to_num(C).sum(0); Ccnt_c += (~torch.isnan(C)).float().sum(0)
    mean_share_den += (Dl ** 2).sum(-1).sum(0)
    cos_c_lag1.append(torch.diagonal(C, 1, 1, 2).cpu())
mean_share_num = (muD ** 2).sum(-1) * cnt
cos_c_lag1 = torch.cat(cos_c_lag1).numpy() if D >= 2 else None

# pooled update subspace: fit on fit-problems, evaluate captured variance on eval problems
def stack(samp, which):
    X = torch.cat([s[which] for s in samp]).float()  # [N, D(+1), H]
    return X


fitD = stack(samp_fit, 0)[:, 1:].reshape(-1, H).to(dev)  # updates from boundary 1
fitS = stack(samp_fit, 1)[:, 1:].reshape(-1, H).to(dev)
if args.eval_tag:
    emeta = load_meta(args.eval_tag)
    ev = []
    for u in sorted(emeta)[:400]:
        tt = load_file(f"{args.raw}/c1/{args.eval_tag}/{args.model}/{emeta[u]['file']}")
        SS = tt["states"].float().transpose(0, 1)
        if MASSIVE:
            SS[..., MASSIVE] = 0.0
        pick = rng.sample(range(SS.shape[0]), min(args.sample_per_file, SS.shape[0]))
        ev.append(((SS[pick, 1:] - SS[pick, :-1]).half(), SS[pick].half()))
    evalD = stack(ev, 0)[:, 1:].reshape(-1, H).to(dev)
    eval_label = f"held-out ({args.eval_tag})"
else:
    evalD = stack(samp_eval_local, 0)[:, 1:].reshape(-1, H).to(dev)
    eval_label = "split-half of discovery problems"


def pca_basis(X):
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / max(1, Xc.shape[0] - 1)
    w, V = np.linalg.eigh(cov.double().cpu().numpy())  # numpy LAPACK (torch CPU eigh asserts at H=5280)
    w, V = torch.from_numpy(w).float().to(X.device), torch.from_numpy(V).float().to(X.device)
    return mu, V.flip(-1), w.flip(0)


ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if k < H]
muF, VF, wF = pca_basis(fitD)
_, VS, _ = pca_basis(fitS)
Ec = evalD - muF
tot = (Ec ** 2).sum()
g = torch.Generator(device="cpu").manual_seed(0)
Rnd = torch.linalg.qr(torch.randn(H, max(ks), generator=g))[0].to(dev)
pooled = {"fit_n": int(fitD.shape[0]), "eval_n": int(evalD.shape[0]), "eval": eval_label, "k": ks,
          "fit_explained": [float(wF[:k].sum() / wF.sum()) for k in ks],
          "eval_captured_update_pca": [float(((Ec @ VF[:, :k]) ** 2).sum() / tot) for k in ks],
          "eval_captured_state_pca": [float(((Ec @ VS[:, :k]) ** 2).sum() / tot) for k in ks],
          "eval_captured_random": [float(((Ec @ Rnd[:, :k]) ** 2).sum() / tot) for k in ks],
          "uncentered_mean_update_share_eval": float((evalD.mean(0) ** 2).sum() / (evalD ** 2).sum(-1).mean())}

# ---------------------------------------------------------------- aggregate
import pandas as pd  # noqa: E402

df = pd.DataFrame(per_pos)
os.makedirs(f"{args.raw}/c1/analysis", exist_ok=True)
df.to_parquet(f"{args.raw}/c1/analysis/c1a_{args.model}_{args.tag}{'_nomassive' if args.mask_massive else ''}.parquet")
Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def qs(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
            **{f"p{int(q * 100)}": float(np.quantile(x, q)) for q in Q}}


def boot_median_ci(col, stat=np.nanmedian):
    """problem-cluster bootstrap CI of a statistic over positions"""
    gb = {u: g[col].to_numpy() for u, g in df.groupby("uid")}
    keys = list(gb)
    r = np.random.default_rng(0)
    vals = []
    for _ in range(args.nboot):
        pick = r.integers(0, len(keys), len(keys))
        vals.append(stat(np.concatenate([gb[keys[i]] for i in pick])))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


res = {"model": args.model, "tag": args.tag, "massive_coords_zeroed": MASSIVE, "D": D, "n_problems": len(uids), "n_positions": len(df), "H": H,
       "near_zero_rel_update_threshold": EPS_NEAR0,
       "E1_1": {"state_norm": [qs(df[f"hn{i}"]) for i in range(D + 1)],
                "rel_update": [qs(df[f"rel{i}"]) for i in range(D)],
                "rel_update_median_ci": [boot_median_ci(f"rel{i}") for i in range(D)],
                "near_zero_frac": [float((df[f"rel{i}"] < EPS_NEAR0).mean()) for i in range(D)],
                "monotone_decay_frac_from1": float(np.all(np.diff(df[[f"rel{i}" for i in range(1, D)]].to_numpy(),
                                                                  axis=1) <= 0, axis=1).mean()) if D >= 3 else None},
       "E1_2": {"cos_matrix_raw_mean": (Csum / Ccnt.clamp_min(1)).tolist(),
                "cos_matrix_centered_mean": (Csum_c / Ccnt_c.clamp_min(1)).tolist(),
                "neg_frac_matrix": (Cneg / Ccnt.clamp_min(1)).tolist(),
                "lag1_raw": [qs(df[f"cos{i}"]) for i in range(D - 1)],
                "lag1_centered_pooled": qs(cos_c_lag1.ravel()) if cos_c_lag1 is not None else None,
                "mean_update_energy_share_per_depth": (mean_share_num / mean_share_den).tolist(),
                "lag_profile_raw": [float(np.nanmean([float((Csum / Ccnt.clamp_min(1))[i, i + L])
                                                      for i in range(1, D - L)])) if D - L > 1 else None
                                    for L in range(1, D - 1)] if D >= 3 else None},
       "E1_3": {"kappa": [qs(df[f"kappa{i}"]) for i in range(D - 1)],
                "mag_ratio": [qs(df[f"mratio{i}"]) for i in range(D - 1)],
                "turn_deg": [qs(df[f"turn{i}"]) for i in range(D - 1)],
                "straightness_from0": qs(df["straight_from0"]) if "straight_from0" in df else None,
                "straightness_from1": qs(df["straight_from1"]) if "straight_from1" in df else None},
       "E1_4": {"per_token_effrank_from1": qs(df["effrank"]),
                "per_token_recon": {c: qs(df[c]) for c in df.columns if c.startswith("recon")},
                "update_top1_energy_from1": qs(df["upd_top1_energy"]) if "upd_top1_energy" in df else None,
                "pooled_update_subspace": pooled},
       "E1_5": {"klprev": [qs(df[f"klprev{i + 1}"]) for i in range(D)],
                "flip_rate": [float(df[f"flip{i + 1}"].mean()) for i in range(D)],
                "agree_ref": [float(df[f"agree{i}"].mean()) for i in range(D + 1)],
                "kl_ref": [qs(df[f"klref{i}"]) for i in range(D + 1)]}}

# change points on the median log relative-update profile (binary segmentation, D>=8 only)
if D >= 8:
    prof = np.log(np.array([np.nanmedian(df[f"rel{i}"]) for i in range(1, D)]))

    def best_split(y):
        best = (None, 0.0)
        tot_ss = ((y - y.mean()) ** 2).sum()
        for s in range(2, len(y) - 1):
            a, b = y[:s], y[s:]
            gain = tot_ss - ((a - a.mean()) ** 2).sum() - ((b - b.mean()) ** 2).sum()
            if gain > best[1]:
                best = (s, gain)
        return best, tot_ss

    cps, segs = [], [(0, len(prof))]
    for _ in range(3):
        cand = []
        for a, b in segs:
            (s, gain), tot_ss = best_split(prof[a:b]) if b - a >= 4 else ((None, 0), 0)
            if s is not None:
                cand.append((gain, a, b, a + s))
        if not cand:
            break
        gain, a, b, s = max(cand)
        if gain < 0.05 * ((prof - prof.mean()) ** 2).sum():
            break
        cps.append(s + 1)  # index in update numbering (update i maps h_i -> h_{i+1})
        segs = [x for x in segs if x != (a, b)] + [(a, s), (s, b)]
    res["E1_5"]["change_points_update_index"] = sorted(cps)
    res["E1_5"]["median_log_rel_profile_from1"] = prof.tolist()

# strata: key scalars by region / token type / difficulty / correctness
strata = {}
mid = max(1, D // 2)
for col in ["region", "ttype", "ds", "correct", "stratum"]:
    out = {}
    for key, g in df.groupby(col):
        if len(g) < 30:
            continue
        out[str(key)] = {"n_pos": int(len(g)), "n_prob": int(g["uid"].nunique()),
                         "rel_update_last": float(g[f"rel{D - 1}"].median()),
                         "rel_update_mid": float(g[f"rel{mid}"].median()),
                         "cos_lag1_mid": float(g[f"cos{min(mid, D - 2)}"].median()) if D >= 2 else None,
                         "agree_ref_mid": float(g[f"agree{mid}"].mean()),
                         "effrank": float(g["effrank"].median())}
    strata[col] = out
res["strata"] = strata

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({"D": D, "n_prob": len(uids), "n_pos": len(df),
                  "rel_update_median": [round(x["p50"], 4) for x in res["E1_1"]["rel_update"]],
                  "lag1_raw_median": [round(x["p50"], 3) for x in res["E1_2"]["lag1_raw"] if x],
                  "lag1_centered": res["E1_2"]["lag1_centered_pooled"] and round(res["E1_2"]["lag1_centered_pooled"]["p50"], 3),
                  "mean_share": [round(x, 3) for x in res["E1_2"]["mean_update_energy_share_per_depth"]],
                  "effrank": round(res["E1_4"]["per_token_effrank_from1"]["p50"], 2),
                  "pooled_eval": [round(x, 3) for x in pooled["eval_captured_update_pca"]],
                  "random": [round(x, 4) for x in pooled["eval_captured_random"]],
                  "agree_ref": [round(x, 3) for x in res["E1_5"]["agree_ref"]],
                  "flip": [round(x, 3) for x in res["E1_5"]["flip_rate"]],
                  "cps": res["E1_5"].get("change_points_update_index")}, indent=None))
