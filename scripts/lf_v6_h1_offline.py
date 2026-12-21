"""lf_v6 H1 offline lane geometry (Huginn): dumps of the six-start lane run (waveH1: lanes s0, pf, pf2, pfb, s0b, mix after
R-1 rounds, committed by their aaL combination, with the same-map sequential reference of the same token under the same
history). Dump rows: Xp[0:6] (last lane-round inputs), Y[6:12] (outputs), x_comb 12, final 13, ref final 14, ref x31 15;
'nat' = native full-depth per-loop states.

Per token and lane subset S (all combine lane OUTPUTS):
  err_lane   ||Y_m - T|| / ||T||, T = same-map sequential final (the fixed point the lanes approach)
  aaL        affine weights minimising the combined last residual (V5 runtime rule) -> ||sum c Y - T|| / ||T||
  oracle     affine weights minimising ||sum c Y - T|| (diagnostic ceiling of output combination)
  geometry   cos(e_s0, e_pf), common / complementary error energy, residual-error alignment cos(r_m, e_m),
             corr(||r_m||, ||e_m||) over tokens (is the residual an honest error proxy?)
Bins (predeclared): token position quartile, residual-norm quartile of the s0 lane.
python scripts/lf_v6_h1_offline.py --exp h1 --out analysis/lf_v6/h1_lanes.json
"""
import argparse
import glob
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="h1")
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ["LF_RAW"]
LN = ["s0", "pf", "pf2", "pfb", "s0b", "mix"]
SUBS = [("s0",), ("pf",), ("s0", "pf"), ("s0", "pf2"), ("s0", "pfb"), ("s0", "s0b"), ("s0", "mix"), ("pf", "pf2"),
        ("s0", "pf", "pf2"), ("s0", "pf", "pfb"), ("s0", "s0b", "pf"), tuple(LN)]


def affine(Rm, lam=1e-8):
    M = Rm.shape[0]
    G = torch.einsum("ibh,jbh->bij", Rm.double(), Rm.double())
    G = G + lam * G.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-30)[:, None, None] * torch.eye(M, dtype=G.dtype, device=G.device)
    z = torch.linalg.solve(G, torch.ones(G.shape[0], M, 1, dtype=G.dtype, device=G.device))[..., 0]
    return (z / z.sum(-1, keepdim=True)).T.float()


res = {}
for d in sorted(glob.glob(f"{RAW}/lf_v6/{args.exp}/huginn/*/h1_huginn_d6_*")):
    tag = os.path.basename(d)
    rows, ks = [], []
    for f in sorted(glob.glob(f"{d}/b*_dump.pt")):
        for r in torch.load(f, weights_only=False):
            rows.append(torch.cat([r["x"].float(), r["nat"][-1:].float()], 0))
            ks += [r["k"]] * r["x"].shape[1]
    if not rows:
        continue
    X = torch.cat(rows, 1).cuda()  # [17,n,H]
    k = torch.tensor(ks, device=X.device)
    Xp, Y, xc, fin, T, T31, NAT = X[0:6], X[6:12], X[12], X[13], X[14], X[15], X[16]
    n = X.shape[1]
    Tn = T.norm(dim=-1)
    E = Y - T[None]
    Rr = Y - Xp
    out = {"n": n, "lane_err": {LN[m]: float((E[m].norm(dim=-1) / Tn).mean()) for m in range(6)},
           "lane_res": {LN[m]: float((Rr[m].norm(dim=-1) / Tn).mean()) for m in range(6)},
           "ref_vs_native": float(((T - NAT).norm(dim=-1) / NAT.norm(dim=-1)).mean()),
           "committed_x_err": float(((xc - T).norm(dim=-1) / Tn).mean()),
           "committed_final_err": float(((fin - T).norm(dim=-1) / Tn).mean())}
    e0, e1 = E[0], E[1]
    out["cos_e_s0_pf"] = float(torch.nn.functional.cosine_similarity(e0, e1, dim=-1).mean())
    u = (e0 + e1) / 2
    out["common_energy_frac"] = float((u.pow(2).sum(-1) / ((e0.pow(2).sum(-1) + e1.pow(2).sum(-1)) / 2)).mean())
    out["cos_r_e"] = {LN[m]: float(torch.nn.functional.cosine_similarity(Rr[m], E[m], dim=-1).mean()) for m in range(6)}
    out["corr_rnorm_enorm"] = {LN[m]: float(torch.corrcoef(torch.stack([Rr[m].norm(dim=-1), E[m].norm(dim=-1)]))[0, 1]) for m in range(6)}
    sub = {}
    for S in SUBS:
        ix = [LN.index(s) for s in S]
        if len(ix) == 1:
            ea = eo = E[ix[0]].norm(dim=-1) / Tn
            ca = None
        else:
            ca = affine(Rr[ix])
            xa = torch.einsum("mb,mbh->bh", ca, Y[ix])
            co = affine(Y[ix] - T[None])
            xo = torch.einsum("mb,mbh->bh", co, Y[ix])
            ea, eo = (xa - T).norm(dim=-1) / Tn, (xo - T).norm(dim=-1) / Tn
        rec = {"aaL": float(ea.mean()), "oracle": float(eo.mean()), "aaL_p95": float(ea.quantile(0.95))}
        if ca is not None:
            rec["w_aaL_mean"] = [float(x) for x in ca.mean(1)]
            rec["w_aaL_negfrac"] = float((ca.min(0).values < 0).float().mean())
            rec["w_oracle_mean"] = [float(x) for x in co.mean(1)]
        sub["+".join(S)] = rec
    out["subsets"] = sub
    # predeclared bins: position quartile, s0 residual quartile; s0+pf aaL gain over s0 alone (hidden error ratio)
    ix = [0, 1]
    ca = affine(Rr[ix])
    ea = (torch.einsum("mb,mbh->bh", ca, Y[ix]) - T).norm(dim=-1)
    e0n = E[0].norm(dim=-1)
    bins = {}
    for nm, v in (("pos", k.float()), ("res_s0", Rr[0].norm(dim=-1) / Tn)):
        q = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75], device=v.device))
        b = torch.bucketize(v, q)
        bins[nm] = [{"n": int((b == i).sum()), "ratio_pair_vs_s0": float(ea[b == i].pow(2).sum() / e0n[b == i].pow(2).sum())} for i in range(4)]
    bins["first_token"] = {"n": int((k == 0).sum()), "ratio_pair_vs_s0": float(ea[k == 0].pow(2).sum() / e0n[k == 0].pow(2).sum()) if (k == 0).any() else None}
    out["bins"] = bins
    res[tag] = out
    print(tag, n, "lane_err", {a: round(b, 3) for a, b in out["lane_err"].items()}, "cos(e_s0,e_pf)", round(out["cos_e_s0_pf"], 3),
          "common", round(out["common_energy_frac"], 3))
    for s_, r_ in sub.items():
        print(f"   {s_:24s} aaL {r_['aaL']:.4f} oracle {r_['oracle']:.4f}" + (f" w_aaL {[round(x, 2) for x in r_['w_aaL_mean']]} neg {r_['w_aaL_negfrac']:.2f}" if "w_aaL_mean" in r_ else ""))
    print("   bins", json.dumps(bins))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
