"""lf_v5 Q4h offline: e-homotopy lanes. Lanes run the same last-map iteration with the injection scaled (e * alpha, alpha > 1
contracts faster, Q1) and are combined at round R; every state used is an ACTUAL evaluated state G_alpha^k(s0) of a
lane. Target: the native-start alpha=1 state h^{1}_32 (same map, same history). Error ||x - h32|| / ||h32||.
  serial          h^1_R (1 lane)
  lane[a]         h^a_R alone (a biased attractor)
  rich2[a]        Richardson extrapolation in alpha through (1, h^1_R) and (a, h^a_R): straight line evaluated at alpha=1 is
                  h^1_R itself, so the deployable version uses the converged-lane difference as a bias estimate:
                  x = h^a_R + (h^1_R - h^a_R) * w with a per-R scalar w fitted on the first half of the tokens (fitted)
  poly[a,b]       quadratic extrapolation in alpha through the lanes alpha=a,b,c > 1 back to alpha=1 (parameter-free)
  aaL             lane-Anderson over {h^1, h^a, ...} residuals (affine weights minimising the combined last residual)
  oracle span     best affine combination of the lanes' round-R states (ceiling, NOT deployable)
python scripts/lf_v5_q4h_offline.py --stores <dir,...> --out analysis/lf_v5/q4h_offline.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--stores", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--R", default="4,6,8,10,12,16")
args = ap.parse_args()
RS = [int(x) for x in args.R.split(",")]
rel = lambda x, t: (x - t).norm(dim=-1) / t.norm(dim=-1)  # noqa: E731


def affine(cols, tgt=None, res=None):
    """cols [M,n,H]; tgt given: least-squares affine weights to tgt (oracle); else res [M,n,H]: min ||sum c res||"""
    M = cols.shape[0]
    if tgt is not None:
        A = (cols[1:] - cols[:1]).permute(1, 2, 0)  # [n,H,M-1]
        b = (tgt - cols[0])[..., None]
        c = torch.linalg.lstsq(A, b).solution[..., 0]
        return cols[0] + torch.einsum("nhm,nm->nh", A, c)
    G = torch.einsum("inh,jnh->nij", res, res)
    G = G + 1e-8 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(M, dtype=G.dtype)
    z = torch.linalg.solve(G, torch.ones(G.shape[0], M, 1, dtype=G.dtype))[..., 0]
    c = z / z.sum(-1, keepdim=True)
    return torch.einsum("mn,mnh->nh", c.T, cols)


T = {}  # alpha -> list of [D+1,b,H] (s0 start)
for st in args.stores.split(","):
    for f in sorted(glob.glob(f"{st}/b*.pt")):
        for r in torch.load(f, weights_only=False)["recs"]:
            if "traj16" not in r:
                continue
            T.setdefault(1.0, []).append(r["traj16"][0].double())
            for m, v in r["trajm16"].items():
                if m.startswith("x"):
                    T.setdefault(float(m[1:]), []).append(v[0].double())
Tr = {a: torch.cat(v, 1) for a, v in T.items()}  # [D+1,n,H]
n = Tr[1.0].shape[1]
h32 = Tr[1.0][-1]
half = torch.arange(n) < n // 2
print(f"tokens={n} alphas={sorted(Tr)}")
out = {"n": n, "alphas": sorted(Tr), "R": {}}
up = [a for a in sorted(Tr) if a > 1]
for R in RS:
    o = {"serial": rel(Tr[1.0][R], h32), "serial_R+1": rel(Tr[1.0][R + 1], h32), "serial_R+2": rel(Tr[1.0][R + 2], h32)}
    for a in sorted(Tr):
        o[f"lane{a}"] = rel(Tr[a][R], h32)
        o[f"lane{a}_conv"] = rel(Tr[a][R], Tr[a][-1])  # distance to its own attractor
    for a in up:
        dlt = Tr[1.0][R] - Tr[a][R]
        x0 = Tr[a][R]
        # fitted scalar w on the first half (bias-corrected attractor), evaluated on the second half
        tgt = h32 - x0
        w = float((dlt[half] * tgt[half]).sum() / (dlt[half] * dlt[half]).sum())
        o[f"rich2_{a}"] = rel(x0 + w * dlt, h32)
        o[f"rich2_{a}_w"] = torch.full((n,), w)
        o[f"aaL_1_{a}"] = rel(affine(torch.stack([Tr[1.0][R], Tr[a][R]]), res=torch.stack([Tr[1.0][R] - Tr[1.0][R - 1], Tr[a][R] - Tr[a][R - 1]])), h32)
        o[f"orc_1_{a}"] = rel(affine(torch.stack([Tr[1.0][R], Tr[a][R]]), tgt=h32), h32)
    if len(up) >= 2:
        for (a, b_) in [(up[i], up[j]) for i in range(len(up)) for j in range(i + 1, len(up))][:4]:
            # linear extrapolation in alpha through two fast lanes back to alpha = 1 (parameter-free)
            x = Tr[a][R] + (1 - a) / (b_ - a) * (Tr[b_][R] - Tr[a][R])
            o[f"lin_{a}_{b_}"] = rel(x, h32)
    if len(up) >= 3:
        a, b_, c_ = up[:3]
        La = lambda x, p, q: (x - p) * (x - q)  # noqa: E731
        x = (Tr[a][R] * La(1, b_, c_) / La(a, b_, c_) + Tr[b_][R] * La(1, a, c_) / La(b_, a, c_) + Tr[c_][R] * La(1, a, b_) / La(c_, a, b_))
        o[f"quad_{a}_{b_}_{c_}"] = rel(x, h32)
        o["orc_all"] = rel(affine(torch.stack([Tr[q][R] for q in sorted(Tr)]), tgt=h32), h32)
    sel = ~half
    out["R"][R] = {k: {"med": float(v[sel].median()), "mean": float(v[sel].mean())} for k, v in o.items()}
    print(f"R={R:2d} " + " ".join(f"{k}={v['med']:.4f}" for k, v in out["R"][R].items() if not k.endswith("_w")))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
