"""lf_v5 Q4a offline: how much of the depth-32 state can parallel lanes recover at a fixed number of rounds?

Input: lf_v5_htrace stores (fp16 trajectories of the orig-e rows from three starts s0 / s0b / pf under one fixed history).
Every quantity below is computed from ACTUAL evaluated states h^m_k = G^k(start_m) (m = lane); nothing is extrapolated from
the target. Target: the native-start same-map state h^s0_32. Error: ||x - h32|| / ||h32||.
At R rounds (R sequential backbone calls) a method may use every state with k <= R of every lane it runs:
  serial         h^s0_R                                    (1 lane)
  avg{2,3}       mean_m h^m_R                              (2 / 3 lanes from distinct starts, equal weights)
  aaL{2,3}       lane-Anderson: c = argmin ||sum_m c_m (h^m_R - h^m_{R-1})||, sum c = 1; x = sum_m c_m h^m_R
  aaT{m}         time-Anderson on the s0 lane: last m+1 iterates (serial, no extra lane)
  aaLT           lanes x time: all residual columns of 3 lanes and the last 2 steps
  oracle span    best affine combination of {h^m_R} (lanes) or {h^m_k, k in R-2..R} in the least-squares sense to h32
                 (ceiling of what any combination of the available states can do; NOT deployable)
  error corr     cos(h^a_R - h32, h^b_R - h32) between lanes (0 -> independent errors: averaging can help ~sqrt(M))
  step align     cos(u_k, u_{k+1}) of the s0 lane (straight-line convergence -> scalar Aitken extrapolation would work)
  aitken         h_R + rho/(1-rho) u_{R-1} with rho fitted per token from ||u_R||/||u_{R-1}|| (serial, terminal)
Outputs a JSON table (median and mean over analysed tokens, per R) and prints a compact summary.
python scripts/lf_v5_q4a_offline.py --stores <dir,...> --out analysis/lf_v5/q4a_offline.json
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
ap.add_argument("--R", default="4,6,8,10,12,14,16")
args = ap.parse_args()
RS = [int(x) for x in args.R.split(",")]


def rel(x, t):
    return (x - t).norm(dim=-1) / t.norm(dim=-1)


def aff_ls(cols, R):
    """min || sum c_j cols_j || s.t. sum c = 1 (cols [n,b,H]) -> c [n,b] (ridge-regularised Anderson)"""
    n = cols.shape[0]
    Gm = torch.einsum("ibh,jbh->bij", cols, cols)  # [b,n,n]
    Gm = Gm + 1e-8 * Gm.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(n, dtype=Gm.dtype, device=Gm.device)
    one = torch.ones(Gm.shape[0], n, 1, dtype=Gm.dtype, device=Gm.device)
    z = torch.linalg.solve(Gm, one)[..., 0]
    return (z / z.sum(-1, keepdim=True)).T


def oracle(states, t):
    """best affine combination of states [n,b,H] approximating t [b,H] (least squares, sum c = 1)"""
    base = states[-1]
    Dm = (states[:-1] - base[None])  # [n-1,b,H]
    if Dm.shape[0] == 0:
        return base
    A = Dm.permute(1, 2, 0)  # [b,H,n-1]
    y = (t - base)[..., None]
    c = torch.linalg.lstsq(A, y).solution  # [b,n-1,1]
    return base + (A @ c)[..., 0]


res = {}
nt = 0
for st in args.stores.split(","):
    for fn in sorted(glob.glob(os.path.join(st, "b*.pt"))):
        z = torch.load(fn, map_location="cpu", weights_only=False)
        for r in z["recs"]:
            if "traj16" not in r:
                continue
            Tr = r["traj16"].double()  # [3,D+1,b,H] starts s0, s0b, pf
            w = torch.as_tensor(r["w"]).bool()
            Tr = Tr[:, :, w]
            if Tr.shape[2] == 0:
                continue
            nt += Tr.shape[2]
            h32 = Tr[0, -1]
            for R in RS:
                o = res.setdefault(R, {})

                def put(k, v):
                    o.setdefault(k, []).append(v.numpy())
                L = Tr[:, R]  # [3,b,H]
                put("serial", rel(L[0], h32))
                put("serial_R+1", rel(Tr[0, R + 1], h32))
                put("serial_R+2", rel(Tr[0, R + 2], h32))
                put("avg2", rel(L[:2].mean(0), h32))
                put("avg3", rel(L.mean(0), h32))
                put("lane_s0b", rel(L[1], h32))
                put("lane_pf", rel(L[2], h32))
                for nl, nm in ((2, "aaL2"), (3, "aaL3")):
                    c = aff_ls(Tr[:nl, R] - Tr[:nl, R - 1], R)  # residual columns
                    put(nm, rel(torch.einsum("nb,nbh->bh", c, Tr[:nl, R]), h32))
                for m in (2, 3):
                    cols = torch.stack([Tr[0, R - j] - Tr[0, R - j - 1] for j in range(m)])
                    c = aff_ls(cols, R)
                    put(f"aaT{m}", rel(torch.einsum("nb,nbh->bh", c, torch.stack([Tr[0, R - j] for j in range(m)])), h32))
                cols = torch.stack([Tr[q, R - j] - Tr[q, R - j - 1] for q in range(3) for j in range(2)])
                stt = torch.stack([Tr[q, R - j] for q in range(3) for j in range(2)])
                c = aff_ls(cols, R)
                put("aaLT", rel(torch.einsum("nb,nbh->bh", c, stt), h32))
                put("orc_lanes3", rel(oracle(L, h32), h32))
                put("orc_lanes2", rel(oracle(L[:2], h32), h32))
                put("orc_time3", rel(oracle(torch.stack([Tr[0, R - 2], Tr[0, R - 1], Tr[0, R]]), h32), h32))
                put("orc_lanes3_time3", rel(oracle(torch.stack([Tr[q, R - j] for q in range(3) for j in range(3)]), h32), h32))
                ea, eb, ep = L[0] - h32, L[1] - h32, L[2] - h32
                put("errcos_s0_s0b", torch.nn.functional.cosine_similarity(ea, eb, dim=-1))
                put("errcos_s0_pf", torch.nn.functional.cosine_similarity(ea, ep, dim=-1))
                u1, u0 = Tr[0, R] - Tr[0, R - 1], Tr[0, R - 1] - Tr[0, R - 2]
                put("step_align", torch.nn.functional.cosine_similarity(u1, u0, dim=-1))
                rho = (u1.norm(dim=-1) / u0.norm(dim=-1)).clamp(0, 0.95)
                put("aitken", rel(Tr[0, R] + (rho / (1 - rho))[:, None] * u1, h32))
                put("rho_obs", rho)
summ = {}
for R, o in res.items():
    summ[R] = {k: {"median": float(np.median(np.concatenate(v))), "mean": float(np.mean(np.concatenate(v)))} for k, v in o.items()}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump({"tokens": nt, "stores": args.stores.split(","), "R": summ}, open(args.out, "w"), indent=1)
keys = ["serial", "serial_R+1", "serial_R+2", "avg2", "avg3", "aaL2", "aaL3", "aaT2", "aaT3", "aaLT", "aitken", "orc_lanes3",
        "orc_time3", "orc_lanes3_time3", "lane_pf", "errcos_s0_s0b", "errcos_s0_pf", "step_align", "rho_obs"]
print("tokens", nt)
print("R    " + " ".join(f"{k[:11]:>11s}" for k in keys))
for R in RS:
    print(f"{R:<4d} " + " ".join(f"{summ[R][k]['median']:11.4f}" for k in keys))
