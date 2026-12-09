"""corrop-v5 O2: fit the low-rank terminal K/V correction map (tcorr lkv<r>) of an Ouro checkpoint.

Data: corrop_v5_replay --oracle_diag 1 --dump_dkv 1 stores (fit split only): per token delta = x_new - x_old (committed
terminal input minus the input of the terminal's last evaluation) and the PRE-RoPE per-layer change of K and V between
the offline exact terminal bank (F_{D-1}(x_new), charged, never online) and the stale bank. Per layer l a ridge map
W_l: delta -> [dk_l, dv_l] is fitted, then reduced-rank (top-R right singular directions of the fitted values):
W_l ~= U_l B_l, U_l = W_l V_R [H, R], B_l = V_R^T [R, 2*nkv*hd]; ranks r <= R use the leading columns.
Report: 2-fold (problem group) heldout relative error ||Y - delta W||/||Y|| per rank (1.0 = stale, no correction).

python analysis/corrop_v5_fit_lkv.py --store DIR [DIR..] --out $LF_RAW/corrop/v5/profiles/ouro14t_lkv.pt \
   --report results/corrop_v5/O2/lkv_fit_ouro14t.json
"""
import argparse
import glob
import hashlib
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--R", type=int, default=64)
ap.add_argument("--ridge", type=float, default=1e-3)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
X, Y, G, ITEM = [], [], [], []
for st in args.store:
    for f in sorted(glob.glob(f"{st}/vectors/*.pt")):
        v = torch.load(f)
        X.append(v["delta"].float())
        Y.append(v["dkv"].float())
        g = os.path.basename(f)
        G += [g] * v["delta"].shape[0]
        ITEM += [it for it, _, _ in v["items"]]
X = torch.cat(X).to(dev)            # [N, H]
Y = torch.cat(Y).to(dev)            # [N, L, 2*nkv*hd]
N, H = X.shape
L, O = Y.shape[1], Y.shape[2]
groups = sorted(set(G))
fold = torch.tensor([groups.index(g) % 2 for g in G], device=dev)
ranks = [r for r in (8, 16, 32, 64) if r <= args.R]


def fit(sel):
    Xs = X[sel]
    A = Xs.T @ Xs
    A = A + args.ridge * A.diagonal().mean() * torch.eye(H, device=dev)
    Ainv = torch.linalg.inv(A)
    U, B = [], []
    for l in range(L):
        W = Ainv @ (Xs.T @ Y[sel, l])          # [H, O]
        Yh = Xs @ W
        _, _, Vh = torch.linalg.svd(Yh, full_matrices=False)
        Vr = Vh[: args.R].T                    # [O, R]
        U.append(W @ Vr)
        B.append(Vr.T)
    return torch.stack(U), torch.stack(B)      # [L, H, R], [L, R, O]


def heldout(U, B, sel, r):
    Yh = torch.einsum("nh,lhr,lro->nlo", X[sel], U[:, :, :r], B[:, :r])
    num = (Yh - Y[sel]).pow(2).sum((0, 2))
    den = Y[sel].pow(2).sum((0, 2))
    return (num / den).sqrt()                  # per layer


rep = {"n_tokens": N, "groups": len(groups), "H": H, "L": L, "O": O, "R": args.R, "ridge": args.ridge,
       "items": sorted(set(ITEM)), "heldout_rel_err": {}}
acc = {r: torch.zeros(2, L, device=dev) for r in ranks}
for f_ in (0, 1):
    U, B = fit(fold != f_)
    te = fold == f_
    den = Y[te].pow(2).sum((0, 2))
    for r in ranks:
        Yh = torch.einsum("nh,lhr,lro->nlo", X[te], U[:, :, :r], B[:, :r])
        acc[r][0] += (Yh - Y[te]).pow(2).sum((0, 2))
        acc[r][1] += den
for r in ranks:
    e = (acc[r][0] / acc[r][1]).sqrt()
    tot = float((acc[r][0].sum() / acc[r][1].sum()).sqrt())
    rep["heldout_rel_err"][r] = {"all_layers": tot, "per_layer": [round(float(x), 4) for x in e]}
    print(f"rank {r:3d}: heldout rel err all-layer {tot:.4f}  layer0 {float(e[0]):.4f} last {float(e[-1]):.4f}")
U, B = fit(torch.ones(N, dtype=torch.bool, device=dev))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save({"U": U.cpu(), "B": B.cpu(), "R": args.R, "ridge": args.ridge, "n_tokens": N}, args.out)
rep["profile_sha256"] = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
rep["cost_macs_per_token"] = {r: L * (H * r + r * O) for r in ranks}
os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
json.dump(rep, open(args.report, "w"), indent=1)
