"""corrop-v4 B3/A2: fit adapter-aware linear operators A_i(d) = sum_f c[i, mbin, f] feat_f(d) on actual paired
(d, T) from corrop_v4_huginn_probe raw stores (per-pair normalized least squares, ridge), depth pooling +-pool, m bins.
Writes a profile {"ops": {name: {"cls": "WhdOp", "kwargs": {...}}}} (raw store, not Git) + a JSON report with the
2-fold (problem-group) heldout relative vector error of every op vs Jacobi (=1).

python analysis/corrop_v4_fit_whd.py --store DIR [DIR ...] --profile_out $LF_RAW/corrop/v4/profiles/huginn_whd_dev.pt \
   --report results/corrop_v4/B/fit_whd_dev.json
"""
import argparse
import glob
import hashlib
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--profile_out", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--D", type=int, default=32)
ap.add_argument("--pool", type=int, default=2, help="depth pooling half-width")
ap.add_argument("--mcuts", default="0.1")
ap.add_argument("--ridge", type=float, default=1e-4)
args = ap.parse_args()
MC = [float(v) for v in args.mcuts.split(",")]
FEATS = {"whd": ["d", "Whd"], "whdu": ["d", "Whd", "Pu"], "scal": ["d"], "whd0": ["Whd"]}
rows, raws = [], []
for st in args.store:
    for f in sorted(glob.glob(f"{st}/rows/*.jsonl")):
        rr = [json.loads(l) for l in open(f)]
        if not rr:
            continue
        V = torch.load(f"{st}/vectors/{rr[0]['uid'].replace('/', '_')}.pt")
        if V.get("raw") is None:
            continue
        r0 = len(raws)
        raws += list(V["raw"])
        for r in rr:
            if "ri" in r:
                r["ri"] += r0
                rows.append(r)
R = torch.stack(raws).float()  # [N,6,H]: d, T, u, x, Whd, e
ri = torch.tensor([r["ri"] for r in rows])
dvec, Tvec, uvec, Wvec = R[ri, 0].double(), R[ri, 1].double(), R[ri, 2].double(), R[ri, 4].double()
dep = torch.tensor([r["i"] for r in rows])
m = torch.tensor([r["m"] for r in rows], dtype=torch.double)
mb = sum((m >= c).long() for c in MC)
groups = sorted({r["group"] for r in rows})
fold = torch.tensor([groups.index(r["group"]) % 2 for r in rows])
Pu = uvec * ((uvec * dvec).sum(1, keepdim=True) / (uvec * uvec).sum(1, keepdim=True).clamp_min(1e-300))
FV = {"d": dvec, "Whd": Wvec, "Pu": Pu}
TT = (Tvec * Tvec).sum(1)
w = 1.0 / TT.clamp_min(1e-300)


def fit(sel, feats):
    X = torch.stack([FV[f][sel] for f in feats], 1)  # [n,F,H]
    A = torch.einsum("nfh,ngh,n->fg", X, X, w[sel])
    b = torch.einsum("nfh,nh,n->f", X, Tvec[sel], w[sel])
    return torch.linalg.solve(A + args.ridge * A.diagonal().mean() * torch.eye(len(feats), dtype=A.dtype), b)


def err(sel, feats, c):
    X = torch.stack([FV[f][sel] for f in feats], 1)
    That = torch.einsum("f,nfh->nh", c, X)
    return ((That - Tvec[sel]).norm(dim=1) / Tvec[sel].norm(dim=1))


prof, rep = {"ops": {}}, {"n_pairs": len(rows), "groups": len(groups), "mcuts": MC, "pool": args.pool, "ops": {}}
for name, feats in FEATS.items():
    coef = torch.zeros(args.D, len(MC) + 1, len(feats))
    held = torch.full((len(rows),), float("nan"), dtype=torch.double)
    for i in range(args.D):
        for b in range(len(MC) + 1):
            near = ((dep - i).abs() <= args.pool) & (mb == b)
            if near.sum() >= 4 * len(feats):
                coef[i, b] = fit(near, feats).float()
            for f_ in (0, 1):
                tr = near & (fold != f_)
                te = (dep == i) & (mb == b) & (fold == f_)
                if te.sum() and tr.sum() >= 4 * len(feats):
                    held[te] = err(te, feats, fit(tr, feats))
    late = (dep >= 16) & (m < 0.1)
    rep["ops"][name] = {"feats": feats,
                        "heldout_rel_err_all": float(held[torch.isfinite(held)].mean()),
                        "heldout_rel_err_late_small_m": float(held[late & torch.isfinite(held)].mean()),
                        "heldout_rel_err_large_m": float(held[(m >= 0.1) & torch.isfinite(held)].mean()),
                        "coef_mean_by_mbin": coef.mean(0).tolist()}
    prof["ops"][name] = {"cls": "WhdOp", "kwargs": {"coef": coef, "feats": feats, "mcuts": MC, "name": name}}
os.makedirs(os.path.dirname(args.profile_out), exist_ok=True)
torch.save(prof, args.profile_out)
rep["profile_sha256"] = hashlib.sha256(open(args.profile_out, "rb").read()).hexdigest()
os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
json.dump(rep, open(args.report, "w"), indent=1)
for k, v in rep["ops"].items():
    print(f"{k:6s} all {v['heldout_rel_err_all']:.4f} late {v['heldout_rel_err_late_small_m']:.4f} "
          f"large-m {v['heldout_rel_err_large_m']:.4f} coef(mbin) {[[round(x, 3) for x in r] for r in v['coef_mean_by_mbin']]}")
