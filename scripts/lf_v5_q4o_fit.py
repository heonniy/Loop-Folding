"""lf_v5 Q4b: fit the Ouro two-round skip predictors p_k(h0, h1) ~ h_k (k = 2, 3) on serial P3 traces of the FIT docs
(lf_v5_roll 'd4:tr' dumps). Lightweight offline calibration (labelled fitted); the backbone is untouched.
Families (each predicts the residual h_k - h1):
  copy     p = h1                                       (parameter-free baseline, V4 '1:1/3:1')
  diag     p = h1 + a * d + b * h1 + c                  (per-dimension, d = h1 - h0)
  ridge    p = h1 + [d, h1] @ W + c                     (full H x 2H, ridge lambda picked on held-out fit docs)
  lowrank  ridge restricted to the top-r PCA directions of [d, h1] (r = 64, 256)
Held-out evaluation: docs are split by uid hash (80/20) inside the fit role; reported numbers are on the held-out 20%.
Writes a profile {"d4": {key: {"pred": {2: {...}, 3: {...}}}}} per (model, family) usable as 'd4:fit:...:<key>'.
python scripts/lf_v5_q4o_fit.py --model ouro14t --out $LF_RAW/lf_v5/profiles/ouro14t_d4pred.pt --json analysis/lf_v5/q4o_fit_ouro14t.json
"""
import argparse
import glob
import hashlib
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panels", default="nat,sol")
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--lams", default="1e-2,1e-1,1,10,100,1000")
a = ap.parse_args()
dev = "cuda"
X, U = [], []
for p in a.panels.split(","):
    for f in sorted(glob.glob(f"{a.raw}/lf_v5/q4o/{a.model}/{p}_fit/*/b*_dump.pt")):
        for r in torch.load(f, weights_only=False):
            X.append(r["x"].float())
            U += [f"{p}:{u}" for u in r["uid"]]
X = torch.cat(X, 1).to(dev)  # [5,n,H]
ho = torch.tensor([int(hashlib.sha256(u.encode()).hexdigest(), 16) % 5 == 0 for u in U], device=dev)
tr = ~ho
h0, h1 = X[0], X[1]
d = h1 - h0
n, H = h1.shape
print(f"{a.model}: tokens={n} heldout={int(ho.sum())} H={H}")
rel = lambda p, t: ((p - t).norm(dim=-1) / t.norm(dim=-1))  # noqa: E731
rms = lambda v: v.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
res = {"n": n, "heldout": int(ho.sum()), "fam": {}}
prof = {}


def ev(name, pk):
    out = {}
    for k in (2, 3, 4):
        t = X[k]
        p = pk[k]
        out[k] = {"rel": float(rel(p[ho], t[ho]).median()), "rel_mean": float(rel(p[ho], t[ho]).mean()),
                  "rel_retract": float(rel(p[ho] * rms(t[ho]) / rms(p[ho]), t[ho]).median())}
    res["fam"][name] = out
    print(f"  {name:12s} " + " ".join(f"h{k}: {v['rel']:.4f}" for k, v in out.items()))


ev("copy", {k: h1 for k in (2, 3, 4)})
ev("copy_h0", {k: h0 for k in (2, 3, 4)})
# diagonal least squares per dimension: target r = h_k - h1 on features (d, h1, 1)
P_diag, pk = {}, {}
for k in (2, 3, 4):
    r = X[k] - h1
    F = torch.stack([d, h1, torch.ones_like(d)], -1)[tr]  # [m,H,3]
    G = torch.einsum("mhi,mhj->hij", F, F) + 1e-3 * torch.eye(3, device=dev)
    b = torch.einsum("mhi,mh->hi", F, r[tr])
    w = torch.linalg.solve(G, b[..., None])[..., 0]  # [H,3]
    P_diag[k] = {"A": w[:, 0].cpu(), "B": w[:, 1].cpu(), "c": w[:, 2].cpu()}
    pk[k] = h1 + d * w[:, 0] + h1 * w[:, 1] + w[:, 2]
ev("diag", pk)
prof[f"{a.model}_diag"] = {"pred": P_diag}
# full ridge on [d, h1] (centred), lambda picked on an inner split of the training docs
Fm = torch.cat([d, h1], -1)
mu = Fm[tr].mean(0)
lam_best, P_ridge, pk = {}, {}, {}
inner = tr & (torch.arange(n, device=dev) % 7 != 0)
val = tr & (torch.arange(n, device=dev) % 7 == 0)
for k in (2, 3, 4):
    r = X[k] - h1
    rmu = r[tr].mean(0)
    best = None
    for lam in [float(x) for x in a.lams.split(",")]:
        Fi, ri = Fm[inner] - mu, r[inner] - rmu
        G = Fi.T @ Fi
        W = torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(2 * H, device=dev) / 100, Fi.T @ ri)
        e_ = float(rel(h1[val] + (Fm[val] - mu) @ W + rmu, X[k][val]).median())
        if best is None or e_ < best[0]:
            best = (e_, lam)
    lam = best[1]
    Ft, rt = Fm[tr] - mu, r[tr] - rmu
    G = Ft.T @ Ft
    W = torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(2 * H, device=dev) / 100, Ft.T @ rt)
    c = rmu - mu @ W
    P_ridge[k] = {"A": W[:H].cpu(), "B": W[H:].cpu(), "c": c.cpu()}
    lam_best[k] = lam
    pk[k] = h1 + Fm @ W + c
ev("ridge", pk)
res["ridge_lambda"] = lam_best
prof[f"{a.model}_ridge"] = {"pred": P_ridge}
for k in (2, 3, 4):
    P_ridge[k]["retract"] = False
prof[f"{a.model}_ridger"] = {"pred": {k: dict(v, retract=True) for k, v in P_ridge.items()}}
prof[f"{a.model}_diagr"] = {"pred": {k: dict(v, retract=True) for k, v in P_diag.items()}}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save({"d4": prof}, a.out)
os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
json.dump(res, open(a.json, "w"), indent=1)
print("saved", a.out, list(prof))
