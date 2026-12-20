"""lf_v5 Q4b: fitted TERMINAL readouts of the Ouro depth-4 state from the actual lane responses a two-round executor
computes (lf_v5_roll 'd4:trx' dumps on FIT docs). Terminal correction: no actual F is evaluated at the corrected state.
State slots in a dump: 0..4 = serial h0..h4 (P3 map), 5 = F1(h0), 6 = F3(h0), 7 = F3(h1).
Feature sets (what each executor has after its two rounds):
  L2   {h1, h2, F3(h1)}                       R1: F0(h0); R2: F1(h1), F3(h1)         (2 + 2 evals... live 3)
  L3   {h0, h1, h2, F3(h1)}                   same lanes, plus the input
  L5   {h0, h1, F1(h0), F3(h0), h2, F3(h1)}   R1: F0, F1, F3 on h0; R2: F1, F3 on h1   (live 5)
Readouts: 'scal' global affine weights per slot (few parameters), 'diag' per-dimension weights per slot, 'ridge' full
linear map on [h2, F3(h1)] (2H x H). Retraction to the RMS of F3(h1) is applied to every readout ('r' suffix, Ouro states
are output-normalised). Held-out docs (uid hash 20%) give the reported errors.
python scripts/lf_v5_q4x_fit.py --model ouro14t --out $LF_RAW/lf_v5/profiles/ouro14t_d4cmb.pt --json analysis/lf_v5/q4x_fit_ouro14t.json
"""
import argparse
import glob
import hashlib
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
a = ap.parse_args()
dev = "cuda"
X, U = [], []
for p in ("nat", "sol"):
    for f in sorted(glob.glob(f"{a.raw}/lf_v5/q4x/{a.model}/{p}_fit/*/b*_dump.pt")):
        for r in torch.load(f, weights_only=False):
            X.append(r["x"].float())
            U += [f"{p}:{u}" for u in r["uid"]]
X = torch.cat(X, 1).to(dev)  # [8,n,H]
n, H = X.shape[1:]
ho = torch.tensor([int(hashlib.sha256(u.encode()).hexdigest(), 16) % 5 == 0 for u in U], device=dev)
tr = ~ho
t = X[4]
rel = lambda p: ((p - t).norm(dim=-1) / t.norm(dim=-1))[ho]  # noqa: E731
rms = lambda v: v.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
ret = lambda p, ref: p * rms(ref) / rms(p)  # noqa: E731
SETS = {"L2": [1, 2, 7], "L3": [0, 1, 2, 7], "L5": [0, 1, 5, 6, 2, 7]}
res, prof = {"n": n, "heldout": int(ho.sum())}, {}
print(f"{a.model}: n={n} heldout={int(ho.sum())}")
for nm, k in (("y4=F3(h1)", 7), ("h2", 2), ("h3", 3), ("F3(h0)", 6), ("F1(h0)", 5), ("h1", 1)):
    res[nm] = float(rel(X[k]).median())
    print(f"  base {nm:10s} {res[nm]:.4f}")
for sn, sl in SETS.items():
    S = X[sl]  # [m,n,H]
    m = len(sl)
    # scal: global affine weights (sum free) + bias vector
    F = S.permute(1, 2, 0).reshape(-1, m)[tr.repeat_interleave(H)]
    w = torch.linalg.lstsq(torch.cat([F, torch.ones(F.shape[0], 1, device=dev)], 1), t[tr].reshape(-1, 1)).solution[:, 0]
    p = torch.einsum("m,mnh->nh", w[:m], S) + w[m]
    res[f"{sn}_scal"] = float(rel(p).median())
    res[f"{sn}_scalr"] = float(rel(ret(p, X[7])).median())
    prof[f"{a.model}_{sn}_scal"] = {"cmb": {"slots": sl, "w": w[:m].cpu(), "b": w[m].expand(H).cpu().clone()}}
    # diag: per-dimension weights
    Fd = torch.cat([S.permute(1, 2, 0), torch.ones(n, H, 1, device=dev)], -1)[tr]  # [n',H,m+1]
    G = torch.einsum("nhi,nhj->hij", Fd, Fd) + 1e-3 * torch.eye(m + 1, device=dev)
    W = torch.linalg.solve(G, torch.einsum("nhi,nh->hi", Fd, t[tr])[..., None])[..., 0]  # [H,m+1]
    p = torch.einsum("hm,mnh->nh", W[:, :m], S) + W[:, m]
    res[f"{sn}_diag"] = float(rel(p).median())
    res[f"{sn}_diagr"] = float(rel(ret(p, X[7])).median())
    prof[f"{a.model}_{sn}_diag"] = {"cmb": {"slots": sl, "wd": W[:, :m].T.cpu().contiguous(), "b": W[:, m].cpu()}}
    print(f"  {sn}: scal={res[f'{sn}_scal']:.4f} (r {res[f'{sn}_scalr']:.4f}) diag={res[f'{sn}_diag']:.4f} (r {res[f'{sn}_diagr']:.4f}) w={[round(x, 3) for x in w.tolist()]}")
# ridge on [h2, F3(h1)] -> h4 (residual from F3(h1)), lambda on an inner split
Fm = torch.cat([X[2], X[7]], -1)
r = t - X[7]
mu, rmu = Fm[tr].mean(0), r[tr].mean(0)
inner = tr & (torch.arange(n, device=dev) % 7 != 0)
val = tr & (torch.arange(n, device=dev) % 7 == 0)
best = None
for lam in (1e-1, 1, 10, 100, 1000):
    Fi = Fm[inner] - mu
    G = Fi.T @ Fi
    W = torch.linalg.solve(G + lam * G.diagonal().mean() / 100 * torch.eye(2 * H, device=dev), Fi.T @ (r[inner] - rmu))
    e_ = float((((Fm[val] - mu) @ W + rmu + X[7][val] - t[val]).norm(dim=-1) / t[val].norm(dim=-1)).median())
    best = (e_, lam) if best is None or e_ < best[0] else best
Ft = Fm[tr] - mu
G = Ft.T @ Ft
W = torch.linalg.solve(G + best[1] * G.diagonal().mean() / 100 * torch.eye(2 * H, device=dev), Ft.T @ (r[tr] - rmu))
p = X[7] + (Fm - mu) @ W + rmu
res["ridge"] = float(rel(p).median())
res["ridger"] = float(rel(ret(p, X[7])).median())
res["ridge_lambda"] = best[1]
prof[f"{a.model}_ridge"] = {"cmb": {"slots": [2, 7], "W": W.cpu(), "b": (rmu - mu @ W).cpu(), "base": 7}}
print(f"  ridge[h2,F3(h1)] = {res['ridge']:.4f} (r {res['ridger']:.4f}) lambda={best[1]}")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save({"d4": prof}, a.out)
json.dump(res, open(a.json, "w"), indent=1)
print("saved", a.out, list(prof))
