"""lf_v6 Ouro post-R2 direction-aware final corrector, offline (teacher dumps of 'cd': rows 0 h0, 1 h1, 2 a10=F1(h0),
3 a30=F3(h0), 4 h2=F1(h1), 5 y3=F3(h1), 6 y4 (= final of c), 13..17 same-history sequential x0..x4).
Question: after R2 the backbone response y4 - h1 is observed (cos with h3 - h1 = 0.85 in the span analysis). How much of the
final-state error e = x4 - y4 lies in a few OBSERVED directions, and can a fitted handful of scalars (not a network) capture it?
  oracle1   per-token best multiple of d1 = y4 - h1               (1-D ceiling)
  oracleK   per-token least squares on {y4-h1, h2-h1, y4-h2, a30-h0, a10-h0, y4-a30 (secant F3), h2-a10 (secant F1)}  (span ceiling)
  globalK   ONE coefficient vector for all tokens fitted on train docs (held-out docs reported), + retraction to rms of y4
reported as ||y4' - x4|| / ||y4 - x4|| (1 = no gain) and the parallel / orthogonal split of the residual error.
python scripts/lf_v6_o2_post.py --model ouro14t --out analysis/lf_v6/o2_post_ouro14t.json
"""
import argparse
import glob
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
RAW = os.environ["LF_RAW"]
res = {}
for d in sorted(glob.glob(f"{RAW}/lf_v6/gate/{a.model}/*_fit/g_cd_*")):
    dn = sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)
    h = os.path.basename(dn[-1])[5:-5]
    rows, uid = [], []
    for f in sorted(glob.glob(f"{d}/b*_{h}_dump.pt")):
        for r in torch.load(f, weights_only=False):
            rows.append(r["x"])
            uid += list(r["uid"])
    X = torch.cat(rows, 1).float().cuda()
    U = sorted(set(uid))
    te = torch.tensor([U.index(u) % 4 == 0 for u in uid], device=X.device)  # 25% of docs held out
    h0, h1, a10, a30, h2, y4, x4 = X[0], X[1], X[2], X[3], X[4], X[6], X[17]
    e = x4 - y4
    en = e.norm(dim=-1)
    D = torch.stack([y4 - h1, h2 - h1, y4 - h2, a30 - h0, a10 - h0, y4 - a30, h2 - a10], -1)  # [n,H,7]; last two = secant responses
    out0 = {"cos_e": {nm: float(torch.nn.functional.cosine_similarity(x4 - y4, D[..., i], dim=-1).abs().mean()) for i, nm in enumerate(
        ["y4-h1", "h2-h1", "y4-h2", "a30-h0", "a10-h0", "y4-a30", "h2-a10"])}}
    out = {**out0, "n": int(X.shape[1]), "c_rel_err": float((en / x4.norm(dim=-1)).mean())}
    d1 = D[..., 0]
    g1 = (e * d1).sum(-1) / d1.pow(2).sum(-1).clamp_min(1e-9)
    out["oracle1"] = float(((e - g1[:, None] * d1).norm(dim=-1) / en).mean())
    out["oracle1_gamma_median"] = float(g1.median())
    G = torch.linalg.lstsq(D, e[..., None]).solution  # [n,5,1]
    out["oracleK"] = float(((e[..., None] - D @ G)[..., 0].norm(dim=-1) / en).mean())
    for nm, cols in (("global1", [0]), ("global2", [0, 1]), ("globalK", [0, 1, 2, 3, 4, 5, 6]), ("secant", [5, 6])):
        Dc = D[..., cols]
        A = torch.einsum("nhi,nhj->ij", Dc[~te], Dc[~te])
        b = torch.einsum("nhi,nh->i", Dc[~te], e[~te])
        c = torch.linalg.solve(A + 1e-6 * A.diagonal().mean() * torch.eye(len(cols), device=A.device), b)
        y = y4 + (Dc @ c)
        y = y * (y4.norm(dim=-1) / y.norm(dim=-1))[:, None]  # retraction (keep the deployed norm)
        r = y - x4
        out[nm] = {"coef": [float(v) for v in c], "heldout_rel": float((r.norm(dim=-1)[te] / en[te]).mean()),
                   "train_rel": float((r.norm(dim=-1)[~te] / en[~te]).mean())}
    res[os.path.basename(d)] = out
    print(os.path.basename(d), json.dumps(out), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
