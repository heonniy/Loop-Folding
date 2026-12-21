"""lf_v6 training gate diagnosis: where does the learned predictor's offline gain go?
For each store of dumps (rows as in lf_v6_train_pred.py: 7 p2, 8 p3 = deployed prediction; 15, 16 = teacher x2, x3):
  deployed  the prediction that was actually used (c: h1; nnd: the net under its OWN history)
  offline   --net applied to the dumped features (for 'cd' stores: the net on c-history inputs of unseen docs)
metrics per depth k: rel = ||p - x_k|| / ||h1 - x_k||, par = signed component along (h1 - x_k)/||h1 - x_k|| (1 = at h1),
perp = orthogonal remainder; mean and p90; and ||h1 - x_k|| / ||x_k|| (how far c is from the teacher).
python scripts/lf_v6_gate_diag.py --stores 'glob1,glob2' --net ckpt.pt --out analysis/lf_v6/gate_diag.json
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.lf_v6_net import load_net  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stores", required=True)
ap.add_argument("--net", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
net = load_net(os.path.expandvars(a.net)).cuda() if a.net else None


def met(p, x, h1):
    d = h1 - x
    dn = d.norm(dim=-1).clamp_min(1e-6)
    u = d / dn[:, None]
    e = p - x
    par = (e * u).sum(-1)
    perp = (e - par[:, None] * u).norm(dim=-1)
    r = lambda v: {"mean": float(v.mean()), "p90": float(v.quantile(0.9))}  # noqa: E731
    return {"rel": r(e.norm(dim=-1) / dn), "par": r(par / dn), "perp": r(perp / dn), "gap": r(dn / x.norm(dim=-1))}


res = {}
for g in a.stores.split(","):
    for d in sorted(glob.glob(os.path.expandvars(g))):
        dn = sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)
        if not dn:
            continue
        h = os.path.basename(dn[-1])[5:-5]
        X = torch.cat([r["x"] for f in sorted(glob.glob(f"{d}/b*_{h}_dump.pt")) for r in torch.load(f, weights_only=False)], 1)
        X = X.float().cuda()
        out = {"n": X.shape[1]}
        h1 = X[1]
        for k, pi, xi in ((2, 7, 15), (3, 8, 16)):
            out[f"deployed{k}"] = met(X[pi], X[xi], h1)
        if net is not None:
            ps = [[], []]
            with torch.no_grad():
                for i in range(0, X.shape[1], 4096):
                    B = X[:, i:i + 4096]
                    p2, p3 = net(B[0], B[1], B[2], B[3], B[9], B[10], B[11], B[12])
                    ps[0].append(p2)
                    ps[1].append(p3)
            for k, p, xi in ((2, torch.cat(ps[0]), 15), (3, torch.cat(ps[1]), 16)):
                out[f"offline{k}"] = met(p, X[xi], h1)
        res[os.path.basename(d)] = out
        print(os.path.basename(d), out["n"], " ".join(f"{k}:rel{v['rel']['mean']:.3f}/par{v['par']['mean']:.3f}/perp{v['perp']['mean']:.3f}(p90 {v['perp']['p90']:.2f})"
                                                     for k, v in out.items() if k != "n"), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
