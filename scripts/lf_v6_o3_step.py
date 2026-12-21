"""lf_v6 Ouro: is the skipped last F3 step predictable from the observed previous step? (same-history sequential reference
rows 13..17 = x0..x4 of the 'cd' teacher dumps; P3 map 0_1_3_3 so x3 = F3(x2), x4 = F3(x3))
  s3 = x3 - x2 (observed by a path013 / 3-round executor), s4 = x4 - x3 (the skipped step)
  cos(s4, s3), ||s4|| / ||s3|| (contraction), per-token best scalar g (1-D oracle) and ONE global g fitted on 75% of docs,
  relative final error ||x3 + g s3 - x4|| / ||x3 - x4|| (1 = no gain) with and without RMS retraction to ||x3||.
python scripts/lf_v6_o3_step.py --model ouro14t
"""
import argparse
import glob
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
a = ap.parse_args()
RAW = os.environ["LF_RAW"]
res = {}
for d in sorted(glob.glob(f"{RAW}/lf_v6/gate/{a.model}/*_fit/g_cd_*")):
    h = os.path.basename(sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)[-1])[5:-5]
    rows, uid = [], []
    for f in sorted(glob.glob(f"{d}/b*_{h}_dump.pt")):
        for r in torch.load(f, weights_only=False):
            rows.append(r["x"][13:18])
            uid += list(r["uid"])
    X = torch.cat(rows, 1).float().cuda()
    U = sorted(set(uid))
    te = torch.tensor([U.index(u) % 4 == 0 for u in uid], device=X.device)
    x1, x2, x3, x4 = X[1], X[2], X[3], X[4]
    s2, s3, s4 = x2 - x1, x3 - x2, x4 - x3
    cs = torch.nn.functional.cosine_similarity
    o = {"cos_s4_s3": float(cs(s4, s3, dim=-1).mean()), "cos_s3_s2": float(cs(s3, s2, dim=-1).mean()),
         "ratio_s4_s3": float((s4.norm(dim=-1) / s3.norm(dim=-1)).median()), "rel_s4": float((s4.norm(dim=-1) / x4.norm(dim=-1)).mean())}
    g1 = (s4 * s3).sum(-1) / s3.pow(2).sum(-1)
    o["oracle1"] = float(((s4 - g1[:, None] * s3).norm(dim=-1) / s4.norm(dim=-1)).mean())
    D = torch.stack([s3, s2], -1)
    G = torch.linalg.lstsq(D, s4[..., None]).solution
    o["oracle2"] = float(((s4[..., None] - D @ G)[..., 0].norm(dim=-1) / s4.norm(dim=-1)).mean())
    g = float((s4[~te] * s3[~te]).sum() / s3[~te].pow(2).sum())
    y = x3 + g * s3
    o["global_g"] = g
    o["global_rel"] = float(((y - x4).norm(dim=-1)[te] / s4.norm(dim=-1)[te]).mean())
    yr = y * (x3.norm(dim=-1) / y.norm(dim=-1))[:, None]
    o["global_rel_ret"] = float(((yr - x4).norm(dim=-1)[te] / s4.norm(dim=-1)[te]).mean())
    xr = x3 * (x4.norm(dim=-1) / x3.norm(dim=-1))[:, None]  # norm-only (oracle radial) correction
    o["oracle_radial_only"] = float(((xr - x4).norm(dim=-1) / s4.norm(dim=-1)).mean())
    res[os.path.basename(d)] = o
    print(os.path.basename(d), json.dumps({k: round(v, 3) for k, v in o.items()}), flush=True)
