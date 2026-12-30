"""K coefficients at the planned rank: the fitted factors are ordered by explained size, so the best rank-r map is the first r columns.   python scripts/lf_v16_cut.py --model M --rank 1024"""
import argparse, os, torch
from loopfold import lf_v16_fold as F
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--rank", type=int, default=1024); ap.add_argument("--key", default="a"); a = ap.parse_args(); d = torch.load(f"{F.COEF}/{a.model}/K_{a.key}.pt", map_location="cpu")
for k, m in d["K"].items(): n = m["V"].shape[1]; e = (m["UK"].float() ** 2).sum((0, 2)) + (m["UV"].float() ** 2).sum((0, 2)); print(a.model, "depth", k, "rank", n, "->", a.rank, "ordered", bool((e[:64].mean() > e[-64:].mean())), "share kept", round(float(e[:a.rank].sum() / e.sum()), 4)); m.update(V=m["V"][:, :a.rank].clone(), UK=m["UK"][:, :a.rank].clone(), UV=m["UV"][:, :a.rank].clone())
d["meta"] = dict(d.get("meta", {}), cut=a.rank); torch.save(d, f"{F.COEF}/{a.model}/K_r{a.rank}{'' if a.key == 'a' else a.key}.pt"); print("ALLDONE")
