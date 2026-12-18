"""lf_v4 Phase 3 (D4): fit the two-round predictor p3 (and optionally p2) from lf_v4_r2collect traces (fit split only).

p3 = h1 + sum_f a_f * f,  f in feature set S,  target h3 (the exact depth-3 input; F_3 then contracts the residual
p3 - h3 by the measured one-loop recovery gain). Least squares per scalar (one coefficient per feature, ridge) or per
channel (one coefficient per feature and hidden channel). Candidate sets are fixed in advance (no search over dev):
  P0   {}                      (= 1:1/3:1, p3 = h1)
  D    {d10}                   (secant extrapolation from round 1)
  H    {H0, G0}                (probe lanes computed in round 1, in parallel with F_0)
  T    {P2, P3, P4}            (previous token's committed states, free)
  DT   {d10, P3, P4}
  HT   {H0, G0, P3, P4}
  ALL  {d10, H0, G0, P2, P3, P4}
Each set is fitted scalar ('s') and per-channel ('c'). Reported per set: relative residual ||p3-h3|| / ||h1-h3|| on a
held-out 25% of the fit documents (by document), the sign-weighted residual on the actual F_3 sensitive direction is not
available offline (F_3 is not evaluated here), so dev rollouts decide. Output: a profile {'r2': {<key>: {'a3': {...}}}}.
python scripts/lf_v4_r2fit.py --model ouro14t --tag c0 --out $LF_RAW/lf_v4/p3/profiles/ouro14t_r2.pt
"""
import argparse
import glob
import json
import os
import zlib

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="c0")
ap.add_argument("--exp", default="p3")
ap.add_argument("--panels", default="nat,sol")
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--out", required=True)
ap.add_argument("--report", default="")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
SETS = {"P0": [], "D": ["d10"], "H": ["H0", "G0"], "T": ["P2", "P3", "P4"], "DT": ["d10", "P3", "P4"],
        "HT": ["H0", "G0", "P3", "P4"], "ALL": ["d10", "H0", "G0", "P2", "P3", "P4"]}


def load():
    rows = {k: [] for k in ("d10", "H0", "G0", "P2", "P3", "P4", "t3", "t2", "doc", "panel")}
    for pi, panel in enumerate(args.panels.split(",")):
        for fn in sorted(glob.glob(f"{RAW}/lf_v4/{args.exp}/{args.model}/{panel}_fit/{args.tag}/b*.pt")):
            z = torch.load(fn, map_location="cpu", weights_only=False)
            uids = z["uids"]
            for r in z["recs"]:
                w = r["w"]
                h0, h1, h2, h3 = (r[q].float()[w] for q in ("h0", "h1", "h2", "h3"))
                prev = r["prev"].float()[:, w]  # committed depths 1..4 of the previous token
                rows["d10"].append(h1 - h0)
                rows["H0"].append(r["H0"].float()[w] - h0)
                rows["G0"].append(r["G0"].float()[w] - h0)
                for j in (2, 3, 4):
                    rows[f"P{j}"].append(prev[j - 1] - h1)
                rows["t3"].append(h3 - h1)
                rows["t2"].append(h2 - h1)
                rows["doc"].append(torch.tensor([zlib.crc32(uids[i].encode()) % 4 for i in range(len(w)) if w[i]]))
                rows["panel"].append(torch.full((int(w.sum()),), pi))
    return {k: torch.cat(v) for k, v in rows.items()}


R = load()
tr, te = R["doc"] != 0, R["doc"] == 0
n, H = R["t3"].shape
print(f"{args.model}: {n} rows, H={H}, train {int(tr.sum())} test {int(te.sum())}", flush=True)


def fit(S, mode, tgt):
    if not S:
        return {}
    X = torch.stack([R[f] for f in S], -1).double()  # [n,H,F]
    y = R[tgt].double()
    if mode == "s":
        A = torch.einsum("nhf,nhg->fg", X[tr], X[tr])
        b = torch.einsum("nhf,nh->f", X[tr], y[tr])
        A += args.ridge * A.diagonal().mean() * torch.eye(len(S), dtype=A.dtype)
        a = torch.linalg.solve(A, b)
        return {f: float(a[i]) for i, f in enumerate(S)}
    A = torch.einsum("nhf,nhg->hfg", X[tr], X[tr])
    b = torch.einsum("nhf,nh->hf", X[tr], y[tr])
    A += args.ridge * A.diagonal(dim1=1, dim2=2).mean() * torch.eye(len(S), dtype=A.dtype)
    a = torch.linalg.solve(A, b)  # [H,F]
    return {f: a[:, i].float() for i, f in enumerate(S)}


def resid(co, tgt, m):
    p = torch.zeros_like(R[tgt][m])
    for f, c in co.items():
        p = p + (c if isinstance(c, float) else c[None]) * R[f][m]
    e = (p - R[tgt][m]).norm(dim=-1)
    return (e.pow(2).sum() / R[tgt][m].norm(dim=-1).pow(2).sum()).sqrt().item(), \
        (e / R[tgt][m].norm(dim=-1).clamp_min(1e-6)).median().item()


prof, rep = {}, {}
for name, S in SETS.items():
    for mode in (("s",) if not S else ("s", "c")):
        key = f"{name}{mode}" if S else "P0"
        co = fit(S, mode, "t3")
        rt, rm = resid(co, "t3", te)
        rtr, _ = resid(co, "t3", tr)
        prof[key] = {"a3": co}
        rep[key] = {"rel_test": rt, "rel_test_median": rm, "rel_train": rtr,
                    "coef": {f: c if isinstance(c, float) else float(c.mean()) for f, c in co.items()}}
        print(f"  {key:6s} ||p3-h3||/||h1-h3|| test {rt:.3f} (median {rm:.3f}) train {rtr:.3f}  "
              + " ".join(f"{f}={rep[key]['coef'][f]:+.3f}" for f in S), flush=True)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save({"r2": prof, "model": args.model, "sets": SETS, "rows": n}, args.out)
if args.report:
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    json.dump({"model": args.model, "rows": n, "fit": rep}, open(args.report, "w"), indent=1)
print("saved", args.out)
