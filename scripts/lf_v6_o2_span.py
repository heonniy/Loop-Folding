"""lf_v6 O2 offline: how much of the 2-round deployed displacement h3 - h1 (and h2 - h1, h4 - h1) lies in the span of
directions a two-round executor can actually observe (V5 q4x serial traces under the P3 map, fit docs: h0..h4, F1(h0),
F3(h0), F3(h1), plus the previous token's committed serial states of the same document).
Direction sets: R1 = observable BEFORE round 2 (usable for the R2 lane inputs p2, p3); R1p = R1 + previous-token states;
R2 = R1p + F3(h1) - h1 (observable only after round 2: terminal correction). Per token least squares = span ceiling;
one global scalar per direction fitted on the first half of tokens, evaluated on the second half (calibration).
python scripts/lf_v6_o2_span.py --model ouro14t --out analysis/lf_v6/o2_span_ouro14t.json
"""
import argparse
import glob
import json
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ouro14t")
ap.add_argument("--out", default="")
args = ap.parse_args()
RAW = os.environ["LF_RAW"]
res = {}


def fit(Ub, T, tr, te):
    c = torch.linalg.lstsq(Ub, T[..., None]).solution
    span = float(((Ub @ c)[..., 0] - T).norm(dim=-1).div(T.norm(dim=-1)).mean())
    A = torch.einsum("nhk,nhj->kj", Ub[tr], Ub[tr])
    bv = torch.einsum("nhk,nh->k", Ub[tr], T[tr])
    g = torch.linalg.solve(A + 1e-6 * A.diagonal().mean() * torch.eye(A.shape[0], device=A.device), bv)
    E = (Ub[te] @ g) - T[te]
    rel = float(E.norm(dim=-1).div(T[te].norm(dim=-1)).mean())
    # error split: along the deployed direction (h1 - x_target = -T) vs orthogonal to it
    un = T[te] / T[te].norm(dim=-1, keepdim=True)
    par = (E * un).sum(-1)
    perp = (E - par[:, None] * un).norm(dim=-1).div(T[te].norm(dim=-1))
    return span, rel, float(perp.mean()), [float(x) for x in g]


for p in ("nat", "sol"):
    S, keys = {}, []
    for f in sorted(glob.glob(f"{RAW}/lf_v5/q4x/{args.model}/{p}_fit/*/b*_dump.pt")):
        for r in torch.load(f, weights_only=False):
            for j, u in enumerate(r["uid"]):
                S[(f, u, r["k"])] = r["x"][:, j].float()
    cur, prv = [], []
    for (f, u, k), x in S.items():
        if (f, u, k - 1) in S:
            cur.append(x)
            prv.append(S[(f, u, k - 1)])
    X = torch.stack(cur, 1).cuda()
    Pv = torch.stack(prv, 1).cuda()
    h0, h1, h2, h3, h4, a10, a30, a31 = X
    q1, q2, q3, q4 = Pv[1], Pv[2], Pv[3], Pv[4]
    n = X.shape[1]
    g_ = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g_).cuda()
    tr, te = perm[: n // 2], perm[n // 2:]
    R1 = {"d10": h1 - h0, "F3h0-h1": a30 - h1, "F1h0-h1": a10 - h1, "F3h0-h0": a30 - h0}
    R1p = dict(R1, **{"q3-q1": q3 - q1, "q2-q1": q2 - q1, "q3-h1": q3 - h1, "q4-h1": q4 - h1})
    R2 = dict(R1p, **{"F3h1-h1": a31 - h1})
    out = {}
    for tn, T in (("h2", h2 - h1), ("h3", h3 - h1), ("h4", h4 - h1)):
        rec = {"rel_size": float(T.norm(dim=-1).div(h1.norm(dim=-1)).mean())}
        for sn, U in (("R1", R1), ("R1p", R1p), ("R2", R2)):
            span, rel, perp, g = fit(torch.stack(list(U.values()), -1), T, tr, te)
            rec[sn] = {"span_oracle_rel": span, "global_rel_heldout": rel, "global_perp_heldout": perp, "coef": dict(zip(U.keys(), g))}
        rec["cos"] = {k: float(torch.nn.functional.cosine_similarity(T, u, dim=-1).mean()) for k, u in R2.items()}
        out[tn] = rec
    res[p] = {"n": n, **out}
    print(p, n, json.dumps({t: {s: [round(out[t][s]["span_oracle_rel"], 3), round(out[t][s]["global_rel_heldout"], 3),
                                    round(out[t][s]["global_perp_heldout"], 3)] for s in ("R1", "R1p", "R2")} for t in out}))
    print("  cos h3:", {k: round(v, 3) for k, v in out["h3"]["cos"].items()})
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
