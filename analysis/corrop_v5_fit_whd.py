"""corrop-v5 H2a/H2b: ON-POLICY refit of the Huginn adapter-aware operator A_i(d) = c0 d + c1 W_h d (+ c2 Pu) from the
compact pair records of corrop_v5_sched.py --collect 1 (no raw vectors: every needed inner product is in the record).

Pair source = the method that APPLIED d (jac = off-policy for the Whd operator; v4:whd*, v5 ops = on-policy).
Variants (all same parameter count per (depth cell, m bin)):
  src:   off (jac only) | on (operator-generated only) | mix<a> (on weight a, off weight 1-a, count-normalized)
  norm:  T (per-pair 1/|T|^2, v4 default) | d (1/|d|^2)
  cap:   spectral constraint ||c0 I + c1 W_h||_2 <= cap (power iteration, reported as approximate; rigorous upper bound
         |c0| + |c1| sigma_max also reported); violating cells are scaled toward 0 (= Jacobi)
Depth pooling +-pool, m bins (cuts). Report: 2-fold (problem group) heldout relative vector error on ON-POLICY pairs
(|T - A d| / |T|; Jacobi = 1) and on off-policy pairs, coefficient tables, spectral norms.
Writes a profile {"ops": {name: WhdOp spec}} (raw store, not Git) + JSON report.

python analysis/corrop_v5_fit_whd.py --store DIR [DIR..] --profile_out P.pt --report R.json --tag it1
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold import corrop_v5 as V5  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", nargs="+", required=True)
ap.add_argument("--profile_out", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--tag", default="it1")
ap.add_argument("--D", type=int, default=32)
ap.add_argument("--pool", type=int, default=2)
ap.add_argument("--mcuts", default="0.1")
ap.add_argument("--ridge", type=float, default=1e-4)
ap.add_argument("--srcs", default="off,on,mix0.25,mix0.5,mix0.75")
ap.add_argument("--norms", default="T")
ap.add_argument("--caps", default="none,0.5,0.75,0.9,1.0,1.2")
ap.add_argument("--feats", default="whd", help="whd (d, Whd) | whdu (d, Whd, Pu)")
args = ap.parse_args()
MC = [float(v) for v in args.mcuts.split(",")]
FE = {"whd": ["d", "Whd"], "whdu": ["d", "Whd", "Pu"]}[args.feats]
rows = []
for st in args.store:
    for f in sorted(glob.glob(f"{st}/rows/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("type") == "pair" and "T.T" in r and r["T.T"] > 0:
                rows.append(r)
N = len(rows)
assert N, "no pairs"


def g(r, a, b):
    k = f"{a}.{b}" if f"{a}.{b}" in r else f"{b}.{a}"
    return r[k]


def gram_feat(r, a, b):
    """inner product of features a, b in {d, Whd, Pu, T}"""
    if a == "Pu" or b == "Pu":
        uu = r.get("u.u", 0.0)
        if uu <= 0:
            return 0.0
        ud = g(r, "d", "u")
        if a == "Pu" and b == "Pu":
            return ud * ud / uu
        o = b if a == "Pu" else a
        return g(r, o if o != "T" else "T", "u") * ud / uu
    return g(r, a, b)


F_ = len(FE)
Gm = torch.zeros(N, F_, F_, dtype=torch.float64)
bv = torch.zeros(N, F_, dtype=torch.float64)
TT = torch.tensor([r["T.T"] for r in rows], dtype=torch.float64)
DD = torch.tensor([r["d.d"] for r in rows], dtype=torch.float64)
for n, r in enumerate(rows):
    for a in range(F_):
        bv[n, a] = gram_feat(r, FE[a], "T")
        for b in range(F_):
            Gm[n, a, b] = gram_feat(r, FE[a], FE[b])
dep = torch.tensor([r["i"] for r in rows])
m = torch.tensor([r["m"] for r in rows], dtype=torch.float64)
mb = sum((m >= c).long() for c in MC)
on = torch.tensor([r["method"] != "jac" for r in rows])
groups = sorted({r["group"] for r in rows})
fold = torch.tensor([groups.index(r["group"]) % 2 for r in rows])
# A_eff actually applied (for the identity check r_new = T - A_eff and the realized operator error of each source)
AT = torch.tensor([g(r, "A", "T") for r in rows], dtype=torch.float64)
AA = torch.tensor([r["A.A"] for r in rows], dtype=torch.float64)
real_err = ((TT - 2 * AT + AA).clamp_min(0) / TT).sqrt()

# W_h for spectral norms (adapter weight only, read from the checkpoint shard)
spec = MODELS["huginn"]
from safetensors import safe_open  # noqa: E402
idx = json.load(open(f"{spec.path()}/model.safetensors.index.json"))["weight_map"]["transformer.adapter.weight"]
with safe_open(f"{spec.path()}/{idx}", "pt", device="cuda" if torch.cuda.is_available() else "cpu") as fh:
    Wad = fh.get_tensor("transformer.adapter.weight").float()
Wh = Wad[:, : Wad.shape[0]]
smax = float(torch.linalg.matrix_norm(Wh, 2))


def weights(sel_src, norm):
    w = 1.0 / (TT if norm == "T" else DD).clamp_min(1e-300)
    if sel_src == "off":
        return w * (~on)
    if sel_src == "on":
        return w * on
    a = float(sel_src[3:])
    n_on, n_off = max(int(on.sum()), 1), max(int((~on).sum()), 1)
    return w * torch.where(on, torch.tensor(a / n_on), torch.tensor((1 - a) / n_off)) * N


def solve(sel, w):
    A = torch.einsum("nab,n->ab", Gm[sel], w[sel])
    b = torch.einsum("na,n->a", bv[sel], w[sel])
    if float(A.diagonal().mean()) <= 0:
        return torch.zeros(F_, dtype=torch.float64)
    return torch.linalg.solve(A + args.ridge * A.diagonal().mean() * torch.eye(F_, dtype=A.dtype), b)


def rel_err(sel, c):
    """|T - sum c_f f| / |T| per pair"""
    q = TT[sel] - 2 * (bv[sel] @ c) + torch.einsum("a,nab,b->n", c, Gm[sel], c)
    return (q.clamp_min(0) / TT[sel]).sqrt()


def cap_coef(c, cap):
    if cap == "none":
        return c, None
    nrm = V5.wh_spectral_norm(float(c[0]), float(c[1]), Wh, iters=40) if F_ >= 2 else abs(float(c[0]))
    extra = abs(float(c[2])) if F_ > 2 else 0.0  # Pu has operator norm |c2|
    tot = nrm + extra
    if tot > float(cap):
        return c * (float(cap) / tot), tot
    return c, tot


prof = {"ops": {}}
rep = {"tag": args.tag, "n_pairs": N, "n_on": int(on.sum()), "n_off": int((~on).sum()), "groups": len(groups),
       "mcuts": MC, "pool": args.pool, "feats": FE, "sigma_max_Wh": smax,
       "realized_op_err_by_method": {}, "ops": {}}
for meth in sorted({r["method"] for r in rows}):
    s_ = torch.tensor([r["method"] == meth for r in rows])
    late = s_ & (dep >= 16)
    rep["realized_op_err_by_method"][meth] = {"n": int(s_.sum()), "mean": float(real_err[s_].mean()),
                                               "late_mean": float(real_err[late].mean()) if late.any() else None,
                                               "m_med": float(m[s_].median())}
for src in args.srcs.split(","):
    for norm in args.norms.split(","):
        w = weights(src, norm)
        coef = torch.zeros(args.D, len(MC) + 1, F_, dtype=torch.float64)
        held_on = torch.full((N,), float("nan"), dtype=torch.float64)
        for i in range(args.D):
            for b in range(len(MC) + 1):
                near = ((dep - i).abs() <= args.pool) & (mb == b) & (w > 0)
                if near.sum() >= 4 * F_:
                    coef[i, b] = solve(near, w)
                for f_ in (0, 1):
                    tr = near & (fold != f_)
                    te = (dep == i) & (mb == b) & (fold == f_)
                    if te.sum() and tr.sum() >= 4 * F_:
                        held_on[te] = rel_err(te, solve(tr, w))
        for cap in args.caps.split(","):
            cc = coef.clone()
            norms_ = torch.zeros(args.D, len(MC) + 1)
            for i in range(args.D):
                for b in range(len(MC) + 1):
                    cc[i, b], nn = cap_coef(coef[i, b], cap)
                    norms_[i, b] = float("nan") if nn is None else nn
            # in-sample realized error of the (capped) op on on-/off-policy pairs (heldout only for uncapped)
            ins = torch.zeros(N, dtype=torch.float64)
            for i in range(args.D):
                for b in range(len(MC) + 1):
                    s_ = (dep == i) & (mb == b)
                    if s_.any():
                        ins[s_] = rel_err(s_, cc[i, b])
            name = f"w5{args.tag}_{src}_{norm}" + ("" if cap == "none" else f"_c{cap}")
            late = dep >= 16
            fin = torch.isfinite(held_on)
            rep["ops"][name] = {
                "src": src, "norm": norm, "cap": cap,
                "heldout_err_on": float(held_on[fin & on].mean()) if cap == "none" else None,
                "heldout_err_off": float(held_on[fin & ~on].mean()) if cap == "none" else None,
                "insample_err_on": float(ins[on].mean()), "insample_err_off": float(ins[~on].mean()),
                "insample_err_on_late": float(ins[on & late].mean()) if (on & late).any() else None,
                "coef_mean_by_mbin": cc.mean(0).tolist(),
                "spec_norm_pre_cap_max": float(torch.nan_to_num(norms_, nan=0).max()) if cap != "none" else None,
                "rigorous_bound_max": float((cc[..., 0].abs() + cc[..., 1].abs() * smax).max()) if F_ >= 2 else None}
            prof["ops"][name] = {"cls": "WhdOp", "kwargs": {"coef": cc.float(), "feats": FE, "mcuts": MC, "name": name}}
            cg = cc.clone()
            cg[:, 1:] = 0  # smooth-regime gate: operator only for small corrections (m < first cut), else Jacobi
            prof["ops"][name + "_g"] = {"cls": "WhdOp", "kwargs": {"coef": cg.float(), "feats": FE, "mcuts": MC,
                                                                 "name": name + "_g"}}
os.makedirs(os.path.dirname(args.profile_out), exist_ok=True)
torch.save(prof, args.profile_out)
rep["profile_sha256"] = hashlib.sha256(open(args.profile_out, "rb").read()).hexdigest()
os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
json.dump(rep, open(args.report, "w"), indent=1)
print(json.dumps(rep["realized_op_err_by_method"], indent=0))
for k, v in rep["ops"].items():
    print(f"{k:28s} held_on {v['heldout_err_on'] if v['heldout_err_on'] is None else round(v['heldout_err_on'], 4)} "
          f"ins_on {v['insample_err_on']:.4f} ins_off {v['insample_err_off']:.4f} "
          f"coef {[[round(x, 3) for x in r] for r in v['coef_mean_by_mbin']]} bound {v['rigorous_bound_max']}")
