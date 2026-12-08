"""corrop-v3 V1-A / V2-A,B,C: fit stable correction operators from ACTUAL applied-correction pairs (x, y, r, d, T=F(x+d)-F(x),
prev step) saved by scripts/corrop_v3_window.py --pairs (on-policy for the method that produced them).

Families (per absolute depth; '_a' = per window-anchor experts with pooled fallback):
  scalar_d          alpha_i d
  lin_u / lin_ur / lin_urxp_diag / lin_urxp     LinBasisOp: alpha_i d + E^T M_i E d, E = state basis (u, r, x, prev) built
                    independently of d (linear, odd); 'u' alone = signed rank-1 step operator
  ret_<lin>         RetractOp(<lin>): linear prediction + exact radial curvature of the normalized output (no extra fit)
  geom_rf / b4g_rf  v2 GeomOp (alpha, gamma on u/r/x orthogonalized against d; even in d) refit on the same pairs, and its
                    4 magnitude-bin mixture (control: same data, v2 functional form)
  hyb_<m0>          HybridOp(lin_urxp, gamma, m0): smooth gate m/(m+m0) on the v2 step term (fitted on the residual)
Report (public aggregate): vector energies ||T - A d||^2 / ||T||^2 (Jacobi = 1) on train / validation groups (overall,
per depth band, per magnitude quartile), oracle projection energies of T onto observable bases (V1-A), signed per-pair
coefficient distributions (alpha, gamma_u, radial share), and the distribution-shift summary of the sources.

python scripts/corrop_v3_fit.py --model huginn --stores old_fit/huginn/v1_main --src jac:1,v3:binned4_geom:1 \
    --out_profile $LF_RAW/corrop/v3/profiles/huginn_a.pt --out_report results/corrop_v3/V2/fit_huginn_a.json
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--stores", required=True, help="comma list of <data>_<split>/<model>/<exp>_<tag> under $LF_RAW/corrop/v3")
ap.add_argument("--src", required=True, help="method:weight,... (pair sources and sampling probability)")
ap.add_argument("--val_frac", type=float, default=0.25)
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--m0", default="0.01,0.03,0.1,0.3")
ap.add_argument("--max_m", type=float, default=1e9, help="drop pairs with ||d||/||x|| above (instability guard; report)")
ap.add_argument("--anchor_experts", action="store_true")
ap.add_argument("--norm_from_model", action="store_true", help="load the model's output-norm gain for retraction eval")
ap.add_argument("--out_profile", required=True)
ap.add_argument("--out_report", required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
dev = "cuda" if torch.cuda.is_available() else "cpu"
SRC = {}
for tok in args.src.split(","):
    n, w = tok.rsplit(":", 1)
    SRC[n] = float(w)
torch.manual_seed(args.seed)

# ---------------------------------------------------------------------------------------------- output norm gain
if args.norm_from_model and spec.family in ("ouro", "huginn"):
    from safetensors.torch import load_file  # noqa
    import transformers  # noqa
    from loopfold.engine import load_native
    m, _ = load_native(spec, depth=D, dtype=torch.float32, device="cpu")
    g = m.model.norm.weight if spec.family == "ouro" else m.transformer.core_block[-1].norm_4.weight
    V.set_norm(g.detach().float().to(dev))
    del m
else:
    V.set_norm(None)


# ---------------------------------------------------------------------------------------------- batched geometry
def gs_rows(cands, eps=1e-6):
    """cands list of [N,H] (or None) -> orthonormal [N,m,H] with zero rows for degenerate slots (fixed order)"""
    Q = []
    for v in cands:
        if v is None:
            Q.append(torch.zeros_like(cands[0]))
            continue
        w = v.clone()
        for q in Q:
            w = w - (w * q).sum(-1, keepdim=True) * q
        n = w.norm(dim=-1, keepdim=True)
        ok = n > eps * (v.norm(dim=-1, keepdim=True) + 1e-30)
        Q.append(torch.where(ok, w / n.clamp_min(1e-30), torch.zeros_like(w)))
    return torch.stack(Q, 1)


def geom_basis(d, u, r, x):
    """v2 obs_basis (u, r, x orthogonalized against d; d excluded) -> [N,3,H]"""
    dh = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    Q = []
    for v in (u, r, x):
        w = v - (v * dh).sum(-1, keepdim=True) * dh
        for q in Q:
            w = w - (w * q).sum(-1, keepdim=True) * q
        n = w.norm(dim=-1, keepdim=True)
        ok = n > 1e-6 * (v.norm(dim=-1, keepdim=True) + 1e-30)
        Q.append(torch.where(ok, w / n.clamp_min(1e-30), torch.zeros_like(w)))
    return torch.stack(Q, 1)


# ---------------------------------------------------------------------------------------------- load pairs
def load_pairs():
    """-> dict of tensors (float32 on dev) and per-pair meta; train/val by group"""
    P = defaultdict(list)
    shift = defaultdict(lambda: defaultdict(list))
    n_drop = defaultdict(int)
    for st in args.stores.split(","):
        root = f"{RAW}/corrop/v3/{st}"
        for mf in sorted(glob.glob(f"{root}/done/*.json")):
            meta = json.load(open(mf))
            u = meta["uid"]
            vp = f"{root}/vectors/{os.path.basename(mf)[:-5]}.safetensors"
            if not os.path.exists(vp):
                continue
            grp = None
            rp = f"{root}/rows/{os.path.basename(mf)[:-5]}.jsonl"
            with open(rp) as fh:
                grp = json.loads(fh.readline())["group"]
            val = (stable_int(f"v3fit|{grp}") % 1000) < args.val_frac * 1000
            f = safe_open(vp, "pt")
            keys = set(f.keys())
            for kx in sorted(k for k in keys if k.startswith("p/") and k.endswith("/x")):
                _, t, wid, n, k, _ = kx.split("/")
                if n not in SRC:
                    continue
                if SRC[n] < 1 and random.Random(stable_int(f"{u}|{kx}|{args.seed}")).random() >= SRC[n]:
                    continue
                base = kx[:-2]
                a = int(wid[1:wid.index("w")])
                x = f.get_tensor(base + "/x").float()
                y = f.get_tensor(base + "/y").float()
                r = f.get_tensor(base + "/r").float()
                d = f.get_tensor(base + "/d").float()
                T = f.get_tensor(base + "/T").float()
                p = f.get_tensor(base + "/p").float() if base + "/p" in keys else None
                W = x.shape[0]
                for j in range(1, W):
                    nd, nx = float(d[j].norm()), float(x[j].norm())
                    m = nd / max(nx, 1e-30)
                    if not (m > 1e-6 and math.isfinite(m) and torch.isfinite(T[j]).all()):
                        n_drop["zero_or_nonfinite"] += 1
                        continue
                    if m > args.max_m:
                        n_drop["max_m"] += 1
                        continue
                    P["x"].append(x[j]); P["y"].append(y[j]); P["r"].append(r[j]); P["d"].append(d[j]); P["T"].append(T[j])
                    P["p"].append(p[j] if p is not None else torch.zeros_like(x[j]))
                    P["has_p"].append(p is not None)
                    P["i"].append(a + j); P["a"].append(a); P["k"].append(int(k)); P["val"].append(val)
                    P["src"].append(n); P["uid"].append(u)
                    shift[n]["m"].append(m)
                    shift[n]["cos_du"].append(float((d[j] @ (y[j] - x[j])) / (nd * float((y[j] - x[j]).norm()) + 1e-30)))
    out = {}
    for kk in ("x", "y", "r", "d", "T", "p"):
        out[kk] = torch.stack(P[kk]).to(dev)
    for kk in ("i", "a", "k"):
        out[kk] = torch.tensor(P[kk], device=dev)
    out["val"] = torch.tensor(P["val"], device=dev)
    out["has_p"] = torch.tensor(P["has_p"], device=dev)
    out["src"] = P["src"]
    return out, shift, dict(n_drop)


S, SHIFT, NDROP = load_pairs()
N = S["d"].shape[0]
print(f"pairs {N} (val {int(S['val'].sum())}) dropped {NDROP} sources {dict((k, S['src'].count(k)) for k in SRC)}", flush=True)
x, y, r, d, T = S["x"], S["y"], S["r"], S["d"], S["T"]
pp = torch.where(S["has_p"][:, None], S["p"], torch.zeros_like(S["p"]))
u = y - x
dd = (d * d).sum(-1)
TT = (T * T).sum(-1)
nd = dd.sqrt()
mrel = nd / x.norm(dim=-1)
E = gs_rows([u, r, x, pp])  # [N,4,H]  state basis, independent of d
Ed = torch.einsum("nbh,nh->nb", E, d)
ET = torch.einsum("nbh,nh->nb", E, T)
dT = (d * T).sum(-1)
Qg = geom_basis(d, u, r, x)
QgT = torch.einsum("nbh,nh->nb", Qg, T)
tr, va = ~S["val"], S["val"]
SLOTS = {"u": [0], "ur": [0, 1], "urxp": [0, 1, 2, 3]}


# ---------------------------------------------------------------------------------------------- linear fits
def fit_lin(mask, slots, diag=False, w=None):
    """per-depth (weighted) ridge LS for alpha_i and M_i over the given slots -> alpha [D], M [D,4,4] (zeros outside
    slots). w [N] per-pair weights (None = energy weighting, i.e. 1; RW = 1/||T||^2 relative weighting)."""
    alpha = torch.zeros(D)
    M = torch.zeros(D, 4, 4)
    for i in range(D):
        sel = mask & (S["i"] == i)
        if int(sel.sum()) < 4:
            continue
        ws = (torch.ones(int(sel.sum()), device=dev) if w is None else w[sel]).double()
        c, t = Ed[sel][:, slots], ET[sel][:, slots] * ws.float()[:, None].sqrt()
        c = c * ws.float()[:, None].sqrt()
        feats = [("a", None)]
        for bi, b in enumerate(slots):
            for ci, cc in enumerate(slots):
                if diag and b != cc:
                    continue
                feats.append(("m", (bi, ci)))
        nf = len(feats)
        G = torch.zeros(nf, nf, dtype=torch.float64, device=dev)
        rhs = torch.zeros(nf, dtype=torch.float64, device=dev)
        # <f_p, f_q>: f_a = d; f_(b,c) = e_b c_c
        cs = c.double()
        for p_, (kp, ip) in enumerate(feats):
            if kp == "a":
                rhs[p_] = (dT[sel].double() * ws).sum()
            else:
                rhs[p_] = (t[:, ip[0]].double() * cs[:, ip[1]]).sum()
            for q_, (kq, iq) in enumerate(feats):
                if kp == "a" and kq == "a":
                    G[p_, q_] = (dd[sel].double() * ws).sum()
                elif kp == "a":
                    G[p_, q_] = (cs[:, iq[0]] * cs[:, iq[1]]).sum()
                elif kq == "a":
                    G[p_, q_] = (cs[:, ip[0]] * cs[:, ip[1]]).sum()
                else:
                    G[p_, q_] = ((cs[:, ip[1]] * cs[:, iq[1]]).sum() if ip[0] == iq[0] else 0.0)
        G = G + args.ridge * torch.diag(torch.diagonal(G)).clamp_min(1e-30) + 1e-12 * torch.eye(nf, device=dev, dtype=G.dtype)
        th = torch.linalg.solve(G, rhs).float().cpu()
        alpha[i] = th[0]
        for p_, (kp, ip) in enumerate(feats):
            if kp == "m":
                M[i, slots[ip[0]], slots[ip[1]]] = th[p_]
    return alpha, M


def pred_lin(alpha, M, idx=None):
    al = alpha.to(dev)[S["i"]]
    Mi = M.to(dev)[S["i"]]
    return al[:, None] * d + torch.einsum("nbh,nb->nh", E, torch.einsum("nbc,nc->nb", Mi, Ed))


def fit_geom(mask, bins=None):
    """v2 geom form refit: alpha_i = sum dT / sum dd ; gamma_ib = sum ||d|| <T, q_b> / sum dd (orthonormal features)"""
    alpha, gamma = torch.zeros(D), torch.zeros(D, 3)
    for i in range(D):
        sel = mask & (S["i"] == i)
        if int(sel.sum()) < 2:
            continue
        den = float(dd[sel].sum()) + 1e-30
        alpha[i] = float(dT[sel].sum()) / den
        gamma[i] = (nd[sel][:, None] * QgT[sel]).sum(0).cpu() / den
    return alpha, gamma


def pred_geom(alpha, gamma):
    return alpha.to(dev)[S["i"]][:, None] * d + nd[:, None] * torch.einsum("nbh,nb->nh", Qg, gamma.to(dev)[S["i"]])


def energy(pred, mask):
    e = ((T - pred) ** 2).sum(-1)
    return float(e[mask].sum()) / (float(TT[mask].sum()) + 1e-30)


def rel_energy(pred, mask):
    """mean over pairs of ||T - pred||^2 / ||T||^2 (every pair weighs the same, whatever its magnitude)"""
    e = ((T - pred) ** 2).sum(-1) / TT.clamp_min(1e-30)
    return float(e[mask].mean()) if int(mask.sum()) else None


def retract_pred(lin):
    if not V.NORM["on"]:
        return lin
    return V.retract(y + lin, y) - y


ops, preds, report = {}, {}, {"model": args.model, "stores": args.stores, "src": SRC, "n_pairs": N,
                              "n_val": int(va.sum()), "dropped": NDROP, "ridge": args.ridge, "families": {}}
for nm, slots, diag in [("lin_u", "u", False), ("lin_ur", "ur", False), ("lin_urxp_diag", "urxp", True),
                        ("lin_urxp", "urxp", False)]:
    al, M = fit_lin(tr, SLOTS[slots], diag)
    preds[nm] = pred_lin(al, M)
    ops[nm] = {"cls": "LinBasisOp", "kwargs": {"alpha": al, "M": M, "slots": "urxp", "name": nm}}
al_s = torch.zeros(D)
for i in range(D):
    sel = tr & (S["i"] == i)
    if int(sel.sum()):
        al_s[i] = float(dT[sel].sum()) / (float(dd[sel].sum()) + 1e-30)
preds["scalar_d"] = al_s.to(dev)[S["i"]][:, None] * d
ops["scalar_d"] = {"cls": "ScalarOp", "kwargs": {"alpha": al_s, "name": "scalar_d"}}
ga, gg = fit_geom(tr)
preds["geom_rf"] = pred_geom(ga, gg)
ops["geom_rf"] = {"cls": "GeomOp", "kwargs": {"alpha": ga, "gamma": gg, "use_prev": False, "name": "geom_rf"}}
# 4 magnitude bins (log m quartile edges per depth from train), v2 binned form
lm = torch.log(mrel + 1e-12)
edges, experts, pb = [], [], torch.zeros_like(d)
qs = torch.tensor([0.25, 0.5, 0.75], device=dev)
for i in range(D):
    sel = tr & (S["i"] == i)
    edges.append(torch.quantile(lm[sel], qs).tolist() if int(sel.sum()) >= 8 else [-1e9, -1e9, -1e9])
binid = torch.zeros(N, dtype=torch.long, device=dev)
for i in range(D):
    seli = S["i"] == i
    binid[seli] = (lm[seli][:, None] > torch.tensor(edges[i], device=dev)[None]).sum(1)
for b in range(4):
    gab, ggb = fit_geom(tr & (binid == b))
    experts.append({"cls": "GeomOp", "kwargs": {"alpha": gab, "gamma": ggb, "use_prev": False, "name": f"g{b}"}})
    pb = torch.where((binid == b)[:, None], pred_geom(gab, ggb), pb)
preds["b4g_rf"] = pb
ops["b4g_rf"] = {"cls": "BinnedOp", "kwargs": {"edges": edges, "experts": experts, "name": "b4g_rf"}}
# relative weighting (each pair counts the same: w = 1/||T||^2) and 4 magnitude-bin linear experts (same bins)
RW = 1.0 / TT.clamp_min(1e-30)
al_r = torch.zeros(D)
for i in range(D):
    sel = tr & (S["i"] == i)
    if int(sel.sum()):
        al_r[i] = float((dT[sel] * RW[sel]).sum()) / (float((dd[sel] * RW[sel]).sum()) + 1e-30)
preds["rw_scalar_d"] = al_r.to(dev)[S["i"]][:, None] * d
ops["rw_scalar_d"] = {"cls": "ScalarOp", "kwargs": {"alpha": al_r, "name": "rw_scalar_d"}}
for nm, slots in [("lin_u", "u"), ("lin_urxp", "urxp")]:
    al, M = fit_lin(tr, SLOTS[slots], w=RW)
    preds["rw_" + nm] = pred_lin(al, M)
    ops["rw_" + nm] = {"cls": "LinBasisOp", "kwargs": {"alpha": al, "M": M, "slots": "urxp", "name": "rw_" + nm}}
for nm, slots in [("lin_u", "u"), ("lin_urxp", "urxp")]:
    exps, pb_ = [], torch.zeros_like(d)
    for b in range(4):
        al, M = fit_lin(tr & (binid == b), SLOTS[slots])
        exps.append({"cls": "LinBasisOp", "kwargs": {"alpha": al, "M": M, "slots": "urxp", "name": f"{nm}_b{b}"}})
        pb_ = torch.where((binid == b)[:, None], pred_lin(al, M), pb_)
    preds["b4_" + nm] = pb_
    ops["b4_" + nm] = {"cls": "BinnedOp", "kwargs": {"edges": edges, "experts": exps, "name": "b4_" + nm}}
# hybrid: lin_urxp + smooth-gated step term on the residual
L = preds["lin_urxp"]
qu = Qg[:, 0]
Rq = ((T - L) * qu).sum(-1)
best = None
for m0s in args.m0.split(","):
    m0 = float(m0s)
    gate = mrel / (mrel + m0)
    gam = torch.zeros(D)
    for i in range(D):
        sel = tr & (S["i"] == i)
        if int(sel.sum()):
            gam[i] = float((gate[sel] * nd[sel] * Rq[sel]).sum()) / (float((gate[sel] ** 2 * dd[sel]).sum()) + 1e-30)
    pr = L + (gate * gam.to(dev)[S["i"]] * nd)[:, None] * qu
    nm = f"hyb_m{m0s}"
    preds[nm] = pr
    ops[nm] = {"cls": "HybridOp", "kwargs": {"lin": ops["lin_urxp"], "gamma": gam, "m0": torch.full((D,), m0), "name": nm}}
for nm in ("scalar_d", "lin_u", "lin_urxp", "rw_lin_urxp", "b4_lin_urxp"):
    preds["ret_" + nm] = retract_pred(preds[nm])
    ops["ret_" + nm] = {"cls": "RetractOp", "kwargs": {"inner": ops[nm], "name": "ret_" + nm}}
if args.anchor_experts:
    for base in ("lin_urxp",):
        anchors = sorted(set(S["a"].tolist()))
        exps, pa = [], torch.zeros_like(d)
        for a in anchors:
            al, M = fit_lin(tr & (S["a"] == a), SLOTS["urxp"])
            exps.append({"cls": "LinBasisOp", "kwargs": {"alpha": al, "M": M, "slots": "urxp", "name": f"{base}_a{a}"}})
            pa = torch.where((S["a"] == a)[:, None], pred_lin(al, M), pa)
        nm = f"a_{base}"
        preds[nm] = pa
        ops[nm] = {"cls": "AnchorOp", "kwargs": {"anchors": anchors, "experts": exps, "fallback": ops[base], "name": nm}}
        preds["ret_" + nm] = retract_pred(pa)
        ops["ret_" + nm] = {"cls": "RetractOp", "kwargs": {"inner": ops[nm], "name": "ret_" + nm}}

# ---------------------------------------------------------------------------------------------- report
band = (S["i"] * 4 // D).clamp(max=3)
mq = torch.quantile(lm[va] if int(va.sum()) else lm, qs)
mbin = (lm[:, None] > mq[None]).sum(1)
preds["jac"] = torch.zeros_like(d)
for nm, pr in preds.items():
    e = {"train": energy(pr, tr), "val": energy(pr, va),
         "val_band": [energy(pr, va & (band == b)) for b in range(4)],
         "val_mag_q": [energy(pr, va & (mbin == b)) for b in range(4)],
         "val_rel": rel_energy(pr, va), "val_rel_mag_q": [rel_energy(pr, va & (mbin == b)) for b in range(4)],
         "val_src": {s: energy(pr, va & torch.tensor([z == s for z in S["src"]], device=dev)) for s in SRC}}
    report["families"][nm] = e
# V1-A oracle projection energies on validation pairs (per-pair best coefficients in each span)
rand = torch.randn_like(d)
proj = {}
for nm, vecs in [("d", [d]), ("d+u", [d, u]), ("d+r", [d, r]), ("d+x", [d, x]), ("d+p", [d, pp]),
                 ("d+u+r+x+p", [d, u, r, x, pp]), ("d+rand", [d, rand]), ("d+u+radial_g", [d, u, y / V._gain(y) ** 2])]:
    Qb = gs_rows(vecs)
    en = (torch.einsum("nbh,nh->nb", Qb, T) ** 2).sum(-1)
    proj[nm] = {"val": float(en[va].sum()) / (float(TT[va].sum()) + 1e-30),
                "val_band": [float(en[va & (band == b)].sum()) / (float(TT[va & (band == b)].sum()) + 1e-30) for b in range(4)]}
report["oracle_projection_energy"] = proj
# signed per-pair coefficient distributions
a_pp = dT / dd
g_pp = QgT[:, 0] / nd
gn = V._gain(y)
rad_c = ((y / gn) * (T / gn)).sum(-1) / ((y / gn) ** 2).sum(-1)
rad_share = (rad_c.abs() * y.norm(dim=-1)) / TT.sqrt().clamp_min(1e-30)


def qd(v, mask):
    v = v[mask]
    if not v.numel():
        return None
    q = torch.quantile(v.float(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=dev))
    return [round(float(z), 4) for z in q] + [round(float(v.mean()), 4)]


report["coef"] = {f"band{b}_mq{q_}": {"n": int((va & (band == b) & (mbin == q_)).sum()),
                                     "alpha_q05_25_50_75_95_mean": qd(a_pp, va & (band == b) & (mbin == q_)),
                                     "gamma_u": qd(g_pp, va & (band == b) & (mbin == q_)),
                                     "radial_share": qd(rad_share, va & (band == b) & (mbin == q_))}
                  for b in range(4) for q_ in range(4)}
report["fitted_geom_gamma_u_by_depth"] = [round(float(z), 4) for z in gg[:, 0]]
report["fitted_lin_u_coef_by_depth"] = [round(float(z), 4) for z in ops["lin_u"]["kwargs"]["M"][:, 0, 0]]
report["shift"] = {n: {"m_q": [round(float(z), 5) for z in torch.quantile(torch.tensor(v["m"]), torch.tensor([0.1, 0.5, 0.9]))],
                       "cos_du_mean": round(sum(v["cos_du"]) / len(v["cos_du"]), 4), "n": len(v["m"])}
                   for n, v in SHIFT.items()}
report["mag_quartile_edges_logm"] = [round(float(z), 3) for z in mq]
os.makedirs(os.path.dirname(args.out_profile), exist_ok=True)
os.makedirs(os.path.dirname(args.out_report), exist_ok=True)
torch.save({"ops": ops, "meta": {k: report[k] for k in ("model", "stores", "src", "n_pairs", "ridge")}}, args.out_profile)
report["profile_sha256"] = hashlib.sha256(open(args.out_profile, "rb").read()).hexdigest()[:16]
json.dump(report, open(args.out_report, "w"), indent=1)
print(json.dumps({nm: (round(e["train"], 4), round(e["val"], 4), round(e["val_rel"] or -1, 4)) for nm, e in report["families"].items()}))
print("proj", {k: round(v["val"], 3) for k, v in proj.items()})
