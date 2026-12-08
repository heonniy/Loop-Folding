"""corrop-v4 B1/B2/B3 offline analysis of scripts/corrop_v4_huginn_probe.py stores.

(1) ORACLE projection energy E_S = g_S^T G_SS^+ g_S / ||T||^2 (per-pair optimal coefficients; NOT deployable) for every
    group alone, G0 + group (incremental), all, all minus group (leave-one-out), rank-matched random (G0 + n random).
(2) DEPLOYABLE linear-in-d operator families with fixed coefficients per (depth bin, magnitude bin), fitted with per-pair
    normalized weights on one problem-group fold and evaluated on the other (2-fold cross-fit): heldout relative vector
    error ||T - That|| / ||T|| (Jacobi = 1). Features: d, W_h d (adapter-linear map), and rank-1 projections
    P_v d = v <v,d>/<v,v> for observable state vectors v (u, r, x, prev, e, adapter out, block activations, history).
(3) G6 offline bases from raw vectors: per depth bin SVD basis of fit-fold T (rank 8..256) -> heldout energy; reduced-
    rank regression d -> T and [d, W_h d] -> T (rank 8..256) -> heldout relative error.
(4) B2 mechanism summaries (frozen-nonlinearity responses, FD linearization error, branch norms, radial share) and G5
    downstream Fisher sensitivity of explained vs residual parts.

python analysis/corrop_v4_obs_report.py --store $LF_RAW/corrop/v4/v3_splits_policy/huginn/b1_pilot --out results/corrop_v4/B/b1_pilot.json
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True, nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--g6", type=int, default=1)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

rows, grams, raws = [], [], []
names = None
for st in args.store:
    for f in sorted(glob.glob(f"{st}/rows/*.jsonl")):
        uid_rows = [json.loads(l) for l in open(f)]
        if not uid_rows:
            continue
        u = uid_rows[0]["uid"]
        vf = f"{st}/vectors/{u.replace('/', '_')}.pt"
        if not os.path.exists(vf):
            continue
        V = torch.load(vf)
        names = V["names"]
        g0, r0 = len(grams), len(raws)
        grams += list(V["grams"])
        if V.get("raw") is not None:
            raws += list(V["raw"])
        for r in uid_rows:
            r["gi"] += g0
            if "ri" in r:
                r["ri"] += r0
            rows.append(r)
G = torch.stack(grams).double()  # [N, nv+1, nv+1]
N, nv1 = G.shape[0], G.shape[1]
nv = nv1 - 1
NI = {n: i for i, n in enumerate(names)}
GROUPS = {"G0": names[0:6], "G1": names[6:10], "G2": names[10:14], "G3": names[14:26], "G4": names[26:30],
          "G5a_coda_prev": ["coda_prev"], "G5b_lm_sketch": [f"lmsv{q}" for q in range(8)], "R": names[39:47]}
TT = G[:, nv, nv]
gi = torch.tensor([r["gi"] for r in rows])
G, TT = G[gi], TT[gi]
m = torch.tensor([r["m"] for r in rows], dtype=torch.double)
dep = torch.tensor([r["i"] for r in rows])
kk = torch.tensor([r["k"] for r in rows])
fold = torch.tensor([hash(r["group"]) % 2 for r in rows])  # PYTHONHASHSEED fixed below for reproducibility
grp_ids = sorted({r["group"] for r in rows})
fold = torch.tensor([grp_ids.index(r["group"]) % 2 for r in rows])


def energy(idx, mask=None):
    """oracle per-pair projection energy onto span(vectors idx) (rank-revealing pinv)"""
    idx = torch.tensor(idx)
    Gs = G[:, idx][:, :, idx]
    gs = G[:, idx, nv]
    ev, U = torch.linalg.eigh(Gs)
    cut = ev.max(-1, keepdim=True).values * 1e-9
    inv = torch.where(ev > cut, 1.0 / ev.clamp_min(1e-300), torch.zeros_like(ev))
    proj = torch.einsum("nij,nj,nkj,nk->n", U, inv, U, gs) if False else \
        ((U.transpose(1, 2) @ gs[..., None])[..., 0] ** 2 * inv).sum(-1)
    E = (proj / TT).clamp(0, 1)
    return E if mask is None else E[mask]


def summ(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return None
    q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9]))
    return {"mean": round(float(x.mean()), 4), "p10": round(float(q[0]), 4), "median": round(float(q[1]), 4),
            "p90": round(float(q[2]), 4), "n": int(x.numel())}


STRATA = {"all": torch.ones(len(rows), dtype=torch.bool),
          "late_small_m (i>=16, 1e-3<=m<0.1)": (dep >= 16) & (m >= 1e-3) & (m < 0.1),
          "m<1e-3": m < 1e-3, "1e-3<=m<1e-2": (m >= 1e-3) & (m < 1e-2), "1e-2<=m<0.1": (m >= 1e-2) & (m < 0.1),
          "0.1<=m<1": (m >= 0.1) & (m < 1), "m>=1": m >= 1}
for b in range(4):
    STRATA[f"depth {8 * b}-{8 * b + 7}"] = (dep >= 8 * b) & (dep < 8 * b + 8)
out = {"n_pairs": len(rows), "n_problems": len(grp_ids), "names": names, "groups": GROUPS, "oracle_energy": {},
       "single_vector_energy": {}, "deployable": {}, "g6": {}, "b2": {}, "g5": {}}
g0 = [NI[n] for n in GROUPS["G0"]]
allv = [NI[n] for n in names if not n.startswith("rand")]
for sname, msk in STRATA.items():
    if msk.sum() < 5:
        continue
    o = {"G0": summ(energy(g0, msk)), "all_nonrandom": summ(energy(allv, msk))}
    for gname, gv in GROUPS.items():
        if gname == "G0":
            continue
        ix = [NI[n] for n in gv]
        o[gname + "_alone"] = summ(energy(ix, msk))
        o["G0+" + gname] = summ(energy(sorted(set(g0 + ix)), msk))
        if gname != "R":
            o["all-" + gname] = summ(energy([v for v in allv if v not in ix], msk))
            o["G0+rand" + str(min(len(ix), 8))] = summ(energy(g0 + [NI[f"rand{q}"] for q in range(min(len(ix), 8))], msk))
    out["oracle_energy"][sname] = o
    out["single_vector_energy"][sname] = {n: summ(energy([NI[n]], msk)) for n in names[:30] + ["coda_prev", "lmsv0"]}

# ---------------------------------------------------------------------------------------- deployable linear-in-d fits
d_i, whd = NI["d"], NI["Whd"]


def feat_gram(spec):
    """features: 'd', 'Whd' (vectors in the store) or 'P:<name>' = v <v,d>/<v,v> -> per-pair Gram [N,F,F] and <f,T>"""
    F = len(spec)
    FG = torch.zeros(len(rows), F, F, dtype=torch.double)
    FT = torch.zeros(len(rows), F, dtype=torch.double)
    co = []  # (vector index, scale [N])
    for s in spec:
        if s.startswith("P:"):
            v = NI[s[2:]]
            vv = G[:, v, v].clamp_min(1e-300)
            sc = torch.where(G[:, v, v] > 1e-30, G[:, v, d_i] / vv, torch.zeros_like(vv))
            co.append((v, sc))
        else:
            co.append((NI[s], torch.ones(len(rows), dtype=torch.double)))
    for a, (va, sa) in enumerate(co):
        FT[:, a] = sa * G[:, va, nv]
        for b, (vb, sb) in enumerate(co):
            FG[:, a, b] = sa * sb * G[:, va, vb]
    return FG, FT


def bins_of():
    db = torch.div(dep, 8, rounding_mode="floor")
    mb = (m >= 0.1).long()
    return db * 2 + mb


FAM = {"jacobi(0)": [], "scalar d": ["d"], "lin_u (d,Pu)": ["d", "P:u"],
       "v3 lin_urxp (d,Pu,Pr,Px,Ppx)": ["d", "P:u", "P:r", "P:x", "P:px"],
       "Whd": ["Whd"], "d,Whd": ["d", "Whd"], "v3+Whd": ["d", "P:u", "P:r", "P:x", "P:px", "Whd"],
       "v3+Whd+prelude/adapter proj": ["d", "P:u", "P:r", "P:x", "P:px", "Whd", "P:e", "P:adp", "P:Wee"],
       "v3+Whd+block proj": ["d", "P:u", "P:r", "P:x", "P:px", "Whd"] + [f"P:b{b}_{n}" for b in range(4) for n in ("attn", "mlp")],
       "v3+Whd+history proj": ["d", "P:u", "P:r", "P:x", "P:px", "Whd", "P:dprev_lane", "P:hD_prev", "P:hi_prev"],
       "v3+Whd+coda proj": ["d", "P:u", "P:r", "P:x", "P:px", "Whd", "P:coda_prev"],
       "v3+rand(1) control": ["d", "P:u", "P:r", "P:x", "P:px", "P:rand0"]}
B = bins_of()
for fname, spec in FAM.items():
    res = {}
    if not spec:
        err = torch.ones(len(rows), dtype=torch.double)
        orc = torch.zeros(len(rows), dtype=torch.double)
    else:
        FG, FT = feat_gram(spec)
        err = torch.empty(len(rows), dtype=torch.double)
        w = 1.0 / TT.clamp_min(1e-300)
        for b in B.unique():
            for f_ in (0, 1):
                tr = (B == b) & (fold != f_)
                te = (B == b) & (fold == f_)
                if te.sum() == 0:
                    continue
                if tr.sum() < 3 * len(spec):
                    err[te] = float("nan")
                    continue
                A = (FG[tr] * w[tr, None, None]).sum(0)
                bb = (FT[tr] * w[tr, None]).sum(0)
                c = torch.linalg.solve(A + 1e-8 * A.diagonal().mean() * torch.eye(len(spec), dtype=A.dtype), bb)
                e2 = (TT[te] - 2 * FT[te] @ c + torch.einsum("i,nij,j->n", c, FG[te], c)) / TT[te]
                err[te] = e2.clamp_min(0).sqrt()
        # oracle (per-pair optimal) energy on the same d-linear span
        ev, U = torch.linalg.eigh(FG)
        inv = torch.where(ev > ev.max(-1, keepdim=True).values * 1e-9, 1.0 / ev.clamp_min(1e-300), torch.zeros_like(ev))
        orc = (((U.transpose(1, 2) @ FT[..., None])[..., 0] ** 2 * inv).sum(-1) / TT).clamp(0, 1)
    for sname, msk in STRATA.items():
        if msk.sum() < 5:
            continue
        res[sname] = {"heldout_rel_err": summ(err[msk]), "oracle_energy_same_span": summ(orc[msk])}
    out["deployable"][fname] = res

# ---------------------------------------------------------------------------------------- G6 offline bases (raw)
if args.g6 and raws:
    dev = args.device
    ri = torch.tensor([r.get("ri", -1) for r in rows])
    R = torch.stack(raws)  # [Nraw, 6, H] fp16: d, T, u, x, Whd, e
    for b in range(4):
        sel = (dep >= 8 * b) & (dep < 8 * b + 8) & (ri >= 0)
        if sel.sum() < 50:
            continue
        o = {}
        for f_ in (0, 1):
            tr = (sel & (fold != f_)).nonzero()[:, 0]
            te = (sel & (fold == f_)).nonzero()[:, 0]
            if len(tr) < 20 or len(te) < 5:
                continue
            Dtr = R[ri[tr], 0].float().to(dev)
            Ttr = R[ri[tr], 1].float().to(dev)
            Wtr = R[ri[tr], 4].float().to(dev)
            Dte = R[ri[te], 0].float().to(dev)
            Tte = R[ri[te], 1].float().to(dev)
            Wte = R[ri[te], 4].float().to(dev)
            sw = 1.0 / Ttr.norm(dim=1, keepdim=True).clamp_min(1e-30)
            _, _, Vt = torch.linalg.svd(Ttr * sw, full_matrices=False)
            for r_ in (8, 16, 32, 64, 128, 256):
                if r_ > Vt.shape[0]:
                    continue
                Bv = Vt[:r_]
                E = ((Tte @ Bv.T).norm(dim=1) ** 2 / Tte.norm(dim=1) ** 2)
                o.setdefault(f"T_basis_r{r_}_energy", []).append(E.cpu())
                for nm, Xtr, Xte in (("d", Dtr, Dte), ("d+Whd", torch.cat([Dtr, Wtr], 1), torch.cat([Dte, Wte], 1))):
                    xs = 1.0 / Dtr.norm(dim=1, keepdim=True).clamp_min(1e-30)
                    _, _, Vx = torch.linalg.svd(Xtr * xs, full_matrices=False)
                    Vx = Vx[:r_].T
                    Z = (Xtr @ Vx) * sw
                    Bm = torch.linalg.solve(Z.T @ Z + 1e-6 * torch.eye(r_, device=dev) * (Z.T @ Z).diagonal().mean(),
                                            Z.T @ (Ttr * sw))
                    That = (Xte @ Vx) @ Bm
                    e = (That - Tte).norm(dim=1) / Tte.norm(dim=1)
                    o.setdefault(f"rrr_{nm}_r{r_}_heldout_rel_err", []).append(e.cpu())
        out["g6"][f"depth {8 * b}-{8 * b + 7}"] = {k: summ(torch.cat(v).double()) for k, v in o.items()}

# ---------------------------------------------------------------------------------------- B2 / G5 summaries
b2 = [r for r in rows if "b2" in r]
for sname, cond in (("late m<0.1 (i>=16)", lambda r: r["i"] >= 16 and r["m"] < 0.1),
                    ("early/large m>=0.1", lambda r: r["m"] >= 0.1), ("all", lambda r: True)):
    sub = [r for r in b2 if cond(r)]
    if not sub:
        continue
    o = {}
    for key in ("frz_all", "free_norm", "free_attn", "free_gate", "lin_err", "radial_share", "cos_Whd_T"):
        o[key] = summ(torch.tensor([r["b2"][key] for r in sub], dtype=torch.double))
    o["cos_d_T"] = summ(torch.tensor([r["cos_dT"] for r in sub], dtype=torch.double))
    br = torch.tensor([r["b2"]["branch"] for r in sub], dtype=torch.double)  # [n, 12] per block: attn, mlp, cos
    o["branch_mean"] = {f"block{b}": {"attn_rel": round(float(br[:, 3 * b].mean()), 4),
                                      "mlp_rel": round(float(br[:, 3 * b + 1].mean()), 4),
                                      "cos_attn_mlp": round(float(br[:, 3 * b + 2].mean()), 4)} for b in range(4)}
    out["b2"][sname] = o
g5 = [r for r in rows if "g5" in r]
for sname, cond in (("late m<0.1 (i>=16)", lambda r: r["i"] >= 16 and r["m"] < 0.1),
                    ("early/large m>=0.1", lambda r: r["m"] >= 0.1), ("all", lambda r: True)):
    sub = [r for r in g5 if cond(r) and "residual" in r["g5"] and "T" in r["g5"]]
    if not sub:
        continue
    o = {k: summ(torch.tensor([r["g5"][k] for r in sub], dtype=torch.double))
         for k in ("T", "explained_duWhd", "residual", "E_duWhd", "E_G0G2")}
    o["residual_over_T_sensitivity"] = summ(torch.tensor([r["g5"]["residual"] / max(r["g5"]["T"], 1e-30) for r in sub],
                                                         dtype=torch.double))
    out["g5"][sname] = o
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
print("pairs", len(rows), "problems", len(grp_ids))
for s in ("all", "late_small_m (i>=16, 1e-3<=m<0.1)", "0.1<=m<1"):
    if s in out["oracle_energy"]:
        o = out["oracle_energy"][s]
        print(s, "G0", o["G0"]["mean"], "all", o["all_nonrandom"]["mean"],
              {k: v["mean"] for k, v in o.items() if k.startswith("G0+") and v})
for f, r in out["deployable"].items():
    s = r.get("late_small_m (i>=16, 1e-3<=m<0.1)") or {}
    a = r.get("all") or {}
    print(f"{f:40s} late err {s.get('heldout_rel_err', {}) and s['heldout_rel_err']['mean']} "
          f"oracleE {s.get('oracle_energy_same_span', {}) and s['oracle_energy_same_span']['mean']} | all err "
          f"{a.get('heldout_rel_err', {}) and a['heldout_rel_err']['mean']}")
