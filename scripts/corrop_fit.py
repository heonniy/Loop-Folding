"""corrop-v2 C2: offline structured operator tournament on actual parallel-correction traces.

Input: trace stores written by scripts/corrop_window.py (tr/<t>/<win>/<method>/<k>/{x,c,T,y}). Samples are
(depth i, x_j, c_j, T_j = F(h_j) - F(x_j), y_j = F(x_j), r_j = y_j - x_{j+1}) at window-inner depths with c != 0, i.e.
the exact correction recurrence c_{j+1} = r_{j+1} + T(x_j, c_j). Pair modes:
  c : (x, c, T)           true correction -> true T (an operator exact on these pairs makes one round exact)
  d : (x^k, d, T_d)       on-policy secant pairs between successive rounds of the same method (d = c^k - c^{k+1})
Families (fit on --fit stores, evaluated on --eval stores, no oracle features: obs = x, y, r and d only):
  zero, identity, scalar_shared, scalar_depth, scalar_clip, magscalar (state-conditioned signed scalar),
  radtan (normalization-aware radial/tangential), diag (ridge toward alpha_i I), block (contiguous blocks),
  geom (signed parallel + observable-basis rotation), lowrank (alpha_i I + reduced-rank ridge, ranks/ridges,
  shared vs per-depth basis, input-POD and random-basis controls), binned (magnitude-gated experts),
  coarse_quad (Parareal / OpInf quadratic reduced model), lag (direct causal residual lag kernel).
Vector metrics: energy-weighted relative error sum||A-T||^2 / sum||T||^2, median per-sample ||A-T||/||T||, cosine,
% beating zero and identity, by depth bin / round / magnitude bin. Every family's batched predictor is checked
against the Op.apply used in rollouts on a sample (consistency).
Writes: results JSON (public, aggregates only) and a profile .pt (local, $LF_RAW; parameters, never committed).

python scripts/corrop_fit.py --model ouro14t --fit c1_breadth --eval c1_breadth --out results/corrop/C2/...
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.data import stable_int  # noqa: E402
from loopfold import corrop as CO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--fit", required=True, help="store name(s) under corrop/v2/fit/<model>/ (comma)")
ap.add_argument("--eval", default="", help="store name(s) under corrop/v2/cal/<model>/ (comma)")
ap.add_argument("--fit_split", default="fit")
ap.add_argument("--eval_split", default="cal")
ap.add_argument("--pairs", default="c", choices=["c", "d", "cd"])
ap.add_argument("--methods", default="", help="restrict trace methods (comma); default all")
ap.add_argument("--max_k", type=int, default=9)
ap.add_argument("--floor", type=float, default=1e-4, help="drop pairs with ||c|| <= floor*||x|| (fp32 floor)")
ap.add_argument("--cmax", type=float, default=3.0, help="drop iterates of diverged trajectories: ||c|| > cmax*||h||")
ap.add_argument("--ranks", default="4,8,16,32,64,128,256")
ap.add_argument("--ridges", default="1e-4,1e-2,1e-1,1")
ap.add_argument("--families", default="all")
ap.add_argument("--profile_out", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--max_samples", type=int, default=120000)
ap.add_argument("--exclude_ds", default="", help="C6 OOD: drop these datasets (comma) from the FIT split before fitting "
                "(rollout-level leave-datasets-out profile); eval split untouched")
ap.add_argument("--lodo", default="", help="C6 leave-one-dataset-out mode: comma families; for each dataset d fit on fit-split "
                "samples of the other datasets and on all datasets, evaluate both on eval-split samples of d (vector metrics); "
                "writes only the LODO table")
ap.add_argument("--goal", default="", help="goal store name written by scripts/corrop_goal.py (e.g. goal_c4) in the fit and "
                "eval splits: adds goal-metric (readout-Fisher) evaluation of every family and goal-weighted geom fits")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
dev = args.device
torch.backends.cuda.matmul.allow_tf32 = False
t_start = time.time()
SPLIT = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "c1f", f"split_{args.model}.json")))


# ------------------------------------------------------------------------------------------------ load
def load(split, names):
    from safetensors.torch import load_file
    S = defaultdict(list)
    meths = set(args.methods.split(",")) if args.methods else None
    for name in names.split(","):
        root = f"{RAW}/corrop/v2/{split}/{args.model}/{name}"
        for vf in sorted(glob.glob(f"{root}/vectors/*.safetensors")):
            key = os.path.basename(vf)[:-12]
            done = f"{root}/done/{key}.json"
            if not os.path.exists(done):
                continue
            uid = json.load(open(done))["uid"]
            grp = SPLIT["group"][uid]
            V = load_file(vf)
            tr = defaultdict(dict)
            for kk, v in V.items():
                if kk.startswith("tr/"):
                    _, t, wid, m, k, f = kk.split("/")
                    tr[(t, wid, m, int(k))][f] = v
            for (t, wid, m, k), d in tr.items():
                if meths and m not in meths or k > args.max_k:
                    continue
                if k == 0 and m != "jac":  # round 0 (initial predictor) identical for all methods: dedupe
                    continue
                a, W = map(int, wid[1:].split("w"))
                X, C, T, Y = (d[f].float() for f in ("x", "c", "T", "y"))
                nxt = tr.get((t, wid, m, k + 1))
                S["seq"].append((a, W, (Y - X[1:]).half(), C[1:].half(), k))
                for j in range(1, W):
                    if float(C[j].norm()) <= args.floor * float(X[j].norm()):  # exact / fp32-floor corrections
                        continue
                    if float(C[j].norm()) > args.cmax * float((X[j] + C[j]).norm()):  # diverged iterate (|x| >> |h|)
                        S["n_diverged"].append(1)
                        continue
                    base = dict(i=a + j, j=j, k=k, W=W, a=a, m=m, uid=uid, grp=grp, t=int(t))
                    r = Y[j] - X[j + 1]
                    if "c" in args.pairs:
                        S["x"].append(X[j]); S["dd"].append(C[j]); S["T"].append(T[j]); S["y"].append(Y[j])
                        S["r"].append(r); S["meta"].append(dict(base, pair="c"))
                    if "d" in args.pairs and nxt is not None:
                        dd = C[j] - nxt["c"][j].float()
                        if float(dd.norm()) > args.floor * float(X[j].norm()):
                            S["x"].append(X[j]); S["dd"].append(dd); S["T"].append(T[j] - nxt["T"][j].float())
                            S["y"].append(Y[j]); S["r"].append(r); S["meta"].append(dict(base, pair="d"))
    if not S["x"]:
        return None
    n = len(S["x"])
    idx = list(range(n))
    if n > args.max_samples:  # deterministic subsample by hash
        idx = sorted(idx, key=lambda q: stable_int(f"sub|{S['meta'][q]['uid']}|{q}"))[:args.max_samples]
    out = {f: torch.stack([S[f][q] for q in idx]).to(dev) for f in ("x", "dd", "T", "y", "r")}
    out["meta"] = [S["meta"][q] for q in idx]
    out["seq"] = S["seq"]
    out["i"] = torch.tensor([m["i"] for m in out["meta"]], device=dev)
    out["k"] = torch.tensor([m["k"] for m in out["meta"]], device=dev, dtype=torch.float)
    out["a"] = torch.tensor([m["a"] for m in out["meta"]], device=dev)
    bad = ~torch.isfinite(torch.cat([out[f] for f in ("x", "dd", "T", "y", "r")], 1)).all(1)
    out["n_nonfinite"] = int(bad.sum())
    out["n_diverged_dropped"] = len(S["n_diverged"])
    if bad.any():
        keep = ~bad
        for f in ("x", "dd", "T", "y", "r", "i", "k", "a"):
            out[f] = out[f][keep]
        out["meta"] = [m for m, kp in zip(out["meta"], keep.tolist()) if kp]
    return out


FIT = load(args.fit_split, args.fit)
if args.exclude_ds:
    _ex = set(args.exclude_ds.split(","))
    _keep = torch.tensor([SPLIT["meta"][m["uid"]]["ds"] not in _ex for m in FIT["meta"]])
    print(json.dumps({"exclude_ds": sorted(_ex), "fit_kept": int(_keep.sum()), "fit_total": len(_keep)}), flush=True)
    for f in ("x", "dd", "T", "y", "r", "i", "k", "a"):
        FIT[f] = FIT[f][_keep.to(FIT[f].device)]
    FIT["meta"] = [m for m, kp in zip(FIT["meta"], _keep.tolist()) if kp]
EV = load(args.eval_split, args.eval) if args.eval else None


def attach_goal(S, split):
    """attach readout-Fisher factors L_{i+1} [H,k] (corrop_goal.py, OFFLINE ORACLE: used for fitting/evaluation only,
    never as a deployed feature) to samples whose (uid, pos, output depth i+1) has a factor. T_i lands in h_{i+1}."""
    if S is None or not args.goal:
        return
    from safetensors.torch import load_file
    root = f"{RAW}/corrop/v2/{split}/{args.model}/{args.goal}"
    bank = {}
    for vf in sorted(glob.glob(f"{root}/vectors/*.safetensors")):
        done = f"{root}/done/{os.path.basename(vf)[:-12]}.json"
        if not os.path.exists(done):
            continue
        uid = json.load(open(done))["uid"]
        for kk, v in load_file(vf).items():
            if kk.startswith("L/"):
                _, t, i = kk.split("/")
                bank[(uid, int(t), int(i))] = v
    idx, keys, kid = [], {}, []
    for q, m in enumerate(S["meta"]):
        key = (m["uid"], m["t"], m["i"] + 1)
        if key in bank:
            idx.append(q)
            kid.append(keys.setdefault(key, len(keys)))
    S["g_n_bank"] = len(bank)
    if not idx:
        return
    S["g_idx"] = torch.tensor(idx, device=dev)
    S["g_key"] = torch.tensor(kid, device=dev)
    S["g_L"] = torch.stack([bank[k] for k in keys]).to(dev)  # [M,H,k] fp16


attach_goal(FIT, args.fit_split)
attach_goal(EV, args.eval_split)
if args.goal:
    print(json.dumps({"goal_samples": [len(S["g_idx"]) if S is not None and "g_idx" in S else 0 for S in (FIT, EV)],
                      "goal_bank": [S.get("g_n_bank", 0) if S is not None else 0 for S in (FIT, EV)]}), flush=True)


def goal_proj(S, V, sel=None, bs=1024):
    """L^T v for goal samples: V [n_goal,H] (rows aligned with S['g_idx'][sel]) -> [n_goal,k]"""
    key = S["g_key"] if sel is None else S["g_key"][sel]
    out = []
    for b in range(0, len(key), bs):
        Lb = S["g_L"][key[b:b + bs]].float()
        out.append(torch.einsum("nhk,nh->nk", Lb, V[b:b + bs]))
    return torch.cat(out) if out else torch.zeros(0, device=dev)


def goal_metrics(P, E):
    """quadratic KL contribution of the operator error at the next depth: sum||L^T(P-T)||^2 / sum||L^T T||^2
    (and per-sample fraction beating zero / identity in the goal metric)"""
    if E is None or "g_idx" not in E:
        return None
    gi = E["g_idx"]
    eP = goal_proj(E, P[gi] - E["T"][gi])
    eT = goal_proj(E, E["T"][gi])
    eI = goal_proj(E, E["dd"][gi] - E["T"][gi])
    a, b, c = eP.pow(2).sum(1), eT.pow(2).sum(1), eI.pow(2).sum(1)
    w = 1.0 / E["dd"][gi].norm(dim=1).clamp_min(1e-30) ** 2
    return {"n": int(len(gi)), "goal_rel": float(a.sum() / b.sum().clamp_min(1e-30)),
            "goal_rel_d": float((w * a).sum() / (w * b).sum().clamp_min(1e-30)),
            "goal_beat_zero": float((a < b).float().mean()), "goal_beat_identity": float((a < c).float().mean()),
            "goal_T_share": float(b.sum() / (E["T"][gi].pow(2).sum(1)).sum().clamp_min(1e-30))}
assert FIT is not None, "no fit samples"
H = FIT["x"].shape[1]
DEPTHS = int(max(FIT["i"].max(), EV["i"].max() if EV else 0)) + 2
print(json.dumps({"model": args.model, "fit_n": len(FIT["meta"]), "eval_n": len(EV["meta"]) if EV else 0, "H": H,
                  "nonfinite": [FIT["n_nonfinite"], EV["n_nonfinite"] if EV else 0],
                  "diverged_dropped": [FIT["n_diverged_dropped"], EV["n_diverged_dropped"] if EV else 0]}), flush=True)


def rowdot(a, b):
    return (a * b).sum(1)


# ------------------------------------------------------------------------------------------------ fitters
# each returns (predict(S) -> [N,H], op_spec for the profile or None, n_params)
def depth_table(num, den, shrink=0.0, prior=None):
    """per-depth ratio num/den with fallback to pooled value for unseen depths"""
    pooled = float(num.sum() / den.sum().clamp_min(1e-30))
    tab = torch.full((DEPTHS,), pooled, device=dev)
    for i in range(DEPTHS):
        pass
    return tab, pooled


def per_depth_scalar(S, clip=None):
    cd = rowdot(S["dd"], S["T"])
    dd = rowdot(S["dd"], S["dd"])
    pooled = float(cd.sum() / dd.sum())
    tab = torch.full((DEPTHS,), pooled, device=dev)
    for i in S["i"].unique().tolist():
        msk = S["i"] == i
        tab[i] = cd[msk].sum() / dd[msk].sum()
    if clip:
        tab = tab.clamp(*clip)
    return tab


def f_zero(S):
    return (lambda E: torch.zeros_like(E["T"])), {"cls": "ZeroOp", "kwargs": {}}, 0


def f_identity(S):
    return (lambda E: E["dd"].clone()), {"cls": "ScalarOp", "kwargs": {"alpha": 1.0}}, 0


def f_scalar_shared(S):
    a = float(rowdot(S["dd"], S["T"]).sum() / rowdot(S["dd"], S["dd"]).sum())
    return (lambda E: a * E["dd"]), {"cls": "ScalarOp", "kwargs": {"alpha": a}}, 1


def f_scalar_depth(S, clip=None):
    tab = per_depth_scalar(S, clip)
    return (lambda E: tab[E["i"]][:, None] * E["dd"]), {"cls": "ScalarOp", "kwargs": {"alpha": tab.cpu()}}, DEPTHS


def mag_feats(E):
    xn = E["x"].norm(dim=1).clamp_min(1e-30)
    u = E["y"] - E["x"]
    return torch.stack([torch.ones_like(xn), torch.log(E["dd"].norm(dim=1) / xn + 1e-12),
                        torch.log(E["r"].norm(dim=1) / xn + 1e-12),
                        rowdot(E["dd"], u) / (E["dd"].norm(dim=1) * u.norm(dim=1) + 1e-30), E["k"]], 1)


def f_magscalar(S, lam=1e-3):
    G = mag_feats(S)
    w = rowdot(S["dd"], S["dd"])
    b = rowdot(S["dd"], S["T"])
    coef = torch.zeros(DEPTHS, 5, device=dev)
    pooled = None
    for i in [None] + S["i"].unique().tolist():
        msk = torch.ones_like(w, dtype=torch.bool) if i is None else (S["i"] == i)
        if i is not None and msk.sum() < 20:
            continue
        A = (G[msk] * w[msk, None]).T @ G[msk]
        A = A + lam * torch.trace(A) / 5 * torch.eye(5, device=dev)
        th = torch.linalg.solve(A, G[msk].T @ b[msk])
        if i is None:
            pooled = th
            coef[:] = th
        else:
            coef[i] = th
    lo, hi = -2.0, 3.0

    def pred(E):
        a = (mag_feats(E) * coef[E["i"]]).sum(1).clamp(lo, hi)
        return a[:, None] * E["dd"]
    return pred, {"cls": "MagScalarOp", "kwargs": {"coef": coef.cpu(), "lo": lo, "hi": hi}}, coef.numel()


def f_radtan(S):
    u = S["x"] / S["x"].norm(dim=1, keepdim=True)
    dr = rowdot(S["dd"], u)[:, None] * u
    dt = S["dd"] - dr
    ar = torch.zeros(DEPTHS, device=dev)
    at = torch.zeros(DEPTHS, device=dev)
    for i in [None] + S["i"].unique().tolist():
        msk = torch.ones(len(u), dtype=torch.bool, device=dev) if i is None else (S["i"] == i)
        A = torch.tensor([[rowdot(dr[msk], dr[msk]).sum(), rowdot(dr[msk], dt[msk]).sum()],
                          [rowdot(dt[msk], dr[msk]).sum(), rowdot(dt[msk], dt[msk]).sum()]], device=dev)
        b = torch.stack([rowdot(dr[msk], S["T"][msk]).sum(), rowdot(dt[msk], S["T"][msk]).sum()])
        th = torch.linalg.solve(A + 1e-6 * torch.trace(A) * torch.eye(2, device=dev), b)
        if i is None:
            ar[:], at[:] = th[0], th[1]
        else:
            ar[i], at[i] = th[0], th[1]

    def pred(E):
        uu = E["x"] / E["x"].norm(dim=1, keepdim=True)
        r_ = rowdot(E["dd"], uu)[:, None] * uu
        return ar[E["i"]][:, None] * r_ + at[E["i"]][:, None] * (E["dd"] - r_)
    return pred, {"cls": "RadTanOp", "kwargs": {"a_rad": ar.cpu(), "a_tan": at.cpu()}}, 2 * DEPTHS


def f_diag(S, lam=1.0, shared=False):
    """coordinate diagonal, ridge-shrunk toward the per-depth scalar: delta = (sum c T + lam*mu*alpha)/(sum c^2 + lam*mu)"""
    alpha = per_depth_scalar(S)
    num = torch.zeros(DEPTHS, H, device=dev)
    den = torch.zeros(DEPTHS, H, device=dev)
    ii = torch.zeros_like(S["i"]) if shared else S["i"]
    num.index_add_(0, ii, S["dd"] * S["T"])
    den.index_add_(0, ii, S["dd"] ** 2)
    mu = den.mean(1, keepdim=True).clamp_min(1e-30)
    a0 = alpha[:, None] if not shared else per_depth_scalar(dict(S, i=torch.zeros_like(S["i"])))[0]
    diag = (num + lam * mu * a0) / (den + lam * mu)
    if shared:
        diag = diag[:1].repeat(DEPTHS, 1)
    else:
        seen = torch.zeros(DEPTHS, dtype=torch.bool, device=dev)
        seen[S["i"].unique()] = True
        diag[~seen] = alpha[~seen][:, None]
    return (lambda E: diag[E["i"]] * E["dd"]), {"cls": "DiagOp", "kwargs": {"diag": diag.cpu()}}, \
        (H if shared else DEPTHS * H)


def f_block(S, nb=16):
    """contiguous coordinate blocks: per depth, per block scalar (block-diag with scalar blocks)"""
    bs = math.ceil(H / nb)
    blk = torch.arange(H, device=dev) // bs
    num = torch.zeros(DEPTHS, nb, device=dev)
    den = torch.zeros(DEPTHS, nb, device=dev)
    for b in range(nb):
        msk = blk == b
        num[:, b].index_add_(0, S["i"], rowdot(S["dd"][:, msk], S["T"][:, msk]))
        den[:, b].index_add_(0, S["i"], rowdot(S["dd"][:, msk], S["dd"][:, msk]))
    alpha = per_depth_scalar(S)
    tab = torch.where(den > 0, num / den.clamp_min(1e-30), alpha[:, None])
    diag = tab[:, blk]
    return (lambda E: diag[E["i"]] * E["dd"]), {"cls": "DiagOp", "kwargs": {"diag": diag.cpu()}}, DEPTHS * nb


def geom_basis(E):
    """batched obs_basis(d, obs, use_prev=False): [N,3,H] slots (step y-x, residual r, state x) orth. to d"""
    dh = E["dd"] / E["dd"].norm(dim=1, keepdim=True).clamp_min(1e-30)
    Q = []
    for v in (E["y"] - E["x"], E["r"], E["x"]):
        w = v - rowdot(v, dh)[:, None] * dh
        for q in Q:
            w = w - rowdot(w, q)[:, None] * q
        n = w.norm(dim=1, keepdim=True)
        ok = n > 1e-6 * (v.norm(dim=1, keepdim=True) + 1e-30)
        Q.append(torch.where(ok, w / n.clamp_min(1e-30), torch.zeros_like(w)))
    return torch.stack(Q, 1)


def f_geom(S, slots=(0, 1, 2)):
    """T ~ alpha_i d + ||d|| sum_b gamma_ib q_b ; slots ablate the observable directions (0 step, 1 residual, 2 state;
    Gram-Schmidt order, each orthogonal to d and the previous slots)"""
    Q = geom_basis(S)
    dn = S["dd"].norm(dim=1)
    alpha = per_depth_scalar(S)  # parallel part decouples (Q orthogonal to d)
    gam = torch.zeros(DEPTHS, 3, device=dev)
    proj = torch.einsum("nbh,nh->nb", Q, S["T"]) * dn[:, None]  # ||d|| q_b . T
    den = (dn ** 2)[:, None] * (Q.norm(dim=2) > 0).float()
    pooled = proj.sum(0) / den.sum(0).clamp_min(1e-30)
    gam[:] = pooled
    for i in S["i"].unique().tolist():
        msk = S["i"] == i
        gam[i] = proj[msk].sum(0) / den[msk].sum(0).clamp_min(1e-30)
    for b in range(3):
        if b not in slots:
            gam[:, b] = 0.0

    def pred(E):
        QQ = geom_basis(E)
        return alpha[E["i"]][:, None] * E["dd"] + E["dd"].norm(dim=1)[:, None] * torch.einsum(
            "nb,nbh->nh", gam[E["i"]], QQ)
    return pred, {"cls": "GeomOp", "kwargs": {"alpha": alpha.cpu(), "gamma": gam.cpu(), "use_prev": False}}, 4 * DEPTHS


def f_geom_goal(S, lam=1e-3):
    """geom with coefficients chosen to minimize the goal (readout-Fisher) error: per depth weighted LS of
    L^T T on the 4 features L^T [d, ||d|| q1, ||d|| q2, ||d|| q3], weight 1/||d||^2; depths without goal samples keep the
    energy-fit coefficients. Deployable: the fitted coefficients use only observables at run time."""
    pred0, spec0, npar = f_geom(S)
    alpha = spec0["kwargs"]["alpha"].clone().to(dev)
    gam = spec0["kwargs"]["gamma"].clone().to(dev)
    if "g_idx" not in S:
        raise RuntimeError("no goal samples (use --goal)")
    gi = S["g_idx"]
    Q = geom_basis({f: S[f][gi] for f in ("x", "dd", "y", "r")})
    dn = S["dd"][gi].norm(dim=1)
    feats = [S["dd"][gi]] + [dn[:, None] * Q[:, b] for b in range(3)]
    G = torch.stack([goal_proj(S, f_) for f_ in feats], 2)  # [n,k,4]
    y = goal_proj(S, S["T"][gi])  # [n,k]
    w = 1.0 / dn.clamp_min(1e-30) ** 2
    ii = S["i"][gi]
    fitted = []
    for i in ii.unique().tolist():
        m = ii == i
        A = torch.einsum("n,nkb,nkc->bc", w[m], G[m], G[m]).double()
        bvec = torch.einsum("n,nkb,nk->b", w[m], G[m], y[m]).double()
        A = A + lam * torch.trace(A) / 4 * torch.eye(4, device=dev, dtype=torch.float64)
        th = torch.linalg.solve(A, bvec).float()
        alpha[i], gam[i] = th[0], th[1:]
        fitted.append(i)

    def pred(E):
        QQ = geom_basis(E)
        return alpha[E["i"]][:, None] * E["dd"] + E["dd"].norm(dim=1)[:, None] * torch.einsum("nb,nbh->nh", gam[E["i"]], QQ)
    return pred, {"cls": "GeomOp", "kwargs": {"alpha": alpha.cpu(), "gamma": gam.cpu(), "use_prev": False},
                  "goal_fitted_depths": fitted}, npar


def ridge_map(Cm, Rm, lam):
    """B = R^T C (C^T C + lam*tr/H I)^-1 : maps d -> residual target (H x H), fit in float64 for stability"""
    G = (Cm.T @ Cm).double()
    G = G + lam * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0], device=dev, dtype=torch.float64)
    return torch.linalg.solve(G, (Cm.T @ Rm).double()).T.float()  # [H,H] : r_hat = B d


def f_lowrank(S, rank, lam, shared_basis=True, basis="rrr", seed=0):
    """A = alpha_i I + U V^T (shared across depths, or per depth). basis: rrr (reduced-rank ridge regression on the
    residual T - alpha_i d), inpod (V spanned by input-correction PCA, U by ridge in that subspace), rand (random V)"""
    alpha = per_depth_scalar(S)
    Rt = S["T"] - alpha[S["i"]][:, None] * S["dd"]
    groups = [None] if shared_basis else S["i"].unique().tolist()
    Us = torch.zeros(1 if shared_basis else DEPTHS, H, rank, device=dev)
    Vs = torch.zeros_like(Us)
    for g in groups:
        msk = torch.ones(len(Rt), dtype=torch.bool, device=dev) if g is None else S["i"] == g
        Cm, Rm = S["dd"][msk], Rt[msk]
        sc = Cm.norm(dim=1, keepdim=True).clamp_min(1e-30)  # relative (scale-free) weighting of samples
        Cm, Rm = Cm / sc, Rm / sc
        if basis == "rrr":
            B = ridge_map(Cm, Rm, lam)
            Yh = Cm @ B.T
            Ur = torch.linalg.svd(Yh, full_matrices=False)[2][:rank].T  # top right-sing. vectors of fitted [N,H]
            U, V = Ur, B.T @ Ur  # r_hat ~ Ur Ur^T B d
        else:
            if basis == "inpod":
                Vb = torch.linalg.svd(Cm, full_matrices=False)[2][:rank].T
            else:
                g_ = torch.Generator(device="cpu").manual_seed(seed)
                Vb = torch.linalg.qr(torch.randn(H, rank, generator=g_).to(dev))[0]
            Z = Cm @ Vb  # [N,r]
            G = Z.T @ Z
            G = G + lam * torch.trace(G) / rank * torch.eye(rank, device=dev)
            Wt = torch.linalg.solve(G, Z.T @ Rm)  # [r,H]
            U, V = Wt.T, Vb
        k = 0 if g is None else g
        Us[k], Vs[k] = U, V
    if not shared_basis:  # unseen depths: zero low-rank part
        pass

    def pred(E):
        out = alpha[E["i"]][:, None] * E["dd"]
        if shared_basis:
            return out + (E["dd"] @ Vs[0]) @ Us[0].T
        for i in E["i"].unique().tolist():  # per-depth basis (loop: no [N,H,r] materialization)
            msk = E["i"] == i
            out[msk] = out[msk] + (E["dd"][msk] @ Vs[i]) @ Us[i].T
        return out
    spec = {"cls": "LowRankOp", "kwargs": {"alpha": alpha.cpu(), "U": Us.cpu(), "V": Vs.cpu()}}
    return pred, spec, DEPTHS + 2 * Us.numel()


def f_binned(S, nexp=4, inner="scalar_depth"):
    g = torch.log(S["dd"].norm(dim=1) / S["x"].norm(dim=1) + 1e-12)
    qs = torch.quantile(g, torch.linspace(0, 1, nexp + 1, device=dev)[1:-1]).tolist()
    edges = [qs] * DEPTHS
    b = torch.zeros_like(g, dtype=torch.long)
    for e in qs:
        b += (g > e).long()
    exps, preds, specs = [], [], []
    for q in range(nexp):
        msk = b == q
        sub = {f: S[f][msk] for f in ("x", "dd", "T", "y", "r", "i", "k")}
        p, sp, _ = FAM[inner](sub)
        preds.append(p)
        specs.append(sp)

    def pred(E):
        gg = torch.log(E["dd"].norm(dim=1) / E["x"].norm(dim=1) + 1e-12)
        bb = torch.zeros_like(gg, dtype=torch.long)
        for e in qs:
            bb += (gg > e).long()
        out = torch.zeros_like(E["T"])
        for q in range(nexp):
            msk = bb == q
            if msk.any():
                out[msk] = preds[q]({f: E[f][msk] for f in ("x", "dd", "T", "y", "r", "i", "k")})
        return out
    return pred, {"cls": "BinnedOp", "kwargs": {"edges": edges, "experts": specs}}, nexp * DEPTHS


def f_anchor(S, inner, min_n=200):
    """AnchorOp: one inner-family expert per window anchor a (>= min_n samples), pooled inner fit as fallback"""
    p_all, sp_all, n_all = FAM[inner](S)
    anchors, preds, specs = [], [], []
    for a in S["a"].unique().tolist():
        msk = S["a"] == a
        if int(msk.sum()) < min_n:
            continue
        sub = {f: S[f][msk] for f in ("x", "dd", "T", "y", "r", "i", "k", "a")}
        p, sp, _ = FAM[inner](sub)
        anchors.append(int(a)); preds.append(p); specs.append(sp)

    def pred(E):
        out = p_all(E)
        for a, p in zip(anchors, preds):
            m = E["a"] == a
            if m.any():
                out[m] = p({f: E[f][m] for f in ("x", "dd", "T", "y", "r", "i", "k", "a")})
        return out
    return pred, {"cls": "AnchorOp", "kwargs": {"anchors": anchors, "experts": specs, "fallback": sp_all}}, \
        n_all * (len(anchors) + 1)


def quadf(q):
    r = q.shape[1]
    iu = torch.triu_indices(r, r, device=q.device)
    return (q[:, :, None] * q[:, None, :])[:, iu[0], iu[1]]


def f_coarse(S, rank=16, lam=1e-2):
    """Parareal/OpInf coarse model: B = POD of T (output-correction space); per depth fit
    B^T(T - a_i d) ~ M_i (q1-q0) + Hq_i (quad(q1)-quad(q0)), q = B^T x (reduced nonlinear propagator difference)"""
    alpha = per_depth_scalar(S)
    B = torch.linalg.svd(S["T"] / S["T"].norm(dim=1, keepdim=True).clamp_min(1e-30), full_matrices=False)[2][:rank].T
    nq = rank * (rank + 1) // 2
    Mq = torch.zeros(DEPTHS, rank, rank, device=dev)
    Hq = torch.zeros(DEPTHS, rank, nq, device=dev)
    sc = S["x"].norm(dim=1, keepdim=True)

    def design(E):
        q0, dq = E["x"] @ B, E["dd"] @ B
        return torch.cat([dq, CO.CoarseOp.quad_diff(q0, dq)], 1)
    Z = design(S)
    tgt = (S["T"] - alpha[S["i"]][:, None] * S["dd"]) @ B
    w = 1.0 / S["dd"].norm(dim=1).clamp_min(1e-30)
    for i in [None] + S["i"].unique().tolist():
        msk = torch.ones(len(Z), dtype=torch.bool, device=dev) if i is None else S["i"] == i
        if msk.sum() < 10:
            continue
        Zm, Tm = Z[msk] * w[msk, None], tgt[msk] * w[msk, None]
        G = (Zm.T @ Zm).double()
        G = G + lam * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0], device=dev, dtype=torch.float64)
        th = torch.linalg.solve(G, (Zm.T @ Tm).double()).float().T  # [r, r+nq]
        if i is None:
            Mq[:], Hq[:] = th[:, :rank], th[:, rank:]
        else:
            Mq[i], Hq[i] = th[:, :rank], th[:, rank:]

    def pred(E):
        Zd = design(E)
        dq = torch.einsum("nk,nrk->nr", Zd, torch.cat([Mq, Hq], 2)[E["i"]])
        return alpha[E["i"]][:, None] * E["dd"] + dq @ B.T
    spec = {"cls": "CoarseOp", "kwargs": {"M_alpha": alpha.cpu(), "B": B.cpu(), "Mq": Mq.cpu(), "Hq": Hq.cpu()}}
    return pred, spec, Mq.numel() + Hq.numel() + B.numel()


def seq_grams(seqs):
    """per teacher-forced round sequence: Gram of [R; C] rows (2W x 2W, float64, CPU), one GPU matmul + one transfer
    each (the lag kernel fit/eval below only needs inner products)"""
    out = []
    for a, W, R, C, k in seqs:
        Z = torch.cat([R, C]).to(dev).float()
        out.append((a, W, (Z @ Z.T).double().cpu()))
    return out


def fit_lag(grams, q, shared=False, lam=1e-6):
    """causal residual lag kernel: c_{j+1} ~ r_j + sum_{l=1..min(q,j)} kappa_{i,l} r_{j-l}, i = a+j+1 (scalar per
    target depth and lag; shared=True: one kappa_l for all depths). LS via per-depth lag Gram matrices.
    Rows: R[j] (residual) and C[j] (true correction) of the window-inner depth j; Gram M = [R;C][R;C]^T."""
    G = torch.zeros(DEPTHS, q, q, dtype=torch.float64)
    b = torch.zeros(DEPTHS, q, dtype=torch.float64)
    for a, W, M in grams:
        RR, RC, CC = M[:W, :W], M[:W, W:], M[W:, W:]
        for j in range(1, W):
            L = min(q, j)
            ls = [j - l for l in range(1, L + 1)]
            w = 1.0 / float(CC[j, j] + 1e-30)  # relative weighting
            i = 0 if shared else a + j + 1
            G[i, :L, :L] += w * RR[ls][:, ls]
            b[i, :L] += w * (RC[ls, j] - RR[ls, j])  # Z @ (C_j - R_j)
    kap = torch.zeros(DEPTHS, q)
    for i in range(DEPTHS):
        n = int((torch.diagonal(G[i]) > 0).sum())
        if n == 0:
            continue
        g_ = G[i, :n, :n] + lam * torch.trace(G[i, :n, :n]) / n * torch.eye(n, dtype=torch.float64)
        kap[i, :n] = torch.linalg.solve(g_, b[i, :n]).float()
    if shared:
        kap[:] = kap[0]
    return kap


def lag_eval(grams, kap, q):
    """vector metric of one teacher-forced round: ||d_hat - c|| / ||c|| (energy-weighted, median) for the lag kernel,
    Jacobi (d=r) and cumulative Picard (d=cumsum r); squared errors from the Gram (coefficient vectors over [R;C])"""
    num = defaultdict(float)
    den = 0.0
    rat = defaultdict(list)
    for a, W, M in grams:
        for j in range(1, W):
            cvec = torch.zeros(2 * W, dtype=torch.float64)
            cvec[W + j] = -1.0
            vecs = {}
            v = cvec.clone(); v[j] += 1.0
            vecs["jacobi"] = v
            v = cvec.clone(); v[:j + 1] += 1.0
            vecs["picard"] = v
            v = cvec.clone(); v[j] += 1.0
            for l in range(1, min(q, j) + 1):
                v[j - l] += float(kap[a + j + 1, l - 1])
            vecs["lag"] = v
            cn = float(M[W + j, W + j])
            den += cn
            for nm, v in vecs.items():
                e = max(float(v @ M @ v), 0.0)
                num[nm] += e
                rat[nm].append(math.sqrt(e / (cn + 1e-30)))
    return {nm: {"energy_rel": num[nm] / max(den, 1e-30), "med_rel": float(torch.tensor(rat[nm]).median())}
            for nm in num}


FAM = {"zero": f_zero, "identity": f_identity, "scalar_shared": f_scalar_shared, "scalar_depth": f_scalar_depth,
       "scalar_clip": lambda S: f_scalar_depth(S, clip=(-1.0, 1.5)), "magscalar": f_magscalar, "radtan": f_radtan,
       "diag": f_diag, "diag_shared": lambda S: f_diag(S, shared=True), "block16": f_block,
       "block64": lambda S: f_block(S, 64), "geom": f_geom,
       "binned2": lambda S: f_binned(S, 2), "binned4": lambda S: f_binned(S, 4), "binned8": lambda S: f_binned(S, 8),
       "binned4_radtan": lambda S: f_binned(S, 4, "radtan"), "coarse8": lambda S: f_coarse(S, 8),
       "coarse16": lambda S: f_coarse(S, 16), "coarse32": lambda S: f_coarse(S, 32),
       "binned2_geom": lambda S: f_binned(S, 2, "geom"), "binned4_geom": lambda S: f_binned(S, 4, "geom"),
       "anchor_geom": lambda S: f_anchor(S, "geom"), "anchor_binned4_geom": lambda S: f_anchor(S, "binned4_geom"),
       "anchor_magscalar": lambda S: f_anchor(S, "magscalar"), "anchor_scalar_depth": lambda S: f_anchor(S, "scalar_depth"),
       # basis ablation of geom (which observable direction carries the perpendicular part of T)
       "geom_s": lambda S: f_geom(S, (0,)), "geom_r": lambda S: f_geom(S, (1,)), "geom_x": lambda S: f_geom(S, (2,)),
       "geom_sr": lambda S: f_geom(S, (0, 1))}
if args.goal:
    FAM["geom_goal"] = f_geom_goal
RANKS = [int(x) for x in args.ranks.split(",") if x]
RIDGES = [float(x) for x in args.ridges.split(",") if x]
for r in RANKS:
    for lam in RIDGES:
        FAM[f"lr{r}-l{lam:g}"] = (lambda r_, l_: (lambda S: f_lowrank(S, r_, l_)))(r, lam)
    FAM[f"lr{r}pd-l0.01"] = (lambda r_: (lambda S: f_lowrank(S, r_, 1e-2, shared_basis=False)))(r)
    FAM[f"lr{r}inpod-l0.01"] = (lambda r_: (lambda S: f_lowrank(S, r_, 1e-2, basis="inpod")))(r)
    FAM[f"lr{r}rand-l0.01"] = (lambda r_: (lambda S: f_lowrank(S, r_, 1e-2, basis="rand")))(r)
if args.families != "all":
    keep = args.families.split(",")
    FAM = {k: v for k, v in FAM.items() if k in keep or any(k.startswith(p.rstrip("*")) for p in keep if p.endswith("*"))}


# ------------------------------------------------------------------------------------------------ metrics
def metrics(P, E):
    err = (P - E["T"]).norm(dim=1)
    tn = E["T"].norm(dim=1).clamp_min(1e-30)
    dn = E["dd"].norm(dim=1)
    xn = E["x"].norm(dim=1)
    ident = (E["dd"] - E["T"]).norm(dim=1)
    cos = rowdot(P, E["T"]) / (P.norm(dim=1) * tn).clamp_min(1e-30)
    ratio = err / tn

    def agg(msk):
        if msk.sum() == 0:
            return None
        w = 1.0 / dn[msk].clamp_min(1e-30) ** 2  # per-sample d-normalized energy (matches the fit weighting)
        return {"n": int(msk.sum()), "energy_rel": float((err[msk] ** 2).sum() / (tn[msk] ** 2).sum()),
                "energy_rel_d": float((w * err[msk] ** 2).sum() / (w * tn[msk] ** 2).sum()),
                "med_rel": float(ratio[msk].median()), "p90_rel": float(torch.quantile(ratio[msk], 0.9)),
                "abs_over_x": float((err[msk] / xn[msk]).median()), "cos_med": float(cos[msk].median()),
                "beat_zero": float((err[msk] < tn[msk]).float().mean()),
                "beat_identity": float((err[msk] < ident[msk]).float().mean()),
                "gain_logmae": float((torch.log(P[msk].norm(dim=1).clamp_min(1e-30) / tn[msk])).abs().median())}
    out = {"all": agg(torch.ones_like(err, dtype=torch.bool))}
    ii, kk = E["i"], E["k"]
    D_ = int(ii.max()) + 1
    for lab, msk in (("early", ii < max(2, D_ // 3)), ("mid", (ii >= max(2, D_ // 3)) & (ii < 2 * D_ // 3)),
                     ("late", ii >= 2 * D_ // 3), ("k0", kk == 0), ("k1", kk == 1), ("k2+", kk >= 2)):
        out[lab] = agg(msk)
    q = torch.quantile(dn / xn, torch.tensor([1 / 3, 2 / 3], device=dev))
    out["mag_lo"] = agg(dn / xn <= q[0])
    out["mag_hi"] = agg(dn / xn > q[1])
    return out


def describe(S):
    """mechanism descriptors of the actual correction pairs (no fitting)"""
    T, d, x = S["T"], S["dd"], S["x"]
    tn, dn, xn = T.norm(dim=1), d.norm(dim=1), x.norm(dim=1)
    al = rowdot(d, T) / dn ** 2
    perp = (T - al[:, None] * d).norm(dim=1) / tn.clamp_min(1e-30)
    cos = rowdot(d, T) / (dn * tn).clamp_min(1e-30)
    u = x / xn[:, None]
    rad_d = rowdot(d, u).abs() / dn
    rad_T = rowdot(T, u).abs() / tn.clamp_min(1e-30)
    out = {}
    for lab, msk in [("all", torch.ones_like(tn, dtype=torch.bool))] + [(f"i{i}", S["i"] == i) for i in
                                                                         S["i"].unique().tolist()] + \
            [(f"k{k}", S["k"] == k) for k in S["k"].unique().tolist()]:
        def q(v):
            v = v[msk]
            return [float(torch.quantile(v, p)) for p in (0.1, 0.5, 0.9)]
        out[lab] = {"n": int(msk.sum()), "d_over_x": q(dn / xn), "T_over_d": q(tn / dn), "alpha_signed": q(al),
                    "cos_T_d": q(cos), "perp_frac": q(perp), "radial_frac_d": q(rad_d), "radial_frac_T": q(rad_T),
                    "frac_alpha_neg": float((al[msk] < 0).float().mean())}
    # effective rank of normalized T and d (participation ratio of singular values)
    for nm, M in (("T", T / tn[:, None].clamp_min(1e-30)), ("d", d / dn[:, None])):
        sv = torch.linalg.svdvals(M[:min(len(M), 20000)])
        e = sv ** 2 / (sv ** 2).sum()
        out[f"pr_{nm}"] = float(1 / (e ** 2).sum())
        out[f"cum_energy_{nm}"] = {str(r): float(e[:r].sum()) for r in (4, 16, 64, 256) if r <= len(e)}
    return out


# ------------------------------------------------------------------------------------------------ LODO (C6)
def subset(S, msk):
    out = {f: S[f][msk] for f in ("x", "dd", "T", "y", "r", "i", "k", "a")}
    out["meta"] = [m for m, k in zip(S["meta"], msk.tolist()) if k]
    return out


if args.lodo:
    assert EV is not None, "--lodo needs --eval"
    dsf = torch.tensor([hash(SPLIT["meta"][m["uid"]]["ds"]) for m in FIT["meta"]], device=dev)
    dse = [SPLIT["meta"][m["uid"]]["ds"] for m in EV["meta"]]
    out = {"model": args.model, "fit": args.fit, "eval": args.eval, "pairs": args.pairs, "mode": "lodo", "datasets": {}}
    fams = args.lodo.split(",")
    full = {}
    for name in fams:
        full[name] = FAM[name](FIT)[0]
    for d in sorted(set(dse)):
        me = torch.tensor([x == d for x in dse], device=dev)
        if me.sum() == 0:
            continue
        mf = dsf != hash(d)
        E_d = subset(EV, me)
        F_x = subset(FIT, mf)
        row = {"n_eval": int(me.sum()), "n_fit_excl": int(mf.sum()), "n_fit_all": len(FIT["meta"]), "families": {}}
        for name in fams:
            try:
                with torch.no_grad():
                    m_all = metrics(full[name](E_d), E_d)["all"]
                    p_ex = FAM[name](F_x)[0]
                    m_ex = metrics(p_ex(E_d), E_d)["all"]
                row["families"][name] = {"in_dist": m_all, "lodo": m_ex,
                                         "lodo_minus_in": m_ex["energy_rel_d"] - m_all["energy_rel_d"]}
                print(f"{d:10s} {name:16s} in {m_all['energy_rel_d']:.4f} lodo {m_ex['energy_rel_d']:.4f} "
                      f"(n_eval {int(me.sum())})", flush=True)
            except Exception as ex:  # noqa: BLE001
                row["families"][name] = {"failed": f"{type(ex).__name__}: {str(ex)[:200]}"}
                print(d, name, "FAILED", ex, flush=True)
        out["datasets"][d] = row
    out["sec_total"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ run
res = {"model": args.model, "fit": args.fit, "eval": args.eval, "pairs": args.pairs, "H": H, "exclude_ds": args.exclude_ds,
       "fit_n": len(FIT["meta"]), "eval_n": len(EV["meta"]) if EV else 0, "families": {},
       "describe_fit": describe(FIT), "describe_eval": describe(EV) if EV else None}
profile = {"ops": {}, "meta": {"model": args.model, "fit": args.fit, "pairs": args.pairs, "protocol": "corrop-v2"}}
for name, fn in FAM.items():
    t0 = time.time()
    try:
        pred, spec, npar = fn(FIT)
        with torch.no_grad():
            mf = metrics(pred(FIT), FIT)
            me = metrics(pred(EV), EV) if EV else None
        # consistency: batched predictor == Op.apply used in rollouts (first 16 eval/fit samples)
        cons = None
        if spec is not None:
            op = CO._op_from_spec(spec)
            S_ = EV or FIT
            mx = 0.0
            Pb = pred({f: S_[f][:16] for f in ("x", "dd", "T", "y", "r", "i", "k", "a")})
            for q in range(min(16, len(S_["meta"]))):
                obs = {"x": S_["x"][q], "y": S_["y"][q], "r": S_["r"][q], "k": float(S_["k"][q]),
                       "prev_step": None, "i": int(S_["i"][q]), "j": int(S_["i"][q]) - int(S_["a"][q])}
                pa = op.apply(int(S_["i"][q]), S_["dd"][q], obs)
                mx = max(mx, float((pa - Pb[q]).norm() / (Pb[q].norm() + 1e-30)))
            cons = mx
            profile["ops"][name] = spec
        res["families"][name] = {"fit": mf, "eval": me, "n_params": int(npar), "consistency_rel": cons,
                                 "sec": round(time.time() - t0, 2)}
        if spec is not None and spec.get("cls") == "GeomOp":  # public aggregate coefficients (per depth)
            res["families"][name]["coef"] = {"alpha": spec["kwargs"]["alpha"].tolist(),
                                             "gamma": spec["kwargs"]["gamma"].tolist()}
        if args.goal:
            with torch.no_grad():
                gm = {"fit": goal_metrics(pred(FIT), FIT), "eval": goal_metrics(pred(EV), EV) if EV else None}
            res["families"][name]["goal"] = gm
            ge = gm["eval"] or gm["fit"]
            if ge:
                print(f"{'':22s} goal_rel {ge['goal_rel']:.4f} goal_rel_d {ge['goal_rel_d']:.4f} "
                      f"beat0 {ge['goal_beat_zero']:.2f} n {ge['n']}", flush=True)
        e = me["all"] if me else mf["all"]
        print(f"{name:22s} fit {mf['all']['energy_rel_d']:.4f} eval {e['energy_rel_d']:.4f} (abs {e['energy_rel']:.3g}) "
              f"med {e['med_rel']:.3f} "
              f"cos {e['cos_med']:.3f} beatI {e['beat_identity']:.2f} cons {cons if cons is None else f'{cons:.1e}'} "
              f"{time.time() - t0:.1f}s", flush=True)
    except Exception as ex:  # noqa: BLE001  (failure ledger)
        res["families"][name] = {"failed": f"{type(ex).__name__}: {str(ex)[:200]}"}
        print(f"{name:22s} FAILED {type(ex).__name__}: {ex}", flush=True)
profile["lags"] = {}
res["lags"] = {}
t_g = time.time()
GR_FIT = seq_grams(FIT["seq"])
GR_EV = seq_grams(EV["seq"]) if EV else None
print(f"lag grams {len(GR_FIT)} fit / {len(GR_EV) if GR_EV else 0} eval sequences {time.time() - t_g:.1f}s", flush=True)
for q in (1, 2, 4, 8, 32):
    if q > DEPTHS:
        continue
    for shared in (False, True):
        nm = f"lag{q}{'s' if shared else ''}"
        try:
            kap = fit_lag(GR_FIT, q, shared)
            profile["lags"][nm] = {"kappa": kap, "q": q}
            res["lags"][nm] = {"fit": lag_eval(GR_FIT, kap, q), "eval": lag_eval(GR_EV, kap, q) if EV else None,
                               "kappa_head": kap[:, :min(q, 4)].tolist()}
            e = res["lags"][nm]["eval"] or res["lags"][nm]["fit"]
            print(f"{nm:10s} lag {e['lag']['energy_rel']:.4f} jac {e['jacobi']['energy_rel']:.4f} "
                  f"pic {e['picard']['energy_rel']:.4f}", flush=True)
        except Exception as ex:  # noqa: BLE001
            res["lags"][nm] = {"failed": f"{type(ex).__name__}: {str(ex)[:200]}"}
            print(nm, "FAILED", ex, flush=True)
os.makedirs(os.path.dirname(args.profile_out), exist_ok=True)
torch.save(profile, args.profile_out)
res["profile_sha"] = hashlib.sha256(open(args.profile_out, "rb").read()).hexdigest()[:16]
res["sec_total"] = round(time.time() - t_start, 1)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print("wrote", args.out, "profile", args.profile_out, res["profile_sha"])
