"""S3: closed-form low-rank K/V corrector from lf_v14_gram.py moments (--kv 1: targets = K, V re-evaluated at the adopted input minus what the call wrote, pre-RoPE; --kg n: gradients of the LATER losses with respect to the stored K, V).
dK_l, dV_l of all layers = U (V' (phi - m)) + b, one set of r scalars per depth.  The ridge solution itself does not depend on the output metric; the metric decides which directions a rank cut keeps:
  l2 plain | q  K errors weighted by the second moment of the later queries of the head (q' dK)^2, V by its share of the l2 energy | g  both weighted by the second moment of d NLL / d (K, V)
Two maps without a K/V target: gn / gk = -(XX + lam)^-1 X' d(later NLL | later KL) with the inverse (damped) per-head gradient metric at the output: descent directions of the later loss itself, scaled to the size of the ridge map.
python scripts/lf_v14_fitKV.py --model M --tag K --gtag G --feats d+u+dy --ranks 64,256 --save kv   -> coef lf_v14 <save><metric><rank>.pt, analysis/lf_v14/fit/KV_<model><out>.json"""
import argparse, glob, json, os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from loopfold.lf_v14_rig import COEF14
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
for k, d in (("tag", "K"), ("gtag", ""), ("feats", ""), ("ranks", "64,256"), ("save", "kv"), ("metrics", "l2,q,g"), ("out", ""), ("deps", ""), ("bmetric", "")): ap.add_argument("--" + k, default=d)
a = ap.parse_args(); torch.set_grad_enabled(False); R = f"{os.environ['LF_RAW']}/lf_v14/gram/{a.model}"; PN = ("nat", "sol"); LAM = [1e-4, 1e-3, 1e-2, 1e-1, 1.]; rep = {}; os.makedirs(f"{COEF14}/{a.model}", exist_ok=True)
ld = lambda t, role: {p: [torch.load(f, map_location="cpu", mmap=True, weights_only=False) for f in sorted(glob.glob(f"{R}/{t}/{p}_{role}_*.pt"))] for p in PN}  # noqa
F, C = ld(a.tag, "fit"), ld(a.tag, "cal"); G = ld(a.gtag, "fit") if a.gtag else None; GC = ld(a.gtag, "cal") if a.gtag else None; m = C["nat"][0]; H, L, kv, KF = m["H"], m["L"], m["nkv"] * m["hd"], m["kf"]; fe = a.feats.split("+") if a.feats else KF; ix = torch.cat([torch.arange(KF.index(f) * H, (KF.index(f) + 1) * H) for f in fe] + [torch.tensor([len(KF) * H])]).cuda(); n1 = len(ix) - 1; DEP = [int(i) for i in a.deps.split("+")] if a.deps else m["dep"]
print({p: [sum(d["docs"] for d in F[p]), sum(d["docs"] for d in C[p])] for p in PN}, fe, "depths", DEP, flush=True); maps = {}


def mom(S, i, keys=("XX", "XT")):
    """per-token means, both panels the same weight"""
    o = {}
    for p in PN:
        n = sum(d[g][i]["n"] for d in S[p] for g in ("KV", "G") if g in d)
        for k in keys:
            t = 0.
            for d in S[p]: q = d["KV" if "KV" in d else "G"][i][k].cuda(); q = q[ix][:, ix].double() if k == "XX" else q[ix] if k[0] == "X" else q.double(); q = q * d["KV"][i]["n"] if k == "Mq" else q; t = q if d is S[p][0] else t.add_(q); del q
            t /= n
            if S is C: o[p + k] = t
            else: o[k] = t.div_(2) if k not in o else o[k].add_(t, alpha=.5)
            del t
    return o


def half(M, damp=.03):
    """M [..,d,d] -> M^(1/2)"""
    tr = M.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]; ev, Q = torch.linalg.eigh(M.double() + damp * tr * torch.eye(M.shape[-1], device=M.device, dtype=torch.float64)); return (Q * ev.clamp_min(0).sqrt()[..., None, :]) @ Q.transpose(-1, -2)


sh = lambda T: T.view(-1, 2, L, m["nkv"], m["hd"])  # noqa   last dim of XT -> K|V, layer, head, dim
for i in DEP:
    q = mom(F, i, ("XX", "XT", "Mq")); XX, XT = q["XX"], q["XT"]; mx, mt = XX[n1, :n1].clone(), XT[n1].double().clone(); A = XX[:n1, :n1] - mx[:, None] * mx[None]; XTc = XT[:n1]; XTc -= (mx.float()[:, None] * mt.float()[None]); del XX, XT; q["XX"] = q["XT"] = None; torch.cuda.empty_cache(); sc = torch.cat([(1 / A.diagonal()[j * H:(j + 1) * H].mean().sqrt()).expand(H) for j in range(len(fe))]); A = A * sc[:, None] * sc[None]; di = A.diagonal().clone(); c = mom(C, i); best = None
    TT = {p: sum(d["KV"][i]["TT"].cuda() for d in C[p]) / sum(d["KV"][i]["n"] for d in C[p]) for p in PN}

    def score(B, b):      # R2 of K, V per layer on cal, per panel
        o = {}
        B1 = torch.cat([B, b[None].float()])
        for p in PN: x, t = c[p + "XX"].float(), c[p + "XT"]; g = torch.cat([2 * (u * v_).sum(0) - (u * (x @ u)).sum(0) for u, v_ in zip(B1.split(16384, 1), t.split(16384, 1))]); o[p] = (sh(g[None])[0].sum((-1, -2)), sh(TT[p][None].float())[0].sum((-1, -2)))
        return o
    solve = lambda L_, T, w: torch.cat([(w[:, None] * torch.cholesky_solve(w[:, None] * t.double(), L_)).float() for t in T.split(16384, 1)], 1)  # noqa   (large matrices in FP32, factor and solves in FP64)
    best = (-1e9,)
    for l in LAM:
        A.diagonal().copy_(di + l); Lc, bad = torch.linalg.cholesky_ex(A)
        if int(bad): continue
        B = solve(Lc, XTc, sc); s = score(B, mt - mx @ B.double()); v = float(sum((g / t).mean() for g, t in s.values()))
        if v > best[0]: best = (v, l, B, s)
        del B
    v, lam, B, s = best; best = Lc = None; A.diagonal().copy_(di); A0 = A / sc[:, None] / sc[None]; r2 = {p: dict(K=[round(float(x), 3) for x in (g / t)[0]], V=[round(float(x), 3) for x in (g / t)[1]]) for p, (g, t) in s.items()}; rep[i] = dict(lam=lam, r2=r2, r2_all={p: [round(float(g[z].sum() / t[z].sum()), 3) for z in (0, 1)] for p, (g, t) in s.items()}); print(a.model, "depth", i, "lam", lam, "R2 [K, V] of the full map", rep[i]["r2_all"], flush=True)
    M_ = {"l2": None}; g_ = None
    if "q" in a.metrics.split(","): M_["q"] = torch.stack([half(q["Mq"]), torch.eye(m["hd"], device="cuda", dtype=torch.float64).expand(L, m["nkv"], -1, -1) * 1.])
    if G is not None:
        g_ = mom(G, i, ("XX", "XnK", "XnV", "XkK", "XkV", "MK", "MV")); M_["g"] = torch.stack([half(g_["MK"]), half(g_["MV"])]); gm = g_["XX"][n1, :n1]
        gx = {lo: torch.cat([g_.pop(f"X{lo}K"), g_.pop(f"X{lo}V")], 1).float() for lo in "nk"}; B1 = torch.cat([B, (mt - mx @ B.double()).float()[None]])      # expected change of the later losses, first order: E[g . dhat], per K|V and layer
        fo = {lo: sh((B1 * gx[lo]).sum(0)[None])[0].sum((-1, -2)) for lo in "nk"}; rep[i]["first_order"] = {lo: dict(K=[round(float(x), 5) for x in v_[0]], V=[round(float(x), 5) for x in v_[1]]) for lo, v_ in fo.items()}; print("   first order d(later NLL, KL)/token: K %.5f V %.5f | K %.5f V %.5f" % (*fo["n"].sum(-1), *fo["k"].sum(-1)), flush=True)
    LB = (torch.linalg.cholesky(A0 + 1e-6 * A0.diagonal().mean() * torch.eye(n1, device="cuda", dtype=torch.float64))).T      # XX = LB' LB

    en = lambda t: sum(u.double().pow(2).sum((0, 2, 3, 4)) for u in t.split(1024))  # noqa   K | V energy, in FP64 without a second full copy

    def cut(Bm, W, r, e=1.):
        """rank r of Bm in the metric (XX, W): V [f,r], U [r,2 L kv]"""
        X = LB.float() @ Bm.float(); Y = X if W is None else torch.einsum("fzlhd,zlhde->fzlhe", sh(X), W.float()).flatten(1)
        if W is not None: y = sh(Y); y0 = sh(X); k_ = (en(y0) / en(y).clamp_min(1e-30)).sqrt() if e else torch.ones(2, device="cuda", dtype=torch.float64); Y = y.mul_(k_.float()[None, :, None, None, None]).flatten(1); del y, y0      # K and V keep their share of the plain energy
        YY = 0.
        for t in Y.split(16384, 1): YY = YY + t.double() @ t.double().T
        Q = torch.linalg.eigh(YY)[1][:, -r:].flip(1); return torch.linalg.solve_triangular(LB, Q, upper=True), torch.cat([Q.T @ t.double() for t in X.split(16384, 1)], 1)

    def put(nm, V, U, b):
        sz = 1 / (V.T @ A0 @ V).diagonal().sqrt().clamp_min(1e-20); V, U = V * sz, U / sz[:, None]; U_ = U.view(-1, 2, L, kv).permute(1, 2, 0, 3).float().cpu(); b_ = b.view(2, L, kv).float().cpu(); maps.setdefault(nm, {})[str(i)] = dict(feats=fe, m=mx.view(len(fe), H).float().cpu(), V=V.float().cpu(), UK=U_[0], UV=U_[1], bK=b_[0], bV=b_[1])
    e2 = float((B * (A0.float() @ B)).double().sum()) ** .5
    for mt_, W in M_.items():
        for r in map(int, a.ranks.split(",")): V, U = cut(B, W, r); put(f"{mt_}{r}", V, U, mt); Bl = (V @ U).float(); s = score(Bl, mt - mx @ Bl.double()); rep[i][f"{mt_}{r}"] = {p: [round(float(g[z].sum() / t[z].sum()), 3) for z in (0, 1)] for p, (g, t) in s.items()}; print("  ", mt_, r, rep[i][f"{mt_}{r}"], flush=True)
    if g_ is not None:      # descent on the later loss: no K/V target at all
        for lo in "nk":
            X = gx[lo][:n1] - gm.float()[:, None] * gx[lo][n1][None]; iM = torch.stack([torch.linalg.inv(M @ M) for M in M_["g"]]).float(); Y = torch.einsum("fzlhd,zlhde->fzlhe", sh(X), iM).flatten(1); Ag = g_["XX"][:n1, :n1] - gm[:, None] * gm[None]; Ag = Ag * sc[:, None] * sc[None]; Ag.diagonal().add_(max(lam, .1)); D = -solve(torch.linalg.cholesky(Ag), Y, sc); D *= e2 / float((D * (A0.float() @ D)).double().sum()) ** .5
            for r in map(int, a.ranks.split(",")): V, U = cut(D, M_["g"], r); put(f"g{lo}{r}", V, U, torch.zeros_like(mt))
    del A, A0, B, Lc, LB, c, q, best, g_; [globals().pop(n, None) for n in ("gx", "X", "Y", "D", "Ag", "iM", "M_", "B1", "Bl", "TT", "gm")]; torch.cuda.empty_cache()      # the next depth needs the same peak again
for nm, K in maps.items(): torch.save({"K": K, "meta": dict(vars(a), cfg=m["cfg"], lam={i: rep[i]["lam"] for i in rep})}, f"{COEF14}/{a.model}/{a.save}{nm}.pt")
os.makedirs("analysis/lf_v14/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v14/fit/KV_{a.model}{a.out}.json", "w"), indent=1); print("ALLDONE", sorted(maps), f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
