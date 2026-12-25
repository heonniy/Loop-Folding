"""lf_v11 closed-form calibration. Ridge regression on the traces of role fit, ridge strength on role cal; then a reduced-rank factorisation (SVD of the fitted outputs).
No gradient training, no backbone change. Statistics, means and ridge scales come from fit only.
  X  features (each centred for P / intercept types; differences are NOT centred when A(0) = 0 is required), one common scale per feature block (its rms)
  B  = argmin sum w |T - X B|^2 + lam tr(S) / dim |B|^2,   w = 1 / (tokens of the panel) so that both panels weigh the same
Library for lf_v11_fitP.py / lf_v11_fitH.py."""
import glob, os
import torch
RAW = os.environ["LF_RAW"] + "/lf_v11"


def load(model, tag, role, keys, panels=("nat", "sol"), dev="cuda", nfit=None):
    """-> {key: [N,..] half on dev}, weights [N], panel index [N], document id [N]"""
    out, W, P, U = {k: [] for k in keys}, [], [], []; nd = 0
    for pi, p in enumerate(panels):
        n0 = len(P); F = sorted(glob.glob(f"{RAW}/prof/{model}/{tag}/{p}_{role}_*.pt")); assert F, (model, tag, role, p); seen = set()
        for f in F:
            sk = int(f.split("_")[-2])
            if nfit is not None and sk >= nfit: continue
            d = torch.load(f, map_location="cpu", mmap=True); ix = d["ix"]
            for k in keys: out[k].append(d[k].to(dev))
            P += [pi] * len(ix); U += [nd + sk * 1 + int(q) for q in ix[:, 0]]; seen |= {sk + int(q) for q in ix[:, 0]}
        nd += 10000; n = len(P) - n0; W += [1. / n] * n
    return {k: torch.cat(v) for k, v in out.items()}, torch.tensor(W, device=dev), torch.tensor(P, device=dev), torch.tensor(U, device=dev)


def gram(fx, ft, N, w, centre=True, bs=16384):
    """weighted second moments of features fx(slice) -> [n,kH] and targets ft(slice) -> [n,qH] (FP64 accumulation)"""
    Sw = w.sum(); mx = mt = 0
    if centre:
        for i in range(0, N, bs): s = slice(i, i + bs); mx = mx + (w[s, None] * fx(s)).double().sum(0); mt = mt + (w[s, None] * ft(s)).double().sum(0)
        mx, mt = (mx / Sw).float(), (mt / Sw).float()
    XX = XT = TT = 0
    for i in range(0, N, bs):
        s = slice(i, i + bs); r = w[s, None].sqrt() * 1e3; x = (fx(s) - mx) * r; t = (ft(s) - mt) * r; XX = XX + (x.T @ x).double(); XT = XT + (x.T @ t).double(); TT = TT + (t * t).double().sum()
    return XX, XT, TT, (mx, mt) if centre else (None, None)


def ridge(XX, XT, H, lams):
    """block-scaled ridge for several strengths -> list of B [kH,qH] (float)"""
    k = XX.shape[0] // H; sc = torch.stack([XX.diagonal()[i * H:(i + 1) * H].mean() for i in range(k)]).clamp_min(1e-30).rsqrt().repeat_interleave(H); A = XX * sc[:, None] * sc[None]; out = []
    for l in lams: L = torch.linalg.cholesky(A + l * torch.eye(len(sc), device=A.device, dtype=A.dtype)); out.append((sc[:, None] * torch.cholesky_solve(sc[:, None] * XT, L)).float())
    return out


def reduce_rank(B, XX, r):
    """B [kH,H] ~ V U' minimising the fitted-output error under the feature second moment: eigenvectors of B' XX B, ordered"""
    C = B.double().T @ XX @ B.double(); ev, Q = torch.linalg.eigh((C + C.T) / 2); U = Q[:, -r:].flip(1); return (B.double() @ U).float(), U.float()


def score(pred, tgt, P, U=None):
    """per panel: 1 - |T - P|^2 / |T|^2 (token sums), mean cosine, median norm ratio"""
    o = []
    for p in P.unique():
        m = P == p; a, b = pred[m].float(), tgt[m].float(); na, nb = a.norm(dim=-1), b.norm(dim=-1); o.append((round(float(1 - (a - b).pow(2).sum() / b.pow(2).sum()), 4), round(float(((a * b).sum(-1) / (na * nb).clamp_min(1e-12))[na > 0].mean()) if (na > 0).any() else float("nan"), 4), round(float((na / nb.clamp_min(1e-12)).median()), 3)))
    return o
