"""lf_v2: fit commit-time KV / hidden corrections from channelwise moments (offline, closed form) and score EVERY variant
on held-out dev moments (local residual: 1.0 = stale bank / raw committed state). No GPU rollouts here; closed-loop dev
selection happens in lf_v2_kv.py runs with the written profiles.

Variants (KV): feature set x granularity x offset
  round = s1 (,s2)            (KV-08 round-aware)      cross = cp,cn,c0|ca          (KV-09/10 cross-loop mixing / residual)
  full  = round + cross + sp  (both)                  mu    = offset only (static bias), control
  gran  = layer | head | chan (channelwise, shrunk to the layer solution)
Attention-output objective (KV-13): layer coefficients minimizing the first-order attention-output error.
python analysis/lf_v2_fit.py --model ouro14t --sched s13_12 --out $LF_RAW/lf_v2/prof/x.pt
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import lf_v2_kv as LK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sched", required=True)
ap.add_argument("--mom", default="", help="moment dir (default $LF_RAW/lf_v2/mom)")
ap.add_argument("--prefix", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--tag", default="", help="suffix for profile keys (DAgger iterations)")
ap.add_argument("--dev", default="")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
MOM = a.mom or f"{RAW}/lf_v2/mom"
dev_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(role, kind=""):
    out = {}
    for p in ("nat", "sol"):
        f = f"{MOM}/{a.prefix}{a.model}_{a.sched}_{p}_{role}{kind}.pt"
        if os.path.exists(f):
            out[p] = torch.load(f, map_location=dev_, weights_only=False)
    return out


fit, dev = load("fit"), load("dev")
assert len(fit) == 2 and len(dev) == 2, (fit.keys(), dev.keys())
KF = list(next(iter(fit.values())).get("feats", LK.KFEATS))
M, MH = len(KF), len(LK.HFEATS)
nkv = {"huginn": 55, "ouro14t": 16, "ouro26t": 16, "dory": 4}[a.model]
S = sum(x["S"] for x in fit.values())
Sd = {p: x["S"] for p, x in dev.items()}
Sh = sum(x["S_hid"] for x in fit.values())
Shd = {p: x["S_hid"] for p, x in dev.items()}
I = {n: i for i, n in enumerate(KF)}
SETS = {"round": ["s1", "s2"], "cross": ["cp", "cn", "c0", "ca"], "full": ["s1", "s2", "cp", "cn", "c0", "ca", "sp"], "near": ["cp"]}
if "xp" in KF:
    SETS.update({"xp": ["xp"], "xcross": ["xp", "cp", "cn", "c0", "ca"], "xfull": list(KF)})
if "xf" in KF:
    SETS = {"xp": ["xp"], "xf": ["xf"], "xpf": ["xp", "xf"], "xfq": ["xp", "xf", "xq"], "xffull": list(KF)}
prof, rep = {"kv": {}, "hid": {}}, {"kv": {}, "hid": {}}


def score(b, mu, use, Sx):
    num, den = LK.resid_from_moments(Sx, M, use, 0, b, mu)
    return num, den


for sn, fs in SETS.items():
    use = [I[f] for f in fs]
    for gran in ("layer", "head", "chan"):
        for off in (0, 1):
            if sn == "near" and (gran != "layer" or off):
                continue
            b, mu = LK.fit_from_moments(S, M, use, 0, gran, bool(off), nkv)
            key = f"{sn}_{gran}{'_mu' if off else ''}{a.tag}"
            r = {}
            for p, Sx in Sd.items():
                num, den = score(b, mu, use, Sx)
                ok = den > 1e-9 * den.max()
                r[p] = {"all": float(num.sum() / den.sum()), "K": float(num[0].sum() / den[0].sum()), "V": float(num[1].sum() / den[1].sum()),
                        "dep": [float(x) for x in (num.sum((0, 2)) / den.sum((0, 2)).clamp_min(1e-30))],
                        "lay": [float(x) for x in (num.sum((0, 1)) / den.sum((0, 1)).clamp_min(1e-30))]}
            # banks whose stale error is exactly zero must not be touched
            zero = (S[..., M + 1, M + 1].sum(-1) <= 1e-9 * S[..., M + 1, M + 1].sum(-1).max())
            b = torch.where(zero[..., None, None], torch.zeros_like(b), b)
            mu = None if mu is None else torch.where(zero[..., None], torch.zeros_like(mu), mu)
            prof["kv"][key] = {"feats": fs, "coef": b.float().cpu(), "mu": None if mu is None else mu.float().cpu()}
            rep["kv"][key] = r
use0 = [I["s1"]]
mu_only_b = torch.zeros(*S.shape[:-2], 1, dtype=S.dtype, device=S.device)
mu_only = S[..., M, M + 1] / S[..., M, M].clamp_min(1)
rep["kv"]["mu_only" + a.tag] = {p: {"all": (lambda nd: float(nd[0].sum() / nd[1].sum()))(score(mu_only_b, mu_only, use0, Sx))} for p, Sx in Sd.items()}
prof["kv"]["mu_only" + a.tag] = {"feats": ["s1"], "coef": mu_only_b.float().cpu(), "mu": mu_only.float().cpu()}

# ---------------------------------------------------------------- hidden commit correction (target: native state)
HI = {n: i for i, n in enumerate(LK.HFEATS)}
HSETS = {"ysec": ["ysec"], "all": list(LK.HFEATS)}
for sn, fs in HSETS.items():
    use = [HI[f] for f in fs]
    for gran in ("layer", "chan"):
        for off in (0, 1):
            b, mu = LK.fit_from_moments(Sh, MH, use, 0, gran, bool(off), 1)
            key = f"{sn}_{gran}{'_mu' if off else ''}{a.tag}"
            tt = Sh[..., MH + 1, MH + 1].sum(-1)
            zero = tt <= 1e-9 * tt.max()
            b = torch.where(zero[:, None, None], torch.zeros_like(b), b)
            mu = torch.zeros_like(b[..., 0]) if mu is None else torch.where(zero[:, None], torch.zeros_like(mu), mu)
            r = {}
            for p, Sx in Shd.items():
                num, den = LK.resid_from_moments(Sx, MH, use, 0, b, mu)
                r[p] = {"all": float(num.sum() / den.sum()), "last": float(num[-1] / den[-1].clamp_min(1e-30)),
                        "dep": [float(x) for x in num / den.clamp_min(1e-30)]}
            C = torch.zeros(*b.shape[:-1], MH + 1)
            C[..., use] = b.float().cpu()
            C[..., MH] = mu.float().cpu()
            prof["hid"][key] = C
            rep["hid"][key] = r

# ---------------------------------------------------------------- attention-output objective (layer coefficients, K and V jointly)
ao = load("fit", "_ao")
if ao:
    G = sum(x["S"] for x in ao.values())  # [D,L,2(M+1),2(M+1)] order: K feats, K target, V feats, V target
    for sn in ("round", "cross", "full"):
        fs = SETS[sn]
        ix = [I[f] for f in fs] + [M + 1 + I[f] for f in fs]
        t = [M, 2 * M + 1]
        g = G[..., ix, :][..., :, ix]
        c = G[..., ix, :][..., :, t].sum(-1)
        dg = g.diagonal(dim1=-2, dim2=-1)
        lam = 1e-2 * dg.mean(-1, keepdim=True) + 1e-12 * dg.amax() + 1e-30
        # ridge toward the vector-loss layer solution
        b0 = torch.cat([prof["kv"][f"{sn}_layer{a.tag}"]["coef"][w, :, :, 0].double().to(G.device) for w in (0, 1)], -1)
        b = torch.linalg.solve(g + torch.diag_embed(lam.expand_as(dg)), (c + lam * b0)[..., None])[..., 0]
        tt = G[..., t, :][..., :, t].sum((-1, -2))
        res = lambda q: float((torch.einsum("...m,...mn,...n->...", q, g, q) - 2 * (q * c).sum(-1) + tt).sum() / tt.sum())  # noqa: E731
        coef = torch.stack([b[..., :len(fs)], b[..., len(fs):]])[..., None, :].expand(2, *b.shape[:2], S.shape[-3], len(fs))
        z = S[..., M + 1, M + 1].sum(-1) <= 1e-9 * S[..., M + 1, M + 1].sum(-1).max()
        coef = torch.where(z[..., None, None], torch.zeros_like(coef), coef)
        key = f"{sn}_ao{a.tag}"
        prof["kv"][key] = {"feats": fs, "coef": coef.float().cpu().clone(), "mu": None}
        r = {p: {"all": (lambda nd: float(nd[0].sum() / nd[1].sum()))(score(coef.double(), None, [I[f] for f in fs], Sx))} for p, Sx in Sd.items()}
        r["ao_fit"], r["ao_vec"] = res(b), res(b0)
        rep["kv"][key] = r
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(prof, a.out)
json.dump({"model": a.model, "sched": a.sched, **rep}, open(a.json, "w"), indent=1)
best = sorted(((v["nat"]["all"] + v["sol"]["all"]) / 2, k) for k, v in rep["kv"].items())
print(a.model, a.sched, "KV", [(k, round(v, 3)) for v, k in best[:6]], "| hid", [(k, round(v["nat"]["last"], 3), round(v["sol"]["last"], 3)) for k, v in rep["hid"].items()], flush=True)
