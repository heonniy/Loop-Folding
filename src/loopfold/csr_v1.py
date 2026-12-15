"""csr-v1: architecture-aware structural correction directions, normalization-statistic taps, feature-linear
correction operators fitted from paired (d, T) Gram statistics (docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md).

Common principle (CSR1-A, "skip-path linearization"). For one lane y = F_i(x; C) and an input correction d, the true
response T = F_i(x + d) - F_i(x) is decomposed into the response of the architecture's identity / normalization path
(every attention and MLP branch output held fixed) and the remainder. The skip-path Jacobian J_skip(x) d is EXACT to
first order for that path, linear in d, and is computed only from normalization statistics of the lane evaluation that
was already executed (forward pre-hooks on the norm modules; no extra backbone call, no native/future state):

  Ouro   F = RMSNorm_g(z), z = x + sum_l branches_l            J_skip d = J_rms(z; g) d
  Huginn F = core(adapter([x, e])), 4 sandwich blocks          J_skip d = prod_l J_rms(n4_l) J_rms(n2_l) (W_h d)
           (x_mid = norm_2(attn + x); out = norm_4(mlp + x_mid); W_h = adapter.weight[:, :H])
  Dory   F = layers(L2(x) + e), nGPT interpolation layers       J_skip d = prod_l diag(1-lam2_l) J_L2(ff_l) diag(1-lam1_l)
           (h1 = L2(h); h2 = h1 + lam1 (a - h1); out = L2(h2) + lam2 (m - L2(h2)))      J_L2(in_l) . J_L2(x) d
  with J_rms(z; g) v = g * (v - n (n.v)/H) / r,  r = sqrt(mean z^2 + eps), n = z / r      (RMSNorm, weight g)
       J_L2(z) v     = (v - m (m.v)) / s,      s = sqrt(sum z^2 + eps),  m = z / s        (Dory unit-sphere norm)

The same correction principle and the same fitter are used for every model; only the verified structural signal
differs. Feature-linear operator (A-form term, linear and odd in d at a fixed state):
  A_i(d) = sum_m c[i, m] f_m(d),  f in {d, S = J_skip d, A = W_h d (Huginn adapter only), R = fixed random orthogonal
  rotation of d (rank-matched control), cu = q_u (q_u.d) (common rank-1 step direction), b<ab> = q_a (q_b.d) (the
  common CORROP-v3 'urxp' observable basis, a,b in u,r,x,p)}. Coefficients are fitted offline by least squares on
  actual (d, T) pairs (fit split only), per model (L1), per model/depth bin (L2), pooled across families (L0).
"""
from __future__ import annotations

import math

import torch

from . import corrop_v3 as V

EPS = 1e-30
STATS = {}            # depth i -> {tap name: [R, H] fp32 pre-norm input of the LAST core call at depth i, '_x': input}
ARCH = {"fam": None}  # family, norm weights / eps / rates, W_h, random rotation
URXP = "urxp"


# --------------------------------------------------------------------------------------------- norm taps / install
class NormTap:
    """forward pre-hooks storing the input of every normalization on the skip path of ONE core call."""

    def __init__(self, model, fam):
        self.last, self.handles, self.spec = {}, [], []
        if fam == "ouro":
            mods = [("zf", model.model.norm, "rms")]
        elif fam == "huginn":
            mods = []
            for l, blk in enumerate(model.transformer.core_block):
                mods += [(f"n2_{l}", blk.norm_2, "rms"), (f"n4_{l}", blk.norm_4, "rms")]
        elif fam == "dory":
            c = model.config
            lay = model.model.layers[c.n_input_layers: c.n_input_layers + c.n_recurrent_layers]
            mods = []
            for l, ly in enumerate(lay):
                mods += [(f"in_{l}", ly.input_layernorm, "l2"), (f"ff_{l}", ly.pre_feedforward_layernorm, "l2")]
        else:
            raise ValueError(fam)
        for name, mod, kind in mods:
            self.spec.append((name, mod, kind))
            self.handles.append(mod.register_forward_pre_hook(self._mk(name)))

    def _mk(self, name):
        def hook(mod, inp):
            self.last[name] = inp[0].detach()
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def install(eng):
    """attach taps to the engine's model and wrap eng.core so STATS[i] holds the skip-path statistics (per row) of
    the last core call at depth i. Pure observation: outputs are bit-identical to the unwrapped engine."""
    m, fam = eng.m, eng.fam
    ARCH.clear()
    ARCH["fam"] = fam
    ARCH["H"] = eng.H
    if fam == "ouro":
        ARCH["g"] = m.model.norm.weight.detach().float()
        ARCH["eps"] = float(m.model.norm.variance_epsilon)
    elif fam == "huginn":
        W = m.transformer.adapter.weight
        ARCH["Wh"] = W[:, : W.shape[0]].detach().float()
        ARCH["w2"] = [b.norm_2.weight.detach().float() for b in m.transformer.core_block]
        ARCH["w4"] = [b.norm_4.weight.detach().float() for b in m.transformer.core_block]
        ARCH["eps2"] = [float(b.norm_2.eps) for b in m.transformer.core_block]
        ARCH["eps4"] = [float(b.norm_4.eps) for b in m.transformer.core_block]
    else:
        c = m.config
        lay = m.model.layers[c.n_input_layers: c.n_input_layers + c.n_recurrent_layers]
        ARCH["lam1"] = [(ly.lambda_1 * ly.lambda_scale).abs().detach().float() for ly in lay]
        ARCH["lam2"] = [(ly.lambda_2 * ly.lambda_scale).abs().detach().float() for ly in lay]
        ARCH["eps_l2"] = float(m.model.norm.variance_epsilon)
        ARCH["eps_in"] = [float(ly.input_layernorm.variance_epsilon) for ly in lay]
        ARCH["eps_ff"] = [float(ly.pre_feedforward_layernorm.variance_epsilon) for ly in lay]
    g = torch.Generator().manual_seed(20261215)
    ARCH["perm"] = torch.randperm(eng.H, generator=g).to(eng.dev)
    ARCH["sign"] = (torch.randint(0, 2, (eng.H,), generator=g) * 2 - 1).float().to(eng.dev)
    tap = NormTap(m, fam)
    orig = eng.core

    def core(i, h, e, posids, ctx, pe):
        tap.last.clear()
        out = orig(i, h, e, posids, ctx, pe)
        st = {k: v.reshape(-1, v.shape[-1]).float() for k, v in tap.last.items()}
        st["_x"] = h.reshape(-1, h.shape[-1]).float()
        STATS[i] = st
        return out
    eng.core = core
    eng._csr_tap = tap
    return tap


def snapshot(i, row=0):
    """copy of the stats of depth i, row `row` (kept alongside a pending pair; later calls overwrite STATS)."""
    return {k: v[row].clone() for k, v in STATS[i].items()}


# --------------------------------------------------------------------------------------------- skip Jacobians
def j_rms(z, w, eps, v):
    H = z.shape[-1]
    r = torch.sqrt((z * z).mean() + eps)
    n = z / r
    return w * (v - n * (n @ v) / H) / r


def j_l2(z, eps, v):
    s = torch.sqrt((z * z).sum() + eps)
    mm = z / s
    return (v - mm * (mm @ v)) / s


def skip_apply(d, st):
    """J_skip(x) d for one lane, st = stats snapshot of THAT lane's evaluation (see module doc)."""
    fam = ARCH["fam"]
    v = d.float()
    if fam == "ouro":
        return j_rms(st["zf"], ARCH["g"], ARCH["eps"], v)
    if fam == "huginn":
        v = ARCH["Wh"] @ v
        for l in range(len(ARCH["w2"])):
            v = j_rms(st[f"n2_{l}"], ARCH["w2"][l], ARCH["eps2"][l], v)
            v = j_rms(st[f"n4_{l}"], ARCH["w4"][l], ARCH["eps4"][l], v)
        return v
    v = j_l2(st["_x"], ARCH["eps_l2"], v)
    for l in range(len(ARCH["lam1"])):
        if f"in_{l}" in st:
            v = (1.0 - ARCH["lam1"][l]) * j_l2(st[f"in_{l}"], ARCH["eps_in"][l], v)
        if f"ff_{l}" in st:
            v = (1.0 - ARCH["lam2"][l]) * j_l2(st[f"ff_{l}"], ARCH["eps_ff"][l], v)
    return v


def adapter_apply(d):
    return ARCH["Wh"] @ d.float() if "Wh" in ARCH else None


def rot_apply(d):
    return ARCH["sign"] * d.float()[ARCH["perm"]]


# --------------------------------------------------------------------------------------------- features
def feat_names(fam):
    names = ["d", "S", "R", "cu"]
    if fam == "huginn":
        names.append("A")
    names += [f"b{a}{b}" for a in URXP for b in URXP]
    return names


def features(d, obs, st, names):
    """[m, H] fp32 feature vectors f_m(d) at a fixed lane state (obs as built by corrop_v3.AFormV3._A)."""
    out = []
    E = None
    dd = d.float()
    for nm in names:
        if nm == "d":
            out.append(dd)
        elif nm == "S":
            out.append(skip_apply(dd, st))
        elif nm == "A":
            out.append(adapter_apply(dd))
        elif nm == "R":
            out.append(rot_apply(dd))
        elif nm == "cu" or nm.startswith("b"):
            if E is None:
                ob = {k: (v.float() if torch.is_tensor(v) else v) for k, v in obs.items()}
                E = V.state_basis(ob, URXP).float()  # [4, H] fixed slot order u, r, x, p
            if nm == "cu":
                out.append(E[0] * (E[0] @ dd))
            else:
                a, b = URXP.index(nm[1]), URXP.index(nm[2])
                out.append(E[a] * (E[b] @ dd))
        else:
            raise KeyError(nm)
    return torch.stack(out)


class FeatOp(V.Op):
    """A_i(d) = sum_m coef[i, m] f_m(d)  (coef [D, m]; zero coefficients are not evaluated). Requires STATS for the
    lane depth i from the same round (eng.core installed by csr_v1.install, one row per lane call)."""

    def __init__(self, feats, coef, name="feat", fam=None):
        self.feats, self.name, self.fam = list(feats), name, fam
        self.coef = torch.as_tensor(coef, dtype=torch.float32)
        self.calls = 0

    def apply(self, i, d, obs):
        c = self.coef[min(i, self.coef.shape[0] - 1)]
        use = [(f, float(cf)) for f, cf in zip(self.feats, c) if float(cf) != 0.0]
        if not use:
            return torch.zeros_like(d)
        st = None
        if any(f == "S" for f, _ in use):
            s_ = STATS[i]
            assert s_["_x"].shape[0] == 1, "FeatOp with S needs one lane per core call"
            st = {k: v[0] for k, v in s_.items()}
        self.calls += 1
        Fm = features(d, obs, st, [f for f, _ in use])
        cv = torch.tensor([cf for _, cf in use], device=Fm.device)
        return (cv @ Fm).to(d.dtype)


V.FeatOp = FeatOp  # resolvable by corrop_v3.op_from_spec through profile specs


# --------------------------------------------------------------------------------------------- Gram fitting
def gram(Fm, T):
    """per-pair sufficient statistics: G = F F^T [m,m], c = F T [m], tt = T.T"""
    T = T.float()
    return Fm @ Fm.T, Fm @ T, float(T @ T)


def fit_ls(G, c, idx, ridge=1e-6, weights=None):
    """least squares on summed Gram restricted to feature indices idx. G [n,m,m], c [n,m] per-pair (summed with
    optional per-pair weights, e.g. 1/tt for per-pair normalized loss). Relative ridge on the diagonal."""
    w = torch.ones(G.shape[0], dtype=torch.float64) if weights is None else weights.double()
    Gs = (G[:, idx][:, :, idx].double() * w[:, None, None]).sum(0)
    cs = (c[:, idx].double() * w[:, None]).sum(0)
    lam = ridge * float(torch.diagonal(Gs).mean().clamp_min(1e-30))
    return torch.linalg.solve(Gs + lam * torch.eye(len(idx), dtype=torch.float64), cs).float()


def pair_resid(G, c, tt, idx, beta):
    """normalized response residual ||T - A d||^2 / ||T||^2 per pair for coefficients beta on features idx."""
    Gi = G[:, idx][:, :, idx].double()
    ci = c[:, idx].double()
    b = beta.double()
    e = tt.double() - 2 * (ci @ b) + torch.einsum("m,nmk,k->n", b, Gi, b)
    return (e.clamp_min(0) / tt.double().clamp_min(1e-30)).float()


# --------------------------------------------------------------------------------------------- validation
class BranchFreeze:
    """forward hooks that DETACH every attention / MLP branch output of the recurrent core, so autograd through F gives
    exactly the skip-path Jacobian (validation of skip_apply against autograd on the real model)."""

    def __init__(self, model, fam):
        self.h = []
        if fam == "ouro":
            for ly in model.model.layers:
                self.h.append(ly.self_attn.register_forward_hook(lambda m, i, o: (o[0].detach(),) + tuple(o[1:])))
                self.h.append(ly.mlp.register_forward_hook(lambda m, i, o: o.detach()))
        elif fam == "huginn":
            for b in model.transformer.core_block:
                self.h.append(b.attn.proj.register_forward_hook(lambda m, i, o: o.detach()))
                self.h.append(b.mlp.register_forward_hook(lambda m, i, o: o.detach()))
        else:
            c = model.config
            for ly in model.model.layers[c.n_input_layers: c.n_input_layers + c.n_recurrent_layers]:
                self.h.append(ly.self_attn.register_forward_hook(lambda m, i, o: (o[0].detach(),) + tuple(o[1:])))
                self.h.append(ly.mlp.register_forward_hook(lambda m, i, o: o.detach()))

    def remove(self):
        for h in self.h:
            h.remove()


def validate_skip(eng, F, i, x, nprobe=3, seed=0):
    """compare v.(J_skip d) from skip_apply with autograd of v.F_frozen(x) (branches detached), plus the share of the
    TRUE linear response captured: cos(J d, J_skip d) and ||J_skip d|| / ||J d|| with J d from autograd (no freeze)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    out = []
    xx = x.detach().float()
    with torch.no_grad():
        F(i, xx[None])
    st = snapshot(i)
    for p in range(nprobe):
        d = torch.randn(xx.shape, generator=g, device=x.device)
        v = torch.randn(xx.shape, generator=g, device=x.device)
        s = skip_apply(d, st)
        bf = BranchFreeze(eng.m, eng.fam)
        try:
            with torch.enable_grad():
                xr = xx.clone().requires_grad_(True)
                y = F(i, xr[None])[0].float()
                (gx,) = torch.autograd.grad((v * y).sum(), xr)
        finally:
            bf.remove()
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):  # double backward needs the math kernel
            _, Jd = torch.autograd.functional.jvp(lambda z: F(i, z[None])[0].float(), (xx,), (d,))
        ref = float(gx @ d)
        out.append({"i": i, "probe": p, "vJskip_d": float(v @ s), "autograd_frozen": ref,
                    "rel_err": abs(float(v @ s) - ref) / max(abs(ref), 1e-30),
                    "cos_skip_true": float((s @ Jd) / (s.norm() * Jd.norm()).clamp_min(1e-30)),
                    "ratio_skip_true": float(s.norm() / Jd.norm().clamp_min(1e-30)),
                    "gain_true": float(Jd.norm() / d.norm()), "gain_skip": float(s.norm() / d.norm())})
    return out


def entropy_kl(ref_lp, lp):
    return float((ref_lp.exp() * (ref_lp - lp)).sum(-1))


def lg10(x):
    return round(math.log10(max(float(x), 1e-30)), 4)
