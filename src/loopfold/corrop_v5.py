"""corrop-v5 helpers (additive; corrop_v4 is unchanged).

1. Explicit decode-KV bank maps (Ouro O1). A map lists, for every loop slot j = 0..D-1 (zero-based; human label j+1),
   the slot whose K/V the LATER tokens read at loop j for this (generated) position:
       full [0,1,2,3]   first_last [0,3,3,3]   first2_last [0,1,3,3]   first_penultimate_last [0,2,2,3]
       penultimate_terminal_diagnostic [0,1,2,2] (the terminal slot reads the penultimate bank; NOT last sharing)
       last [3,3,3,3]
   Sources must be fixed points of the map (map[map[j]] == map[j]) and must have been EXECUTED for this token: there is
   no silent fallback to the last executed slot (v4 share_map fell back; v5 raises). The current token always computes
   with its own lane-specific K/V; maps are realized after the token is finished (decode positions; prompt full).
   kv_banks_stored = number of distinct source slots (x L layers) actually needed after commit.

2. Terminal-bank candidates without a full backbone refresh (Ouro O2). The terminal slot's K/V were produced by the
   LAST evaluation of depth D-1, whose input x_old differs from the committed predecessor x_new = x_{D-1}. Per layer
   l, Ouro computes K_l = RoPE(k_proj(input_layernorm(r_l))), V_l = v_proj(input_layernorm(r_l)) from the residual
   stream r_l entering layer l (r_0 = loop input). Candidates (all causal, no extra F):
       stale    keep the last-eval bank (baseline, zero work)
       sel      among terminal banks already computed in earlier rounds of this token, keep the one whose input is
                closest to x_new (observable distances only)
       sec      scalar secant: s = <x_new-x_old, x_old-x_prev>/||x_old-x_prev||^2 (clipped to [-1, 2]);
                K,V += s (K_old - K_prev) per layer (needs the previous round's terminal bank; zero matvec)
       l0       exact layer-0 K/V from x_new (one RMSNorm + k_proj/v_proj + RoPE), deeper layers stale
       rid      residual-identity propagation: r_l' = r_l + (x_new - x_old) for every layer, K/V re-projected
                (L RMSNorms + L k/v projections, no attention / MLP / q / o)
       rfit     r_l' = r_l + beta_l (x_new - x_old), beta_l fitted offline (profile) by least squares on the fit split
       lkv<r>   profile low-rank linear map of delta = x_new - x_old to the per-layer PRE-RoPE K and V change:
                [dk_l, dv_l] = (delta @ U_l[:, :r]) @ B_l[:r]  (fitted offline by reduced-rank ridge on (delta, oracle
                bank - stale bank) pairs of the fit split); K += RoPE(dk), V += dv. Cost L*(H*r + r*2*nkv*hd) MACs.
   'oracle' (offline, charged, never online): K/V from the residuals of an actual F_{D-1}(x_new) re-execution
   (== ^K bank). Used for headroom and per-layer K/V error diagnostics only.
"""
import math

import torch

BANK_MAPS = {"full": [0, 1, 2, 3], "first_last": [0, 3, 3, 3], "first2_last": [0, 1, 3, 3],
             "first_penultimate_last": [0, 2, 2, 3], "penultimate_terminal_diagnostic": [0, 1, 2, 2],
             "last": [3, 3, 3, 3]}
SHORT = {"full": "full", "fl": "first_last", "f2l": "first2_last", "fpl": "first_penultimate_last",
         "ptd": "penultimate_terminal_diagnostic", "last": "last"}
TERMINAL = ("stale", "sel", "sec", "l0", "rid", "rfit", "lkv8", "lkv16", "lkv32", "lkv64")


def bank_map(policy: str, D: int):
    """policy name | short alias | 'map:a,b,c,d' | 'first_last@b<alpha>' (blend, see blend_alpha) -> list[int]"""
    p = policy.split("@")[0]
    p = SHORT.get(p, p)
    if p.startswith("map:"):
        m = [int(v) for v in p[4:].split(",")]
    else:
        m = list(BANK_MAPS[p])
        if D != 4:  # generic: scale the 4-slot templates (first = 0, last = D-1)
            if p == "full":
                m = list(range(D))
            elif p == "last":
                m = [D - 1] * D
            elif p == "first_last":
                m = [0] + [D - 1] * (D - 1)
            elif p == "first2_last":
                m = [0, 1] + [D - 1] * (D - 2)
            else:
                raise ValueError(f"{p} defined for D=4 only")
    assert len(m) == D and all(0 <= s < D for s in m), (policy, m)
    assert all(m[s] == s for s in m), f"bank map sources must be fixed points: {m}"
    return m


def blend_alpha(policy: str):
    """'first_last@b0.5': before the copies, the TERMINAL source bank of this token becomes
    alpha * terminal + (1 - alpha) * penultimate (both computed for this token; nothing extra is retained)."""
    if "@b" in policy:
        return float(policy.split("@b")[1])
    return None


def share_copies(policy: str, D: int, written):
    """-> [(dst, src)] copies realizing the map for one finished token. Raises if a source was not executed."""
    m = bank_map(policy, D)
    out = []
    for j, s in enumerate(m):
        if s != j:
            if s not in written:
                raise RuntimeError(f"bank map {policy}: source slot {s} not executed for this token (written={sorted(written)})")
            out.append((j, s))
    return out


def kv_banks_stored(policy: str, D: int, L: int) -> int:
    return len(set(bank_map(policy, D))) * L


@torch.no_grad()
def apply_map(Kcore, Vcore, r, t, policy, D, written):
    """Kcore/Vcore [L, D, B, nkv, T, hd]; realize `policy` for position t of row r (after the token)."""
    al = blend_alpha(policy)
    if al is not None:
        Kcore[:, D - 1, r, :, t] = al * Kcore[:, D - 1, r, :, t] + (1 - al) * Kcore[:, D - 2, r, :, t]
        Vcore[:, D - 1, r, :, t] = al * Vcore[:, D - 1, r, :, t] + (1 - al) * Vcore[:, D - 2, r, :, t]
    for dst, src in share_copies(policy, D, written):
        Kcore[:, dst, r, :, t] = Kcore[:, src, r, :, t]
        Vcore[:, dst, r, :, t] = Vcore[:, src, r, :, t]


# ------------------------------------------------------------------------------------------------ Ouro K/V re-projection
class OuroKV:
    """Per-layer K/V re-projection from residual-stream inputs (Ouro). Forward pre-hooks capture r_l of a chosen call."""

    def __init__(self, model):
        self.layers = list(model.model.layers)
        self.mod = __import__("sys").modules[type(model).__module__]
        self.cap = None
        self.hooks = [ly.register_forward_pre_hook(self._hook(l), with_kwargs=True) for l, ly in enumerate(self.layers)]

    def _hook(self, l):
        def f(mod, args, kwargs):
            if self.cap is not None:
                hs = args[0] if args else kwargs["hidden_states"]
                self.cap[l] = hs.detach().reshape(-1, hs.shape[-1])[-1].clone()  # [H] of the (single) query row
        return f

    def start(self):
        self.cap = {}

    def stop(self):
        c, self.cap = self.cap, None
        return torch.stack([c[l] for l in range(len(self.layers))])  # [L, H]

    def rope(self, k, pe):
        """k [L', nkv, hd] pre-RoPE -> RoPE(k) at the position of pe"""
        cos, sin = pe
        kk = k[:, :, None]  # [L', nkv, 1, hd] (batch = layers)
        _, kr = self.mod.apply_rotary_pos_emb(kk, kk, cos, sin)
        return kr[:, :, 0]

    def kv(self, R, pe, layers=None, rope=True):
        """R [L', H] residual inputs (one token) -> K, V [L', nkv, hd] (RoPE applied to K with pe=(cos, sin))."""
        cos, sin = pe
        Ks, Vs = [], []
        idx = range(R.shape[0]) if layers is None else layers
        for n, l in enumerate(idx):
            ly = self.layers[l]
            at = ly.self_attn
            h = ly.input_layernorm(R[n][None, None].to(next(ly.parameters()).dtype))
            hd = at.head_dim
            k = at.k_proj(h).view(1, 1, -1, hd).transpose(1, 2)
            v = at.v_proj(h).view(1, 1, -1, hd).transpose(1, 2)
            if rope:
                _, k = self.mod.apply_rotary_pos_emb(k, k, cos, sin)
            Ks.append(k[0, :, 0])
            Vs.append(v[0, :, 0])
        return torch.stack(Ks), torch.stack(Vs)


def secant_scale(x_new, x_old, x_prev, lo=-1.0, hi=2.0):
    dx = x_old - x_prev
    n2 = float(dx @ dx)
    if n2 <= 0:
        return 0.0
    s = float((x_new - x_old) @ dx) / n2
    return max(lo, min(hi, s))


# ------------------------------------------------------------------------------------------------ Huginn operators
def wh_spectral_norm(c0, c1, Wh, iters=30, seed=0):
    """||c0 I + c1 Wh||_2 by power iteration on M^T M (approximate, reported as such) and the rigorous upper bound
    |c0| + |c1| sigma_max(Wh)."""
    g = torch.Generator(device=Wh.device).manual_seed(seed)
    v = torch.randn(Wh.shape[1], device=Wh.device, generator=g, dtype=torch.float32)
    v = v / v.norm()
    Whf = Wh.float()
    for _ in range(iters):
        w = c0 * v + c1 * (Whf @ v)
        v2 = c0 * w + c1 * (Whf.T @ w)
        v = v2 / v2.norm().clamp_min(1e-30)
    w = c0 * v + c1 * (Whf @ v)
    return float(w.norm())


class ClipOp:
    """per-applied-vector clip ||A(d)|| <= rho ||d|| (nonlinear variant, distinct from a spectral cap)"""
    online = False

    def __init__(self, inner, rho, name=None):
        self.inner, self.rho = inner, float(rho)
        self.name = name or f"{inner.name}~c{rho}"

    def apply(self, i, d, obs):
        a = self.inner.apply(i, d, obs)
        na, nd = float(a.norm()), float(d.norm())
        if na > self.rho * nd > 0:
            a = a * (self.rho * nd / na)
        return a

    def observe(self, i, s, z):
        pass

    def reset(self):
        pass


def pair_gram(d, T, Wh, x, Aeff, u=None):
    """compact on-policy pair record (no raw vectors): norms / inner products of d, W_h d, T, A_eff (and u)."""
    Whd = (d.to(Wh.dtype) @ Wh.T).float()
    vs = {"d": d, "Whd": Whd, "T": T, "A": Aeff}
    if u is not None:
        vs["u"] = u
    names = list(vs)
    M = torch.stack([vs[n].double() for n in names])
    G = (M @ M.T).cpu()
    out = {"nx": float(x.norm())}
    for a in range(len(names)):
        for b in range(a, len(names)):
            out[f"{names[a]}.{names[b]}"] = float(G[a, b])
    return out
