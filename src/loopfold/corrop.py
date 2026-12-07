"""Correction-operator window solvers (protocol corrop-v2).

Window [a, a+W] of a depth recurrence h_{i+1} = F_i(h_i). Iterate X = (x_0..x_W), x_0 = anchor (held fixed).
One *round* evaluates Y_j = F_{a+j}(x_j) for all j in parallel (W expensive evaluations); a method then maps
(X, Y, its own history) -> X_new using only observed quantities.

A-form (forward substitution, block unit-lower-bidiagonal solve):
    r_{j+1} = Y_j - x_{j+1},   d_0 = 0,   d_{j+1} = beta * (r_{j+1} + A_{a+j}(x_j, d_j, obs)),   X_new = X + d
    A = 0 -> Jacobi (x_new_{j+1} = F(x_j)); A = I -> cumulative Picard on a fixed anchor; A = J(x_j) -> Newton/DEER.
    Operators must satisfy A(.., 0) = 0 (enforced: d = 0 returns 0).
Secants: at depth j between rounds, s = x^k_j - x^{k-1}_j and z = F(x^k_j) - F(x^{k-1}_j) are exact (same token,
depth, prefix KV, aux), observed after the round that evaluates x^k. z is the measured T(x^{k-1}, s).

Nothing here sees reference states: methods receive X, Y and a static info dict (anchor, depth indices, round).
Oracle diagnostics live in the runner (scripts/corrop_window.py) and are flagged there.
"""
import math
from typing import Optional

import torch

EPS = 1e-30


def nrm(x):
    return x.norm(dim=-1)


# ---------------------------------------------------------------------------------------------------- operators
class Op:
    """A_i(x, d, obs) -> vector. obs = dict(x, y, r, k, i, W, j, hist) with tensors on the solver device."""
    name = "op"
    online = False

    def apply(self, i, d, obs):
        raise NotImplementedError

    def observe(self, i, s, z):  # online secant at absolute depth i (s = input change, z = output change)
        pass

    def reset(self):
        pass


class ZeroOp(Op):
    name = "zero"

    def apply(self, i, d, obs):
        return torch.zeros_like(d)


class ScalarOp(Op):
    """alpha[i] * d (alpha signed; per-depth table or a single shared value)"""

    def __init__(self, alpha, name="scalar"):
        self.alpha, self.name = alpha, name

    def apply(self, i, d, obs):
        a = self.alpha if isinstance(self.alpha, (int, float)) else float(self.alpha[i])
        return a * d


class MagScalarOp(Op):
    """state-conditioned signed scalar: alpha_i(g) = c0 + sum_f c_f g_f with observable features g
    (log||d||/||x||, log||r||/||x||, cos(d, y-x), round k); coefficients per depth, clipped to [lo, hi]."""

    def __init__(self, coef, lo=-2.0, hi=3.0, name="magscalar"):
        self.coef, self.lo, self.hi, self.name = coef, lo, hi, name  # coef [D, 5]

    @staticmethod
    def feats(d, obs):
        x, y, r = obs["x"], obs["y"], obs["r"]
        xn = float(nrm(x)) + EPS
        u = y - x
        return torch.tensor([1.0, math.log(float(nrm(d)) / xn + 1e-12), math.log(float(nrm(r)) / xn + 1e-12),
                             float((d @ u) / (nrm(d) * nrm(u) + EPS)), float(obs["k"])])

    def apply(self, i, d, obs):
        a = float(self.coef[i] @ self.feats(d, obs))
        return min(max(a, self.lo), self.hi) * d


class DiagOp(Op):
    def __init__(self, diag, name="diag"):
        self.diag, self.name = diag, name  # [D, H]

    def apply(self, i, d, obs):
        return self.diag[i].to(d) * d


class LowRankOp(Op):
    """alpha_i d (+ diag_i * d) + U_i (V_i^T d); U,V [D or 1, H, r] (shared basis if first dim is 1)"""

    def __init__(self, alpha, U, V, diag=None, name="lowrank"):
        self.alpha, self.U, self.V, self.diag, self.name = alpha, U, V, diag, name

    def apply(self, i, d, obs):
        a = float(self.alpha[i]) if self.alpha is not None else 0.0
        out = a * d
        if self.diag is not None:
            out = out + self.diag[i].to(d) * d
        if self.U is not None:
            k = i if self.U.shape[0] > 1 else 0
            out = out + self.U[k].to(d) @ (self.V[k].to(d).T @ d)
        return out


class BinnedOp(Op):
    """hard-gated mixture: expert chosen by log(||d||/||x||) bin edges (observable); each expert an Op"""

    def __init__(self, edges, experts, name="binned"):
        self.edges, self.experts, self.name = edges, experts, name

    def apply(self, i, d, obs):
        g = math.log(float(nrm(d)) / (float(nrm(obs["x"])) + EPS) + 1e-12)
        b = sum(1 for e in self.edges[i] if g > e)
        return self.experts[b].apply(i, d, obs)


class RadTanOp(Op):
    """normalization-aware: split d into radial (along x) and tangential parts, scale separately per depth,
    optional low-rank term on the tangential part"""

    def __init__(self, a_rad, a_tan, U=None, V=None, name="radtan"):
        self.a_rad, self.a_tan, self.U, self.V, self.name = a_rad, a_tan, U, V, name

    def apply(self, i, d, obs):
        u = obs["x"] / (nrm(obs["x"]) + EPS)
        dr = (d @ u) * u
        dt = d - dr
        out = float(self.a_rad[i]) * dr + float(self.a_tan[i]) * dt
        if self.U is not None:
            k = i if self.U.shape[0] > 1 else 0
            out = out + self.U[k].to(d) @ (self.V[k].to(d).T @ dt)
        return out


def obs_basis(d, obs, use_prev=True):
    """orthonormal basis of the observable directions orthogonal to d: native step u=y-x, residual r, state x,
    previous-round step at this depth (if recorded). Returns [m,H] (m may be < 4 on rank deficiency).
    Fixed slot order; a rank-deficient candidate is replaced by a zero row so coefficients keep their meaning."""
    cands = [obs["y"] - obs["x"], obs["r"], obs["x"]]
    if use_prev and obs.get("prev_step") is not None:
        cands.append(obs["prev_step"])
    dh = d / (nrm(d) + EPS)
    Q = []
    for v in cands:
        w = v - (v @ dh) * dh
        for q in Q:
            w = w - (w @ q) * q
        n = float(nrm(w))
        Q.append(w / n if n > 1e-6 * (float(nrm(v)) + EPS) else torch.zeros_like(w))
    return torch.stack(Q)


class GeomOp(Op):
    """geometric operator: T ~ alpha_i d + ||d|| sum_b gamma_{i,b} q_b, q_b = observable directions orthonormalized
    against d (step, residual, state, previous step). Signed parallel part + rotation into observed directions."""

    def __init__(self, alpha, gamma, use_prev=False, name="geom"):
        self.alpha, self.gamma, self.use_prev, self.name = alpha, gamma, use_prev, name  # gamma [D, 3 or 4]

    def apply(self, i, d, obs):
        out = float(self.alpha[i]) * d
        Q = obs_basis(d, obs, self.use_prev)
        if Q.shape[0]:
            g = self.gamma[i][:Q.shape[0]].to(d)
            out = out + nrm(d) * (g @ Q)
        return out


class CoarseOp(Op):
    """Parareal-style coarse propagator correction G_i(x+d) - G_i(x) for a quadratic reduced model
    G_i(x) = M_i x + P (q (x) q) with q = B^T x (B [H,r] POD basis): exact difference (nonlinear in d)."""

    def __init__(self, M_alpha, B, Mq, Hq, name="coarse_quad"):
        self.M_alpha, self.B, self.Mq, self.Hq, self.name = M_alpha, B, Mq, Hq, name  # B [H,r], Mq [D,r,r], Hq [D,r,r*(r+1)/2]

    @staticmethod
    def quad_diff(q0, dq):
        """quad(q0+dq) - quad(q0) for upper-triangular pair products, factored (no cancellation):
        (q0a+da)(q0b+db) - q0a q0b = da q0b + q0a db + da db. Works on [r] or [N,r]."""
        r = q0.shape[-1]
        iu = torch.triu_indices(r, r, device=q0.device)
        a, b = iu[0], iu[1]
        return dq[..., a] * q0[..., b] + q0[..., a] * dq[..., b] + dq[..., a] * dq[..., b]

    def apply(self, i, d, obs):
        B = self.B.to(d)
        q0, dq = B.T @ obs["x"], B.T @ d
        out = self.Mq[i].to(d) @ dq + self.Hq[i].to(d) @ self.quad_diff(q0, dq)
        return float(self.M_alpha[i]) * d + B @ out


class BroydenOp(Op):
    """online forward Broyden / anchored multisecant on top of a base operator A0 (per absolute depth).
    mode 'good': sequential rank-1 updates A <- A + (z - A s) s^T / (s^T s + lam ||s||^2), rank <= mem (oldest dropped
    by refit from stored pairs); mode 'msec': A = A0 + (Z - A0 S)(S^T S + lam diag)^-1 S^T over the last mem pairs."""
    online = True

    def __init__(self, base: Op, mem=4, lam=1e-3, mode="msec", name="broyden"):
        self.base, self.mem, self.lam, self.mode, self.name = base, mem, lam, mode, name
        self.reset()

    def reset(self):
        self.S, self.Z = {}, {}
        self.base.reset()

    def observe(self, i, s, z):
        if float(nrm(s)) < 1e-12:
            return
        self.S.setdefault(i, []).append(s)
        self.Z.setdefault(i, []).append(z)
        self.S[i], self.Z[i] = self.S[i][-self.mem:], self.Z[i][-self.mem:]

    def apply(self, i, d, obs):
        a0 = self.base.apply(i, d, obs)
        if not self.S.get(i):
            return a0
        S = torch.stack(self.S[i], 1)  # [H,m]
        Z = torch.stack(self.Z[i], 1)
        if self.mode == "good":  # sequential rank-1 updates replayed from A0 (exact for stored pairs order)
            cols_u, cols_v = [], []
            for c in range(S.shape[1]):
                s, z = S[:, c], Z[:, c]
                As = self.base.apply(i, s, obs) + sum(u * (v @ s) for u, v in zip(cols_u, cols_v)) if cols_u else \
                    self.base.apply(i, s, obs)
                den = float(s @ s) * (1 + self.lam)
                cols_u.append((z - As) / den)
                cols_v.append(s)
            return a0 + sum(u * (v @ d) for u, v in zip(cols_u, cols_v))
        A0S = torch.stack([self.base.apply(i, S[:, c], obs) for c in range(S.shape[1])], 1)
        G = S.T @ S
        G = G + self.lam * torch.diag(torch.diagonal(G)) + 1e-30 * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
        coef = torch.linalg.solve(G, S.T @ d)
        return a0 + (Z - A0S) @ coef


class SubspaceSecantOp(Op):
    """online local subspace secant: fit A on span(S) only (least squares within span), base operator outside span"""
    online = True

    def __init__(self, base: Op, mem=4, lam=1e-3, name="subsec"):
        self.base, self.mem, self.lam, self.name = base, mem, lam, name
        self.reset()

    def reset(self):
        self.S, self.Z = {}, {}

    def observe(self, i, s, z):
        if float(nrm(s)) < 1e-12:
            return
        self.S.setdefault(i, []).append(s)
        self.Z.setdefault(i, []).append(z)
        self.S[i], self.Z[i] = self.S[i][-self.mem:], self.Z[i][-self.mem:]

    def apply(self, i, d, obs):
        if not self.S.get(i):
            return self.base.apply(i, d, obs)
        S = torch.stack(self.S[i], 1)
        Z = torch.stack(self.Z[i], 1)
        Q, Rr = torch.linalg.qr(S)
        keep = torch.abs(torch.diagonal(Rr)) > 1e-6 * torch.abs(torch.diagonal(Rr)).max()
        Q, Rr, Zk = Q[:, keep], Rr[keep][:, keep], Z[:, keep]
        dp = Q.T @ d
        dperp = d - Q @ dp
        # A Q = Z R^-1 (secants in orthonormal coordinates)
        AQ = torch.linalg.solve_triangular(Rr.T, Zk.T, upper=False).T if Rr.numel() else Zk
        return AQ @ dp + self.base.apply(i, dperp, obs)


# ---------------------------------------------------------------------------------------------------- methods
class Method:
    name = "method"
    kind = "parallel"
    oracle = False

    def start(self, X0, info):
        self.prevX, self.prevY = None, None

    def update(self, X, Y, info):
        raise NotImplementedError


class AForm(Method):
    """forward substitution with operator op; damping beta; optional trust clip ||A d|| <= rho ||d||"""

    def __init__(self, op: Op, beta=1.0, rho=None, name=None):
        self.op, self.beta, self.rho = op, beta, rho
        self.name = name or op.name

    def start(self, X0, info):
        super().start(X0, info)
        self.op.reset()
        self.steps_prev = None

    def update(self, X, Y, info):
        a, W = info["a"], X.shape[0] - 1
        if self.prevX is not None:  # exact same-depth secants from the previous round
            for j in range(W):
                self.op.observe(a + j, X[j] - self.prevX[j], Y[j] - self.prevY[j])
        R = Y - X[1:]
        d = torch.zeros_like(X[0])
        Dl = []
        for j in range(W):
            if j == 0 or float(nrm(d)) == 0.0:
                Ad = torch.zeros_like(d)
            else:
                obs = {"x": X[j], "y": Y[j], "r": R[j], "k": info["k"], "i": a + j, "W": W, "j": j,
                       "prev_step": None if self.steps_prev is None else self.steps_prev[j]}
                Ad = self.op.apply(a + j, d, obs)
                if self.rho is not None:
                    na, nd = float(nrm(Ad)), float(nrm(d))
                    if na > self.rho * nd:
                        Ad = Ad * (self.rho * nd / na)
                if not torch.isfinite(Ad).all():
                    Ad = torch.zeros_like(d)
            d = self.beta * (R[j] + Ad)
            Dl.append(d)
        self.prevX, self.prevY = X.clone(), Y.clone()
        self.steps_prev = Y - X[:-1]
        Xn = X.clone()
        Xn[1:] = X[1:] + torch.stack(Dl)
        return Xn


class LagKernel(Method):
    """direct causal lag kernel on the current residuals: d_j = r_j + sum_{l=1..q} kappa_{i,l} r_{j-l}
    (+ optional low-rank lag maps U_l V_l^T). kappa [D, q] indexed by absolute target depth i = a + j (1-based j)."""

    def __init__(self, kappa, q, UV=None, name="lag"):
        self.kappa, self.q, self.UV, self.name = kappa, q, UV, name

    def update(self, X, Y, info):
        a, W = info["a"], X.shape[0] - 1
        R = Y - X[1:]
        Xn = X.clone()
        for j in range(W):
            i = a + j + 1
            d = R[j].clone()
            for l in range(1, min(self.q, j) + 1):
                d = d + float(self.kappa[i - 1, l - 1]) * R[j - l]
                if self.UV is not None:
                    U, V = self.UV[l - 1]
                    d = d + U[i - 1].to(d) @ (V[i - 1].to(d).T @ R[j - l])
            Xn[j + 1] = X[j + 1] + d
        return Xn


class Anderson(Method):
    """Type-II Anderson acceleration on the window fixed-point map G(X) = (x_0, Y) (Jacobi map), history m,
    Tikhonov reg lam (scaled by trace), restart when the coefficient norm explodes; triangular=True solves a separate
    least-squares problem per depth j using residual rows <= j only (adapted from ParaTAA's triangular idea; not a
    faithful reproduction of ParaTAA)."""

    def __init__(self, m=3, lam=1e-6, beta=1.0, triangular=False, base_picard=False, name=None):
        self.m, self.lam, self.beta, self.tri, self.picard = m, lam, beta, triangular, base_picard
        self.name = name or (("taa" if triangular else "aa") + f"{m}" + ("p" if base_picard else ""))

    def start(self, X0, info):
        super().start(X0, info)
        self.Fh, self.Gh = [], []

    def G(self, X, Y):
        if not self.picard:
            return torch.cat([X[:1], Y])
        R = Y - X[1:]
        return torch.cat([X[:1], X[1:] + torch.cumsum(R, 0)])

    def update(self, X, Y, info):
        g = self.G(X, Y)[1:]
        f = g - X[1:]  # [W,H]
        self.Fh.append(f)
        self.Gh.append(g)
        self.Fh, self.Gh = self.Fh[-(self.m + 1):], self.Gh[-(self.m + 1):]
        Xn = X.clone()
        if len(self.Fh) == 1:
            Xn[1:] = X[1:] + self.beta * f
            return Xn
        dF = torch.stack([self.Fh[c + 1] - self.Fh[c] for c in range(len(self.Fh) - 1)], -1)  # [W,H,n]
        dG = torch.stack([self.Gh[c + 1] - self.Gh[c] for c in range(len(self.Gh) - 1)], -1)
        W = X.shape[0] - 1
        if not self.tri:
            A = dF.reshape(-1, dF.shape[-1])
            gam = self._ls(A, f.reshape(-1))
            if gam is None:
                self.Fh, self.Gh = self.Fh[-1:], self.Gh[-1:]
                Xn[1:] = X[1:] + self.beta * f
                return Xn
            xg = g - (dG @ gam)
            xf = f - (dF @ gam)
            Xn[1:] = xg - (1 - self.beta) * xf
            return Xn
        for j in range(W):
            A = dF[: j + 1].reshape(-1, dF.shape[-1])
            gam = self._ls(A, f[: j + 1].reshape(-1))
            if gam is None:
                Xn[j + 1] = X[j + 1] + self.beta * f[j]
                continue
            Xn[j + 1] = (g[j] - dG[j] @ gam) - (1 - self.beta) * (f[j] - dF[j] @ gam)
        return Xn

    def _ls(self, A, b):
        G = A.T @ A
        tr = float(torch.trace(G)) / G.shape[0] + EPS
        G = G + self.lam * tr * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
        try:
            gam = torch.linalg.solve(G, A.T @ b)
        except RuntimeError:
            return None
        if not torch.isfinite(gam).all() or float(gam.abs().max()) > 1e3:
            return None
        return gam


class NewtonFD(Method):
    """Newton / DEER-style A-form with the *actual* local Jacobian at the current iterate, J(x_j) d_j, by central
    finite differences (step rel*||x_j|| along d_j/||d_j||). Sequential within a round: one extra 2-row backbone call
    per depth per round (counted in self.extra_calls). Expensive diagnostic, not a deployable cheap operator."""
    kind = "sequential_diag"

    def __init__(self, rel=1e-3, beta=1.0, name=None):
        self.rel, self.beta = rel, beta
        self.name = name or f"newton_fd{'' if beta == 1.0 else f'_b{beta}'}"

    def start(self, X0, info):
        super().start(X0, info)
        self.extra_calls = 0

    def update(self, X, Y, info):
        F, a, W = info["F"], info["a"], X.shape[0] - 1
        R = Y - X[1:]
        d = torch.zeros_like(X[0])
        Dl = []
        for j in range(W):
            nd = float(nrm(d))
            if j == 0 or nd == 0.0:
                Ad = torch.zeros_like(d)
            else:
                hs = self.rel * float(nrm(X[j]))
                v = d / nd
                Z = F(a + j, torch.stack([X[j] + hs * v, X[j] - hs * v]))
                self.extra_calls += 1
                Ad = nd * (Z[0] - Z[1]) / (2 * hs)
                if not torch.isfinite(Ad).all():
                    Ad = torch.zeros_like(d)
            d = self.beta * (R[j] + Ad)
            Dl.append(d)
        Xn = X.clone()
        Xn[1:] = X[1:] + torch.stack(Dl)
        return Xn


# ---------------------------------------------------------------------------------------------------- registry
def _op_from_spec(spec):
    """profile entry {"cls": name, "kwargs": {...}} -> Op (nested Ops for BinnedOp experts / base)"""
    kw = dict(spec["kwargs"])
    if "experts" in kw:
        kw["experts"] = [_op_from_spec(e) for e in kw["experts"]]
    if "base" in kw:
        kw["base"] = _op_from_spec(kw["base"])
    return globals()[spec["cls"]](**kw)


def _base(tok, profile):
    if tok == "0":
        return ZeroOp()
    if tok == "I":
        return ScalarOp(1.0, name="I")
    if tok.startswith("s"):
        return ScalarOp(float(tok[1:]), name=tok)
    if tok.startswith("prof="):
        return _op_from_spec(profile["ops"][tok[5:]])
    raise ValueError(tok)


def make_method(name, profile=None):
    """method name grammar (all deployable unless noted):
      jac | pic | s<alpha> | jac_b<beta> | pic_b<beta> | s<alpha>_b<beta>
      aa<m>[p] | taa<m>[p]                       Anderson (p: Picard base map)
      bro_<msec|good>_<A0>_m<mem>[_l<lam>]       online Broyden, A0 in {0, I, s<a>, prof=<op>}
      subsec_<A0>_m<mem>                         online subspace secant
      prof=<op>[_b<beta>][_r<rho>]               offline operator from profile["ops"]
      lag=<name>                                 causal lag kernel from profile["lags"]
      newton_fd[_b<beta>]                        sequential FD-Jacobian diagnostic (extra calls)"""
    if name == "jac":
        return AForm(ZeroOp(), name=name)
    if name == "pic":
        return AForm(ScalarOp(1.0), name=name)
    if name.startswith("newton_fd"):
        beta = float(name.split("_b")[1]) if "_b" in name else 1.0
        return NewtonFD(beta=beta, name=name)
    if name.startswith("aa") or name.startswith("taa"):
        tri = name.startswith("taa")
        body = name[3:] if tri else name[2:]
        pic = body.endswith("p")
        return Anderson(m=int(body.rstrip("p")), triangular=tri, base_picard=pic, name=name)
    if name.startswith("bro_") or name.startswith("subsec_"):
        parts = name.split("_")
        if parts[0] == "bro":
            mode, a0, rest = parts[1], parts[2], parts[3:]
        else:
            mode, a0, rest = None, parts[1], parts[2:]
        mem = int([p for p in rest if p.startswith("m")][0][1:])
        lam = float([p for p in rest if p.startswith("l")][0][1:]) if any(p.startswith("l") for p in rest) else 1e-3
        base = _base(a0, profile)
        op = BroydenOp(base, mem=mem, lam=lam, mode=mode, name=name) if mode else \
            SubspaceSecantOp(base, mem=mem, lam=lam, name=name)
        return AForm(op, name=name)
    if name.startswith("lag="):
        L = profile["lags"][name[4:]]
        return LagKernel(L["kappa"], L["q"], L.get("UV"), name=name)
    beta, rho, core = 1.0, None, name
    for p in name.split("_")[1:]:
        if p.startswith("b") and p[1:].replace(".", "").replace("-", "").isdigit():
            beta = float(p[1:])
        if p.startswith("r") and p[1:].replace(".", "").isdigit():
            rho = float(p[1:])
    core = name.split("_")[0]
    if core == "jac":
        op = ZeroOp()
    elif core == "pic":
        op = ScalarOp(1.0)
    elif core.startswith("prof="):
        op = _op_from_spec(profile["ops"][core[5:]])
    elif core.startswith("s"):
        op = ScalarOp(float(core[1:]))
    else:
        raise ValueError(name)
    return AForm(op, beta=beta, rho=rho, name=name)


# ---------------------------------------------------------------------------------------------------- driver
def solve_window(F, x_anchor, W, methods, K, a=0, init=None, record=None):
    """CPU/GPU reference driver for one window (used by unit tests, the synthetic studies and the GPU runner).
    F(i, Xbatch) -> F_i applied row-wise. init [W+1,H] optional initial iterate (default constant predictor).
    x_anchor / init may be dicts keyed by method name (per-method approximate anchors in sliding-commit stride).
    Returns {name: [X^0, X^1, ..., X^K]}. All methods' F calls for depth j are batched in one F(a+j, .) call.
    record(name, k, X_prev, Y_prev, X_new) sees each round (Y_prev = F applied to X_prev). A method whose update
    raises falls back to the Jacobi update for that round and is flagged in method.errors (never silent)."""
    anchors = x_anchor if isinstance(x_anchor, dict) else {m.name: x_anchor for m in methods}  # per-method anchors
    inits = init if isinstance(init, dict) else {m.name: init for m in methods}
    cur, out = {}, {}
    for m in methods:
        xa, it = anchors[m.name], inits.get(m.name)
        X0 = it.clone() if it is not None else xa[None].repeat(W + 1, 1)
        X0[0] = xa
        cur[m.name], out[m.name] = X0.clone(), [X0.clone()]
        m.start(X0, {"a": a, "W": W})
        m.errors = []
    for k in range(1, K + 1):
        Ys = {n: [] for n in cur}
        for j in range(W):
            batch = torch.stack([cur[m.name][j] for m in methods])
            yj = F(a + j, batch)
            for c, m in enumerate(methods):
                Ys[m.name].append(yj[c])
        for m in methods:
            Y = torch.stack(Ys[m.name])
            X = cur[m.name]
            try:
                Xn = m.update(X, Y, {"a": a, "k": k, "F": F})
                if not torch.isfinite(Xn).all():
                    raise FloatingPointError("non-finite iterate")
            except Exception as e:  # noqa: BLE001  (recorded, Jacobi fallback)
                m.errors.append(f"k{k}:{type(e).__name__}:{str(e)[:80]}")
                Xn = X.clone()
                Xn[1:] = Y
            if record is not None:
                record(m.name, k, X, Y, Xn)
            cur[m.name] = Xn
            out[m.name].append(Xn.clone())
    return out


def exact_traj(F, x_anchor, W, a=0):
    xs = [x_anchor]
    for j in range(W):
        xs.append(F(a + j, xs[-1][None])[0])
    return torch.stack(xs)
