"""corrop-v3: stable geometry-aware correction operators, limited propagation, parallel-probe Newton, true W/K/S
sliding schedules and the sparse endpoint-only (pruned) control. Additive to loopfold.corrop (v2 code unchanged).

Notation (one window [a, a+W], lanes j = 0..W, x_0 = anchor): round k evaluates Y_j = F_{a+j}(x_j) for all j;
r_{j+1} = Y_j - x_{j+1}; A-form d_0 = 0, d_{j+1} = r_{j+1} + A_{a+j}(x_j, d_j, obs); x_new = x + d.
For the full undamped A-form the new local residual is exactly r_new_{j+1} = F(x_j + d_j) - x_new_{j+1}
= T_{a+j}(x_j, d_j) - A_{a+j}(x_j, d_j)  (T(x,d) = F(x+d) - F(x)): the operator's on-policy transmission error IS the
next residual (tests/test_corrop_v3_unit.py checks the identity).

Output normalization (V1 mechanism): Ouro's recurrent map ends with the final RMSNorm and Huginn's core block with
norm_4, so every F(x) lies on the weighted sphere S_g = {v : mean((v/g)^2) = c} (c = 1 up to the norm eps). Then any
finite transmission is a chord, T = F(x+d) - F(x) with F(x), F(x+d) in S_g, and its component along the g-metric
radial direction is exactly <y, T>_g = -||T||_g^2 / 2 (even, second order in d). `RetractOp` keeps a linear
(locally consistent, odd) prediction and restores this exact curvature term by radial retraction onto S_g.

All operators see only observables of the current iterate (x, y = F(x), r, previous-round step); no reference states.
"""
import math
import re

import torch

from . import corrop as C
from .corrop import Op, AForm, Method, ZeroOp, ScalarOp, nrm, EPS

NORM = {"g": None, "on": False}


def set_norm(g):
    """g: output-normalization gain vector of F (None: F is not output-normalized; retraction disabled)."""
    NORM["g"] = None if g is None else g.detach().float()
    NORM["on"] = g is not None


def _gain(v):
    g = NORM["g"]
    if g is None:
        return torch.ones_like(v)
    g = g.to(v)
    ga = g.abs()
    return torch.where(ga > 1e-6 * ga.max(), g, torch.full_like(g, 1e-6) * ga.max())


def rms_g(v):
    """g-metric RMS of v [..., H]: sqrt(mean((v/g)^2))"""
    return ((v / _gain(v)) ** 2).mean(-1).sqrt()


def retract(p, y):
    """radial (g-metric) retraction of p onto the sphere through y: p * rms_g(y) / rms_g(p)"""
    return p * (rms_g(y) / rms_g(p).clamp_min(1e-30)).unsqueeze(-1)


def state_basis(obs, slots="urxp"):
    """orthonormal basis of observable state directions INDEPENDENT of the queried d (linear consistency):
    u = y - x (native step), r (residual), x (state), p (previous-round step at this lane). Fixed slot order,
    rank-deficient slots become zero rows (coefficients keep their meaning). -> [m, H]"""
    cand = {"u": obs["y"] - obs["x"], "r": obs["r"], "x": obs["x"], "p": obs.get("prev_step")}
    Q = []
    for s in slots:
        v = cand[s]
        if v is None:
            Q.append(torch.zeros_like(obs["x"]))
            continue
        w = v.clone()
        for q in Q:
            w = w - (w @ q) * q
        n = float(nrm(w))
        Q.append(w / n if n > 1e-6 * (float(nrm(v)) + EPS) else torch.zeros_like(w))
    return torch.stack(Q)


# ---------------------------------------------------------------------------------------------------- operators
class LinBasisOp(Op):
    """linear-consistent geometric operator: A d = alpha_i d + E^T M_i E d, E = state_basis(obs, slots) [m,H]
    (independent of d, so A is linear and odd in d at fixed state). M_i [m,m] full (signed, incl. off-diagonal
    cross terms); slots='u' with M [1,1] is the signed rank-1 step operator alpha d + c (u.d) u/||u||^2."""

    def __init__(self, alpha, M, slots="urxp", name="linbasis"):
        self.alpha, self.M, self.slots, self.name = alpha, M, slots, name  # alpha [D], M [D,m,m]

    def apply(self, i, d, obs):
        E = state_basis(obs, self.slots)
        return float(self.alpha[i]) * d + E.T @ (self.M[i].to(d) @ (E @ d))


class RetractOp(Op):
    """A(d) = retract(y + inner(d), y) - y: linear prediction + exact radial curvature of the normalized output.
    A(0) = 0; first order equals the inner op projected onto the g-tangent space at y."""

    def __init__(self, inner, name=None):
        self.inner = inner
        self.name = name or f"ret_{getattr(inner, 'name', 'op')}"

    def apply(self, i, d, obs):
        lin = self.inner.apply(i, d, obs)
        if not NORM["on"]:
            return lin
        y = obs["y"]
        return retract(y + lin, y) - y

    def reset(self):
        self.inner.reset()

    def observe(self, i, s, z):
        self.inner.observe(i, s, z)


class HybridOp(Op):
    """A = L(d) + g(m) gamma_i ||d|| q_u, m = ||d||/||x||, smooth gate g(m) = m/(m + m0_i) (-> 0 as d -> 0, so the
    even step term is O(||d||^2) near zero); q_u = (y-x) orthogonalized against d (the v2 geom step slot)."""

    def __init__(self, lin, gamma, m0, name="hybrid"):
        self.lin, self.gamma, self.m0, self.name = lin, gamma, m0, name

    def apply(self, i, d, obs):
        out = self.lin.apply(i, d, obs)
        nd = float(nrm(d))
        if nd == 0.0:
            return out
        m = nd / (float(nrm(obs["x"])) + EPS)
        u = obs["y"] - obs["x"]
        dh = d / nd
        w = u - (u @ dh) * dh
        nw = float(nrm(w))
        if nw <= 1e-6 * (float(nrm(u)) + EPS):
            return out
        gate = m / (m + float(self.m0[i]))
        return out + gate * float(self.gamma[i]) * nd * (w / nw)


class ScaledOp(Op):
    """lam * inner(d) (derivative-free rollout tuning of a fitted operator's strength)"""

    def __init__(self, inner, lam, name=None):
        self.inner, self.lam = inner, lam
        self.name = name or f"{inner.name}x{lam}"

    def apply(self, i, d, obs):
        return self.lam * self.inner.apply(i, d, obs)


class DepthMaskOp(Op):
    """inner op only on absolute depths i in [lo, hi), else 0 (late-only / early-only operators)"""

    def __init__(self, inner, lo=0, hi=10 ** 9, name=None):
        self.inner, self.lo, self.hi = inner, lo, hi
        self.name = name or f"{inner.name}@{lo}-{hi}"

    def apply(self, i, d, obs):
        return self.inner.apply(i, d, obs) if self.lo <= i < self.hi else torch.zeros_like(d)

    def reset(self):
        self.inner.reset()

    def observe(self, i, s, z):
        self.inner.observe(i, s, z)


# ---------------------------------------------------------------------------------------------------- methods
class AFormV3(Method):
    """A-form with limited / damped propagation of the operator term (never of the local residual):
      q=None (full):  d_{j+1} = r_{j+1} + lam * A_{a+j}(x_j, d_j)
      q (rolling):    endpoint-specific truncated recurrence: d_{j+1} = e_{j+1}, e_s = 0 at s = max(0, j+1-q),
                      e_{l+1} = r_{l+1} + lam * A_{a+l}(x_l, e_l) (same Y/r; O(Wq) op calls; q=1 -> Jacobi)
      block=q:        periodic reset: the incoming correction is discarded at lanes j with j % q == 0 (O(W))
    lam=1, q=None reproduces corrop.AForm exactly."""

    def __init__(self, op, q=None, lam=1.0, block=None, name=None):
        self.op, self.q, self.lam, self.block = op, q, lam, block
        self.name = name or op.name

    def start(self, X0, info):
        super().start(X0, info)
        self.op.reset()
        self.steps_prev = None
        self.op_calls = 0

    def _A(self, a, j, d, X, Y, R, k):
        if float(nrm(d)) == 0.0:
            return torch.zeros_like(d)
        obs = {"x": X[j], "y": Y[j], "r": R[j], "k": k, "i": a + j, "W": X.shape[0] - 1, "j": j,
               "prev_step": None if self.steps_prev is None else self.steps_prev[j]}
        self.op_calls += 1
        Ad = self.op.apply(a + j, d, obs)
        return Ad if torch.isfinite(Ad).all() else torch.zeros_like(d)

    def update(self, X, Y, info):
        a, W, k = info["a"], X.shape[0] - 1, info["k"]
        if self.prevX is not None:
            for j in range(W):
                self.op.observe(a + j, X[j] - self.prevX[j], Y[j] - self.prevY[j])
        R = Y - X[1:]
        Dl = []
        if self.q is None:
            d = torch.zeros_like(X[0])
            for j in range(W):
                if j == 0 or (self.block and j % self.block == 0):
                    Ad = torch.zeros_like(d)
                else:
                    Ad = self._A(a, j, d, X, Y, R, k)
                d = R[j] + self.lam * Ad
                Dl.append(d)
        else:
            for j in range(W):
                s = max(0, j + 1 - self.q)
                e = torch.zeros_like(X[0])
                for l in range(s, j + 1):
                    Ae = torch.zeros_like(e) if l == s else self._A(a, l, e, X, Y, R, k)
                    e = R[l] + self.lam * Ae
                Dl.append(e)
        self.prevX, self.prevY = X.clone(), Y.clone()
        self.steps_prev = Y - X[:-1]
        Xn = X.clone()
        Xn[1:] = X[1:] + torch.stack(Dl)
        return Xn


class ProbeNewton(Method):
    """parallel-probe Newton (late-depth Jacobian approximation): the probe direction v_j for lane j is the
    PREVIOUS round's applied correction at that lane (known before the round), so J(x_j) v_j by finite differences
    can be evaluated in the same grouped call as F(x_j) (extra lane evaluations, no extra sequential round).
    A_j(d) = B(d) + (J v_hat - B(v_hat)) (v_hat . d)  (rank-1 Jacobian correction of a base op B along v_hat),
    applied on absolute depths >= late (and only when ||d|| <= gate ||x||, observable). fd: 'c' central (2 lanes),
    'f' forward (1 lane, reuses F(x_j)). extra_calls counts probe lane evaluations."""
    kind = "parallel_probe"

    def __init__(self, base=None, late=0, rel=1e-3, fd="c", gate=None, name=None):
        self.base = base or ZeroOp()
        self.late, self.rel, self.fd, self.gate = late, rel, fd, gate
        self.name = name or f"pnewton_l{late}_{fd}"

    def start(self, X0, info):
        super().start(X0, info)
        self.prevD = None
        self.extra_calls = 0
        self.extra_lanes_per_round = []

    def update(self, X, Y, info):
        F, a, W = info["F"], info["a"], X.shape[0] - 1
        R = Y - X[1:]
        Jv = {}
        lanes = 0
        if self.prevD is not None:  # probes at the inputs of THIS round (X), directions from the previous round
            for j in range(1, W):
                v = self.prevD[j]
                nv = float(nrm(v))
                if a + j < self.late or nv == 0.0:
                    continue
                vh = v / nv
                hs = self.rel * float(nrm(X[j]))
                if self.fd == "c":
                    Z = F(a + j, torch.stack([X[j] + hs * vh, X[j] - hs * vh]))
                    Jv[j] = ((Z[0] - Z[1]) / (2 * hs), vh)
                    lanes += 2
                else:
                    Z = F(a + j, (X[j] + hs * vh)[None])
                    Jv[j] = ((Z[0] - Y[j]) / hs, vh)
                    lanes += 1
        self.extra_calls += lanes
        self.extra_lanes_per_round.append(lanes)
        d = torch.zeros_like(X[0])
        Dl = []
        for j in range(W):
            nd = float(nrm(d))
            if j == 0 or nd == 0.0:
                Ad = torch.zeros_like(d)
            else:
                obs = {"x": X[j], "y": Y[j], "r": R[j], "k": info["k"], "i": a + j, "W": W, "j": j, "prev_step": None}
                Ad = self.base.apply(a + j, d, obs)
                if j in Jv and (self.gate is None or nd <= self.gate * float(nrm(X[j]))):
                    jv, vh = Jv[j]
                    Ad = Ad + (jv - self.base.apply(a + j, vh, obs)) * float(vh @ d)
                if not torch.isfinite(Ad).all():
                    Ad = torch.zeros_like(d)
            d = R[j] + Ad
            Dl.append(d)
        Xn = X.clone()
        Xn[1:] = X[1:] + torch.stack(Dl)
        self.prevD = torch.cat([torch.zeros_like(X[:1]), Xn[1:] - X[1:]])
        return Xn


# ---------------------------------------------------------------------------------------------------- registry
def op_from_spec(spec):
    kw = dict(spec["kwargs"])
    for key in ("experts",):
        if key in kw:
            kw[key] = [op_from_spec(e) for e in kw[key]]
    for key in ("base", "fallback", "inner", "lin"):
        if key in kw and isinstance(kw[key], dict) and "cls" in kw[key]:
            kw[key] = op_from_spec(kw[key])
    cls = globals().get(spec["cls"]) or getattr(C, spec["cls"])
    return cls(**kw)


def _prof_op(name, profile):
    keys = sorted((profile or {}).get("ops", {}), key=len, reverse=True)
    for k in keys:
        if name == k:
            return op_from_spec(profile["ops"][k])
    raise KeyError(f"profile op '{name}' not found")


def make_method(name, profile=None):
    """v3 grammar (falls back to corrop.make_method for every v2 name):
      v3:<op>[~q<q>][~b<block>][~l<lam>][~x<scale>][~d<lo>-<hi>][~ret]
            <op> = profile op name | jac0 (A=0) | pic1 (A=I) | s<alpha>
            ~ret wraps the op in RetractOp; ~x scales A; ~d restricts A to absolute depths [lo,hi);
            ~q rolling truncation, ~b periodic block reset, ~l propagation damping (d = r + lam A d)
      pnewton[_l<late>][_f|_c][_g<gate>][_base=<op>]   parallel-probe Newton (extra lanes, same rounds)
      ret_s<alpha>   = v3:s<alpha>~ret (training-free retraction of a scalar transmission)"""
    orig = name
    if name.startswith("ret_s"):
        name = f"v3:s{name[5:]}~ret"
    if name.startswith("v3:"):
        body, *mods = name[3:].split("~")
        if body == "jac0":
            op = ZeroOp()
        elif body == "pic1":
            op = ScalarOp(1.0, name="I")
        elif re.fullmatch(r"s-?[\d.]+", body):
            op = ScalarOp(float(body[1:]), name=body)
        else:
            op = _prof_op(body, profile)
        q = block = None
        lam = 1.0
        for md in mods:
            if md == "ret":
                op = RetractOp(op)
            elif md.startswith("x"):
                op = ScaledOp(op, float(md[1:]))
            elif md.startswith("d"):
                lo, hi = md[1:].split("-")
                op = DepthMaskOp(op, int(lo), int(hi) if hi else 10 ** 9)
            elif md.startswith("q"):
                q = int(md[1:])
            elif md.startswith("b"):
                block = int(md[1:])
            elif md.startswith("l"):
                lam = float(md[1:])
            else:
                raise ValueError(f"bad modifier {md} in {name}")
        return AFormV3(op, q=q, lam=lam, block=block, name=orig)
    if name.startswith("pnewton"):
        base = None
        if "_base=" in name:
            name0, bname = name.split("_base=", 1)
            base = _prof_op(bname, profile)
        else:
            name0 = name
        parts = name0.split("_")[1:]
        late = next((int(p[1:]) for p in parts if re.fullmatch(r"l\d+", p)), 0)
        gate = next((float(p[1:]) for p in parts if re.fullmatch(r"g[\d.]+", p)), None)
        fd = "f" if "f" in parts else "c"
        return ProbeNewton(base=base, late=late, fd=fd, gate=gate, name=name)
    return C.make_method(name, profile)


# ---------------------------------------------------------------------------------------------------- schedules
def parse_sched(body, D):
    """'W:K:S/W:K:S/...[+]' (S optional -> S=W; trailing '+' repeats the last segment until depth D is committed;
    W is clipped to the remaining depth, S to W). '@i,j,k' = selected-depth sequential path (pruned control)."""
    if body.startswith("@"):
        return {"path": [int(t) for t in body[1:].split(",") if t]}
    tol = None
    if "~t" in body:  # online adaptive stopping: K per segment is a cap; stop after the first round whose observable
        body, t_ = body.split("~t", 1)  # max relative lane residual ||F(x_j) - x_{j+1}|| / ||x_{j+1}|| <= tol
        tol = float(t_)
    rep = body.endswith("+")
    segs = []
    for tok in body.rstrip("+").split("/"):
        p = [int(t) for t in tok.split(":")]
        W, K = p[0], p[1]
        S = p[2] if len(p) > 2 else W
        assert W >= 1 and K >= 1 and 1 <= S <= W, f"bad segment {tok}"
        segs.append((W, K, S))
    return {"segs": segs, "repeat": rep, "tol": tol}


def expand_sched(sp, D):
    """concrete (a, W, K, S) list covering depth D"""
    out, a, n = [], 0, 0
    segs = sp["segs"]
    while a < D:
        if n < len(segs):
            W, K, S = segs[n]
        elif sp["repeat"]:
            W, K, S = segs[-1]
        else:
            raise ValueError(f"schedule does not cover depth {D}: {segs}")
        W = min(W, D - a)
        S = min(S, W)
        out.append((a, W, K, S))
        a += S
        n += 1
    return out


def pruned_path(sp, D):
    """endpoint-only dependency path of a PURE JACOBI schedule with constant init, no warm start and S = W per segment:
    after K rounds the segment endpoint is F_{a+W-1} o ... o F_{a+W-m}(anchor), m = min(K, W). Returns the depth list
    (None if the schedule has overlap S<W, where the retained tail makes the dependency graph different)."""
    path = []
    for a, W, K, S in expand_sched(sp, D):
        if S != W:
            return None
        m = min(K, W)
        path += list(range(a + W - m, a + W))
    return path


def run_schedule(F, h0, D, sp, names, factory, warm=True, record=None):
    """actual repeated sliding commit with inherited approximate anchors. For each segment (a, W, K, S): K rounds on
    lanes a..a+W from the committed anchor x_a (fixed), commit the first S states, pass x_{a+S} as the next anchor and
    (warm=True) retain the uncommitted guesses x_{a+S+1..a+W} as the warm start of the next window (new lanes start
    from the anchor = constant predictor). Online methods restart per window (fresh objects). Returns per name:
    final state, rounds, evals (lane evaluations incl. extra probe lanes), per-segment committed states."""
    anchor = {n: h0 for n in names}
    tail = {n: {} for n in names}  # absolute depth -> retained guess
    st = {n: {"rounds": 0, "evals": 0.0, "extra": 0, "commits": [], "seg": []} for n in names}
    for (a, W, K, S) in expand_sched(sp, D):
        meths = [factory(n) for n in names]
        inits = {}
        for n in names:
            X0 = anchor[n][None].repeat(W + 1, 1)
            if warm:
                for jj in range(1, W + 1):
                    if a + jj in tail[n]:
                        X0[jj] = tail[n][a + jj]
            inits[n] = X0
        tol = sp.get("tol")
        res = {}

        def rec(name, k, X, Y, Xn):  # observable residual of round k (available right after its F calls)
            res.setdefault(name, []).append(float(((Y - X[1:]).norm(dim=-1) / X[1:].norm(dim=-1).clamp_min(1e-30)).max()))
            if record is not None:
                record(name, k, X, Y, Xn)
        traj = solve_window_v3(F, anchor, W, meths, K, a=a, init=inits, record=rec)
        for m in meths:
            n = m.name
            kk = K
            if tol is not None:
                kk = next((q + 1 for q, v in enumerate(res.get(n, [])) if v <= tol), K)
            X = traj[n][kk]
            ex = getattr(m, "extra_calls", 0) * kk / K
            st[n]["rounds"] += kk
            st[n]["evals"] += kk * W + ex
            st[n]["extra"] += ex
            st[n]["seg"].append((a, W, kk, S))
            for jj in range(1, S + 1):
                st[n]["commits"].append((a + jj, X[jj]))
            anchor[n] = X[S]
            tail[n] = {a + jj: X[jj] for jj in range(S + 1, W + 1)}
    for n in names:
        st[n]["final"] = anchor[n]
    return st


def solve_window_v3(F, x_anchor, W, methods, K, a=0, init=None, record=None):
    """corrop.solve_window with per-method init dicts (same batching: one F call per depth per round)."""
    return C.solve_window(F, x_anchor, W, methods, K, a=a, init=init, record=record)


def run_path(F, h0, path):
    x = h0
    for i in path:
        x = F(i, x[None])[0]
    return x
