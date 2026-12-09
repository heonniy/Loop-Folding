"""policy-v1 (Category 2, POLAR working name): step-wise sliding-window runner with ONLINE action policies
(adaptive K = rounds per window, adaptive S = committed stride, fixed or per-window W), causal observable features,
and small helpers for reference-text perplexity.

State/action semantics (docs/POLICY_V1_PPL_RECOVERY_STRIDE_H200.md section 4.1):
  * window at absolute anchor a with committed x_a, W lanes (clipped to the remaining depth D - a);
  * one ROUND = W lane evaluations Y_j = F_{a+j}(X_j) (j = 0..W-1) followed by the frozen method's update X -> X';
  * after each round the policy sees ONLY observables of that round: pre-update residual r_j = |Y_{j-1} - X_j| / |X_j|
    (the residual of the iterate that was just evaluated, NOT of the new iterate) and applied update
    d_j = |X'_j - X_j| / |X'_j| for lanes j = 1..W, plus a, W, k, D and earlier rounds' summaries;
  * the policy either continues (K+1) or commits S in 1..W: lanes 1..S are committed, x_{a+S} is the next anchor,
    uncommitted lanes S+1..W may seed the next window (warm) or are discarded (cold);
  * a hard cap kmax per window forces a commit (policy fallback stride), so every window advances >= 1 depth;
  * nothing is evaluated that the runner does not charge (rounds, lane evaluations; probe methods' extra calls).
No target token, native state, native logits, future state or oracle label is ever passed to a policy.

The static policy reproduces corrop_v4.run_schedule_off exactly (unit test), so fixed schedules and adaptive policies
share one implementation (identical F calls, KV writes and cost accounting).
"""
from __future__ import annotations

import math

import torch

from loopfold import corrop_v3 as V

EPS = 1e-30


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(EPS))


# ------------------------------------------------------------------------------------------------------- policies
class Policy:
    """base: fixed window W, fixed K, fixed S (= static uniform schedule)."""
    name = "policy"
    warm = True

    def reset(self, lo, hi):
        pass

    def window(self, a, rem):
        raise NotImplementedError

    def decide(self, f):
        """-> 0 (continue) or S >= 1 (commit S lanes). f = feature dict of the round just finished."""
        raise NotImplementedError

    def kmax(self, a, W):
        return W

    def fallback(self, f):
        return f["W"]


class Static(Policy):
    """fixed schedule in corrop_v3 grammar 'W:K:S/...[+]' over the approximate range lo..hi-1"""

    def __init__(self, body, warm=True, name=None):
        body, _, ml = body.partition("@ml=")
        self.ml = _parse_ml(ml)
        self.body, self.sp, self.warm = body, V.parse_sched(body, 10 ** 6), warm
        self.name = name or f"static:{body}"
        self.segs, self.n = None, 0

    def reset(self, lo, hi):
        self.segs, self.n = V.expand_sched(self.sp, hi - lo), 0

    def window(self, a, rem):
        _, W, K, S = self.segs[self.n]
        self._cur = (W, K, S)
        self.n += 1
        return W

    def kmax(self, a, W):
        return self._cur[1]

    def decide(self, f):
        return self._cur[2] if f["k"] >= self._cur[1] else 0

    def fallback(self, f):
        return self._cur[2]

    def method(self, a, default):
        return _ml_method(self.ml, a, default)


def _parse_kv(spec):
    out = {}
    for part in spec.split(","):
        if part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


class Tol(Policy):
    """tolerance policies T1-T5 (one family, different observables / scalings):
      v    : 'r' pre-update residual (T2), 'd' applied update (T1, ParaDiGMS-style), 'rd' = max of both
      agg  : 'max'    -> commit S=sfix (default W) when max_j v_j <= tau_j (window-level stopping = adaptive K)
             'prefix' -> S* = leading lanes with v_j <= tau_j; commit S* when S* >= smin (adaptive S, slide)
             'bnd'    -> boundary-only: largest S with v_S <= tau_S (no prefix requirement; risk-of-boundary rule)
      ext  : 1 -> T3 convergence-aware: v_eff = v * min(1, rho), rho = max_v(k) / max_v(k-1) (k >= 2), i.e. the
             one-step extrapolated next residual; k = 1 uses v (no ratio available -> 'k1' governs)
      k1   : with ext=1, 0 -> never commit at k=1 by tolerance (requires a ratio), 1 -> allow (default 1)
      tau  : base threshold; dep: per-absolute-depth multiplier g[i] (len >= D+1) -> tau_i = tau * g[i] (T4/T5;
             lane j of a window at anchor a has absolute depth a + j)
      W, kmin, kmax, smin, sfix, fb ('W' | 'k' | int), warm (1/0), Wlist (per-window W sequence, last repeats)."""

    def __init__(self, spec, dep=None, name=None):
        p = _parse_kv(spec)
        self.spec = spec
        self.v = p.get("v", "d")
        self.agg = p.get("agg", "prefix")
        self.tau = float(p.get("tau", "1e-2"))
        self.W = int(p.get("W", "8"))
        self.Wlist = [int(x) for x in p["Wl"].split("/")] if "Wl" in p else None
        self.kmin = int(p.get("kmin", "1"))
        self._kmax = int(p.get("kmax", "4"))
        self.smin = int(p.get("smin", "1"))
        self.sfix = int(p["sfix"]) if "sfix" in p else None
        self.fb = p.get("fb", "W")
        self.ext = int(p.get("ext", "0"))
        self.k1 = int(p.get("k1", "1"))
        self.warm = bool(int(p.get("warm", "1")))
        self.Wa = [int(x) for x in p["Wa"].split("/")] if "Wa" in p else None  # online W: [Wmin, Wmax]
        self.ml = _parse_ml(p.get("ml"))
        self.dep = dep
        self.name = name or f"tol:{spec}"
        self.nwin, self.last_S = 0, None

    def reset(self, lo, hi):
        self.nwin, self.last_S = 0, None

    def window(self, a, rem):
        if self.Wa and self.last_S is not None:  # grow after a full-window commit, shrink to 2x an accepted short S
            W = min(self.Wa[1], max(self.Wa[0], 2 * self.last_S))
        else:
            W = self.Wlist[min(self.nwin, len(self.Wlist) - 1)] if self.Wlist else self.W
        self.nwin += 1
        return W

    def committed(self, S):
        self.last_S = S

    def method(self, a, default):
        return _ml_method(self.ml, a, default)

    def kmax(self, a, W):
        return min(self._kmax, max(W, 1)) if self._kmax > 0 else W

    def _vals(self, f):
        if self.v == "r":
            v = list(f["r"])
        elif self.v == "d":
            v = list(f["d"])
        else:
            v = [max(x, y) for x, y in zip(f["r"], f["d"])]
        if self.ext:
            if f["k"] >= 2 and f["hist"]:
                prev = f["hist"][-1]["vmax_" + self.v]
                cur = max(v)
                rho = min(1.0, cur / max(prev, EPS))
                v = [x * rho for x in v]
            elif not self.k1:
                return None
        return v

    def _tau(self, a, j):
        g = 1.0 if self.dep is None else float(self.dep[min(a + j, len(self.dep) - 1)])
        return self.tau * g

    def decide(self, f):
        if f["k"] < self.kmin:
            return 0
        v = self._vals(f)
        if v is None:
            return 0
        a, W = f["a"], f["W"]
        ok = [v[j - 1] <= self._tau(a, j) for j in range(1, W + 1)]
        if self.agg == "max":
            return (self.sfix or W) if all(ok) else 0
        if self.agg == "prefix":
            s = 0
            while s < W and ok[s]:
                s += 1
            return min(s, W) if s >= min(self.smin, W) else 0
        if self.agg == "bnd":
            s = max([j for j in range(1, W + 1) if ok[j - 1]], default=0)
            return s if s >= min(self.smin, W) else 0
        raise ValueError(self.agg)

    def fallback(self, f):
        if self.fb == "W":
            return f["W"]
        if self.fb == "k":
            return max(1, min(f["k"], f["W"]))
        return max(1, min(int(self.fb), f["W"]))


def _parse_ml(spec):
    """'16:jac/32:bro_msec_0_m4' -> [(16, 'jac'), (32, 'bro_msec_0_m4')]: method for windows whose anchor < depth"""
    if not spec:
        return None
    out = []
    for part in spec.split("/"):
        d, m = part.split(":", 1)
        out.append((int(d), m.replace("^", ":")))
    return out


def _ml_method(ml, a, default):
    if not ml:
        return default
    for d, m in ml:
        if a < d:
            return m
    return ml[-1][1]


RISK_FEATS = ("one", "lv_bnd", "lv_pre", "lv_max", "dep", "rem", "k", "lW", "lg")


def risk_features(f, S, v="d", gain=None):
    """causal features of the action 'commit S' after the round described by f (no target/native information)."""
    vals = f["d"] if v == "d" else f["r"]
    W, a, D = f["W"], f["a"], f["D"]
    lv = [math.log10(max(x, 1e-12)) for x in vals]
    g = 0.0 if gain is None else math.log10(max(float(gain[min(a + S, len(gain) - 1)]), 1e-12))
    return {"one": 1.0, "lv_bnd": lv[S - 1], "lv_pre": max(lv[:S]), "lv_max": max(lv), "dep": (a + S) / D,
            "rem": (D - a - S) / D, "k": float(f["k"]), "lW": math.log2(W), "lg": g}


class Risk(Policy):
    """T5/T6/T7 risk policies: predicted log10 damage of 'commit S' = sum_c coef[c] * feature_c (fitted OFFLINE on
    dev labels; features are causal observables, risk_features). Rule 'largest': commit the largest S with predicted
    risk <= log10(tau) if S >= smin, else continue; rule 'cost': among safe S choose the one minimising the expected
    sequential rounds per committed depth: commit the largest safe S now iff k/S <= (k+1)/S_next, S_next = largest
    safe S predicted after one more round from the observed contraction of the update norm (cost-aware T7, rho0
    before two rounds exist). kmax cap + fallback as Tol."""

    def __init__(self, spec, coef, gain=None, name=None):
        p = _parse_kv(spec)
        self.spec, self.coef, self.gain = spec, dict(coef), gain
        self.tau = float(p.get("tau", "1e-3"))
        self.W = int(p.get("W", "8"))
        self.Wlist = [int(x) for x in p["Wl"].split("/")] if "Wl" in p else None
        self._kmax = int(p.get("kmax", "4"))
        self.kmin = int(p.get("kmin", "1"))
        self.smin = int(p.get("smin", "1"))
        self.v = p.get("v", "d")
        self.rule = p.get("rule", "largest")
        self.fb = p.get("fb", "W")
        self.rho0 = float(p.get("rho0", "0.3"))
        self.warm = bool(int(p.get("warm", "1")))
        self.ml = _parse_ml(p.get("ml"))
        self.name = name or f"risk:{spec}"
        self.nwin = 0

    def method(self, a, default):
        return _ml_method(self.ml, a, default)

    def reset(self, lo, hi):
        self.nwin = 0

    def window(self, a, rem):
        W = self.Wlist[min(self.nwin, len(self.Wlist) - 1)] if self.Wlist else self.W
        self.nwin += 1
        return W

    def kmax(self, a, W):
        return min(self._kmax, W)

    def predict(self, f, S):
        x = risk_features(f, S, self.v, self.gain)
        return sum(self.coef.get(c, 0.0) * x[c] for c in RISK_FEATS)

    def _safe(self, f):
        lt = math.log10(self.tau)
        safe = [S for S in range(1, f["W"] + 1) if self.predict(f, S) <= lt]
        return [S for S in safe if S >= min(self.smin, f["W"])]

    def decide(self, f):
        if f["k"] < self.kmin:
            return 0
        safe = self._safe(f)
        if not safe:
            return 0
        if self.rule == "largest":
            return max(safe)
        # rule 'cost' (T7): commit now iff rounds per committed depth now (k/S) is not worse than after one more round,
        # where the next-round state is predicted causally by the observed per-round contraction rho of the update
        # norm (last two rounds; rho0 before the second round) and the same fitted risk model.
        S_now, k = max(safe), f["k"]
        h = f.get("hist") or []
        key = "vmax_" + ("d" if self.v == "d" else "r")
        cur = f.get(key, max(f["d"] if self.v == "d" else f["r"]))
        rho = self.rho0
        if h and h[-1].get(key):
            rho = min(1.0, max(1e-3, cur / max(h[-1][key], 1e-30)))
        f2 = dict(f, k=k + 1, d=[x * rho for x in f["d"]], r=[x * rho for x in f["r"]])
        nxt = self._safe(f2)
        if k + 1 > self._kmax or not nxt:
            return S_now
        return S_now if k / S_now <= (k + 1) / max(nxt) else 0

    def fallback(self, f):
        if self.fb == "W":
            return f["W"]
        return max(1, min(f["k"], f["W"]))


def make_policy(spec, dep=None, coef=None, gain=None):
    """'static:<sched>' | 'staticc:<sched>' (cold) | 'tol:<k=v,...>' | 'risk:<k=v,...>' (coef required)"""
    if spec.startswith("static:"):
        return Static(spec[7:], warm=True, name=spec)
    if spec.startswith("staticc:"):
        return Static(spec[8:], warm=False, name=spec)
    if spec.startswith("tol:"):
        return Tol(spec[4:], dep=dep, name=spec)
    if spec.startswith("risk:"):
        assert coef is not None, "risk policy needs fitted coefficients"
        return Risk(spec[5:], coef, gain=gain, name=spec)
    raise ValueError(spec)


# --------------------------------------------------------------------------------------------------------- runner
def round_features(X, Y, Xn, a, W, k, D, hist):
    r = ((Y - X[1:]).norm(dim=-1) / X[1:].norm(dim=-1).clamp_min(EPS)).tolist()
    d = ((Xn[1:] - X[1:]).norm(dim=-1) / Xn[1:].norm(dim=-1).clamp_min(EPS)).tolist()
    return {"a": a, "W": W, "k": k, "D": D, "r": r, "d": d, "hist": list(hist),
            "vmax_r": max(r), "vmax_d": max(d), "vmax_rd": max(max(r), max(d))}


def run_policy(F, h0, lo, hi, D, policy, method, factory, record=None, trace=True):
    """adaptive sliding-window solve of depths lo..hi-1 starting from committed state h0 at depth lo.
    F(i, X[R,H]) -> [R,H]. Returns dict(final, rounds, evals, extra, commits [(depth, state)], segs [(a,W,K,S)],
    trace [per-window dict], errors). record(a, W, k, X, Y, Xn, f) sees every round (offline diagnostics only)."""
    policy.reset(lo, hi)
    anchor, a, tail = h0, lo, {}
    rounds, ev, extra = 0, 0.0, 0.0
    commits, segs, tr, errs = [], [], [], []
    while a < hi:
        W = max(1, min(policy.window(a, hi - a), hi - a))
        mname = policy.method(a, method) if hasattr(policy, "method") else method
        m = factory(mname)
        X = anchor[None].repeat(W + 1, 1)
        if policy.warm:
            for jj in range(1, W + 1):
                if a + jj in tail:
                    X[jj] = tail[a + jj]
        X[0] = anchor
        m.start(X, {"a": a, "W": W})
        m.errors = []
        kcap = max(1, policy.kmax(a, W))
        hist, k, S = [], 0, 0
        while True:
            Y = torch.stack([F(a + j, X[j][None])[0] for j in range(W)])
            k += 1
            try:
                Xn = m.update(X, Y, {"a": a, "k": k, "F": F})
                if not torch.isfinite(Xn).all():
                    raise FloatingPointError("non-finite iterate")
            except Exception as e:  # noqa: BLE001  recorded Jacobi fallback (never silent)
                errs.append(f"a{a}k{k}:{type(e).__name__}")
                Xn = X.clone()
                Xn[1:] = Y
            f = round_features(X, Y, Xn, a, W, k, D, hist)
            if record is not None:
                record(a, W, k, X, Y, Xn, f)
            X = Xn
            S = policy.decide(f)
            forced = False
            if not S and k >= kcap:
                S, forced = policy.fallback(f), True
            hist.append({"k": k, "vmax_r": f["vmax_r"], "vmax_d": f["vmax_d"], "vmax_rd": f["vmax_rd"]})
            if S:
                break
        S = max(1, min(int(S), W))
        if hasattr(policy, "committed"):
            policy.committed(S)
        ex = getattr(m, "extra_calls", 0)
        rounds += k
        ev += k * W + ex
        extra += ex
        segs.append((a, W, k, S))
        if trace:
            tr.append({"a": a, "W": W, "K": k, "S": S, "forced": forced, "m": mname, "vmax_d": hist[-1]["vmax_d"],
                       "vmax_r": hist[-1]["vmax_r"]})
        for jj in range(1, S + 1):
            commits.append((a + jj, X[jj]))
        anchor = X[S]
        tail = {a + jj: X[jj] for jj in range(S + 1, W + 1)}
        a += S
    return {"final": anchor, "rounds": rounds, "evals": ev, "extra": extra, "commits": commits, "segs": segs,
            "trace": tr, "errors": errs}


def run_static_batch(F, H0, lo, D, policy, method, factory):
    """lock-step execution of a STATIC (data-independent) policy from n start states H0 [n,H] committed at depth lo:
    the K/S/W actions do not depend on the iterates, so all n candidates share every window and each lane evaluation
    is one batched F(i, [n,H]) call; method objects stay per candidate (their state is per trajectory). Identical
    to n separate run_policy calls up to batched-kernel rounding (tested). Returns (final [n,H], rounds)."""
    assert isinstance(policy, Static), "lock-step batching is only exact for static policies"
    n = H0.shape[0]
    policy.reset(lo, D)
    anchor, a, tail, rounds = H0, lo, None, 0
    while a < D:
        W = max(1, min(policy.window(a, D - a), D - a))
        mname = policy.method(a, method)
        ms = [factory(mname) for _ in range(n)]
        X = anchor[None].repeat(W + 1, 1, 1)  # [W+1,n,H]
        if policy.warm and tail is not None:
            for jj, v in tail.items():
                if jj <= W:
                    X[jj] = v
        X[0] = anchor
        for c, m in enumerate(ms):
            m.start(X[:, c], {"a": a, "W": W})
            m.errors = []
        kcap, k = max(1, policy.kmax(a, W)), 0
        while True:
            Y = torch.stack([F(a + j, X[j]) for j in range(W)])  # [W,n,H]
            k += 1
            Xn = torch.empty_like(X)
            for c, m in enumerate(ms):
                try:
                    xc = m.update(X[:, c], Y[:, c], {"a": a, "k": k, "F": F})
                    if not torch.isfinite(xc).all():
                        raise FloatingPointError
                except Exception:  # noqa: BLE001
                    xc = X[:, c].clone()
                    xc[1:] = Y[:, c]
                Xn[:, c] = xc
            X = Xn
            S = policy.decide({"k": k})
            if not S and k >= kcap:
                S = policy.fallback({"k": k})
            if S:
                break
        S = max(1, min(int(S), W))
        rounds += k
        anchor = X[S]
        tail = {jj - S: X[jj] for jj in range(S + 1, W + 1)}
        a += S
    return anchor, rounds


def run_policy_body(F, h0, D, policy, method, factory, first=False, tail=0, record=None):
    """item body around run_policy: optional protected first loop (W1,K1 call on depth 0, Ouro) and protected
    sequential tail of `tail` depths (W1,K1 calls). Returns run_body-compatible dict (final/readout/rounds/evals)."""
    x = h0
    rounds = ev = 0
    lo, hi = (1 if first else 0), D - tail
    if first:
        x = F(0, x[None])[0]
        rounds, ev = 1, 1
    st = run_policy(F, x, lo, hi, D, policy, method, factory, record=record)
    x = st["final"]
    rounds += st["rounds"]
    ev += st["evals"]
    for i in range(hi, D):
        x = F(i, x[None])[0]
        rounds += 1
        ev += 1
    st.update({"final": x, "readout": x, "rounds": rounds, "evals": ev})
    return st


# ------------------------------------------------------------------------------------------------- PPL helpers
def nll_from_logits(logits, target):
    """FP32 log-softmax NLL of one target id (no clipping)."""
    lp = torch.log_softmax(logits.float(), -1)
    return float(-lp[target])


def ppl_summary(nlls_by_doc):
    """token-micro NLL / PPL and doc-macro mean NLL. nlls_by_doc: {doc: [nll,...]} (identical masks across arms)."""
    tot = sum(sum(v) for v in nlls_by_doc.values())
    n = sum(len(v) for v in nlls_by_doc.values())
    macro = [sum(v) / len(v) for v in nlls_by_doc.values() if v]
    mu = tot / max(n, 1)
    return {"nll": mu, "ppl": math.exp(mu), "n_tok": n, "n_doc": len(macro),
            "nll_doc_macro": sum(macro) / max(len(macro), 1)}
