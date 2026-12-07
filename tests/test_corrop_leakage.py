"""CPU leakage tests for corrop-v2 deployable correction methods (no model, no GPU).

Checks that every deployable method / operator only sees round-local observables of the current iterate:
  1. Op.apply receives obs keys within {x, y, r, k, i, W, j, prev_step} (no reference state, true correction, goal
     factors, reference margin or KL) and Method.update receives info keys within {a, W, k, F} (F = backbone map; extra calls counted).
  2. Iterates depend only on (F, anchor, previous iterates): two runs whose hidden "reference" differs (it is never
     passed) give bit-identical iterates, and permuting the order in which methods are batched changes nothing.
  3. The sequential FD-Newton diagnostic is labelled kind='sequential_diag' (never counted as a parallel method), and
     the frozen C6 shortlist (configs/corrop_shortlist.json) contains no oracle/goal method (FD-Newton only as the
     labelled sequential diagnostic reference).

python tests/test_corrop_leakage.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.corrop import (AForm, GeomOp, BinnedOp, ScalarOp, Op, solve_window, make_method)  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
torch.set_default_dtype(torch.float64)
H, W, K = 6, 5, 4
g = torch.Generator().manual_seed(1)
Ms = [torch.randn(H, H, generator=g) * 0.5 for _ in range(W)]
bs = [torch.randn(H, generator=g) for _ in range(W)]
OBS_OK = {"x", "y", "r", "k", "i", "W", "j", "prev_step"}
INFO_OK = {"a", "W", "k", "F"}  # F = the backbone map itself (extra calls are counted as extra_calls), not reference data
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def F(i, X):
    return torch.tanh(X @ Ms[i].T + bs[i]) + 0.3 * X


class SpyOp(Op):
    name = "spy"

    def __init__(self, inner):
        self.inner, self.keys = inner, set()

    def apply(self, i, d, obs):
        self.keys |= set(obs)
        return self.inner.apply(i, d, obs)

    def observe(self, i, s, z):
        self.inner.observe(i, s, z)

    def reset(self):
        self.inner.reset()


# 1. obs / info keys
geom = GeomOp(alpha=torch.full((W + 1,), 0.3), gamma=torch.full((W + 1, 3), -0.5))
spies = [SpyOp(geom), SpyOp(ScalarOp(0.5)),
         SpyOp(BinnedOp(edges=[[-3.0]] * (W + 1), experts=[ScalarOp(0.2), geom], name="b2"))]
methods = [AForm(s, name=f"spy{n}") for n, s in enumerate(spies)]
infos = []
for nm in ["jac", "aa2", "taa2", "bro_msec_I_m4", "bro_msec_0_m4", "subsec_I_m4", "s0.5", "osc_0_m4", "lm_0_mu0.1"]:
    m = make_method(nm)
    orig = m.update

    def wrapped(X, Y, info, _o=orig):
        infos.append(set(info))
        return _o(X, Y, info)
    m.update = wrapped
    methods.append(m)
x0 = torch.randn(H, generator=g)
solve_window(F, x0, W, methods, K)
for s in spies:
    check(s.keys <= OBS_OK and s.keys, f"op obs keys {sorted(s.keys)} within allowed set")
allk = set().union(*infos)
check(allk <= INFO_OK, f"method info keys {sorted(allk)} within {sorted(INFO_OK)}")

# 2. no hidden reference influence; batching order invariance
names = ["jac", "aa2", "bro_msec_I_m4", "subsec_I_m4"]
r1 = solve_window(F, x0, W, [make_method(n) for n in names], K)
_ = torch.randn(K + 1, W + 1, H, generator=g)  # a different "reference" exists in memory but is never passed
r2 = solve_window(F, x0, W, [make_method(n) for n in names], K)
r3 = solve_window(F, x0, W, [make_method(n) for n in reversed(names)], K)
for n in names:
    same = all(torch.equal(a, b) for a, b in zip(r1[n], r2[n]))
    perm = all(torch.allclose(a, b, atol=1e-12) for a, b in zip(r1[n], r3[n]))
    check(same and perm, f"{n}: iterates reproducible and independent of batching order")

# 3. diagnostics labelled; frozen shortlist has no diagnostic/oracle method
nf = make_method("newton_fd_g0.3")
check(getattr(nf, "kind", "") == "sequential_diag", "newton_fd is labelled sequential_diag")
SL = json.load(open(f"{ROOT}/configs/corrop_shortlist.json"))
bad = []
for model, cfg in SL.items():
    if not isinstance(cfg, dict):
        continue
    for key in ("window_methods", "stride_methods"):
        for nm in cfg.get(key) or []:
            if "oracle" in nm or "goal" in nm:
                bad.append((model, key, nm))
            elif nm.startswith("newton") and getattr(make_method(nm), "kind", "") != "sequential_diag":
                bad.append((model, key, nm))
check(not bad, f"shortlist: no oracle/goal entries, newton only as labelled sequential diagnostic {bad}")

print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
