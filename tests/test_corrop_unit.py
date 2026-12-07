"""CPU unit tests for src/loopfold/corrop.py on synthetic recurrences (no model, no GPU).

python tests/test_corrop_unit.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.corrop import (AForm, Anderson, BroydenOp, CoarseOp, GeomOp, LagKernel, LowRankOp, RadTanOp,  # noqa: E402
                             ScalarOp, SubspaceSecantOp, ZeroOp, MagScalarOp, BinnedOp, DiagOp, exact_traj,
                             obs_basis, solve_window, make_method, NewtonFD)

torch.set_default_dtype(torch.float64)
H, W = 6, 5
g = torch.Generator().manual_seed(0)
Ms = [torch.randn(H, H, generator=g) * 0.5 for _ in range(W)]
bs = [torch.randn(H, generator=g) for _ in range(W)]
ROT = torch.tensor([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])


def F_aff(i, X):
    return X @ Ms[i].T + bs[i]


def F_nl(i, X):  # saturating, nonnormal, depth-dependent
    return torch.tanh(X @ Ms[i].T + bs[i]) + 0.3 * X


def F_rot(i, X):  # 2x2 equal-norm rotation + saturation (noncommuting across depths)
    R = torch.linalg.matrix_power(ROT, i + 1)
    return torch.tanh(X @ R.T) * 2.0


def err(X, T):
    return float((X - T).norm())


PASS = []


def check(name, cond, info=""):
    assert cond, f"FAIL {name} {info}"
    PASS.append(name)


x0 = torch.randn(H, generator=g)
T_aff, T_nl = exact_traj(F_aff, x0, W), exact_traj(F_nl, x0, W)

# 1. Jacobi (A=0): exact prefix grows by >= 1 per round (exact anchor)
out = solve_window(F_nl, x0, W, [AForm(ZeroOp(), name="jacobi")], K=W)["jacobi"]
for k in range(1, W + 1):
    check("jacobi_prefix", err(out[k][: k + 1], T_nl[: k + 1]) < 1e-12, k)

# 2. any undamped A-form (here signed scalar 0.7 and identity) on a nonlinear map: finite-prefix property
for a in (0.7, 1.0, -0.4):
    out = solve_window(F_nl, x0, W, [AForm(ScalarOp(a), name="s")], K=W)["s"]
    for k in range(1, W + 1):
        check("aform_prefix", err(out[k][: k + 1], T_nl[: k + 1]) < 1e-12, (a, k))

# 3. Newton (A = M_i) exact in one round on an affine map
ops = LowRankOp(None, torch.stack(Ms), torch.eye(H)[None].repeat(W, 1, 1))
out = solve_window(F_aff, x0, W, [AForm(ops, name="newton")], K=1)["newton"]
check("newton_affine_one_round", err(out[1], T_aff) < 1e-10)

# 4. cumulative Picard (A=I) == Anderson-free Picard map x + cumsum(r) (AA history 0 equivalent)
o1 = solve_window(F_nl, x0, W, [AForm(ScalarOp(1.0), name="picard")], K=3)["picard"]
o2 = solve_window(F_nl, x0, W, [Anderson(m=0, base_picard=True, name="pic_aa0")], K=3)["pic_aa0"]
check("picard_equiv", all(err(a_, b_) < 1e-10 for a_, b_ in zip(o1, o2)))

# 5. zero constraint: A(.,0)=0 -> first window depth equals Jacobi after round 1 for every operator
for op in (ScalarOp(2.0), DiagOp(torch.rand(W, H, generator=g)), RadTanOp([0.5] * W, [1.5] * W),
           GeomOp([0.3] * W, torch.ones(W, 4)), MagScalarOp(torch.ones(W, 5))):
    o = solve_window(F_nl, x0, W, [AForm(op, name="x")], K=1)["x"][1]
    check("zero_constraint", err(o[1], T_nl[1]) < 1e-12, op.name)

# 6. Broyden / multisecant reproduce stored secants exactly (affine map)
for mode in ("msec", "good"):
    op = BroydenOp(ZeroOp(), mem=3, lam=0.0, mode=mode)
    S = [torch.randn(H, generator=g) for _ in range(3)]
    for s in S:
        op.observe(2, s, Ms[2] @ s)
    obs = {"x": x0, "y": x0, "r": x0, "k": 1}
    if mode == "msec":
        check("msec_secant", all(err(op.apply(2, s, obs), Ms[2] @ s) < 1e-8 for s in S))
    else:  # good Broyden reproduces the most recent secant exactly
        check("broyden_last_secant", err(op.apply(2, S[-1], obs), Ms[2] @ S[-1]) < 1e-8)
    op2 = SubspaceSecantOp(ZeroOp(), mem=3, lam=0.0)
    for s in S:
        op2.observe(2, s, Ms[2] @ s)
    check("subspace_secant", all(err(op2.apply(2, s, obs), Ms[2] @ s) < 1e-8 for s in S))

# 7. Broyden with full-rank secant memory on an affine map converges to Newton behaviour in later rounds
o = solve_window(F_aff, x0, W, [AForm(BroydenOp(ZeroOp(), mem=H, lam=0.0), name="b")], K=W)["b"]
check("broyden_affine_converges", err(o[-1], T_aff) < 1e-8)

# 8. causal lag kernel with exact products is exact in one round for a scalar-gain affine recurrence
m_s = [0.8, -0.5, 1.3, 0.9, 0.6]


def F_sc(i, X):
    return m_s[i] * X + bs[i]


T_sc = exact_traj(F_sc, x0, W)
kappa = torch.zeros(W, W)
for i in range(1, W + 1):  # target depth i (1-based); lag l uses product of m_{i-1}..m_{i-l}
    for l in range(1, i):
        kappa[i - 1, l - 1] = math.prod(m_s[i - 1 - t] for t in range(l))
o = solve_window(F_sc, x0, W, [LagKernel(kappa, q=W, name="lag")], K=1)["lag"]
check("lag_exact_affine", err(o[1], T_sc) < 1e-10)
o = solve_window(F_sc, x0, W, [AForm(ScalarOp(m_s), name="sc")], K=1)["sc"]
check("scalar_exact_scalar_affine", err(o[1], T_sc) < 1e-10)

# 9. Anderson (standard + triangular) converge on a contraction and are finite on a rotation map
Fc = lambda i, X: 0.5 * torch.tanh(X @ Ms[i].T) + bs[i]  # noqa: E731
Tc = exact_traj(Fc, x0, W)
# (AA does not inherit the finite-prefix property of the A-form; only asymptotic convergence is required)
for meth in (Anderson(m=3), Anderson(m=3, triangular=True)):
    o = solve_window(Fc, x0, W, [meth], K=4 * W)[meth.name]
    check("anderson_" + meth.name, err(o[-1], Tc) < 1e-6 and err(o[-1], Tc) < 1e-3 * err(o[1], Tc),
          (err(o[1], Tc), err(o[W], Tc), err(o[-1], Tc)))
x2 = torch.tensor([1.0, 0.5])
o = solve_window(F_rot, x2, 4, [Anderson(m=2), AForm(ScalarOp(1.0), name="pic")], K=6)
check("rotation_finite", all(torch.isfinite(v[-1]).all() for v in o.values()))

# 10. coarse quadratic op: A(x,0)=0 and exact difference of the reduced model
B = torch.linalg.qr(torch.randn(H, 3, generator=g))[0]
op = CoarseOp([0.0] * W, B, torch.randn(W, 3, 3, generator=g), torch.randn(W, 3, 6, generator=g))
obs = {"x": x0}
check("coarse_zero", float(op.apply(1, torch.zeros(H), obs).norm()) == 0.0)
d = torch.randn(H, generator=g)
lin = op.apply(1, 1e-6 * d, obs) / 1e-6
check("coarse_nonlinear", float((op.apply(1, d, obs) - lin).norm()) > 1e-6)
q0_, dq_ = torch.randn(3, generator=g), torch.randn(3, generator=g)
iu_ = torch.triu_indices(3, 3)
qf = lambda q: (q[:, None] * q[None, :])[iu_[0], iu_[1]]  # noqa: E731
check("coarse_quad_diff", float((CoarseOp.quad_diff(q0_, dq_) - (qf(q0_ + dq_) - qf(q0_))).abs().max()) < 1e-12)

# 11. observable basis orthonormal and orthogonal to d
obs = {"x": torch.randn(H, generator=g), "y": torch.randn(H, generator=g), "r": torch.randn(H, generator=g),
       "prev_step": torch.randn(H, generator=g)}
Q = obs_basis(d, obs)
check("obs_basis_orth", Q.shape[0] == 4 and float((Q @ Q.T - torch.eye(Q.shape[0])).abs().max()) < 1e-10
      and float((Q @ d).abs().max()) < 1e-10)

check("obs_basis_slots", obs_basis(d, dict(obs, r=d.clone()), use_prev=False).shape[0] == 3
      and float(obs_basis(d, dict(obs, r=d.clone()), use_prev=False)[1].norm()) == 0.0)

# 12. non-finite operator output is replaced by zero (Jacobi fallback), never propagated
class Bad(ZeroOp):
    def apply(self, i, d, obs):
        return d * float("nan")


o = solve_window(F_nl, x0, W, [AForm(Bad(), name="bad")], K=2)["bad"]
check("nan_guard", all(torch.isfinite(v).all() for v in o))

# 13. damping breaks the finite-prefix property (documented behaviour, not an error)
o = solve_window(F_nl, x0, W, [AForm(ScalarOp(1.0), beta=0.5, name="damp")], K=1)["damp"]
check("damping_breaks_prefix", err(o[1][:2], T_nl[:2]) > 1e-6)

# 14. binned mixture dispatches by observable magnitude
op = BinnedOp([[-1.0]] * W, [ScalarOp(0.0), ScalarOp(1.0)])
obs = {"x": torch.ones(H)}
check("binned_small", float(op.apply(0, 1e-3 * torch.ones(H), obs).norm()) == 0.0)
check("binned_large", float((op.apply(0, torch.ones(H), obs) - torch.ones(H)).norm()) == 0.0)

# 15. FD-Newton (DEER-style actual Jacobian) exact in one round on an affine map; counts its extra calls
nf = NewtonFD()
o = solve_window(F_aff, x0, W, [nf], K=1)[nf.name]
check("newton_fd_affine", err(o[1], T_aff) < 1e-6 * float(T_aff.norm()), err(o[1], T_aff))
check("newton_fd_calls", nf.extra_calls == W - 1)
# mildly nonlinear map: Newton is near-exact after 2 rounds, far better than Jacobi
F_mild = lambda i, X: F_aff(i, X) + 0.05 * torch.tanh(X)  # noqa: E731
T_mild = exact_traj(F_mild, x0, W)
o = solve_window(F_mild, x0, W, [NewtonFD(), AForm(ZeroOp(), name="jac")], K=2)
check("newton_fd_beats_jacobi", err(o["newton_fd"][2], T_mild) < 0.1 * err(o["jac"][2], T_mild),
      (err(o["newton_fd"][2], T_mild), err(o["jac"][2], T_mild)))

# 16. method registry round-trip
names = ["jac", "pic", "s0.5", "s-0.25", "pic_b0.5", "jac_b0.8", "s0.75_r2", "aa2", "aa3p", "taa3", "bro_msec_I_m4",
         "bro_good_0_m2_l0.01", "subsec_s0.5_m3", "newton_fd", "newton_fd_b0.5"]
ms = [make_method(n) for n in names]
check("registry_names", [m.name for m in ms] == names)
o = solve_window(F_nl, x0, W, ms, K=W)
check("registry_finite", all(torch.isfinite(v[-1]).all() for v in o.values()))
check("registry_prefix_undamped", all(err(o[n][W], T_nl) < 1e-10 for n in ["jac", "pic", "s0.5", "s-0.25",
                                                                           "bro_msec_I_m4", "subsec_s0.5_m3"]))
prof = {"ops": {"lr": {"cls": "LowRankOp", "kwargs": {"alpha": torch.zeros(W), "U": torch.stack(Ms),
                                                      "V": torch.eye(H)[None].repeat(W, 1, 1)}}}}
o = solve_window(F_aff, x0, W, [make_method("prof=lr", prof), make_method("bro_msec_prof=lr_m2", prof)], K=1)
check("registry_profile_newton", all(err(v[1], T_aff) < 1e-10 for v in o.values()))

# 17. a raising method falls back to Jacobi and is flagged (never silent)
class Boom(AForm):
    def update(self, X, Y, info):
        raise RuntimeError("boom")


bm = Boom(ZeroOp(), name="boom")
o = solve_window(F_nl, x0, W, [bm, AForm(ZeroOp(), name="jac")], K=2)
check("raise_fallback", err(o["boom"][2], o["jac"][2]) < 1e-12 and len(bm.errors) == 2)

# 18. per-method anchors (sliding commit): each method iterates from its own anchor
xa2 = x0 + 0.1
o = solve_window(F_nl, {"j1": x0, "j2": xa2}, W, [AForm(ZeroOp(), name="j1"), AForm(ZeroOp(), name="j2")], K=W)
check("per_method_anchor", err(o["j1"][W], T_nl) < 1e-10 and err(o["j2"][W], exact_traj(F_nl, xa2, W)) < 1e-10)

print(f"ALL PASSED ({len(PASS)} checks)")
