"""CPU unit tests for corrop-v3 (no model, no GPU). python tests/test_corrop_v3_unit.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import corrop as C  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

torch.set_default_dtype(torch.float64)
H, W, K, D = 7, 6, 5, 12
g = torch.Generator().manual_seed(3)
Ms = [torch.randn(H, H, generator=g) * 0.4 for _ in range(D)]
bs = [torch.randn(H, generator=g) for _ in range(D)]
gain = torch.rand(H, generator=g) + 0.5
fails = []


def check(c, msg):
    print(("ok   " if c else "FAIL ") + msg)
    if not c:
        fails.append(msg)


def G(i, X):
    return torch.tanh(X @ Ms[i].T + bs[i]) + 0.5 * X


def Fn(i, X):  # output-normalized map (RMSNorm with gain, eps = 0) like Ouro final norm / Huginn norm_4
    Z = G(i, X)
    return gain * Z / (Z ** 2).mean(-1, keepdim=True).sqrt()


def Flin(i, X):
    return X @ Ms[i].T + bs[i]


def obs_of(x, y, r, prev=None):
    return {"x": x, "y": y, "r": r, "k": 1, "i": 0, "W": W, "j": 1, "prev_step": prev}


x0 = torch.randn(H, generator=g)
V.set_norm(gain)

# 1. sphere identity and retraction
x = torch.randn(H, generator=g)
d = 0.3 * torch.randn(H, generator=g)
y, y2 = Fn(0, x[None])[0], Fn(0, (x + d)[None])[0]
T = y2 - y
gm = V._gain(T)
lhs = float(((y / gm) * (T / gm)).sum())
rhs = -0.5 * float(((T / gm) ** 2).sum())
check(abs(lhs - rhs) < 1e-6 * abs(rhs), f"sphere identity (fp32 gain) <y,T>_g = -||T||_g^2/2 ({lhs:.3e} vs {rhs:.3e})")
ro = V.RetractOp(C.ScalarOp(0.7))
ob = obs_of(x, y, torch.randn(H, generator=g))
A = ro.apply(0, d, ob)
check(abs(float(V.rms_g(y + A) - V.rms_g(y))) < 1e-12, "retraction keeps y + A on the output sphere")
check(float(C.nrm(ro.apply(0, torch.zeros(H), ob))) == 0.0, "retraction A(0) = 0")
# first order = tangent projection of the inner op (g-metric), even part O(eps^2)
for eps in (1e-3, 1e-4):
    ap_, am_ = ro.apply(0, eps * d, ob), ro.apply(0, -eps * d, ob)
    even = float(C.nrm(ap_ + am_)) / 2
    check(even / eps ** 2 < 10 * float(C.nrm(d)) ** 2 + 1, f"retraction even part O(eps^2) at eps={eps} ({even:.2e})")

# 2. linear-consistent operator: odd and additive at a fixed state
lb = V.LinBasisOp(alpha=torch.full((D,), 0.3), M=torch.randn(D, 4, 4, generator=g) * 0.2)
prev = torch.randn(H, generator=g)
ob = obs_of(x, y, torch.randn(H, generator=g), prev)
d1, d2 = torch.randn(H, generator=g), torch.randn(H, generator=g)
check(torch.allclose(lb.apply(0, -d1, ob), -lb.apply(0, d1, ob)), "linbasis odd")
check(torch.allclose(lb.apply(0, d1 + d2, ob), lb.apply(0, d1, ob) + lb.apply(0, d2, ob)), "linbasis superposition")
geom = C.GeomOp(alpha=torch.full((D,), 0.3), gamma=torch.full((D, 3), -0.5))
check(torch.allclose(geom.apply(0, -d1, ob) + geom.apply(0, d1, ob), 2 * (geom.apply(0, d1, ob) - 0.3 * d1)),
      "v2 geom step term is even in d (sign-reversal inconsistency reproduced)")
E = V.state_basis(ob, "urxp")
check(torch.allclose(E @ E.T, torch.eye(4), atol=1e-10), "state basis orthonormal")
deg = obs_of(x, x.clone(), torch.zeros(H), None)
E2 = V.state_basis(deg, "urxp")
check(float(C.nrm(E2[0])) == 0 and float(C.nrm(E2[1])) == 0 and float(C.nrm(E2[3])) == 0,
      "degenerate slots (u=0, r=0, no prev) -> zero rows")
hy = V.HybridOp(lb, gamma=torch.full((D,), -0.5), m0=torch.full((D,), 0.05))
check(float(C.nrm(hy.apply(0, torch.zeros(H), ob))) == 0.0, "hybrid A(0)=0")
ev = [float(C.nrm(hy.apply(0, e * d1, ob) + hy.apply(0, -e * d1, ob))) / 2 for e in (1e-2, 1e-3)]
check(ev[1] / ev[0] < 0.02, f"hybrid even part shrinks quadratically ({ev[0]:.2e} -> {ev[1]:.2e})")

# 3. A-form r_new identity and v2 parity
X0 = x0[None].repeat(W + 1, 1)
for nm, op in [("lin", lb), ("ret", V.RetractOp(lb)), ("hyb", hy)]:
    meth = V.AFormV3(op, name=nm)
    meth.start(X0, {"a": 0, "W": W})
    X = X0.clone()
    for k in range(1, 3):
        Y = Fn(0, X[:1]) if False else torch.stack([Fn(j, X[j][None])[0] for j in range(W)])
        Xn = meth.update(X, Y, {"a": 0, "k": k, "F": Fn})
        dd = Xn - X
        Yn = torch.stack([Fn(j, Xn[j][None])[0] for j in range(W)])
        err = 0.0
        for j in range(1, W):
            if float(C.nrm(dd[j])) == 0:
                continue
            obs = {"x": X[j], "y": Y[j], "r": (Y - X[1:])[j], "k": k, "i": j, "W": W, "j": j,
                   "prev_step": None if k == 1 else meth_prev[j]}
            Aj = op.apply(j, dd[j], obs)
            rnew = Yn[j] - Xn[j + 1]
            Tj = Yn[j] - Y[j]
            err = max(err, float(C.nrm(rnew - (Tj - Aj))))
        check(err < 1e-10, f"{nm} round {k}: r_new = T(x,d) - A(x,d) exactly ({err:.1e})")
        meth_prev = Y - X[:-1]
        X = Xn
m2 = C.make_method("prof=geomx", {"ops": {"geomx": {"cls": "GeomOp", "kwargs": {"alpha": torch.full((D,), 0.3),
                                                                                  "gamma": torch.full((D, 3), -0.5)}}}})
m3 = V.make_method("v3:geomx", {"ops": {"geomx": {"cls": "GeomOp", "kwargs": {"alpha": torch.full((D,), 0.3),
                                                                               "gamma": torch.full((D, 3), -0.5)}}}})
r2 = C.solve_window(Fn, x0, W, [m2], K)
r3 = C.solve_window(Fn, x0, W, [m3], K)
check(all(torch.allclose(a_, b_, atol=1e-12) for a_, b_ in zip(r2[m2.name], r3[m3.name])),
      "AFormV3(lam=1,q=None) == corrop.AForm (v2 parity)")
mj = [V.make_method(n) for n in ("jac", "v3:s0.5~q1", "v3:s0.5~q%d" % W, "v3:s0.5", "v3:s0.5~l0", "v3:s0.5~b2")]
r = C.solve_window(Fn, x0, W, mj, K)
check(all(torch.allclose(a_, b_) for a_, b_ in zip(r["jac"], r["v3:s0.5~q1"])), "q=1 truncation == Jacobi")
check(all(torch.allclose(a_, b_) for a_, b_ in zip(r["v3:s0.5"], r["v3:s0.5~q%d" % W])), "q=W truncation == full")
check(all(torch.allclose(a_, b_) for a_, b_ in zip(r["jac"], r["v3:s0.5~l0"])), "lam=0 damping == Jacobi")
ex = C.exact_traj(Fn, x0, W)
for n, tr in r.items():
    ok = all(float(C.nrm(tr[k][j] - ex[j])) < 1e-10 for k in range(K + 1) for j in range(min(k, W) + 1))
    check(ok, f"{n}: finite-prefix exactness (lanes <= k exact after k rounds)")

# 4. parallel-probe Newton on a linear map: probes exact, extra lanes counted, no extra rounds
pn = V.make_method("pnewton_l0_c")
rr = C.solve_window(Flin, x0, W, [pn, V.make_method("jac")], K)
exl = C.exact_traj(Flin, x0, W)
e_pn = float(C.nrm(rr[pn.name][3] - exl).max())
e_j = float(C.nrm(rr["jac"][3] - exl).max())
check(pn.extra_calls > 0 and pn.extra_lanes_per_round[0] == 0, f"probe lanes counted ({pn.extra_calls}), none in round 1")
check(e_pn <= e_j + 1e-12, f"probe Newton no worse than Jacobi on linear map at K=3 ({e_pn:.2e} vs {e_j:.2e})")
pl = V.make_method("pnewton_l99_c")
rl = C.solve_window(Fn, x0, W, [pl, V.make_method("jac")], K)
check(all(torch.allclose(a_, b_) for a_, b_ in zip(rl[pl.name], rl["jac"])) and pl.extra_calls == 0,
      "probe Newton with late > depth == Jacobi, 0 probes")

# 5. schedules: coverage, W1 sequential exactness, overlap warm start, pruned endpoint-only control
sp = V.parse_sched("4:2:2/3:1+", D)
cov = V.expand_sched(sp, D)
check(sum(S for _, _, _, S in cov) == D and all(a + W <= D for a, W, _, _ in cov), f"overlap schedule covers D {cov}")
exD = C.exact_traj(Fn, x0, D)
st = V.run_schedule(Fn, x0, D, V.parse_sched("1:1+", D), ["jac"], V.make_method)
check(float(C.nrm(st["jac"]["final"] - exD[D])) < 1e-12 and st["jac"]["rounds"] == D, "W1K1 schedule == native")
st = V.run_schedule(Fn, x0, D, V.parse_sched(f"{D}:{D}", D), ["jac"], V.make_method)
check(float(C.nrm(st["jac"]["final"] - exD[D])) < 1e-10, "single window K=W exact")
for body in ("4:1/4:2/4:3", "6:2/3:1/3:3", "8:1/4:4"):
    spx = V.parse_sched(body, D)
    path = V.pruned_path(spx, D)
    stx = V.run_schedule(Fn, x0, D, spx, ["jac"], V.make_method, warm=False)
    xp = V.run_path(Fn, x0, path)
    check(float(C.nrm(stx["jac"]["final"] - xp)) < 1e-12,
          f"pruned endpoint path {path} == Jacobi schedule {body} (evals {stx['jac']['evals']:.0f} vs {len(path)})")
check(V.pruned_path(V.parse_sched("4:2:2+", D), D) is None, "pruning refused for overlapping schedules")
stw = V.run_schedule(Fn, x0, D, V.parse_sched("4:2:2+", D), ["jac", "v3:s0.5"], V.make_method, warm=True)
stc = V.run_schedule(Fn, x0, D, V.parse_sched("4:2:2+", D), ["jac", "v3:s0.5"], V.make_method, warm=False)
check(stw["jac"]["rounds"] == stc["jac"]["rounds"] and stw["jac"]["evals"] == sum(K_ * W_ for _, W_, K_, _ in
      V.expand_sched(V.parse_sched("4:2:2+", D), D)), "overlap rounds/evals accounting")
# warm start with exact retained guesses: if the anchor and the retained tail are exact, K rounds keep them exact
stx = V.run_schedule(Fn, x0, D, V.parse_sched(f"{D}:{D}:{D // 2}/{D // 2}:1", D), ["jac"], V.make_method, warm=True)
check(float(C.nrm(stx["jac"]["final"] - exD[D])) < 1e-10, "warm-started exact tail stays exact (indexing)")

# 6. online adaptive stopping (~t): tol=inf stops after round 1 of every segment; tol=0 never stops early (== static)
spa = V.parse_sched(f"{D // 2}:{D // 2}+~t1e9", D)
sta = V.run_schedule(Fn, x0, D, spa, ["jac"], V.make_method)
st1 = V.run_schedule(Fn, x0, D, V.parse_sched(f"{D // 2}:1+", D), ["jac"], V.make_method)
check(sta["jac"]["rounds"] == 2 and float(C.nrm(sta["jac"]["final"] - st1["jac"]["final"])) < 1e-12,
      "adaptive tol=inf == K1 schedule (rounds/state)")
sp0 = V.parse_sched(f"{D // 2}:{D // 2}+~t0", D)
st0 = V.run_schedule(Fn, x0, D, sp0, ["jac"], V.make_method)
stK = V.run_schedule(Fn, x0, D, V.parse_sched(f"{D // 2}:{D // 2}+", D), ["jac"], V.make_method)
check(st0["jac"]["rounds"] == stK["jac"]["rounds"] and float(C.nrm(st0["jac"]["final"] - stK["jac"]["final"])) < 1e-12,
      "adaptive tol=0 == static K")
spm = V.parse_sched(f"{D}:{D}~t1e-6", D)
stm = V.run_schedule(Fn, x0, D, spm, ["jac"], V.make_method)
check(stm["jac"]["rounds"] <= D and float(C.nrm(stm["jac"]["final"] - exD[D])) / float(C.nrm(exD[D])) < 1e-5,
      f"adaptive tol=1e-6 reaches native ({stm['jac']['rounds']} rounds)")

print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
