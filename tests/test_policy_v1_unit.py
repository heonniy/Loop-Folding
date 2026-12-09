"""policy-v1 unit tests (CPU, toy recurrent depth map): static-policy parity with corrop_v4.run_schedule_off,
tolerance edge cases, causal Jacobi prefix certification, risk/tolerance equivalence, cost accounting, PPL helpers."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import policy_v1 as P  # noqa: E402

H, D = 12, 32


def toy(seed=0, scale=0.6):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(D, H, H, generator=g, dtype=torch.float64) * scale / math.sqrt(H)
    b = torch.randn(D, H, generator=g, dtype=torch.float64) * 0.3
    calls = [0]

    def F(i, X):
        calls[0] += X.shape[0]
        return torch.tanh(X @ A[i].T + b[i]) + 0.5 * X
    return F, calls


def fac(n):
    return V4.make_method(n, None)


def exact(F, h0, lo, hi):
    x = h0
    for i in range(lo, hi):
        x = F(i, x[None])[0]
    return x


@pytest.mark.parametrize("body", ["8:2+", "4:2:2+", "16:1/8:2/4:2/4:3", "8:3:4+", "1:1+"])
@pytest.mark.parametrize("method", ["jac", "aa2", "v3:s0.5"])
def test_static_policy_reproduces_run_schedule_off(body, method):
    F, _ = toy()
    h0 = torch.randn(H, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    sp = V4.V.parse_sched(body, D)
    ref = V4.run_schedule_off(F, h0, 0, D, sp, [method], fac, warm=True)[method]
    out = P.run_policy(F, h0, 0, D, D, P.make_policy("static:" + body), method, fac)
    assert torch.equal(out["final"], ref["final"])
    assert out["rounds"] == ref["rounds"] and out["evals"] == ref["evals"]
    assert [s for s in out["segs"]] == ref["seg"]


def test_static_offset_protect_first_matches_run_body():
    F, _ = toy(2)
    h0 = torch.randn(H, dtype=torch.float64)
    b = V4.parse_body("f3:2", 4)
    ref = V4.run_body(b, lambda i, X: F(i, X), h0, 4, method="jac", factory=fac)
    out = P.run_policy_body(F, h0, 4, P.make_policy("static:3:2"), "jac", fac, first=True)
    assert torch.equal(out["readout"], ref["readout"]) and out["rounds"] == ref["rounds"] == 3


def test_tol_never_accept_equals_capped_static():
    F, _ = toy(3)
    h0 = torch.randn(H, dtype=torch.float64)
    pol = P.make_policy("tol:v=d,agg=prefix,tau=-1,W=8,kmax=3,fb=W")
    out = P.run_policy(F, h0, 0, D, D, pol, "jac", fac)
    ref = P.run_policy(F, h0, 0, D, D, P.make_policy("static:8:3+"), "jac", fac)
    assert torch.equal(out["final"], ref["final"]) and out["rounds"] == ref["rounds"] == 12
    assert all(t["forced"] for t in out["trace"])


def test_tol_always_accept_is_one_round_windows():
    F, _ = toy(4)
    h0 = torch.randn(H, dtype=torch.float64)
    out = P.run_policy(F, h0, 0, D, D, P.make_policy("tol:v=r,agg=max,tau=1e9,W=8,kmax=4"), "jac", fac)
    ref = P.run_policy(F, h0, 0, D, D, P.make_policy("static:8:1+"), "jac", fac)
    assert torch.equal(out["final"], ref["final"]) and out["rounds"] == 4


def test_paradigms_prefix_jacobi_is_causally_exact():
    """update-prefix tolerance 0 with Jacobi + constant init only commits lanes whose update vanished, i.e. lanes that
    are exact given the anchor -> final equals the exact sequential state; at least one depth per two rounds."""
    F, calls = toy(5)
    h0 = torch.randn(H, dtype=torch.float64)
    out = P.run_policy(F, h0, 0, D, D, P.make_policy("tol:v=d,agg=prefix,tau=0,W=8,kmax=8,fb=k"), "jac", fac)
    ex = exact(F, h0, 0, D)
    assert torch.allclose(out["final"], ex, atol=1e-12, rtol=0)
    assert calls[0] == out["evals"] + D  # + D calls of the exact reference
    assert all(t["S"] >= 1 for t in out["trace"])


def test_cold_vs_warm_differ_only_with_overlap():
    F, _ = toy(6)
    h0 = torch.randn(H, dtype=torch.float64)
    w = P.run_policy(F, h0, 0, D, D, P.make_policy("static:8:2:4+"), "jac", fac)
    c = P.run_policy(F, h0, 0, D, D, P.make_policy("staticc:8:2:4+"), "jac", fac)
    assert not torch.equal(w["final"], c["final"])
    w2 = P.run_policy(F, h0, 0, D, D, P.make_policy("static:8:2+"), "jac", fac)
    c2 = P.run_policy(F, h0, 0, D, D, P.make_policy("staticc:8:2+"), "jac", fac)
    assert torch.equal(w2["final"], c2["final"])


def test_risk_boundary_rule_equals_tol_bnd():
    F, _ = toy(7)
    h0 = torch.randn(H, dtype=torch.float64)
    tau = 3e-2
    t = P.run_policy(F, h0, 0, D, D, P.make_policy(f"tol:v=d,agg=bnd,tau={tau},W=8,kmax=4"), "jac", fac)
    r = P.run_policy(F, h0, 0, D, D, P.make_policy(f"risk:v=d,tau={tau},W=8,kmax=4", coef={"lv_bnd": 1.0}),
                     "jac", fac)
    assert torch.equal(t["final"], r["final"]) and t["segs"] == r["segs"]


def test_policy_sees_only_observables():
    seen = []

    class Spy(P.Tol):
        def decide(self, f):
            seen.append(set(f))
            return super().decide(f)
    F, _ = toy(8)
    P.run_policy(F, torch.randn(H, dtype=torch.float64), 0, D, D, Spy("v=d,agg=prefix,tau=1e-2,W=8,kmax=3"), "jac", fac)
    allowed = {"a", "W", "k", "D", "r", "d", "hist", "vmax_r", "vmax_d", "vmax_rd"}
    assert seen and all(s <= allowed for s in seen)


def test_kmax_progress_and_depth_multiplier():
    F, _ = toy(9)
    h0 = torch.randn(H, dtype=torch.float64)
    dep = [1e-9] * (D + 1)  # impossible thresholds -> forced commits with fallback S = k
    out = P.run_policy(F, h0, 0, D, D, P.Tol("v=r,agg=max,tau=1,W=8,kmax=2,fb=k", dep=dep), "jac", fac)
    assert all(t["forced"] and t["S"] == 2 for t in out["trace"]) and sum(t["S"] for t in out["trace"]) == D


def test_ppl_summary():
    s = P.ppl_summary({"a": [1.0, 3.0], "b": [2.0]})
    assert s["nll"] == pytest.approx(2.0) and s["ppl"] == pytest.approx(math.exp(2.0))
    assert s["nll_doc_macro"] == pytest.approx(2.0) and s["n_tok"] == 3
    lg = torch.tensor([0.0, math.log(3.0)])
    assert P.nll_from_logits(lg, 1) == pytest.approx(-math.log(0.75))


def test_method_portfolio_and_adaptive_W():
    F, _ = toy(10)
    h0 = torch.randn(H, dtype=torch.float64)
    a = P.run_policy(F, h0, 0, D, D, P.make_policy("static:8:2+@ml=16:jac/32:aa2"), "jac", fac)
    assert [w["m"] for w in a["trace"]] == ["jac", "jac", "aa2", "aa2"]
    b1 = P.run_policy(F, h0, 0, 16, D, P.make_policy("static:8:2+"), "jac", fac)
    assert torch.equal(a["commits"][15][1], b1["commits"][15][1])
    w = P.run_policy(F, h0, 0, D, D, P.make_policy("tol:v=d,agg=prefix,tau=0,W=8,Wa=2/16,kmax=8,fb=k"), "jac", fac)
    Ws = [t["W"] for t in w["trace"]]
    assert Ws[0] == 8 and all(1 <= x <= 16 for x in Ws[:-1]) and len(set(Ws)) > 1
    assert torch.allclose(w["final"], exact(F, h0, 0, D), atol=1e-12, rtol=0)


def test_risk_cost_rule_commits_when_contraction_is_weak():
    coef = {"one": 0.0, "lv_bnd": 1.0}
    pol = P.make_policy("risk:tau=1e-3,W=4,kmax=6,rule=cost", coef=coef)
    pol.reset(0, 8)
    # boundary update 1e-2 everywhere -> nothing safe yet
    f = {"a": 0, "W": 4, "k": 1, "D": 8, "d": [1e-2] * 4, "r": [1e-2] * 4, "hist": [], "vmax_d": 1e-2}
    assert pol.decide(f) == 0
    # only lane 1 safe now; strong contraction (rho 1e-2) -> after one more round all 4 lanes safe -> 2/4 < 1/1: wait
    f = {"a": 0, "W": 4, "k": 1, "D": 8, "d": [1e-4, 1e-2, 1e-2, 1e-2], "r": [1e-2] * 4, "vmax_d": 1e-2,
         "hist": [{"k": 0, "vmax_d": 1.0}]}
    assert pol.decide(f) == 0
    # weak contraction (rho 0.9): next round still only lane 1 safe -> commit now
    f["hist"] = [{"k": 0, "vmax_d": 1e-2 / 0.9}]
    assert pol.decide(f) == 1


def test_static_batch_matches_individual_runs():
    torch.manual_seed(3)
    D, H = 12, 6
    Ws = [torch.randn(H, H) * 0.3 for _ in range(D)]

    def F(i, X):
        return torch.tanh(X @ Ws[i]) + 0.1 * i

    starts = torch.randn(3, H)
    for body, m in (("4:2+", "jac"), ("4:3:2+", "aa2"), ("8:2+", "v3:s0.5")):
        pol = P.make_policy(f"static:{body}")
        pol.warm = False
        fin, rounds = P.run_static_batch(F, starts.clone(), 2, D, pol, m, fac)
        for c in range(3):
            p2 = P.make_policy(f"static:{body}")
            p2.warm = False
            r = P.run_policy(F, starts[c].clone(), 2, D, D, p2, m, fac, trace=False)
            assert r["rounds"] == rounds
            assert torch.allclose(r["final"], fin[c], atol=1e-5, rtol=1e-5), (body, m)
