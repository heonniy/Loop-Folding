"""CPU unit tests for lf_v2 commit-time KV / hidden correction math."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import lf_v2_kv as LK  # noqa: E402


def test_secant_gate_fallbacks():
    d, v = torch.randn(5, 16), torch.randn(5, 16)
    al, ok = LK.secant_gate(d, torch.zeros(5, 16))
    assert float((al * ok).abs().max()) == 0.0  # no round change -> stale
    al, ok = LK.secant_gate(0.5 * v, v)
    assert torch.allclose(al, torch.full((5,), 0.5), atol=1e-5) and bool(ok.all())
    al, _ = LK.secant_gate(50 * v, v)
    assert float(al.max()) <= 2.0
    al, ok = LK.secant2_gate(v, v, v)  # rank deficient
    assert torch.isfinite(al).all()


def _toy(n=4000, C=8, M=3, seed=0):
    torch.manual_seed(seed)
    F = torch.randn(M, n, C).double()
    c = torch.randn(M, C).double()
    mu = torch.randn(C).double()
    T = (c[:, None] * F).sum(0) + mu + 0.01 * torch.randn(n, C).double()
    return F, T, c, mu


def test_channel_fit_recovers_and_heldout_residual():
    F, T, c, mu = _toy()
    S = LK.moments(F, T[None])
    b, m = LK.fit_from_moments(S, 3, [0, 1, 2], 0, "chan", True, 2, shrink=1e-9)
    assert torch.allclose(b, c.T, atol=5e-3) and torch.allclose(m, mu, atol=5e-3)
    num, den = LK.resid_from_moments(S, 3, [0, 1, 2], 0, b, m)
    direct = ((T - (b.T[:, None] * F).sum(0) - m) ** 2).sum()
    assert abs(float(num) - float(direct)) < 1e-4 * float(den)
    n0, d0 = LK.resid_from_moments(S, 3, [0], 0, torch.zeros(8, 1), None)
    assert abs(float(n0 / d0) - 1) < 1e-9  # zero correction == stale bank


def test_layer_fit_is_pooled_and_head_shape():
    F, T, _, _ = _toy()
    S = LK.moments(F, T[None])
    b, _ = LK.fit_from_moments(S, 3, [0, 2], 0, "layer", False, 2)
    assert torch.allclose(b, b[:1].expand_as(b))
    h, _ = LK.fit_from_moments(S, 3, [0, 2], 0, "head", False, 2)
    assert torch.allclose(h[:4], h[:1].expand(4, 2)) and not torch.allclose(h[0], h[4])


def test_weighted_moments_mask():
    F, T, _, _ = _toy(n=10)
    w = torch.tensor([1.0] * 6 + [0.0] * 4)
    assert torch.allclose(LK.moments(F, T[None], w=w), LK.moments(F[:, :6], T[None, :6]))


def test_batched_retraction_matches_reference_method():
    torch.manual_seed(1)
    W, B, H = 3, 4, 32
    V.set_norm(torch.ones(H) + 0.1 * torch.randn(H))
    alpha, M = torch.rand(4), 0.3 * torch.randn(4, 4, 4)
    op = V.RetractOp(V.LinBasisOp(alpha, M))
    X0 = torch.randn(W + 1, B, H)
    Ys = [torch.randn(W, B, H) for _ in range(2)]
    Xb, prev = X0.clone(), None
    ref = [X0[:, b].clone() for b in range(B)]
    ms = []
    for b in range(B):
        m = V.AFormV3(op)
        m.start(ref[b], {"a": 1, "W": W})
        ms.append(m)
    for k, Y in enumerate(Ys):
        Xn = LK.ret_update(Xb, Y, 1, prev, alpha, M)
        prev = Y - Xb[:-1]
        Xb = Xn
        for b in range(B):
            ref[b] = ms[b].update(ref[b], Y[:, b], {"a": 1, "k": k + 1})
            assert torch.allclose(ref[b], Xb[:, b], atol=1e-4, rtol=1e-4)
    V.set_norm(None)


def test_first_order_attention_response():
    torch.manual_seed(2)
    q, K, Vv = torch.randn(2, 3, 8).double(), torch.randn(2, 3, 5, 8).double(), torch.randn(2, 3, 5, 8).double()
    dK, dV = torch.randn(1, 2, 3, 5, 8).double(), torch.randn(1, 2, 3, 5, 8).double()

    def o(e):
        a = torch.softmax(torch.einsum("bhd,bhtd->bht", q, K + e * dK[0]) * 8 ** -0.5, -1)
        return torch.einsum("bht,bhtd->bhd", a, Vv + e * dV[0])
    fd = (o(1e-5) - o(-1e-5)) / 2e-5
    OK, OV = LK.ao_response(q, K, Vv, dK, dV)
    assert torch.allclose((OK + OV)[0], fd, atol=1e-7)


def test_hfeats_no_previous_round_is_zero():
    Y, X, Xn = torch.randn(3, 2, 8), torch.randn(4, 2, 8), torch.randn(4, 2, 8)
    h = LK.Rig.hfeats(Y, None, X, None, Xn, 3)
    assert float(h[0].abs().max()) == 0 and float(h[3].abs().max()) == 0


def test_arm_grammar():
    a = LK.Arm("x=hm:k.g0.5.ret|nat.K.l0-3.d2_3.P@x48|ret")
    assert a.hret and a.hgain == 0.5 and a.kv.lay == [0, 1, 2, 3] and a.kv.dep == [2, 3] and a.kv.which == "K" and a.kv.post
    assert a.oracle and not a.kv.active(48) and a.kv.active(3)
    assert not LK.Arm("s=none|stale").kv.active(0)


def _aform_case(seed=3, W=4, B=5, H=32):
    torch.manual_seed(seed)
    V.set_norm(torch.ones(H) + 0.1 * torch.randn(H))
    return torch.randn(W + 1, B, H), torch.randn(W, B, H), torch.randn(W, B, H), torch.rand(8), 0.3 * torch.randn(8, 4, 4)


def test_aform_matches_ret_and_fallbacks():
    X, Y, P, al, M = _aform_case()
    f = lambda c: LK.aform_update(X, Y, 1, P, al, M, LK.CorrSpec(c))  # noqa: E731
    assert torch.allclose(f("ret"), LK.ret_update(X, Y, 1, P, al, M), atol=1e-5)
    J = torch.cat([X[:1], Y])
    for c in ("ret.q1", "ret.g0.0", "ret.b1", "ret.cl0.0"):
        assert torch.allclose(f(c), J, atol=1e-5), c
    assert torch.allclose(f("ret.q4"), f("ret"), atol=1e-4)  # q = W is the full chain
    assert torch.allclose(f("ret.q2")[:3], f("ret")[:3], atol=1e-5)  # lanes within the range are unchanged


def test_aform_common_prefix_independent_of_W():
    X, Y, P, al, M = _aform_case(W=6)
    c = LK.CorrSpec("ret")
    a, b = LK.aform_update(X, Y, 0, P, al, M, c), LK.aform_update(X[:4], Y[:3], 0, P[:3], al, M, c)
    assert torch.allclose(a[:4], b, atol=1e-5)


def test_aform_matches_reference_rolling_and_block():
    X, Y, P, al, M = _aform_case(W=5)
    for q, bl, c in ((2, None, "ret.q2"), (3, None, "ret.q3"), (None, 2, "ret.b2"), (None, None, "ret.g0.5")):
        out = LK.aform_update(X, Y, 1, None, al, M, LK.CorrSpec(c))
        for b in range(X.shape[1]):
            m = V.AFormV3(V.RetractOp(V.LinBasisOp(al, M)), q=q, block=bl, lam=0.5 if "g0.5" in c else 1.0)
            m.start(X[:, b], {"a": 1, "W": 5})
            assert torch.allclose(m.update(X[:, b].clone(), Y[:, b], {"a": 1, "k": 1}), out[:, b], atol=1e-4)


def test_expand_skip_prefix():
    assert LK.expand("8:2+", 32) == V.expand_sched(V.parse_sched("8:2+", 32), 32)
    assert LK.expand("s24/1:1+", 32) == [(i, 1, 1, 1) for i in range(24, 32)]
    assert LK.expand("s16/4:2+", 32) == [(a, 4, 2, 4) for a in (16, 20, 24, 28)]
