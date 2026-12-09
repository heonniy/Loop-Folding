"""corrop-v5 unit tests (CPU): bank maps, no-fallback rule, memory accounting, secant scale, clip operator, spectral norm,
on-policy pair algebra (r_new = T - lam A for a fixed F and the full A-form)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import corrop_v5 as V5  # noqa: E402
from loopfold import corrop as C  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402


def test_bank_maps_fixed_points_and_aliases():
    assert V5.bank_map("full", 4) == [0, 1, 2, 3]
    assert V5.bank_map("fl", 4) == [0, 3, 3, 3]
    assert V5.bank_map("f2l", 4) == [0, 1, 3, 3]
    assert V5.bank_map("fpl", 4) == [0, 2, 2, 3]
    assert V5.bank_map("ptd", 4) == [0, 1, 2, 2]
    assert V5.bank_map("map:0,3,3,3", 4) == [0, 3, 3, 3]
    assert V5.bank_map("first_last@b0.5", 4) == [0, 3, 3, 3]
    assert V5.bank_map("first_last", 32) == [0] + [31] * 31
    with pytest.raises(AssertionError):
        V5.bank_map("map:1,2,3,3", 4)  # 1 -> 2 -> 3 chain: sources must be fixed points


def test_no_fallback_when_source_missing():
    assert V5.share_copies("first_last", 4, {0, 1, 2, 3}) == [(1, 3), (2, 3)]
    with pytest.raises(RuntimeError):
        V5.share_copies("first_last", 4, {0, 1, 2})  # terminal not executed -> must raise, not copy slot 2


def test_kv_banks_stored():
    assert V5.kv_banks_stored("full", 4, 24) == 96
    assert V5.kv_banks_stored("first_last", 4, 24) == 48
    assert V5.kv_banks_stored("first2_last", 4, 24) == 72
    assert V5.kv_banks_stored("last", 4, 24) == 24


def test_apply_map_and_blend():
    L, D, B, nkv, T, hd = 2, 4, 1, 1, 3, 2
    K = torch.arange(L * D * B * nkv * T * hd, dtype=torch.float32).view(L, D, B, nkv, T, hd)
    Vv = K.clone() * 2
    K0 = K.clone()
    V5.apply_map(K, Vv, 0, 1, "first_last@b0.25", D, {0, 1, 2, 3})
    blended = 0.25 * K0[:, 3, 0, :, 1] + 0.75 * K0[:, 2, 0, :, 1]
    assert torch.allclose(K[:, 3, 0, :, 1], blended)
    assert torch.allclose(K[:, 1, 0, :, 1], blended) and torch.allclose(K[:, 2, 0, :, 1], blended)
    assert torch.equal(K[:, 0, 0, :, 1], K0[:, 0, 0, :, 1])
    assert torch.equal(K[:, :, 0, :, 0], K0[:, :, 0, :, 0])  # other positions untouched


def test_secant_scale():
    xp, xo = torch.zeros(3), torch.tensor([1.0, 0, 0])
    assert V5.secant_scale(torch.tensor([1.5, 0, 0]), xo, xp) == pytest.approx(0.5)
    assert V5.secant_scale(torch.tensor([9.0, 0, 0]), xo, xp) == 2.0  # clipped
    assert V5.secant_scale(xo, xo, xo) == 0.0


def test_clip_and_spectral():
    class Lin:
        name = "lin"

        def apply(self, i, d, obs):
            return 3 * d
    op = V5.ClipOp(Lin(), 0.5)
    d = torch.ones(4)
    assert float(op.apply(0, d, {}).norm()) == pytest.approx(0.5 * float(d.norm()))
    g = torch.Generator().manual_seed(0)
    Wh = torch.randn(40, 40, generator=g) / 10
    exact = float(torch.linalg.matrix_norm(0.3 * torch.eye(40) + 0.8 * Wh, 2))
    est = V5.wh_spectral_norm(0.3, 0.8, Wh, iters=200)
    assert est == pytest.approx(exact, rel=1e-3)
    assert est <= 0.3 + 0.8 * float(torch.linalg.matrix_norm(Wh, 2)) + 1e-6


def test_onpolicy_residual_identity_full_aform():
    """for a fixed F and the full A-form (lam), the next-round residual of lane j+1 equals T_j - lam*A_j(d_j)"""
    torch.manual_seed(0)
    H, W = 6, 4
    Ms = [torch.randn(H, H) * 0.3 for _ in range(W)]

    def F(i, X):
        return torch.tanh(X @ Ms[i].T) + 0.1 * X

    class Lin:
        name = "lin"

        def apply(self, i, d, obs):
            return 0.7 * d

        def observe(self, i, s, z):
            pass

        def reset(self):
            pass
    lam = 0.5
    m = V.AFormV3(Lin(), lam=lam, name="t")
    hist = []
    traj = V.solve_window_v3(F, torch.randn(H), W, [m], 3, record=lambda n, k, X, Y, Xn: hist.append((X, Y, Xn)))
    (X1, Y1, Xn1), (X2, Y2, _) = hist[0], hist[1]
    for j in range(1, W):
        d = Xn1[j] - X1[j]
        T = Y2[j] - Y1[j]
        A = 0.7 * d
        r_new = Y2[j] - X2[j + 1] if j + 1 <= W else None
        assert torch.allclose(r_new, T - lam * A, atol=1e-6)
        assert torch.allclose(Xn1[j + 1] - Y1[j], lam * A, atol=1e-6)  # A_eff recoverable from X, Y, Xn
