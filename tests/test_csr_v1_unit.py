"""CPU unit tests for csr-v1 (skip-path Jacobians, Gram fitting, FeatOp nesting). The real-model check of the skip
Jacobian against autograd with detached attention/MLP branches runs in scripts/csr_v1_window.py --validate."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import csr_v1 as CS  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402


def test_rms_jacobian_matches_autograd():
    torch.manual_seed(0)
    H, eps = 64, 1e-6
    z, w, v = torch.randn(H, dtype=torch.float64), torch.randn(H, dtype=torch.float64), torch.randn(H, dtype=torch.float64)
    f = lambda x: w * x / torch.sqrt((x * x).mean() + eps)  # noqa: E731
    _, ref = torch.autograd.functional.jvp(f, (z,), (v,))
    assert torch.allclose(CS.j_rms(z, w, eps, v), ref, atol=1e-10)


def test_l2_jacobian_matches_autograd():
    torch.manual_seed(1)
    H, eps = 64, 1e-6
    z, v = torch.randn(H, dtype=torch.float64), torch.randn(H, dtype=torch.float64)
    f = lambda x: x / torch.sqrt((x * x).sum() + eps)  # noqa: E731
    _, ref = torch.autograd.functional.jvp(f, (z,), (v,))
    assert torch.allclose(CS.j_l2(z, eps, v), ref, atol=1e-10)


def test_fit_recovers_coefficients_and_residual():
    torch.manual_seed(2)
    n, H = 200, 32
    G, c, tt = [], [], []
    for _ in range(n):
        d, s = torch.randn(H), torch.randn(H)
        T = 0.3 * d + 0.7 * s + 1e-3 * torch.randn(H)
        Fm = torch.stack([d, s])
        g_, c_, t_ = CS.gram(Fm, T)
        G.append(g_)
        c.append(c_)
        tt.append(t_)
    G, c, tt = torch.stack(G).double(), torch.stack(c).double(), torch.tensor(tt).double()
    b = CS.fit_ls(G, c, [0, 1], ridge=0.0)
    assert torch.allclose(b, torch.tensor([0.3, 0.7]), atol=2e-3)
    r = CS.pair_resid(G, c, tt, [0, 1], b)
    assert float(r.max()) < 1e-4
    r0 = CS.pair_resid(G, c, tt, [0], torch.tensor([0.0]))
    assert torch.allclose(r0, torch.ones_like(r0))  # A = 0 (Jacobi) has normalized residual exactly 1


def test_featop_zero_is_jacobi():
    torch.manual_seed(3)
    W, H = 4, 16
    X = torch.randn(W + 1, H)
    Y = torch.randn(W, H)
    op = CS.FeatOp(["d", "cu"], torch.zeros(8, 2), name="z")
    m = V.AFormV3(op)
    m.start(X, {"a": 0, "W": W})
    Xn = m.update(X, Y, {"a": 0, "k": 1})
    ref = X.clone()
    ref[1:] = Y
    assert torch.allclose(Xn, ref)
