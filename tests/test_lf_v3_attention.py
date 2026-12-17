"""lf_v3 shared-history attention: fused (aten efficient + LSE + exact self merge) and the 'math' reference against
per-lane native SDPA over [history < pos] + own current key. GPU only. pytest -q tests/test_lf_v3_attention.py"""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.lf_v3_engine import shared_attention  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")


def per_lane(q, k, v, Kh, Vh, pos, kmax, scale, win):
    W, B, nH, hd = q.shape
    nkv = k.shape[2]
    g = nH // nkv
    out = torch.empty(W, B, nH, hd, dtype=torch.float32, device=q.device)
    for j in range(W):
        for b in range(B):
            p = int(pos[b])
            lo = 0 if win is None else max(0, p - win + 1)
            Kx = torch.cat([Kh[b, :, lo:min(p, kmax)], k[j, b][:, None]], 1).float()  # [nkv, n, hd]
            Vx = torch.cat([Vh[b, :, lo:min(p, kmax)], v[j, b][:, None]], 1).float()
            qq = q[j, b].float().view(nkv, g, hd)
            out[j, b] = F.scaled_dot_product_attention(qq, Kx, Vx, scale=scale).reshape(nH, hd)
    return out


@pytest.mark.parametrize("nH,nkv,hd,win", [(55, 55, 96, None), (16, 16, 128, None), (16, 4, 256, None), (16, 4, 256, 7)])
@pytest.mark.parametrize("W", [1, 3, 8])
def test_shared_attention(nH, nkv, hd, win, W):
    torch.manual_seed(0)
    B, T = 3, 40
    dt = torch.bfloat16
    q = torch.randn(W, B, nH, hd, device="cuda", dtype=dt)
    k = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    v = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    Kh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    Vh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    pos = torch.tensor([0, 17, 33], device="cuda")  # row 0: empty history (self term only)
    kmax = 34
    scale = hd ** -0.5
    ref = per_lane(q, k, v, Kh, Vh, pos, kmax, scale, win)
    for impl in ("math", "fused", "triton"):
        o = shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=win, impl=impl).float()
        assert torch.isfinite(o).all()
        err = (o - ref).abs().max().item()
        assert err < 2e-2, (impl, err)  # bf16 output rounding of O(1) values
    om = shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=win, impl="math").float()
    of = shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=win, impl="fused").float()
    assert (om - of).abs().max().item() < 2e-2
    # the self term is lane specific: changing lane 0's current key must not change lane 1's output
    if W > 1:
        k2 = k.clone()
        k2[0] += 1
        o2 = shared_attention(q, k2, v, Kh, Vh, pos, kmax, scale, win=win, impl="fused")
        assert torch.equal(o2[1:], shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=win, impl="fused")[1:])


@pytest.mark.parametrize("nH,nkv,hd,win", [(55, 55, 96, None), (16, 16, 128, None), (16, 4, 256, None), (16, 4, 256, 1024)])
def test_triton_long_context(nH, nkv, hd, win):
    """split-K path: several key splits per (row, kv head), ragged positions, sliding window"""
    torch.manual_seed(1)
    W, B, T = 4, 2, 3000
    dt = torch.bfloat16
    q = torch.randn(W, B, nH, hd, device="cuda", dtype=dt)
    k = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    v = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    Kh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    Vh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    pos = torch.tensor([1500, 2999], device="cuda")
    scale = hd ** -0.5
    om = shared_attention(q, k, v, Kh, Vh, pos, 3000, scale, win=win, impl="math").float()
    ot = shared_attention(q, k, v, Kh, Vh, pos, 3000, scale, win=win, impl="triton").float()
    assert (om - ot).abs().max().item() < 2e-2


def test_triton_strided_kv():
    """k and v with different, non-contiguous layouts (as produced by fused qkv / RoPE in real layers)"""
    torch.manual_seed(2)
    W, B, nH, hd, T = 8, 2, 55, 96, 50
    dt = torch.bfloat16
    q = torch.randn(B, nH, W, hd, device="cuda", dtype=dt).permute(2, 0, 1, 3)
    kv = torch.randn(W, B, 2, nH, hd, device="cuda", dtype=dt)
    k = kv[:, :, 0]
    v = torch.randn(B, W, nH, hd, device="cuda", dtype=dt).transpose(0, 1)
    Kh = torch.randn(B, nH, T, hd, device="cuda", dtype=dt)
    Vh = torch.randn(B, nH, T, hd, device="cuda", dtype=dt)
    pos = torch.tensor([20, 49], device="cuda")
    ref = per_lane(q, k, v, Kh, Vh, pos, 50, hd ** -0.5, None)
    ot = shared_attention(q, k, v, Kh, Vh, pos, 50, hd ** -0.5, impl="triton").float()
    assert (ot - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize("impl", ["math", "fused", "triton"])
def test_adapter_identity_and_value_map(impl):
    """identity bank adapter == no adapter; a value map A equals attending to the mapped history values"""
    torch.manual_seed(3)
    W, B, nH, nkv, hd, T = 3, 2, 16, 4, 128, 30
    dt = torch.bfloat16
    q = torch.randn(W, B, nH, hd, device="cuda", dtype=dt)
    k = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    v = torch.randn(W, B, nkv, hd, device="cuda", dtype=dt)
    Kh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    Vh = torch.randn(B, nkv, T, hd, device="cuda", dtype=dt)
    pos = torch.tensor([0, 25], device="cuda")
    sc = hd ** -0.5
    I = torch.eye(hd, device="cuda")[None, None].repeat(W, nkv, 1, 1)
    z = torch.zeros(W, nkv, hd, device="cuda")
    o0 = shared_attention(q, k, v, Kh, Vh, pos, 30, sc, impl=impl).float()
    o1 = shared_attention(q, k, v, Kh, Vh, pos, 30, sc, impl=impl, qh=q, vA=I, vb=z).float()
    assert (o0 - o1).abs().max().item() < 2e-2
    A = torch.randn(nkv, hd, hd, device="cuda") / hd ** 0.5
    bb = torch.randn(nkv, hd, device="cuda")
    Vm = (torch.einsum("hde,bhte->bhtd", A, Vh.float()) + bb[None, :, None]).to(dt)
    ref = per_lane(q, k, v, Kh, Vm, pos, 30, sc, None)
    o2 = shared_attention(q, k, v, Kh, Vh, pos, 30, sc, impl=impl, vA=A[None].repeat(W, 1, 1, 1), vb=bb[None].repeat(W, 1, 1)).float()
    assert (o2 - ref).abs().max().item() < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_triton_large_bank_offsets():
    """batch offsets past 2**31 elements (int32 overflow regression, seen at Huginn B128 ctx3072)"""
    from loopfold.kernels.lf_v3_shared_attention import shared_attention_triton
    B, nkv, T, hd = 96, 55, 4352, 96  # B*nkv*T*hd = 2.2e9 > 2**31
    if torch.cuda.mem_get_info()[0] < 2 * B * nkv * T * hd * 2 + (4 << 30):
        pytest.skip("memory")
    g = torch.Generator(device="cuda").manual_seed(0)
    Kh = torch.empty(B, nkv, T, hd, device="cuda", dtype=torch.bfloat16)
    Vh = torch.empty_like(Kh)
    pos = torch.full((B,), 64, device="cuda", dtype=torch.int32)
    Kh[:, :, :64].normal_(generator=g)
    Vh[:, :, :64].normal_(generator=g)
    q = torch.randn(1, B, nkv, hd, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(1, B, nkv, hd, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(1, B, nkv, hd, device="cuda", dtype=torch.bfloat16, generator=g)
    o = shared_attention_triton(q, k, v, Kh, Vh, pos, 64, hd ** -0.5)
    for b in (0, B - 1):
        kk = torch.cat([Kh[b, :, :64], k[0, b, :, None]], 1).float()
        vv = torch.cat([Vh[b, :, :64], v[0, b, :, None]], 1).float()
        r = torch.softmax(q[0, b, :, None].float() @ kk.transpose(1, 2) * hd ** -0.5, -1) @ vv
        assert (o[0, b].float() - r[:, 0]).abs().max() < 2e-2
