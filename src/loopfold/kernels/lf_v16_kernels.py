"""lf_v16 correction kernels.
  pick   per request: the k best positive entries of s among the valid slots, then (G + lam I) c = s on them (Gauss-Jordan, no host sync) -> c, 0 elsewhere
  kvfix  every (layer, depth, request, head): rotary at the token's position, then add to (or, layer 0 where asked, replace) the stored key / value"""
import torch
import triton
import triton.language as tl

from .lf_v15_kernels import _r, p2


@triton.jit
def _pick(S, OK, G, OUT, lam, M: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(0)
    o = tl.arange(0, M)
    s = tl.where(tl.load(OK + b * M + o) != 0, tl.load(S + b * M + o), -1.0)
    keep, rem = tl.zeros([M], tl.float32), s
    for t in range(K):
        m = tl.max(rem, 0)
        i = tl.min(tl.where(rem == m, o, M), 0)
        keep = tl.where((o == i) & (m > 0), 1.0, keep)
        rem = tl.where(o == i, -2.0, rem)
    eye = tl.where(o[:, None] == o[None, :], 1.0, 0.0)
    A = tl.load(G + b * M * M + o[:, None] * M + o[None, :]) * keep[:, None] * keep[None, :]
    A = A + eye * tl.where(keep > 0, lam, 1.0)[:, None]
    r = s * keep
    for i in range(M):
        e = tl.where(o == i, 1.0, 0.0)
        row = tl.sum(A * e[:, None], 0)
        d = tl.sum(row * e, 0)
        row = row / d
        x = tl.sum(r * e, 0) / d
        col = tl.sum(A * e[None, :], 1) * (1.0 - e)
        A = tl.where(e[:, None] > 0, row[None, :], A - col[:, None] * row[None, :])
        r = tl.where(e > 0, x, r - col * x)
    tl.store(OUT + b * M + o, r)


def pick(s, ok, G, lam, k):
    out = torch.empty_like(s)
    _pick[(s.shape[0],)](s, ok.to(torch.uint8), G, out, float(lam), M=s.shape[1], K=min(k, s.shape[1]))
    return out


@triton.jit
def _kvfix(DK, DV, KB, VB, DEP, SET, POS, C, S, TY, n, B, NKV, T, sl, sd, sb, sh, HD: tl.constexpr, BD: tl.constexpr, IL: tl.constexpr):
    q = tl.program_id(0)
    l = tl.program_id(1)
    h = q % NKV
    b = (q // NKV) % B
    i = q // (NKV * B)
    o = tl.arange(0, BD)
    m = o < HD
    p = tl.load(POS + b).to(tl.int64)
    if IL:
        od = o ^ 1
        sg = tl.where(o % 2 == 0, -1.0, 1.0)
    else:
        od = (o + HD // 2) % HD
        sg = tl.where(o < HD // 2, -1.0, 1.0)
    at = ((l.to(tl.int64) * n + i) * B + b) * NKV + h
    r = (tl.load(TY + l).to(tl.int64) * T + p) * HD
    k = tl.load(DK + at * HD + o, mask=m, other=0.0)
    k = _r(k * tl.load(C + r + o, mask=m, other=0.0).to(tl.float32) + sg * tl.load(DK + at * HD + od, mask=m, other=0.0) * tl.load(S + r + o, mask=m, other=0.0).to(tl.float32))
    v = _r(tl.load(DV + at * HD + o, mask=m, other=0.0))
    w = l.to(tl.int64) * sl + tl.load(DEP + i).to(tl.int64) * sd + b.to(tl.int64) * sb + h.to(tl.int64) * sh + p * HD
    if (l > 0) | (tl.load(SET + i) == 0):
        k = k + tl.load(KB + w + o, mask=m, other=0.0).to(tl.float32)
        v = v + tl.load(VB + w + o, mask=m, other=0.0).to(tl.float32)
    tl.store(KB + w + o, k.to(tl.bfloat16), mask=m)
    tl.store(VB + w + o, v.to(tl.bfloat16), mask=m)


def kvfix(dK, dV, Kb, Vb, dep, first, pos, cos, sin, ty, il):
    """dK, dV [L,n,B,nkv,hd] fp32 contiguous, before RoPE; Kb, Vb [L,P,B,nkv,T,hd]; dep, first [n] int32; cos, sin [types,T,hd]"""
    L, n, B, nkv, hd = dK.shape
    _kvfix[(n * B * nkv, L)](dK, dV, Kb, Vb, dep, first, pos, cos, sin, ty, n, B, nkv, cos.shape[1], Kb.stride(0), Kb.stride(1), Kb.stride(2), Kb.stride(3), HD=hd, BD=p2(hd), IL=il, num_warps=1)
