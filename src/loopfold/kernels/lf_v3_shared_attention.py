"""lf_v3 S2: shared-history multi-lane decode attention (Triton, split-K flash decoding + exact self-term merge).

For one layer, the W lanes (and the g = nH / nkv query heads of a GQA group) that read the SAME history bank are the
query rows of one program per (batch row, kv head, key split): each K/V tile of the shared history is loaded once and
used by all W*g rows. Masks are computed from pos[b] (history = positions lo..pos[b]-1, lo = pos-win+1 for a sliding
window), no bias tensor exists. A second kernel combines the splits and merges each lane's OWN current key/value:
  m = max(m_hist, s_self);  out = (sum_s e^{m_s-m} acc_s + e^{s_self-m} v_self) / (sum_s e^{m_s-m} l_s + e^{s_self-m})
Inputs keep the engine layout (no copies): q [W,B,nH,hd], k/v [W,B,nkv,hd], Kh/Vh [B,nkv,T,hd] -> out [W,B,nH,hd].
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, POS, ACC, ML,
             sq_w, sq_b, sq_h, sk_b, sk_h, sk_t, sv_b, sv_h, sv_t,
             NKV, G, M, HD, CHUNK, WIN, scale,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    ns = tl.num_programs(1)
    b = (bh // NKV).to(tl.int64)  # int64: b * stride_b exceeds 2**31 at large B x T (Huginn B128 ctx3072)
    h = (bh % NKV).to(tl.int64)
    p = tl.load(POS + b)
    lo = 0
    if WIN > 0:
        lo = tl.maximum(p - WIN + 1, 0)
    start = tl.maximum(s * CHUNK, lo)
    end = tl.minimum(s * CHUNK + CHUNK, p)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    w = offs_m // G
    gi = offs_m % G
    qmask = (offs_m[:, None] < M) & (offs_d[None, :] < HD)
    q = tl.load(Q + w[:, None] * sq_w + b * sq_b + (h * G + gi)[:, None] * sq_h + offs_d[None, :], mask=qmask, other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    for n0 in range(start, end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        nm = offs_n < end
        k = tl.load(K + b * sk_b + h * sk_h + offs_n[None, :] * sk_t + offs_d[:, None], mask=nm[None, :] & (offs_d[:, None] < HD), other=0.0)
        qk = tl.dot(q, k) * scale
        qk = tl.where(nm[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        pr = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(pr, 1)
        v = tl.load(V + b * sv_b + h * sv_h + offs_n[:, None] * sv_t + offs_d[None, :], mask=nm[:, None] & (offs_d[None, :] < HD), other=0.0)
        acc = acc * alpha[:, None] + tl.dot(pr.to(v.dtype), v)
        m_i = m_new
    base = (bh * ns + s) * BLOCK_M
    tl.store(ACC + (base + offs_m)[:, None] * BLOCK_D + offs_d[None, :], acc)
    tl.store(ML + (base + offs_m) * 2, m_i)
    tl.store(ML + (base + offs_m) * 2 + 1, l_i)


@triton.jit
def _combine(Q, KS, VS, ACC, ML, OUT,
             sq_w, sq_b, sq_h, sks_w, sks_b, sks_h, svs_w, svs_b, svs_h, so_w, so_b, so_h,
             NKV, G, M, HD, NS, scale,
             BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    bh = tl.program_id(0)
    b = (bh // NKV).to(tl.int64)  # int64: b * stride_b exceeds 2**31 at large B x T (Huginn B128 ctx3072)
    h = (bh % NKV).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    w = offs_m // G
    gi = offs_m % G
    rm = offs_m < M
    dm = offs_d < HD
    q = tl.load(Q + w[:, None] * sq_w + b * sq_b + (h * G + gi)[:, None] * sq_h + offs_d[None, :], mask=rm[:, None] & dm[None, :], other=0.0).to(tl.float32)
    ks = tl.load(KS + w[:, None] * sks_w + b * sks_b + h * sks_h + offs_d[None, :], mask=rm[:, None] & dm[None, :], other=0.0).to(tl.float32)
    vs = tl.load(VS + w[:, None] * svs_w + b * svs_b + h * svs_h + offs_d[None, :], mask=rm[:, None] & dm[None, :], other=0.0).to(tl.float32)
    s_self = tl.sum(q * ks, 1) * scale
    m = s_self
    for s in range(0, NS):
        ms = tl.load(ML + ((bh * NS + s) * BLOCK_M + offs_m) * 2)
        m = tl.maximum(m, ms)
    num = vs * tl.exp(s_self - m)[:, None]
    den = tl.exp(s_self - m)
    for s in range(0, NS):
        base = (bh * NS + s) * BLOCK_M
        ms = tl.load(ML + (base + offs_m) * 2)
        ls = tl.load(ML + (base + offs_m) * 2 + 1)
        c = tl.exp(ms - m)
        a = tl.load(ACC + (base + offs_m)[:, None] * BLOCK_D + offs_d[None, :])
        num += a * c[:, None]
        den += ls * c
    o = num / den[:, None]
    tl.store(OUT + w[:, None] * so_w + b * so_b + (h * G + gi)[:, None] * so_h + offs_d[None, :], o.to(OUT.dtype.element_ty),
             mask=rm[:, None] & dm[None, :])


def _p2(x):
    return 1 << max(0, int(math.ceil(math.log2(max(1, x)))))


def shared_attention_triton(q, k, v, Kh, Vh, pos, kmax, scale, win=None, block_n=64, target_programs=528):
    """q [W,B,nH,hd], k/v [W,B,nkv,hd] (any strides, last dim contiguous), Kh/Vh [B,nkv,T,hd], pos [B] int -> [W,B,nH,hd]"""
    W, B, nH, hd = q.shape
    nkv = k.shape[2]
    G = nH // nkv
    M = W * G
    BM = max(16, _p2(M))
    BD = max(16, _p2(hd))
    assert BM <= 128, "too many lanes x query heads for one tile"
    nblk = max(1, (kmax + block_n - 1) // block_n)
    ns = max(1, min(nblk, (target_programs + B * nkv - 1) // (B * nkv)))
    chunk = ((nblk + ns - 1) // ns) * block_n
    ns = (kmax + chunk - 1) // chunk
    acc = torch.empty(B * nkv * ns * BM * BD, dtype=torch.float32, device=q.device)
    ml = torch.empty(B * nkv * ns * BM * 2, dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    pos32 = pos.to(torch.int32)
    _partial[(B * nkv, ns)](q, Kh, Vh, pos32, acc, ml,
                            q.stride(0), q.stride(1), q.stride(2), Kh.stride(0), Kh.stride(1), Kh.stride(2),
                            Vh.stride(0), Vh.stride(1), Vh.stride(2),
                            nkv, G, M, hd, chunk, int(win or 0), float(scale),
                            BLOCK_M=BM, BLOCK_N=block_n, BLOCK_D=BD, num_warps=4)
    _combine[(B * nkv,)](q, k, v, acc, ml, out,
                         q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                         v.stride(0), v.stride(1), v.stride(2),
                         out.stride(0), out.stride(1), out.stride(2),
                         nkv, G, M, hd, ns, float(scale), BLOCK_M=BM, BLOCK_D=BD, num_warps=4)
    return out
