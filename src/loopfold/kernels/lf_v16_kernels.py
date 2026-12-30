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


@triton.jit
def _c(x, lo, hi):
    return tl.minimum(tl.maximum(x, lo), hi)


@triton.jit
def _t(s, SM, IS, W, i):
    """one standardized, clipped scalar times its weight"""
    return tl.load(W + 1 + i) * _c((s - tl.load(SM + i)) * tl.load(IS + i), -3.0, 3.0)


@triton.jit
def _hobs(ZP, X, Y, Y0, X1, LA, LM, B1, B0, SM, IS, W, PHI, OUT, H, F5: tl.constexpr, BD: tl.constexpr):
    """one lane of one request: phi = [d, u, e1 (, la, lm)] for the map, and the state-dependent gain b(s) from the observable scalars -> OUT = [bs, -bs du / uu]"""
    b = tl.program_id(0)
    dd, uu, ee, aa, xx, yy, vv, bb = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    du, ed, eu, dy, ub, au, ve = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    at, F = b * H, 5 if F5 else 3
    for i in range(0, H, BD):
        o = i + tl.arange(0, BD)
        m = o < H
        x, y, bk = tl.load(X + at + o, mask=m, other=0.0), tl.load(Y + at + o, mask=m, other=0.0), tl.load(B0 + at + o, mask=m, other=0.0)
        d = tl.load(ZP + at + o, mask=m, other=0.0) - x
        u = y - x
        e = tl.load(Y0 + at + o, mask=m, other=0.0) - tl.load(X1 + at + o, mask=m, other=0.0)
        a = tl.load(LA + at + o, mask=m, other=0.0)
        v = bk - tl.load(B1 + at + o, mask=m, other=0.0)
        p = PHI + at * F + o
        tl.store(p, d, mask=m)
        tl.store(p + H, u, mask=m)
        tl.store(p + 2 * H, e, mask=m)
        if F5:
            tl.store(p + 3 * H, a, mask=m)
            tl.store(p + 4 * H, tl.load(LM + at + o, mask=m, other=0.0), mask=m)
        dd += tl.sum(d * d)
        uu += tl.sum(u * u)
        ee += tl.sum(e * e)
        aa += tl.sum(a * a)
        xx += tl.sum(x * x)
        yy += tl.sum(y * y)
        vv += tl.sum(v * v)
        bb += tl.sum(bk * bk)
        du += tl.sum(d * u)
        ed += tl.sum(e * d)
        eu += tl.sum(e * u)
        dy += tl.sum(d * y)
        ub += tl.sum(u * bk)
        au += tl.sum(a * u)
        ve += tl.sum(v * e)
    nd, nu, ne, na = tl.maximum(tl.sqrt(dd), 1e-9), tl.maximum(tl.sqrt(uu), 1e-9), tl.maximum(tl.sqrt(ee), 1e-9), tl.maximum(tl.sqrt(aa), 1e-9)
    nx, ny, nv, nb = tl.maximum(tl.sqrt(xx), 1e-9), tl.maximum(tl.sqrt(yy), 1e-9), tl.maximum(tl.sqrt(vv), 1e-9), tl.maximum(tl.sqrt(bb), 1e-9)
    g = tl.load(W)
    g += _t(tl.log(_c(nd / nx, 1e-4, 1e4)), SM, IS, W, 0)
    g += _t(tl.log(_c(nu / nx, 1e-4, 1e4)), SM, IS, W, 1)
    g += _t(tl.log(_c(ne / nv, 1e-4, 1e4)), SM, IS, W, 2)
    g += _t(tl.log(_c(ny / nx, 1e-4, 1e4)), SM, IS, W, 3)
    g += _t(tl.log(_c(nv / nb, 1e-4, 1e4)), SM, IS, W, 4)
    g += _t(tl.log(_c(na / nu, 1e-4, 1e4)), SM, IS, W, 5)
    g += _t(du / (nd * nu), SM, IS, W, 6)
    g += _t(ed / (ne * nd), SM, IS, W, 7)
    g += _t(eu / (ne * nu), SM, IS, W, 8)
    g += _t(dy / (nd * ny), SM, IS, W, 9)
    g += _t(ub / (nu * nb), SM, IS, W, 10)
    g += _t(au / (na * nu), SM, IS, W, 11)
    g += _t(ve / (nv * ne), SM, IS, W, 12)
    tl.store(OUT + 2 * b, g)
    tl.store(OUT + 2 * b + 1, -g * du / tl.maximum(uu, 1e-12))


def hobs(zp, x, y, y0, x1, la, lm, b1, b0, sm, is_, w, F5):
    """sm, is_ [13] in the order ratios d/x u/x e/v y/x v/b a/u, cosines du ed eu dy ub au ve; w [14], constant first"""
    B, H = x.shape
    phi, out = torch.empty(B, (5 if F5 else 3) * H, device=x.device), torch.empty(B, 2, device=x.device)
    _hobs[(B,)](zp, x, y, y0, x1, la, lm, b1, b0, sm, is_, w, phi, out, H, F5=F5, BD=1024, num_warps=8)
    return phi, out


@triton.jit
def _pout(R, BS, J, BE, IG, OUT, H, B, HJ: tl.constexpr, NR: tl.constexpr, BD: tl.constexpr):
    """new depth k of request b: p = b + R (+ beta J), then the length of b in the metric IG"""
    k = tl.program_id(0)
    b = tl.program_id(1)
    pp, bb = 0.0, 0.0
    be = tl.load(BE + k) if HJ else 0.0
    for i in range(0, H, BD):
        o = i + tl.arange(0, BD)
        m = o < H
        q = tl.load(BS + b * H + o, mask=m, other=0.0)
        p = q + tl.load(R + (k * B + b) * H + o, mask=m, other=0.0)
        if HJ:
            p += be * tl.load(J + (k * B + b) * H + o, mask=m, other=0.0)
        tl.store(OUT + (k * B + b) * H + o, p, mask=m)
        if NR:
            g = tl.load(IG + o, mask=m, other=0.0)
            pp += tl.sum(p * p * g)
            bb += tl.sum(q * q * g)
    if NR:
        s = tl.sqrt(bb / tl.maximum(pp, 1e-30))
        for i in range(0, H, BD):
            o = i + tl.arange(0, BD)
            m = o < H
            tl.store(OUT + (k * B + b) * H + o, s * tl.load(OUT + (k * B + b) * H + o, mask=m, other=0.0), mask=m)


def pout(r, b, J, be, ig, nr):
    """r, J [n,B,H] contiguous, b [B,H], be [n] -> [n,B,H]"""
    n, B, H = r.shape
    out = torch.empty_like(r)
    _pout[(n, B)](r, b, r if J is None else J, ig if be is None else be, ig, out, H, B, HJ=J is not None, NR=nr, BD=1024, num_warps=8)
    return out
