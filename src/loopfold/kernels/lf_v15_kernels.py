"""lf_v15 fused decode kernels (Triton): the glue between the GEMMs of one decoder layer, for N = lanes x rows single-token queries.
Every rounding step of the native modules is kept (norms in FP32, results and residual sums rounded to BF16 where the native code rounds).
  resnorm  end of one branch + residual + the norm in front of the next branch           mode 0 Ouro, 1 Huginn, 2 Dory, 3 / 4 only the RMS / L2 norm (first layer)
  attn     split-K attention of N queries, each reading ITS bank (depth dep[w]) below ITS position; rotary embedding applied inside. The key range is divided
           by the real position at run time, so one captured CUDA graph is valid and balanced for every context length
  merge    joins the splits with each query's own key / value and writes that key / value to scratch slot wdep[w]
  act      gated activation;  gate  Dory's output gate + norm;  commit  scratch -> banks at pos
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _r(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _norm(x, n, eps, L2: tl.constexpr):
    s = tl.sum(x * x, 0)
    if not L2:
        s = s / n
    return _r(x * (1.0 / tl.sqrt(s + eps)))


@triton.jit
def _resnorm(U, F, WA, WB, OH, OX, SUM, H, eps, MODE: tl.constexpr, ACC: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * H
    o = tl.arange(0, BH)
    m = o < H
    u = tl.load(U + r + o, mask=m, other=0.0).to(tl.float32)
    if MODE >= 3:
        h = u
    else:
        f = tl.load(F + r + o, mask=m, other=0.0).to(tl.float32)
        wa = tl.load(WA + o, mask=m, other=0.0).to(tl.float32)
        if MODE == 0:
            a = _r(_norm(f, H, eps, False) * wa)
            if ACC:
                tl.store(SUM + r + o, tl.load(SUM + r + o, mask=m, other=0.0) + a, mask=m)
            h = _r(u + a)
        elif MODE == 1:
            if ACC:
                tl.store(SUM + r + o, tl.load(SUM + r + o, mask=m, other=0.0) + f, mask=m)
            h = _r(_norm(_r(f + u), H, eps, False) * wa)
        else:
            a = _norm(f, H, eps, True)
            if ACC:
                tl.store(SUM + r + o, tl.load(SUM + r + o, mask=m, other=0.0) + a, mask=m)
            h = _r(u + _r(wa * _r(a - u)))
        tl.store(OH + r + o, h.to(tl.bfloat16), mask=m)
    if MODE == 2 or MODE == 4:
        x = _norm(h, H, eps, True)
    else:
        wb = tl.load(WB + o, mask=m, other=0.0).to(tl.float32)
        x = _r(_norm(h, H, eps, False) * wb)
    tl.store(OX + r + o, x.to(tl.bfloat16), mask=m)


@triton.jit
def _q(QKV, off, C, S, p, o, od, sg, BIAS, bo, SC, so, HD, NORM: tl.constexpr, IL: tl.constexpr, HASB: tl.constexpr, SCALE: tl.constexpr):
    """one or more rotated query / key rows. off [G,1] element offsets; od partner element, sg its sign"""
    x = tl.load(QKV + off + o[None, :], mask=o[None, :] < HD, other=0.0).to(tl.float32)
    y = tl.load(QKV + off + od[None, :], mask=o[None, :] < HD, other=0.0).to(tl.float32)
    if HASB:
        x = _r(x + tl.load(BIAS + bo + o[None, :], mask=o[None, :] < HD, other=0.0).to(tl.float32))
        y = _r(y + tl.load(BIAS + bo + od[None, :], mask=o[None, :] < HD, other=0.0).to(tl.float32))
    if NORM:
        f = 1.0 / tl.sqrt(tl.sum(x * x, 1) + 1e-6)
        x = _r(x * f[:, None])
        y = _r(y * f[:, None])
    c = tl.load(C + p * HD + o, mask=o < HD, other=0.0)[None, :].to(tl.float32)
    s = tl.load(S + p * HD + o, mask=o < HD, other=0.0)[None, :].to(tl.float32)
    if IL:
        z = _r(x * c + sg[None, :] * y * s)
    else:
        z = _r(_r(x * c) + _r(sg[None, :] * y * s))
    if SCALE:
        z = _r(z * tl.load(SC + so + o[None, :], mask=o[None, :] < HD, other=0.0).to(tl.float32))
    return z


@triton.jit
def _attn(QKV, KB, VB, DEP, POS, C, S, BIAS, SC, ACC, ML, NQ, B, NKV, st_d, st_b, st_h, NS, WIN, scale, r0,
          PAIR: tl.constexpr, G: tl.constexpr, HD: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr, NORM: tl.constexpr, IL: tl.constexpr, HASB: tl.constexpr, SCALE: tl.constexpr):
    pid = r0 * NKV + tl.program_id(0)
    s = tl.program_id(1)
    r = pid // NKV
    h = pid % NKV
    w = r // B
    b = r % B
    p = tl.load(POS + r).to(tl.int32)
    lo = 0
    if WIN > 0:
        lo = tl.maximum(p - WIN + 1, 0)
    n = p - lo
    chunk = ((n + NS - 1) // NS + BN - 1) // BN * BN
    start = lo + s * chunk
    end = tl.minimum(start + chunk, p)
    o = tl.arange(0, BD)
    if IL:
        od = o ^ 1
        sg = tl.where(o % 2 == 0, -1.0, 1.0)
    else:
        od = (o + HD // 2) % HD
        sg = tl.where(o < HD // 2, -1.0, 1.0)
    g = tl.arange(0, G)[:, None]
    qi = (h * G + g) * HD
    q = _q(QKV, r.to(tl.int64) * NQ + qi, C, S, p, o, od, sg, BIAS, qi, SC, qi, HD, NORM, IL, HASB, SCALE)
    base = tl.load(DEP + w).to(tl.int64) * st_d + b.to(tl.int64) * st_b + h.to(tl.int64) * st_h
    m_i = tl.full([G], float("-inf"), tl.float32)
    l_i = tl.zeros([G], tl.float32)
    acc = tl.zeros([G, BD], tl.float32)
    if PAIR:
        q2 = _q(QKV, (r + B).to(tl.int64) * NQ + qi, C, S, p + 1, o, od, sg, BIAS, qi, SC, qi, HD, NORM, IL, HASB, SCALE)
        m_j = tl.full([G], float("-inf"), tl.float32)
        l_j = tl.zeros([G], tl.float32)
        ac2 = tl.zeros([G, BD], tl.float32)
    for n0 in range(start, end, BN):
        on = n0 + tl.arange(0, BN)
        nm = on < end
        a = base + on[:, None] * HD + o[None, :]
        k = tl.load(KB + a, mask=nm[:, None] & (o[None, :] < HD), other=0.0).to(tl.float32)
        v = tl.load(VB + a, mask=nm[:, None] & (o[None, :] < HD), other=0.0).to(tl.float32)
        if G == 1:
            z = tl.sum(q * k, 1)[None, :] * scale
        else:
            z = tl.sum(q[:, None, :] * k[None, :, :], 2) * scale
        z = tl.where(nm[None, :], z, float("-inf"))
        m2 = tl.maximum(m_i, tl.max(z, 1))
        al = tl.exp(m_i - m2)
        pr = tl.exp(z - m2[:, None])
        l_i = l_i * al + tl.sum(pr, 1)
        if G == 1:
            t = tl.sum(tl.reshape(pr, (BN, 1)) * v, 0)[None, :]
        else:
            t = tl.sum(pr[:, :, None] * v[None, :, :], 1)
        acc = acc * al[:, None] + t
        m_i = m2
        if PAIR:
            if G == 1:
                z = tl.sum(q2 * k, 1)[None, :] * scale
            else:
                z = tl.sum(q2[:, None, :] * k[None, :, :], 2) * scale
            z = tl.where((nm & ((WIN <= 0) | (on > p - WIN + 1)))[None, :], z, float("-inf"))     # the newer token's window starts one key later
            m2 = tl.maximum(m_j, tl.max(z, 1))
            al = tl.exp(m_j - m2)
            pr = tl.exp(z - m2[:, None])
            l_j = l_j * al + tl.sum(pr, 1)
            if G == 1:
                t = tl.sum(tl.reshape(pr, (BN, 1)) * v, 0)[None, :]
            else:
                t = tl.sum(pr[:, :, None] * v[None, :, :], 1)
            ac2 = ac2 * al[:, None] + t
            m_j = m2
    if PAIR:
        e = ((pid + B * NKV) * NS + s) * G + tl.arange(0, G)
        tl.store(ACC + e[:, None] * BD + o[None, :], ac2)
        tl.store(ML + e * 2, m_j)
        tl.store(ML + e * 2 + 1, l_j)
    e = (pid * NS + s) * G + tl.arange(0, G)
    tl.store(ACC + e[:, None] * BD + o[None, :], acc)
    tl.store(ML + e * 2, m_i)
    tl.store(ML + e * 2 + 1, l_i)


@triton.jit
def _merge(QKV, OUT, KS, VS, WDEP, POS, C, S, BIAS, SC, ACC, ML, NQ, B, NKV, NH, scale, wd, wb, wh, wt, r0,
           PEER: tl.constexpr, NS: tl.constexpr, G: tl.constexpr, HD: tl.constexpr, BD: tl.constexpr, NORM: tl.constexpr, IL: tl.constexpr, HASB: tl.constexpr, SCALE: tl.constexpr):
    pid = r0 * NKV + tl.program_id(0)
    r = pid // NKV
    h = pid % NKV
    w = r // B
    b = r % B
    p = tl.load(POS + r).to(tl.int32)
    o = tl.arange(0, BD)
    if IL:
        od = o ^ 1
        sg = tl.where(o % 2 == 0, -1.0, 1.0)
    else:
        od = (o + HD // 2) % HD
        sg = tl.where(o < HD // 2, -1.0, 1.0)
    g = tl.arange(0, G)[:, None]
    qi = (h * G + g) * HD
    R = r.to(tl.int64) * NQ
    q = _q(QKV, R + qi, C, S, p, o, od, sg, BIAS, qi, SC, qi, HD, NORM, IL, HASB, SCALE)
    k0 = tl.zeros([1, 1], tl.int32) + (NH + h) * HD
    k = _q(QKV, R + k0, C, S, p, o, od, sg, BIAS, k0, SC, k0, HD, NORM, IL, HASB, False)
    v = tl.load(QKV + R + (NH + NKV + h) * HD + o, mask=o < HD, other=0.0)
    at = tl.load(WDEP + w).to(tl.int64) * wd + b.to(tl.int64) * wb + h.to(tl.int64) * wh + p.to(tl.int64) * wt
    tl.store(KS + at + o, tl.reshape(k, (BD,)).to(tl.bfloat16), mask=o < HD)
    tl.store(VS + at + o, v, mask=o < HD)
    z = tl.sum(q * k, 1) * scale
    e = tl.arange(0, G)
    m = z
    if PEER:
        new = r >= r0 + B                                         # the older lane has no peer: it reads its own row and drops it (never an address before the buffer)
        Rp = tl.where(new, r - B, r).to(tl.int64) * NQ
        k1 = _q(QKV, Rp + k0, C, S, p - 1, o, od, sg, BIAS, k0, SC, k0, HD, NORM, IL, HASB, False)
        v1 = tl.load(QKV + Rp + (NH + NKV + h) * HD + o, mask=o < HD, other=0.0)
        z1 = tl.where(new, tl.sum(q * k1, 1) * scale, float("-inf"))      # only the newer token sees the older one's new key
        m = tl.maximum(m, z1)
    for s in tl.static_range(NS):
        m = tl.maximum(m, tl.load(ML + ((pid * NS + s) * G + e) * 2))
    c = tl.exp(z - m)
    num = c[:, None] * v.to(tl.float32)[None, :]
    den = c
    if PEER:
        c = tl.exp(z1 - m)
        num += c[:, None] * v1.to(tl.float32)[None, :]
        den += c
    for s in tl.static_range(NS):
        i = (pid * NS + s) * G + e
        c = tl.exp(tl.load(ML + i * 2) - m)
        num += c[:, None] * tl.load(ACC + i[:, None] * BD + o[None, :])
        den += c * tl.load(ML + i * 2 + 1)
    tl.store(OUT + r.to(tl.int64) * NH * HD + qi + o[None, :], (num / den[:, None]).to(tl.bfloat16), mask=o[None, :] < HD)


@triton.jit
def _put(QKV, KB, VB, DEP, POS, C, S, BIAS, NQ, B, NKV, NH, r0, wd, wb, wh,
         HD: tl.constexpr, BD: tl.constexpr, NORM: tl.constexpr, IL: tl.constexpr, HASB: tl.constexpr):
    """key / value of the rows r0.. straight into their bank before any query of the same call reads it (two tokens of one bank in one call)"""
    pid = tl.program_id(0)
    r = r0 + pid // NKV
    h = pid % NKV
    p = tl.load(POS + r).to(tl.int32)
    o = tl.arange(0, BD)
    if IL:
        od = o ^ 1
        sg = tl.where(o % 2 == 0, -1.0, 1.0)
    else:
        od = (o + HD // 2) % HD
        sg = tl.where(o < HD // 2, -1.0, 1.0)
    k0 = tl.zeros([1, 1], tl.int32) + (NH + h) * HD
    R = r.to(tl.int64) * NQ
    k = _q(QKV, R + k0, C, S, p, o, od, sg, BIAS, k0, QKV, k0, HD, NORM, IL, HASB, False)
    v = tl.load(QKV + R + (NH + NKV + h) * HD + o, mask=o < HD, other=0.0)
    at = tl.load(DEP + r // B).to(tl.int64) * wd + (r % B).to(tl.int64) * wb + h.to(tl.int64) * wh + p.to(tl.int64) * HD
    tl.store(KB + at + o, tl.reshape(k, (BD,)).to(tl.bfloat16), mask=o < HD)
    tl.store(VB + at + o, v, mask=o < HD)


@triton.jit
def _act(GU, OUT, SG, SU, F, MODE: tl.constexpr, BF: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BF
    o = j + tl.arange(0, BF)
    m = o < F
    g = tl.load(GU + r * 2 * F + o, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + r * 2 * F + F + o, mask=m, other=0.0).to(tl.float32)
    if MODE == 2:
        g = _r(g * tl.load(SG + o, mask=m, other=0.0).to(tl.float32))
        u = _r(u * tl.load(SU + o, mask=m, other=0.0).to(tl.float32))
    y = _r(_r(g / (1.0 + tl.exp(-g))) * u)
    if MODE == 2:
        y = _norm(y, F, 1e-6, True)
    tl.store(OUT + r * F + o, y.to(tl.bfloat16), mask=m)


@triton.jit
def _gate(Y, QKV, SG, OUT, NQ, GO, H, BH: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BH)
    m = o < H
    y = tl.load(Y + r * H + o, mask=m, other=0.0).to(tl.float32)
    g = _r(tl.load(QKV + r * NQ + GO + o, mask=m, other=0.0).to(tl.float32) * tl.load(SG + o, mask=m, other=0.0).to(tl.float32))
    y = _r(y * _r(1.0 / (1.0 + tl.exp(-g))))
    tl.store(OUT + r * H + o, _norm(y, H, 1e-6, True).to(tl.bfloat16), mask=m)


@triton.jit
def _commit(KS, VS, KB, VB, SRC, POS, P, B, NKV, L, sl, sp, sb, sh, DS, HD: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    l = pid // P
    q = pid % P
    b = tl.program_id(1) // NKV
    h = tl.program_id(1) % NKV
    o = tl.arange(0, BD)
    d = tl.load(SRC + q).to(tl.int64)
    i = (((l * DS + d) * B + b) * NKV + h) * HD
    j = l.to(tl.int64) * sl + q.to(tl.int64) * sp + b.to(tl.int64) * sb + h.to(tl.int64) * sh + tl.load(POS + b).to(tl.int64) * HD
    tl.store(KB + j + o, tl.load(KS + i + o, mask=o < HD, other=0.0), mask=o < HD)
    tl.store(VB + j + o, tl.load(VS + i + o, mask=o < HD, other=0.0), mask=o < HD)


def p2(x):
    return 1 << (int(x) - 1).bit_length()


def resnorm(u, f, wa, wb, oh, ox, mode, eps=1e-6, acc=None):
    N, H = u.shape
    _resnorm[(N,)](u, u if f is None else f, u if wa is None else wa, u if wb is None else wb, oh, ox, u if acc is None else acc, H, eps, MODE=mode, ACC=acc is not None, BH=p2(H), num_warps=4 if H <= 2048 else 8)


def act(gu, out, sg, su, dory):
    N, F = out.shape
    bf = p2(F) if dory else 1024
    _act[(N, 1 if dory else (F + bf - 1) // bf)](gu, out, gu if sg is None else sg, gu if su is None else su, F, MODE=2 if dory else 0, BF=bf, num_warps=8 if dory else 4)


def gate(y, qkv, sg, out, go):
    _gate[(y.shape[0],)](y, qkv, sg, out, qkv.shape[1], go, y.shape[1], BH=p2(y.shape[1]), num_warps=8)


def splits(N, nkv, target=3584, cap=32):
    """key splits per query head: about 3584 programs in all (scripts/lf_v15_micro.py: within 10 % of the best measured setting for the three head layouts)"""
    return max(1, min(cap, 1 << max(0, (target // (N * nkv)).bit_length() - 1)))


def attention(qkv, Kb, Vb, Ks, Vs, dep, wdep, pos, cos, sin, B, nh, nkv, hd, scale, win, out, bias=None, sc=None, norm=False, il=False, ns=None, bn=None, nw=None, put=None, pair=False):
    """qkv [N, (nh + 2 nkv) hd (+..)], Kb, Vb [P,B,nkv,T,hd], dep [W] bank read, pos [N], cos, sin [T,hd] -> out [N, nh hd].
    Own keys / values go to scratch Ks, Vs [D',B,nkv,hd] slot wdep[w];  Ks None: into bank dep[w] at pos (after the reads).  put = w0: lanes w0.. write their bank before the reads.
    pair: the last two lanes are tokens t - 1 and t of the same depth: one pass over the shared history serves both, token t also sees the key / value lane t - 1 has just made"""
    N, G = qkv.shape[0], nh // nkv
    n1 = N - 2 * B if pair else N
    n2 = ns or splits(B, nkv)                                       # a pair is one program group per head and split
    ns = ns or splits(max(n1, 1), nkv)
    n2 = max(ns, n2) if pair else ns
    acc = torch.empty(N * nkv * n2 * G * p2(hd), dtype=torch.float32, device=qkv.device)
    ml = torch.empty(N * nkv * n2 * G * 2, dtype=torch.float32, device=qkv.device)
    b, s = qkv if bias is None else bias, qkv if sc is None else sc
    kw = dict(G=G, HD=hd, BD=p2(hd), NORM=norm, IL=il, HASB=bias is not None, SCALE=sc is not None)
    st = (Kb.stride(0), Kb.stride(1), Kb.stride(2)) if Kb.dim() == 5 else (0, Kb.stride(0), Kb.stride(1))
    if put is not None:
        w0, w1 = put
        _put[((w1 - w0) * B * nkv,)](qkv, Kb, Vb, dep, pos, cos, sin, b, qkv.shape[1], B, nkv, nh, w0 * B, *st, num_warps=1, **{k: kw[k] for k in ("HD", "BD", "NORM", "IL", "HASB")})
    W = dict(num_warps=nw or (2 if G > 1 and N <= 4 else 1))
    ar = lambda k: (qkv, Kb, Vb, dep, pos, cos, sin, b, s, acc, ml, qkv.shape[1], B, nkv, *st, k, int(win or 0), float(scale))  # noqa: E731
    if n1:
        _attn[(n1 * nkv, ns)](*ar(ns), 0, PAIR=0, BN=bn or 8, **W, **kw)
    if pair:
        _attn[(B * nkv, n2)](*ar(n2), n1, PAIR=1, BN=bn or 8, **W, **kw)
    if Ks is None:
        Ks, Vs, wdep, wt = Kb, Vb, dep, (*st, hd)
    else:
        wt = (B * nkv * hd, nkv * hd, hd, 0)
    ar = (qkv, out, Ks, Vs, wdep, pos, cos, sin, b, s, acc, ml, qkv.shape[1], B, nkv, nh, float(scale), *wt)
    if n1:
        _merge[(n1 * nkv,)](*ar, 0, PEER=0, NS=ns, num_warps=2 if G == 1 else 4, **kw)
    if pair:
        _merge[(2 * B * nkv,)](*ar, n1, PEER=1, NS=n2, num_warps=2 if G == 1 else 4, **kw)


def commit(Ks, Vs, Kb, Vb, src, pos):
    L, P, B, nkv, T, hd = Kb.shape
    _commit[(L * P, B * nkv)](Ks, Vs, Kb, Vb, src, pos, P, B, nkv, L, Kb.stride(0), Kb.stride(1), Kb.stride(2), Kb.stride(3), Ks.shape[1], HD=hd, BD=p2(hd), num_warps=1)
