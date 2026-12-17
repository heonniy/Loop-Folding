"""lf_v3 physical shared-KV engine (docs/LF_V3_INFORMATION_AWARE_CORRECTION_SYSTEM_H200.md sections 2 and 5, S1/S2).

A depth -> bank map m (zero-based depths, e.g. Huginn [31]*32, Ouro [0,3,3,3], Dory [3]*4) defines which committed
recurrent history every loop reads. Only the P distinct source depths are stored:

  Kb, Vb [L, P, B, nkv, T, hd]   persistent banks; bank p holds the committed K/V of depth src[p] at every past position
  Ks, Vs [L, D, B, nkv, hd]      current-token scratch: the K/V of the latest evaluation of every depth (lane-specific)

During a token, a lane of depth i attends to positions < pos of bank bidx[i] (history, read-only) plus its OWN current
key/value (the exact self term). Lanes are never given another lane's current K/V. After the token, commit() writes
bank p at pos from scratch[src[p]] (optionally a corrected value). Pre/post (prelude/coda, Dory input/output) banks stay
one per layer exactly as in the native model. The logical reference (lf_v2 Rig + 'share:<map>' commit) keeps D banks and
overwrites them with the mapped values; both give the same math (tests/test_lf_v3_engine.py).

Attention for a grouped call (W lanes x B rows): the lanes that read the same bank are folded into the query rows of ONE
attention over the shared history (GQA groups too: q [B, nkv, W*g, hd]), so every K/V tile is loaded once for all lanes.
The history part returns its log-sum-exp; the self term is merged exactly (split softmax):
  m = max(lse, s_self);  out = (e^{lse-m} o_hist + e^{s_self-m} v_self) / (e^{lse-m} + e^{s_self-m})
impl: 'fused' = aten memory-efficient attention with LSE (one fused kernel), 'triton' = lf_v3 split-K shared-history
      kernel (kernels/lf_v3_shared_attention.py), 'math' = explicit FP32 reference,
'gather' = S1 without S2: the shared history is materialised per lane (temporary copy) and the native SDPA path is used.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from .engine import Ctx, Engine, _Shim

NEG = float("-inf")


def parse_map(s, D: int, fam: str = ""):
    """'full' | 'last' | 'first_last' | 'primary' | '0_3_3_3' -> list of length D"""
    if s == "primary":
        s = {"huginn": "last", "ouro": "0_3_3_3", "dory": "last"}[fam]
    if s == "full":
        return list(range(D))
    if s == "last":
        return [D - 1] * D
    if s == "first_last":
        return [0] + [D - 1] * (D - 1)
    m = [int(x) for x in s.split("_")]
    assert len(m) == D and all(0 <= x < D for x in m), s
    return m


# ------------------------------------------------------------------------------------------------- attention
def _merge_self(o_h, lse, q, k_s, v_s, scale):
    """o_h [B,nkv,M,hd] normalised history output, lse [B,nkv,M] (natural log), q [B,nkv,M,hd]; k_s, v_s [B,nkv,M,hd]
    (self key/value broadcast to the query rows) -> [B,nkv,M,hd] float"""
    s = (q.float() * k_s.float()).sum(-1) * scale
    m = torch.maximum(lse, s)
    a = torch.exp(lse - m)
    c = torch.exp(s - m)
    o = torch.where((a > 0)[..., None], o_h.float(), torch.zeros((), device=o_h.device)) * a[..., None] + v_s.float() * c[..., None]
    return o / (a + c)[..., None]


def hist_bias(pos, kmax, win, dtype, device, pad=16):
    """additive bias [B,1,1,kp] (kp = kmax padded to a multiple of 16): 0 for history positions < pos[b] (and inside the
    sliding window), -inf elsewhere. The current position itself is excluded (it is the self term)."""
    kp = ((kmax + pad - 1) // pad) * pad
    kk = torch.arange(kp, device=device)[None, :]
    p = pos[:, None]
    ok = (kk < p) & (kk < kmax)
    if win is not None:
        ok = ok & (kk > p - win)  # native window: key positions p-win+1 .. p (the self term is p)
    b = torch.zeros(ok.shape, dtype=dtype, device=device).masked_fill(~ok, NEG)
    return b[:, None, None, :kmax], ok


def shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=None, impl="fused", qh=None, vA=None, vb=None):
    """q [W,B,nH,hd]; k, v [W,B,nkv,hd] (each lane's own current key/value, post-RoPE); Kh, Vh [B,nkv,T,hd] the shared
    history bank; pos [B] current positions (history = positions < pos). -> [W,B,nH,hd] in q.dtype
    bank adapter (optional): qh [W,B,nH,hd] query used for the HISTORY scores only (key-side map folded into the query),
    vA [W,nkv,hd,hd], vb [W,nkv,hd]: the history value mix is replaced by vA @ o_hist + vb (value-side map; the history
    weights sum to one, so this equals attending to the mapped values). The lane's own key / value are never mapped."""
    W, B, nH, hd = q.shape
    nkv = k.shape[2]
    g = nH // nkv
    adapt = qh is not None or vA is not None
    if adapt and impl == "triton":
        impl = "fused"
    if impl == "triton":  # S2 kernel: masks from pos, no bias / no q re-layout, split-K + exact self merge
        from .kernels.lf_v3_shared_attention import shared_attention_triton
        return shared_attention_triton(q, k, v, Kh, Vh, pos, kmax, scale, win=win)
    q2 = q.view(W, B, nkv, g, hd).permute(1, 2, 0, 3, 4).reshape(B, nkv, W * g, hd)
    q2h = q2 if qh is None else qh.view(W, B, nkv, g, hd).permute(1, 2, 0, 3, 4).reshape(B, nkv, W * g, hd)

    def vmap(oh):  # [B,nkv,W*g,hd] fp32
        if vA is None:
            return oh
        o5 = oh.float().reshape(B, nkv, W, g, hd)
        return torch.einsum("whde,bhwge->bhwgd", vA.float(), o5).add(vb.float().permute(1, 0, 2)[None, :, :, None]).reshape(B, nkv, W * g, hd)
    ks = k.permute(1, 2, 0, 3)[:, :, :, None].expand(B, nkv, W, g, hd).reshape(B, nkv, W * g, hd)
    vs = v.permute(1, 2, 0, 3)[:, :, :, None].expand(B, nkv, W, g, hd).reshape(B, nkv, W * g, hd)
    if impl == "math":
        _, ok = hist_bias(pos, kmax, win, torch.float32, q.device)
        S = torch.einsum("bhmd,bhtd->bhmt", q2h.float(), Kh[:, :, :kmax].float()) * scale
        S = S.masked_fill(~ok[:, None, None, :kmax], NEG)
        s = (q2.float() * ks.float()).sum(-1, keepdim=True) * scale
        P = torch.softmax(torch.cat([S, s], -1), -1)
        ph = P[..., :-1].sum(-1, keepdim=True)
        oh = torch.einsum("bhmt,bhtd->bhmd", P[..., :-1], Vh[:, :, :kmax].float()) / ph.clamp_min(1e-30)
        o = ph * vmap(oh) + P[..., -1:] * vs.float()
    else:
        bias, ok = hist_bias(pos, kmax, win, q.dtype, q.device)
        out = torch.ops.aten._scaled_dot_product_efficient_attention(
            q2h.contiguous(), Kh[:, :, :kmax], Vh[:, :, :kmax], bias.expand(B, nkv, W * g, kmax), True, 0.0, False, scale=scale)
        # rows without any visible history: the kernel reports lse 0 / output 0; the history weight must be exactly 0
        o_h, lse = out[0], out[1][:, :, :W * g].float().masked_fill(~ok.any(-1)[:, None, None], NEG)
        if vA is not None:
            o_h = vmap(o_h)
        o = _merge_self(o_h, lse, q2, ks, vs, scale)
    return o.to(q.dtype).view(B, nkv, W, g, hd).permute(2, 0, 1, 3, 4).reshape(W, B, nH, hd)


# ------------------------------------------------------------------------------------------------- engine
class _PShim(_Shim):
    """routes core-layer cache updates of Ouro / Dory to the physical banks; pre/post layers use the native path"""

    def update(self, k, v, idx, *args, **kwargs):
        idx = int(idx)
        e = self.eng
        if e.fam == "ouro":
            l, i = idx % e.L, idx // e.L
        elif idx >= 10000:
            i, l = idx // 10000 - 1, idx % 10000 - e.n_pre
        else:
            e._pend = None
            return super().update(k, v, idx, *args, **kwargs)
        return e._core_update(l, i, k, v, self.ctx)


_ACTIVE = []  # engines whose pending core attention the registered attention function serves


def _attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
    """registered as attention implementation 'lfv3': physical shared-history attention for core layers of a PhysEngine
    (pending request set by _PShim.update), the native SDPA path for everything else"""
    for e in _ACTIVE:
        if e._pend is not None:
            out = e._core_attention(query, key, value, scaling, sliding_window)
            e._pend = None
            return out, None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                  sliding_window=sliding_window, **kw)


def _register():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    try:
        ALL_ATTENTION_FUNCTIONS["lfv3"] = _attn_fn
    except TypeError:
        ALL_ATTENTION_FUNCTIONS.register("lfv3", _attn_fn)


class PhysEngine(Engine):
    """Engine with P physical recurrent banks (see module docstring). B rows, T positions, D loops."""

    def __init__(self, spec, model, B: int, T: int, D: int, bank_map, device="cuda", impl="fused"):
        self.spec, self.m, self.fam, self.B, self.T, self.D = spec, model, spec.family, B, T, D
        self.depth, self.dev, self.impl = D, device, impl
        dt = next(model.parameters()).dtype
        self.dtype = dt
        c = model.config
        if self.fam == "ouro":
            self.L, self.n_pre, self.n_post = c.num_hidden_layers, 0, 0
            nkv, hd, self.H, nh = c.num_key_value_heads, c.head_dim, c.hidden_size, c.num_attention_heads
            self.windows = {"full": None}
        elif self.fam == "huginn":
            self.L, self.n_pre, self.n_post = c.n_layers_in_recurrent_block, c.n_layers_in_prelude, c.n_layers_in_coda
            nkv, hd, self.H, nh = c.num_key_value_heads, c.n_embd // c.num_attention_heads, c.n_embd, c.num_attention_heads
            import sys
            self.rope = sys.modules[type(model).__module__].apply_rotary_emb_complex_like
            assert T <= model.freqs_cis.shape[1]
            self.windows = {"full": None}
        else:
            self.L, self.n_pre, self.n_post = c.n_recurrent_layers, c.n_input_layers, c.n_output_layers
            nkv, hd, self.H, nh = c.num_key_value_heads, c.head_dim, c.hidden_size, c.num_attention_heads
            self.windows = {"full": None, "sliding_attention": c.sliding_window, "full_attention": None}
            lt = c.layer_types[self.n_pre:self.n_pre + self.L]
            self.lwin = [c.sliding_window if t == "sliding_attention" else None for t in lt]
        if self.fam != "dory":
            self.lwin = [None] * self.L
        self.nkv, self.hd, self.nh = nkv, hd, nh
        self.map = list(bank_map)
        assert len(self.map) == D
        self.src = sorted(set(self.map))      # bank p stores the committed K/V of depth src[p]
        self.bidx = [self.src.index(x) for x in self.map]
        self.P = len(self.src)
        self._srct = torch.tensor(self.src, device=device)
        self._ar = torch.arange(B, device=device)
        mk = lambda *s: torch.empty(*s, nkv, T, hd, dtype=dt, device=device)  # noqa: E731
        self.Kpre, self.Vpre = mk(max(self.n_pre, 1), B), mk(max(self.n_pre, 1), B)
        self.Kpost, self.Vpost = mk(max(self.n_post, 1), B), mk(max(self.n_post, 1), B)
        self.Kb, self.Vb = mk(self.L, self.P, B), mk(self.L, self.P, B)
        self.Ks = torch.zeros(self.L, D, B, nkv, hd, dtype=dt, device=device)
        self.Vs = torch.zeros_like(self.Ks)
        self.Kcore = self.Vcore = None  # no per-loop banks exist
        self.pos = torch.zeros(B, dtype=torch.long, device=device)
        self.s0 = torch.zeros(B, T, self.H, dtype=dt, device=device) if self.fam == "huginn" else None
        self._pend = None
        if self.fam != "huginn":
            _register()
            self._prev_impl = model.config._attn_implementation
            model.config._attn_implementation = "lfv3"
            if self not in _ACTIVE:
                _ACTIVE.append(self)
        for z in (self.Kpre, self.Vpre, self.Kpost, self.Vpost, self.Kb, self.Vb):
            z.zero_()
        self.adapt = None

    def load_adapter(self, path, depths=None, kv="KV"):
        """V3 bank adapter (lf_v3_fit_bank.py): for a depth i that reads another depth's bank, keys are mapped by a per
        (layer, head, RoPE frequency) complex scale (commutes with RoPE -> folded into the query) and values by a per
        (layer, head) affine map (applied to the history output). Zero extra KV memory."""
        z = torch.load(path, map_location="cpu", weights_only=False)
        assert z["map"] == self.map, (z["map"], self.map)
        L, D, nkv, hd = self.L, self.D, self.nkv, self.hd
        cK = torch.ones(L, D, nkv, hd // 2, dtype=torch.complex64)
        A = torch.eye(hd)[None, None, None].repeat(L, D, nkv, 1, 1)
        b = torch.zeros(L, D, nkv, hd)
        on = [False] * D
        for i, t in z["depths"].items():
            if depths is not None and i not in depths:
                continue
            on[i] = True
            if "K" in kv:
                cK[:, i] = t["cK"]
            if "V" in kv:
                A[:, i], b[:, i] = t["A"], t["b"]
        self.adapt = dict(cK=cK.to(self.dev), A=A.to(self.dev), b=b.to(self.dev), on=on, k="K" in kv, v="V" in kv)

    def close(self):
        if self in _ACTIVE:
            _ACTIVE.remove(self)
        if self.fam != "huginn" and not _ACTIVE:
            self.m.config._attn_implementation = self._prev_impl

    # ---------------------------------------------------------------------------- bytes
    def kv_bytes_per_token(self, depth=None) -> int:
        return 2 * (self.n_pre + self.n_post + self.L * self.P) * self.nkv * self.hd * self.Kb.element_size()

    def allocated_kv_bytes(self) -> int:
        return sum(z.numel() * z.element_size() for z in (self.Kpre, self.Vpre, self.Kpost, self.Vpost, self.Kb, self.Vb, self.Ks, self.Vs))

    # ---------------------------------------------------------------------------- core attention
    def _core_update(self, l, i0, k, v, ctx: Ctx):
        """k, v [W*B, nkv, S, hd] current keys/values of lanes i0.. (S == 1 in decode; S > 1 only in contiguous prefill)"""
        if ctx.mode == "fill" and ctx.contig:  # prefill chunk: native per-loop semantics inside the chunk (see prefill)
            self._pend = None
            r, S = ctx.rows, k.shape[2]
            if i0 in self.src:
                p = self.src.index(i0)
                self.Kb[l, p, r, :, :S] = k
                self.Vb[l, p, r, :, :S] = v
            return k, v
        W = 1 if ctx.group is None else ctx.group[1]
        kk = k[:, :, 0].view(W, self.B, self.nkv, self.hd)
        vv = v[:, :, 0].view(W, self.B, self.nkv, self.hd)
        self.Ks[l, i0:i0 + W] = kk
        self.Vs[l, i0:i0 + W] = vv
        self._pend = (l, i0, W, kk, vv, ctx)
        return k, v

    def _core_attention(self, q, k, v, scale, win):
        """q [W*B, nH, 1, hd] (HF layout) -> [W*B, 1, nH, hd]"""
        l, i0, W, kk, vv, ctx = self._pend
        qq = q[:, :, 0].view(W, self.B, self.nh, self.hd)
        o = self.lanes_attention(l, i0, W, qq, kk, vv, ctx, scale, win)
        return o.view(W * self.B, self.nh, self.hd)[:, None]

    def lanes_attention(self, l, i0, W, q, k, v, ctx, scale, win):
        """lanes i0..i0+W-1 grouped by the bank they read; one fused attention per bank"""
        pos = ctx.posids.view(W, self.B)[0]
        out = torch.empty_like(q)
        j = 0
        while j < W:  # maximal runs of consecutive lanes reading the same bank
            p = self.bidx[i0 + j]
            j2 = j + 1
            while j2 < W and self.bidx[i0 + j2] == p:
                j2 += 1
            ad = self.adapt
            if ad is not None and any(ad["on"][i0 + jj] for jj in range(j, j2)):
                dd = slice(i0 + j, i0 + j2)
                qh = vA = vb = None
                if ad["k"]:
                    g = self.nh // self.nkv
                    c = ad["cK"][l, dd].conj().repeat_interleave(g, 1)[:, None]  # [w,1,nH,hd/2]
                    qq = q[j:j2].float()
                    h2 = self.hd // 2
                    zr, zi = qq[..., :h2], qq[..., h2:]
                    qh = torch.cat([c.real * zr - c.imag * zi, c.real * zi + c.imag * zr], -1).to(q.dtype)
                if ad["v"]:
                    vA, vb = ad["A"][l, dd], ad["b"][l, dd]
                out[j:j2] = shared_attention(q[j:j2], k[j:j2], v[j:j2], self.Kb[l, p], self.Vb[l, p], pos, ctx.kmax, scale,
                                             win=win, impl=self.impl if self.impl != "gather" else "fused", qh=qh, vA=vA, vb=vb)
                j = j2
                continue
            out[j:j2] = self._attend(q[j:j2], k[j:j2], v[j:j2], self.Kb[l, p], self.Vb[l, p], pos, ctx.kmax, scale, win)
            j = j2
        return out

    def _attend(self, q, k, v, Kh, Vh, pos, kmax, scale, win):
        if self.impl == "gather":  # S1 alone: materialise the shared history once per lane, native-style SDPA
            Wn = q.shape[0]
            Kx = Kh[None, :, :, :kmax].expand(Wn, -1, -1, -1, -1).reshape(Wn * self.B, self.nkv, kmax, self.hd)
            Vx = Vh[None, :, :, :kmax].expand(Wn, -1, -1, -1, -1).reshape(Wn * self.B, self.nkv, kmax, self.hd)
            p = pos.repeat(Wn)
            Kx = torch.cat([Kx, k.reshape(Wn * self.B, self.nkv, 1, self.hd)], 2)
            Vx = torch.cat([Vx, v.reshape(Wn * self.B, self.nkv, 1, self.hd)], 2)
            kk = torch.arange(kmax + 1, device=q.device)[None]
            ok = (kk < p[:, None]) | (kk == kmax)
            if win is not None:
                ok = ok & ((kk > p[:, None] - win) | (kk == kmax))
            g = self.nh // self.nkv
            qq = q.reshape(Wn * self.B, self.nh, 1, self.hd)
            y = Fnn.scaled_dot_product_attention(qq, Kx.repeat_interleave(g, 1) if g > 1 else Kx,
                                                 Vx.repeat_interleave(g, 1) if g > 1 else Vx, attn_mask=ok[:, None, None], scale=scale)
            return y.view(Wn, self.B, self.nh, self.hd)
        return shared_attention(q, k, v, Kh, Vh, pos, kmax, scale, win=win, impl=self.impl)

    # ---------------------------------------------------------------------------- huginn
    def _hcore_block(self, blk, x, freqs, l, i0, ctx: Ctx):
        a = blk.attn
        hh = blk.norm_1(x)
        b_, S, E = hh.shape
        q, k, v = a.Wqkv(hh).split(a.chunks, dim=2)
        q = q.view(b_, S, a.n_head, a.head_dim)
        k = k.view(b_, S, a.n_kv_heads, a.head_dim)
        v = v.view(b_, S, a.n_kv_heads, a.head_dim)
        if a.config.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
        q, k = self.rope(q, k, freqs_cis=freqs)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if ctx.mode == "fill" and ctx.contig:
            self._core_update(l, i0, k, v, ctx)
            y = Fnn.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            self._core_update(l, i0, k, v, ctx)
            _, _, W, kk, vv, _ = self._pend
            self._pend = None
            y = self.lanes_attention(l, i0, W, q[:, :, 0].reshape(W, self.B, self.nh, self.hd), kk, vv, ctx,
                                     1.0 / math.sqrt(self.hd), None).reshape(b_, self.nh, 1, self.hd)
        y = y.transpose(1, 2).reshape(b_, S, E)
        x = blk.norm_2(a.proj(y) + x)
        return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)

    def core(self, i, h, e, posids, ctx: Ctx, pe):
        if self.fam != "huginn":
            if self.fam == "ouro":
                shim = _PShim(self, ctx, "o")
                mask = ctx.masks["full"] if ctx.contig else None
                m = self.m
                for layer in m.model.layers[: self.L]:
                    h = layer(h, attention_mask=mask, position_ids=posids, past_key_value=shim, use_cache=True,
                              cache_position=None, position_embeddings=pe, current_ut=i)
                return m.model.norm(h)
            m = self.m
            x = m.model.norm(h) + e
            for layer in m.model.layers[self.n_pre: self.n_pre + self.L]:
                t = layer.attention_type
                mask = (ctx.masks[t] if t in ctx.masks else ctx.masks["full"]) if ctx.contig else None
                x = layer(x, attention_mask=mask, position_embeddings=pe[t], position_ids=posids,
                          cache=_PShim(self, ctx, "d"), cache_offset=10000 * (i + 1))
            return x
        m = self.m
        x = m.transformer.adapter(torch.cat([h, e.to(h.device)], dim=-1))
        for l, blk in enumerate(m.transformer.core_block):
            x = self._hcore_block(blk, x, pe, l, i, ctx)
        return x

    def pre(self, ids, posids, ctx: Ctx, pe):
        self._pend = None
        return super().pre(ids, posids, ctx, pe)

    def post_hidden(self, h, posids, ctx: Ctx, pe):
        self._pend = None
        return super().post_hidden(h, posids, ctx, pe)

    # ---------------------------------------------------------------------------- commit
    @torch.no_grad()
    def commit(self, pos=None, K=None, V=None, active=None):
        """write the retained banks of the current token at pos (default self.pos): bank p <- scratch[src[p]], or the
        given corrected values K, V [L, P, B, nkv, hd]. Rows with active == False write to the trash slot T-1."""
        pos = self.pos if pos is None else pos
        if active is not None:
            pos = torch.where(active, pos, torch.full_like(pos, self.T - 1))
        ar, src = self._ar, self._srct
        Kn = self.Ks[:, src] if K is None else K
        Vn = self.Vs[:, src] if V is None else V
        self.Kb[:, :, ar, :, pos] = Kn.permute(2, 0, 1, 3, 4).to(self.dtype)
        self.Vb[:, :, ar, :, pos] = Vn.permute(2, 0, 1, 3, 4).to(self.dtype)

    # ---------------------------------------------------------------------------- prefill / decode
    @torch.no_grad()
    def prefill_chunk(self, b: int, ids: torch.Tensor):
        """'natx' prefill of row b (positions 0..L-1 in one chunk): every loop attends causally to its OWN K/V of the chunk
        (native per-loop semantics inside the chunk, = Dory native 'last_loop' prefill); only source depths are stored."""
        return self.prefill(b, ids)

    @torch.no_grad()
    def step(self, tok: torch.Tensor, depth=None, kmax=None, active=None, capture=False):
        """one sequential token for every row under the map (all loops, exact same-map semantics) + commit"""
        depth = depth or self.D
        assert depth == self.D
        B = self.B
        posids = self.pos[:, None].clone()
        kmax = kmax or int(self.pos.max()) + 1
        ctx = Ctx("fill", rows=slice(0, B), posids=posids, kmax=kmax, contig=False)
        ctx.masks = self._masks(ctx, 1)
        pe = self._pe(self._dummy(1, B), posids)
        h, e = self.pre(tok.view(B, 1).to(self.dev), posids, ctx, pe)
        if self.fam == "huginn":
            h = self.s0[torch.arange(B, device=self.dev), self.pos][:, None]
        states = [h[:, 0]]
        for i in range(self.D):
            h = self.core(i, h, e, posids, ctx, pe)
            states.append(h[:, 0])
        x = self.post_hidden(h, posids, ctx, pe)
        lg = self.head(x[:, 0])
        self.commit(active=active)
        if active is None:
            self.pos += 1
        else:
            self.pos += active.long()
        return (lg, torch.stack(states)) if capture else lg

    def decode(self, tok, depth=None, capture=False, static_kmax=False):
        kmax = (self.T if static_kmax is True else int(static_kmax)) if static_kmax else None
        return self.step(tok, depth, kmax=kmax, capture=capture)
