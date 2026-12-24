"""lf_v9 engine: PhysEngine4 plus (docs/LF_V9_J_PRED_CORR_KV.md)
  counters   backbone calls / lanes and partial attention, MLP and projection evaluations, counted inside the engine. (lf_v8 wrapped
             E.core with a closure over the bound method: engine -> closure -> engine, never freed without gc; see findings/lf_v9_response.md)
  rec        internal states of a grouped call: r[l] input of layer l (r[L] = before the output transform), a[l], m[l] the attention / MLP
             branch outputs exactly as they enter the residual sum, u[l] the state between the two branches
  probe      the LAST lane of a lane list may repeat a depth: it reads the same bank but writes its current K/V to separate buffers Kp, Vp
  att, mlp   one branch re-evaluated at a changed state (no scratch or bank is written)
The recurrent map is computed by the native submodules in the native order; with rec = None the operations are those of PhysEngine4.
"""
from __future__ import annotations

import math
import sys

import torch

from .lf_v3_engine import _PShim
from .lf_v4_engine import PhysEngine4


class Rec:
    def __init__(self):
        self.r, self.a, self.u, self.m = [], [], [], []


class Eng9(PhysEngine4):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rec, self.probe = None, False
        self.calls = self.lane_n = self.n_att = self.n_mlp = self.n_proj = 0
        self.Kp = torch.zeros(self.L, self.B, self.nkv, self.hd, dtype=self.dtype, device=self.dev)
        self.Vp = torch.zeros_like(self.Kp)
        if self.fam == "ouro":
            self.rotary = sys.modules[type(self.m.model.layers[0].self_attn).__module__].apply_rotary_pos_emb

    def _core_update(self, l, i0, k, v, ctx):
        if not self.probe:
            return super()._core_update(l, i0, k, v, ctx)
        W = len(self.lanes)
        kk, vv = (t[:, :, 0].view(W, self.B, self.nkv, self.hd) for t in (k, v))
        idx = self._lane_t()[:W - 1]
        self.Ks[l].index_copy_(0, idx, kk[:W - 1])
        self.Vs[l].index_copy_(0, idx, vv[:W - 1])
        self.Kp[l].copy_(kk[W - 1])
        self.Vp[l].copy_(vv[W - 1])
        self._pend = (l, i0, W, kk, vv, ctx)
        return k, v

    # ---------------------------------------------------------------- backbone
    def core(self, i, h, e, posids, ctx, pe):
        self.calls += 1
        self.lane_n += h.shape[0] // self.B
        q, m = self.rec, self.m
        if self.fam == "ouro":
            shim, mask = _PShim(self, ctx, "o"), ctx.masks["full"] if ctx.contig else None
            for ly in m.model.layers[:self.L]:
                a = ly.self_attn(hidden_states=ly.input_layernorm(h), attention_mask=mask, position_ids=posids, past_key_value=shim, use_cache=True,
                                 cache_position=None, position_embeddings=pe, current_ut=i)[0]
                a = ly.input_layernorm_2(a)
                u = h + a
                f = ly.post_attention_layernorm_2(ly.mlp(ly.post_attention_layernorm(u)))
                if q is not None:
                    q.r.append(h), q.a.append(a), q.u.append(u), q.m.append(f)
                h = u + f
            if q is not None:
                q.r.append(h)
            return m.model.norm(h)
        assert self.fam == "huginn"
        x = m.transformer.adapter(torch.cat([h, e.to(h.device)], dim=-1))
        for l, blk in enumerate(m.transformer.core_block):
            a = self._hatt(blk, x, pe, l, i, ctx)
            u = blk.norm_2(a + x)
            f = blk.mlp(blk.norm_3(u))
            if q is not None:
                q.r.append(x), q.a.append(a), q.u.append(u), q.m.append(f)
            x = blk.norm_4(f + u)
        if q is not None:
            q.r.append(x)
        return x

    def _hqkv(self, blk, x, freqs):
        a = blk.attn
        hh = blk.norm_1(x)
        b_, S, _ = hh.shape
        q, k, v = a.Wqkv(hh).split(a.chunks, dim=2)
        q, k, v = q.view(b_, S, a.n_head, a.head_dim), k.view(b_, S, a.n_kv_heads, a.head_dim), v.view(b_, S, a.n_kv_heads, a.head_dim)
        if a.config.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
        q, k = self.rope(q, k, freqs_cis=freqs)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _hatt(self, blk, x, freqs, l, i0, ctx):
        """attention branch of one Huginn block as it enters the residual sum"""
        assert not ctx.contig
        q, k, v = self._hqkv(blk, x, freqs)
        self._core_update(l, i0, k, v, ctx)
        _, _, W, kk, vv, _ = self._pend
        self._pend = None
        y = self.lanes_attention(l, i0, W, q[:, :, 0].reshape(W, self.B, self.nh, self.hd), kk, vv, ctx, 1.0 / math.sqrt(self.hd), None)
        return blk.attn.proj(y.reshape(x.shape[0], self.nh, 1, self.hd).transpose(1, 2).reshape(x.shape[0], 1, -1))

    # ---------------------------------------------------------------- partial evaluations
    def att(self, l, depths, r, pos, kmax):
        """attention branch of layer l at the internal state r [n*B,1,H], lane j reading the history of depths[j]; nothing is written"""
        n = len(depths)
        self.n_att += n
        ctx, posids, pe = self.group_ctx(0, n, pos, kmax)
        if self.fam == "ouro":
            ly = self.m.model.layers[l]
            at, z = ly.self_attn, ly.input_layernorm(r)
            sh = (z.shape[0], 1, -1, at.head_dim)
            q, k, v = (f(z).view(sh).transpose(1, 2) for f in (at.q_proj, at.k_proj, at.v_proj))
            q, k = self.rotary(q, k, *pe)
            scale = at.scaling
        else:
            blk = self.m.transformer.core_block[l]
            q, k, v = self._hqkv(blk, r, pe)
            scale = 1.0 / math.sqrt(self.hd)
        q, k, v = (t[:, :, 0].reshape(n, self.B, -1, self.hd) for t in (q, k, v))
        keep, self.lanes = self.lanes, tuple(depths)
        o = self.lanes_attention(l, 0, n, q, k, v, ctx, scale, None).reshape(n * self.B, 1, -1)
        self.lanes = keep
        return ly.input_layernorm_2(at.o_proj(o)) if self.fam == "ouro" else blk.attn.proj(o)

    def mlp(self, l, u):
        self.n_mlp += u.shape[0] // self.B
        if self.fam == "ouro":
            ly = self.m.model.layers[l]
            return ly.post_attention_layernorm_2(ly.mlp(ly.post_attention_layernorm(u)))
        blk = self.m.transformer.core_block[l]
        return blk.mlp(blk.norm_3(u))

    def proj(self, l, r):
        """pre-RoPE K, V of layer l at the internal layer input r [M,1,H] -> [M,nkv,hd] float each (no adapter: r is already behind it)"""
        self.n_proj += r.shape[0] // self.B
        if self.fam == "ouro":
            ly = self.m.model.layers[l]
            z = ly.input_layernorm(r)
            k, v = ly.self_attn.k_proj(z), ly.self_attn.v_proj(z)
            return k.view(-1, self.nkv, self.hd).float(), v.view(-1, self.nkv, self.hd).float()
        blk = self.m.transformer.core_block[l]
        a = blk.attn
        _, k, v = a.Wqkv(blk.norm_1(r)).split(a.chunks, dim=2)
        k = k.view(-1, 1, self.nkv, self.hd)
        if a.config.qk_bias:
            k = (k + a.qk_bias.split(1, dim=0)[1]).to(v.dtype)
        return k[:, 0].float(), v.view(-1, self.nkv, self.hd).float()
