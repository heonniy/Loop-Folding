"""Depth-indexed static-KV engine built on the UNMODIFIED native modules of Ouro / Huginn / Dory.

Logical recurrent boundary convention (h_i = actual recurrent INPUT state at boundary i, i=0..D):
  Ouro   : h_0 = embed(tok);           F_i(h) = norm(layers_{0..L-1}(h; ut=i))         readout(h)=lm_head(h)
  Huginn : e = prelude(wte*scale); h_0 = s0 (seeded trunc-normal); F_i(h) = core(adapter([h,e]))
           readout(h) = lm_head(ln_f(coda(ln_f(h))))
  Dory   : x = input_layers(embed); e = norm(x); h_0 = x;  F_i(h) = recurrent_layers(norm(h)+e)
           readout(h) = lm_head(norm(output_layers(h)))
Every boundary i>=1 can be read out with the model-native readout (Ouro lm_head = native exit_at_step;
Huginn coda and Dory output block, attending the reference-prefix post-section KV).

KV layout (per-loop, = author-native default for all three):
  Kpre[j]      [B, nkv, T, hd]       (Huginn prelude / Dory input block)
  Kcore[l, i]  [B, nkv, T, hd]       (core layer l at recurrent depth i, i=0..D-1)
  Kpost[j]     [B, nkv, T, hd]       (Huginn coda / Dory output block)
Modes of one section call:
  fill : batch rows write their K/V at their own positions, then attend keys <= own position
         (prefill of one row from position 0, or one-token decode of all rows at per-row positions)
  cand : R candidate states of ONE row at ONE position t: K/V are NOT written; each candidate attends
         the row's committed prefix [0,t) plus only its own key (block-diagonal) -> independent F_i(h)
         evaluations with the exact fixed prefix cache. Used for perturbation / prediction tests.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as Fnn

from .registry import ModelSpec



def set_sdpa(name):
    """restrict torch SDPA backends globally (decode is q_len=1 with an explicit mask)"""
    import torch as _t
    if name == "default":
        return
    _t.backends.cuda.enable_flash_sdp(False)
    _t.backends.cuda.enable_mem_efficient_sdp(name == "efficient")
    _t.backends.cuda.enable_math_sdp(name == "math")
    if hasattr(_t.backends.cuda, "enable_cudnn_sdp"):
        _t.backends.cuda.enable_cudnn_sdp(name == "cudnn")


# ----------------------------------------------------------------------------------------------- load
def load_native(spec: ModelSpec, depth: Optional[int] = None, dtype=torch.bfloat16, device="cuda"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    path = spec.path()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    depth = depth or spec.d_ref
    if spec.family == "ouro":
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        cfg.total_ut_steps = depth
        cfg.early_exit_threshold = None  # disable adaptive exit for fixed-depth experiments
        m = AutoModelForCausalLM.from_pretrained(path, config=cfg, trust_remote_code=True, torch_dtype=dtype,
                                                 attn_implementation="sdpa")
    elif spec.family == "huginn":
        m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=dtype)
        assert getattr(m.config, "test_time_noise", 0) == 0
    elif spec.family == "dory":
        cfg = AutoConfig.from_pretrained(path)
        cfg.n_recurrent_loops = depth
        cfg.recurrent_kv_cache_mode = "per_loop"
        m = AutoModelForCausalLM.from_pretrained(path, config=cfg, dtype=dtype, attn_implementation="sdpa")
    else:
        raise ValueError(spec.family)
    m = m.to(device).eval()
    set_native_depth(spec, m, depth)
    return m, tok


def set_native_depth(spec: ModelSpec, m, depth: int):
    if spec.family == "ouro":
        m.config.total_ut_steps = depth
        m.model.total_ut_steps = depth
        m.config.early_exit_threshold = None
        m.early_exit_threshold = None
        m.early_exit_step = None
    elif spec.family == "dory":
        m.config.n_recurrent_loops = depth
        m.config.recurrent_kv_cache_mode = "per_loop"


# ----------------------------------------------------------------------------------------------- ctx
@dataclass
class Ctx:
    mode: str                      # fill | cand
    rows: object = None            # fill: slice of batch rows
    posids: torch.Tensor = None    # [b,S]
    kmax: int = 0
    contig: bool = False           # fill-prefill: rows write positions 0..S-1
    masks: dict = None             # {"full": m, "sliding": m}; m None => is_causal
    cand_b: int = 0
    cand_t: int = 0
    group: tuple = None            # (i0, W): rows are W consecutive depths x B requests (zero-copy KV view)


class _Shim:
    """Cache object handed to native attention modules; routes update() to the static buffers."""

    def __init__(self, eng: "Engine", ctx: Ctx, which: str, depth: int = 0):
        self.eng, self.ctx, self.which, self.depth = eng, ctx, which, depth

    def update(self, k, v, idx, *args, **kwargs):
        idx = int(idx)
        e = self.eng
        if e.fam == "ouro":
            l, i = idx % e.L, idx // e.L
            Kb, Vb = e.core_kv(l, i, self.ctx)
        else:  # dory
            if idx >= 10000:
                i, li = idx // 10000 - 1, idx % 10000
                Kb, Vb = e.core_kv(li - e.n_pre, i, self.ctx)
            elif idx < e.n_pre:
                Kb, Vb = e.Kpre[idx], e.Vpre[idx]
            else:
                j = idx - e.n_pre - e.L
                Kb, Vb = e.Kpost[j], e.Vpost[j]
        return e._kv(Kb, Vb, k, v, self.ctx)

    def get_seq_length(self, *a, **k):
        return 0


# ----------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, spec: ModelSpec, model, B: int, T: int, D: int, device="cuda"):
        self.spec, self.m, self.fam, self.B, self.T, self.D = spec, model, spec.family, B, T, D
        self.depth = D
        self.dev = device
        dt = next(model.parameters()).dtype
        self.dtype = dt
        c = model.config
        if self.fam == "ouro":
            self.L, self.n_pre, self.n_post = c.num_hidden_layers, 0, 0
            nkv, hd, self.H = c.num_key_value_heads, c.head_dim, c.hidden_size
            self.windows = {"full": None}
        elif self.fam == "huginn":
            self.L, self.n_pre, self.n_post = c.n_layers_in_recurrent_block, c.n_layers_in_prelude, c.n_layers_in_coda
            nkv, hd, self.H = c.num_key_value_heads, c.n_embd // c.num_attention_heads, c.n_embd
            self.rope = sys.modules[type(model).__module__].apply_rotary_emb_complex_like
            assert T <= model.freqs_cis.shape[1], f"Huginn native context limit {model.freqs_cis.shape[1]} < T={T}"
            self.windows = {"full": None}
        elif self.fam == "dory":
            self.L, self.n_pre, self.n_post = c.n_recurrent_layers, c.n_input_layers, c.n_output_layers
            nkv, hd, self.H = c.num_key_value_heads, c.head_dim, c.hidden_size
            self.windows = {"full": None, "sliding_attention": c.sliding_window, "full_attention": None}
        self.nkv, self.hd = nkv, hd
        mk = lambda *s: torch.empty(*s, nkv, T, hd, dtype=dt, device=device)
        self.Kpre, self.Vpre = mk(max(self.n_pre, 1), B), mk(max(self.n_pre, 1), B)
        self.Kpost, self.Vpost = mk(max(self.n_post, 1), B), mk(max(self.n_post, 1), B)
        self.Kcore, self.Vcore = mk(self.L, D, B), mk(self.L, D, B)
        self.pos = torch.zeros(B, dtype=torch.long, device=device)  # next write position per row
        self.s0 = torch.zeros(B, T, self.H, dtype=dt, device=device) if self.fam == "huginn" else None

    # ---------------------------------------------------------------------------- helpers
    def kv_bytes_per_token(self, depth=None) -> int:
        d = depth or self.D
        return 2 * (self.n_pre + self.n_post + self.L * d) * self.nkv * self.hd * self.Kcore.element_size()

    def set_s0(self, b: int, seed: int):
        """Huginn: pinned, position-indexed initial state table for row b (native like-init distribution)."""
        if self.fam != "huginn":
            return
        g = torch.Generator(device=self.dev).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        std = self.m.config.init_values["std"]
        x = torch.empty(self.T, self.H, dtype=torch.float32, device=self.dev)
        torch.nn.init.trunc_normal_(x, mean=0.0, std=std, a=-3 * std, b=3 * std, generator=g)
        self.s0[b] = x.to(self.dtype) * self.m.emb_scale

    def core_kv(self, l, i, ctx: Ctx):
        if ctx.group is None:
            return self.Kcore[l, i], self.Vcore[l, i]
        i0, W = ctx.group
        sh = (W * self.B, self.nkv, self.T, self.hd)
        return self.Kcore[l, i0:i0 + W].view(sh), self.Vcore[l, i0:i0 + W].view(sh)

    def _kv(self, Kb, Vb, k, v, ctx: Ctx):
        """k,v [b,nkv,S,hd] -> (K,V) visible to the queries of this call."""
        if ctx.mode == "fill":
            if ctx.contig:
                r, S = ctx.rows, k.shape[2]
                Kb[r, :, :S] = k
                Vb[r, :, :S] = v
                return Kb[r, :, :S], Vb[r, :, :S]
            ar = torch.arange(k.shape[0], device=k.device) + (ctx.rows.start or 0)
            p = ctx.posids[:, 0]
            Kb[ar, :, p] = k[:, :, 0]
            Vb[ar, :, p] = v[:, :, 0]
            return Kb[ctx.rows, :, :ctx.kmax], Vb[ctx.rows, :, :ctx.kmax]
        b, t = ctx.cand_b, ctx.cand_t
        return (torch.cat([Kb[b:b + 1, :, :t], k], dim=2), torch.cat([Vb[b:b + 1, :, :t], v], dim=2))

    def _masks(self, ctx: Ctx, S: int):
        out = {}
        dev = self.dev
        for name, win in self.windows.items():
            if ctx.mode == "fill" and ctx.contig:
                if win is None or S <= win:
                    out[name] = None
                else:
                    q = torch.arange(S, device=dev)[:, None]
                    kk = torch.arange(S, device=dev)[None, :]
                    out[name] = ((kk <= q) & (kk > q - win))[None, None]
            elif ctx.mode == "fill":
                p = ctx.posids[:, 0][:, None]  # [b,1]
                kk = torch.arange(ctx.kmax, device=dev)[None, :]
                m = kk <= p
                if win is not None:
                    m = m & (kk > p - win)
                out[name] = m[:, None, None, :]
            else:
                t = ctx.cand_t
                kk = torch.arange(t, device=dev)
                pre = torch.ones(S, t, dtype=torch.bool, device=dev)
                if win is not None:
                    pre = pre & (kk > t - win)[None, :]
                own = torch.eye(S, dtype=torch.bool, device=dev)
                out[name] = torch.cat([pre, own], dim=1)[None, None]
        return out

    def _pe(self, x, posids):
        m = self.m
        if self.fam == "ouro":
            return m.model.rotary_emb(x, posids)
        if self.fam == "dory":
            return {t: m.model.rotary_emb(x, posids, t) for t in {l.attention_type for l in m.model.layers}}
        return m.freqs_cis[0][posids]  # huginn [b,S,1,hd/2,2]

    # ---------------------------------------------------------------------------- huginn block
    def _hblock(self, blk, x, freqs, Kb, Vb, ctx: Ctx):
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
        K, V = self._kv(Kb, Vb, k, v, ctx)
        mask = ctx.masks["full"]
        if mask is None:
            y = Fnn.scaled_dot_product_attention(q, K, V, is_causal=True)
        else:
            y = Fnn.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        y = y.transpose(1, 2).reshape(b_, S, E)
        x = blk.norm_2(a.proj(y) + x)
        return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)

    def _dlayer(self, layer, x, ctx, pe, posids, off):
        t = layer.attention_type
        return layer(x, attention_mask=ctx.masks[t] if t in ctx.masks else ctx.masks["full"],
                     position_embeddings=pe[t], position_ids=posids, cache=_Shim(self, ctx, "d"), cache_offset=off)

    # ---------------------------------------------------------------------------- sections
    def pre(self, ids, posids, ctx: Ctx, pe):
        """-> (h0 or None for huginn, e or None)"""
        m = self.m
        if self.fam == "ouro":
            return m.model.embed_tokens(ids), None
        if self.fam == "huginn":
            x = m.transformer.wte(ids) * m.emb_scale
            for j, blk in enumerate(m.transformer.prelude):
                x = self._hblock(blk, x, pe, self.Kpre[j], self.Vpre[j], ctx)
            return None, x
        x = m.model.embed_tokens(ids)
        for layer in m.model.layers[: self.n_pre]:
            x = self._dlayer(layer, x, ctx, pe, posids, 0)
        return x, m.model.norm(x)

    def core(self, i, h, e, posids, ctx: Ctx, pe):
        m = self.m
        if self.fam == "ouro":
            shim = _Shim(self, ctx, "o")
            mask = ctx.masks["full"]
            for layer in m.model.layers[: self.L]:
                h = layer(h, attention_mask=mask, position_ids=posids, past_key_value=shim, use_cache=True,
                          cache_position=None, position_embeddings=pe, current_ut=i)
            return m.model.norm(h)
        if self.fam == "huginn":
            x = m.transformer.adapter(torch.cat([h, e.to(h.device)], dim=-1))
            for l, blk in enumerate(m.transformer.core_block):
                Kb, Vb = self.core_kv(l, i, ctx)
                x = self._hblock(blk, x, pe, Kb, Vb, ctx)
            return x
        x = m.model.norm(h) + e
        for layer in m.model.layers[self.n_pre: self.n_pre + self.L]:
            x = self._dlayer(layer, x, ctx, pe, posids, 10000 * (i + 1))
        return x

    def post_hidden(self, h, posids, ctx: Ctx, pe):
        m = self.m
        if self.fam == "ouro":
            return h
        if self.fam == "huginn":
            x = m.transformer.ln_f(h)
            for j, blk in enumerate(m.transformer.coda):
                x = self._hblock(blk, x, pe, self.Kpost[j], self.Vpost[j], ctx)
            return m.transformer.ln_f(x)
        x = h
        for layer in m.model.layers[self.n_pre + self.L:]:
            x = self._dlayer(layer, x, ctx, pe, posids, 0)
        return m.model.norm(x)

    def head(self, x):
        return self.m.lm_head(x).float()

    # ---------------------------------------------------------------------------- public ops
    @torch.no_grad()
    def prefill(self, b: int, ids: torch.Tensor, depth: Optional[int] = None, capture_pos=None,
                return_all_logits: bool = False):
        """Row b: process ids [L] from position 0 at `depth` loops. Returns dict(logits_last [V],
        states [depth+1,P,H] at capture_pos, e [P,H], logits_all [L,V] if requested)."""
        depth = depth or self.depth
        L = int(ids.numel())
        assert L <= self.T
        ids = ids.view(1, L).to(self.dev)
        posids = torch.arange(L, device=self.dev)[None]
        ctx = Ctx("fill", rows=slice(b, b + 1), posids=posids, kmax=L, contig=True)
        ctx.masks = self._masks(ctx, L)
        pe = self._pe(self._dummy(L), posids)
        h, e = self.pre(ids, posids, ctx, pe)
        if self.fam == "huginn":
            h = self.s0[b, :L][None]
        cap = capture_pos is not None
        if cap:
            cp = torch.as_tensor(capture_pos, device=self.dev)
            states = [h[0, cp]]
        for i in range(depth):
            h = self.core(i, h, e, posids, ctx, pe)
            if cap:
                states.append(h[0, cp])
        x = self.post_hidden(h, posids, ctx, pe)
        self.pos[b] = L
        out = {"logits_last": self.head(x[0, -1:])[0]}
        if return_all_logits:
            out["logits_all"] = self.head(x[0])
        if cap:
            out["states"] = torch.stack(states)
            out["e"] = None if e is None else e[0, cp]
        return out

    @torch.no_grad()
    def decode(self, tok: torch.Tensor, depth: Optional[int] = None, capture: bool = False,
               static_kmax: bool = False):
        """One token for every row at its own position self.pos[b]; returns logits [B,V].
        static_kmax: attend over the whole buffer (masked) so shapes are static (CUDA-graph capture)."""
        depth = depth or self.depth
        B = self.B
        posids = self.pos[:, None].clone()
        if static_kmax:
            kmax = self.T if static_kmax is True else int(static_kmax)
        else:
            kmax = int(self.pos.max()) + 1
            assert kmax <= self.T
        ctx = Ctx("fill", rows=slice(0, B), posids=posids, kmax=kmax, contig=False)
        ctx.masks = self._masks(ctx, 1)
        pe = self._pe(self._dummy(1, B), posids)
        h, e = self.pre(tok.view(B, 1).to(self.dev), posids, ctx, pe)
        if self.fam == "huginn":
            h = self.s0[torch.arange(B, device=self.dev), self.pos][:, None]
        states = [h[:, 0]] if capture else None
        for i in range(depth):
            h = self.core(i, h, e, posids, ctx, pe)
            if capture:
                states.append(h[:, 0])
        x = self.post_hidden(h, posids, ctx, pe)
        self.pos += 1
        lg = self.head(x[:, 0])
        return (lg, torch.stack(states)) if capture else lg

    def _dummy(self, S, b=1):
        return torch.empty(b, S, self.H, dtype=self.dtype, device=self.dev)

    # ---------------------------------------------------------------------------- candidates
    def _cand_ctx(self, b, t, R):
        posids = torch.full((1, R), t, dtype=torch.long, device=self.dev)
        ctx = Ctx("cand", posids=posids, cand_b=b, cand_t=t)
        ctx.masks = self._masks(ctx, R)
        return ctx, posids, self._pe(self._dummy(R), posids)

    def cand_core(self, b: int, t: int, i: int, H: torch.Tensor, e_t: Optional[torch.Tensor]):
        """F_i applied independently to R candidate input states H [R,H] of row b at position t, with the
        committed prefix cache [0,t) of depth slot i. No cache writes."""
        R = H.shape[0]
        ctx, posids, pe = self._cand_ctx(b, t, R)
        e = None if e_t is None else e_t.view(1, 1, -1).expand(1, R, -1)
        return self.core(i, H.view(1, R, -1).to(self.dtype), e, posids, ctx, pe)[0]

    def cand_readout(self, b: int, t: int, H: torch.Tensor):
        """Native readout of R boundary states at position t (post section attends prefix post-KV)."""
        R = H.shape[0]
        ctx, posids, pe = self._cand_ctx(b, t, R)
        return self.post_hidden(H.view(1, R, -1).to(self.dtype), posids, ctx, pe)[0]

    # ---------------------------------------------------------------------------- grouped depths (E0-2)
    def group_ctx(self, i0: int, W: int, posids_b: torch.Tensor, kmax: int):
        posids = posids_b.view(1, -1).expand(W, -1).reshape(-1, 1)
        ctx = Ctx("fill", rows=slice(0, W * self.B), posids=posids, kmax=kmax, contig=False, group=(i0, W))
        ctx.masks = self._masks(ctx, 1)
        return ctx, posids, self._pe(self._dummy(1, W * self.B), posids)

    def step_ctx(self, posids_b: torch.Tensor, kmax: int):
        posids = posids_b.view(-1, 1)
        ctx = Ctx("fill", rows=slice(0, self.B), posids=posids, kmax=kmax, contig=False)
        ctx.masks = self._masks(ctx, 1)
        return ctx, posids, self._pe(self._dummy(1, self.B), posids)

    # ---------------------------------------------------------------------------- CUDA-graph decode
    @torch.no_grad()
    def decode_graphed(self, tok: torch.Tensor, depth: Optional[int] = None, bucket: int = 1024):
        """Same math as decode(); attention over a static, masked kmax bucket so the step can be replayed
        from a CUDA graph (one graph per (depth, bucket), shared memory pool)."""
        depth = depth or self.depth
        if not hasattr(self, "_graphs"):
            self._graphs, self._pool = {}, None
            self._gtok = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        need = int(self.pos.max()) + 1
        kb = min(self.T, ((need + bucket - 1) // bucket) * bucket)
        key = (depth, kb)
        if key not in self._graphs:
            saved = self.pos.clone()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2):
                    self.decode(self._gtok, depth, static_kmax=kb)
                    self.pos.copy_(saved)
            torch.cuda.current_stream().wait_stream(s_)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = self.decode(self._gtok, depth, static_kmax=kb)
            if self._pool is None:
                self._pool = g.pool()
            self.pos.copy_(saved)
            self._graphs[key] = (g, out)
        g, out = self._graphs[key]
        self._gtok.copy_(tok)
        g.replay()
        return out
