"""lf_v15 decode engine: Eng10's banks, lanes and interface with the one-token path rebuilt from fused kernels (kernels/lf_v15_kernels.py).
Used by EVERY method of lf_v15 (Full, shortened and skipped sequential paths, folded calls), so ratios compare methods and not executors.
  one decoder layer = qkv GEMM (one matrix) | attention | merge | o GEMM | norm+residual+norm | gate/up GEMM (one matrix) | activation | down GEMM | norm+residual+norm
  all lanes of a call go through one kernel; every query reads its own bank at its own position, so a captured graph has no context-length bucket
Prefill (contiguous) is untouched: the native modules, as in every earlier version."""
from __future__ import annotations

import torch

from .engine import Ctx
from .kernels import lf_v15_kernels as K
from .lf_v10_rig import Eng10
from .lf_v3_engine import PhysEngine

_W = {}                                                            # merged weights, shared by all engines of one model


def merged(m, fam, L, n_pre):
    if id(m) in _W:
        return _W[id(m)]
    cat = lambda *t: torch.cat([x.weight.data for x in t], 0).T.contiguous()  # noqa: E731    x @ W with W [in, out]
    T = lambda x: x.weight.data.T.contiguous()  # noqa: E731
    out = []
    if fam == "ouro":
        for y in m.model.layers[:L]:
            a, f = y.self_attn, y.mlp
            out.append(dict(qkv=cat(a.q_proj, a.k_proj, a.v_proj), o=T(a.o_proj), gu=cat(f.gate_proj, f.up_proj), d=T(f.down_proj), n1=y.input_layernorm.weight, n2=y.input_layernorm_2.weight,
                            n3=y.post_attention_layernorm.weight, n4=y.post_attention_layernorm_2.weight, win=None))
    elif fam == "huginn":
        for y in list(m.transformer.prelude) + list(m.transformer.core_block) + list(m.transformer.coda):
            out.append(dict(qkv=T(y.attn.Wqkv), o=T(y.attn.proj), gu=T(y.mlp.fc), d=T(y.mlp.proj), n1=y.norm_1.weight, n2=y.norm_2.weight, n3=y.norm_3.weight, n4=y.norm_4.weight,
                            bias=y.attn.qk_bias.data.reshape(-1).contiguous(), win=None))
    else:
        for y in m.model.layers:
            a, f = y.self_attn, y.mlp
            out.append(dict(qkv=cat(a.q_proj, a.k_proj, a.v_proj, a.gate_proj), o=T(a.o_proj), gu=cat(f.gate_proj, f.up_proj), d=T(f.down_proj), n1=None, n2=(y.lambda_1 * y.lambda_scale).abs().data,
                            n3=None, n4=(y.lambda_2 * y.lambda_scale).abs().data, sc=(a.sqk * a.sqk_scale).square().data, sg=(a.s_gate * a.s_gate_scale).square().data,
                            gg=(f.suv_gate * f.suv_scale).data, uu=(f.suv_up * f.suv_scale).data, win=a.sliding_window, type=y.attention_type))
    _W[id(m)] = out
    return out


class Eng15(Eng10):
    fast = True

    def __init__(self, spec, model, B, T, D, bank_map=None, device="cuda", impl="triton", ns=None):
        super().__init__(spec, model, B=B, T=T, D=D, bank_map=bank_map or list(range(D)), device=device, impl=impl)
        self.ns, self.recsum, self.rec_full = ns, None, False
        if self.fam == "dory":
            self.rotary = None
        mk = lambda n: torch.zeros(self.L, n, B, self.nkv, self.hd, dtype=self.dtype, device=device)  # noqa: E731
        self.Ks, self.Vs = mk(D + 1), mk(D + 1)                     # slot D: the probe / delayed lane
        self.Kp, self.Vp = self.Ks[:, D], self.Vs[:, D]
        self.Kq = torch.zeros(1, B, self.nkv, self.hd, dtype=self.dtype, device=device)
        self.Vq = torch.zeros_like(self.Kq)
        self.W = merged(model, self.fam, self.L, self.n_pre)
        self.mode = {"ouro": 0, "huginn": 1, "dory": 2}[self.fam]
        self.src32 = torch.tensor(self.src, dtype=torch.int32, device=device)
        self._ix = {}
        c = model.config
        self.nin = 1.0
        p = torch.arange(T, device=device)[None]
        x = torch.empty(1, T, 1, dtype=self.dtype, device=device)
        if self.fam == "ouro":
            self.cs = {None: tuple(t[0].contiguous() for t in model.model.rotary_emb(x, p))}
        elif self.fam == "dory":
            self.cs = {t: tuple(z[0].contiguous() for z in model.model.rotary_emb(x, p, t)) for t in {y.attention_type for y in model.model.layers}}
        else:
            f = model.freqs_cis[0][:T].float().reshape(T, -1, 2)       # [T, hd/2, 2]
            self.cs = {None: (f[..., 0].repeat_interleave(2, -1).contiguous(), f[..., 1].repeat_interleave(2, -1).contiguous())}
        self.I = c.intermediate_size

    def ix(self, t):
        if t not in self._ix:
            self._ix[t] = torch.tensor(t, dtype=torch.int32, device=self.dev)
        return self._ix[t]

    # ------------------------------------------------------------ one block: x (normed input), u residual -> next residual, next normed input
    def block(self, w, x, u, nxt, Kb, Vb, Ks, Vs, dep, wdep, pos, acc=None, rec=None, put=None, pair=False):
        N, H, md = x.shape[0], self.H, self.mode
        qkv = x @ w["qkv"]
        y = torch.empty(N, self.nh * self.hd, dtype=self.dtype, device=self.dev)
        cos, sin = self.cs[w.get("type")]
        K.attention(qkv, Kb, Vb, Ks, Vs, dep, wdep, pos, cos, sin, self.B, self.nh, self.nkv, self.hd, 1.0 / self.hd ** .5, w["win"], y, bias=w.get("bias"), sc=w.get("sc"), norm=md == 2, il=md == 1, ns=self.ns, put=put, pair=pair)
        if md == 2:
            y2 = torch.empty_like(y)
            K.gate(y, qkv, w["sg"], y2, (self.nh + 2 * self.nkv) * self.hd)
            y = y2
        a = y @ w["o"]
        h, z = torch.empty_like(x), torch.empty_like(x)
        K.resnorm(u, a, w["n2"], w["n3"], h, z, md, acc=None if acc is None else acc[0])
        if md == 2:
            h = z
        gu = z @ w["gu"]
        f = torch.empty(N, self.I, dtype=self.dtype, device=self.dev)
        K.act(gu, f, w.get("gg"), w.get("uu"), md == 2)
        f = f @ w["d"]
        h2, x2 = torch.empty_like(x), torch.empty_like(x)
        K.resnorm(h, f, w["n4"], nxt, h2, x2, md, acc=None if acc is None else acc[1])
        if rec is not None:
            rec(a, h, f)
        return (x2 if md == 2 else h2), x2, h2

    def core(self, i, h, e, posids, ctx, pe):
        if ctx.contig:
            return PhysEngine.core(self, i, h, e, posids, ctx, pe)
        if not self.fast:
            return super().core(i, h, e, posids, ctx, pe)
        N = h.shape[0]
        W = N // self.B
        self.calls += 1
        self.lane_n += W
        lanes = self.lanes if self.lanes is not None else tuple(range(i, i + W))
        dep = self.ix(tuple(self.bidx[d] for d in lanes))
        wdep = self.ix(tuple(lanes[:-1]) + (self.D,)) if self.probe else self.ix(tuple(lanes))
        pos = torch.cat(self.lane_pos).to(torch.int32) if self.lane_pos is not None else posids[:, 0].to(torch.int32)
        h = h[:, 0]
        ws = self.W[self.n_pre:self.n_pre + self.L]
        q, r = self.rec, None
        acc = None
        if self.fam == "huginn":
            u = torch.cat([h, e[:, 0].to(h.dtype)], -1) @ self.adapt_w()
        elif self.fam == "dory":
            u = self.l2(h) + e[:, 0]
        else:
            u = h
        if q is not None:
            acc = (torch.zeros(N, self.H, device=self.dev), torch.zeros(N, self.H, device=self.dev))
            if self.rec_full:
                def r(a, h1, f):
                    q.a.append(self.enter_(a, 0, len(q.a))[:, None]), q.u.append(h1[:, None]), q.m.append(self.enter_(f, 1, len(q.m))[:, None])
        x = torch.empty_like(u)
        K.resnorm(u, None, None, ws[0]["n1"], u, x, 3 if self.mode != 2 else 4)
        if self.mode == 2:
            u = x
        for l, w in enumerate(ws):
            if q is not None and self.rec_full:
                q.r.append((u if self.mode != 2 else x)[:, None])
            last = l == self.L - 1
            nxt = self.m.model.norm.weight if last and self.fam == "ouro" else ws[l + 1]["n1"] if not last else ws[0]["n1"]
            u, x, h2 = self.block(w, x, u, nxt, self.Kb[l], self.Vb[l], self.Ks[l], self.Vs[l], dep, wdep, pos, acc, r)
        if q is not None:
            q.sum = acc
            if self.rec_full:
                q.r.append(h2[:, None])
        return (x if self.fam == "ouro" else h2)[:, None]

    # ------------------------------------------------------------ lf_v15 folds: any set of (depth, position) lanes, own K/V straight into the banks
    def lanes_call(self, depths, X, pos, e=None, acc=None, put=None, pair=False):
        """X [W*B,H] states entering depths[w] at pos [W*B] -> states leaving them. put = (w0, w1): these lanes write their bank before the other lanes of the call read it"""
        self.calls += 1
        self.lane_n += len(depths)
        ws = self.W[self.n_pre:self.n_pre + self.L]
        dep = self.ix(tuple(self.bidx[d] for d in depths))
        X = X.to(self.dtype)
        if self.fam == "huginn":
            u = torch.cat([X, e], -1) @ self.adapt_w()
        else:
            u = self.l2(X) + e if self.fam == "dory" else X
        x = torch.empty_like(u)
        K.resnorm(u, None, None, ws[0]["n1"], u, x, 3 if self.mode != 2 else 4)
        u = x if self.mode == 2 else u
        for l, w in enumerate(ws):
            nxt = ws[l + 1]["n1"] if l < self.L - 1 else self.m.model.norm.weight if self.fam == "ouro" else ws[0]["n1"]
            u, x, h2 = self.block(w, x, u, nxt, self.Kb[l], self.Vb[l], None, None, dep, None, pos, acc, None, put, pair)
        return x if self.fam == "ouro" else h2

    def tail_call(self, h, pos, W=1):
        """post section + norm for W tokens per row that share the post banks; the older token (lane 0) is written before the newer one reads"""
        if self.fam == "ouro":
            return h
        h = h.to(self.dtype)
        if self.fam == "huginn":
            f, o = self.m.transformer.ln_f.weight, torch.empty_like(h)
            K.resnorm(h, None, None, f, h, o, 3)
            x = self.stack(o, self.W[self.n_pre + self.L:], self.Kpost, self.Vpost, pos, W)
            o2 = torch.empty_like(x)
            K.resnorm(x, None, None, f, x, o2, 3)
            return o2
        return self.l2(self.stack(h, self.W[self.n_pre + self.L:], self.Kpost, self.Vpost, pos, W))

    def head_call(self, ids, pos):
        """token ids [B] -> (first recurrent state or None, injected stream e)"""
        if self.fam == "ouro":
            return self.m.model.embed_tokens(ids), None
        if self.fam == "huginn":
            return None, self.stack(self.m.transformer.wte(ids) * self.m.emb_scale, self.W[:self.n_pre], self.Kpre, self.Vpre, pos)
        x = self.stack(self.m.model.embed_tokens(ids), self.W[:self.n_pre], self.Kpre, self.Vpre, pos)
        return x, self.l2(x)

    def stack(self, x, ws, Kb, Vb, pos, W=1):
        dep, z = self.ix((0,) * W), torch.empty_like(x)
        K.resnorm(x, None, None, ws[0]["n1"], x, z, 3 if self.mode != 2 else 4)
        u, x = (z if self.mode == 2 else x), z
        for j, w in enumerate(ws):
            u, x, h2 = self.block(w, x, u, ws[min(j + 1, len(ws) - 1)]["n1"], Kb[j], Vb[j], None, None, dep, None, pos, None, None, None, W == 2)
        return h2

    def enter_(self, a, which, l):
        """the branch output as it enters the residual sum"""
        if self.fam == "huginn":
            return a
        if self.fam == "ouro":
            y = self.m.model.layers[l]
            return (y.input_layernorm_2 if which == 0 else y.post_attention_layernorm_2)(a)
        return self.l2(a)

    def l2(self, x):
        o = torch.empty_like(x)
        K.resnorm(x, None, None, None, o, o, 4)
        return o

    def adapt_w(self):
        if "ad" not in self._ix:
            self._ix["ad"] = self.m.transformer.adapter.weight.data.T.contiguous()
        return self._ix["ad"]

    # ------------------------------------------------------------ pre / post sections (Huginn 2 + 2, Dory 16 + 16 layers)
    def section(self, x, ws, Kb, Vb, pos):
        """blocks with one bank each; their K/V are written at pos at once (nothing corrects them)"""
        B = self.B
        one = self.ix((0,))
        z = torch.empty_like(x)
        K.resnorm(x, None, None, ws[0]["n1"], x, z, 3 if self.mode != 2 else 4)
        u = z if self.mode == 2 else x
        x = z
        ks, vs = torch.empty(len(ws), 1, B, self.nkv, self.hd, dtype=self.dtype, device=self.dev), torch.empty(len(ws), 1, B, self.nkv, self.hd, dtype=self.dtype, device=self.dev)
        for j, w in enumerate(ws):
            u, x, h2 = self.block(w, x, u, ws[min(j + 1, len(ws) - 1)]["n1"], Kb[j], Vb[j], ks[j], vs[j], one, one, pos)
        K.commit(ks, vs, Kb[:, None], Vb[:, None], one, pos)
        return h2

    def light(self, ctx):
        return self.fast and not ctx.contig and ctx.mode == "fill"

    def pre(self, ids, posids, ctx, pe):
        if not self.light(ctx) or self.fam == "ouro":
            return super().pre(ids, posids, ctx, pe)
        m, pos = self.m, posids[:, 0].to(torch.int32)
        if self.fam == "huginn":
            x = (m.transformer.wte(ids) * m.emb_scale)[:, 0]
            return None, self.section(x, self.W[:self.n_pre], self.Kpre, self.Vpre, pos)[:, None]
        x = self.section(m.model.embed_tokens(ids)[:, 0], self.W[:self.n_pre], self.Kpre, self.Vpre, pos)
        return x[:, None], self.l2(x)[:, None]

    def post_hidden(self, h, posids, ctx, pe):
        if not self.light(ctx) or self.fam == "ouro":
            return super().post_hidden(h, posids, ctx, pe)
        pos, ws = posids[:, 0].to(torch.int32), self.W[self.n_pre + self.L:]
        if self.fam == "huginn":
            f, o = self.m.transformer.ln_f.weight, torch.empty_like(h[:, 0])
            K.resnorm(h[:, 0], None, None, f, h[:, 0], o, 3)
            x = self.section(o, ws, self.Kpost, self.Vpost, pos)
            o2 = torch.empty_like(x)
            K.resnorm(x, None, None, f, x, o2, 3)
            return o2[:, None]
        return self.l2(self.section(h[:, 0], ws, self.Kpost, self.Vpost, pos))[:, None]

    # ------------------------------------------------------------ contexts without masks
    def _masks(self, ctx, S):
        return {} if self.light(ctx) else super()._masks(ctx, S)

    def _pe(self, x, posids):
        if self.fast and x.shape[1] == 1 and not getattr(self, "need_pe", False):
            return None
        return super()._pe(x, posids)

    @torch.no_grad()
    def commit(self, pos=None, K_=None, V_=None, active=None):
        if K_ is not None or active is not None:
            return super().commit(pos, K_, V_, active)
        K.commit(self.Ks, self.Vs, self.Kb, self.Vb, self.src32, (self.pos if pos is None else pos).to(torch.int32))
