"""lf_v14 offline diagnosis: the SAME schedule, P, H and state as the online rig, with every backbone call replaced by a functional copy autograd can differentiate. Nothing here runs online and nothing is written (banks, scratch, memories).
RigG(E, arm, r)   shares the memories of the real rig r and reads the banks of its engine.  eps[(si, j)] = zero tensors added to the corrected output j + 1 of window si;
   backward() of any scalar of the final logits gives d scalar / d (correction) including later predictions, later windows, carries and the readout, at fixed past K/V.
core_f(...)       one grouped backbone call, native submodules in the native order; attention = the lane's bank up to its position + its own current K, V."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from .lf_v14_rig import Rig14
from .lf_v9_engine import Rec

HIST = {}      # (layer, depth) -> leaf copies of one stored bank [B,nkv,T,hd] x 2: gradients of later losses with respect to the K, V written by earlier tokens
QTAP = None    # called with (layer, depth, query [B,nh,hd] after RoPE)


def attend(q, k, v, Kh, Vh, pos, kmax, scale):
    """q [B,nh,hd]; k, v [B,nkv,hd]; Kh, Vh [B,nkv,T,hd] -> [B,nh,hd]"""
    g = q.shape[1] // k.shape[1]
    K, V_ = (torch.cat([h[:, :, :kmax], t[:, :, None]], 2) for h, t in ((Kh, k), (Vh, v)))
    if g > 1:
        K, V_ = K.repeat_interleave(g, 1), V_.repeat_interleave(g, 1)
    t = torch.arange(kmax + 1, device=q.device)[None]
    ok = (t < pos[:, None]) | (t == kmax)
    return Fnn.scaled_dot_product_attention(q[:, :, None], K, V_, attn_mask=ok[:, None, None], scale=scale)[:, :, 0]


def lanes_f(E, l, deps, q, k, v, pos, kmax, scale, post=None):
    """q [W*B,nh,hd] .. -> same shape"""
    B, o = q.shape[0] // len(deps), []
    for j, d in enumerate(deps):
        s = slice(j * B, (j + 1) * B)
        Kh, Vh = (HIST.get((l, d)) or (E.Kb[l, E.bidx[d]], E.Vb[l, E.bidx[d]])) if post is None else post
        if post is None and QTAP is not None:
            QTAP(l, d, q[s])
        o.append(attend(q[s], k[s], v[s], Kh, Vh, pos, kmax, scale))
    return torch.cat(o)


def hblock_f(E, blk, x, pe, deps, l, pos, kmax, rec=None, post=None):
    q, k, v = E._hqkv(blk, x, pe)
    y = lanes_f(E, l, deps, q[:, :, 0], k[:, :, 0], v[:, :, 0], pos, kmax, 1.0 / math.sqrt(E.hd), post)
    a = blk.attn.proj(y.reshape(x.shape[0], 1, -1))
    u = blk.norm_2(a + x)
    f = blk.mlp(blk.norm_3(u))
    if rec is not None:
        rec.r.append(x), rec.a.append(a), rec.u.append(u), rec.m.append(f)
    return blk.norm_4(f + u)


def core_f(E, deps, X, e, pos, kmax, rec=None):
    """X [W,B,H] float -> [W,B,H] float"""
    W, B = X.shape[0], X.shape[1]
    _, posids, pe = E.group_ctx(0, W, pos, kmax)
    h = X.reshape(W * B, 1, -1).to(E.dtype)
    if E.fam == "ouro":
        for l, ly in enumerate(E.m.model.layers[:E.L]):
            at, z = ly.self_attn, ly.input_layernorm(h)
            q, k, v = (f(z).view(W * B, 1, -1, at.head_dim).transpose(1, 2) for f in (at.q_proj, at.k_proj, at.v_proj))
            q, k = E.rotary(q, k, *pe)
            a = ly.input_layernorm_2(at.o_proj(lanes_f(E, l, deps, q[:, :, 0], k[:, :, 0], v[:, :, 0], pos, kmax, at.scaling).reshape(W * B, 1, -1)))
            u = h + a
            f = ly.post_attention_layernorm_2(ly.mlp(ly.post_attention_layernorm(u)))
            if rec is not None:
                rec.r.append(h), rec.a.append(a), rec.u.append(u), rec.m.append(f)
            h = u + f
        if rec is not None:
            rec.r.append(h)
        h = E.m.model.norm(h)
    else:
        h = E.m.transformer.adapter(torch.cat([h, e.repeat(W, 1, 1).to(E.dtype)], -1))
        for l, blk in enumerate(E.m.transformer.core_block):
            h = hblock_f(E, blk, h, pe, deps, l, pos, kmax, rec)
        if rec is not None:
            rec.r.append(h)
    return h[:, 0].float().view(W, B, -1)


def readout_f(E, h, pos, kmax):
    x = h[:, None].to(E.dtype)
    if E.fam == "huginn":
        _, posids, pe = E.group_ctx(0, 1, pos, kmax)
        x = E.m.transformer.ln_f(x)
        for j, blk in enumerate(E.m.transformer.coda):
            x = hblock_f(E, blk, x, pe, (0,), None, pos, kmax, None, post=(E.Kpost[j], E.Vpost[j]))
        x = E.m.transformer.ln_f(x)
    return E.m.lm_head(x)[:, 0].float()


class RigG(Rig14):
    def __init__(self, E, arm, r, ret=None):
        super().__init__(E, arm, ret, mem=r.mem)
        self.r, self.own_mem, self.eps, self.z_ = r, False, {}, {}

    def group(self, i0, X, e, pos, kmax, oracle=False):
        self.nF += 1
        W, ru = X.shape[0], self.arm.y3.get("ru", "")
        if ru and not oracle and W > 1 and i0 > 0:                 # the same substitution as Rig13.group (missing in lf_v13's copy, which was only used without ru)
            si = next(n for n, (a, w, _) in enumerate(self.arm.segs) if a == i0 and w == W)
            if self.arm.y3.get("rw", str(si)) == str(si):
                av = self.arm.win[si][0] if si in self.arm.win else i0 + W - 1
                X = torch.stack([self.raw_at(i0 + k) if (k == 0 and "s" in ru) or (k > 0 and "c" in ru and i0 + k <= av) else X[k] for k in range(W)])
                self._ru[si] = X
        self.lane_evals += W
        return core_f(self.E, self.E.lanes or tuple(range(i0, i0 + W)), X, e, pos, kmax, self.E.rec)

    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        Z = super().corr10(X, Y, a, W, S, si, e, pos, kmax)
        E_ = torch.zeros(W, *Z.shape[1:], device=Z.device, requires_grad=True)
        self.eps[si] = E_
        Z = Z + torch.cat([torch.zeros_like(Z[:1]), E_])
        self.z_[si] = (X.detach(), Y.detach(), Z.detach())
        return Z

    def correct(self, X, Y, a, W, ps, si, e, pos, kmax):
        """arms without H take this branch of run10"""
        return self._plain(X, Y, W, si)

    def _plain(self, X, Y, W, si):
        E_ = torch.zeros(W, *Y.shape[1:], device=Y.device, requires_grad=True)
        self.eps[si] = E_
        Z = torch.cat([X[:1], Y + E_])
        self.z_[si] = (X.detach(), Y.detach(), Z.detach())
        return Z

    def write10(self, *a):
        pass

    def kv_write(self, *a):
        pass

    def write9(self, *a):
        pass

    def remember(self, *a):
        pass

    def grad_run(self, h0, e, pos, kmax):
        """-> final hidden; graph kept. Memories are those of the real rig BEFORE this token is stored"""
        self.eps, self.z_, self.mems, self.pr, self.rings = {}, {}, self.r.mems, self.r.pr, self.r.rings
        self.kvf, self.mem, self.dst = self.r.kvf, self.r.mem, self.r.dst
        self.trace = None
        keep = (self.E.rec, self.E.lanes, self.E.probe)
        with torch.enable_grad():
            out = self.run10(h0, e, pos, kmax)
        self.E.rec, self.E.lanes, self.E.probe = keep
        return out
