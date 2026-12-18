"""lf_v4 physical engine: lf_v3 PhysEngine + grouped calls over an ARBITRARY lane-depth list.

lf_v3 grouped calls evaluate lanes at the contiguous depths i0..i0+W-1. The dependency-aware executor evaluates only the
unique (bank, input) lanes of a round, whose depths are generally not contiguous; lf_v3 therefore issued one backbone call
per unique lane, which at small batch is launch-bound (Ouro 1:1/3:2: 5 calls instead of 3 grouped rounds, slower than the
unpruned fold). With E.lanes set to a depth list, one call evaluates all of them: each lane writes its own scratch slot
(index_put over the list) and attends to the bank of its own depth; lanes reading the same bank still share one attention
over the history (runs of equal bank are formed after a stable sort by bank, then scattered back).
Everything else is the lf_v3 engine (same banks, same commit, same kernels).
"""
from __future__ import annotations

import torch

from .lf_v3_engine import PhysEngine


class PhysEngine4(PhysEngine):
    lanes = None  # tuple of depths for the next grouped call (None = lf_v3 contiguous semantics)
    _lt = {}

    def _lane_t(self):
        k = (self.lanes, str(self.dev))
        if k not in PhysEngine4._lt:
            PhysEngine4._lt[k] = torch.tensor(self.lanes, device=self.dev, dtype=torch.long)
        return PhysEngine4._lt[k]

    def _core_update(self, l, i0, k, v, ctx):
        if self.lanes is None or (ctx.mode == "fill" and ctx.contig):
            return super()._core_update(l, i0, k, v, ctx)
        W = len(self.lanes)
        kk = k[:, :, 0].view(W, self.B, self.nkv, self.hd)
        vv = v[:, :, 0].view(W, self.B, self.nkv, self.hd)
        idx = self._lane_t()
        self.Ks[l].index_copy_(0, idx, kk)
        self.Vs[l].index_copy_(0, idx, vv)
        self._pend = (l, i0, W, kk, vv, ctx)
        return k, v

    def lanes_attention(self, l, i0, W, q, k, v, ctx, scale, win):
        if self.lanes is None:
            return super().lanes_attention(l, i0, W, q, k, v, ctx, scale, win)
        assert self.adapt is None, "bank adapters are not supported with lane lists"
        pos = ctx.posids.view(W, self.B)[0]
        out = torch.empty_like(q)
        banks = [self.bidx[d] for d in self.lanes]
        order = sorted(range(W), key=lambda j: banks[j])  # static python: graph safe
        j = 0
        while j < W:
            p = banks[order[j]]
            j2 = j + 1
            while j2 < W and banks[order[j2]] == p:
                j2 += 1
            sel = order[j:j2]
            if sel == list(range(sel[0], sel[0] + len(sel))):
                s = slice(sel[0], sel[-1] + 1)
                out[s] = self._attend(q[s], k[s], v[s], self.Kb[l, p], self.Vb[l, p], pos, ctx.kmax, scale, win)
            else:
                key = (tuple(sel), str(q.device))
                if key not in PhysEngine4._lt:
                    PhysEngine4._lt[key] = torch.tensor(sel, device=q.device, dtype=torch.long)
                it = PhysEngine4._lt[key]
                out[it] = self._attend(q[it], k[it], v[it], self.Kb[l, p], self.Vb[l, p], pos, ctx.kmax, scale, win)
            j = j2
        return out


def compile_submodules(model):
    """kernel fusion for the native decoder layers without touching attention / cache code: torch.compile (inductor default mode,
    no internal CUDA graphs, dynamic=False) of every MLP and every normalization module (pure tensor -> tensor functions).
    Used identically by native baselines and LF items (fair timing). Returns the number of compiled modules."""
    import torch._dynamo
    # every instance shares its class's forward code object: one cache entry per (instance, shape) -> raise the limits
    torch._dynamo.config.cache_size_limit = 1 << 16
    torch._dynamo.config.accumulated_cache_size_limit = 1 << 20
    n = 0
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls.endswith(("MLP", "RMSNorm", "L2Norm")) or cls in ("LayerNorm",):
            mod.forward = torch.compile(mod.forward, dynamic=False, fullgraph=True)
            n += 1
    return n
