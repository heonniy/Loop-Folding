"""lf_v15 rig: Rig14's rules on the fused engine (lf_v15_engine). No rule changes; only how observables are obtained:
  branch sums a / m of a lane come from the fused kernels' running sums (not from a list of per-layer tensors);  RoPE of a stale K uses the engine's table."""
from __future__ import annotations

import torch

from .lf_v14_rig import ALLOW, Arm14, Rig14, arm_id14, layers  # noqa: F401
from .lf_v15_engine import Eng15  # noqa: F401


def rothalf(x, il):
    if il:
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack([-b, a], -1).flatten(-2)
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


class Rot:
    """R(pos) k and its inverse with the table the decode kernel uses; k [..., B, nkv, hd]"""

    def __init__(self, E, pos):
        c, s = E.cs[None] if None in E.cs else next(iter(E.cs.values()))
        self.c, self.s, self.il = c[pos].float()[:, None], s[pos].float()[:, None], E.mode == 1

    def rot(self, k, inv=False):
        k = k.float()
        return k * self.c + (-1 if inv else 1) * rothalf(k, self.il) * self.s


class Rig15(Rig14):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem)
        E.rec_full = bool(getattr(arm, "layers", None))

    def branch(self, w, i):
        q, j = self.lrec[i]
        if not hasattr(q, "sum"):
            return sum(t[:, 0].float() for t in [self.pick(w, l, [i]) for l in range(self.L)])
        return q.sum[0 if w == "a" else 1][j * self.Bd:(j + 1) * self.Bd]

    def ft13(self, f, X, Y, Zc, j, si, e):
        if f in ("a", "ml"):
            return self.branch(f[0], self.arm.segs[si][0] + j)
        if f in ("a2", "a3", "m2", "m3"):
            return self.branch(f[0], int(f[1]))
        return super().ft13(f, X, Y, Zc, j, si, e)

    def direction(self, k, i, j, X, Y, d, pos):
        if k in ("la", "lm"):
            return self.branch("a" if k == "la" else "m", i)
        return super().direction(k, i, j, X, Y, d, pos)

    def rope10(self, pos):
        self._rh = Rot(self.E, pos)

    def rotk(self, k):
        return self._rh.rot(k)

    def unrot(self, k):
        return self._rh.rot(k, inv=True)
