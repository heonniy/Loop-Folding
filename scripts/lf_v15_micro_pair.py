"""attention + merge time of two tokens on one bank: one shared pass (pair) against two lanes, over split counts and tile sizes.  python scripts/lf_v15_micro_pair.py --geo ouro"""
import argparse, itertools
import torch
from loopfold.kernels import lf_v15_kernels as K
from lf_v15_micro_util import ev
ap = argparse.ArgumentParser(); ap.add_argument("--geo"); ap.add_argument("--ctx", type=int, default=2048); a = ap.parse_args()
nh, nkv, hd, il, nm = dict(ouro=(16, 16, 128, False, False), huginn=(55, 55, 96, True, False), dory=(16, 4, 256, False, True))[a.geo]; dt, dev = torch.bfloat16, "cuda"
for B in (1, 2, 4, 8, 16):
    for W in (2, 3):
        N = B * W; KB, VB = (torch.zeros(W, B, nkv, a.ctx + 8, hd, device=dev, dtype=dt).normal_() for _ in range(2)); q = torch.randn(N, (nh + 2 * nkv) * hd, device=dev, dtype=dt); c = torch.ones(a.ctx + 8, hd, device=dev, dtype=torch.float32 if il else dt); out = torch.empty(N, nh * hd, device=dev, dtype=dt)
        dep = torch.tensor([0, 1, 1][3 - W:], device=dev, dtype=torch.int32); pos = torch.full((N,), a.ctx, device=dev, dtype=torch.int32); pos[N - 2 * B:N - B] -= 1
        f = lambda **k: K.attention(q, KB, VB, None, None, dep, None, pos, c, c, B, nh, nkv, hd, .1, None, out, il=il, norm=nm, **k)  # noqa: E731
        two = ev(lambda: f(put=(W - 2, W - 1))); r = []
        for ns, bn, nw in itertools.product((None, 4, 8, 16, 32), (8, 16), (1, 2)): r.append((round(ev(lambda: f(pair=True, ns=ns, bn=bn, nw=nw)), 1), ns, bn, nw))
        d = r[0][0]; r.sort(key=lambda z: z[0]); print(f"{a.geo} B{B} W{W} floor pair {B * (W - 1) * nkv * a.ctx * hd * 4 / 4.8e6:.1f} two {B * W * nkv * a.ctx * hd * 4 / 4.8e6:.1f} us | two lanes {two:.1f} | pair default {d} best {r[:3]}", flush=True)
