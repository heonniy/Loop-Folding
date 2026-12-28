"""time of the attention + merge kernels alone against the memory-bandwidth floor, over split counts, tile sizes and warps.  python scripts/lf_v15_micro.py --geo ouro|huginn|dory"""
import argparse, itertools, statistics as st
import torch
from loopfold.kernels import lf_v15_kernels as K
ap = argparse.ArgumentParser(); ap.add_argument("--geo"); ap.add_argument("--ctx", type=int, default=2048); a = ap.parse_args()
nh, nkv, hd, il, nm = dict(ouro=(16, 16, 128, False, False), huginn=(55, 55, 96, True, False), dory=(16, 4, 256, False, True))[a.geo]
D = 8; dt = torch.bfloat16; dev = "cuda"
def ev(f, n=20):
    f(); G = torch.cuda.CUDAGraph()
    with torch.cuda.graph(G):
        for _ in range(n): f()
    for _ in range(5): G.replay()
    x, y, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for _ in range(11): x.record(); G.replay(); y.record(); y.synchronize(); t.append(x.elapsed_time(y) / n * 1e3)
    return st.median(t)
x = torch.zeros(4 << 30, dtype=torch.uint8, device=dev); print("read bandwidth TB/s", round((4 << 30) / ev(lambda: x.view(torch.int64).sum(), 3) / 1e6, 2)); del x
for B, W in ((1, 1), (1, 2), (1, 3), (1, 4), (1, 8), (2, 1), (4, 1), (4, 3), (8, 1), (8, 3), (8, 4), (16, 1), (16, 3)):
    N = B * W; KB, VB = (torch.zeros(W, B, nkv, a.ctx + 8, hd, device=dev, dtype=dt).normal_() for _ in range(2)); q = torch.randn(N, (nh + 2 * nkv) * hd, device=dev, dtype=dt); KS, VS = (torch.zeros(W + 1, B, nkv, hd, device=dev, dtype=dt) for _ in range(2))
    c = torch.ones(a.ctx + 8, hd, device=dev, dtype=torch.float32 if il else dt); dep = torch.arange(W, device=dev, dtype=torch.int32); pos = torch.full((N,), a.ctx, device=dev, dtype=torch.int32); out = torch.empty(N, nh * hd, device=dev, dtype=dt)
    r = []
    for ns, bn, nw in itertools.product((1, 2, 4, 8, 16, 32), (8, 16, 32), (1, 2)):
        if N * nkv * ns > 8192: continue
        try: r.append((ev(lambda: K.attention(q, KB, VB, KS, VS, dep, dep, pos, c, c, B, nh, nkv, hd, .1, None, out, il=il, norm=nm, ns=ns, bn=bn, nw=nw)), ns, bn, nw))
        except Exception as e: print("x", ns, bn, nw, str(e)[:80])
    r.sort(); fl = N * nkv * a.ctx * hd * 4 / 4.8e12 * 1e6
    print(f"B{B} W{W} floor {fl:.1f} us | best", [(round(t, 1), *k) for t, *k in r[:4]], "| by ns at 16,1", {k[0]: round(t, 1) for t, *k in sorted(r, key=lambda z: z[1]) if tuple(k[1:]) == (16, 1)}, flush=True)
