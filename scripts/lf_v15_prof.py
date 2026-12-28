"""kernel-level time of one call (profiler, eager) next to its graph time.  python scripts/lf_v15_prof.py --model ouro14t --B 1 --W 1"""
import argparse, collections
import torch
from torch.profiler import profile, ProfilerActivity
from lf_v7_roll import setup
from loopfold.lf_v15_engine import Eng15
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--BW", default="1.1,1.3,8.1,8.3"); ap.add_argument("--ctx", type=int, default=2048); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); D = spec.d_ref
with torch.no_grad():
    for t in a.BW.split(","):
        B, W = map(int, t.split(".")); E = Eng15(spec, model, B=B, T=a.ctx + 64, D=D); E.pos.fill_(a.ctx); e = None if spec.family == "ouro" else torch.zeros(W * B, 1, E.H, device="cuda", dtype=E.dtype) + .01
        def f():
            c, p, q = E.group_ctx(0, W, E.pos, 0); E.core(0, torch.ones(W * B, 1, E.H, device="cuda", dtype=E.dtype) * .01, e, p, c, q)
        f(); f()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as P:
            f(); torch.cuda.synchronize()
        d = collections.defaultdict(lambda: [0, 0.0])
        for v in P.events():
            if v.device_type.name == "CUDA" and "Synchron" not in v.name: d[v.name[:60]][0] += 1; d[v.name[:60]][1] += v.device_time_total if hasattr(v, "device_time_total") else v.cuda_time_total
        tot = sum(x[1] for x in d.values()); G = torch.cuda.CUDAGraph()
        with torch.cuda.graph(G): f()
        for _ in range(9): G.replay()
        x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); x.record(); [G.replay() for _ in range(20)]; y.record(); y.synchronize()
        print(f"{a.model} B{B} W{W}: graph {x.elapsed_time(y) / 20 * 1e3:.0f} us, sum of kernels {tot:.0f} us, {sum(x[0] for x in d.values())} kernels, {E.L} layers")
        for k, (n, u) in sorted(d.items(), key=lambda z: -z[1][1])[:9]: print(f"    {u:7.0f} us  n={n:4d}  {u / n:6.1f} each  {k}")
        del E, G; torch.cuda.empty_cache()
