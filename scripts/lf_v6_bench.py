"""lf_v6 systems timing (copy of lf_v5_bench with the lf_v6 executors: Arm6 / Rig6, warm-start mixing st=mix): real H200 BF16 whole-token decode latency, throughput and memory, using the SAME executor as
scripts/lf_v5_roll.py --exec pruned (lf_v4_rig.Rig4.run_pruned) or --exec full (Rig4.run).

items: 'name=<kind>|<sched>|<map>|<impl>|<corr>[|<kv>][|<depth>]'  (kind phys = Rig4.run, pruned = Rig4.run_pruned,
native = old engine native sequential decode at <depth>; map/sched over <depth>, default the model depth)
lf_v3 notes follow.

items: 'name=<kind>|<sched>|<map>|<impl>|<corr>[|<kv>]'
  native   old engine, one bank per loop, native sequential decode (sched / map / impl ignored)
  logical  old engine (one bank per loop) running the schedule as grouped calls on zero-copy per-loop views; after the token
           every loop's bank is overwritten with its mapped bank (the lf_v2 'last' / 'share' implementation)
  phys     PhysEngine: P persistent banks + current-token scratch; impl fused (S1+S2 shared-history attention) | gather
           (S1 alone: history materialised per lane) | math (FP32 reference)
  pruned   phys + dependency-aware lane elimination (S3): the cold-Jacobi DAG is built symbolically; a lane is evaluated
           only if its (bank, input) key is new in this token; duplicate lanes alias the evaluated slot (exact)
corr: an lf_v3_rig.Arm3 corrector ('jac', 'ps.ext.sec', ...); kv: map | lx:<key>
Every step = embedding/prelude + rounds + corrections + coda/head + KV commit, captured as one CUDA graph per (item, B, ctx)
and replayed (synchronised CUDA events: median / p95 of n x reps). Peak memory = torch.cuda.max_memory_allocated during
the item. --kernels 1 adds an eager torch.profiler kernel breakdown (no Nsight on this host).
python scripts/lf_v3_bench.py --model huginn --items 'nat=native;p8=phys|s24/1:1+|last|fused|jac' --Bs 1,16 --ctxs 2048 --out r.json
"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold.lf_v3_engine import parse_map  # noqa: E402
from loopfold.lf_v4_engine import PhysEngine4 as PhysEngine  # noqa: E402
from loopfold.lf_v4_rig import r2_to, expand4, check_map
from loopfold.lf_v6_rig import Arm6 as Arm4, Rig6 as Rig4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--profile", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,2,4,8,16,32")
ap.add_argument("--ctxs", default="512,2048,4096")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warm", type=int, default=20)
ap.add_argument("--kernels", type=int, default=0)
ap.add_argument("--parity", type=int, default=1)
ap.add_argument("--compile", type=int, default=0, help="1: torch.compile the native MLP and norm submodules (pure tensor "
                "functions; applied to EVERY item, native baselines included, so ratios stay fair)")
a = ap.parse_args()
spec = MODELS[a.model]
D, FAM = spec.d_ref, spec.family
model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
if a.compile:
    from loopfold.lf_v4_engine import compile_submodules
    print("compiled submodules:", compile_submodules(model), flush=True)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
PROF = {"kv": {}, "hid": {}, "r2": {}, "d4": {}}
for pf in [p for p in a.profile.split(",") if p]:
    q = torch.load(os.path.expandvars(pf), map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
for grp in PROF["kv"].values():
    grp["coef"] = grp["coef"].float().cuda()
PROF["hid"] = {k: v.float().cuda() for k, v in PROF["hid"].items()}
r2_to(PROF)


class Item:
    def __init__(self, s):
        self.name, _, body = s.partition("=")
        p = (body.split("|") + [""] * 7)[:7]
        self.kind = p[0]
        self.depth = int(p[6]) if p[6] else D
        self.sched = p[1] or "1:1+"
        PRIMARY = {"huginn": "last", "ouro": "0_1_3_3", "dory": "last"}
        mp = PRIMARY[FAM] if (p[2] or "primary") == "primary" else p[2]
        self.map = list(range(self.depth)) if self.kind == "native" else parse_map(mp, self.depth, FAM)
        self.impl = p[3] or "fused"
        cr, _, hd = (p[4] or "jac").partition(">")  # 'corr>hm:<key>[.ret]': with the lf_v2 commit-time hidden corrector
        self.arm = Arm4("x=" + cr + "|" + hd + "|" + (p[5] or "map"))
        self.segs = expand4(self.sched, self.depth)
        if self.kind != "native":
            check_map(self.segs, self.map)
        self.rounds = sum(s[2] for s in self.segs)
        self.lanes = sum(s[1] * s[2] for s in self.segs)


def fill(eng, ctx):
    """synthetic but finite history of length ctx for every row (timing does not depend on values)"""
    g = torch.Generator(device="cuda").manual_seed(0)
    bufs = [eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost] + ([eng.Kb, eng.Vb] if isinstance(eng, PhysEngine) else [eng.Kcore, eng.Vcore])
    for z in bufs:
        z.normal_(0, 0.5, generator=g)
    eng.pos.fill_(ctx)
    if eng.fam == "huginn":
        for b in range(eng.B):
            eng.set_s0(b, b)


class Step:
    """one whole decode token of an item on engine E, CUDA-graph capturable (no host sync)"""

    def __init__(self, it, B, T):
        self.it = it
        if it.kind == "native":
            self.E = Engine(spec, model, B=B, T=T, D=it.depth)
        elif it.kind == "logical":
            self.E = Engine(spec, model, B=B, T=T, D=it.depth)
            self.mp = torch.tensor(it.map, device="cuda")
        else:
            self.E = PhysEngine(spec, model, B=B, T=T, D=it.depth, bank_map=it.map, impl=it.impl)
        self.rig = None if it.kind == "native" else Rig4(self.E, it.segs, [it.arm], profile=PROF)
        self.tok = torch.zeros(B, dtype=torch.long, device="cuda")
        self.live = 0

    def close(self):
        if isinstance(self.E, PhysEngine):
            self.E.close()

    @torch.no_grad()
    def __call__(self, kmax):
        E, it = self.E, self.it
        if it.kind == "native":
            return E.decode(self.tok, it.depth, static_kmax=kmax)
        pos = E.pos.clone()
        h0, e, c = self.rig.begin(self.tok, pos, kmax)
        if getattr(it.arm, "sv", None) is not None or getattr(it.arm, "d4", None) is not None:  # lf_v5 executors
            res = self.rig.run_arm(h0, e, pos, kmax)
            self.live = res["live"]
        elif it.arm.r2 is not None:  # D4 two-round executor
            res = self.rig.run_r2(h0, e, pos, kmax)
            self.live = res["live"]
        elif it.kind in ("pruned", "gpruned"):
            fin, xc = self.pruned(h0, e, pos, kmax, grouped=it.kind == "gpruned")
            res = {"final": fin, "xc": xc}
        else:
            res = self.rig.run(h0, e, pos, kmax)
        lg = self.rig.readout(res["final"], c)
        if it.kind == "logical":
            ar = torch.arange(E.B, device="cuda")
            for buf in (E.Kcore, E.Vcore):
                cur = buf[:, :, ar, :, pos]  # [B,L,D,nkv,hd]
                buf[:, :, ar, :, pos] = cur[:, :, self.mp]
        else:
            self.rig.commit(res, e, c[1])
        E.pos += 1
        return lg

    def pruned(self, h0, e, pos, kmax, grouped=False):
        res = self.rig.run_pruned(h0, e, pos, kmax, grouped=grouped)
        self.live = res["live"]
        return res["final"], res["xc"]


def timeit(fn, n, reps):
    ts = []
    for _ in range(reps):
        st_, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(n):
            st_.record()
            fn()
            en.record()
            en.synchronize()
            ts.append(st_.elapsed_time(en))
    ts.sort()
    return st.median(ts), ts[int(0.95 * (len(ts) - 1))]


def kernels(fn):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
    cat = {}
    for ev in prof.key_averages():
        if ev.device_type is None or "cuda" not in str(ev.device_type).lower():
            continue
        n = ev.key.lower()
        t = ev.device_time_total / 5 / 1000.0  # ms per step
        if t <= 0:
            continue
        if n.startswith("_partial") or n.startswith("_combine"):
            c = "attention_triton"
        elif any(s in n for s in ("fmha", "attention", "flash", "efficient")):
            c = "attention"
        elif any(s in n for s in ("gemm", "gemv", "cutlass", "xmma", "sm90", "cublas", "matmul", "nvjet")):
            c = "gemm"
        elif any(s in n for s in ("index", "copy", "scatter", "gather", "cat", "fill")):
            c = "copy_index"
        elif any(s in n for s in ("norm", "reduce", "softmax", "mean", "sum")):
            c = "norm_reduce"
        else:
            c = "elementwise_other"
        cat[c] = cat.get(c, 0.0) + t
        cat["_n_kernels"] = cat.get("_n_kernels", 0) + ev.count / 5
    return cat


def kv_bytes(E):
    zs = [E.Kpre, E.Vpre, E.Kpost, E.Vpost] + ([E.Kb, E.Vb, E.Ks, E.Vs] if isinstance(E, PhysEngine) else [E.Kcore, E.Vcore])
    return sum(z.numel() * z.element_size() for z in zs)


ITEMS = [Item(s) for s in a.items.split(";") if s]
res = []
for B in [int(x) for x in a.Bs.split(",")]:
    for ctx in [int(x) for x in a.ctxs.split(",")]:
        kb = ((ctx + a.n * a.reps + a.warm + 64 + 255) // 256) * 256
        T = kb + 8
        base = None
        for it in ITEMS:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m0 = torch.cuda.memory_allocated()
            try:
                s = Step(it, B, T)
                fill(s.E, ctx)
                kvb = kv_bytes(s.E)
                par = None
                if a.parity and it.kind in ("pruned", "gpruned"):  # NOTE synthetic history: a chaotic model (Dory) amplifies BF16 batch-shape noise here; quality-level parity is measured by lf_v4_roll --exec full vs pruned  # pruned == unpruned fold on the same state (exact up to kernels)
                    saved = s.E.pos.clone()
                    s(kb)  # populate stateful predictors (rig.prev) so both executors see the same warm state
                    s.E.pos.copy_(saved)
                    prev = None if s.rig.prev is None else s.rig.prev.clone()
                    lg_p = s(kb).clone()
                    s.E.pos.copy_(saved)
                    s.rig.prev = prev
                    kd = s.it.kind
                    s.it.kind = "phys"
                    lg_f = s(kb).clone()
                    s.it.kind = kd
                    s.E.pos.copy_(saved)
                    par = ((lg_p - lg_f).abs().max() / lg_f.abs().max()).item()
                sv = s.E.pos.clone()
                strm = torch.cuda.Stream()
                strm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(strm):
                    for _ in range(2):
                        s(kb)
                torch.cuda.current_stream().wait_stream(strm)
                s.E.pos.copy_(sv)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s(kb)
                s.E.pos.copy_(sv)
                for _ in range(a.warm):
                    g.replay()
                med, p95 = timeit(g.replay, a.n, a.reps)
                ker = kernels(lambda: s(kb)) if a.kernels else None
                peak = torch.cuda.max_memory_allocated() - m0
                r = dict(model=a.model, item=it.name, kind=it.kind, depth=it.depth, sched=it.sched, map=it.map, impl=it.impl, corr=it.arm.raw,
                         kv=it.arm.kv, B=B, ctx=ctx, ms=med, p95=p95, tok_s=B / med * 1000, rounds=it.rounds, lane_evals=it.lanes,
                         live_lanes=s.live or None, kv_bytes=kvb, peak_bytes=peak, kernels=ker, pruned_parity=par)
                if it.kind == "native" and it.depth == D and base is None:
                    base = med
                r["speedup"] = None if base is None else base / med
                res.append(r)
                print(f"{a.model} B{B} ctx{ctx} {it.name:16s} {med:8.3f} ms p95 {p95:8.3f} x{(base or med) / med:5.2f} "
                      f"kv {kvb / 2**30:6.2f}G peak {peak / 2**30:6.2f}G" + (f" parity {par:.1e}" if par is not None else "")
                      + (f" live {s.live}" if s.live else "") + ("" if not ker else " " + " ".join(f"{k}:{v:.2f}" for k, v in ker.items())), flush=True)
                s.close()
                del s, g
            except torch.OutOfMemoryError:
                print(f"{a.model} B{B} ctx{ctx} {it.name:16s} OOM", flush=True)
                res.append(dict(model=a.model, item=it.name, kind=it.kind, B=B, ctx=ctx, oom=True))
                torch.cuda.empty_cache()
        json.dump(res, open(a.out, "w"), indent=1)
print("ALLDONE")
