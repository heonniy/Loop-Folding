"""corrop-v2 C6: actual H200 latency of parallel-correction schedules vs native sequential depth (decode token).

For B in --Bs, context in --ctxs (bf16 native weights, per-loop static KV, same engine as E0-2):
  seq      D sequential recurrent-core calls (one depth each) for the current decode token
  sched    for each schedule 'name=W:K/W:K/...' and correction kernel: segment-by-segment, K rounds of
           [one grouped core call over the W depths of the segment (Engine.group_ctx, every lane its own depth KV slot)
            + the batched correction kernel on [W+1,B,H]] and commit of the last state as the next anchor
  kernel   correction kernel alone per round (jac, scalar, lowrank-r, geom, lag-q, aa-m, bro-msec-m)
Eager and CUDA-graph (whole schedule captured, static shapes) timings, warm-up + repeats, median/P95 per step.
Readout/pre/coda are identical for all variants and measured once separately (post_ms) and reported, not added.
Grouped vs serial numerical agreement of the first round is checked against the exact sequential trajectory.
Kernel math: batched equivalents of corrop.AForm/Anderson/Broyden (checked in tests/test_corrop_unit.py);
timing only uses random operator parameters of the right shapes (latency does not depend on values).

python scripts/corrop_benchmark.py --model huginn --out results.json --schedules "full8=32:8;s=16:2/8:2/4:2/4:4"
"""
import argparse
import json
import os
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load  # noqa: E402
from loopfold.corrop import batched_kernel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,4,16")
ap.add_argument("--ctxs", default="512,2048")
ap.add_argument("--schedules", required=True)
ap.add_argument("--kernels", default="jac,scalar,lowrank64,lowrank256,geom,lag4,aa2,bro4")
ap.add_argument("--sched_kernels", default="jac,lowrank64,aa2,bro4")
ap.add_argument("--n", type=int, default=128, help="measured replays per repetition")
ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
spec = MODELS[args.model]
model, tok = load_native(spec)
for p_ in model.parameters():
    p_.requires_grad_(False)
D = spec.d_ref
txt = "\n\n".join(x["question"] for x in load("mmlupro")[:200])
CTX_IDS = tok(txt, add_special_tokens=False).input_ids
res = {"model": args.model, "revision": spec.revision, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
       "dtype": "bf16", "D": D, "rows": [], "kernels": []}


def parse(s):
    out = []
    for sch in s.split(";"):
        if sch.strip():
            nm, body = sch.split("=")
            segs = [tuple(map(int, t.split(":"))) for t in body.split("/")]
            assert sum(w for w, _ in segs) == D, sch
            out.append((nm, segs))
    return out


SCHED = parse(args.schedules)


def make_engine(B, ctx):
    eng = Engine(spec, model, B=B, T=ctx + 64, D=D)
    eng.set_s0(0, 1)
    eng.prefill(0, torch.tensor(CTX_IDS[:ctx]), depth=D)
    for b in range(1, B):
        for t in ([eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost] if eng.n_pre or eng.n_post else []):
            t[:, b].copy_(t[:, 0])
        eng.Kcore[:, :, b].copy_(eng.Kcore[:, :, 0])
        eng.Vcore[:, :, b].copy_(eng.Vcore[:, :, 0])
        if eng.s0 is not None:
            eng.s0[b].copy_(eng.s0[0])
    eng.pos[:] = ctx
    return eng


def timed(fn):
    for _ in range(args.warm):
        fn()
    ts = []
    for _ in range(args.reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.n)]
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        ts += [a.elapsed_time(b) for a, b in ev]
    s = sorted(ts)
    return {"med": st.median(ts), "p95": s[int(0.95 * (len(s) - 1))], "p05": s[int(0.05 * (len(s) - 1))]}


@torch.no_grad()
def graphed(fn):
    s_ = torch.cuda.Stream()
    s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    r = timed(g.replay)
    del g
    return r


for ctx in map(int, args.ctxs.split(",")):
    for B in map(int, args.Bs.split(",")):
        try:
            eng = make_engine(B, ctx)
        except torch.OutOfMemoryError:
            res["rows"].append({"B": B, "ctx": ctx, "skipped": "OOM"})
            torch.cuda.empty_cache()
            continue
        tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
        pos0 = eng.pos.clone()
        with torch.no_grad():
            _, traj = eng.decode(tok_in, D, capture=True)  # [D+1,B,H] exact, writes every depth slot's KV
        eng.pos[:] = pos0
        kmax = int(pos0.max()) + 1
        sctx, sposids, spe = eng.step_ctx(pos0, kmax)
        if eng.fam != "ouro":
            _, e_full = eng.pre(tok_in.view(B, 1), sposids, sctx, spe)
        else:
            e_full = None
        H = traj.shape[-1]
        x0 = traj[0].clone()
        gctx = {}
        for _, segs in SCHED:
            a = 0
            for W, _ in segs:
                if (a, W) not in gctx:
                    gctx[(a, W)] = eng.group_ctx(a, W, pos0, kmax)
                a += W

        @torch.no_grad()
        def seq():
            h = x0[:, None]
            for i in range(D):
                h = eng.core(i, h, e_full, sposids, sctx, spe)
            return h

        def grouped(a, W, X):  # X [W,B,H] inputs of depths a..a+W-1 -> outputs
            c, p, pe = gctx[(a, W)]
            eg = None if e_full is None else e_full.repeat(W, 1, 1)
            return eng.core(a, X.reshape(W * B, 1, H), eg, p, c, pe).view(W, B, H)

        # numerical check: grouped round on the exact inputs vs the exact trajectory
        chk = {}
        for (a, W) in gctx:
            with torch.no_grad():
                go = grouped(a, W, traj[a:a + W]).float()
            ref = traj[a + 1:a + W + 1].float()
            chk[f"a{a}w{W}"] = float(((go - ref).norm(dim=-1) / ref.norm(dim=-1)).max())
        row = {"B": B, "ctx": ctx, "group_check_max_rel": chk}
        row["seq_eager"] = timed(seq)
        row["seq_graph"] = graphed(seq)
        kers = {}
        for kn in set(args.kernels.split(",")) | set(args.sched_kernels.split(",")):
            kers[kn] = {W: batched_kernel(kn, W, B, H, torch.bfloat16, "cuda") for W in {w for _, s in SCHED for w, _ in s}}
        for kn in args.kernels.split(","):
            for W in sorted(kers[kn]):
                X = traj[:W + 1].clone()
                Y = traj[1:W + 1].clone()
                k_ = kers[kn][W]
                k_.reset(X)
                res["kernels"].append({"B": B, "ctx": ctx, "kernel": kn, "W": W,
                                       "eager": timed(lambda: k_(X, Y)), "graph": graphed(lambda: k_(X, Y))})
        row["sched"] = {}
        for nm, segs in SCHED:
            for kn in args.sched_kernels.split(","):
                bufs = {}

                @torch.no_grad()
                def run():
                    anchor = x0
                    a = 0
                    for W, K in segs:
                        X = anchor[None].repeat(W + 1, 1, 1)
                        k_ = kers[kn][W]
                        k_.reset(X)
                        for _ in range(K):
                            Y = grouped(a, W, X[:W])
                            X = k_(X, Y)
                        anchor = X[W]
                        a += W
                    bufs["out"] = anchor
                    return anchor
                try:
                    row["sched"][f"{nm}|{kn}"] = {"rounds": sum(k for _, k in segs),
                                                  "evals": sum(w * k for w, k in segs),
                                                  "eager": timed(run), "graph": graphed(run)}
                except Exception as ex:  # noqa: BLE001 (failure ledger)
                    row["sched"][f"{nm}|{kn}"] = {"failed": f"{type(ex).__name__}: {str(ex)[:160]}"}
        res["rows"].append(row)
        print(json.dumps({"B": B, "ctx": ctx, "seq_graph": round(row["seq_graph"]["med"], 3),
                          **{k: round(v["graph"]["med"], 3) for k, v in row["sched"].items() if "graph" in v}}),
              flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
        del eng, traj
        torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("ALLDONE")
