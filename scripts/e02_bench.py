"""E0-2: sequential depth bottleneck and single-GPU headroom (one model per GPU).

(a) fixed-length decode microbenchmark: B in {1,4,16,64}, context in {512,2048}, depth in {D, D/2};
    16 warm-up + 128 measured steps, 3 repetitions; CUDA events per step (outside the layer loop);
    eager vs CUDA graph (static shapes). TPOT median / P95, throughput, peak memory.
(b) recurrent share: per-section CUDA-event timing (pre / recurrent / post+head) in a separate eager pass.
(c) oracle-ready-state grouping diagnostic: exact captured states h_i..h_{i+W-1} of the current decode token,
    W independent recurrent-block evaluations serial (W calls x B rows) vs grouped (1 call x W*B rows,
    zero-copy view of the W per-depth KV slots), plus an ordinary request-batching control (one depth, W*B
    distinct request rows). Per-row output check against the sequential reference. No quality claim.
python scripts/e02_bench.py --model ouro14t --out results.json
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
from loopfold.data import load, build_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,4,16,64")
ap.add_argument("--ctxs", default="512,2048")
ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--mem_gb", type=float, default=125.0)
ap.add_argument("--parts", default="decode,share,group")
ap.add_argument("--nvtx", action="store_true")
ap.add_argument("--sdpa", default="default", choices=["default", "math", "efficient", "cudnn"])
args = ap.parse_args()
from loopfold.engine import set_sdpa  # noqa: E402
set_sdpa(args.sdpa)
torch.backends.cuda.matmul.allow_tf32 = False
spec = MODELS[args.model]
model, tok = load_native(spec)
D = spec.d_ref
depths = [D, D // 2]
res = {"model": args.model, "hf_id": spec.hf_id, "revision": spec.revision, "device": torch.cuda.get_device_name(),
       "torch": torch.__version__, "cuda": torch.version.cuda, "dtype": "bf16", "cache": "per-loop static KV",
       "decode": [], "share": [], "group": [], "skipped": []}
import transformers  # noqa: E402
res["transformers"] = transformers.__version__

# real-text context: concatenated benchmark prompts (content does not affect timing)
txt = "\n\n".join(x["question"] for x in load("mmlupro")[:200])
CTX_IDS = tok(txt, add_special_tokens=False).input_ids
weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
res["param_bytes"] = weights_bytes


def nvtx(name):
    return torch.cuda.nvtx.range(name) if args.nvtx else _Null()


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def fits(B, T, d):
    probe = Engine(spec, model, B=1, T=8, D=d)
    need = probe.kv_bytes_per_token(d) * T * B
    del probe
    if spec.family == "huginn":
        need += B * T * probe_H() * 2
    free = args.mem_gb * 1e9 - weights_bytes
    return need < 0.85 * free, need


def probe_H():
    c = model.config
    return getattr(c, "hidden_size", None) or c.n_embd


def make_engine(B, ctx, d, extra=args.warm + args.steps + 8):
    T = ctx + extra
    eng = Engine(spec, model, B=B, T=T, D=d)
    ids = torch.tensor(CTX_IDS[:ctx])
    eng.set_s0(0, 1)
    eng.prefill(0, ids, depth=d)
    for b in range(1, B):  # replicate row 0 (per-row copies: no large overlapping-broadcast temporaries)
        for t in ([eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost] if eng.n_pre or eng.n_post else []):
            t[:, b].copy_(t[:, 0])
        eng.Kcore[:, :, b].copy_(eng.Kcore[:, :, 0])
        eng.Vcore[:, :, b].copy_(eng.Vcore[:, :, 0])
        if eng.s0 is not None:
            eng.s0[b].copy_(eng.s0[0])
    eng.pos[:] = ctx
    return eng


def time_steps(fn, n):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev:
        a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in ev]


def pct(x, q):
    s = sorted(x)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


tok_in = None
if "decode" in args.parts:
    for d in depths:
        for ctx in map(int, args.ctxs.split(",")):
            for B in map(int, args.Bs.split(",")):
                ok, need = fits(B, ctx + args.warm + args.steps + 8, d)
                if not ok:
                    res["skipped"].append({"part": "decode", "B": B, "ctx": ctx, "depth": d, "reason": "kv_memory",
                                           "need_gb": need / 1e9})
                    print("skip", B, ctx, d, need / 1e9, flush=True)
                    continue
                try:
                    eng = make_engine(B, ctx, d)
                    tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
                    row = {"B": B, "ctx": ctx, "depth": d}
                    for mode in ("eager", "graph"):
                        times = []
                        for rep in range(args.reps):
                            eng.pos[:] = ctx
                            if mode == "eager":
                                f = lambda: eng.decode(tok_in, d)  # noqa: E731
                                time_steps(f, args.warm)
                                with nvtx(f"decode_eager_B{B}_c{ctx}_d{d}"):
                                    times += time_steps(f, args.steps)
                            else:
                                st_ = torch.cuda.Stream()
                                st_.wait_stream(torch.cuda.current_stream())
                                with torch.cuda.stream(st_):
                                    for _ in range(3):
                                        eng.decode(tok_in, d, static_kmax=True)
                                torch.cuda.current_stream().wait_stream(st_)
                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g):
                                    eng.decode(tok_in, d, static_kmax=True)
                                eng.pos[:] = ctx
                                f = g.replay
                                time_steps(f, args.warm)
                                with nvtx(f"decode_graph_B{B}_c{ctx}_d{d}"):
                                    times += time_steps(f, args.steps)
                                del g
                        reps = [times[i * args.steps:(i + 1) * args.steps] for i in range(args.reps)]
                        row[mode] = {"tpot_ms_median": st.median(times), "tpot_ms_p95": pct(times, 0.95),
                                     "tpot_ms_p05": pct(times, 0.05),
                                     "rep_medians": [st.median(r) for r in reps],
                                     "tok_per_s": B * 1000 / st.median(times)}
                    row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    row["kv_gb"] = eng.kv_bytes_per_token(d) * eng.T * B / 1e9
                    res["decode"].append(row)
                    print(json.dumps({k: (v if not isinstance(v, dict) else round(v["tpot_ms_median"], 3))
                                      for k, v in row.items()}), flush=True)
                    del eng
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                except torch.OutOfMemoryError:
                    res["skipped"].append({"part": "decode", "B": B, "ctx": ctx, "depth": d, "reason": "OOM"})
                    print("OOM", B, ctx, d, flush=True)
                    torch.cuda.empty_cache()
                json.dump(res, open(args.out, "w"), indent=1)


@torch.no_grad()
def sections(eng, d, tok_in):
    """per-section event timing of one decode step (separate pass; events between sections only)"""
    B = eng.B
    kmax = int(eng.pos.max()) + 1
    ctx_, posids, pe = eng.step_ctx(eng.pos.clone(), kmax)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    ev[0].record()
    h, e = eng.pre(tok_in.view(B, 1), posids, ctx_, pe)
    if eng.fam == "huginn":
        h = eng.s0[torch.arange(B, device="cuda"), eng.pos][:, None]
    ev[1].record()
    for i in range(d):
        h = eng.core(i, h, e, posids, ctx_, pe)
    ev[2].record()
    eng.head(eng.post_hidden(h, posids, ctx_, pe)[:, 0])
    ev[3].record()
    torch.cuda.synchronize()
    return [ev[i].elapsed_time(ev[i + 1]) for i in range(3)]


if "share" in args.parts:
    d = D
    for ctx in map(int, args.ctxs.split(",")):
        for B in map(int, args.Bs.split(",")):
            ok, _ = fits(B, ctx + 64, d)
            if not ok:
                continue
            eng = make_engine(B, ctx, d, extra=64)
            tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
            for _ in range(5):
                sections(eng, d, tok_in)
            S = [sections(eng, d, tok_in) for _ in range(30)]
            med = [st.median(x[i] for x in S) for i in range(3)]
            res["share"].append({"B": B, "ctx": ctx, "depth": d, "pre_ms": med[0], "recurrent_ms": med[1],
                                 "post_head_ms": med[2], "recurrent_share": med[1] / sum(med)})
            print("share", B, ctx, [round(x, 3) for x in med], round(med[1] / sum(med), 3), flush=True)
            del eng
            import gc; gc.collect()
            torch.cuda.empty_cache()
    json.dump(res, open(args.out, "w"), indent=1)


@torch.no_grad()
def time_call(fn, n=30, warm=5):
    for _ in range(warm):
        fn()
    t = time_steps(fn, n)
    return st.median(t), pct(t, 0.95)


@torch.no_grad()
def time_graph(fn, n=30, warm=5):
    """capture fn (static shapes; idempotent KV writes with exact inputs) into a CUDA graph and time replays"""
    s_ = torch.cuda.Stream()
    s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    r = time_call(g.replay, n, warm)
    del g
    return r


if "group" in args.parts:
    d = D
    Ws = [w for w in (1, 2, 4, 8) if w <= d]
    for ctx in map(int, args.ctxs.split(",")):
        for B in [b for b in map(int, args.Bs.split(",")) if b <= 16]:
            ok, _ = fits(B, ctx + 64, d)
            if not ok:
                continue
            eng = make_engine(B, ctx, d, extra=64)
            tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
            pos0 = eng.pos.clone()
            # exact sequential trajectory of the current token (writes the exact KV of every depth slot)
            _, traj = eng.decode(tok_in, d, capture=True)   # traj [d+1,B,H]
            eng.pos[:] = pos0
            kmax = int(pos0.max()) + 1
            if eng.fam != "ouro":
                c_, p_, pe_ = eng.step_ctx(pos0, kmax)
                _, e_full = eng.pre(tok_in.view(B, 1), p_, c_, pe_)
            else:
                e_full = None
            for W in Ws:
                i0 = (d - W) // 2
                sctx, sposids, spe = eng.step_ctx(pos0, kmax)
                gctx, gposids, gpe = eng.group_ctx(i0, W, pos0, kmax)
                Hin = traj[i0:i0 + W]                          # [W,B,H]
                eg = None if e_full is None else e_full.repeat(W, 1, 1)

                def serial():
                    return [eng.core(i0 + j, Hin[j][:, None], e_full, sposids, sctx, spe) for j in range(W)]

                def grouped():
                    return eng.core(i0, Hin.reshape(W * B, 1, -1), eg, gposids, gctx, gpe)

                outs = serial()
                go = grouped().view(W, B, -1)
                ref = traj[i0 + 1:i0 + W + 1].float()
                err_s = max(float((outs[j][:, 0].float() - ref[j]).norm() / ref[j].norm()) for j in range(W))
                err_g = max(float((go[j].float() - ref[j]).norm() / ref[j].norm()) for j in range(W))
                ts, ts95 = time_call(serial)
                tg, tg95 = time_call(grouped)
                with nvtx(f"group_serial_B{B}_c{ctx}_W{W}"):
                    gs_, gs95 = time_graph(serial)
                with nvtx(f"group_grouped_B{B}_c{ctx}_W{W}"):
                    gg_, gg95 = time_graph(grouped)
                row = {"B": B, "ctx": ctx, "W": W, "i0": i0, "T_seq_ms": ts, "T_seq_p95": ts95, "T_group_ms": tg,
                       "T_group_p95": tg95, "ratio_seq_over_group": ts / tg, "max_rel_err_serial": err_s,
                       "max_rel_err_grouped": err_g,
                       "graph_T_seq_ms": gs_, "graph_T_group_ms": gg_, "graph_ratio": gs_ / gg_,
                       "graph_T_seq_p95": gs95, "graph_T_group_p95": gg95}
                # ordinary request batching control: one depth slot, W*B distinct request rows
                if W > 1 and W * B <= 64 and fits(W * B, ctx + 64, 1)[0]:
                  try:
                    ctl = Engine(spec, model, B=W * B, T=eng.T, D=1)
                    ctl.Kcore[:, 0] = eng.Kcore[:, i0, :1].expand(-1, W * B, -1, -1, -1)
                    ctl.Vcore[:, 0] = eng.Vcore[:, i0, :1].expand(-1, W * B, -1, -1, -1)
                    cctx, cpos, cpe = ctl.step_ctx(pos0.repeat(W), kmax)
                    Hc = Hin.reshape(W * B, 1, -1)
                    tc, tc95 = time_call(lambda: ctl.core(0, Hc, eg, cpos, cctx, cpe))
                    with nvtx(f"group_reqbatch_B{B}_c{ctx}_W{W}"):
                        gc_, gc95 = time_graph(lambda: ctl.core(0, Hc, eg, cpos, cctx, cpe))
                    row.update({"T_reqbatch_ms": tc, "T_reqbatch_p95": tc95, "graph_T_reqbatch_ms": gc_})
                    del ctl
                  except torch.OutOfMemoryError:
                    row["reqbatch_control"] = "OOM"
                    ctl = None
                    torch.cuda.empty_cache()
                res["group"].append(row)
                json.dump(res, open(args.out, "w"), indent=1)
                print("group", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                      flush=True)
            del eng, traj, e_full, Hin, outs, go, eg
            import gc; gc.collect()
            torch.cuda.empty_cache()
    json.dump(res, open(args.out, "w"), indent=1)
print("ALLDONE")
