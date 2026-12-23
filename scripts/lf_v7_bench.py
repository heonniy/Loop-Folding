"""lf_v7 latency: BF16 whole-token decode (embedding + rounds + corrections + readout + K/V commit) as one CUDA graph, executed by the
SAME Rig7.run7 / kernel as lf_v7_roll (joined by arm_id). 'nat<R>' = original engine at R loops. python scripts/lf_v7_bench.py --model ouro14t --arms '..' --out f"""
import argparse, json, statistics as st, time
import torch
from lf_v7_roll import setup, load_prior, Engine, PhysEngine4, Arm7, Rig7
from loopfold.lf_v7_rig import arm_id
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", None), ("out", None), ("Bs", "1,8,32"), ("ctxs", "2048")): ap.add_argument("--" + k, default=d)
for k, d in (("n", 60), ("reps", 3), ("warm", 20)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family
ret = load_prior(a.model, fam)[0]; out = []


def spec_dim(E):
    p = E.pos.clone(); return Rig7(E, Arm7("x=" + ",".join(["path:0"]), D)).begin(torch.zeros(E.B, dtype=torch.long, device="cuda"), p, int(p.max()) + 1)[0].shape[-1]


def step(s, B, T, kb, ctx):
    nat = s.startswith("nat"); R = int(s[3:] or D) if nat else D
    E = Engine(spec, model, B=B, T=T, D=R) if nat else PhysEngine4(spec, model, B=B, T=T, D=D, bank_map=list(range(D)), impl="triton")
    g = torch.Generator(device="cuda").manual_seed(0)
    for z in (E.Kpre, E.Vpre, E.Kpost, E.Vpost) + ((E.Kcore, E.Vcore) if nat else (E.Kb, E.Vb)): z.normal_(0, .5, generator=g)
    E.pos.fill_(ctx); tok_ = torch.zeros(B, dtype=torch.long, device="cuda")
    if fam == "huginn":
        for b in range(B): E.set_s0(b, b)
    if nat: return E, None, lambda: E.decode(tok_, R, static_kmax=kb)
    arm = Arm7(s, D); assert arm.online, s
    r = Rig7(E, arm, ret)
    if arm.mix is not None: r.prevf = torch.zeros(B, spec_dim(E), device="cuda")  # previous final state, so the blend is really timed

    def f():
        pos = E.pos.clone(); h0, e, c = r.begin(tok_, pos, kb); q = r.run7(h0, e, pos, kb); lg = r.readout(q["final"], c); E.commit(pos=pos); E.pos += 1
        return lg
    return E, r, f


with torch.no_grad():
    for B in map(int, a.Bs.split(",")):
        for ctx in map(int, a.ctxs.split(",")):
            kb = ((ctx + a.n * a.reps + a.warm + 64 + 255) // 256) * 256; base = seq = None
            for s in a.arms.split(";"):
                nm = s.partition("=")[0]; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated(); row = dict(model=a.model, item=nm, B=B, ctx=ctx)
                try:
                    E, r, f = step(s, B, kb + 8, kb, ctx); sv = E.pos.clone(); strm = torch.cuda.Stream(); strm.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(strm): f(); f()
                    torch.cuda.current_stream().wait_stream(strm); E.pos.copy_(sv)
                    n0 = (0, 0) if r is None else (r.nF, r.lane_evals); G = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(G): f()
                    E.pos.copy_(sv); ts = []
                    if r is not None: row.update(F_calls=r.nF - n0[0], lane_evals=r.lane_evals - n0[1], arm=s, arm_id=arm_id(r.arm, "triton", "bf16")); assert row["F_calls"] == r.arm.rounds
                    for _ in range(a.warm): G.replay()
                    x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for _ in range(a.n * a.reps): x.record(); G.replay(); y.record(); y.synchronize(); ts.append(x.elapsed_time(y))
                    ts.sort(); med = st.median(ts); kv = sum(z.numel() * z.element_size() for z in ((E.Kcore, E.Vcore) if r is None else (E.Kb, E.Vb)))
                    if s == "nat": base = med
                    if nm == "seq": seq = med
                    row.update(ms=med, p95=ts[int(.95 * (len(ts) - 1))], tok_s=B / med * 1e3, kv_bytes=kv, peak=torch.cuda.max_memory_allocated() - m0, x_native=base and base / med, x_seq=seq and seq / med)
                    if r is not None: E.close()
                    del E, r, f, G
                except torch.OutOfMemoryError:
                    row["oom"] = True; E = r = f = G = None
                out.append(row); print(B, ctx, nm, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, row.get("oom", ""), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
print("ALLDONE")
