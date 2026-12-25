"""lf_v12 latency: BF16 whole-token decode (embedding + rounds + corrections + readout + K/V commit) as one CUDA graph, executed by the
SAME Rig12.run10 / kernel as lf_v12_roll (joined by arm_id). 'nat<R>' = original engine at R loops. python scripts/lf_v12_bench.py --model ouro14t --arms '..' --out f"""
import argparse, json, statistics as st, time
import torch
from lf_v7_roll import setup, load_prior, Engine
from loopfold.lf_v10_rig import Eng10 as Eng9
from loopfold.lf_v12_rig import Arm12, Rig12, arm_id12
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", None), ("out", None), ("Bs", "1,8"), ("ctxs", "2048")): ap.add_argument("--" + k, default=d)
for k, d in (("n", 60), ("reps", 3), ("warm", 20)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family
ret = load_prior(a.model, fam)[0]; out = []


def step(s, B, T, kb, ctx):
    nat = s.startswith("nat"); R = int(s[3:] or D) if nat else D
    E = Engine(spec, model, B=B, T=T, D=R) if nat else Eng9(spec, model, B=B, T=T, D=D, bank_map=list(range(D)), impl="triton")
    g = torch.Generator(device="cuda").manual_seed(0)
    for z in (E.Kpre, E.Vpre, E.Kpost, E.Vpost) + ((E.Kcore, E.Vcore) if nat else (E.Kb, E.Vb)): z.normal_(0, .5, generator=g)
    E.pos.fill_(ctx); tok_ = torch.zeros(B, dtype=torch.long, device="cuda")
    if fam == "huginn":
        for b in range(B): E.set_s0(b, b)
    if nat: return E, None, lambda: E.decode(tok_, R, static_kmax=kb)
    arm = Arm12(s, D, a.model); assert arm.online, s
    r = Rig12(E, arm, ret, mem=torch.randn(D + 1, B, E.H, device="cuda", generator=g))  # carried state is updated in place by the replayed graph
    r.static = True
    for t in r.states()[1:]:   # full request memory: the steady-state cost
        t.fill_(True) if t.dtype == torch.bool else t.fill_(64) if t.dtype == torch.long else t.normal_(0, 1, generator=g)

    def f():
        pos = E.pos.clone(); h0, e, c = r.begin(tok_, pos, kb); q = r.run10(h0, e, pos, kb); lg = r.readout(q["final"], c); E.commit(pos=pos); E.pos += 1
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
                    n0 = (0,) * 5 if r is None else (E.calls, E.lane_n, E.n_att, E.n_mlp, E.n_proj); G = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(G): f()
                    E.pos.copy_(sv); ts = []
                    if r is not None: row.update(F_calls=E.calls - n0[0], lane_evals=E.lane_n - n0[1], partial=[E.n_att - n0[2], E.n_mlp - n0[3], E.n_proj - n0[4]], state_bytes=sum(t.numel() * t.element_size() for t in r.states()), arm=s, arm_id=arm_id12(r.arm, "triton", "bf16")); row.update(kv_depths=r.nK // 3); assert row["F_calls"] == r.arm.rounds and r.nF_oracle == 0
                    for _ in range(a.warm): G.replay()
                    x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for _ in range(a.n * a.reps): x.record(); G.replay(); y.record(); y.synchronize(); ts.append(x.elapsed_time(y))
                    ts.sort(); med = st.median(ts); kv = sum(z.numel() * z.element_size() for z in ((E.Kcore, E.Vcore) if r is None else (E.Kb, E.Vb)))
                    if s == "nat": base = med
                    if nm == "seq": seq = med
                    row.update(ms=med, p50=med, p95=ts[int(.95 * (len(ts) - 1))], tok_s=B / med * 1e3, kv_bytes=kv, peak=torch.cuda.max_memory_allocated() - m0, x_native=base and base / med, x_seq=seq and seq / med)
                    if r is not None: r.close(); E.close()
                    del E, r, f, G
                except torch.OutOfMemoryError:
                    row["oom"] = True; E = r = f = G = None
                out.append(row); print(B, ctx, nm, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, row.get("oom", ""), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
print("ALLDONE")
