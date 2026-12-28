"""lf_v15 latency: BF16 whole-token decode as one CUDA graph at a fixed context (state restored before every timed block), same executor for every arm.
'path:' arms run through the same engine with the sequential schedule; --old = lf_v14's executor for comparison.  python scripts/lf_v15_bench.py --model ouro14t --arms 'seq,p013,five_zq' --out f"""
import argparse, json, statistics as st
import torch
from lf_v7_roll import ROOT, setup, load_prior
from loopfold.lf_v10_rig import Eng10
from loopfold.lf_v14_rig import Arm14, Rig14, arm_id14
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_rig import Rig15
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", None), ("out", None), ("Bs", "1,8"), ("ctxs", "2048")): ap.add_argument("--" + k, default=d)
for k, d in (("n", 128), ("warm", 20)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--old", action="store_true"); a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; out = []
TAB = json.load(open(f"{ROOT}/configs/lf_v14/bench.json"))["models"].get(a.model, {"arms": {}})["arms"]
try: TAB.update(json.load(open(f"{ROOT}/configs/lf_v15/arms.json"))["models"][a.model])
except FileNotFoundError: pass
with torch.no_grad():
    for B in map(int, a.Bs.split(",")):
        for ctx in map(int, a.ctxs.split(",")):
            for nm in a.arms.split(","):
                s = f"{nm}={TAB[nm]}"; kb = ((ctx + a.n + a.warm + 8 + 255) // 256) * 256; E = (Eng10 if a.old else Eng15)(spec, model, B=B, T=kb + 8, D=D, bank_map=list(range(D)), impl="triton"); g = torch.Generator(device="cuda").manual_seed(0)
                for z in (E.Kpre, E.Vpre, E.Kpost, E.Vpost, E.Kb, E.Vb): z.normal_(0, .5, generator=g)
                E.pos.fill_(ctx); t = torch.zeros(B, dtype=torch.long, device="cuda")
                if fam == "huginn":
                    for b in range(B): E.set_s0(b, b)
                arm = Arm14(s, D, a.model); r = (Rig14 if a.old else Rig15)(E, arm, None, mem=torch.randn(D + 1, B, E.H, device="cuda", generator=g)); r.static = True
                for q in r.states()[1:]: q.fill_(True) if q.dtype == torch.bool else q.fill_(64) if q.dtype == torch.long else q.normal_(0, 1, generator=g)
                def f():
                    pos = E.pos.clone(); h0, e, c = r.begin(t, pos, kb); q = r.run10(h0, e, pos, kb); t.copy_(r.readout(q["final"], c).argmax(-1)); E.commit(pos=pos); E.pos += 1
                sv = E.pos.clone(); S = torch.cuda.Stream(); S.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(S): f(); f()
                torch.cuda.current_stream().wait_stream(S); E.pos.copy_(sv); n0 = (E.calls, E.lane_n); G = torch.cuda.CUDAGraph()
                with torch.cuda.graph(G): f()
                row = dict(model=a.model, item=nm, B=B, ctx=ctx, calls=E.calls - n0[0], lanes=E.lane_n - n0[1]); assert row["calls"] == arm.rounds and row["lanes"] == arm.lanes
                E.pos.copy_(sv); x, y, ts = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
                for _ in range(a.warm): G.replay()
                for _ in range(a.n): x.record(); G.replay(); y.record(); y.synchronize(); ts.append(x.elapsed_time(y))
                row.update(ms=st.median(ts), p95=sorted(ts)[int(.95 * (len(ts) - 1))], arm=s, arm_id=arm_id14(arm, "triton", "bf16")); out.append(row); print(B, ctx, nm, round(row["ms"], 3), round(row["p95"], 3), row["calls"], row["lanes"], flush=True)
                r.close(); E.close(); del E, r, f, G; torch.cuda.empty_cache()
if a.out: json.dump(out, open(a.out, "w"), indent=1)
print("ALLDONE")
