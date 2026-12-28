"""lf_v15 fixed-length timing: context 512 / 2048, 128 replayed tokens, own K/V. The token rows are the Full model's own dev generations (dev_a), identical for every arm.  A verified arm pays for its wrong drafts (replay in lf_v15_fold).
Per process: warm-up, then every arm once in a random order (seed = --rep). Row TPOT = time until its 128 tokens are finished / 128. python scripts/lf_v15_fixed.py --model ouro14t --arms full,p013,v013 --Bs 1,8 --ctxs 2048 --rep 0"""
import argparse, gc, glob, json, os, random, statistics as st, time
import torch
from lf_v15_gen import arms
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", None), ("Bs", "1,2,4,8,16"), ("ctxs", "512,2048"), ("tag", "fix"), ("extra", "")): ap.add_argument("--" + k, default=d)
ap.add_argument("--rep", type=int, default=0); ap.add_argument("--N", type=int, default=128); a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = arms(a.model)
if a.extra: C.update(json.load(open(a.extra)))
rows = []
for f in sorted(glob.glob(f"{RAW}/lf_v15/gen/{'cal' if fam == 'huginn' else 'dev'}/{a.model}/*_{'cal' if fam == 'huginn' else 'dev_a'}/full/B*.json")):
    d = json.load(open(f)); I = T.load(f.split("/")[-3].split("_")[0])
    rows += [T.prompt(tok, I[r["uid"]], fam) + r["tokens"] for r in d["rec"]]
stream = [t for r in rows for t in r]; need = max(map(int, a.ctxs.split(","))) + a.N + 4; long = [r for r in rows if len(r) >= need]
while len(long) < 16: k = len(long) * need; long.append(stream[k:k + need])
OUT = f"{RAW}/lf_v15/{a.tag}"; os.makedirs(OUT, exist_ok=True); res = []
plan = [(B, c, n) for B in map(int, a.Bs.split(",")) for c in map(int, a.ctxs.split(",")) for n in a.arms.split(",")]; random.Random(a.rep).shuffle(plan)
with torch.no_grad():
    for B, ctx, nm in plan:
        arm = Arm15(nm, C[nm], a.model, D); E = Eng15(spec, model, B=B, T=ctx + a.N + 24, D=D, bank_map=arm.banks(D)); dc = Dec15(E, arm); torch.cuda.reset_peak_memory_stats()
        ref = torch.zeros(B, E.T + 1, dtype=torch.long, device="cuda")
        for b in range(B): ref[b, :ctx + a.N + 4] = torch.tensor(long[b][:ctx + a.N + 4])
        dc.ref = ref; tp = []
        def start():
            for b in range(B):
                torch.cuda.synchronize(); t = time.perf_counter(); dc.begin(b, long[b][:ctx], a.N, b); int(dc.tok[b]); tp.append(time.perf_counter() - t)
            dc.tok.copy_(ref[:, ctx]); dc.dc.copy_(dc.tok); dc.act.fill_(True); dc.fin.zero_()
        start(); G = dc.capture()
        for _ in range(8): G.replay()
        dc.pos.fill_(ctx); start(); torch.cuda.synchronize(); ev = [torch.cuda.Event(enable_timing=True)]; ev[0].record(); t0 = time.perf_counter(); done = [0] * B; n = 0
        while not all(done):
            G.replay(); n += 1; ev.append(torch.cuda.Event(enable_timing=True)); ev[-1].record()
            if n >= a.N and n % 4 == 0 or n == a.N: f = dc.fin.tolist(); done = f
        torch.cuda.synchronize(); wall = time.perf_counter() - t0; ts = [x.elapsed_time(y) for x, y in zip(ev, ev[1:])]; cum = [ev[0].elapsed_time(y) for y in ev]; k = dc.steps.tolist(); rt = [cum[min(q, n)] / a.N for q in k]
        r = dict(model=a.model, arm=nm, arm_id=arm.id(), B=B, ctx=ctx, rep=a.rep, step_p50=st.median(ts), step_p95=sorted(ts)[int(.95 * (len(ts) - 1))], tpot=st.mean(rt), tpot_p50=st.median(rt), tpot_max=max(rt), miss=sum(dc.miss.tolist()) / sum(k), prefill=st.median(tp[-B:]) * 1e3, peak=torch.cuda.max_memory_allocated(), wall=wall, calls=arm.calls, lanes=arm.lanes)
        res.append(r); print(f"{a.model} B{B} ctx{ctx} {nm:8s} step {r['step_p50']:.3f} TPOT {r['tpot']:.3f} miss {r['miss']:.3f} prefill {r['prefill']:.0f}", flush=True); E.close(); del E, dc, G, start; gc.collect(); torch.cuda.empty_cache()
json.dump(res, open(f"{OUT}/{a.model}_r{a.rep}_{abs(hash((a.arms, a.Bs, a.ctxs))) % 10 ** 6}_{int(time.time())}.json", "w")); print("ALLDONE")
