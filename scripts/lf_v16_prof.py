"""where a V16 token spends its time (B1, one CUDA graph per arm, device alone): ms per token of the reference methods and of ours with P, H, K added one after another, at several context lengths; arms rotated inside every round.
python scripts/lf_v16_prof.py --model ouro14t [--key a --ctx 256,1024,3000 --rounds 5]"""
import argparse, json, os, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import COEF, Arm16, Eng16, baselines
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--key", default="a"); A("--ctx", default="256,1024,3000"); A("--rounds", type=int, default=5); A("--n", type=int, default=60); A("--tag", default="p0"); a = ap.parse_args(); torch.set_grad_enabled(False)
PLAN = json.load(open(f"{ROOT}/configs/lf_v16/plan.json")); prof = PLAN["profiles"][PLAN["models"][a.model]]; spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = baselines(prof); w = prof["windows"]; has = lambda s: os.path.exists(f"{COEF}/{a.model}/{s}_{a.key}.pt")
Pi, Ph = dict(int=f"P_{a.key}", nr=1), dict(int=f"P_{a.key}", nr=1, hist=1, M=32 if fam == "huginn" else 16, k=4, lam=.01); H = dict(key=f"H_{a.key}")
C["ours_copy"] = dict(method="ours", wins=w); assert has("P"); C["+P_int"] = dict(method="ours", wins=w, P=Pi); C["+P_hist"] = dict(method="ours", wins=w, P=Ph); C["+P+Kproj"] = dict(method="ours", wins=w, P=Ph, K={"*": ["proj", .5]}); last = dict(P=Ph)
if has("H"): C["+P+H"] = dict(method="ours", wins=w, P=Ph, H=H); C["+P+H+Kproj"] = dict(method="ours", wins=w, P=Ph, H=H, K={"*": ["proj", .5]})
if has("H") and has("K") and D == 4: C["+P+H+K"] = dict(method="ours", wins=w, P=Ph, H=H, K={"2": ["ridge", f"K_{a.key}", 1, 1], "3": ["proj", .25]})
cx = [c for c in map(int, a.ctx.split(",")) if c + 400 < (4096 if fam == "huginn" else 1 << 20)]; ids = (tok("Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ")["input_ids"] * 400)[:max(cx)]
E = Eng16(spec, model, B=1, T=max(cx) + a.n + 40, D=D, bank_map=list(range(D))); X = {}
for nm, c in C.items():
    d = make(E, Arm16(nm, c, a.model, D)); d.begin(0, ids[:64], 10 ** 6); [d.step() for _ in range(3)]; X[nm] = (d, d.capture())
R = {}
for L in cx:
    t = {nm: [] for nm in X}
    for r in range(a.rounds):
        o = list(X); o = o[r % len(o):] + o[:r % len(o)]
        for nm in o:
            d, G = X[nm]
            if r == 0: d.begin(0, ids[:L], 10 ** 6)
            d.pos.fill_(L); [G.replay() for _ in range(8)]; torch.cuda.synchronize(); s = time.perf_counter(); [G.replay() for _ in range(a.n - 10)]; torch.cuda.synchronize(); t[nm].append(1e3 * (time.perf_counter() - s) / (a.n - 10))
    R[L] = {nm: [sorted(v)[len(v) // 2], min(v), max(v)] for nm, v in t.items()}; f = R[L]["full_depth"][0]
    print(f"{a.model} context {L}"); [print(f"  {nm:16s} {v[0]:.3f} ms [{v[1]:.3f}, {v[2]:.3f}]  {100 * (v[0] / f - 1):+.1f}% of Full") for nm, v in R[L].items()]
os.makedirs(f"{RAW}/lf_v16/prof", exist_ok=True); json.dump(dict(R=R, C=C), open(f"{RAW}/lf_v16/prof/{a.model}_{a.tag}.json", "w"), indent=1); print("ALLDONE")
