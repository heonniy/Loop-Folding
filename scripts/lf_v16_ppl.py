"""Teacher-forced PPL = exp(sum NLL / sum tokens) on the fixed reference solutions of the evaluated problems, answer tokens only (the first one from the prefill, the same for all methods), every method on its own K/V and history.
python scripts/lf_v16_ppl.py --model M --arms full_depth,ours --role test --frozen ../configs/lf_v16/frozen.json --cfg ../configs/lf_v16/frozen_arms.json     (development: --role dev_a)"""
import argparse, gc, hashlib, json, math, os, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import Arm16, Eng16, baselines
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("model", None), ("cfg", ""), ("arms", "full_depth,depth_reduction,naive_parallel,ours"), ("role", "dev_a"), ("tag", "main"), ("frozen", "")): A("--" + k, default=d)
A("--B", type=int, default=16); A("--n", type=int, default=0); a = ap.parse_args(); torch.set_grad_enabled(False); assert a.role in ("dev_a", "dev_b") or a.role == "test" and a.frozen
S = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json")); PLAN = json.load(open(a.frozen or f"{ROOT}/configs/lf_v16/plan.json")); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = baselines(PLAN["profiles"][PLAN["models"][a.model]]); C.update(json.load(open(a.cfg))[a.model] if a.cfg else {}); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
if a.role == "test":
    Z = json.load(open(a.frozen.replace("frozen.json", "frozen_detail.json"))); assert C["ours"] == Z["arms"][a.model]["ours"] and all(sha(f"{RAW}/lf_v16/coef/{a.model}/{q}") == h for q, h in Z["coef"][a.model].items()) and all(sha(f"{ROOT}/{q}") == h for q, h in Z["source"].items()), "not the frozen configuration"
    from loopfold.lf_v16_ref import solutions; SOL = solutions(); us, I = S["test"]["math500"], T.load("math500")
else:
    from loopfold import lf_v13_docs; SOL = {u: r["solution"] for u, r in lf_v13_docs.math_train().items() if u in set(S["dev"]["mathdev"][a.role])}; us, I = S["dev"]["mathdev"][a.role], T.load("mathdev")
us = us[:a.n or None]; miss = [u for u in us if not SOL.get(u)]; assert not miss, f"{len(miss)} problems without a reference solution"; ctx = 4096 if fam == "huginn" else 1 << 20; seqs = []
for u in us: x = T.prompt(tok, I[u], fam); seqs.append((u, x, tok(SOL[u], add_special_tokens=False)["input_ids"][:ctx - len(x) - 8]))
seqs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v16/ppl/{a.tag}/{a.model}"; os.makedirs(OUT, exist_ok=True)
for nm in a.arms.split(","):
    arm, t0, R = Arm16(nm, C[nm], a.model, D), time.time(), {}
    for j in range(0, len(seqs), a.B):
        bt = seqs[j:j + a.B]; B = len(bt); n = max(len(r[2]) for r in bt); E = Eng16(spec, model, B=B, T=max(len(r[1]) for r in bt) + n + 6, D=D, bank_map=list(range(D))); d = make(E, arm); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(r[2]) for r in bt], device="cuda"); l0 = []
        for b, (u, p, t) in enumerate(bt): tg[b, :len(t)] = torch.tensor(t); l0.append(d.begin(b, p, 10 ** 6, stable_int(f"v15|{u}") % (2 ** 31)).view(-1))
        nl = torch.zeros(B, dtype=torch.float64, device="cuda"); ce = lambda lg, k: -lg.float().log_softmax(-1).gather(1, tg[:, k:k + 1])[:, 0].double()  # noqa: E731
        nl += ce(torch.stack(l0), 0); d.act.fill_(True); d.fin.zero_(); d.tok.copy_(tg[:, 0])
        for k in range(1, n): d.force = tg[:, k]; d.step(); nl += torch.where(ln > k, ce(d.lg, k), 0.)
        for b, (u, _, t) in enumerate(bt): R[u] = (float(nl[b]), len(t))
        E.close(); del E, d; gc.collect(); torch.cuda.empty_cache()
    N = sum(r[1] for r in R.values()); s = sum(r[0] for r in R.values()) / N; json.dump(dict(arm=nm, cfg=C[nm], role=a.role, docs=len(R), tokens=N, ppl=math.exp(s), rec=R), open(f"{OUT}/{nm}_{a.role}.json", "w")); print(f"{a.model} {nm} docs {len(R)} tokens {N} PPL {math.exp(s):.4f} {time.time() - t0:.0f}s", flush=True)
print("ALLDONE")
