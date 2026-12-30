"""DIAGNOSTIC, development problems only: which of P, H, K holds the output back?  One operation at a time is replaced by what Full computes at the same token on the same history.  Never part of a timed or graded run.
python scripts/lf_v16_oracle.py --model M --cfg c.json --arm A --sets none,P,H,K,PK,HK"""
import argparse, gc, json, time
import torch
from lf_v7_roll import ROOT, setup
from loopfold import lf_v13_docs, lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import Arm16, Eng16, baselines
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("model", None), ("cfg", ""), ("arm", ""), ("sets", "none,P,H,K"), ("role", "dev_a")): A("--" + k, default=d)
for k, d in (("docs", 32), ("N", 384), ("B", 16)): A("--" + k, type=int, default=d)
a = ap.parse_args(); torch.set_grad_enabled(False); assert a.role in ("dev_a", "dev_b"); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; PLAN = json.load(open(f"{ROOT}/configs/lf_v16/plan.json")); C = baselines(PLAN["profiles"][PLAN["models"][a.model]]); C.update(json.load(open(a.cfg))[a.model] if a.cfg else {})
US = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json"))["dev"]["mathdev"][a.role][:a.docs]; I = T.load("mathdev"); SOL = lf_v13_docs.math_train(); seqs = sorted(((u, T.prompt(tok, I[u], fam), tok(SOL[u]["solution"], add_special_tokens=False)["input_ids"][:a.N]) for u in US), key=lambda r: len(r[2])); FL = {}
for run in ["full_depth"] + [f"{m}:{s}" for m in a.arm.split(",") for s in a.sets.split(",")]:
    nm, s = (run.split(":") + ["none"])[:2]; arm = Arm16(nm, C[nm], a.model, D); t0 = time.time(); S = torch.zeros(4, dtype=torch.float64, device="cuda")
    for j in range(0, len(seqs), a.B):
        bt = seqs[j:j + a.B]; B = len(bt); n = max(len(r[2]) for r in bt) - 1; E = Eng16(spec, model, B=B, T=max(len(r[1]) for r in bt) + n + 6, D=D, bank_map=list(range(D))); d = make(E, arm); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(r[2]) - 1 for r in bt], device="cuda"); X = {}
        for b, (u, p, t) in enumerate(bt): tg[b, :len(t)] = torch.tensor(t); d.begin(b, p, 10 ** 6, stable_int(f"v15|{u}") % (2 ** 31))
        d.act.fill_(True); d.fin.zero_(); d.tok.copy_(tg[:, 0]); ar = torch.arange(B, device="cuda")
        if s != "none":
            def teach(q): X["q"] = q; X["kv"] = [t_[:, :, ar, :, d.pos].clone() for t_ in (E.Kb, E.Vb)]
            def edit(o, w, x):
                q = X["q"]
                if o == "P" and "P" in s: n_ = arm.starts[w]; return [q[n_ + i] if i >= len(x) - NEW[w] else y for i, y in enumerate(x)]
                if o == "H" and ("H" in s or "h" in s and w[1] < arm.wins[w[0]][0] - 1): return q[arm.starts[w[0]] + w[1] + 1]      # h: only the states between lanes, not the last one
                return x
            NEW, kn = {}, 0
            for w, (W, S_) in enumerate(arm.wins): j0 = arm.starts[w]; NEW[w] = j0 + W - 1 - max(kn, j0); kn = j0 + W
            d.teach, d.edit = teach, edit
        for k in range(n):
            m = ln > k; p0 = d.pos.clone(); d.force = tg[:, k + 1]; d.step()
            if s != "none":
                dep = [x for x in range(D) if "K" in s or str(x) in s]
                for t_, v in zip((E.Kb, E.Vb), X["kv"]):
                    for x in dep: b_ = E.bidx[x]; t_[:, b_][:, ar, :, p0] = v[:, :, b_] if v.shape[0] == B else v[:, b_]
            lp = d.lg.float().log_softmax(-1); S[0] += m.sum(); S[1] -= (lp.gather(1, tg[:, k + 1:k + 2])[:, 0] * m).sum().double()
            if nm == "full_depth": FL[(j, k)] = lp.to(torch.float16).cpu()
            else: f = FL[(j, k)].cuda().float(); S[2] += ((f.exp() * (f - lp)).nan_to_num(0).sum(-1) * m).sum().double(); S[3] += ((f.argmax(-1) == lp.argmax(-1)) * m).sum()
        E.close(); del E, d; gc.collect(); torch.cuda.empty_cache()
    print(f"{a.model} {nm} exact:{s:5s} tokens {int(S[0])} nll {float(S[1] / S[0]):.4f} kl {float(S[2] / S[0]):.4f} agree {float(S[3] / S[0]):.4f} {time.time() - t0:.0f}s", flush=True)
print("ALLDONE")
