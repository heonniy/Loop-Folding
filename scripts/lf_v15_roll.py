"""lf_v15 teacher-forced quality on development documents: every arm keeps its own history after a common Full prefill. KL(Full || arm), NLL - NLL(Full), top-1 agreement, |state error| of the last state.
python scripts/lf_v15_roll.py --model huginn --arms mix20,R0 --panel sol --role dev --n 32 [--extra '{"x":{...}}'] --tag s1"""
import argparse, gc, json, os, time
import numpy as np, torch
from lf_v7_roll import ROOT, RAW, setup, get_docs
from lf_v15_gen import arms
from loopfold import lf_v14_docs
from loopfold.data import stable_int
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", ""), ("panel", "sol,nat"), ("role", "dev"), ("tag", "s"), ("extra", "{}")): ap.add_argument("--" + k, default=d)
for k, d in (("n", 32), ("skip", 0), ("B", 32), ("N", 256)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = dict(arms(a.model), **json.loads(open(a.extra).read() if os.path.exists(a.extra) else a.extra)); names = ["full"] + [x for x in a.arms.split(",") if x] + [x for x in json.loads(open(a.extra).read() if os.path.exists(a.extra) else a.extra)]; lf_v14_docs.install()
OUT = f"{RAW}/lf_v15/roll/{a.tag}/{a.model}"; os.makedirs(OUT, exist_ok=True)
with torch.no_grad():
    for panel in a.panel.split(","):
        docs, _ = get_docs(tok, panel, a.role, a.n, a.skip, fam, 256, a.N, "lf_v14"); res = {}
        for i0 in range(0, len(docs), a.B):
            bt = docs[i0:i0 + a.B]; B = len(bt); n = max(len(t) for _, _, t in bt) - 1; tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); va = torch.zeros(B, n, dtype=torch.bool, device="cuda")
            for d, (u, p, t) in enumerate(bt): tg[d, :len(t)] = torch.tensor(t); va[d, :len(t) - 1] = True
            ref = None
            for nm in names:
                t0 = time.time(); arm = Arm15(nm, C[nm], a.model, D); E = Eng15(spec, model, B=B, T=max(len(p) for _, p, _ in bt) + n + 4, D=D, bank_map=arm.banks(D)); dc = Dec15(E, arm); L = []; x = {}
                for d, (u, p, t) in enumerate(bt): dc.begin(d, p, 10 ** 6, stable_int(f"pv1seed|{u}") % (2 ** 31))
                dc.act.fill_(True); dc.fin.zero_(); dc.tok.copy_(tg[:, 0]); kl, nl, ag = [], [], []
                if ref is None: ref = torch.empty(n, B, model.config.vocab_size if fam != "huginn" else model.config.padded_vocab_size, dtype=torch.bfloat16); keep = True
                else: keep = False
                for k in range(n):
                    dc.force = tg[:, k + 1]; dc.step(); lp = dc.lg.float().log_softmax(-1); nl.append(-lp.gather(1, tg[:, k + 1:k + 2])[:, 0])
                    if keep: ref[k].copy_(lp[:, :ref.shape[-1]]); r = lp
                    else: r = ref[k].cuda().float().log_softmax(-1)
                    kl.append((r.exp() * (r - lp)).sum(-1)); ag.append((r.argmax(-1) == lp.argmax(-1)).float())
                v = va.cpu().numpy().astype(bool)
                for q, z in (("kl", kl), ("nll", nl), ("ag", ag)): res.setdefault(nm, {}).setdefault(q, []).extend([float(y[m].mean()) for y, m in zip(torch.stack(z, 1).cpu().numpy(), v)])
                E.close(); del E, dc; gc.collect(); torch.cuda.empty_cache()
        F = np.array(res["full"]["nll"])
        for nm in names:
            q = np.array(res[nm]["nll"]) - F; print(f"{a.model} {panel} {nm:12s} KL {np.mean(res[nm]['kl']):.4f} dNLL {q.mean():+.4f} +- {q.std() / len(q) ** .5:.4f} PPLr {np.exp(q.mean()):.4f} top1 {np.mean(res[nm]['ag']):.4f} calls {Arm15(nm, C[nm], a.model, D).calls} lanes {Arm15(nm, C[nm], a.model, D).lanes}", flush=True)
        json.dump(dict(vars(a), res=res, cfg={k: C[k] for k in names}), open(f"{OUT}/{panel}_{a.role}_{a.skip}_{a.n}_{abs(hash(a.arms + a.extra)) % 10 ** 8}.json", "w"))
print("ALLDONE")
