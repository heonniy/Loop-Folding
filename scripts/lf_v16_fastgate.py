"""Fast16 against Dec16: same coefficients, same forced tokens, each with its own banks and history; then the captured graph against the eager step for many tokens, and the time per token of both.
python scripts/lf_v16_fastgate.py --model ouro14t --arms Pint,P,PH,PHK [--B 2 --steps 24]"""
import argparse, json, time
import torch
from lf_v7_roll import ROOT, setup
from loopfold.lf_v16_fast import Fast16
from loopfold.lf_v16_fold import Arm16, Dec16, Eng16
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--arms", default="Pint,P,PH,PHK"); A("--cfg", default="../configs/lf_v16/dev1.json"); A("--B", type=int, default=2); A("--steps", type=int, default=24); a = ap.parse_args(); torch.set_grad_enabled(False)
C = json.load(open(a.cfg))[a.model]; spec, model, tok = setup(a.model, "bf16"); D, B = spec.d_ref, a.B; TX = ["Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ", "A bag holds 4 red and 6 blue marbles; two are drawn without replacement. The probability that both are red is computed step by step. "]
ids = [tok(t * 40)["input_ids"] for t in TX]; PL = [150, 97]; rel = lambda p, q: float(((p.float() - q.float()).norm(dim=-1) / q.float().norm(dim=-1).clamp_min(1e-9)).max())
for nm in a.arms.split(","):
    arm = Arm16(nm, C[nm], a.model, D); E = [Eng16(spec, model, B=B, T=700, D=D, bank_map=list(range(D))) for _ in range(2)]; S, F = Dec16(E[0], arm), Fast16(E[1], arm); W = {}
    for d in (S, F): [d.begin(b, ids[b][:PL[b]], 10 ** 6, 7 + b) for b in range(B)]; d.act.fill_(True); d.fin.zero_()
    FT = torch.tensor([ids[b][PL[b]:PL[b] + a.steps + 1] for b in range(B)], device="cuda"); S.tok.copy_(FT[:, 0]); F.tok.copy_(FT[:, 0]); dif = 0
    for t in range(a.steps):
        p0 = S.pos.clone()
        for d in (S, F): d.log, d.force = [], FT[:, t + 1]; d.step()
        for x, y in zip(F.log, S.log):
            for k in ("xs", "ys", "z"): W[k] = max(W.get(k, 0), *[rel(p, q) for p, q in zip(x[k], y[k])])
        kv = [torch.stack([e.Kb, e.Vb])[:, :, :, S.ar, :, p0].float().flatten(-2) for e in E]; W["kv"] = max(W.get("kv", 0), rel(*kv[::-1])); l = [d.lg.float().log_softmax(-1) for d in (F, S)]; W["kl"] = max(W.get("kl", 0), float((l[1].exp() * (l[1] - l[0])).sum(-1).max())); dif += int((l[0].argmax(-1) != l[1].argmax(-1)).sum())
        for x, y in ((E[1].Kb, E[0].Kb), (E[1].Vb, E[0].Vb)): x.copy_(y)                       # rounding does not pile up in the banks: the operators are compared token by token
        if S.hist: F.hok.copy_(S.hok); w = F.w0; nj = S.HV[w].norm(dim=-1).clamp_min(1e-9)[..., None]; W["history"] = max(W.get("history", 0), rel(F.HV[w], S.HV[w] / nj), rel(F.HW[w], S.HW[w].flatten(2) / nj)); F.HV[w].copy_(S.HV[w] / nj); F.HW[w].copy_(S.HW[w].flatten(2) / nj); F.GM.copy_(F.HV[w] @ F.HV[w].transpose(1, 2))
    for d in (S, F): d.log = d.force = None
    ms = {}
    for d, q in ((S, "ref"), (F, "fast")):
        [d.begin(b, ids[b][:PL[b]], 10 ** 6, 7 + b) for b in range(B)]; [d.step() for _ in range(64)]; e = d.out.clone(); G = d.capture(); [d.begin(b, ids[b][:PL[b]], 10 ** 6, 7 + b) for b in range(B)]; [G.replay() for _ in range(64)]; same = all(torch.equal(d.out[b, :PL[b] + 65], e[b, :PL[b] + 65]) for b in range(B)); torch.cuda.synchronize(); t0 = time.perf_counter(); [G.replay() for _ in range(200)]; torch.cuda.synchronize(); ms[q] = ((time.perf_counter() - t0) * 5, same)
    print(f"{a.model} {nm:5s} worst rel: " + " ".join(f"{k} {v:.1e}" for k, v in W.items()) + f" | top-1 differs {dif}/{a.steps * B} | graph = eager 64 tokens: ref {ms['ref'][1]} fast {ms['fast'][1]} | ms/token B{B}: {ms['ref'][0]:.3f} -> {ms['fast'][0]:.3f}", flush=True); [e.close() for e in E]; del S, F, E, d, G; torch.cuda.empty_cache()
print("ALLDONE")
