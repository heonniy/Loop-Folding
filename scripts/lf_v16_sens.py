"""How far does the output of one implementation move when its states move by the size of bf16 rounding?  The yardstick for comparing two implementations.   python scripts/lf_v16_sens.py --model dory --cfg c.json --arms a,b"""
import argparse, json
import torch
from lf_v7_roll import setup
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import Arm16, Eng16
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--cfg"); A("--arms"); A("--steps", type=int, default=24); A("--eps", default="0.004,0.016"); a = ap.parse_args(); torch.set_grad_enabled(False); spec, model, tok = setup(a.model, "bf16"); D, B = spec.d_ref, 4
TX = ["Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ", "A bag holds 4 red and 6 blue marbles; two are drawn without replacement. The probability that both are red is computed as follows. ",
      "Consider the triangle with sides 5, 12 and 13. Because 25 + 144 = 169 it has a right angle, so its area is 30. ", "The sum of the first n odd numbers equals n squared; we prove this by induction on n and check n = 1, 2, 3. "]
ids = [tok(t * 40)["input_ids"] for t in TX]; PL = [260, 197, 231, 144]; FT = torch.tensor([ids[b][PL[b]:PL[b] + a.steps + 1] for b in range(B)], device="cuda"); C = json.load(open(a.cfg))[a.model]
for nm in a.arms.split(","):
    E = Eng16(spec, model, B=B, T=400, D=D, bank_map=list(range(D))); d = make(E, Arm16(nm, C[nm], a.model, D)); o = {}
    for eps in [0.] + [float(x) for x in a.eps.split(",")]:
        g = torch.Generator("cuda").manual_seed(3); d.edit = lambda s, w, x: x + eps * x.norm(dim=-1, keepdim=True) * torch.nn.functional.normalize(torch.randn(x.shape, device="cuda", generator=g), dim=-1) if s == "H" and eps else x
        for b in range(B): d.begin(b, ids[b][:PL[b]], 10 ** 6, 7 + b)
        d.act.fill_(True); d.fin.zero_(); d.tok.copy_(FT[:, 0]); L = []
        for t in range(a.steps): d.force = FT[:, t + 1]; d.step(); L.append(d.lg.float().log_softmax(-1).clone())
        o[eps] = torch.stack(L)
        if eps: p = o[0.]; k = (p.exp() * (p - o[eps])).sum(-1); print(f"{a.model} {nm} state noise {eps}: KL mean {float(k.mean()):.5f} worst {float(k.max()):.4f} top-1 same {float((p.argmax(-1) == o[eps].argmax(-1)).float().mean()):.4f}", flush=True)
    E.close(); del E, d
print("ALLDONE")
