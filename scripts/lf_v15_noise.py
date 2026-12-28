"""S0: is the verified lane the sequential path? Same tokens for every run (teacher forced, own K/V). For every position the next-token distribution of the sequential path at B = 1 is compared with
  seq@4 / seq@8  the sequential path in a batch of 4 / 8 copies (floating-point noise of the same rule)      fold  the exact lane of the verified fold (reported one step later)      draft  its look-ahead lane
printed: median and 99 % of |logit difference| over the 20 largest logits, mean KL, share of positions with another arg max, and the top-2 gap at those positions.  python scripts/lf_v15_noise.py --model ouro14t --pairs v013a:p013"""
import argparse, glob, json
import torch
from lf_v15_gen import arms
from lf_v7_roll import RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--pairs"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--N", type=int, default=384); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = arms(a.model); d = json.load(open(sorted(glob.glob(f"{RAW}/lf_v15/gen/dev/{a.model}/mathdev_dev_a/full/B*.json"))[0])); I = T.load("mathdev"); docs = [(T.prompt(tok, I[r["uid"]], fam), r["tokens"][:a.N]) for r in sorted(d["rec"], key=lambda r: r["uid"]) if len(r["tokens"]) >= a.N][:a.n]


def lp(nm, B, p, t):
    arm = Arm15(nm, C[nm], a.model, D); E = Eng15(spec, model, B=B, T=len(p) + a.N + 8, D=D, bank_map=arm.banks(D)); dc = Dec15(E, arm); box = {}; dc.tap = lambda q: box.update(q); f, x = [], []
    for b in range(B): dc.begin(b, p, 10 ** 6)
    dc.act.fill_(True); dc.fin.zero_(); dc.tok.fill_(t[0])
    for k in range(a.N - 1):
        dc.force = torch.full((B,), t[k + 1], device="cuda"); dc.step(); f.append(dc.lg[0].float().clone())
        if arm.ver and k >= arm.lag: x.append(E.m.lm_head(box["xl"])[0].float().clone())
    E.close(); return torch.stack(f), (torch.stack(x) if x else None)


with torch.no_grad():
    for pr in a.pairs.split(","):
        fo, sq = pr.split(":"); S = {}
        for p, t in docs:
            r = lp(sq, 1, p, t)[0]; o = {f"{sq}@4": lp(sq, 4, p, t)[0], f"{sq}@8": lp(sq, 8, p, t)[0]}; dr, ex = lp(fo, 1, p, t); o[fo + " exact lane"], o[fo + " draft"] = ex, dr
            for k, v in o.items():
                n = len(v); z = r[:n]; ix = z.topk(20, -1).indices; df = ((v - v.mean(-1, keepdim=True)) - (z - z.mean(-1, keepdim=True))).gather(1, ix).abs(); l0, l1 = z.log_softmax(-1), v.log_softmax(-1); g = z.topk(2, -1).values; w = l0.argmax(-1) != l1.argmax(-1); S.setdefault(k, []).append((df.flatten(), (l0.exp() * (l0 - l1)).sum(-1), w, (g[:, 0] - g[:, 1])[w]))
        for k, v in S.items(): x, kl, w, g = (torch.cat([q[i] for q in v]) for i in range(4)); print(f"{a.model} {pr} {k:18s} positions {len(w)} |dlogit| median {x.median():.4f} p99 {x.quantile(.99) if len(x) < 1e7 else 0:.4f} KL {kl.mean():.2e} other argmax {100 * w.float().mean():.2f} % largest top-2 gap there {g.max() if len(g) else 0:.3f}", flush=True)
print("ALLDONE")
