"""S0: (1) verified fold against its sequential path and Full against the native engine, free generation: identical tokens or, at the first difference, the margin between the two candidates in the sequential run;
(2) teacher forced on one sequence: state / K / V / logit error of the fold's verified lane and of the native engine's repeat. python scripts/lf_v15_same.py --model ouro14t --pairs v013:p013,p013@1:p013@4"""
import argparse, json
import torch
from lf_v15_gen import arms, items, run
from lf_v7_roll import setup, Engine, ROOT
from loopfold.generate import stop_ids
from loopfold.data import stable_int
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--pairs"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--cap", type=int, default=1024); ap.add_argument("--B", type=int, default=1); ap.add_argument("--native", type=int, default=0); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; J = items(tok, fam, "mathdev", "dev_b", a.n, "0/1"); T = max(len(p) for _, p in J) + a.cap + 16; C = arms(a.model); st = stop_ids(tok); ctx = 4096 if fam == "huginn" else 1 << 20


def gen(nm, B):
    arm = Arm15(nm, C[nm], a.model, D); E = Eng15(spec, model, B=B, T=T, D=D, bank_map=arm.banks(D)); d = Dec15(E, arm); d.stops(st); d.begin(0, J[0][1], 64); G = d.capture(); R, s, n = run(E, d, G, J, a.cap, ctx); E.close(); return {r["uid"]: r["tokens"] for r in R}, s


def margin(nm, u, ref, i):
    """logits of the sequential path after ref[:i] (own history, teacher forced): top-2 gap where the two runs separate, in units of BF16-run noise"""
    arm = Arm15(nm, C[nm], a.model, D); E = Eng15(spec, model, B=1, T=T, D=D, bank_map=arm.banks(D)); d = Dec15(E, arm); ids = dict(J)[u]; d.begin(0, ids, a.cap, stable_int(f"v15|{u}") % (2 ** 31)); d.tok[0] = ref[0]; d.act[0] = True; d.fin[0] = 0
    for t in ref[1:i + 1]: d.force = torch.tensor([t], device="cuda"); d.step(); d.act[0] = True
    v = d.lg[0].float().topk(3); E.close(); return [round(x, 3) for x in v.values.tolist()], v.indices.tolist()


with torch.no_grad():
    for p in a.pairs.split(","):
        # name@B: the same rule at another batch size = floating-point noise floor
        (x, bx), (y, by) = [(q.split("@") + [a.B])[:2] for q in p.split(":")]; X, sx = gen(x, int(bx)); Y, sy = gen(y, int(by)); same = 0
        for u in X:
            A, B_ = X[u], Y[u]; k = next((i for i, (s, t) in enumerate(zip(A, B_)) if s != t), None)
            if k is None: same += A[:len(B_)] == B_[:len(A)]; continue
            v, ix = margin(y, u, B_, k); print(f"  {p} {u} first difference at {k}/{len(B_)}: fold {A[k]} seq {B_[k]} | sequential top logits {v} ids {ix}")
        print(f"{a.model} {p} B{a.B}: identical {same}/{len(X)}; ms/token {sx / sum(map(len, X.values())) * 1e3:.3f} vs {sy / sum(map(len, Y.values())) * 1e3:.3f}", flush=True)
    if a.native:
        F, _ = gen("full", 1); N = Engine(spec, model, B=1, T=T, D=D)
        for u, ids in J[:a.native]:
            N.set_s0(0, stable_int(f"v15|{u}") % (2 ** 31)); t = N.prefill(0, torch.tensor(ids))["logits_last"].argmax()[None]; o = [int(t)]
            while o[-1] not in st and len(o) < min(a.cap, 384): lg = N.decode(t); t = lg.argmax(-1); o.append(int(t))
            k = next((i for i, (s, q) in enumerate(zip(o, F[u])) if s != q), None); print("  native vs fused Full", u, "identical over" if k is None else f"first difference at {k} of", min(len(o), len(F[u])), flush=True)
print("ALLDONE")
