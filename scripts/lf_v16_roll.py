"""V16 quality on fixed development solutions, teacher-forced, every arm on its own K/V and history: NLL and KL against Full, state errors, direction / size of P, gain of H.  Development roles only (dev_a, dev_b).
python scripts/lf_v16_roll.py --model M --cfg arms.json --arms a,b --role dev_a --docs 64 --N 512 --tag s1   -> $LF_RAW/lf_v16/roll/<tag>/<model>/<arm>_<id>.json (per problem sums)"""
import argparse, gc, glob, json, os, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.lf_v16_fold import Arm16, Dec16, Eng16, baselines
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("model", None), ("cfg", ""), ("arms", ""), ("role", "dev_a"), ("tag", "r"), ("shard", "0/1")): A("--" + k, default=d)
for k, d in (("docs", 64), ("N", 512), ("B", 32), ("diag", 1)): A("--" + k, type=int, default=d)
a = ap.parse_args(); torch.set_grad_enabled(False); assert a.role in ("dev_a", "dev_b"); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; PLAN = json.load(open(f"{ROOT}/configs/lf_v16/plan.json")); C = baselines(PLAN["profiles"][PLAN["models"][a.model]]); C.update(json.load(open(a.cfg))[a.model] if a.cfg else {})
from loopfold import lf_v13_docs
US = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json"))["dev"]["mathdev"][a.role][:a.docs]; I = T.load("mathdev"); SOL = lf_v13_docs.math_train(); seqs = sorted(((u, T.prompt(tok, I[u], fam), tok(SOL[u]["solution"], add_special_tokens=False)["input_ids"][:a.N + 1]) for u in US), key=lambda r: len(r[2])); i, n = map(int, a.shard.split("/")); seqs = seqs[i::n]; seqs = [s for s in seqs if len(s[2]) > 4]
OUT = f"{RAW}/lf_v16/roll/{a.tag}/{a.model}"; os.makedirs(OUT, exist_ok=True); FL = {}
for nm in ["full_depth"] + [x for x in a.arms.split(",") if x and x != "full_depth"]:
    arm = Arm16(nm, C[nm], a.model, D); fn = f"{OUT}/{nm}_{a.role}_{a.shard.replace('/', 'of')}_{arm.id()}.json"; t0 = time.time()
    if os.path.exists(fn) and nm != "full_depth": print("have", nm); continue
    R = {}
    for j in range(0, len(seqs), a.B):
        bt = seqs[j:j + a.B]; B = len(bt); n = max(len(r[2]) for r in bt) - 1; E = Eng16(spec, model, B=B, T=max(len(r[1]) for r in bt) + n + 6, D=D, bank_map=list(range(D))); dc = Dec16(E, arm); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(r[2]) - 1 for r in bt], device="cuda")
        for d, (u, p, t) in enumerate(bt): tg[d, :len(t)] = torch.tensor(t); dc.begin(d, p, 10 ** 6, stable_int(f"v15|{u}") % (2 ** 31))
        dc.act.fill_(True); dc.fin.zero_(); dc.tok.copy_(tg[:, 0]); S = {}; add = lambda k, v, m: S.__setitem__(k, S.get(k, 0) + torch.where(m, v.double(), 0.))  # noqa
        for k in range(n):
            m = ln > k; dc.force = tg[:, k + 1]; dc.log = [] if a.diag and arm.method == "ours" else None; dc.step(); lp = dc.lg.float().log_softmax(-1); add("nll", -lp.gather(1, tg[:, k + 1:k + 2])[:, 0], m); add("n", torch.ones(B, device="cuda"), m)
            if nm == "full_depth": FL[(j, k)] = (lp.to(torch.float16).cpu(), torch.stack([dc.st[i] for i in range(D + 1)]).to(torch.bfloat16).cpu() if a.diag else None)
            else:
                f, h = (x.cuda().float() if x is not None else None for x in FL[(j, k)]); add("kl", (f.exp() * (f - lp)).nan_to_num(0).sum(-1), m); add("agree", (f.argmax(-1) == lp.argmax(-1)).float(), m)
                for r in dc.log or ():
                    for i in range(r["W"] - r["new"], r["W"]):
                        dep = r["j0"] + i; b = r["known"][r["av"]]; p, t = r["xs"][i] - b, h[dep] - b; q = f"P{r['w']}.{dep}"; add(q + "cos", torch.cosine_similarity(p, t, -1), m); add(q + "len", p.norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-9), m); add(q + "err", (p - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-9), m)
                    for i in range(1, r["W"]): dep = r["j0"] + i + 1; q = f"H{r['w']}.{i}"; add(q + "raw", (r["ys"][i] - h[dep]).norm(dim=-1) / h[dep].norm(dim=-1), m); add(q + "cor", (r["z"][i + 1] - h[dep]).norm(dim=-1) / h[dep].norm(dim=-1), m); add(q + "cos", torch.cosine_similarity(r["z"][i + 1] - r["ys"][i], h[dep] - r["ys"][i], -1).nan_to_num(0), m)
        for d, (u, _, _) in enumerate(bt): R[u] = {k: float(v[d]) for k, v in S.items()}
        E.close(); del E, dc; gc.collect(); torch.cuda.empty_cache()
    json.dump(dict(arm=nm, cfg=C[nm], id=arm.id(), docs=R), open(fn, "w")); t = sum(r["n"] for r in R.values()); s = lambda k: sum(r.get(k, 0) for r in R.values()) / t  # noqa
    print(f"{a.model} {nm} tokens {t:.0f} nll {s('nll'):.4f} kl {s('kl'):.4f} agree {s('agree'):.4f} {time.time() - t0:.0f}s", flush=True)
print("ALLDONE")
