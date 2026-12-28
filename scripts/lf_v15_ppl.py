"""WikiText-2 raw test perplexity. One continuous token row per tokenizer: rows joined as they are in the file; windows of 256 context tokens (Full prefill) + the next 256 scored ones, stride 256, last short piece included,
own K/V from an empty bank in every window. exp(sum NLL / sum tokens). A verified arm (ver=1) emits only tokens of its exact lane, so that lane's distribution is scored; `draft` is its look-ahead distribution.
python scripts/lf_v15_ppl.py --model ouro14t --arms full,p013,v013a --B 64 --shard 0/1 --tag test"""
import argparse, gc, hashlib, json, math, os, time
import torch
from lf_v15_gen import arms
from lf_v7_roll import RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arms", "full"), ("extra", ""), ("tag", "test"), ("shard", "0/1")): ap.add_argument("--" + k, default=d)
for k, d in (("B", 64), ("n", 0)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D = spec.d_ref; C = arms(a.model)
if a.extra: C.update(json.load(open(a.extra)))
txt = "".join(T._pq("wikitext2_raw_test.parquet")["text"]); ids = tok(txt, add_special_tokens=False)["input_ids"]; W = [(s, ids[s - 256:s], ids[s:s + 256]) for s in range(256, len(ids), 256)]; allw = len(W); i, k = map(int, a.shard.split("/")); W = W[:a.n or None][i::k]
OUT = f"{RAW}/lf_v15/ppl/{a.tag}/{a.model}"; os.makedirs(OUT, exist_ok=True); base = None
with torch.no_grad():
    for nm in a.arms.split(","):
        arm = Arm15(nm, C[nm], a.model, D); fn = f"{OUT}/{nm}_n{a.n}_s{i}of{k}_{arm.id()}.json"; t0 = time.time(); rec = {}
        if os.path.exists(fn): print("have", fn); base = base or (json.load(open(fn))["rec"] if nm == "full" else None); continue
        for i0 in range(0, len(W), a.B):
            bt = W[i0:i0 + a.B]; B = len(bt); n = max(len(t) for *_, t in bt); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(t) for *_, t in bt], device="cuda")
            for b, (_, _, t) in enumerate(bt): tg[b, :len(t)] = torch.tensor(t)
            E = Eng15(spec, model, B=B, T=256 + n + 8, D=D, bank_map=arm.banks(D)); dc = Dec15(E, arm); ls = torch.stack([dc.begin(b, p, 10 ** 6, s).view(-1) for b, (s, p, _) in enumerate(bt)]).float()
            nl, dr, box = torch.zeros(B, n + 1, device="cuda"), torch.zeros(B, n + 1, device="cuda"), {}; dc.tap = lambda q: box.update(q); ce = lambda lg, j: -lg.float().log_softmax(-1).gather(1, tg[:, j:j + 1])[:, 0]  # noqa: E731
            nl[:, 0] = dr[:, 0] = ce(ls, 0); dc.act.fill_(True); dc.fin.zero_(); dc.tok.copy_(tg[:, 0])
            for j in range(n - 1 + arm.lag):                         # the exact lane reports one step later
                dc.force = tg[:, min(j + 1, n)]; dc.step()
                if arm.ver and j >= arm.lag: nl[:, j - arm.lag + 1] = ce(E.m.lm_head(box["xl"]), j - arm.lag + 1)
                if j + 1 < n: dr[:, j + 1] = ce(dc.lg, j + 1)
            nl = nl if arm.ver else dr; m = torch.arange(n + 1, device="cuda")[None] < ln[:, None]
            for b, (s, _, t) in enumerate(bt): rec[s] = (float((nl[b] * m[b]).sum()), float((dr[b] * m[b]).sum()), len(t))
            E.close(); del E, dc, box, ls; gc.collect(); torch.cuda.empty_cache()
        N = sum(r[2] for r in rec.values()); s, d = (sum(r[q] for r in rec.values()) / N for q in (0, 1)); base = rec if nm == "full" else base; f0 = sum(r[0] for r in base.values()) / N if base else float("nan")
        json.dump(dict(vars(a), arm=nm, cfg=C[nm], arm_id=arm.id(), windows=allw, tokens=N, text_sha=hashlib.sha256(txt.encode()).hexdigest(), rec=rec), open(fn, "w")); print(f"{a.model} {nm:8s} windows {len(rec)}/{allw} tokens {N} PPL {math.exp(s):.4f} ratio {math.exp(s - f0):.4f} draft ratio {math.exp(d - f0):.4f} {time.time() - t0:.0f}s", flush=True)
print("ALLDONE")
