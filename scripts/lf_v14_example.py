"""One token before and after the new corrector (dev documents, teacher forcing, own histories).   python scripts/lf_v14_example.py --model ouro14t --part example
Runs Full (seq), B13 (frozen in lf_v13) and the frozen pick side by side on 2 dev documents x 120 tokens. The example is chosen by a fixed rule: among the tokens where B13 misses the top-1 of Full and the pick has it back, the one whose
change of KL(Full || .) is the median. The number of tokens gained and lost is printed with it. Only the candidate tokens of that one step are stored, no document text."""
import json, os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/lf_v14_checks.py")).read(); cut = src.index("syn(); globals()[a.part]()"); __file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/lf_v14_checks.py"); exec(compile(src[:cut], __file__, "exec"))
from loopfold import lf_v14_docs  # noqa: E402
lf_v14_docs.install(); docs, _ = get_docs(tok, "sol", "dev", 2, 0, fam, 256, 128, "lf_v14"); Z = json.load(open("configs/lf_v14/freeze.json"))["models"][a.model]; W = json.load(open("configs/lf_v14/waves/test.json"))["models"][a.model]["arms"]
n = min(120, min(len(t) for _, _, t in docs) - 1); X = {"Full": W["seq"], "B13": W["B13"], "new": W[Z["pick"]]}; L = {}
with torch.no_grad():
    for k, s in X.items():
        q = S(s, pad=140); o = []
        for _ in range(n): q.step(); o.append(torch.log_softmax(q.lg.float(), -1))
        L[k] = torch.stack(o); q.close(); del q; torch.cuda.empty_cache()      # [token, doc, vocab]
P = L["Full"].exp(); kl = {k: (P * (L["Full"] - L[k])).sum(-1) for k in ("B13", "new")}; t1 = {k: v.argmax(-1) for k, v in L.items()}; gain = (t1["B13"] != t1["Full"]) & (t1["new"] == t1["Full"]); lost = (t1["B13"] == t1["Full"]) & (t1["new"] != t1["Full"]); d = kl["new"] - kl["B13"]
g = gain.nonzero(); assert len(g), "no such token"; v = torch.stack([d[i, j] for i, j in g]); i, j = g[v.argsort()[len(g) // 2]].tolist(); top = torch.stack([L[k][i, j].topk(3).indices for k in L]).unique().tolist(); y = docs[j][2][i + 1]
r = dict(model=a.model, pick=Z["pick"], tokens=n * 2, gained=int(gain.sum()), lost=int(lost.sum()), step=i, kl_B13=float(kl["B13"][i, j]), kl_new=float(kl["new"][i, j]), next_token=tok.decode([y]), p_next={k: float(L[k][i, j, y].exp()) for k in L}, prob={tok.decode([c]): {k: round(float(L[k][i, j, c].exp()), 4) for k in L} for c in top}, mean_kl={k: float(x.mean()) for k, x in kl.items()})
print(json.dumps(r, ensure_ascii=False, indent=1)); json.dump(r, open(f"analysis/lf_v14/example_{a.model}.json", "w"), ensure_ascii=False, indent=1); print("ALLDONE")
