"""What the frozen Ouro pick did inside the one token of analysis/lf_v14/example_<model>.json (dev document, descriptive, written after the test).   python scripts/lf_v14_example_trace.py --model ouro14t --part example
Relative sizes only: no text, no tensors. Same documents, order and history as lf_v14_example.py; the probabilities are checked against its file."""
import json, os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/lf_v14_checks.py")).read(); cut = src.index("syn(); globals()[a.part]()"); __file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/lf_v14_checks.py"); exec(compile(src[:cut], __file__, "exec"))
from loopfold import lf_v14_docs  # noqa: E402
lf_v14_docs.install(); docs, _ = get_docs(tok, "sol", "dev", 2, 0, fam, 256, 128, "lf_v14"); Z = json.load(open("configs/lf_v14/freeze.json"))["models"][a.model]; R0 = json.load(open(f"analysis/lf_v14/example_{a.model}.json")); i = R0["step"]; n = lambda t: float(t.float().norm())  # noqa
best = None
with torch.no_grad():
    q = S(Z["arms"][Z["pick"]], pad=140); q.run(i); r = q.r; W = []; KV = {}; f = r.kv_map; 
    def kv(pos): b = (r.E.Ks.clone().float(), r.E.Vs.clone().float()); f(pos); KV.update(b=b, a=(r.E.Ks.clone().float(), r.E.Vs.clone().float()))
    MID = {}; l0 = r.last13
    def last(X, Y, z3, *k, **kw): MID["z"] = z3.clone(); return l0(X, Y, z3, *k, **kw)
    r.last13 = last; r.kv_map = kv; r.tap = lambda c: W.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in c.items()}); q.step(); r.tap = None; p = torch.log_softmax(q.lg.float(), -1).exp()
    j = min((0, 1), key=lambda d: abs(float(p[d, q.t[d][i + 1]]) - R0["p_next"]["new"])); y = q.t[j][i + 1]
    c = [c for c in W if c["W"] == 3][0]; X, Y, Zc = (c[k][:, j] for k in "XYZ")
    o = dict(model=a.model, doc=j, step=i, p_next=float(p[j, y]), p_next_example=R0["p_next"]["new"], calls=[dict(first_depth=int(w["a"]) + 1, lanes=int(w["W"])) for w in W],
             pred_err={"p2": n(X[1] - Y[0]) / n(Y[0] - X[0]), "p3": n(X[2] - Y[1]) / n(Y[1] - X[1])}, cos_step={"p2": float(torch.cosine_similarity(X[1] - X[0], Y[0] - X[0], 0))},
             z3_change=n(MID["z"][j] - Y[1]) / n(Y[1] - X[1]), z4_change=n(Zc[3] - Y[2]) / n(Y[2] - X[2]), z3_change_abs=n(MID["z"][j] - Y[1]) / n(Y[1]), z4_change_abs=n(Zc[3] - Y[2]) / n(Y[2]))
    if KV:
        for nm, b, z in zip("KV", KV["b"], KV["a"]):
            for d in range(b.shape[1]):
                t = [(n((z - b)[l, d, j]) / max(n(b[l, d, j]), 1e-9)) for l in range(b.shape[0])]; hit = [l for l, v in enumerate(t) if v > 0]; o[f"{nm}_bank{d}"] = dict(layers=[hit[0], hit[-1]] if hit else None, mean_rel=sum(t) / max(1, len(hit)))
assert abs(o["p_next"] - o["p_next_example"]) < 1e-3, o; print(json.dumps(o, indent=1)); json.dump(o, open(f"analysis/lf_v14/example_trace_{a.model}.json", "w"), indent=1); print("ALLDONE")
