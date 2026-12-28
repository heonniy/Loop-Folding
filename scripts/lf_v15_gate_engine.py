"""S0: the fused one-token path against the earlier engine. Same random history, same token; per path: relative error of the final state, KL and top-1 of the next-token distribution, K/V error, then timing of both as CUDA graphs.
python scripts/lf_v15_gate_engine.py --model ouro14t [--Bs 1,8 --ctx 2048]"""
import argparse, json, statistics as st
import torch
from lf_v7_roll import setup
from loopfold.engine import Engine
from loopfold.lf_v15_engine import Eng15
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--Bs", default="1,8"); ap.add_argument("--ctx", type=int, default=700); ap.add_argument("--tctx", type=int, default=2048); ap.add_argument("--out"); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; res = {"model": a.model}
TXT = "The recurrence relation follows by induction: if a_n = 2a_{n-1} + 1 and a_0 = 0 then a_n = 2^n - 1, because doubling the previous value and adding one preserves the form. "
ids = tok(TXT * 60)["input_ids"]


def seq(E, t, pos):
    """native sequential token through the lane interface"""
    ctx, posids, pe = E.step_ctx(pos, 0 if E.fast else int(pos.max()) + 1)
    h, e = E.pre(t.view(-1, 1), posids, ctx, pe)
    if fam == "huginn": h = E.s0[torch.arange(E.B, device="cuda"), pos][:, None]
    s = []
    for i in range(D): h = E.core(i, h, e, posids, ctx, pe); s.append(h[:, 0].float())
    return E.head(E.post_hidden(h, posids, ctx, pe)[:, 0]), torch.stack(s)


with torch.no_grad():
    B = 4; T = a.ctx + 80; E = Eng15(spec, model, B=B, T=T, D=D); N = Engine(spec, model, B=B, T=T, D=D); L = [a.ctx - 37 * b for b in range(B)]
    for b in range(B):
        for q in (E, N): q.set_s0(b, 5 + b)
        x = torch.tensor(ids[b * 13:b * 13 + L[b]]); l1 = E.prefill(b, x)["logits_last"]; l2 = N.prefill(b, x)["logits_last"]; assert (l1 - l2).abs().max() < 1e-3
    R = {k: [] for k in ("kl", "top", "hid", "dk", "kl0", "hid0")}; F = Eng15(spec, model, B=B, T=T, D=D); F.fast = False
    for k in ("Kb", "Vb", "Kpre", "Vpre", "Kpost", "Vpost"): getattr(F, k).copy_(getattr(E, k))
    if fam == "huginn": F.s0.copy_(E.s0)
    F.pos.copy_(E.pos)
    for t in range(48):
        nx = torch.tensor([ids[b * 13 + L[b] + t] for b in range(B)], device="cuda"); pos = N.pos.clone(); lg, hn = N.decode(nx, capture=True); p = lg.log_softmax(-1); hn = hn[1:].float()
        for q, s_ in ((E, ""),) + (((F, "0"),) if fam != "dory" else ()):
            l1, h1 = seq(q, nx, pos); q.commit(pos=pos); R["kl" + s_].append((p.exp() * (p - l1.log_softmax(-1))).sum(-1)); R["hid" + s_].append(((h1 - hn).norm(dim=-1) / hn.norm(dim=-1)).max(0)[0])
            if s_ == "": R["top"].append((l1.argmax(-1) == lg.argmax(-1)).float())
        ar = torch.arange(B, device="cuda"); kn, ke = N.Kcore[:, :, ar, :, pos].float(), E.Kb[:, :, ar, :, pos].float(); R["dk"].append((kn - ke).norm() / kn.norm()[None])
    res["check"] = {k: [round(float(torch.stack(v).mean()), 6), round(float(torch.stack(v).max()), 6)] for k, v in R.items() if v}; print(a.model, "mean/max", res["check"], flush=True)
    # lanes: a grouped call must equal the same depths run one by one
    pos = E.pos.clone().fill_(L[-1]); X = torch.randn(D if D <= 4 else 8, B, E.H, device="cuda") * (hn[0].abs().mean() * 1.25); W = X.shape[0]
    e = torch.randn(B, 1, E.H, device="cuda", dtype=E.dtype) * .01 if fam != "ouro" else None
    ctx, ps, pe = E.group_ctx(0, W, pos, 0); Y = E.core(0, X.reshape(W * B, 1, -1).to(E.dtype), None if e is None else e.repeat(W, 1, 1), ps, ctx, pe)[:, 0].float().view(W, B, -1); kv = E.Ks.clone()
    er = []; ek = []
    for w in range(W):
        ctx, ps, pe = E.step_ctx(pos, 0); y = E.core(w, X[w][:, None].to(E.dtype), e, ps, ctx, pe)[:, 0].float(); er.append(float(((y - Y[w]).norm(dim=-1) / y.norm(dim=-1)).max())); ek.append(float((E.Ks[:, w].float() - kv[:, w].float()).norm() / kv[:, w].float().norm()))
    res["lanes"] = [max(er), max(ek)]; print("grouped vs single", res["lanes"], flush=True); del E, N, F; torch.cuda.empty_cache()

    def graph(f, n=60):
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_): f(); f()
        torch.cuda.current_stream().wait_stream(s_); G = torch.cuda.CUDAGraph()
        with torch.cuda.graph(G): f()
        for _ in range(15): G.replay()
        x, y, ts = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
        for _ in range(n): x.record(); G.replay(); y.record(); y.synchronize(); ts.append(x.elapsed_time(y))
        return st.median(ts)
    res["ms"] = {}
    for B in map(int, a.Bs.split(",")):
        E = Eng15(spec, model, B=B, T=a.tctx + 300, D=D); E.Kb.normal_(0, .5); E.Vb.normal_(0, .5); E.pos.fill_(a.tctx); t = torch.zeros(B, dtype=torch.long, device="cuda"); e_ = torch.zeros(B, 1, E.H, device="cuda", dtype=E.dtype) + .01
        def full():
            seq(E, t, E.pos); E.commit(pos=E.pos)
        def call(i, W):
            def f():
                ctx, ps, pe = E.group_ctx(i, W, E.pos, 0); E.core(i, torch.ones(W * B, 1, E.H, device="cuda", dtype=E.dtype) * .01, None if fam == "ouro" else e_.repeat(W, 1, 1), ps, ctx, pe)
            return f
        r = {"full": graph(full)}
        for W in ((1, 2, 3, 4) if D <= 4 else (1, 2, 4, 6, 8)): r[f"call{W}"] = graph(call(0, W))
        def prepost():
            ctx, ps, pe = E.step_ctx(E.pos, 0); h, e = E.pre(t.view(-1, 1), ps, ctx, pe); E.head(E.post_hidden(h if h is not None else e, ps, ctx, pe)[:, 0])
        r["pre+post"] = graph(prepost); r["commit"] = graph(lambda: E.commit(pos=E.pos)); res["ms"][B] = r; print("B", B, {k: round(v, 3) for k, v in r.items()}, flush=True); del E; torch.cuda.empty_cache()
if a.out: json.dump(res, open(a.out, "w"), indent=1)
print("ALLDONE")
