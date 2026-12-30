"""V16 checks before any result: the fused decoder (Dec16) against a slow reference written separately from the original modules (loopfold.engine: one lane at a time, FP32 rules re-derived here from the plan).
Teacher-forced on the same tokens, each side with its own K/V and history.  Per method: used inputs, raw outputs, adopted states, stored K/V, next-token KL; plus the behavioural checks of section 3.2.
python scripts/lf_v16_gate.py --model ouro14t --arms full_depth,ours [--steps 24 --cfg file.json] [--part ref,behave,batch]"""
import argparse, json, os, sys
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v16_fold as F, corrop_v3 as V
from loopfold.engine import Engine
from loopfold.lf_v16_fold import Arm16, Dec16, Eng16, baselines
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--arms", default="full_depth,depth_reduction,naive_parallel"); ap.add_argument("--cfg", default=""); ap.add_argument("--steps", type=int, default=24); ap.add_argument("--show", type=int, default=0); ap.add_argument("--sync", type=int, default=0); ap.add_argument("--part", default="ref"); ap.add_argument("--out", default=""); a = ap.parse_args()
PLAN = json.load(open(f"{ROOT}/configs/lf_v16/plan.json")); fam_ = PLAN["models"][a.model]; prof = PLAN["profiles"][fam_]; CF = baselines(prof)
if a.cfg: CF.update(json.load(open(a.cfg))[a.model])
W0 = prof["windows"]; CF.setdefault("copy", dict(method="ours", wins=W0)); CF.setdefault("lin", dict(method="ours", wins=W0, P=dict(int="lin:.5", hist=1, M=16, k=4, beta=.5, cap=[1.5, 2.], nr=1), H=dict(key="id:.5"), K={"*": ["proj", .5]}))
spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; torch.set_grad_enabled(False); dev = "cuda"
TX = ["Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ", "A bag holds 4 red and 6 blue marbles; two are drawn without replacement. The probability that both are red is computed as follows. ",
      "Consider the triangle with sides 5, 12 and 13. Because 25 + 144 = 169 it has a right angle, so its area is 30. ", "The sum of the first n odd numbers equals n squared; we prove this by induction on n and check n = 1, 2, 3. "]
IDS = [tok(t * 40)["input_ids"] for t in TX]; PL = [260, 197, 231, 144]


class Ref:
    """one request, one lane at a time, native modules"""
    def __init__(s, arm, T): s.E = Engine(spec, model, B=1, T=T, D=D); s.a = arm; s.HV, s.HW = [], []; s.g = V.NORM["g"]
    def start(s, ids, seed): s.E.set_s0(0, seed); return s.E.prefill(0, torch.tensor(ids), depth=D)["logits_last"]
    def ctx(s, pos):
        from loopfold.engine import Ctx
        E = s.E; p = torch.tensor([[pos]], device=dev); c = Ctx("fill", rows=slice(0, 1), posids=p, kmax=pos + 1, contig=False); c.masks = E._masks(c, 1); return p, c, E._pe(E._dummy(1, 1), p)
    def lane(s, d, x): y = s.E.core(d, x.to(E_DT)[None, None], s.e, s.p, s.c, s.pe)[0, 0].float(); return y      # writes bank d at pos
    def nrm(s, p, b):
        if s.g is None: return p * b.norm() / p.norm()
        g = s.g.abs(); g = torch.where(g > 1e-6 * g.max(), s.g, 1e-6 * g.max()); return p * ((b / g).pow(2).mean().sqrt() / (p / g).pow(2).mean().sqrt())
    def hist(s, v):
        P = s.a.P; M, k, lam = int(P.get("M", 16)), int(P.get("k", 4)), float(P.get("lam", .01)); hv, hw = s.HV[-M:], s.HW[-M:]
        if not hv: return None
        c = torch.stack([(h @ v) / h.norm() / v.norm() for h in hv]); top = [i for i in c.argsort(descending=True)[:k].tolist() if c[i] > 0]
        if not top: return None
        X = torch.stack([hv[i] / hv[i].norm() for i in top], 1).double(); u = (v / v.norm()).double(); w = torch.linalg.solve(X.T @ X + lam * torch.eye(len(top), device=dev, dtype=torch.float64), X.T @ u); return sum(float(w[n]) * float(v.norm() / hv[i].norm()) * hw[i] for n, i in enumerate(top))
    def token(s, t, pos):
        E, a = s.E, s.a; s.p, s.c, s.pe = s.ctx(pos); h, s.e = E.pre(torch.tensor([[t]], device=dev), s.p, s.c, s.pe); h = E.s0[0, pos] if fam == "huginn" else h[0, 0]; st = {0: h.float()}; carry = {}; rec = []
        for w, (W, S) in enumerate(a.wins):
            j0 = a.starts[w]; kn = {**st, **carry}; xs = [kn[j] for j in range(j0, j0 + W) if j in kn]; av = j0 + len(xs) - 1; n = W - len(xs); b = kn[av]
            if n:
                if a.method != "ours" or not a.P: xs += [b] * n
                else:
                    P = a.P; v = b - kn[av - 1]; J = s.hist(v) if P.get("hist") and w == a.first else None; pp = []
                    for k in range(n):
                        q = torch.zeros_like(b); beta = P.get("beta")
                        if a.pc:
                            m = a.pc[f"{w}.{k + 1}"]; phi = torch.cat([s.feat(f, kn, av) for f in m["feats"]]); q = m["U"].T @ (m["V"].T @ (phi - m["m"].flatten())) + m["mu"]; beta = m.get("beta", 0.) if beta is None else beta
                            if J is not None and m.get("res"): q = q - beta * (m["res"]["U"].T @ (m["res"]["V"].T @ (phi - m["m"].flatten())) + m["res"]["mu"])
                        elif str(P["int"]).startswith("lin"): g = float(P["int"][4:]); q = v * sum(g ** t_ for t_ in range(1, k + 2))
                        if J is not None: q = q + (1. if beta is None else beta) * J[k]
                        if P.get("gain"): q = q * P["gain"][min(k, len(P["gain"]) - 1)]
                        if P.get("cap"): q = q * min(1., float(P["cap"][min(k, len(P["cap"]) - 1)] * v.norm() / q.norm().clamp_min(1e-9)))
                        pp.append(s.nrm(b + q, b) if P.get("nr") else b + q)
                    xs += pp
            if w == 0 and a.tapl: s.taps, hk = {}, [E.m.model.layers[l].register_forward_pre_hook(lambda m_, i_, l=l: s.taps.__setitem__(l, i_[0][0, 0].float())) for l in a.tapl] if fam == "ouro" and False else []
            ys = [s.lane(j0 + k, xs[k]) for k in range(W)]; z = [xs[0], ys[0]]
            for k in range(1, W):
                y, x = ys[k], xs[k]; d = z[k] - x; key = a.H.get("key")
                if a.method == "ours" and key and key.startswith("id"): y = y + float(a.H.get("gain", 1.)) * float(key[3:]) * d
                z.append(y)
            if n and a.method == "ours" and w == a.first: new = (b - kn[av - 1], torch.stack([ys[av - j0 + k] for k in range(n)]) - b)
            if a.method == "ours" and a.K:
                for k in range(1, S): s.kv(j0 + k, z[k] - xs[k], pos, z[k], xs[k])
            rec.append((xs, ys, z)); st.update({j0 + k: z[k] for k in range(1, S + 1)}); carry = {j0 + k: z[k] for k in range(S + 1, W + 1)}; last = z[W]
        f = last if a.method == "naive_parallel" else st[a.starts[-1] + a.wins[-1][1]]; lg = E.head(E.post_hidden(f.to(E_DT)[None, None], s.p, s.c, s.pe)[:, 0])[0]
        if a.method == "ours" and a.first is not None and a.P.get("hist"): s.HV.append(new[0]), s.HW.append(new[1])
        return lg, rec
    def feat(s, f, kn, av): return dict(b=lambda: kn[av], v=lambda: kn[av] - kn[av - 1], v2=lambda: kn[av - 1] - kn[av - 2] if av > 1 else 0 * kn[av], s0=lambda: kn[0], e=lambda: s.e[0, 0].float(), nv=lambda: (kn[av] - kn[av - 1]).norm() / kn[av].norm() * kn[av])[f]()
    def own(s, l, h):
        """K, V (before RoPE) that core layer l makes of a loop input h arriving at it unchanged, by the model's own modules"""
        h = h.to(E_DT)[None, None]; n = torch.nn.functional.normalize
        if fam == "ouro": y = model.model.layers[l]; u = y.input_layernorm(h); k, v = y.self_attn.k_proj(u), y.self_attn.v_proj(u)
        if fam == "huginn": y = model.transformer.core_block[l]; t = y.attn; _, k, v = t.Wqkv(y.norm_1(model.transformer.adapter(torch.cat([h, s.e], -1)))).split(t.chunks, dim=2)
        if fam == "dory": y = model.model.layers[G15.n_pre + l]; u = n(n(h.float(), dim=-1) + s.e.float(), dim=-1).to(E_DT); k, v = y.self_attn.k_proj(u), y.self_attn.v_proj(u)
        k, v = (t.float().view(G15.nkv, G15.hd) for t in (k, v))
        if fam == "huginn": k = k + y.attn.qk_bias.split(1, dim=0)[1].float().view(-1, G15.hd)
        return (n(k, dim=-1) if fam == "dory" else k), v
    def kv(s, dep, d, pos, z, x):
        """layer 0: exactly what the adopted input gives; later layers: g x (own(z) - own(x)); rotated with the model's own table"""
        r = s.a.krule(dep)[1]
        if r is None or r[0] != "proj": return
        E, g, n = s.E, float(r[1]), G15.hd // 2
        for l in range(E.L):
            (k, v), (k0, v0) = s.own(l, z), s.own(l, x)
            if l: k, v = g * (k - k0), g * (v - v0)
            c, sn = (t[pos].float() for t in G15.cs[G15.W[G15.n_pre + l].get("type")])
            kr = torch.stack([k[:, ::2] * c[::2] - k[:, 1::2] * sn[::2], k[:, 1::2] * c[::2] + k[:, ::2] * sn[::2]], -1).flatten(-2) if fam == "huginn" else torch.cat([k[:, :n] * c[:n] - k[:, n:] * sn[:n], k[:, n:] * c[:n] + k[:, :n] * sn[:n]], -1)
            for bank, t in ((E.Kcore, kr), (E.Vcore, v)): bank[l, dep, 0, :, pos] = (t + (bank[l, dep, 0, :, pos].float() if l else 0.)).to(E_DT)


rel = lambda p, q: float((p - q).norm() / q.norm().clamp_min(1e-9))  # noqa
res = {}
for nm in a.arms.split(","):
    arm = Arm16(nm, CF[nm], a.model, D); T = 420; B = 4; G15 = E = Eng16(spec, model, B=B, T=T, D=D, bank_map=list(range(D))); E_DT = E.dtype; dec = Dec16(E, arm)
    for b in range(B): l1 = dec.begin(b, IDS[b][:PL[b]], 10 ** 6, 7 + b); dec.act[b] = True
    dec.fin.zero_(); R = {k: [] for k in ("x", "y", "z", "kl", "K", "top")}; FT = torch.tensor([IDS[b][PL[b]:PL[b] + a.steps + 1] for b in range(B)], device=dev); dec.tok.copy_(FT[:, 0]); refs = [Ref(arm, T) for _ in range(B)]; pre = []
    for b in range(B): pre.append(float((refs[b].start(IDS[b][:PL[b]], 7 + b) - 0).abs().max() * 0))
    if a.part == "ref":
        for t in range(a.steps):
            dec.log, dec.force, p0 = [], FT[:, t + 1], dec.pos.clone(); E.seen = []; dec.step(); lg = dec.lg.float(); order = [s[0] for s in E.seen]; E.seen = None; assert order == [tuple(range(j, j + W)) for j, (W, S) in zip(arm.starts, arm.wins)], order
            for b in range(B):
                l2, rec = refs[b].token(int(FT[b, t]), int(p0[b])); p = l2.float().log_softmax(-1); R["kl"].append(float((p.exp() * (p - lg[b].log_softmax(-1))).sum())); R["top"].append(float(p.argmax() == lg[b].argmax()))
                for (xs, ys, z), q in zip(rec, dec.log): R["x"] += [rel(q["xs"][k][b], xs[k]) for k in range(len(xs))]; R["y"] += [rel(q["ys"][k][b], ys[k]) for k in range(len(ys))]; R["z"] += [rel(q["z"][k][b], z[k]) for k in range(1, len(z))]
                e = refs[b].E; ds = sorted({j + k for j, (W, _) in zip(arm.starts, arm.wins) for k in range(W)}); ds = ds if D <= 4 else ds[::5]; R["K"].append(max(rel(torch.cat([E.Kb[:, d, b, :, p0[b]], E.Vb[:, d, b, :, p0[b]]]).float(), torch.cat([e.Kcore[:, d, 0, :, p0[b]], e.Vcore[:, d, 0, :, p0[b]]]).float()) for d in ds))
                if a.sync:                                     # each token starts from the same K, V: rounding does not travel through the banks
                    for u, q in ((E.Kb, e.Kcore), (E.Vb, e.Vcore)): q[:, :D, 0, :, p0[b]] = u[:, :D, b, :, p0[b]].to(q.dtype)
                    if dec.hist: w_ = dec.wh[0]; h_ = int(dec.hptr[b] - 1) % dec.M; refs[b].HV[-1] = dec.HV[w_][b, h_].float().clone(); refs[b].HW[-1] = dec.HW[w_][b, h_].float().clone()
        n_ = lambda k: len(R[k]) // len(R["kl"])  # noqa: E731
        for i in sorted(range(len(R["kl"])), key=lambda i: -R["kl"][i])[:a.show]: print(f"   token {i // B} row {i % B} kl {R['kl'][i]:.4f} top {R['top'][i]:.0f} " + " ".join(f"{k} {[round(v, 3) for v in R[k][i * n_(k):(i + 1) * n_(k)]]}" for k in ("x", "y", "z", "K")), flush=True)
        res[nm] = {k: [round(sum(v) / len(v), 5), round((min if k == "top" else max)(v), 5)] for k, v in R.items()}; print(a.model, nm, "calls", arm.calls, "lanes", arm.lanes, "[mean, worst]", res[nm], flush=True)
    del E, dec, refs, G15; torch.cuda.empty_cache()
if a.out: json.dump(res, open(a.out, "w"), indent=1)
print("ALLDONE")
