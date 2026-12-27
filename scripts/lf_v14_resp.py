"""lf_v14 S1 (offline diagnosis): what a change d of a lane's input becomes inside ONE backbone call, at the state of a real rollout of --arm. T = F(x + d) - F(x), same history, external input and position, d = the adopted correction of the previous output minus nothing else.
path   |D_l| / |d|, cos(D_l, d), cos(D_l, D_l-1) of the residual stream before every block and at the output
sub    branch values of the x run replaced one group at a time by those of the x + d run, the rest of the call continued: share of T recovered, and (last lane of the schedule) the real next-token NLL change
size   T(s d) / s for s = .25, .5, 1 and the exact JVP at x, the JVP averaged over the segment; the same for a random direction of equal norm;  noise: the x run repeated in another batch position
python scripts/lf_v14_resp.py --model ouro14t --panel nat --arm '..'"""
import argparse, json, os, time
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v14_docs
from loopfold.lf_v14_grad import lanes_f, readout_f
from loopfold.lf_v14_rig import ALLOW, Arm14, Rig14
from loopfold.lf_v10_rig import Eng10
from loopfold.lf_v8_rig import unit
import math
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 32), ("bd", 16)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--role", default="cal"); a = ap.parse_args(); lf_v14_docs.install(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"; arm = Arm14("x=" + a.arm, D, a.model); ret = load_prior(a.model, fam)[0] if arm.cs.prior else None
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, "lf_v14"); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v14/resp/{a.model}"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); rows = []


def run(E, dep, X, e, pos, km, sub=None, ref=None):
    """one lane [B,H]; ref = record of another run whose branch outputs are used for the groups in sub ({('a',l),('m',l),'in'}) -> output, record"""
    B = X.shape[0]; _, posids, pe = E.group_ctx(0, 1, pos, km); h = X[:, None].to(E.dtype); rec = dict(r=[], a=[], m=[]); sub = sub or set(); pick = lambda k, l, v: ref[k][l] if (k, l) in sub else v  # noqa
    if not O: h = E.m.transformer.adapter(torch.cat([h, e.to(E.dtype)], -1)); h = ref["r"][0] if "in" in sub else h
    for l in range(E.L):
        rec["r"].append(h)
        if O:
            ly = E.m.model.layers[l]; at, z = ly.self_attn, ly.input_layernorm(h); q, k, v = (f(z).view(B, 1, -1, at.head_dim).transpose(1, 2) for f in (at.q_proj, at.k_proj, at.v_proj)); q, k = E.rotary(q, k, *pe)
            x = pick("a", l, ly.input_layernorm_2(at.o_proj(lanes_f(E, l, (dep,), q[:, :, 0], k[:, :, 0], v[:, :, 0], pos, km, at.scaling).reshape(B, 1, -1)))); u = h + x; f = pick("m", l, ly.post_attention_layernorm_2(ly.mlp(ly.post_attention_layernorm(u)))); h = u + f
        else:
            blk = E.m.transformer.core_block[l]; q, k, v = E._hqkv(blk, h, pe); x = pick("a", l, blk.attn.proj(lanes_f(E, l, (dep,), q[:, :, 0], k[:, :, 0], v[:, :, 0], pos, km, 1.0 / math.sqrt(E.hd)).reshape(B, 1, -1))); u = blk.norm_2(x + h); f = pick("m", l, blk.mlp(blk.norm_3(u))); h = blk.norm_4(f + u)
        rec["a"].append(x); rec["m"].append(f)
    rec["r"].append(h); return (E.m.model.norm(h) if O else h)[:, 0].float(), rec


def subO(E, r0, r1, which):
    """Ouro: the call ends in a sum, r_L = x + sum of branches, y = norm(r_L): substitute the summed branch differences of the two finished runs"""
    s = r0["r"][-1][:, 0].float()
    for k, l in which: s = s + ((r1["r"][0] - r0["r"][0]) if k == "d" else (r1[k][l] - r0[k][l]))[:, 0].float()
    return E.m.model.norm(s[:, None].to(torch.float32))[:, 0].float()


class Tap:
    c = {}
    def __call__(s, c): s.c[c["si"]] = {k: (c[k].clone() if torch.is_tensor(c[k]) else c[k]) for k in "XYZaWS"}


cos = lambda p, q: torch.nn.functional.cosine_similarity(p.float(), q.float(), dim=-1)  # noqa
with torch.no_grad():
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl="triton"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig14(E, arm, ret, mem=torch.stack(st, 1)); tp = r.tap = Tap()
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids, nx = (torch.tensor([t[min(k + q, len(t) - 1)] for _, _, t in ba], device="cuda") for q in (0, 1)); ok = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); h0, e, c = r.begin(ids, pos, km); tp.c = {}; res = r.run10(h0, e, pos, km); lp0 = torch.log_softmax(r.readout(res["final"], c), -1)
            if k % a.every == a.every // 2 and ok.any():
                nl = lambda h: -torch.log_softmax(readout_f(E, h, pos, km), -1).gather(-1, nx[:, None])[:, 0]  # noqa
                last = len(arm.segs) - 1; L = [(1, 1), (1, 2)] if O else [(s, j) for s in range(1, last + 1) for j in ((1, 4, 6) if s in (1, 4, last) else (4,))]
                for si, j in L:
                    q = tp.c[si]; x, zp, dep = q["X"][j], (q["Z"][j] if j > 1 or not O else q["Y"][0]), q["a"] + j; d = zp - x; y, r0 = run(E, dep, x, e, pos, km); y1, r1 = run(E, dep, x + d, e, pos, km); T = y1 - y; fin = si == last and j == arm.segs[si][1] - 1; row = dict(si=si, j=j)
                    P = [(b - a_)[:, 0].float() for a_, b in zip(r0["r"], r1["r"])] + [T]; nd = d.norm(dim=-1); row["ratio"] = [v.norm(dim=-1) / nd for v in P]; row["cos_d"] = [cos(v, d) for v in P]; row["cos_prev"] = [cos(P[i], P[i - 1]) for i in range(1, len(P))]
                    yb, _ = run(E, dep, x.roll(1, 0).roll(-1, 0), e, pos, km); row["noise"] = [(y - q["Y"][j]).norm(dim=-1) / T.norm(dim=-1), (yb - y).norm(dim=-1) / T.norm(dim=-1)]; row["cos_orth"] = [cos(T, d - (d * (y - x)).sum(-1, keepdim=True) / (y - x).pow(2).sum(-1, keepdim=True) * (y - x))]
                    al = range(E.L); Q4 = [range(i * E.L // 4, (i + 1) * E.L // 4) for i in range(4)]
                    if O: G = {"d alone": [("d", 0)], "attention": [("a", l) for l in al], "MLP": [("m", l) for l in al], "d + attention": [("d", 0)] + [("a", l) for l in al], "d + MLP": [("d", 0)] + [("m", l) for l in al], **{f"blocks {q_[0]}-{q_[-1]}": [(w, l) for l in q_ for w in "am"] for q_ in Q4}, "all": [("d", 0)] + [(w, l) for l in al for w in "am"]}; ys = {g: subO(E, r0, r1, w) for g, w in G.items()}; ref = subO(E, r0, r1, [])
                    else: G = {"adapter": {"in"}, **{f"attention {l}": {("a", l)} for l in al}, **{f"MLP {l}": {("m", l)} for l in al}, "adapter + attention": {"in"} | {("a", l) for l in al}, "adapter + MLP": {"in"} | {("m", l) for l in al}, "all": {"in"} | {(w, l) for l in al for w in "am"}}; ys = {g: run(E, dep, x, e, pos, km, w, r1)[0] for g, w in G.items()}; ref = y
                    row["r2"] = {g: 1 - (v - ref - T).pow(2).sum(-1) / T.pow(2).sum(-1) for g, v in ys.items()}
                    if fin: b0 = nl(ref); row["dnll"] = {**{g: nl(v) - b0 for g, v in ys.items()}, "N": nl(q["Z"][j + 1]) - b0}
                    with sdpa_kernel(SDPBackend.MATH):
                        f = lambda t: run(E, dep, t, e, pos, km)[0]; J = lambda x_, v: torch.func.jvp(f, (x_,), (v,))[1]  # noqa
                        for nm, v in (("d", d), ("random", nd[:, None] * unit(torch.randn(d.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(k))))):
                            Tv = T if nm == "d" else run(E, dep, x + v, e, pos, km)[0] - y; jv = J(x, v); rel = lambda t: (t - Tv).norm(dim=-1) / Tv.norm(dim=-1)  # noqa
                            row[f"size_{nm}"] = {"|T|/|d|": Tv.norm(dim=-1) / nd, "T(.25d)/.25": rel((run(E, dep, x + .25 * v, e, pos, km)[0] - y) / .25), "T(.5d)/.5": rel((run(E, dep, x + .5 * v, e, pos, km)[0] - y) / .5), "T(.75d)/.75": rel((run(E, dep, x + .75 * v, e, pos, km)[0] - y) / .75), "JVP": rel(jv), "JVP segment": rel(sum(J(x + s * v, v) for s in (.125, .375, .625, .875)) / 4), "cos(JVP,T)": cos(jv, Tv)}
                    f_ = lambda o: {g: f_(v) for g, v in o.items()} if isinstance(o, dict) else [f_(v) for v in o] if isinstance(o, list) else [round(float(t), 5) for t in o[ok]] if torch.is_tensor(o) else o  # noqa
                    rows.append({**f_(row), "u": [int(i0 + i) for i in ok.nonzero()[:, 0]], "k": k})
            E.commit(pos=pos)
        r.close(); E.close(); del E, r; torch.cuda.empty_cache(); print(bi, B, n, round(time.time() - t0), flush=True)
json.dump(dict(model=a.model, panel=a.panel, arm=a.arm, split=sha, rows=rows), open(f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:04d}.json", "w")); print("ALLDONE", round(time.time() - t0))
