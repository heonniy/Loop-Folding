"""lf_v11 S3-S5 offline diagnosis of the corrector on real traces (role fit -> coefficients, role cal -> scores). Nothing here runs online.
 TBE   T = F(z) - F(x) (exact re-evaluation), E = h* - y, B = E - T : sizes, alignment, and the KL left when an ORACLE supplies T, E, only the direction or only the size of E
 H1    response ladder for T from d = z - x: identity, scalar, parallel / orthogonal to y - x, ridge of rank r, + x, y ; by size of d
 H2    conditional mean mu(phi0) against the innovation e1 (same target, same objective)
 H3    neighbours chosen before (key h1) or after the call (e1, dr): what a past label would give (request memory with ORACLE labels, delayed T labels, offline bank)
 H4    global gain, parallel/orthogonal pair, gain per observable group (4/8/16, shrunk), oracle grouping
Gains are selected on one half of the cal documents and scored on the other half (both ways, averaged).
python scripts/lf_v11_resp.py --model ouro14t --tag R2 [--parts tbe,h1,h2,h3,h4]"""
import argparse, json, os
import torch
from lf_v7_roll import setup
from lf_v11_fit import RAW, gram, load, reduce_rank, ridge
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=256); ap.add_argument("--parts", default="tbe,h1,h2,h3,h4"); ap.add_argument("--lam", type=float, default=1.); a = ap.parse_args()
O = a.model[0] == "o"; parts = a.parts.split(","); rep = {}
GR = (0, .1, .2, .3, .4, .5, .6, .8, 1., 1.25)
n2 = lambda t: t.float().norm(dim=-1)  # noqa
dot = lambda p, q: (p * q).sum(-1)  # noqa


def lad(name, D, T, w, P, Dc, Tc, Pc, R=None, Rc=None, extra=()):
    """response ladder: D, T fit tensors, *c cal tensors, R = y - x"""
    out = {}; N = len(w); H = D.shape[1]
    r2 = lambda p: [round(float(1 - (p[Pc == q] - Tc[Pc == q]).pow(2).sum() / Tc[Pc == q].pow(2).sum()), 4) for q in Pc.unique()]  # noqa
    out["identity"] = r2(Dc); s = (w * dot(D, T)).sum() / (w * dot(D, D)).sum(); out["scalar %.3f" % s] = r2(s * Dc)
    if R is not None:
        pp = lambda d, r: (dot(d, r) / dot(r, r).clamp_min(1e-12))[:, None] * r  # noqa
        A = pp(D, R); C = D - A; M = torch.stack([torch.stack([(w * dot(x, y)).sum() for y in (A, C)]) for x in (A, C)]).double(); v = torch.stack([(w * dot(x, T)).sum() for x in (A, C)]).double(); g = torch.linalg.solve(M, v).float(); Ac = pp(Dc, Rc)
        out["par %.3f orth %.3f" % (g[0], g[1])] = r2(g[0] * Ac + g[1] * (Dc - Ac))
    for nm, F, Fc in [("d", [D], [Dc])] + [(f"d+{k}", [D, x], [Dc, xc]) for k, x, xc in extra]:
        c = nm != "d"; fx = lambda s: torch.cat([f[s].float() for f in F], -1)  # noqa
        XX, XT, _, (m, mt) = gram(fx, lambda s: T[s], N, w, c); best = max(((sum(r2(q := ((torch.cat(Fc, -1) - (m if c else 0)) @ B + (mt if c else 0)))), l, B) for l, B in zip((.01, .1, 1., 10.), ridge(XX, XT, H, (.01, .1, 1., 10.)))), key=lambda t: t[0])
        B = best[2]; V, U = reduce_rank(B, XX, 256)
        for r in (8, 16, 32, 64, 256) if nm == "d" else (256,): out[f"{nm} rank {r} lam {best[1]}"] = r2((torch.cat(Fc, -1) - (m if c else 0)) @ V[:, :r] @ U[:, :r].T + (mt if c else 0))
        if nm == "d":
            q = (n2(Dc) / n2(Tc).median()); e = torch.quantile(q, torch.tensor([.25, .5, .75], device=q.device)); b = torch.bucketize(q, e); p = Dc @ B; out["d full, by |d| quartile"] = [round(float(1 - (p[b == i] - Tc[b == i]).pow(2).sum() / Tc[b == i].pow(2).sum()), 3) for i in range(4)]
    print(f"-- H1 {name}: R2 of T per panel"); [print(f"   {k:34s} {v}") for k, v in out.items()]; rep["h1 " + name] = out


if not O:
    cfgk = [f"X{i}" for i in range(1, 8)] + [f"Y{i}" for i in range(0, 8)] + ["hs"]; F, w, P, U = load(a.model, a.tag, "fit", cfgk, nfit=min(a.n, 128)); C, wc, Pc, Uc = load(a.model, a.tag, "cal", cfgk)
    f = lambda d, k, j: d[k][:, j].float()  # noqa
    for si in range(1, 6):                                            # window si (first input depth 1 + 4 (si - 1)), 8 lanes; the next one starts 4 depths later
        for j in (0, 2):
            g = lambda d: (f(d, f"X{si + 1}", j) - f(d, f"X{si}", j + 4), f(d, f"Y{si + 1}", j) - f(d, f"Y{si}", j + 4), f(d, f"Y{si}", j + 4) - f(d, f"X{si}", j + 4))  # noqa
            (D, T, R), (Dc, Tc, Rc) = g(F), g(C); dep = 1 + 4 * (si - 1) + j + 4; Ec = f(C, "hs", dep + 1) - f(C, f"Y{si}", j + 4); B = Ec - Tc
            print(f"== window {si} -> {si + 1}, depth {dep}: |d|/|x| {float((n2(Dc) / n2(C[f'X{si}'][:, j + 4])).mean()):.3f}  |T|/|d| {float((n2(Tc) / n2(Dc)).mean()):.3f}  |E|/|T| {float((n2(Ec) / n2(Tc)).mean()):.3f}  |B|/|E| {float((n2(B) / n2(Ec)).mean()):.3f}  cos(T,E) {float(torch.cosine_similarity(Tc, Ec).mean()):.3f}  cos(d,T) {float(torch.cosine_similarity(Dc, Tc).mean()):.3f}")
            lad(f"window {si} depth {dep}", D, T, w, P, Dc, Tc, Pc, R, Rc)
    json.dump(rep, open(f"analysis/lf_v11/resp_{a.model}_{a.tag}.json", "w"), indent=1); raise SystemExit

spec, model, tok = setup(a.model, "bf16"); W = model.lm_head.weight.detach().float(); del model.model; torch.cuda.empty_cache()
K = ["x0", "h1", "p2", "p3", "h2", "y3", "y4", "z3", "hs3", "hs4", "F3z", "pm4"]; cfg = json.load(open(next(f"{RAW}/prof/{a.model}/{a.tag}/{f}" for f in sorted(os.listdir(f"{RAW}/prof/{a.model}/{a.tag}")) if f.startswith("config_") and "fit" in f)))
rl = f"r{cfg['layers'][-1]}"; K.append(rl); F, w, P, U = load(a.model, a.tag, "fit", K, nfit=a.n); C, wc, Pc, Uc = load(a.model, a.tag, "cal", K); N, Nc = len(w), len(wc)


def kl(z, d=C, ix=None):
    """KL(p(h4*) || p(z)) per token"""
    o = []; ix = torch.arange(len(z), device=z.device) if ix is None else ix
    for i in range(0, len(z), 2048): l = (d["hs4"][ix[i:i + 2048]].float() @ W.T).log_softmax(-1); q = (z[i:i + 2048].float() @ W.T).log_softmax(-1); o.append((l.exp() * (l - q)).sum(-1))
    return torch.cat(o)


pan = lambda v: [round(float(v[Pc == p].mean()), 5) for p in Pc.unique()]  # noqa
half = Uc % 2 == 0
yc = C["y4"].float(); Ec = C["hs4"].float() - yc; Tc = C["F3z"].float() - yc; Bc = Ec - Tc; dc = C["z3"].float() - C["p3"].float(); xc = C["p3"].float()
E = F["hs4"].float() - F["y4"].float(); T = F["F3z"].float() - F["y4"].float()


def sel(U_, name):
    """gain on one half of the documents, score on the other"""
    t = torch.stack([kl(yc + g * U_) for g in GR]); o = torch.zeros(Nc, device=t.device); gs = []
    for h in (half, ~half): i = int(sum(t[:, h & (Pc == p)].mean(-1) for p in Pc.unique()).argmin()); o[~h] = t[i][~h]; gs.append(GR[i])
    print(f"   {name:44s} gain {gs}  KL {pan(o)}"); rep[name] = dict(gain=gs, KL=pan(o)); return o, t


k0 = kl(yc); wt = (2 * kl(F["y4"], F) / E.pow(2).sum(-1).clamp_min(1e-9)).clamp_min(0); wt = wt.clamp_max(torch.quantile(wt[:1000000], .99)); wt = wt * w; wt = wt / wt.sum()


def fit(feats, tgt=None, ww=None, centre=False, name="", lams=(.1, 1., 10.)):
    tgt = E if tgt is None else tgt; ww = wt if ww is None else ww; fx = lambda s: torch.cat([g(F, s) for g in feats], -1)  # noqa
    XX, XT, _, (m, mt) = gram(fx, lambda s: tgt[s], N, ww, centre); X = torch.cat([g(C, slice(None)) for g in feats], -1); best = None
    for l, B in zip(lams, ridge(XX, XT, E.shape[1], lams)):
        q = (X - m) @ B + mt if centre else X @ B; v = sum(kl(yc + .5 * q)[Pc == p].mean() for p in Pc.unique())
        if best is None or v < best[0]: best = (v, l, q)
    return best[2]


e1 = lambda d, s: d["h2"][s].float() - d["p2"][s].float()  # noqa
dr = lambda d, s: d["y3"][s].float() - d["p3"][s].float()  # noqa
u = lambda d, s: d["y4"][s].float() - d["p3"][s].float()  # noqa
ph = [lambda d, s: d["h1"][s].float() - d["x0"][s].float(), lambda d, s: d["h1"][s].float(), lambda d, s: d[rl][s].float()]
if "tbe" in parts:
    m = lambda v: [round(float(v[Pc == p].mean()), 3) for p in Pc.unique()]; cs = lambda p, q: m(torch.cosine_similarity(p, q))  # noqa
    print("== T / B / E at the adopted z3 (lane 3)"); s = {"|d|/|x|": m(n2(dc) / n2(xc)), "|T|/|d|": m(n2(Tc) / n2(dc)), "|E|/|y|": m(n2(Ec) / n2(yc)), "|T|/|E|": m(n2(Tc) / n2(Ec)), "|B|/|E|": m(n2(Bc) / n2(Ec)), "cos(T,B)": cs(Tc, Bc), "cos(T,E)": cs(Tc, Ec), "cos(d,T)": cs(dc, Tc), "cos(e2,E)": cs(e1(C, slice(None)), Ec)}
    [print(f"   {k:10s} {v}") for k, v in s.items()]; rep["tbe"] = s; g = fit([e1, dr, u]); q = lambda t: t / n2(t).clamp_min(1e-9)[:, None]  # noqa
    for nm, z in (("no correction", yc), ("oracle T", yc + Tc), ("oracle E - T", yc + Bc), ("oracle direction of E, size of the estimate", yc + q(Ec) * n2(g)[:, None]), ("estimated direction, oracle size", yc + q(g) * n2(Ec)[:, None]), ("estimate, gain .5", yc + .5 * g)): v = pan(kl(z)); print(f"   KL {nm:46s} {v}"); rep["kl " + nm] = v
    v = g; e = lambda A: m(n2(A - Ec) / n2(Ec)); print("   |A-T|/|T|, |A-E|/|E|, <A-T,B>/|E|^2 of the estimate", m(n2(v - Tc) / n2(Tc)), e(v), m(dot(v - Tc, Bc) / dot(Ec, Ec)))
if "h1" in parts:
    D = F["z3"].float() - F["p3"].float(); print("== H1"); lad("lane 3", D, T, w, P, dc, Tc, Pc, F["y4"].float() - F["p3"].float(), yc - xc, [("x,y", torch.cat([F["p3"].float(), F["y4"].float()], -1), torch.cat([xc, yc], -1)), ("e2", e1(F, slice(None)), e1(C, slice(None)))])
    A = fit([lambda d, s: d["z3"][s].float() - d["p3"][s].float()], T, w); sel(A, "response fit to T (l2), used as correction"); sel(fit([dr], E, w), "same feature, fit to E (l2)"); sel(fit([dr]), "same feature, fit to E (KL weight)"); sel(dc, "identity d"); R = yc - xc; pr = (dot(dc, R) / dot(R, R).clamp_min(1e-9))[:, None] * R; sel(pr, "parallel part of d"); sel(dc - pr, "orthogonal part of d")
if "h2" in parts:
    print("== H2 conditional mean / innovation (target E, KL weight)"); fs = {"mu(phi0)": ph, "G e2": [e1], "mu + G e2": ph + [e1], "mu + dr,u": ph + [dr, u], "mu + G e2 + dr,u": ph + [e1, dr, u], "e2,dr,u": [e1, dr, u], "dr,u": [dr, u]}
    for nm, q in fs.items(): sel(fit(q, centre=len(q) > 3 or nm.startswith("mu")), nm)
    A = fit([e1, dr, u]); M = torch.randn(N, 1, device="cuda"); g = torch.Generator("cuda").manual_seed(0); pe = torch.randperm(Nc, generator=g, device="cuda"); q = A / n2(A).clamp_min(1e-9)[:, None]
    sel(q[pe] * n2(A)[:, None], "control: direction of another token, own size"); sel(q * n2(A)[pe][:, None], "control: own direction, size of another token"); sel(-A, "control: sign flipped"); R = torch.randn(A.shape, generator=g, device="cuda"); sel(R / n2(R)[:, None] * n2(A)[:, None], "control: random direction, own size")
if "h3" in parts:
    print("== H3 past labels of the same request, M = 32, softmax over 8 neighbours; the label source is stated"); un = lambda t: t / n2(t).clamp_min(1e-9)[:, None]  # noqa
    key = {"h1": un(C["h1"].float()), "e2": un(e1(C, slice(None))), "e2,dr": torch.cat([un(e1(C, slice(None))), un(dr(C, slice(None)))], -1) / 2 ** .5}; key["h1,e2,dr"] = torch.cat([key["h1"], key["e2,dr"] * 2 ** .5], -1) / 3 ** .5
    ix = torch.arange(Nc, device="cuda"); st = torch.zeros(Nc, dtype=torch.long, device="cuda"); ch = (Uc[1:] != Uc[:-1]).nonzero()[:, 0] + 1  # traces are stored step by step: rebuild (document, time) order
    od = torch.argsort(Uc * 100000 + torch.arange(Nc, device="cuda")); s = Uc[od]; past = torch.full((Nc, 32), -1, dtype=torch.long, device="cuda")
    for m_ in range(1, 33): same = torch.zeros(Nc, dtype=torch.bool, device="cuda"); same[m_:] = s[m_:] == s[:-m_]; j = (torch.arange(Nc, device="cuda") - m_).clamp_min(0); past[od, m_ - 1] = torch.where(same, od[j], -1)
    ok = past >= 0; g = torch.Generator("cuda").manual_seed(1); nb = {}
    for nm, k in key.items():
        sc = torch.cat([(k[i:i + 4096, None] * k[past[i:i + 4096].clamp_min(0)]).sum(-1) for i in range(0, Nc, 4096)]).masked_fill(~ok, -1e9); v, t = sc.topk(8, -1); nb[nm] = t; q = torch.where(v > -1e8, v, torch.full_like(v, -1e9)); pw = torch.where(ok.any(-1, keepdim=True), (q / .1).softmax(-1), 0.)
        for ln, L in (("oracle E", Ec), ("delayed T (needs a 5th lane)", Tc)): sel((pw[..., None] * L[past.gather(1, t).clamp_min(0)]).sum(1), f"key {nm}: {ln}")
    r = torch.rand(ok.shape, generator=g, device="cuda").masked_fill(~ok, -1).topk(8, -1); pw = (r.values >= 0).float(); pw = pw / pw.sum(-1, keepdim=True).clamp_min(1); sel((pw[..., None] * Ec[past.gather(1, r.indices).clamp_min(0)]).sum(1), "random 8 past slots: oracle E"); pw = ok.float() / ok.sum(-1, keepdim=True).clamp_min(1); sel(torch.cat([(pw[i:i + 4096, :, None] * Ec[past[i:i + 4096].clamp_min(0)]).sum(1) for i in range(0, Nc, 4096)]), "mean of all past slots: oracle E")
    full = ok.all(-1); rep["overlap"] = {k: round(float((nb["h1"][full][:, :, None] == nb[k][full][:, None]).any(-1).float().mean()), 3) for k in nb}; print("   share of the h1 neighbours kept", rep["overlap"])
    g = torch.randperm(N, device="cuda")[:32768]; kf = lambda d: torch.cat([un(e1(d, slice(None))), un(dr(d, slice(None)))], -1)  # noqa
    B_ = kf(F)[g]; EB = E[g]; A = kf(C); G_ = fit([e1, dr, u]); GF = None; o = torch.cat([((lambda v, t: ((v / .1).softmax(-1)[..., None] * EB[t]).sum(1))(*(A[i:i + 1024] @ B_.T).topk(32, -1))) for i in range(0, Nc, 1024)]); sel(o, "offline bank of other requests, key e2,dr"); sel(G_, "ridge on e2,dr,u (same labels)"); sel(.5 * (G_ + o), "mean of ridge and bank")
if "h4" in parts:
    print("== H4 conditional gains of the ridge correction (e2,dr,u)"); A = fit([e1, dr, u]); base, t = sel(A, "one global gain"); v = C["h1"].float() - C["x0"].float(); e = e1(C, slice(None)); gr = torch.tensor(GR, device="cuda")
    sig = {"|A|/|y|": n2(A) / n2(yc), "|e2|/|v|": n2(e) / n2(v), "cos(e2,dr)": torch.cosine_similarity(e, dr(C, slice(None))), "|dr|/|x|": n2(dr(C, slice(None))) / n2(xc), "cos(A,dr)": torch.cosine_similarity(A, dr(C, slice(None)))}
    pw = torch.where(Pc == 0, 1. / (Pc == 0).sum(), 1. / (Pc == 1).sum())
    for nm, s_ in list(sig.items()) + [("ORACLE group: true projection <A,E>/|A|^2", dot(A, Ec) / dot(A, A).clamp_min(1e-9))]:
        for G in (4, 8, 16):
            o = torch.zeros(Nc, device="cuda"); gg = []
            for h in (half, ~half):
                q = torch.quantile(s_[h].float(), torch.linspace(0, 1, G + 1, device="cuda")[1:-1]); b = torch.bucketize(s_.float(), q); L = torch.stack([(t[:, h & (b == i)] * pw[h & (b == i)]).sum(-1) / pw[h & (b == i)].sum() for i in range(G)]); gl = (t[:, h] * pw[h]).sum(-1) / pw[h].sum(); L = .7 * L + .3 * gl; i = L.argmin(-1); o[~h] = t[:, ~h].gather(0, i[b[~h]][None])[0]; gg.append([round(float(x), 2) for x in gr[i]])
            print(f"   {nm:44s} {G:2d} groups  KL {pan(o)}  dKL vs global {[round(float((o - base)[Pc == p].mean()), 5) for p in Pc.unique()]}  gains {gg[0] if G == 4 else ''}"); rep[f"h4 {nm} {G}"] = pan(o)
    R = yc - xc; pr = (dot(A, R) / dot(R, R).clamp_min(1e-9))[:, None] * R; o = torch.zeros(Nc, device="cuda"); tt = {(x, y): kl(yc + x * pr + y * (A - pr)) for x in (0, .25, .5, .75, 1.) for y in (.25, .5, .75, 1.)}
    for h in (half, ~half): k = min(tt, key=lambda c: sum(tt[c][h & (Pc == p)].mean() for p in Pc.unique())); o[~h] = tt[k][~h]; print("   parallel/orthogonal gains", k)
    print("   parallel/orthogonal pair KL", pan(o)); rep["h4 par/orth"] = pan(o)
os.makedirs("analysis/lf_v11", exist_ok=True); json.dump(rep, open(f"analysis/lf_v11/resp_{a.model}_{a.tag}.json", "w"), indent=1)
