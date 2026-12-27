"""lf_v14 S1-S3, S5 on Ouro traces (own history of N): every candidate output of the last lane is read out by the model's own lm_head, so its REAL next-token NLL under the same state is exact (current token only; no K/V effect). fit documents -> coefficients, cal documents -> numbers.
python scripts/lf_v14_ouro.py --model ouro14t [--n 512] [--parts path,dir,obj,info,state] [--save]"""
import argparse, glob, json, os, sys, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, RAW
from loopfold import lf_v14_docs, corrop_v3 as V
from loopfold.lf_v14_rig import NBMU, coef, neigh
from loopfold.lf_v13_rig import scalars, SCAL
from loopfold.lf_v11_rig import low
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="N"); ap.add_argument("--n", type=int, default=512); ap.add_argument("--parts", default="path,dir,obj,info,state"); ap.add_argument("--save", default=""); [ap.add_argument("--" + k, type=type(d), default=d) for k, d in (("iters", 40), ("rf", 0), ("gate", 0), ("repl", 0), ("direct", 0), ("loss", "kl"), ("eta", 1.), ("mom", .8), ("sub", 2), ("terms", "bm"), ("map", "G1"), ("lam", "1."))]; ap.add_argument("--fe2", default=""); ap.add_argument("--xfull", default=""); ap.add_argument("--conf", type=int, default=0); ap.add_argument("--feats", default="d+e1+u"); ap.add_argument("--obj", default="nll,64,.1"); ap.add_argument("--out", default=""); a = ap.parse_args(); parts = a.parts.split(",")
lf_v14_docs.install(); spec, md, tok = setup(a.model, "bf16"); LM = md.lm_head.weight.detach().float(); del md.model.layers; torch.cuda.empty_cache(); SV = "lf_v14" if os.path.isdir(f"{RAW}/lf_v14/prof/{a.model}/{a.tag}") else "lf_v13"; PR = f"{RAW}/{SV}/prof/{a.model}/{a.tag}"; rep = {}; t0 = time.time(); BETA = dict(ouro14t=.25, ouro26t=.5)[a.model]      # lf_v13 traces: same fit / cal documents, frozen lf_v13 split
KEYS = ["x0", "h1", "p2", "p3", "h2", "y3", "y4", "z4", "hs3", "hs4", "a2", "a3", "m2", "m3", "pm3", "pm4"]


class D: pass


def data(role, n):
    o = D(); q = {k: [] for k in KEYS}; P, U, NX, SC = [], [], [], []
    for pi, p in enumerate(("nat", "sol")):
        for s in sorted({int(f.split("_")[-2]) for f in glob.glob(f"{PR}/{p}_{role}_*.pt")}):
            if s >= n: continue
            cfg = json.load(open(f"{PR}/config_{p}_{role}_{s:04d}.json")); docs, sha = get_docs(tok, p, role, cfg["n_docs"], s, "ouro", 256, 256, SV); assert sha == cfg["split"]; docs.sort(key=lambda r: len(r[2]))
            for f in sorted(glob.glob(f"{PR}/{p}_{role}_{s:04d}_*.pt")):
                d = torch.load(f, map_location="cpu", mmap=True); assert d["uid"] == [u for u, _, _ in docs]
                for k in KEYS: q[k].append(d["zN" if k == "z4" and "zN" in d else k].cuda())
                P += [pi] * len(d["ix"]); U += [pi * 100000 + s + int(i) for i in d["ix"][:, 0]]; NX += [docs[int(i)][2][int(k) + 1] for i, k in d["ix"]]; SC.append(d["sc"])
    for k in KEYS: setattr(o, k, torch.cat(q.pop(k)))
    o.P, o.U, o.nx, o.sc = torch.tensor(P).cuda(), torch.tensor(U).cuda(), torch.tensor(NX).cuda(), torch.cat(SC).cuda(); o.N = len(P); c = torch.bincount(o.P, minlength=2).float(); o.w = (1 / c[o.P] / 2) * o.N; return o


F, C = data("fit", a.n), data("cal", 128); H = LM.shape[1]; hold = F.U % 8 == 0; F.wf = F.w * ~hold; F.wf *= F.N / F.wf.sum(); HS = [q for q in hold.nonzero()[:, 0].split(4096)][:12]      # maps: 7/8 of the fit documents, gains: the other 1/8
print(a.model, "fit tokens", F.N, torch.bincount(F.P).tolist(), "cal", C.N, f"{time.time() - t0:.0f}s", flush=True)
ch = lambda N, b=4096: [slice(i, min(N, i + b)) for i in range(0, N, b)]  # noqa


def feat(o, k, s, mid=None):
    g = lambda n: getattr(o, n)[s].float()  # noqa
    XY = lambda: (torch.stack([g("h1"), g("p2"), g("p3")]), torch.stack([g("h2"), g("y3"), g("y4")]))  # noqa
    return {"nb": lambda: neigh(*XY(), (mid[s].float() if mid is not None else g("y3")) - g("p3"), NBMU), "nb2": lambda: neigh(*XY(), g("h2") - g("p2"), NBMU), "d": lambda: (mid[s].float() if mid is not None else g("y3")) - g("p3"), "dr": lambda: g("y3") - g("p3"), "e1": lambda: g("h2") - g("p2"), "u": lambda: g("y4") - g("p3"), "u1": lambda: g("y3") - g("p2"), "x": lambda: g("p3"), "y": lambda: g("y4"), "v": lambda: g("h1") - g("x0"), "b": lambda: g("h1"), "a": lambda: g("a3"), "ml": lambda: g("m3"), "pm3": lambda: g("pm3"), "pm4": lambda: g("pm4"), "y3": lambda: g("y3"), "h2": lambda: g("h2"), "p2": lambda: g("p2"), "a2": lambda: g("a2"), "m2": lambda: g("m2"), "e1o": lambda: orth(g("h2") - g("p2"), g("y3") - g("p2")), "p3p2": lambda: g("p3") - g("p2"), "h": lambda: g("z4") - g("y4")}[k]()


def rt(z, y): return V.retract(z, y)
def orth(d, u): return d - (d * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u  # noqa


def nll(o, zf, kl=False):
    """zf(slice) -> hidden; -> per token NLL (and KL to Full)"""
    r, k = [], []
    for s in ch(o.N):
        lp = torch.log_softmax(zf(s) @ LM.T, -1); r.append(-lp.gather(-1, o.nx[s][:, None])[:, 0])
        if kl: q = torch.log_softmax(o.hs4[s].float() @ LM.T, -1); k.append((q.exp() * (q - lp)).sum(-1))
    return (torch.cat(r), torch.cat(k)) if kl else torch.cat(r)


def grad(o, zf, s, mode):
    lp = torch.softmax(zf(s) @ LM.T, -1)
    if mode == "nll": lp.scatter_add_(-1, o.nx[s][:, None], -torch.ones_like(lp[:, :1]))
    else: lp -= torch.softmax(o.hs4[s].float() @ LM.T, -1)
    return lp @ LM


rng = np.random.default_rng(0); IX = {}


def doc(o, v, p):
    m = o.P == p; u, ix = torch.unique(o.U[m], return_inverse=True); n = torch.zeros(len(u), device="cuda", dtype=torch.float64).index_add_(0, ix, v[m].double()); c = torch.zeros_like(n).index_add_(0, ix, torch.ones_like(v[m]).double()); return n.cpu().numpy(), c.cpu().numpy()


def ci(o, dv):
    r = []
    for p in (0, 1):
        n, c = doc(o, dv, p); k = len(n); IX.setdefault(k, rng.integers(0, k, (4000, k))); b = n[IX[k]].sum(1) / c[IX[k]].sum(1); r.append([round(float(x), 5) for x in (n.sum() / c.sum(), *np.percentile(b, [2.5, 97.5]))])
    return r


base = nll(C, lambda s: C.z4[s].float()); print("trace check |NLL(z4) - logged|", float((base - C.sc[:, 0]).abs().mean())); print("NLL N", [round(float(base[C.P == p].mean()), 4) for p in (0, 1)], "Full", [round(float(C.sc[C.P == p, 1].mean()), 4) for p in (0, 1)])


def klv(o, zf): return torch.cat([(lambda q, lp: (q.exp() * (q - lp)).sum(-1))(torch.log_softmax(o.hs4[s].float() @ LM.T, -1), torch.log_softmax(zf(s) @ LM.T, -1)) for s in ch(o.N)])  # noqa


KB = []


def show(sec, name, zf, extra=None):
    v = nll(C, zf); r = ci(C, v - base); KB or KB.append(klv(C, lambda s: C.z4[s].float())); kd = klv(C, zf) - KB[0]; extra = dict(extra or {}, dkl=[round(float(kd[C.P == p].mean()), 5) for p in (0, 1)], kl0=[round(float(KB[0][C.P == p].mean()), 4) for p in (0, 1)]); st = lambda q: f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ' '}"  # noqa
    rep.setdefault(sec, {})[name] = dict(dnll=r, **(extra or {})); print(f"{sec:5s} {name:46s} {st(r[0])} {st(r[1])}", extra or "", flush=True); return v


class Fit:
    """moments of (features, target) on fit; ridge; rank cut by output energy.  target(s) -> [n,H]"""
    def __init__(s, fe, mid=None):
        s.fe, s.midF, s.midC = fe, *(mid or (None, None)); n = len(fe) * H; s.m = sum((F.wf[c, None] * s.phi(F, c, 0)).double().sum(0) for c in ch(F.N)).float() / F.N; XX = torch.zeros(n, n, dtype=torch.float64, device="cuda")
        for c in ch(F.N, 16384): x = s.phi(F, c) * F.wf[c, None].sqrt(); XX += (x.T @ x).double()
        s.XX = XX / F.N; s.sc = torch.stack([s.XX.diagonal()[i * H:(i + 1) * H].mean() for i in range(len(fe))]).clamp_min(1e-30).rsqrt().repeat_interleave(H); s.L = {}

    def phi(s, o, c, m=None): x = torch.cat([feat(o, k, c, s.midF if o is F else s.midC) for k in s.fe], -1); return x if m == 0 else x - s.m  # noqa

    def xt(s, tg):
        """tg(slice) -> list of targets"""
        XT = None
        for c in ch(F.N):
            T = tg(c); x = s.phi(F, c) * F.wf[c, None]
            if XT is None: XT, mu = [torch.zeros(len(s.m), H, dtype=torch.float64, device="cuda") for _ in T], [torch.zeros(H, dtype=torch.float64, device="cuda") for _ in T]
            for q, t in enumerate(T): XT[q] += (x.T @ t).double(); mu[q] += (F.wf[c, None] * t).double().sum(0)
        return [(X / F.N, m / F.N) for X, m in zip(XT, mu)]

    def solve(s, XT, lam):
        if lam not in s.L: A = s.XX * s.sc[:, None] * s.sc[None]; A.diagonal().add_(lam); s.L = {lam: torch.linalg.cholesky(A)}
        return s.sc[:, None] * torch.cholesky_solve(s.sc[:, None] * XT, s.L[lam])

    def cut(s, M, r):
        """M [F,H] -> V [F,r], U [H,r]"""
        if r is None: return M.float(), None
        Q = torch.linalg.eigh(M.T @ s.XX @ M)[1][:, -r:].flip(1); return (M @ Q).float(), Q.float()

    def map(s, XTm, lam, r, mean=True):
        XT, mu = XTm; V_, U = s.cut(s.solve(XT, lam), r); return dict(feats=s.fe, m=s.m.view(-1, H), V=V_, U=U if U is not None else torch.eye(H, device="cuda"), mu=mu.float() if mean else torch.zeros(H, device="cuda"))


def ev(f, w, o, c): return low(w, [feat(o, k, c, f.midF if o is F else f.midC) for k in f.fe])


def line(zb, dz, G=(0, .125, .25, .5, .75, 1., 1.5, 2.), neg=True, o=None, mult=1.):
    """gain on a fixed fit subset (never cal): minimise the larger of the two panel changes"""
    o = F; ss = HS; tot = {}
    for g in ([-.25, -.125] if neg else []) + list(G):
        v = torch.cat([-torch.log_softmax(rt(zb(o, s) + g * mult * dz(o, s), o.y4[s].float()) @ LM.T, -1).gather(-1, o.nx[s][:, None])[:, 0] for s in ss]); P = torch.cat([o.P[s] for s in ss]); tot[g] = [float(v[P == p].mean()) for p in (0, 1)]
    r = {g: [x - y for x, y in zip(tot[g], tot[0])] for g in tot}; return min(r, key=lambda g: sum(r[g])), {g: [round(x, 4) for x in q] for g, q in r.items()}


mf = lambda o, k: getattr(o, k)  # noqa
y4 = lambda o, s: o.y4[s].float()  # noqa
z4 = lambda o, s: o.z4[s].float()  # noqa
y4b = y4 if a.model == "ouro14t" else (lambda o, s: z4(o, s) - BETA * orth(o.y3[s].float() - o.p3[s].float(), y4(o, s) - o.p3[s].float()))  # noqa   2.6B: y4 + the calibrated term of N
ORT = lambda o, s, m: orth(m[s].float() - o.p3[s].float(), o.y4[s].float() - o.p3[s].float())  # noqa
save = {}
if "path" in parts:      # S1: is the corrected middle state worth handing over?
    f2 = Fit(["e1", "u1"]); XT2 = f2.xt(lambda s: [F.hs3[s].float() - F.y3[s].float()]); C2 = {}
    for r in (64, 256, None):
        w = f2.map(XT2[0], 1e-2, r); C2[r] = w; t = torch.cat([C.hs3[s].float() - C.y3[s].float() for s in ch(C.N)]); q = torch.cat([ev(f2, w, C, s) for s in ch(C.N)]); rep.setdefault("c2", {})[str(r)] = [dict(r2=round(float(1 - (q[C.P == p] - t[C.P == p]).pow(2).sum() / t[C.P == p].pow(2).sum()), 4), cos=round(float(torch.nn.functional.cosine_similarity(q[C.P == p], t[C.P == p]).mean()), 3)) for p in (0, 1)]; print("C2 rank", r, rep["c2"][str(r)])
    best = C2[256]; mk = lambda o, g: torch.cat([rt(o.y3[s].float() + g * ev(f2, best, o, s), o.y3[s].float()).half() for s in ch(o.N)])  # noqa
    mids = {"raw y3": (F.y3, C.y3), "C2 g=.5": (mk(F, .5), mk(C, .5)), "C2 g=1": (mk(F, 1.), mk(C, 1.)), "exact F2(h2)": (F.hs3, C.hs3)}
    show("path", "no H (y4)", lambda s: y4(C, s)); show("path", "exact last output (h*4)", lambda s: C.hs4[s].float())
    for n, (mF, mC) in mids.items():
        md_ = torch.cat([(mC[s].float() - C.hs3[s].float()).norm(dim=-1) / C.hs3[s].float().norm(dim=-1) for s in ch(C.N)]); ex = dict(mid_err=[round(float(md_[C.P == p].mean()), 4) for p in (0, 1)])
        show("path", f"{n} -> same orthogonal C3 ({BETA})", lambda s: rt(y4b(C, s) + BETA * ORT(C, s, mC), y4(C, s)), ex)
        g, _ = line(y4b, lambda o, s: ORT(o, s, mF if o is F else mC)); show("path", f"{n} -> orthogonal C3, own gain", lambda s: rt(y4b(C, s) + g * ORT(C, s, mC), y4(C, s)), dict(gain=g))
    fixed = Fit(["d"]); X = fixed.xt(lambda s: [F.hs4[s].float() - y4(F, s)]); w0 = fixed.map(X[0], 1e-1, 256)      # one linear C3 fitted with the raw middle state, then only its input is exchanged
    g0, _ = line(y4, lambda o, s: ev(fixed, w0, o, s))
    for n, (mF, mC) in mids.items():
        fixed.midF, fixed.midC = mF, mC; show("path", f"{n} -> same linear C3 (fit on raw)", lambda s: rt(y4(C, s) + g0 * ev(fixed, w0, C, s), y4(C, s)), dict(gain=g0)); fr = Fit(["d"], (mF, mC)); w = fr.map(fr.xt(lambda s: [F.hs4[s].float() - y4(F, s)])[0], 1e-1, 256); g, _ = line(y4, lambda o, s: ev(fr, w, o, s)); show("path", f"{n} -> linear C3 refitted on it", lambda s: rt(y4(C, s) + g * ev(fr, w, C, s), y4(C, s)), dict(gain=g))
    del mids, fr, fixed; torch.cuda.empty_cache()
SETS = {"a: d": ["d"], "b: d,e1,u": ["d", "e1", "u"], "b+: +x,y": ["d", "e1", "u", "x", "y"], "c: +attn,mlp,b,v": ["d", "e1", "u", "x", "y", "a", "ml", "b", "v"], "d: +past token": ["d", "e1", "u", "x", "y", "a", "ml", "b", "v", "pm3", "pm4"], "no call info: b,v,past": ["b", "v", "x", "pm3", "pm4"]}
if "obj" in parts or "info" in parts:      # S3 + S5: same features and rank, objective exchanged; added on top of N (residual) 
    FI = torch.zeros(H, H, dtype=torch.float64, device="cuda"); nF = 0      # mean Fisher of the readout at z4 (fit): the output half of a Kronecker-factored Newton step
    for s in ch(F.N)[::6]: g_ = torch.softmax(z4(F, s) @ LM.T, -1); k = torch.multinomial(g_, 1)[:, 0]; g_ = (g_ @ LM) - LM[k]; g_ = g_ * F.w[s, None].sqrt(); FI += (g_.T @ g_).double(); nF += len(g_)
    FI /= nF; tr = float(FI.diagonal().mean())
    for sn, fe in SETS.items():
        if "info" not in parts and sn != "b: d,e1,u": continue
        f = Fit(fe); X = f.xt(lambda s: [F.hs4[s].float() - z4(F, s), -grad(F, lambda q: z4(F, q), s, "kl"), -grad(F, lambda q: z4(F, q), s, "nll")]); full = sn in ("b: d,e1,u", "d: +past token")
        for on, i in (("L2 E", 0), ("KL grad", 1), ("NLL grad", 2)):
            for lam in ((1e-1, 1., 10.) if full else (1.,)):
                for r in ((16, 64, 256) if full and lam == 1. else (64,)):
                    for nw in ((0, .1) if i else (0,)):      # nw: damping of the output metric (0 = plain gradient)
                        XT, mu = X[i]
                        if nw: Fi = torch.linalg.inv(FI + nw * tr * torch.eye(H, device="cuda", dtype=torch.float64)); XT, mu = XT @ Fi, mu @ Fi
                        w = f.map((XT, mu), lam, r); s1 = ch(F.N)[0]; mult = 1. if i == 0 else float((.05 * z4(F, s1).norm(dim=-1).mean()) / ev(f, w, F, s1).norm(dim=-1).mean()); g, tb = line(z4, lambda o, s: ev(f, w, o, s), mult=mult, neg=False, G=(0, .03, .0625, .125, .25, .5, 1., 2., 4.)); nm = f"{sn} | {on}{' newton' if nw else ''} r{r} lam{lam}"; show("obj", nm, lambda s: rt(z4(C, s) + g * mult * ev(f, w, C, s), z4(C, s)), dict(gain=g, fit=tb[g]))
        del f, X; torch.cuda.empty_cache()
if "c2" in parts:      # what predicts T2 = F_2(h2) - F_2(p2) from what the call has already shown, and what the estimate is worth after the last corrector
    T2 = lambda o, s: o.hs3[s].float() - o.y3[s].float()  # noqa
    e2 = lambda o, s: o.h2[s].float() - o.p2[s].float()  # noqa
    u2 = lambda o, s: o.y3[s].float() - o.p2[s].float()  # noqa
    al = lambda o, fn: torch.cat([fn(o, s) for s in ch(o.N)])  # noqa
    TC = al(C, T2)

    def score(name, est, ex=None):
        """est(o, s) -> estimate of T2; gains of the middle step and of the last corrector chosen on fit"""
        q = al(C, est); m = lambda p: C.P == p  # noqa
        r2 = [round(float(1 - (q[m(p)] - TC[m(p)]).pow(2).sum() / TC[m(p)].pow(2).sum()), 4) for p in (0, 1)]; co = [round(float(torch.nn.functional.cosine_similarity(q[m(p)], TC[m(p)]).mean()), 3) for p in (0, 1)]; best = (1e9, 0, 0); ss = HS
        for g in (.5, 1.):
            for be in (BETA, 1.5 * BETA, 2 * BETA):
                v = 0.
                for s in ss: z = rt(F.y3[s].float() + g * est(F, s), F.y3[s].float()); y = y4(F, s); f_ = rt(y4b(F, s) + be * orth(z - F.p3[s].float(), y - F.p3[s].float()), y); v += float((-torch.log_softmax(f_ @ LM.T, -1).gather(-1, F.nx[s][:, None])[:, 0] * F.w[s]).sum())
                best = min(best, (v, g, be))
        _, g, be = best; show("c2", name, lambda s: rt(y4b(C, s) + be * orth(rt(C.y3[s].float() + g * est(C, s), C.y3[s].float()) - C.p3[s].float(), y4(C, s) - C.p3[s].float()), y4(C, s)), dict(r2=r2, cos=co, mid=g, last=be, **(ex or {})))
    score("exact T2", T2); score("nothing", lambda o, s: 0 * T2(o, s))
    # geometry: least squares coefficients of the parallel and orthogonal parts
    M_ = torch.zeros(2, 2, dtype=torch.float64, device="cuda"); v_ = torch.zeros(2, dtype=torch.float64, device="cuda"); par = lambda o, s: e2(o, s) - orth(e2(o, s), u2(o, s)); oo = lambda o, s: orth(e2(o, s), u2(o, s))  # noqa
    for s in ch(F.N): A_ = torch.stack([par(F, s), oo(F, s)]); w_ = F.w[s, None]; M_ += torch.einsum("inh,jnh->ij", A_ * w_, A_).double(); v_ += torch.einsum("inh,nh->i", A_ * w_, T2(F, s)).double()
    cg = torch.linalg.solve(M_, v_).float(); score("parallel + orthogonal scalars", lambda o, s: cg[0] * par(o, s) + cg[1] * oo(o, s), dict(coef=[round(float(x), 3) for x in cg])); geo = lambda o, s: cg[1] * oo(o, s)  # noqa
    for nm, fe in {"e2": ["e1"], "e2,u": ["e1", "u1"], "e2,u,x": ["e1", "u1", "p2"], "e2,u,x,attn,mlp": ["e1", "u1", "p2", "a2", "m2"], "+ last lane y4-p3,p3-p2,y3-p3": ["e1", "u1", "p2", "a2", "m2", "u", "p3p2"], "+ past token": ["e1", "u1", "p2", "a2", "m2", "u", "p3p2", "pm3", "pm4"], "no e2": ["u1", "p2", "a2", "m2"]}.items():
        f = Fit(fe); X = f.xt(lambda s: [T2(F, s), T2(F, s) - geo(F, s)])
        for lam in ((.03, .3, 3.) if nm in ("e2", "e2,u,x,attn,mlp") else (.3,)):
            for r in ((64, 256, None) if nm == "e2,u,x,attn,mlp" and lam == .3 else (256,)): w = f.map(X[0], lam, r); score(f"ridge {nm} r{r} lam{lam}", lambda o, s: ev(f, w, o, s))
        w = f.map(X[1], .3, 256); score(f"orthogonal + ridge residual {nm}", lambda o, s: geo(o, s) + ev(f, w, o, s)); del f, X; torch.cuda.empty_cache()


def z3of(o, s, est, g=1.): y3 = o.y3[s].float(); return rt(y3 + g * est(o, s), y3)  # noqa
def lastO(o, s, z3, be): y, p3 = y4(o, s), o.p3[s].float(); return rt(y4b(o, s) + be * orth(z3 - p3, y - p3), y)  # noqa


class C2map:
    """T2_hat = c orth(e2, u2) + M phi  (+ experts: M_m phi_e weighted by a softmax gate on p2); fitted with the token weights F.wf"""
    def __init__(s, fe, lam=.3, r=None, K=0, geo=True, lamK=3.):
        T2 = lambda o, q: o.hs3[q].float() - o.y3[q].float(); s.K = K; e2 = lambda o, q: o.h2[q].float() - o.p2[q].float(); u2 = lambda o, q: o.y3[q].float() - o.p2[q].float(); s.oo = lambda o, q: orth(e2(o, q), u2(o, q)); s.c = 0.  # noqa
        if geo: a_ = sum((F.wf[q, None] * s.oo(F, q) * T2(F, q)).sum().double() for q in ch(F.N)); b_ = sum((F.wf[q, None] * s.oo(F, q).pow(2)).sum().double() for q in ch(F.N)); s.c = float(a_ / b_)
        s.f = Fit(fe); s.w = s.f.map(s.f.xt(lambda q: [T2(F, q) - s.c * s.oo(F, q)])[0], lam, r); s.f.XX = None; s.f.L = {}
        if K:      # experts: k-means on unit p2, ridge of the remaining error on e2 inside every cluster (own covariance, strong shrinkage)
            un = lambda q, o: torch.nn.functional.normalize(o.p2[q].float() - s.mp, dim=-1); s.mp = F.p2[::7].float().mean(0); ix = torch.randperm(F.N, device="cuda", generator=torch.Generator("cuda").manual_seed(0))[:60000]; X_ = un(ix, F); s.ce = X_[:K].clone()  # noqa
            for _ in range(15): l_ = (X_ @ s.ce.T).argmax(-1); s.ce = torch.nn.functional.normalize(torch.stack([X_[l_ == k].mean(0) if (l_ == k).any() else s.ce[k] for k in range(K)]), dim=-1)
            s.un = un; A = torch.zeros(K, H, H, dtype=torch.float64, device="cuda"); B_ = torch.zeros(K, H, H, dtype=torch.float64, device="cuda")
            for q in ch(F.N, 16384):
                l_ = (un(q, F) @ s.ce.T).argmax(-1); x = e2(F, q); t = T2(F, q) - s.base(F, q); w = F.wf[q, None]
                for k in l_.unique().tolist(): m = l_ == k; A[k] += ((x[m] * w[m]).T @ x[m]).double(); B_[k] += ((x[m] * w[m]).T @ t[m]).double()
            tr = A.sum(0).diagonal().mean() / K; s.Mk = torch.stack([torch.linalg.solve(A[k] + lamK * tr * torch.eye(H, device="cuda", dtype=torch.float64), B_[k]).float() for k in range(K)])
        s.e2 = e2

    def base(s, o, q): return s.c * s.oo(o, q) + ev(s.f, s.w, o, q)

    def __call__(s, o, q):
        z = s.base(o, q)
        if s.K: l_ = (s.un(q, o) @ s.ce.T).argmax(-1); z = z + torch.einsum("nh,nhk->nk", s.e2(o, q), s.Mk[l_]) if len(l_) <= 512 else z + torch.cat([(s.e2(o, q)[i:i + 512, None] @ s.Mk[l_[i:i + 512]])[:, 0] for i in range(0, len(l_), 512)])
        return z


FE2 = ["e1", "u1", "p2", "a2", "m2", "u", "p3p2"] + ([a.fe2] if a.fe2 else [])
if "c2b" in parts:      # state dependent C2 and more data-efficient variants
    r2c = lambda est: (lambda q, t: [round(float(1 - (q[C.P == p] - t[C.P == p]).pow(2).sum() / t[C.P == p].pow(2).sum()), 4) for p in (0, 1)])(torch.cat([est(C, q) for q in ch(C.N)]), torch.cat([C.hs3[q].float() - C.y3[q].float() for q in ch(C.N)]))  # noqa

    def sc2(name, est):
        best = min((sum(float((-torch.log_softmax(lastO(F, s, z3of(F, s, est, g), be) @ LM.T, -1).gather(-1, F.nx[s][:, None])[:, 0] * F.w[s]).sum()) for s in HS), g, be) for g in (.5, .75, 1.) for be in (BETA, 1.5 * BETA, 2 * BETA)); show("c2b", name, lambda s: lastO(C, s, z3of(C, s, est, best[1]), best[2]), dict(r2=r2c(est), mid=best[1], last=best[2]))
    for nm, kw in {"ridge r None lam .1": dict(lam=.1), "ridge r None lam .3": dict(lam=.3), "ridge r256 lam .1": dict(lam=.1, r=256), "+ past token": dict(lam=.3, fe=FE2 + ["pm3", "pm4", "v"]), "experts 8": dict(lam=.3, K=8), "experts 32": dict(lam=.3, K=32), "experts 32 weak": dict(lam=.3, K=32, lamK=10.), "experts 64": dict(lam=.3, K=64, lamK=5.)}.items():
        kw = dict(kw); m_ = C2map(kw.pop("fe", FE2), **kw); sc2(nm, m_); del m_; torch.cuda.empty_cache()
if "adapt" in parts:      # is a gain a repaired fold error or an adaptation to the document domain?  The same procedure on the FULL model's last state and on N, same features (the state itself)
    ZB = {"N": z4, "Full": lambda o, s: o.hs4[s].float()}
    for bn, zb in ZB.items():
        b0 = nll(C, lambda s: zb(C, s)); f = Fit(["y"]); f.phi = lambda o, c, m=None, zb=zb: zb(o, c) if m == 0 else zb(o, c) - f.m; f.m = sum((F.wf[c, None] * zb(F, c)).double().sum(0) for c in ch(F.N)).float() / F.N; XX = torch.zeros(H, H, dtype=torch.float64, device="cuda")
        for c in ch(F.N, 16384): x = f.phi(F, c) * F.wf[c, None].sqrt(); XX += (x.T @ x).double()
        f.XX = XX / F.N; f.sc = f.XX.diagonal().mean().rsqrt().repeat(H); f.L = {}
        for on in ("nll", "kl") if bn == "N" else ("nll",):
            X = f.xt(lambda s: [-grad(F, lambda q: zb(F, q), s, on)])[0]
            for nm, w in (("constant bias only", dict(f.map(X, 1., 16), V=torch.zeros(H, 16, device="cuda"))), ("linear map r64", f.map(X, 1., 64))):
                D_ = lambda o, s: (f.phi(o, s) @ w["V"]) @ w["U"].T + w["mu"]; mu_ = float(.02 * zb(F, HS[0]).norm(dim=-1).mean() / D_(F, HS[0]).norm(dim=-1).mean()); g, _ = line(zb, D_, mult=mu_, neg=False, G=(0, .125, .25, .5, 1., 2., 4., 8.)); v = nll(C, lambda s: rt(zb(C, s) + g * mu_ * D_(C, s), zb(C, s))) - b0; rep.setdefault("adapt", {})[f"{bn} {on} {nm}"] = dict(dnll=ci(C, v), gain=g); print("adapt", bn, on, nm, ci(C, v), "gain", g, flush=True)
REN = {"u": "u2", "a": "a3", "ml": "m3", "x": "p3", "y": "y4"}      # names of the executor (independent of the lane that asks)
def exmap(w, k=1., **e): return {**{n: (v.cpu() if torch.is_tensor(v) else v) for n, v in w.items()}, "feats": [REN.get(f, f) for f in w["feats"]], "U": (w["U"] * k).cpu(), "mu": (w["mu"] * k).cpu(), **e}  # noqa
def store(key, lane, m): os.makedirs(f"{RAW}/lf_v14/coef/{a.model}", exist_ok=True); torch.save({"N": {lane: m}}, f"{RAW}/lf_v14/coef/{a.model}/{key}.pt"); print("saved", key, flush=True)  # noqa


def oofz3(kw=dict(lam=.3), sfx=a.fe2):      # out-of-fold z3 for fit, z3 of the stored C2 for cal; cached per (model, tag, n)
    fn = f"{RAW}/lf_v14/tmp/{a.model}_{a.tag}_{a.n}_z3{sfx}.pt"
    if os.path.exists(fn): q = torch.load(fn, map_location="cuda"); assert len(q[0]) == F.N; return q
    half = F.U % 2 == 0; w0_ = F.wf.clone(); zo = torch.empty_like(F.y3); idx = torch.arange(F.N, device="cuda")
    for keep in (half, ~half):
        F.wf = w0_ * keep; F.wf *= F.N / F.wf.sum(); m_ = C2map(FE2, **kw)
        for s in idx[~keep].split(4096): zo[s] = z3of(F, s, m_).half()
    F.wf = w0_; m_ = C2map(FE2, **kw); store(f"C2{sfx}{a.save}", "1.1", exmap(m_.w, geo=m_.c)); nm_ = f"{RAW}/lf_v14/coef/{a.model}/C2{sfx}{a.save}.pt"; os.replace(nm_, f"{RAW}/lf_v14/coef/{a.model}/C2_{a.tag}{a.n}{sfx}.pt") if a.tag != "N" else None      # one name per (history, documents)
    zc = torch.cat([z3of(C, s, m_).half() for s in ch(C.N)]); os.makedirs(os.path.dirname(fn), exist_ok=True); torch.save((zo, zc), fn + f".{os.getpid()}"); os.replace(fn + f".{os.getpid()}", fn); q = lambda e: 1 - float(((C.hs3.float() - e).pow(2).sum(-1) * C.w).sum() / ((C.hs3.float() - C.y3.float()).pow(2).sum(-1) * C.w).sum()); print("C2 R2 on cal", round(q(zc.float()), 4)); return zo, zc


def scalL(o, s, z3):      # observable scalars of the last lane, the same list in the executor (lf_v14_rig.scal_last)
    g = lambda n_: getattr(o, n_)[s].float(); y, p3 = g("y4"), g("p3"); q = BETA * orth(z3 - p3, y - p3); e2_, u2_ = g("h2") - g("p2"), g("y3") - g("p2"); n1 = lambda t: t.norm(dim=-1).clamp_min(1e-9); cs = lambda a_, b_: torch.nn.functional.cosine_similarity(a_, b_, dim=-1)  # noqa
    return torch.cat([scalars(z3 - p3, y - p3, p3, y, g("h2") - g("p2"), g("h1") - g("x0"), g("h1"), g("a3"), q, 0 * q)[:, :15], torch.stack([(n1(z3 - g("y3")) / n1(g("y3"))).log(), (n1(e2_) / n1(g("h2"))).log(), cs(e2_, u2_), cs(z3 - g("y3"), e2_), (n1(u2_) / n1(g("p2"))).log(), cs(z3 - p3, g("y3") - p3)], -1)], -1).float()


if "klf" in parts:      # z4 = y4 + b(s) BETA orth(z3 - p3) + M phi, b = B [1, s~, cos(O s~ + o)]; all linear parameters, preconditioned descent on KL(Full || .) with early stopping on the held-out 1/8 of the fit documents (labels are not used)
    # loss tl2: least squares response to the exact middle state
    zo, zc = oofz3(); zo = F.hs3 if a.loss == "tl2" else zo; zo, zc = (F.y3, C.y3) if a.direct else (zo, zc); MID = {id(F): zo, id(C): zc}; fe = a.feats.split("+"); S0 = [scalL(o, s, MID[id(o)][s].float()) for o in (F,) for s in ch(F.N)]; SF = torch.cat(S0); SCc = torch.cat([scalL(C, s, zc[s].float()) for s in ch(C.N)]); sm, ss = SF.mean(0), SF.std(0).clamp_min(1e-6); gen = torch.Generator("cuda").manual_seed(0); nR = a.rf; Om = torch.randn(SF.shape[1], nR, device="cuda", generator=gen) * .25; ph_ = torch.rand(nR, device="cuda", generator=gen) * 6.283
    def bas(x): t = ((x - sm) / ss).clamp(-3, 3); return torch.cat([torch.ones_like(t[:, :1]), t] + ([torch.cos(t @ Om + ph_)] if nR else []), -1)  # noqa
    BF, BC = bas(SF), bas(SCc); BB = {id(F): BF, id(C): BC}; yb_ = y4 if a.repl else y4b; use_b, use_m = "b" in a.terms, "m" in a.terms; Q = lambda o, s: orth(MID[id(o)][s].float() - o.p3[s].float(), y4(o, s) - o.p3[s].float()) * BETA  # noqa
    b_ = torch.zeros(BF.shape[1], device="cuda"); b_[0] = 1.; f = Fit(fe, (zo, zc)) if use_m else None; M_ = torch.zeros(len(fe) * H, H, device="cuda") if use_m else None; mu_ = torch.zeros(H, device="cuda"); lam = float(a.lam)
    if use_m: A_ = f.XX * f.sc[:, None] * f.sc[None]; A_.diagonal().add_(lam); f.XX = None; Lc = torch.linalg.cholesky(A_).float(); del A_; torch.cuda.empty_cache()
    WB = (BF * F.wf[:, None]).T @ BF / F.N; WB.diagonal().add_(.03 * WB.diagonal().mean()); nb = torch.cat([Q(F, s).pow(2).sum(-1) for s in ch(F.N)]); WB = ((BF * (F.wf * nb)[:, None]).T @ BF / F.N).double(); WB.diagonal().add_(.03 * WB.diagonal().mean())

    def pred(o, s, b, M, mu):
        z = yb_(o, s) + (BB[id(o)][s] @ b)[:, None] * Q(o, s)
        if M is not None: z = z + f.phi(o, s) @ M + mu
        return rt(z, y4(o, s))
    EX = float(a.loss[2:] or 0) if a.loss[:2] == "ex" else None      # ex<lambda>: max(0, l - l_full) + lambda KL(full || .)

    def ev2(o, S, *P):  # noqa   (objective that is minimised and early-stopped, the other of KL / NLL); equal weight of the panels
        k = n = w = l2 = x = 0.
        for s in S: zr = pred(o, s, *P); lp = torch.log_softmax(zr @ LM.T, -1); q = torch.log_softmax(o.hs4[s].float() @ LM.T, -1); w_ = o.w[s]; k += float(((q.exp() * (q - lp)).sum(-1) * w_).sum()); g = lambda t: -t.gather(-1, o.nx[s][:, None])[:, 0]; n += float((g(lp) * w_).sum()); x += float(((g(lp) - g(q)).clamp_min(0) * w_).sum()); w += float(w_.sum()); l2 += float(((zr - o.hs4[s].float()).pow(2).sum(-1) * w_).sum())  # noqa
        return (k / w, n / w) if a.loss == "kl" else (n / w, k / w) if a.loss == "nll" else (l2 / w, k / w) if EX is None else ((x + EX * k) / w, n / w)

    def gradL(s, z):
        if a.loss[-2:] == "l2": return z - F.hs4[s].float()
        lp = torch.softmax(z @ LM.T, -1); nx = F.nx[s][:, None]
        if a.loss == "kl": lp -= torch.softmax(F.hs4[s].float() @ LM.T, -1); return lp @ LM
        if a.loss == "nll": lp.scatter_add_(-1, nx, torch.full((len(lp), 1), -1., device="cuda")); return lp @ LM
        q = torch.softmax(F.hs4[s].float() @ LM.T, -1); on = (lp.gather(-1, nx) < q.gather(-1, nx)).float(); G = (on + EX) * lp - EX * q; G.scatter_add_(-1, nx, -on); return G @ LM      # tokens that are already better than Full only feel the KL part
    if a.xfull:      # repaired fold error or adaptation to the text?  what objective X adds over the KL fit, put on the folded state and on the state of Full (same tokens, nothing refitted)
        def got(k):
            w = torch.load(f"{RAW}/lf_v14/coef/{a.model}/{k}.pt", map_location="cuda"); assert torch.allclose(w["sm"], sm, atol=1e-3, rtol=1e-3) and torch.allclose(w["map"]["m"].flatten(), f.m.flatten().float(), atol=1e-2, rtol=1e-2), k; return [w["b"], w["map"]["V"], w["map"]["mu"]]
        P0 = got(a.xfull.split("+")[0]); full = lambda s: C.hs4[s].float(); n0, nf = nll(C, lambda s: pred(C, s, *P0)), nll(C, full); ny = nll(C, lambda s: yb_(C, s))
        for k in a.xfull.split("+")[1:]:
            P1 = got(k); d_ = lambda s: pred(C, s, *P1) - pred(C, s, *P0); x, y = nll(C, lambda s: pred(C, s, *P1)) - n0, nll(C, lambda s: rt(full(s) + d_(s), full(s))) - nf  # noqa
            rep.setdefault("xfull", {})[k] = dict(fold=ci(C, x), full=ci(C, y), fold_minus_full=ci(C, x - y)); print("xfull", k, rep["xfull"][k], flush=True)
        os.makedirs("analysis/lf_v14/ouro", exist_ok=True); json.dump(rep, open(f"analysis/lf_v14/ouro/{a.model}{a.out}.json", "w"), indent=0); print("ALLDONE", round(time.time() - t0)); raise SystemExit
    P = [b_, M_, mu_]; hist = []; best = (1e9,); eta, V_ = a.eta, None; tr = (~hold).nonzero()[:, 0]; k0 = ev2(F, HS, *P); print("start hold KL, NLL", k0, flush=True)
    for it in range(a.iters):
        gb = torch.zeros_like(b_); gM = torch.zeros_like(M_) if use_m else None; gm = torch.zeros(H, device="cuda"); per = tr[torch.randperm(len(tr), device="cuda", generator=gen)][:len(tr) // a.sub]
        for s in per.split(4096):
            z = pred(F, s, *P); g = gradL(s, z) * F.wf[s, None]; gb += BF[s].T @ (g * Q(F, s)).sum(-1); gm += g.sum(0)
            if use_m: gM += f.phi(F, s).T @ g
        k_ = a.sub / F.N; D = [-torch.linalg.solve(WB, (gb * k_).double()).float() if use_b else 0 * b_, None, -gm * k_ if use_m else 0 * mu_]
        if use_m: D[1] = -f.sc[:, None].float() * torch.cholesky_solve(f.sc[:, None].float() * gM * k_, Lc)
        V_ = D if V_ is None else [None if d is None else a.mom * v + d for v, d in zip(V_, D)]
        if it == 0:      # one step length for the map, relative to the state norm
            s1 = HS[0]; c_ = 1.; (c_ := float(.01 * z4(F, s1).norm(dim=-1).mean() / (f.phi(F, s1) @ D[1]).norm(dim=-1).mean())) if use_m else None; cb = float(.2 / (BF[s1] @ D[0]).abs().mean()) if use_b else 0.; GE = (.03, .06, .125, .25, .5, 1., 2.); l0 = min((ev2(F, HS, P[0] + e * cb * D[0], *P[1:])[0], e) for e in GE) if use_b else (0, 0.); l1 = min((ev2(F, HS, P[0] + l0[1] * cb * D[0], P[1] + e * c_ * D[1], P[2] + e * c_ * D[2])[0], e) for e in GE) if use_m else (0, 0.); cb *= l0[1] * (1 - a.mom); c_ *= l1[1] * a.eta * (1 - a.mom); eta = 1.; print("steps", l0, l1, flush=True)
        P = [P[0] + eta * cb * V_[0], None if not use_m else P[1] + eta * c_ * V_[1], P[2] + eta * c_ * V_[2]]
        if it % 3 == 2 or it == a.iters - 1:
            k1 = ev2(F, HS, *P); hist.append((it, *k1)); print(it, "hold KL %.5f NLL %.5f" % k1, flush=True)
            if k1[0] < best[0]: best = (k1[0], it, [None if x is None else x.clone() for x in P])
            elif it - best[1] > 9: break
    P = best[2]; nm = f"{a.terms} {'+'.join(fe) if use_m else ''} rf{nR} lam{lam}"; ex = dict(it=best[1], loss=a.loss, hold=[round(x, 5) for x in (k0[0], best[0])]); show("klf", nm, lambda s: pred(C, s, *P), ex)
    vC, fC = nll(C, lambda s: pred(C, s, *P)), C.sc[:, 1]; e_ = vC - fC      # what happens to the tokens the folded model already gets better than Full, and to the worst percent
    rep["tokens"] = {p: dict(excess=[float((q[m] - fC[m]).clamp_min(0).mean()) for q in (base, vC)], deficit=[float((fC[m] - q[m]).clamp_min(0).mean()) for q in (base, vC)], on_good=float((vC - base)[m & (base < fC)].mean()), on_bad=float((vC - base)[m & (base >= fC)].mean()), worst1=[float((q - fC)[m].topk(max(1, int(m.sum()) // 100))[0].mean()) for q in (base, vC)]) for p, m in (("nat", C.P == 0), ("sol", C.P == 1))}; print("tokens", json.dumps(rep["tokens"]))
    if use_m:
        XX = torch.zeros(len(f.m), len(f.m), device="cuda", dtype=torch.float32)
        for c in ch(F.N, 16384): x = f.phi(F, c) * F.wf[c, None].sqrt(); XX += x.T @ x
        E_ = torch.linalg.eigh((P[1].T @ XX @ P[1]).double() / F.N)[1].float().flip(1)
        for r in (32, 128, 512): R_ = E_[:, :r]; show("klf", nm + f" rank {r}", lambda s: pred(C, s, P[0], P[1] @ R_ @ R_.T, P[2]))
    GT = None
    if a.gate and use_m:      # state dependent low-rank part: z += [s~ (x) L' phi] G, L = r leading input directions of the fitted map; same loss, same early stopping
        L_ = P[1] @ E_[:, :a.gate]; T_ = lambda o, s: ((torch.cat([SF, SCc])[(s if o is F else slice(F.N + s.start, F.N + s.stop))] - sm) / ss).clamp(-3, 3) if isinstance(s, slice) else ((SF[s] - sm) / ss).clamp(-3, 3); a0 = torch.cat([f.phi(F, s) @ L_ for s in ch(F.N)]).std(0).clamp_min(1e-6); L_ = L_ / a0  # noqa
        def psi(o, s): t, v = T_(o, s), f.phi(o, s) @ L_; return (t[:, :, None] * v[:, None]).flatten(1)  # noqa
        nq = SF.shape[1] * a.gate; XG = torch.zeros(nq, nq, device="cuda", dtype=torch.float64)
        for c in ch(F.N): x = psi(F, c) * F.wf[c, None].sqrt(); XG += (x.T @ x).double()
        XG /= F.N; XG.diagonal().add_(float(a.lam) * XG.diagonal().mean()); LG = torch.linalg.cholesky(XG).float(); G_ = torch.zeros(nq, H, device="cuda"); predg = lambda o, s, G: rt(yb_(o, s) + (BB[id(o)][s] @ P[0])[:, None] * Q(o, s) + f.phi(o, s) @ P[1] + P[2] + psi(o, s) @ G, y4(o, s))  # noqa
        def evg(o, S, G):  # noqa
            k = w = 0.
            for s in S: lp = torch.log_softmax(predg(o, s, G) @ LM.T, -1); q = torch.log_softmax(o.hs4[s].float() @ LM.T, -1); w_ = o.w[s]; k += float(((q.exp() * (q - lp)).sum(-1) * w_).sum()); w += float(w_.sum())
            return k / w
        V_ = 0.; bG = (evg(F, HS, G_), -1, G_.clone()); k0g = bG[0]
        for it in range(a.iters):
            gG = torch.zeros_like(G_); per = tr[torch.randperm(len(tr), device="cuda", generator=gen)][:len(tr) // a.sub]
            for s in per.split(4096): z = predg(F, s, G_); lp = torch.softmax(z @ LM.T, -1); lp -= torch.softmax(F.hs4[s].float() @ LM.T, -1); gG += psi(F, s).T @ ((lp @ LM) * F.wf[s, None])
            D = -torch.cholesky_solve(gG * a.sub / F.N, LG); V_ = a.mom * V_ + D
            if it == 0: c_ = float(.01 * z4(F, HS[0]).norm(dim=-1).mean() / (psi(F, HS[0]) @ D).norm(dim=-1).mean()); l1 = min((evg(F, HS, e * c_ * D), e) for e in GE); c_ *= l1[1] * a.eta * (1 - a.mom); print("gate step", l1, flush=True)
            G_ = G_ + c_ * V_
            if it % 3 == 2:
                k1 = evg(F, HS, G_); print("gate", it, "hold KL %.5f" % k1, flush=True)
                if k1 < bG[0]: bG = (k1, it, G_.clone())
                elif it - bG[1] > 6: break
        GT = dict(L=L_.cpu(), G=bG[2].cpu()); show("klf", nm + f" + gate {a.gate}", lambda s: predg(C, s, bG[2]), dict(it=bG[1], hold=[round(k0g, 5), round(bG[0], 5)]))
    if a.save: torch.save(dict(b=P[0].cpu(), sm=sm.cpu(), ss=ss.cpu(), Om=Om.cpu(), ph=ph_.cpu(), beta=BETA, repl=a.repl, map=None if not use_m else dict(feats=[REN.get(q, q) for q in fe], m=f.m.view(-1, H).cpu(), V=P[1].cpu(), U=None, mu=P[2].cpu()), gate=GT), f"{RAW}/lf_v14/coef/{a.model}/{a.save}.pt"); print("saved", a.save)


if "rec" in parts:      # S4: same directions and inputs; what does knowledge about recovery (size of the output change per unit of a direction, measured on fit documents) add?
    zo, zc = oofz3(); W_ = torch.load(f"{RAW}/lf_v14/coef/{a.model}/{a.map}.pt", map_location="cuda"); MID = {id(F): zo, id(C): zc}; fe = a.feats.split("+"); f = Fit(fe, (zo, zc)); m_ = W_["map"]; XX = f.XX.float(); f.XX = None
    K_ = 64; U_ = torch.linalg.eigh((m_["V"].T @ XX @ m_["V"]).double())[1].float().flip(1)[:, :K_]; V_ = m_["V"] @ U_; phi = lambda o, s: torch.cat([feat(o, k, s, zo if o is F else zc) for k in fe], -1) - m_["m"].flatten(); co = lambda o, s: phi(o, s) @ V_  # noqa
    q_ = lambda o, s: orth(MID[id(o)][s].float() - o.p3[s].float(), y4(o, s) - o.p3[s].float()) * BETA; bas = lambda o, s: (lambda t: torch.cat([torch.ones_like(t[:, :1]), t], -1) @ W_["b"])(((scalL(o, s, MID[id(o)][s].float()) - W_["sm"]) / W_["ss"]).clamp(-3, 3))[:, None]  # noqa
    y0 = y4 if W_.get("repl") else y4b; UL = U_.T @ LM.T; num = torch.zeros(K_, device="cuda"); amp = torch.zeros(K_, device="cuda"); w = 0.      # sensitivity of component r: variance of its logit change under the model's own distribution
    for s in HS: p_ = torch.softmax(y4(F, s) @ LM.T, -1); w_ = F.w[s]; mu_ = p_ @ UL.T; num += ((p_ @ UL.pow(2).T - mu_.pow(2)) * w_[:, None]).sum(0); amp += (co(F, s).pow(2) * w_[:, None]).sum(0); w += float(w_.sum())
    sens, amp = num / w, amp / w; z_ = lambda o, s, gb, g: rt(y0(o, s) + gb * q_(o, s) + (co(o, s) * g) @ U_.T + m_["mu"] * g.mean(), y4(o, s))  # noqa
    kl_h = lambda gb, g: sum(float((klv_(F, s, z_(F, s, gb(F, s), g)) * F.w[s]).sum()) for s in HS) / w; klv_ = lambda o, s, z: (lambda q, lp: (q.exp() * (q - lp)).sum(-1))(torch.log_softmax(o.hs4[s].float() @ LM.T, -1), torch.log_softmax(z @ LM.T, -1))  # noqa
    one = torch.ones(K_, device="cuda"); gen = torch.Generator("cuda").manual_seed(5); rk = lambda v: v / v.mean(); b0 = lambda o, s: float(W_["b"][0]) * torch.ones(1, 1, device="cuda"); cand = {}  # noqa
    pw = lambda v, e: rk(v.clamp_min(1e-12)) ** (-e)  # noqa
    grid = [(g, e) for g in (.5, .75, 1., 1.25, 1.5) for e in (-.5, -.25, 0., .25, .5)]
    cand["fixed gains"] = (b0, [g * one for g in (0., .25, .5, .75, 1., 1.25, 1.5)]); cand["observation"] = (bas, [g * one for g in (0., .25, .5, .75, 1., 1.25, 1.5)]); cand["fixed + recovery"] = (b0, [g * pw(sens, e) for g, e in grid]); cand["observation + recovery"] = (bas, [g * pw(sens, e) for g, e in grid])
    for i in range(3): sh = sens[torch.randperm(K_, device="cuda", generator=gen)]; cand[f"observation + shuffled recovery {i}"] = (bas, [g * pw(sh, e) for g, e in grid])
    for n_, (gb, Gs) in cand.items(): v = [kl_h(gb, g) for g in Gs]; i = int(np.argmin(v)); g = Gs[i]; show("rec", n_, lambda s: z_(C, s, gb(C, s), g), dict(hold=round(v[i], 5), pick=i, span=[round(float(g.min()), 2), round(float(g.max()), 2)]))
    print("sens top", sens[:8].tolist(), "corr(sens, amp)", float(torch.corrcoef(torch.stack([sens.log(), amp.log()]))[0, 1]))


if "save" in parts:      # C2 and the KL map fitted on the states the chain really produces: C2 is cross-fitted (two document folds), C3 / the KL map see only out-of-fold z3
    for sfx, kw in (("", dict(lam=.3)), ("r", dict(lam=.3, r=256))):
        half = F.U % 2 == 0; w0_ = F.wf.clone(); zo = torch.empty_like(F.y3); idx = torch.arange(F.N, device="cuda")
        for keep in (half, ~half):
            F.wf = w0_ * keep; F.wf *= F.N / F.wf.sum(); m_ = C2map(FE2, **kw)
            for s in idx[~keep].split(4096): zo[s] = z3of(F, s, m_).half()
        F.wf = w0_; m_ = C2map(FE2, **kw); store(f"C2{sfx}", "1.1", exmap(m_.w, geo=m_.c)); zc = torch.cat([z3of(C, s, m_).half() for s in ch(C.N)]); MID = {id(F): zo, id(C): zc}
        for be in (1., 1.5, 2.): show("save", f"C2{sfx} beta x{be}", lambda s: lastO(C, s, zc[s].float(), be * BETA))
        for be in (1., 1.5, 2.):
            ZC = lambda o, s: lastO(o, s, MID[id(o)][s].float(), be * BETA)  # noqa
            for fe in (["d", "e1", "u"], ["d", "e1", "u", "x", "y", "a", "ml"]):
                kf = Fit(fe, (zo, zc)); X = kf.xt(lambda s: [-grad(F, lambda q: ZC(F, q), s, "kl"), F.hs4[s].float() - ZC(F, s)]); s1 = HS[0]
                for on, i in (("K", 0), ("E", 1)):
                    w = kf.map(X[i], .3, 128); mu_ = 1. if i else float(.05 * z4(F, s1).norm(dim=-1).mean() / ev(kf, w, F, s1).norm(dim=-1).mean()); g, tb = line(ZC, lambda o, s: ev(kf, w, o, s), mult=mu_, neg=False, G=(0, .03, .0625, .125, .25, .5)); show("save", f"C2{sfx} beta x{be} + {on}{len(fe)}", lambda s: rt(ZC(C, s) + g * mu_ * ev(kf, w, C, s), y4(C, s)), dict(gain=g)); store(f"{on}{len(fe)}{sfx}_{int(be * 100)}", "1.2", exmap(w, max(g, .03) * mu_))
                del kf, X; torch.cuda.empty_cache()
if "pol" in parts:      # S5: amount chosen per token from observables: real loss of every (last gain, KL-map gain) under the same state; maps cross-fitted
    BE = [0., .5, 1., 1.5, 2., 3., 4.]; CN = [0., 1., 2.]; ACT = [(b_, c_) for b_ in BE for c_ in CN]; half = (F.U // 1) % 2 == 0; w0_ = F.wf.clone(); kw = dict(lam=.3)

    def parts_of(m_, kf, kw_, k_): return lambda o, s: (z3of(o, s, m_), k_ * ev(kf, kw_, o, s))  # noqa
    def fitall():  # noqa
        m_ = C2map(FE2, **kw); ZC = lambda o, s: lastO(o, s, z3of(o, s, m_), 1.5 * BETA); kf = Fit(["d", "e1", "u"]); X = kf.xt(lambda s: [-grad(F, lambda q: ZC(F, q), s, "kl")])[0]; w = kf.map(X, .3, 64); kf.XX = None; kf.L = {}; k_ = float(.05 * .0625 * z4(F, HS[0]).norm(dim=-1).mean() / ev(kf, w, F, HS[0]).norm(dim=-1).mean()); return parts_of(m_, kf, w, k_), (m_, kf, w, k_)  # noqa

    def lossall(o, s, pf):
        z3, n = pf(o, s); y, p3, yb = y4(o, s), o.p3[s].float(), y4b(o, s); q = orth(z3 - p3, y - p3); L_ = torch.stack([-torch.log_softmax(rt(yb + b_ * BETA * q + c_ * n, y) @ LM.T, -1).gather(-1, o.nx[s][:, None])[:, 0] for b_, c_ in ACT], -1); g = lambda n_: getattr(o, n_)[s].float()  # noqa
        S_ = scalars(z3 - p3, y - p3, p3, y, g("h2") - g("p2"), g("h1") - g("x0"), g("h1"), g("a3"), BETA * q, n); e2_, u2_ = g("h2") - g("p2"), g("y3") - g("p2"); q_ = lambda t: t.norm(dim=-1).clamp_min(1e-9); cs = lambda a_, b_: torch.nn.functional.cosine_similarity(a_, b_, dim=-1)  # noqa
        lp = torch.log_softmax(rt(yb + 1.5 * BETA * q, y) @ LM.T, -1) if a.conf else None; return L_, torch.cat([S_, torch.stack([(q_(z3 - g("y3")) / q_(g("y3"))).log(), (q_(e2_) / q_(g("h2"))).log(), cs(e2_, u2_), cs(z3 - g("y3"), e2_), (q_(u2_) / q_(g("p2"))).log(), cs(z3 - p3, g("y3") - p3)] + ([lp.max(-1)[0], -(lp.exp() * lp).sum(-1)] if a.conf else []), -1)], -1).float()  # noqa
    LS = SC_ = None; idx = torch.arange(F.N, device="cuda")
    for keep in (half, ~half):
        F.wf = F.w * keep; F.wf *= F.N / F.wf.sum(); pf, _ = fitall()
        for s in idx[~keep].split(4096):
            l_, s_ = lossall(F, s, pf)
            if LS is None: LS, SC_ = torch.zeros(F.N, l_.shape[1], device="cuda"), torch.zeros(F.N, s_.shape[1], device="cuda")
            LS[s], SC_[s] = l_, s_
        del pf; torch.cuda.empty_cache()
    F.wf = F.w.clone(); pf, keepm = fitall(); q = [lossall(C, s, pf) for s in ch(C.N)]; LC, SCc = torch.cat([x[0] for x in q]), torch.cat([x[1] for x in q]); dF, dC = LS - nll(F, lambda s: z4(F, s))[:, None], LC - base[:, None]; wF = F.w / F.N; best = int((dF * wF[:, None]).sum(0).argmin()); mo = lambda d, o: [round(float(d[o.P == p].mean()), 5) for p in (0, 1)]  # noqa
    rep["pol"] = dict(actions=ACT, fit=[mo(dF[:, i], F) for i in range(len(ACT))], cal=[mo(dC[:, i], C) for i in range(len(ACT))], best=best); [print("pol fixed", ACT[i], *rep["pol"]["fit"][i], "|", *rep["pol"]["cal"][i]) for i in range(len(ACT))]
    say = lambda n, v, i=None: (rep["pol"].setdefault("sel", {}).__setitem__(n, dict(dnll=ci(C, v), vs_fixed=ci(C, v - dC[:, best]), freq=None if i is None else [round(x, 3) for x in (torch.bincount(i, minlength=len(ACT)) / len(i)).tolist()])), print(f"pol {n:34s} {[x[0] for x in ci(C, v)]}  vs fixed {ci(C, v - dC[:, best])}", flush=True))  # noqa
    say("fixed best on fit", dC[:, best]); say("oracle per token (optimistic)", dC.min(1)[0]); sm, ss = SC_.mean(0), SC_.std(0).clamp_min(1e-6); st = lambda x: ((x - sm) / ss).clamp(-3, 3); nS = SC_.shape[1]; gen = torch.Generator("cuda").manual_seed(0); Om = torch.randn(nS, 1024, device="cuda", generator=gen) * .25; ph_ = torch.rand(1024, device="cuda", generator=gen) * 6.283; iu = torch.triu_indices(nS, nS)  # noqa
    basis = {"ridge": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x)], -1), "quadratic": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x), (st(x)[:, :, None] * st(x)[:, None])[:, iu[0], iu[1]]], -1), "random features": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x), torch.cos(st(x) @ Om + ph_)], -1)}
    for bn, bf in basis.items():
        A_, Ac = bf(SC_), bf(SCc)

        def solve(m, lamr): q = A_[m] * wF[m, None].sqrt() / wF[m].sum().sqrt(); M_ = (q.T @ q).double(); M_.diagonal()[1:] += lamr; return torch.linalg.solve(M_, (q.T @ (dF[m] * wF[m, None].sqrt() / wF[m].sum().sqrt())).double()).float()
        Pq, cand = {}, []
        for lamr in (1e-2, 1e-1, 1.):
            Pq[lamr] = torch.zeros_like(dF)
            for m in (half, ~half): Pq[lamr][~m] = A_[~m] @ solve(m, lamr)
            for mg in (0., .001, .003, .01): d_ = Pq[lamr] - Pq[lamr][:, best:best + 1]; b_, i_ = d_.min(1); i_ = torch.where(b_ < -mg, i_, best); cand.append((float((dF.gather(1, i_[:, None])[:, 0] * wF).sum()), lamr, mg))
        q = min(cand); G_ = solve(torch.ones_like(half), q[1]); d_ = Ac @ G_; d_ = d_ - d_[:, best:best + 1]; b_, i_ = d_.min(1); i_ = torch.where(b_ < -q[2], i_, best); say(f"{bn} lam {q[1]} margin {q[2]}", dC.gather(1, i_[:, None])[:, 0], i_); j_ = i_[torch.randperm(C.N, device="cuda")]; say(f"{bn}, choices shuffled", dC.gather(1, j_[:, None])[:, 0], j_)
        if a.save: torch.save(dict(kind=bn, sm=sm.cpu(), ss=ss.cpu(), G=G_.cpu(), margin=q[2], best=best, act=ACT, conf=a.conf), f"{RAW}/lf_v14/coef/{a.model}/{a.save}_{bn.split()[0]}.pol")


def sca(o, s, w, f, k):      # the scalars the executor sees; k = gain on the new term
    g = lambda n: getattr(o, n)[s].float(); h = g("z4") - g("y4"); n = k * ev(f, w, o, s) if w is not None else torch.zeros_like(h); return scalars(g("y3") - g("p3"), g("y4") - g("p3"), g("p3"), g("y4"), g("h2") - g("p2"), g("h1") - g("x0"), g("h1"), g("a3"), h, n)  # noqa


if "state" in parts:      # S5: one state, every action's REAL loss; what can be chosen from observables.  Two fold cross-fitting on documents: the map that proposes the direction never saw the document whose losses train the policy
    fe = a.feats.split("+"); on, r, lam = a.obj.split(","); r, lam = int(r), float(lam); ACT = [(1., 0.)] + [(h, n) for h in (0., .5, 1., 1.5) for n in (-.5, 0., .5, 1., 2.) if (h, n) != (1., 0.)]; R0 = ACT.index((1., 0.)); half = (F.U % 2) == 0; w0_ = F.wf.clone(); LS, SC_ = torch.zeros(F.N, len(ACT), device="cuda"), torch.zeros(F.N, len(SCAL), device="cuda"); tgt = lambda s: [-grad(F, lambda q: z4(F, q), s, on)]  # noqa

    def losses(o, s, D_):
        y, h = y4(o, s), o.z4[s].float() - y4(o, s); out = []
        for cH, cN in ACT: lp = torch.log_softmax(rt(y + cH * h + cN * D_, y) @ LM.T, -1); out.append(-lp.gather(-1, o.nx[s][:, None])[:, 0])
        return torch.stack(out, -1)
    f = Fit(fe); w = f.map(f.xt(tgt)[0], lam, r); s1 = ch(F.N)[0]; mult = float(.05 * z4(F, s1).norm(dim=-1).mean() / ev(f, w, F, s1).norm(dim=-1).mean()); g, _ = line(z4, lambda o, s: ev(f, w, o, s), mult=mult, neg=False, G=(0, .125, .25, .5, 1., 2., 4.)); gk = g * mult; print("full map gain", g, flush=True)
    for keep in (half, ~half):
        F.wf = F.w * keep; F.wf *= F.N / F.wf.sum(); f2 = Fit(fe); w2 = f2.map(f2.xt(tgt)[0], lam, r); F.wf = w0_
        for s in ch(F.N):
            q = ~keep[s]
            if q.any(): D_ = gk * ev(f2, w2, F, s); LS[s] = torch.where(q[:, None], losses(F, s, D_), LS[s]); SC_[s] = torch.where(q[:, None], sca(F, s, w2, f2, gk), SC_[s])
        del f2; torch.cuda.empty_cache()
    F.wf = w0_; LC = torch.cat([losses(C, s, gk * ev(f, w, C, s)) for s in ch(C.N)]); SCc = torch.cat([sca(C, s, w, f, gk) for s in ch(C.N)]); dF, dC = LS - LS[:, R0:R0 + 1], LC - LC[:, R0:R0 + 1]; mo = lambda d, o, i: [round(float(d[o.P == p, i].mean()), 5) for p in (0, 1)]  # noqa
    print("fixed actions (H gain, new gain): cross-fitted fit | cal"); [print("  ", ACT[i], mo(dF, F, i), mo(dC, C, i)) for i in range(len(ACT))]; wF = F.w / F.N; best = int((dF * wF[:, None]).sum(0).argmin()); rep["policy"] = dict(actions=ACT, fit=[mo(dF, F, i) for i in range(len(ACT))], cal=[mo(dC, C, i) for i in range(len(ACT))], best=best, gain=gk)
    pick = lambda i: dC.gather(1, i[:, None])[:, 0]  # noqa
    say = lambda n, v, i=None: (rep["policy"].setdefault("sel", {}).__setitem__(n, dict(dnll=ci(C, v), vs_fixed=ci(C, v - dC[:, best]), freq=None if i is None else (torch.bincount(i, minlength=len(ACT)) / len(i)).tolist())), print(f"policy {n:34s} {ci(C, v)}  vs fixed {ci(C, v - dC[:, best])}", flush=True))  # noqa
    say("fixed best on fit", dC[:, best]); say("oracle per token (optimistic)", dC.min(1)[0]); sm, ss = SC_.mean(0), SC_.std(0).clamp_min(1e-6); st = lambda x: ((x - sm) / ss).clamp(-3, 3)  # noqa
    gen = torch.Generator("cuda").manual_seed(0); Om = torch.randn(len(SCAL), 512, device="cuda", generator=gen) * .3; ph_ = torch.rand(512, device="cuda", generator=gen) * 6.283
    basis = {"ridge": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x)], -1), "quadratic": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x), (st(x)[:, :, None] * st(x)[:, None])[:, *torch.triu_indices(len(SCAL), len(SCAL))]], -1), "random features": lambda x: torch.cat([torch.ones_like(x[:, :1]), st(x), torch.cos(st(x) @ Om + ph_)], -1)}; hf = half
    for bn, bf in basis.items():
        A_, Ac = bf(SC_), bf(SCc)
        def solve(m, lamr): q = A_[m] * wF[m, None].sqrt() / wF[m].sum().sqrt(); M_ = q.T @ q; M_.diagonal()[1:] += lamr; return torch.linalg.solve(M_.double(), (q.T @ (dF[m] * wF[m, None].sqrt() / wF[m].sum().sqrt())).double()).float()  # noqa
        cand = []
        for lamr in (1e-2, 1e-1, 1.):
            Pq = torch.zeros_like(dF)
            for m in (hf, ~hf): Pq[~m] = A_[~m] @ solve(m, lamr)
            for mg in (0., .001, .002, .005, .01): d_ = Pq - Pq[:, best:best + 1]; b_, i_ = d_.min(1); i_ = torch.where(b_ < -mg, i_, best); cand.append((float((dF.gather(1, i_[:, None])[:, 0] * wF).sum()), lamr, mg))
        q = min(cand); G_ = solve(torch.ones_like(hf), q[1]); d_ = Ac @ G_; d_ = d_ - d_[:, best:best + 1]; b_, i_ = d_.min(1); i_ = torch.where(b_ < -q[2], i_, best); say(f"{bn} lam {q[1]} margin {q[2]}", pick(i_), i_); pr = torch.randperm(C.N, device="cuda"); say(f"{bn}, observables shuffled", pick(i_[pr]), i_[pr])
        if bn == "ridge" and a.save: torch.save({"L": {"1.2": dict(sm=sm.cpu(), ss=ss.cpu(), G=(G_ - G_[:, best:best + 1]).T.cpu(), bias=torch.zeros(len(ACT)), margin=q[2], ref=best, C=torch.tensor(ACT))}}, f"{RAW}/lf_v14/coef/{a.model}/{a.save}L.pt")
    # state dependent coefficients of the same directions: tau_k = -g . U_k regressed on p_k [1, s~]
    V_, U_ = w["V"], w["U"]; X2 = torch.zeros(r, 1 + len(SCAL), 1 + len(SCAL), device="cuda", dtype=torch.float64); XY = torch.zeros(r, 1 + len(SCAL), device="cuda", dtype=torch.float64)
    for s in ch(F.N): p_ = (f.phi(F, s)) @ V_; b_ = basis["ridge"](sca(F, s, None, f, 0.)); q = p_[:, :, None] * b_[:, None]; t_ = (-grad(F, lambda c: z4(F, c), s, on) - w["mu"]) @ U_; X2 += torch.einsum("n,nki,nkj->kij", F.w[s], q, q).double(); XY += torch.einsum("n,nki,nk->ki", F.w[s], q, t_).double()
    tr_ = X2.diagonal(dim1=1, dim2=2).mean(-1); co = torch.linalg.solve(X2 + .1 * tr_[:, None, None] * torch.eye(1 + len(SCAL), device="cuda", dtype=torch.float64), XY).float(); wS = dict(w, S=(co[:, 1:] / co[:, :1]).clamp(-1, 1), sm=sm, ss=ss); from loopfold.lf_v13_rig import apply_map
    dS = lambda o, s: apply_map(wS, [feat(o, k, s) for k in f.fe], sca(o, s, None, f, 0.)); show("state", "fixed coefficients", lambda s: rt(z4(C, s) + gk * ev(f, w, C, s), z4(C, s))); g2, _ = line(z4, dS, mult=mult, neg=False, G=(0, .125, .25, .5, 1., 2., 4.)); show("state", "coefficients x (1 + S s)", lambda s: rt(z4(C, s) + g2 * mult * dS(C, s), z4(C, s)), dict(gain=g2))
    if a.save: sv = lambda q, k: {**{n: (v.cpu() if torch.is_tensor(v) else v) for n, v in q.items()}, "U": (q["U"] * k).cpu(), "mu": (q["mu"] * k).cpu()}; torch.save({"N": {"1.2": sv(w, gk)}}, f"{RAW}/lf_v14/coef/{a.model}/{a.save}.pt"); torch.save({"N": {"1.2": sv(wS, g2 * mult)}}, f"{RAW}/lf_v14/coef/{a.model}/{a.save}S.pt"); print("saved", a.save)  # noqa
os.makedirs("analysis/lf_v14/ouro", exist_ok=True); json.dump(rep, open(f"analysis/lf_v14/ouro/{a.model}{a.out}.json", "w"), indent=0)
print("ALLDONE", round(time.time() - t0))
