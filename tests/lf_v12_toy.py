"""lf_v12 independent reference (CPU, FP64): the fit on synthetic trajectories with a known shared structure, then the executor on a toy backbone against plain loops written from the plan's equations.
python tests/lf_v12_toy.py"""
import os, sys, types
import torch
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.join(R0, "src"), os.path.join(R0, "scripts")]; os.environ.setdefault("LF_RAW", "/tmp")
import lf_v12_fit as F  # noqa: E402
from loopfold import corrop_v3 as V, lf_v11_rig as R11, lf_v12_rig as R  # noqa: E402
V.NORM["on"] = False; bad = []; H, B = 12, 3


def ck(n, ok, x=""): print("ok  " if ok else "FAIL", n, x); bad.extend([] if ok else [n])


# ---------------------------------------------------------------- 1. the fit
H1, r, N = 24, 4, 4000; g = torch.Generator().manual_seed(3); rn = lambda *s: torch.randn(*s, generator=g)  # noqa
Dt = [rn(H1, r) for _ in range(3)]; mu = [rn(H1) for _ in range(3)]; ph = rn(N, H1); A1 = rn(H1, r) * .15; noise = 1e-3


def fake(ph, seed):
    g2 = torch.Generator().manual_seed(seed); a = ph @ A1 + .5 * torch.randn(len(ph), r, generator=g2); b = torch.randn(len(ph), H1, generator=g2); W = [mu[k] + a @ Dt[k].T + noise * torch.randn(len(ph), H1, generator=g2) for k in range(3)]
    d = types.SimpleNamespace(N=len(ph), H=H1, K=2, w=3, a=1, av=1, wt=torch.full((len(ph),), 1. / len(ph)), O=True, P=torch.zeros(len(ph), dtype=torch.long)); d.hs = lambda i: b + W[i - 2]; d.st = lambda i: b; d.phi = lambda k, s: ph[s]; d.y = lambda i: b + W[0] if i == 2 else b  # noqa
    return F.Traj(d, "traj"), a, W, b


T, a, W, b = fake(ph, 1); C, aC, WC, bC = fake(rn(N, H1), 2); flt = torch.Tensor.float; torch.Tensor.float = lambda s: s.double()
Bs = F.basis(T, r); mu_, D_, rm, E = Bs; s = slice(None); ck("basis: rank-r trajectories are reproduced by one coordinate vector", float((mu_.view(-1) + F.enc(C, s, Bs) @ D_.reshape(-1, r).T - C.W(s)).abs().max()) < .02)
PR = F.prior(T, Bs, ["v"], C); am = (ph @ torch.eye(H1) - PR["m"].view(-1)) @ PR["V"]; ck("prior: phi explains the predictable part only", .3 < F.expl(am, F.enc(T, s, Bs), T.D.P)[0] < .95, F.expl(am, F.enc(T, s, Bs), T.D.P))
G = F.solveG(D_[0], noise ** 2, .01, r); nu = T.obs(s) - mu_[0] - am @ D_[0].T; da = nu @ G.T; tru = F.enc(T, s, Bs) - am; ck("update: the coordinate error is recovered from the first output", F.expl(da, tru, T.D.P)[0] > .999, F.expl(da, tru, T.D.P))
q3 = mu_[2] + am @ D_[2].T; e3 = W[2] - q3; ck("shared columns correct a depth that was never observed", F.expl(da @ D_[2].T, e3, T.D.P)[0] > .999); pm = torch.tensor([1, 2, 3, 0]); ck("broken column correspondence (H only) destroys it (the test can fail)", F.expl(da @ D_[2][:, pm].T, e3, T.D.P)[0] < .5)
G2 = F.solveG(D_[0][:, pm], noise ** 2, .01, r); ck("one permutation of ALL columns changes nothing", float((nu @ G2.T @ D_[2][:, pm].T - da @ D_[2].T).abs().max()) < 1e-8); ck("zero innovation gives zero update", float((0 * nu @ G.T).abs().max()) == 0)
x = rn(5, r); L = rn(H1, r); ck("lambda -> 0, full column rank: exact", float((x @ L.T @ F.solveG(L, 1., 1e-12, r).T - x).abs().max()) < 1e-8); L2 = torch.cat([L[:, :2], L[:, :2]], 1); y = x @ L2.T; z = y @ F.solveG(L2, 1., 1e-9, r).T; ck("duplicate columns: the observable part is reproduced, the coordinates are not identifiable", float((z @ L2.T - y).abs().max()) < 1e-6 and float((z - x).abs().max()) > .1)
torch.Tensor.float = flt


# ---------------------------------------------------------------- 2. the executor
class Toy:
    def __init__(s, D, nl, fam):
        s.D, s.L, s.fam, s.H, s.B, s.nkv, s.hd, s.dev, s.dtype, s.rec, s.lanes, s.probe = D, 1, fam, H, B, 1, 2, torch.device("cpu"), torch.float64, None, None, False; s.M = [torch.randn(H, H) * .22 for _ in range(D)]; s.c = [torch.randn(H) for _ in range(D)]; s.nl = nl; s.Ks = torch.zeros(1, D, B, 1, 2); s.Vs = torch.zeros(1, D, B, 1, 2); s.log = []

    def F(s, i, x): return x @ s.M[i].T + s.c[i] + (.1 * torch.tanh(x) if s.nl else 0)


def mkrig(base):
    class TR(base):
        def group(s, a, X, e, pos, kmax, oracle=False): s.E.log.append((a, X.shape[0], oracle)); return torch.stack([s.E.F(a + j, X[j]) for j in range(X.shape[0])])
    return TR


R12, R11_ = mkrig(R.Rig12), mkrig(R11.Rig11); torch.Tensor.float = lambda s: s.double() if s.dtype.is_floating_point else flt(s).double(); z0 = torch.zeros(B, dtype=torch.long)
def reg(key, d): R11._C[("toy", key)] = (d, "toy")  # noqa
def orth(d, u): return d - (d * u).sum(-1, keepdim=True) / (u * u).sum(-1, keepdim=True) * u  # noqa


for fam, sc, D, a, K in (("ouro", "O13", 4, 1, 2), ("huginn", "w8s4", 32, 1, 7)):
    T = Toy(D, True, fam); q = 3; win = {"ouro": 3, "huginn": 8}[fam]; mu = torch.randn(K + 1, H) * .3; Dk = torch.randn(K + 1, H, q) * .3; Vp = torch.randn(2 * H, q) * .1; m = torch.randn(2, H); s2, lam, eta = .3, .01, .5
    G = torch.linalg.solve(Dk[0].T @ Dk[0] / s2 + lam * torch.eye(q), Dk[0].T / s2); pr = dict(feats=["v", "b"], m=m, V=Vp, mu=mu, D=Dk, G=G)
    reg("S", {"P": {f"1.{k + 1}": dict(feats=["v", "b"], m=m, V=Vp, mu=mu[k], U=Dk[k]) for k in range(K)}, "T": {"1": pr}, "H": {f"1.{j}": dict(feats=["nu"], V=G.T, U=eta * Dk[j]) for j in range(1, win)}})
    reg("PP", {"P": {**{f"1.{k + 1}": dict(feats=["v", "b"], m=m, V=Vp, mu=mu[k], U=Dk[k]) for k in range(K)}, **{f"l.{k}": dict(feats=["v", "b"], m=m, V=Vp, mu=mu[0], U=Dk[0]) for k in (1, 2, 3)}}}); h0 = torch.randn(4, B, H); mo = "" if fam == "ouro" else "&cl"

    def run(body, n=1, rig=R12, arm=R.Arm12, tap=True):
        r = rig(T, arm("x=" + body, D, "toy"), mem=torch.zeros(D + 1, B, H)); o = []
        for t in range(n):
            c = {}; r.tap = (lambda z: c.setdefault(z["si"], {k: z[k].clone() for k in "XYZ"})) if tap else None; T.rec = None; o.append((r.run9(h0[t], None, z0, 1), c))
        return r, o
    P = f"m:M=1:off=1:cal=PP{mo}"; _, o = run(f"{sc}|hx:A=ab:a=0:b=.25:cal=S|{P}||"); X, Y, Z = (o[0][1][1][k] for k in "XYZ"); b, v = X[0], X[0] - h0[0]; am = (torch.cat([v, b], -1) - m.flatten()) @ Vp; qk = [b + mu[k] + am @ Dk[k].T for k in range(K + 1)]
    ck(f"{fam} P: inputs are the shared trajectory", max(float((X[k] - qk[k - 1]).abs().max()) for k in range(1, win)) < 1e-12); nu = Y[0] - qk[0]; da = torch.linalg.lstsq(torch.cat([Dk[0] / s2 ** .5, lam ** .5 * torch.eye(q)]), torch.cat([nu / s2 ** .5, torch.zeros(B, q)], 1).T).solution.T
    zp, e = Y[0], 0.
    for j in range(1, win): d = zp - X[j]; zp = Y[j] + .25 * orth(d, Y[j] - X[j]) + eta * da @ Dk[j].T; e = max(e, float((zp - Z[j + 1]).abs().max()))
    ck(f"{fam} H: stored low-rank map == the regularised least-squares update solved per token (fixed-map equivalence)", e < 1e-5, f"{e:.1e}")
    if fam == "ouro":
        A = lambda h: run(f"{sc}|{h}|{P}||")[1][0][1][1]["Z"]  # noqa
        dr, vi, bo = A("hx:A=ab:a=0:b=.25:cal=S:cl=2:ad=3"), A("hx:A=ab:a=0:b=.25:cal=S:cl=1:ad=3"), A("hx:A=ab:a=0:b=.25:cal=S:ad=3"); u3 = Y[2] - X[2]; w3 = Y[1] + eta * da @ Dk[1].T
        ck("ouro direct route: z3 = y3, D4 da in z4", float((dr[2] - Y[1]).abs().max()) == 0 and float((dr[3] - Y[2] - .25 * orth(Y[1] - X[2], u3) - eta * da @ Dk[2].T).abs().max()) < 1e-5); ck("ouro via route: D3 da in z3 only, through the orthogonal term", float((vi[2] - w3).abs().max()) < 1e-5 and float((vi[3] - Y[2] - .25 * orth(w3 - X[2], u3)).abs().max()) < 1e-5); ck("ouro both", float((bo[3] - vi[3] - eta * da @ Dk[2].T).abs().max()) < 1e-5)
    mp, mo_ = (run(f"{sc}|hx:cal=S:cg=0:mq=.3:mw={w}|{P}||")[1][0][1][1]["Z"] for w in "po"); ck(f"{fam} mix: z = y + g (q - y), prior and updated", max(max(float((mo_[k + 1] - Y[k] - .3 * (qk[k] - Y[k])).abs().max()), float((mp[k + 1] - Y[k] - .3 * (qk[k] + da @ Dk[k].T - Y[k])).abs().max())) for k in range(1, win)) < 1e-5)
    fr = run(f"{sc}|hx:cal=S:fr=1|{P}||")[1][0][1][1]["Z"]; f = 1 - ((nu - da @ Dk[0].T) ** 2).sum(-1, keepdim=True) / (nu ** 2).sum(-1, keepdim=True); ck(f"{fam} fr: gain times the explained fraction", float((fr[2] - Y[1] - f.clamp(0, 1) * eta * da @ Dk[1].T).abs().max()) < 1e-5)
    # online dictionary against loops: 3 finished tokens, then one more
    PO = f"m:M=4:n=2:g=e{mo}"; r, o = run(f"{sc}|hx:on=.5:ol=.01|{PO}||", 4); hist = [(c[1]["X"][0] - h0[t], [c[1]["Y"][k] - c[1]["X"][0] for k in range(win)]) for t, (_, c) in enumerate(o[:3])]; c = o[3][1][1]; X, Y, Z = c["X"], c["Y"], c["Z"]; e = 0.; e2 = 0.
    for bi in range(B):
        v = (X[0] - h0[3])[bi]; sim = [float(hv[bi] @ v / hv[bi].norm() / v.norm()) for hv, _ in hist]; ne = [i for i in sorted(range(3), key=lambda i: -sim[i])[:2] if sim[i] > 0]
        if not ne: e = max(e, float((Z[2:, bi] - Y[1:, bi]).abs().max())); continue
        w1 = torch.stack([hist[i][1][0][bi] for i in ne], 1); q1 = X[1][bi]; nu = Y[0][bi] - q1; n = w1.norm(dim=0); x = torch.linalg.solve((w1 / n).T @ (w1 / n) + .01 * torch.eye(len(ne)), (w1 / n).T @ nu) / n
        for k in range(1, win):
            g_ = torch.stack([hist[i][1][k][bi] for i in ne], 1) @ x; g_ = g_ * min(1., float(nu.norm() / g_.norm())); e = max(e, float((Z[k + 1][bi] - Y[k][bi] - .5 * g_).abs().max()))
    ck(f"{fam} online: same neighbours, one coefficient vector for all distances", e < 1e-5, f"{e:.1e}"); ck(f"{fam} online: the first token has no dictionary, y is kept", torch.equal(o[0][1][1]["Z"][2:], o[0][1][1]["Y"][1:]))
    ck(f"{fam} online: controls differ", all(float((run(f"{sc}|hx:on=.5:{k}=1|{PO}||", 4)[1][3][1][1]["Z"] - Z).abs().max()) > 1e-6 for k in ("oi", "op")))
    # oracle, and untouched strings
    hs = [h0[0]]; [hs.append(T.F(i, hs[-1])) for i in range(D)]; X = run(f"{sc}||m:M=1:off=1:cal=PP:ow=b{mo}||")[1][0][1][1]["X"]; ck(f"{fam} ow=b feeds the sequential states and marks the arm as an oracle", max(float((X[k] - hs[1 + k]).abs().max()) for k in range(win)) < 1e-9 and not R.Arm12(f"x={sc}||m:M=1:off=1:cal=PP:ow=b{mo}||", D, "toy").online)
    for body in (f"{sc}|hx:A=ab:a=0:b=.25|{PO}||", f"{sc}||{P}||", f"{sc}||||"): u, w = run(body, 3)[1], run(body, 3, R11_, R11.Arm11)[1]; ck(f"{fam} lf_v11 string, same numbers: {body}", all(torch.equal(x[0]["xc"], y[0]["xc"]) for x, y in zip(u, w)))
print("ALL OK" if not bad else f"{len(bad)} FAILED {bad}"); sys.exit(bool(bad))
