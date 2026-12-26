"""lf_v13 independent reference (CPU, FP64, toy backbone): every new key against plain loops written from the plan. python tests/lf_v13_toy.py"""
import os, sys
import torch
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.join(R0, "src")]; os.environ.setdefault("LF_RAW", "/tmp")
from loopfold import corrop_v3 as V, lf_v11_rig as R11, lf_v12_rig as R12, lf_v13_rig as R  # noqa: E402
V.NORM["on"] = False; bad = []; H, B = 12, 3; flt = torch.Tensor.float; torch.Tensor.float = lambda s: s.double() if s.dtype.is_floating_point else flt(s).double()


def ck(n, ok, x=""): print("ok  " if ok else "FAIL", n, x); bad.extend([] if ok else [n])


class Toy:
    def __init__(s, D, fam):
        s.D, s.L, s.fam, s.H, s.B, s.nkv, s.hd, s.dev, s.dtype, s.rec, s.lanes, s.probe = D, 1, fam, H, B, 1, 2, torch.device("cpu"), torch.float64, None, None, False; s.M = [torch.randn(H, H) * .22 for _ in range(D)]; s.c = [torch.randn(H) for _ in range(D)]; s.calls = s.lane_n = s.n_att = s.n_mlp = s.n_proj = 0; s.Ks = torch.zeros(1, D, B, 1, 2); s.Vs = s.Ks.clone(); s.Kp = s.Vp = s.Ks[:, 0]; s.log = []
        s.bidx = list(range(D))

    def F(s, i, x): return x @ s.M[i].T + s.c[i] + .1 * torch.tanh(x)


def mk(base):
    class TR(base):
        def group(s, a, X, e, pos, kmax, oracle=False):
            if base is R.Rig13 and s.arm.y3.get("ru"):       # the substitution of lf_v13_rig.group, then the toy call
                keep = torch.Tensor.clone; o = {}; import types; sup = R12.Rig12.group
                R12.Rig12.group = lambda q, a_, X_, *r: o.setdefault("X", X_)
                try: base.group(s, a, X, e, pos, kmax, oracle)
                finally: del R12.Rig12.group
                X = o["X"]
            s.E.log.append((a, X.shape[0], oracle, X.clone())); return torch.stack([s.E.F(a + j, X[j]) for j in range(X.shape[0])])

        def F_diag(s, i, x, e, pos, kmax): return s.E.F(i, x)
        def teacher(s, h0, e, pos, kmax):
            o = [h0]; [o.append(s.E.F(i, o[-1])) for i in range(s.D)]; return torch.stack(o)
        def ft13(s, f, *q): return s.E.att[q[3]] if f == "a" else s.E.att[int(f[1]) - 1] if f in ("a2", "a3") else super().ft13(f, *q)
    return TR


R13, RR12 = mk(R.Rig13), mk(R12.Rig12); z0 = torch.zeros(B, dtype=torch.long)
def reg(key, d): R11._C[("toy", key)] = (d, "toy")  # noqa
def orth(d, u): return d - (d * u).sum(-1, keepdim=True) / (u * u).sum(-1, keepdim=True) * u  # noqa
def lin(fe, r=3, mu=True): return dict(feats=fe, m=torch.randn(len(fe), H), V=torch.randn(len(fe) * H, r) * .1, U=torch.randn(H, r) * .3, mu=torch.randn(H) * .1)  # noqa


def run(T, D, body, rig=R13, arm=R.Arm13, n=1, h=None):
    r = rig(T, arm("x=" + body, D, "toy"), mem=torch.zeros(D + 1, B, H)); o = []; r.arm.need_rec = False; T.log.clear()
    for t in range(n):
        c = {}; r.tap = lambda z: c.setdefault(z["si"], {k: z[k].clone() for k in "XYZ"}); q = r.run9(h[t], None, z0, 1); o.append((q, c)); T.rec = None
    return r, o


ap = lambda w, ph: (torch.cat(ph, -1) - w["m"].flatten()) @ w["V"] @ w["U"].T + w["mu"]  # noqa
mx = lambda x, y: float((x - y).abs().max())  # noqa
# ---------------------------------------------------------------- Ouro
T = Toy(4, "ouro"); T.att = torch.randn(3, B, H); h = torch.randn(4, B, H); P = {f"1.{k}": lin(["v", "b"]) for k in (1, 2)}; reg("PP", {"P": P}); C2, C3 = lin(["e1", "u"]), lin(["d", "e1"]); reg("C2", {"N": {"1.1": C2}}); reg("C3", {"N": {"1.2": C3}}); W = "m:M=1:off=1:cal=PP"; A = "hx:A=ab:a=0:b=.25/d3"; go = lambda x, **k: run(T, 4, f"O13|{x}|{W}||", h=h, **k)[1][0]  # noqa
q0, c0 = go(A); X, Y, Z = (c0[1][k] for k in "XYZ"); b, v = X[0], X[0] - h[0]; ck("P inputs", max(mx(X[k], b + ap(P[f"1.{k}"], [v, b])) for k in (1, 2)) < 1e-12)
ck("old strings: lf_v12 and lf_v13 give the same numbers", all(torch.equal(go(s)[0]["xc"], go(s, rig=RR12, arm=R12.Arm12)[0]["xc"]) for s in (A, "", "hx:A=ab:a=.1:b=.5")))
z3 = Y[1] + .7 * ap(C2, [Y[0] - X[1], Y[1] - X[1]]); u = Y[2] - X[2]; hs = [h[0]]; [hs.append(T.F(i, hs[-1])) for i in range(4)]
on, cut, raw, ex, wr = (go(f"{A}~{s}") for s in ("md=C2+.7", "md=C2+.7:lk=0", "md=r", "md=x", "md=C2+.7:mw=1"))
ck("md: the corrected middle state reaches the last corrector", mx(on[1][1]["Z"][3], Y[2] + .25 * orth(z3 - X[2], u)) < 1e-5); ck("lk=0 (blocked) is bitwise the raw path", torch.equal(cut[0]["xc"], q0["xc"]) and torch.equal(raw[0]["xc"], q0["xc"])); ck("the passed value changes the output (the test can fail)", mx(on[0]["final"], q0["final"]) > 1e-4)
ck("md=x hands over F_2(h2) and is marked as an oracle", mx(ex[1][1]["Z"][3], Y[2] + .25 * orth(hs[3] - X[2], u)) < 1e-5 and not run(T, 4, f"O13|{A}~md=x|{W}||", h=h)[0].arm.online); ck("default: committed depth 3 stays y3; mw=1 writes z3", torch.equal(on[0]["xc"][3], Y[1]) and mx(wr[0]["xc"][3], z3) < 1e-12 and torch.equal(wr[0]["final"], on[0]["final"]))
N3 = ap(C3, [z3 - X[2], Y[0] - X[1]]); zz = Y[2] + .25 * orth(z3 - X[2], u); ck("nx after the old term, with the chosen middle state", mx(go(f"{A}~md=C2+.7:nx=C3+.5")[0]["final"], zz + .5 * N3) < 1e-5); ck("hb=0 replaces, hb=-1 flips the old term", mx(go(f"{A}~hb=0")[0]["final"], Y[2]) < 1e-12 and mx(go(f"{A}~hb=-1")[0]["final"], 2 * Y[2] - Z[3]) < 1e-12)
N0 = ap(C3, [Y[1] - X[2], Y[0] - X[1]]); f = lambda s: go(f"{A}~nx=C3+.5:{s}")[0]["final"] - Z[3]; ck("controls: neg, same-norm random, other request, norm cap", mx(f("ct=neg"), -.5 * N0) < 1e-12 and mx(f("ct=rnd").norm(dim=-1), .5 * N0.norm(dim=-1)) < 1e-9 and mx(R.unit(f("ct=tok")), R.unit(N0.roll(1, 0))) < 1e-9 and mx(f("cn=.01").norm(dim=-1), .01 * u.norm(dim=-1)) < 1e-9)
ck("exact response: adding T at gain 1 is the re-run output", mx(go("hx:A=0~nx=C3+0:ct=T")[0]["final"], T.F(3, Y[1])) < 1e-12); ck("iv: one location, exact amount", mx(go(f"{A}~iv=1.2:d:.3")[0]["final"], Z[3] + .3 * (Y[1] - X[2])) < 1e-12 and mx(go(f"{A}~iv=1.1:d:.3")[0]["final"], Y[2] + .25 * orth(Y[1] + .3 * (Y[0] - X[1]) - X[2], u)) < 1e-5)
sc = R.scalars(Y[1] - X[2], u, X[2], Y[2], Y[0] - X[1], v, b, T.att[2], Z[3] - Y[2], 0 * u); ns = sc.shape[1]; Cs = dict(C3, S=torch.randn(3, ns) * .1, sm=torch.randn(ns), ss=torch.rand(ns) + .5); reg("CS", {"N": {"1.2": Cs}}); e = 0.; out = go(f"{A}~nx=CS+1")[0]["final"] - Z[3]
for i in range(B):
    p = (torch.cat([Y[1][i] - X[2][i], Y[0][i] - X[1][i]]) - Cs["m"].flatten()) @ Cs["V"]; g = [1 + sum(float(Cs["S"][k, t] * max(-3, min(3, (sc[i, t] - Cs["sm"][t]) / Cs["ss"][t]))) for t in range(ns)) for k in range(3)]; e = max(e, mx(out[i], sum(p[k] * g[k] * Cs["U"][:, k] for k in range(3)) + Cs["mu"]))
ck("state dependent map against loops", e < 1e-9, f"{e:.1e}"); d_, x_ = Y[1] - X[2], X[2]; ck("scalars by hand", mx(sc[:, 0], (d_.norm(dim=-1) / x_.norm(dim=-1)).log()) < 1e-9 and mx(sc[:, 3], (d_ * u).sum(-1) / d_.norm(dim=-1) / u.norm(dim=-1)) < 1e-9)
act = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., -1.]]); s1 = R.scalars(Y[1] - X[2], u, X[2], Y[2], Y[0] - X[1], v, b, T.att[2], Z[3] - Y[2], N0); G = torch.randn(4, ns + 1) * .1; G[0] = 0; L = dict(sm=s1.mean(0), ss=s1.std(0) + .1, G=G, bias=torch.zeros(4), margin=.05, ref=0, C=act); reg("L", {"L": {"1.2": L}}); out = go(f"{A}~nx=C3+1:pl=L")[0]["final"]; e = 0.
for i in range(B):
    t = [1.] + [float(((s1[i, k] - L["sm"][k]) / L["ss"][k]).clamp(-3, 3)) for k in range(ns)]; ls = [sum(float(G[a, k]) * t[k] for k in range(ns + 1)) for a in range(4)]; a = min(range(4), key=lambda q: ls[q]); a = a if ls[a] < -.05 else 0; e = max(e, mx(out[i], Y[2][i] + act[a, 0] * (Z[3] - Y[2])[i] + act[a, 1] * N0[i]))
ck("policy: argmin of the predicted loss, reference below the margin", e < 1e-9, f"{e:.1e}"); L["margin"] = 1e9; ck("infinite margin = the old corrector", mx(go(f"{A}~nx=C3+1:pl=L")[0]["final"], q0["final"]) < 1e-12)
# last lane with an observable-dependent gain and a map of all observations, token by token
fe = ["d", "e1", "u2", "p2", "a3", "y3", "p3p2"]; mm = dict(feats=fe, m=torch.randn(len(fe), H), V=torch.randn(len(fe) * H, H) * .02, U=None, mu=torch.randn(H) * .1); FL = dict(b=torch.randn(22) * .2, sm=torch.randn(21), ss=torch.rand(21) + .5, Om=torch.zeros(21, 0), ph=torch.zeros(0), beta=.25, map=mm); reg("FL", {"F": FL}); out = go(f"{A}~md=C2+.7:fl=FL")[0]["final"]; e = 0.; n_ = lambda t: float(t.norm()); c_ = lambda p, q: float(p @ q) / n_(p) / n_(q); L = lambda p, q: math.log(n_(p) / n_(q))  # noqa
import math  # noqa: E402
for i in range(B):
    p2, p3, h2, y3, y4, zt, a3 = X[1][i], X[2][i], Y[0][i], Y[1][i], Y[2][i], z3[i], T.att[2][i]; d, uu, e2 = zt - p3, y4 - p3, h2 - p2; q = .25 * (d - (d @ uu) / (uu @ uu) * uu); bb, vv = X[0][i], (X[0] - h[0])[i]; s = [L(d, p3), L(uu, p3), L(e2, vv), c_(d, uu), c_(e2, d), c_(e2, uu), c_(d, y4), L(y4, p3), c_(uu, bb), L(vv, bb), c_(a3, uu), L(a3, uu), c_(vv, e2), L(q, uu), c_(q, uu), L(zt - y3, y3), L(e2, h2), c_(e2, y3 - p2), c_(zt - y3, e2), L(y3 - p2, p2), c_(d, y3 - p3)]
    gain = float(FL["b"][0]) + sum(float(FL["b"][k + 1]) * max(-3, min(3, (s[k] - float(FL["sm"][k])) / float(FL["ss"][k]))) for k in range(21)); ph = torch.cat([v - mm["m"][k] for k, v in enumerate([d, e2, uu, p2, a3, y3, p3 - p2])]); e = max(e, mx(out[i], y4 + gain * q + ph @ mm["V"] + mm["mu"]))
zN_ = go(A)[0]["final"]; zF = go(f"{A}~md=C2+.7:fl=FL")[0]["final"]; ck("fl controls: neg mirrors the change against N, rnd keeps its size", mx(go(f"{A}~md=C2+.7:fl=FL:ct=neg")[0]["final"], 2 * zN_ - zF) < 1e-5 and mx((go(f"{A}~md=C2+.7:fl=FL:ct=rnd")[0]["final"] - zN_).norm(dim=-1), (zF - zN_).norm(dim=-1)) < 1e-4 and mx(go(f"{A}~md=C2+.7:fl=FL:ct=rnd")[0]["final"], zF) > 1e-3); ck("fl norm limit", mx((go(f"{A}~md=C2+.7:fl=FL:cn=.01")[0]["final"] - Y[2]).norm(dim=-1), .01 * u.norm(dim=-1)) < 1e-6)
reg("CG", {"N": {"1.1": dict(C2, geo=.3)}}); o2 = torch.stack([(Y[0] - X[1])[i] - ((Y[0] - X[1])[i] @ (Y[1] - X[1])[i]) / ((Y[1] - X[1])[i] @ (Y[1] - X[1])[i]) * (Y[1] - X[1])[i] for i in range(B)]); zg = Y[1] + .7 * (ap(C2, [Y[0] - X[1], Y[1] - X[1]]) + .3 * o2); ck("middle map with a geometric part", mx(go(f"{A}~md=CG+.7")[0]["final"], Y[2] + .25 * orth(zg - X[2], u)) < 1e-5)
ck("fl: gain from observables + map, against loops", e < 1e-6, f"{e:.1e}"); ck("fl with constant gain and no map = the chained orthogonal corrector", mx(go(f"{A}~md=C2+.7:fl=FL:fz=1:fm=0")[0]["final"], on[0]["final"]) < 1e-5); ck("fl reads the raw state when the hand-over is blocked", mx(go(f"{A}~md=C2+.7:lk=0:fl=FL")[0]["final"], go(f"{A}~fl=FL")[0]["final"]) == 0)
# ---------------------------------------------------------------- Huginn
D = 32; T = Toy(D, "huginn"); T.att = torch.randn(8, B, H); P = {**{f"0.{k}": lin(["b"]) for k in range(1, 8)}, **{f"f.{k}": lin(["v", "b"]) for k in range(1, 8)}, **{f"l.{k}": lin(["v", "b"]) for k in range(1, 8)}}; reg("PH", {"P": P}); HH = {f"{s}.{j}": lin(["d", "u"]) for s in range(1, 8) for j in range(1, 8)}; reg("HH", {"H": HH}); NN = {f"{s}.{j}": lin(["d", "e1"]) for s in range(1, 8) for j in range(1, 8)}; reg("NN", {"N": NN}); h = torch.randn(1, B, H); W = "m:M=1:off=1:cal=PH&m:M=1:off=1:cal=PH"; A = "hx:A=0:cal=HH:cg=.5"
ck("old Huginn string: same numbers", torch.equal(run(T, D, f"w8s4|{A}|{W}||", h=h)[1][0][0]["xc"], run(T, D, f"w8s4|{A}|{W}||", rig=RR12, arm=R12.Arm12, h=h)[1][0][0]["xc"])); segs = R.Arm13(f"x=w8s4|{A}|{W}||", D, "toy").segs


def ref(ru="", rw=None, g=0., iv=None):
    """the sliding schedule in plain loops: raw / corrected state per depth; which of the two the next window reads"""
    com, raw, tail = {0: h[0]}, {0: h[0]}, {}; wi = [s for s, q in enumerate(segs) if q[1] > 1]; Zs = {}
    for si, (a, W_, S_) in enumerate(segs):
        use = lambda k: ru if (rw is None or rw == si) and si != wi[0] else ""; X = [raw[a] if "s" in use(0) and W_ > 1 else com[a]]; src = {**com, **tail}; av = max([t for t in tail if t < a + W_], default=a); r_ = lambda i: raw[i] if "n" in use(0) else src[i]  # noqa
        for k in range(1, W_):
            i = a + k; X.append((raw[i] if "c" in use(0) else tail[i]) if i in tail else r_(av) + ap(P[f"{si}.{i - av}" if f"{si}.{i - av}" in P else ("f" if si == wi[0] else "l") + f".{i - av}"], [r_(av) - r_(av - 1), r_(av)]))
        Y = [T.F(a + j, X[j]) for j in range(W_)]; Z = [X[0], Y[0]]
        for j in range(1, W_): Z.append(Y[j] + .5 * ap(HH[f"{si}.{j}"], [Z[j] - X[j], Y[j] - X[j]]))
        Zb = list(Z)
        for j in range(1, W_): Z[j + 1] = Z[j + 1] + (g * ap(NN[f"{si}.{j}"], [Zb[j] - X[j], Y[0] - X[1]]) if g else 0) + (iv[2] * (Zb[j] - X[j]) if iv and iv[:2] == (si, j) else 0)
        for j in range(W_): raw[a + j + 1] = Y[j]
        for j in range(1, S_ + 1): com[a + j] = Z[j]
        tail = {a + j: Z[j] for j in range(S_ + 1, W_ + 1)}; Zs[si] = Z
    return com[D], Zs


fin = lambda s: run(T, D, f"w8s4|{A}~{s}|{W}||", h=h)[1][0][0]["final"]  # noqa
w = [s for s, q in enumerate(segs) if q[1] > 1]; ck("reference loop reproduces the plain run", mx(ref()[0], run(T, D, f"w8s4|{A}|{W}||", h=h)[1][0][0]["final"]) < 1e-9, segs[:3])
for ru in ("s", "c", "n", "sc", "scn"): ck(f"ru={ru}: the next windows read uncorrected values there", mx(fin(f"ru={ru}"), ref(ru)[0]) < 1e-9 and mx(ref(ru)[0], ref()[0]) > 1e-9)
ck("rw: one window only", mx(fin(f"ru=scn:rw={w[3]}"), ref("scn", w[3])[0]) < 1e-9); ck("control: a slightly wrong amount at the same place is detected", all(mx(fin(f"iv={w[2]}.{q}:d:.4"), ref(iv=(w[2], q, .4))[0]) < 1e-12 < 1e-10 < mx(fin(f"iv={w[2]}.{q}:d:.4"), ref(iv=(w[2], q, .41))[0]) for q in (3, 5, 7))); ck("nx in every lane, base chain unchanged", mx(fin("nx=NN+.5"), ref(g=.5)[0]) < 1e-9); ck("iv in a middle window travels through the real schedule", mx(fin(f"iv={w[2]}.3:d:.4"), ref(iv=(w[2], 3, .4))[0]) < 1e-9)
print("ALL OK" if not bad else f"{len(bad)} FAILED {bad}"); sys.exit(bool(bad))
