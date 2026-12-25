"""lf_v11 independent reference (CPU, FP64). The reference below is written from the plan's equations (section 2.1) with plain loops; it shares no parser, group,
commit or correction code with src/loopfold. The production Rig11 runs on a toy backbone F_i(x) = M_i x + c_i (+ .1 tanh), one bank sentinel per depth.
Also: V10 audit examples A1, A2, A6 (fail on the lf_v10 behaviour, pass on the lf_v11 one). python tests/lf_v11_toy.py"""
import os, sys, types
import torch
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from loopfold import corrop_v3 as V, lf_v11_rig as R  # noqa: E402
from loopfold.lf_v10_rig import Mem, Op10  # noqa: E402
V.NORM["on"] = False; bad = []; H, B = 12, 3


def ck(n, ok, x=""): print("ok  " if ok else "FAIL", n, x); bad.extend([] if ok else [n])


class Toy:
    def __init__(s, D, nl, fam):
        s.D, s.L, s.fam, s.H, s.B, s.nkv, s.hd, s.dev, s.dtype, s.rec, s.lanes, s.probe = D, 1, fam, H, B, 1, 2, torch.device("cpu"), torch.float64, None, None, False
        s.M = [torch.randn(H, H) * .22 for _ in range(D)]; s.c = [torch.randn(H) for _ in range(D)]; s.nl = nl; s.Ks = torch.zeros(1, D, B, 1, 2); s.Vs = torch.zeros(1, D, B, 1, 2); s.log = []

    def F(s, i, x): return x @ s.M[i].T + s.c[i] + (.1 * torch.tanh(x) if s.nl else 0)


class ToyRig(R.Rig11):
    def group(s, a, X, e, pos, kmax, oracle=False):
        s.E.log.append((a, X.shape[0], oracle)); Y = torch.stack([s.E.F(a + j, X[j]) for j in range(X.shape[0])])
        for j in range(X.shape[0]): s.E.Ks[0, a + j, :, 0, 0] = a + j + 1.; s.E.Vs[0, a + j, :, 0] = X[j][:, :2]
        return Y


def reg(D, key, d): R._C[("toy", key)] = (d, "toy")


def seq(T, h):
    o = [h]
    for i in range(T.D): o.append(o[-1] @ T.M[i].T + T.c[i] + (.1 * torch.tanh(o[-1]) if T.nl else 0))
    return o


def reference(T, h0, wins, pred, resp):
    """wins [(a,W,S)]; pred(si, r, k, h) displacement of the k-th new input after the deepest available depth r; resp(si, j, i, d) response.
    returns adopted states and, per window, (inputs, raw outputs, corrected outputs)"""
    h, carry, tr = {0: h0}, {}, []
    for si, (a, W, S) in enumerate(wins):
        x = {a: h[a]}; r = max([i for i in carry if i <= a + W - 1], default=a)
        for i in range(a + 1, a + W): x[i] = carry[i] if i in carry else (carry[r] if r in carry else h[r]) + pred(si, r, i - r, {**h, **carry})
        y = {i + 1: T.F(i, x[i]) for i in x}; z = {a + 1: y[a + 1]}
        for i in range(a + 1, a + W): z[i + 1] = y[i + 1] + resp(si, i - a, i, z[i] - x[i])
        tr.append((x, y, z)); h.update({i: z[i] for i in range(a + 1, a + S + 1)}); carry = {i: z[i] for i in range(a + S + 1, a + W + 1)}
    return h, tr


SC = {"ouro": ("O13", 4, [(0, 1, 1), (1, 3, 3)]), "huginn": ("w8s4", 32, [(0, 1, 1)] + [(a, 8, 4) for a in range(1, 25, 4)] + [(25, 7, 7)])}
for fam, (sc, D, W) in SC.items():
    for nl in (False, True):
        T = Toy(D, nl, fam); h0 = torch.randn(B, H); tag = f"{fam} {'nonlinear' if nl else 'affine'}"; hs = seq(T, h0)
        mu = {k: torch.randn(H) * .3 for k in range(1, 8)}; Pm = {k: torch.randn(H, 2 * H) * .1 for k in range(1, 8)}
        low = lambda A, feats, **k: dict(U=A, V=torch.eye(A.shape[1]), feats=feats, **k)  # noqa: E731
        m0 = torch.randn(2 * H)
        reg(D, "P", {"P": {f"{w}.{k}": low(Pm[k], ["v", "b"], mu=mu[k], m=m0.view(2, H)) for w in "fl" for k in range(1, 8)}})
        ex = {f"{si}.{j}": low(T.M[a + j], ["d"]) for si, (a, w, _) in enumerate(W) for j in range(1, w)}; half = {q: low(.5 * c["U"], ["d"]) for q, c in ex.items()}
        reg(D, "J", {"H": ex}); reg(D, "J5", {"H": half}); pd = lambda si, r, k, h: (torch.cat([h[r] - h[r - 1], h[r]], -1) - m0) @ Pm[k].T + mu[k]  # noqa: E731
        run = lambda body: (lambda r: (r, r.run9(h0, None, torch.zeros(B, dtype=torch.long), 1)))(ToyRig(T, R.Arm11("x=" + body, D, "toy"), mem=torch.zeros(D + 1, B, H)))  # noqa: E731
        for nm, hf, g in (("H off", "", 0.), ("half response chain", "hx:cal=J5", .5), ("exact Jacobian chain", "hx:cal=J", 1.)):
            T.log = []; r, q = run(f"{sc}|{hf}|m:M=1:off=1:cal=P||"); ref, tr = reference(T, h0, W, pd, lambda si, j, i, d: g * d @ T.M[i].T); e = max(float((q["xc"][i] - ref[i]).abs().max()) for i in range(D + 1))
            ck(f"{tag} {nm}: adopted states = reference", e < 1e-12, f"{e:.1e}"); lx = max(float((r.evin[i] - next(x[i] for x, _, _ in tr[::-1] if i in x)).abs().max()) for i in range(D)); ck(f"{tag} {nm}: last evaluated input of every depth", lx < 1e-12, f"{lx:.1e}")
            ck(f"{tag} {nm}: calls {len(T.log)} lanes {sum(w for _, w, _ in T.log)}", T.log == [(a, w, False) for a, w, _ in W]); sen = T.Ks[0, :, 0, 0, 0]; ck(f"{tag} {nm}: bank i holds K of depth i, V of its own last input", bool((sen == torch.arange(1, D + 1)).all()) and all(torch.equal(T.Vs[0, i, :, 0], r.evin[i][:, :2]) for i in range(D)))
            if g == 1 and not nl: e = max(float((q["xc"][i] - hs[i]).abs().max()) for i in range(D + 1)); ck(f"{tag} exact affine response recovers the sequential solution", e < 1e-9, f"{e:.1e}")
            if g < 1: e = float((q["xc"][D] - hs[D]).abs().max()); ck(f"{tag} {nm}: is not the sequential solution (the test can fail)", e > 1e-3, f"{e:.1e}")
        # zero gains, exact inputs
        a, b, c, o = (run(f"{sc}|{h}|{p}||")[1]["final"] for h, p in (("", "m:M=1:off=1:cal=P:cg=0"), ("", "cl"), ("hx:cal=J:cg=0", "cl"), ("", ""))); ck(f"{tag} lf_v10 'off' copies h_a, 'cl' the deepest available state: {'same in one window' if fam == 'ouro' else 'different here'}", torch.equal(o, b) == (fam == "ouro"))
        a, b, c = a, b, c; ck(f"{tag} P gain 0 = constant input, H gain 0 = OFF", torch.equal(a, b) and torch.equal(b, c))
        if fam == "ouro":
            f = lambda m, h="": run(f"O13|{h}|m:M=1:off=1:cal=P{m}||")[1]["xc"]  # noqa: E731
            A = {b: f("/d" + ",".join(d for d, q in zip("23", b) if q == "1") if "1" in b else ":cg=0") for b in ("00", "10", "01", "11")}
            ck("ouro H off: p2 alone never changes the adopted final state at fixed p3", torch.equal(A["00"][4], A["10"][4]) and torch.equal(A["01"][4], A["11"][4]) and not torch.equal(A["00"][4], A["01"][4])); ck("ouro: p2 changes z3 = y3", not torch.equal(A["00"][3], A["10"][3]))
            Z = {b: f("/d" + ",".join(d for d, q in zip("23", b) if q == "1"), "hx:cal=J5") for b in ("01", "11")}; ck("ouro H on: p2 reaches the final state through A2 -> A3", not torch.equal(Z["01"][4], Z["11"][4]))
            wrong = {q: low(.5 * T.M[3 if q == "1.1" else 2], ["d"]) for q in ("1.1", "1.2")}; reg(D, "W", {"H": wrong}); ck("ouro: swapped A2 / A3 are detected", float((f("", "hx:cal=W")[4] - f("", "hx:cal=J5")[4]).abs().max()) > 1e-6)
# explicit damped extrapolation from the first window on; lf_v8's ex copies there (A2)
T = Toy(32, False, "huginn"); h0 = torch.randn(B, H); mk = lambda p: ToyRig(T, R.Arm11(f"x=w8s4||{p}||", 32, "toy"), mem=torch.zeros(33, B, H))  # noqa: E731
for nm, p, first in (("legacy ex", "ex:.25", False), ("fx", "m:M=1:off=1:fx=.25", True)):
    r = mk(p); seen = {}; r.tap = lambda c: seen.setdefault(c["si"], c["X"].clone()); T.rec = None; r.run9(h0, None, torch.zeros(B, dtype=torch.long), 1); X = seen[1]; hh = seq(T, h0); v = hh[1] - hh[0]
    want = torch.stack([hh[1] + (sum(.25 ** q for q in range(1, k + 1)) * v if first else 0 * v) for k in range(8)]); ck(f"A2 {nm}: first-window inputs {'use v' if first else 'are copies of b'}", float((X[:8] - want).abs().max()) < 1e-12)
# A1: which targets the defaults store
r = ToyRig(Toy(4, False, "ouro"), R.Arm11("x=O13||m:M=4:n=1:g=1||", 4, "toy"), mem=torch.zeros(5, B, H)); r.run9(h0, None, torch.zeros(B, dtype=torch.long), 1); W0 = r.mems[1][0].W[:, 0]; y2, y3, b = r.raw_[1], r.raw_[2], r.evin[1]
ck("A1 omitted t stores the trajectory (y2 - b, y3 - b), not one step", torch.equal(W0[:, 0], y2 - b) and torch.equal(W0[:, 1], y3 - b) and not torch.equal(W0[:, 0], W0[:, 1]))
r = ToyRig(Toy(4, False, "ouro"), R.Arm11("x=O13||m:M=4:n=1:g=1:t=o||", 4, "toy"), mem=torch.zeros(5, B, H)); r.run9(h0, None, torch.zeros(B, dtype=torch.long), 1); W0 = r.mems[1][0].W[:, 0]; ck("A1 t=o stores one step twice", torch.equal(W0[:, 0], W0[:, 1]))
# A6: old roll vs permutation of valid slots
for M, npush in ((8, 1), (8, 2), (8, 3), (8, 5), (8, 8), (8, 11), (32, 3)):
    m = Mem(1, M, 1, H, 0, "cpu")
    for t in range(npush): m.push(torch.randn(1, H), torch.full((1, 1, H), t + 1.))
    ix = torch.arange(M)[None]; old = (ix + 3) % torch.clamp(m.ptr, 1, M); new, ch = R.perm_valid(m.ok); v = m.ok[0]; o_same = bool((old[0][v] == ix[0][v]).all()); n_ok = bool(m.ok[0][new[0][v]].all()) and sorted(new[0][v].tolist()) == ix[0][v].tolist()
    ck(f"A6 M={M} after {npush} tokens: new control permutes valid slots only, changed={bool(ch[0])}", n_ok and bool(ch[0]) == (npush > 1) and (npush < 2 or not bool((new[0][v] == ix[0][v]).any())), f"lf_v10 P shuffle keeps every pair: {o_same}")
S = torch.arange(1., 9.)[None, :, None].expand(1, 8, H).clone(); ok = torch.zeros(1, 8, dtype=torch.bool); ok[:, :2] = True; rl = S.roll(3, 1); ck("A6 lf_v10 H roll reads EMPTY slots with a short memory (defect reproduced)", not bool(ok.roll(3, 1)[0][ok[0]].any())); ck("A6 lf_v10 H roll with one pair and B = 1 changes nothing (defect reproduced)", torch.equal(S[:, :1].roll(1, 0), S[:, :1]))
print("ALL OK" if not bad else f"{len(bad)} FAILED"); sys.exit(bool(bad))
