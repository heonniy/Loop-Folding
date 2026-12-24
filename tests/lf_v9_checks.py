"""lf_v9 gate. python tests/lf_v9_checks.py --model M --part P   (exit 1 on any violation)
  parity   Rig9 / Eng9 == Rig8 / PhysEngine4 bitwise for the lf_v8 arms (logits, K, V), 6 own-history tokens
  resp     recorded branches, partial attention / MLP, transport with every branch refreshed == exact response, derivative == finite difference,
           depth enters F only through the bank
  two      two-point operator: s = d reproduces the exact response, d = 0 -> 0, s orthogonal to d -> L, small |s| -> L; guards; Huginn re-evaluated
           pairs are the evaluations really made; Ouro 5-lane round: one call, main lanes unchanged, probe K/V in its own buffer
  pred     request memory: hand formulas, order, ring overflow, fallback, reset / reorder, no use of the current token, same-bank control = 0
  kv       K and V separately: layer 0 exact, masks, no effect on current logits, no-op without a stale input, 48 tokens history == per-token writes
  graph    eager vs replayed CUDA graph over 32 tokens (BF16 triton): logits, K, V and every carried state"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, PhysEngine4, stable_int  # noqa
from loopfold.lf_v8_rig import Arm8, Rig8, unit  # noqa
from loopfold.lf_v9_engine import Eng9, Rec  # noqa
from loopfold.lf_v9_rig import ALLOW, Arm9, Rig9, Ring, solve_spd, two_point  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--part", required=True); ap.add_argument("--sub", default="0/1"); a = ap.parse_args()
G = a.part == "graph"
spec, model, tok = setup(a.model, "bf16" if G else "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
ret, _ = load_prior(a.model, fam); docs, _ = get_docs(tok, "sol", "dev", 3, 0, fam, 256, 64); docs = docs[:2]
rep, bad = {}, []; SC = "O13" if O else "w8s4"; MX = "" if O else "mix.5"; SEQ = "path:" + ",".join(map(str, range(D))); I = 3 if O else 5
rel = lambda x, y: float(((x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-20)).max())  # noqa
A = lambda H="", P="", K="", X="": f"{SC}|{H}|{P}|{K}|{','.join(t for t in (MX, X) if t)}"  # noqa


def check(n, v, ok=None, tol=None):
    if tol is not None: ok = v < tol
    rep[n] = v if isinstance(v, (bool, int, str, list)) else float(v)
    if not ok: bad.append(n)


class S:
    """one arm on two real documents, own history"""
    def __init__(s, arm, v8=False, pad=70):
        b = len(docs); T = max(len(p) for _, p, _ in docs) + pad; s.N = Engine(spec, model, B=b, T=T, D=D)
        for q in (s.N.Kpre, s.N.Vpre, s.N.Kcore, s.N.Vcore, s.N.Kpost, s.N.Vpost): q.zero_()
        s.E = (PhysEngine4 if v8 else Eng9)(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="triton" if G else "fused"); st = []
        for d, (u, p, t) in enumerate(docs):
            s.N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(s.N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        s.pl = torch.tensor([len(p) for _, p, _ in docs], device="cuda"); copy_prefix(s.E, s.N, slice(0, b), int(s.pl.max()))
        if fam == "huginn": s.E.s0.copy_(s.N.s0)
        s.r = (Rig8 if v8 else Rig9)(s.E, (Arm8 if v8 else Arm9)("x=" + arm, D), ret, mem=torch.stack(st, 1)); s.v8, s.k = v8, 0

    def step(s, commit=True, kmax=None):
        ids = torch.tensor([t[s.k] for _, _, t in docs], device="cuda"); pos = s.pl + s.k; km = kmax or int(pos.max()) + 1
        s.h0, s.e, c = s.r.begin(ids, pos, km); s.pos, s.km = pos, km
        q = (s.r.run8 if s.v8 else s.r.run9)(s.h0, s.e, pos, km); s.xc, s.pin = q["xc"], q["pin"]; s.lg = s.r.readout(q["final"], c); assert torch.isfinite(s.lg).all()
        s.Ks, s.Vs = s.E.Ks.clone(), s.E.Vs.clone()
        if commit: s.E.commit(pos=pos)
        s.k += 1; return s

    def close(s): s.r.close(); s.E.close()


def one(arm, n=1, **k):
    s = S(arm, **k)
    for _ in range(n): s.step()
    s.close(); return s


FZ = json.load(open("configs/lf_v8/freeze.json"))["models"][a.model]["arms"]
V9 = ([A(P="p1:.5:32:nn/d3"), A(P="p1:e:8:nn:y/d3"), A(P="p1:.5:32:mean/d3"), A(P="p1:.5:32:last/d3"), A(P="p1:.5:32:shuf/d3"), A(P="p2:.5:xb2/d3"), A(P="p2:.5:r2/d3"), A("fx:.5/d3", K="fx:1/d3"), A("fx:.5:a0+m0/d3", K="fx:.5:m0/d3"), A("sk:.5/d3", K="sk:.5"),
       A("fx:.5/d3/zh", K="l0/V/zh"), A("pr:1:0:cos/d3", K="pr:1:dl:clip/d3", X="pb=p1:.5:32:nn"), A("pr:1:fx/d3", K="pr:1:fx/d3", X="pb=~p2:.5:x"), A("prm/d3", K="pr2/d3", X="pb=va:.5"), A("pr:1:0/d3", "p1:.5:32:nn/d3", "pr:1:0/d3", "pb=h1")] if O else
      [A(P="p1:.5:32:nn&ex:.25"), A(P="c&p1:.5:32:nn"), A(P="p1:e*.5:8:nn/hz&cl"), A(P="p2:.5:xb1&ex:.25"), A("fx:.5/r1", K="fx:.5"), A("fx:.5:m0/nc", K="fx:1:a0+m0"), A("sk:.5/cb", K="sk:1"), A("ad:.5/tl", K="l0/V"),
       A("sc:1:0:clip", K="sc:1:dl*.5:clip"), A("sc:.5:fx:cos", "p1:.5:32:nn&ex:.25", "sc:1:fx*.5:cos")])


@torch.no_grad()
def parity():
    X = [b for k, b in FZ.items() if k.startswith(("base", "x", "O13r", "p013", "mix12", "t4x"))] + [A("a:.5"), A(P="ptn:1"), A(K="dl:1/V"), A("T" if O else "T/r1"), A(K="cond"), A(P="or:h")] + ([A(P="at:.5/d3")] if O else [A(P="ptc:1")])
    for x in X:
        s8, s9 = S(x, v8=True), S(x); d = 0.0
        for _ in range(6): s8.step(); s9.step(); d = max(d, *(float((p - q).abs().max()) for p, q in ((s8.lg, s9.lg), (s8.Ks, s9.Ks), (s8.Vs, s9.Vs), (s8.xc, s9.xc))))
        check(f"lf_v8 == lf_v9 {x[-60:]}", d, d == 0); check(f"online flag {x[-60:]}", s8.r.arm.online == s9.r.arm.online, s8.r.arm.online == s9.r.arm.online); s8.close(); s9.close()


def first_fold(s, W=None):
    """state in the middle of a token: R1 done, window at depth 1 evaluated with constant inputs, everything recorded"""
    s.r.lrec, s.r.used, s.r.stat = {}, {}, {}
    ids = torch.tensor([t[s.k] for _, _, t in docs], device="cuda"); pos = s.pl + s.k; km = int(pos.max()) + 1; h0, e, c = s.r.begin(ids, pos, km)
    if not O: h0 = .5 * h0 + .5 * s.r.mem[D]
    W = W or (3 if O else 8); q0 = s.E.rec = Rec(); h1 = s.r.group(0, h0[None], e, pos, km)[0]; q1 = s.E.rec = Rec(); X = torch.stack([h1] * W); Y = s.r.group(1, X, e, pos, km); s.E.rec = None
    s.r.x0 = h0; s.r.lrec = {0: (q0, 0), **{1 + j: (q1, j) for j in range(W)}}
    return h0, h1, X, Y, e, pos, km


@torch.no_grad()
def resp():
    s = S(A()); s.step(); s.step(); h0, h1, X, Y, e, pos, km = first_fold(s); r, E = s.r, s.E; L = r.L; dep = [2, 3]; z = torch.stack([Y[0], Y[1]])
    allr = tuple((k, l) for l in range(L) for k in "am")
    for l in (0, L // 2, L - 1):
        d = rel(E.att(l, dep, r.pick("r", l, dep), pos, km), r.pick("a", l, dep)); check(f"partial attention == recorded, layer {l}", d, tol=1e-4)
        d = rel(E.mlp(l, r.pick("u", l, dep)), r.pick("m", l, dep)); check(f"partial MLP == recorded, layer {l}", d, tol=1e-4)
    d = rel(r.out(r.prop(dep, X[1:3], e, pos, km)[-1]), Y[1:3]); check("transport at the recorded input == recorded output", d, tol=1e-5)
    K0 = E.Ks.clone(); Q = r.prop(dep, z, e, pos, km, allr); T = torch.stack([r.F_diag(i, z[n], e, pos, km) for n, i in enumerate(dep)])
    ex, dT = r.out(Q[-1]), rel(T - Y[1:3], torch.zeros_like(T) + 1e-20); d = float(((ex - T).norm(dim=-1) / (T - Y[1:3]).norm(dim=-1)).max()); check("all branches refreshed == exact response (relative to the response)", d, tol=2e-2)
    check("partial evaluations write no scratch", torch.equal(K0, E.Ks), torch.equal(K0, E.Ks)); fx = r.out(r.prop(dep, z, e, pos, km)[-1]); check("info fixed-branch residual", [round(float(v), 3) for v in ((fx - T).norm(dim=-1) / (T - Y[1:3]).norm(dim=-1)).flatten()], True)
    dd = z - X[1:3]; dr, dy = r.jskip(dep, dd); eps = 2e-2; f = [r.prop(dep, X[1:3] + g * eps * dd, e, pos, km) for g in (1, -1)]
    d = rel((r.out(f[0][-1]) - r.out(f[1][-1])) / (2 * eps), dy); check("derivative == central difference (output)", d, tol=2e-2); l = L // 2; d = rel((f[0][l] - f[1][l]).float() / (2 * eps), dr[l]); check(f"derivative == central difference (layer {l} input)", d, tol=2e-2)
    if O:   # transport with fixed branches is a rigid shift of the residual stream
        d = rel(r.prop(dep, z, e, pos, km)[L // 2] - r.pick("r", L // 2, dep), dd.reshape(-1, 1, E.H)); check("Ouro: fixed-branch shift == d at every layer", d, tol=1e-3)
    # depth enters the map only through its history bank
    kb = (E.Kb[:, 1].clone(), E.Vb[:, 1].clone()); y2 = r.F_diag(2, h1, e, pos, km); y1 = r.F_diag(1, h1, e, pos, km); E.Kb[:, 1], E.Vb[:, 1] = E.Kb[:, 2], E.Vb[:, 2]; y12 = r.F_diag(1, h1, e, pos, km); E.Kb[:, 1], E.Vb[:, 1] = kb
    check("F1 with bank 2 == F2 (no other depth argument)", rel(y12, y2), tol=1e-5); check("info |F2 - F1| at one input", rel(y1, y2), rel(y1, y2) > 1e-4); s.close()


@torch.no_grad()
def two():
    g = torch.Generator(device="cuda").manual_seed(0); d, w = (torch.randn(4, 64, device="cuda", generator=g) for _ in range(2)); o = w - (w * unit(d)).sum(-1, keepdim=True) * unit(d)
    for nm, s_, d_, gd, want in (("s = d", d, d, "raw", 1.), ("s = -d", -d, d, "raw", -1.), ("s = d/4 raw", d / 4, d, "raw", 4.), ("s = d/4 clip", d / 4, d, "clip", 1.), ("d = 0", w, 0 * d, "raw", 0.), ("s orthogonal", o, d, "raw", 0.), ("s = 0", 0 * d, d, "raw", 0.), ("cos guard rejects", d + 6 * o * d.norm(dim=-1, keepdim=True) / o.norm(dim=-1, keepdim=True), d, "cos", 0.), ("cos guard keeps", d, d, "cos", 1.)):
        al, ok = two_point(d_, s_, gd); e_ = float((al - want).abs().max()); check(f"coefficient: {nm}", e_, tol=1e-5)
    check("s = 0 marks the pair invalid", bool(two_point(d, 0 * d, "raw")[1].any()), not two_point(d, 0 * d, "raw")[1].any())
    if O:
        b, T, C = one("O13||||"), one("O13|T/d3|||"), one("O13|||cond/d3|")
        def pro(H, K, f, P=""):   # probe direction forced by the test
            s = S(f"O13|{H}|{P}|{K}|pb=va:1"); g0 = s.r.group; s.calls = []
            def grp(i0, X, *r, **k):
                if X.shape[0] == 4: X = X.clone(); X[3] = s.r.px = f(X[2], b)
                s.calls.append(X.shape[0]); s.X = X; return g0(i0, X, *r, **k)
            s.r.group = grp; n0, l0 = s.E.calls, s.E.lane_n; s.step(); s.n = (s.E.calls - n0, s.E.lane_n - l0); s.close(); return s
        y3 = b.xc[3]
        for L_ in ("0", "fx", "sk"):
            s = pro(f"pr:1:{L_}/d3", f"pr:1:{L_}/d3/n0", lambda x, b: y3); d = rel(s.lg, T.lg); check(f"probe s = d, L={L_}: H == exact response", d, tol=1e-3)
            for w_ in "KV": d = rel(getattr(s, w_ + "s")[:, 3], getattr(C, w_ + "s")[:, 3]); check(f"probe s = d, L={L_}: {w_} == re-evaluation", d, tol=1e-3)
        s = pro("pr:1:0/d3", "pr:1:0/d3/n0", lambda x, b: x); check("s = 0 -> baseline logits and K/V", max(rel(s.lg, b.lg), rel(s.Ks, b.Ks), rel(s.Vs, b.Vs)), tol=1e-5); check("5-lane round is one call", str(s.n), s.n == (2, 5))
        s = pro("", "", lambda x, b: y3); check("ignored probe: main outputs, K, V unchanged", max(rel(s.lg, b.lg), rel(s.Ks, b.Ks), rel(s.Vs, b.Vs), rel(s.xc[1:], b.xc[1:])), tol=1e-5); d = max(rel(s.E.Kp, C.Ks[:, 3]), rel(s.E.Vp, C.Vs[:, 3])); check("probe K/V == evaluation at the probe input, separate buffer", d, tol=1e-3)
        s = pro("pr2/d3", "", lambda x, b: y3); check("pr2 == probe output", rel(s.lg, T.lg), tol=1e-3)
        r1, r2 = (one(A(X=f"pb={x}p2:.5:x"), 2) for x in ("", "~")); j1, j2 = (q.r.px - q.xc[1] for q in (r1, r2)); check("random probe: same length, orthogonal", max(float((j2.norm(dim=-1) / j1.norm(dim=-1) - 1).abs().max()), float((unit(j1) * unit(j2)).sum(-1).abs().max())), tol=1e-3)
    else:
        s = S(A("sc:1:0", K="sc:1:0/n0")); ev = []; g0 = s.r.group
        def grp(i0, X, *r, **k):
            y = g0(i0, X, *r, **k); ev.append((i0, X.clone(), y.clone(), s.E.Ks.clone())); return y
        s.r.group = grp; s.step()
        i = 6; w1, w2 = ev[1], ev[2]; x1, y1, x2, y2 = w1[1][i - 1], w1[2][i - 1], w2[1][i - 5], w2[2][i - 5]; z = s.xc[i]; dd, s_ = z - x2, x1 - x2; al = (dd * s_).sum(-1, keepdim=True) / (s_ * s_).sum(-1, keepdim=True)
        d = rel(s.xc[i + 1], y2 + al * (y1 - y2)); check("Huginn depth 6: secant of its two real evaluations", d, tol=1e-4)
        k1, k2 = w1[3][:, i].float(), w2[3][:, i].float(); d = rel(s.Ks[:, i], k2 + al[..., None] * (k1 - k2)); check("same coefficient for K at the same x, d", d, tol=1e-3)
        u = sorted({k[2] for k in s.r.used if k[0] == "H"}); check("corrected depths are exactly the re-evaluated non-anchor lanes", u, u == sorted(x for x in range(2, 32) if any(x in range(a_ + 1, a_ + W_) and x in range(a0, a0 + W0) for (a0, W0, _), (a_, W_, _) in zip(s.r.arm.segs, s.r.arm.segs[1:])))); s.close()
        b = one(A()); q = one(A("sc:1:0/r1")); check("no pair in the first window -> baseline", rel(q.lg, b.lg), tol=1e-6)


@torch.no_grad()
def pred():
    g = torch.Generator(device="cuda").manual_seed(0); B, M, H = 3, 8, 96; Rn = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa
    M4 = Rn(5, 4, 4); Gm = M4 @ M4.transpose(1, 2) + .01 * torch.eye(4, device="cuda"); b_ = Rn(5, 4); check("4x4 solver", rel(solve_spd(Gm.double(), b_.double()), torch.linalg.solve(Gm.double(), b_.double())), tol=1e-5)
    R = Ring(B, M, H, "cuda"); base = Rn(B, H); hist = [(base + .6 * Rn(B, H), Rn(B, H)) for _ in range(11)]; J, ok = R.jv(base, .5, "nn"); check("empty memory: no prediction", bool(ok.any()), not ok.any() and not J.any())
    for v, w in hist: R.push(v, w)
    q = base + .3 * Rn(B, H); L8 = hist[-M:]
    for b in range(B):
        V_, W_ = (torch.stack([h[n][b] for h in L8]) for n in (0, 1)); c = torch.nn.functional.cosine_similarity(V_, q[b][None]); ix = c.topk(4).indices; ix = ix[c[ix] > 0]; U = V_[ix] / V_[ix].norm(dim=-1, keepdim=True); Z = W_[ix] / V_[ix].norm(dim=-1, keepdim=True)
        co = torch.linalg.solve(U @ U.T + .01 * torch.eye(len(ix), device="cuda"), U @ q[b]); J = Z.T @ co; med = W_[ix].norm(dim=-1).sort(descending=True).values[(len(ix) - 1) // 2]; J = J * min(1., float(med / J.norm())); f = 1 - float(((U.T @ co - q[b]).norm() / q[b].norm()) ** 2)
        check(f"nn formula after overflow, row {b}", rel(R.jv(q, 1, "nn")[0][b], J), tol=2e-3); check(f"explained-fraction gain, row {b}", rel(R.jv(q, "e", "nn")[0][b], max(0., f) * J), tol=2e-3); check(f"mean, row {b}", rel(R.jv(q, 1, "mean")[0][b], W_[ix].mean(0)), tol=1e-4); check(f"last, row {b}", rel(R.jv(q, 1, "last")[0][b], W_[-1]), tol=1e-6)
    d = rel(R.jv(q, 1, "shuf")[0], R.jv(q, 1, "nn")[0]); check("broken pairing changes the prediction", d, d > .1); neg = R.jv(-10 * base, 1, "nn"); check("info rows predicted for an opposite change", int(neg[1].sum()), True)
    J0 = R.jv(q, 1, "nn")[0].clone(); R.reorder(torch.tensor([2, 0, 1], device="cuda")); check("reorder follows the rows", rel(R.jv(q[[2, 0, 1]], 1, "nn")[0], J0[[2, 0, 1]]), tol=1e-5); R.reset(torch.tensor([1], device="cuda")); o = R.jv(q, 1, "nn")[1].tolist(); check("finished request forgets only its row", str(o), not o[1] and o[0] and o[2])
    R.push(torch.zeros(B, H, device="cuda"), Rn(B, H)); check("zero change is never stored as a pair", bool(R.ok[:, int((R.ptr - 1) % M)].any()), not R.ok[:, int((R.ptr - 1) % M)].any())
    # inside the executor: a prediction uses only finished tokens; corrupting the outputs of its own round leaves it bitwise unchanged
    for p in (["p1:1:8:nn/d3", "p1:1:8:nn:y/d3", "p2:1:xb2/d3", "p2:1:r2/d3"] if O else ["p1:1:8:nn&ex:.25", "p1:1:8:nn&p1:1:8:nn", "p2:1:xb1&cl"]):
        s, q_ = S(A(P=p)), S(A(P=p))
        for _ in range(3): s.step(); q_.step()
        g0, la = q_.r.group, (1 if O else 29); q_.r.group = lambda i0, X, *r, **k: g0(i0, X, *r, **k) * (1.7 if i0 + X.shape[0] == D and X.shape[0] > 1 else 1.); s.step(); q_.step(); dl = [i for i in s.pin if i > la]
        check(f"no leak {p}", all(torch.equal(s.pin[i], q_.pin[i]) for i in dl), all(torch.equal(s.pin[i], q_.pin[i]) for i in dl)); mv = [i for i in s.pin if rel(s.pin[i], s.xc[1]) > 1e-4]; check(f"prediction active {p}", mv, len(mv) > 0); s.close(); q_.close()
    s = S(A(P="p1:1:8:nn/d3" if O else "p1:1:8:nn&ex:.25")); st = []
    for _ in range(3): s.step(); st.append((s.xc[1] - s.xc[0], s.r.F_diag(1, s.xc[1], s.e, s.pos, s.km) - s.xc[1]))
    Rg = s.r.rings[1]; check("stored v == h1 - h0 of each token", max(rel(Rg.V[:, n], st[n][0]) for n in range(3)), tol=1e-5); check("stored w == the really returned F1(h1) - h1", max(rel(Rg.W[:, n], st[n][1]) for n in range(3)), tol=1e-3); s.close()
    s = S(A()); s.step(); h0, h1, X, Y, e, pos, km = first_fold(s); from loopfold.lf_v9_rig import Op9
    J = lambda t: s.r.pred9(Op9("p2:1:" + t), 1, h1, h1 - h0, e, pos, km)[0]  # noqa
    check("same bank on both sides -> no bank term", rel(J("b0") + h1, J("x")*0 + h1), tol=1e-5); check("xb0 == x", rel(J("xb0") + h1, J("x") + h1), tol=1e-5); check("r0 with every other branch fixed != x (attention responds)", rel(J("r0"), J("x")), rel(J("r0"), J("x")) > 1e-3)
    al = tuple((k, l) for l in range(s.r.L) for k in "am"); F0 = s.r.out(s.r.prop([0], h1[None], e, pos, km, al)[-1])[0]; F0e, F1 = s.r.F_diag(0, h1, e, pos, km), Y[0]; check("identity: (F0(h1)-F0(h0)) + (F1(h1)-F0(h1)) == h2-h1", rel((F0e - h1) + (F1 - F0e), F1 - h1), tol=1e-4); check("F0(h1) through refreshed branches", rel(F0, F0e), tol=1e-3); s.close()


@torch.no_grad()
def kv():
    b = one(A()); st = b.r.arm.stale; fr = [i for i in range(D) if i not in st]; c = one(A(K="cond"))
    for op in ("fx:1", "fx:.5:m0", "sk:1") + (() if O else ("sc:1:0", "sc:1:fx:cos")):
        s = one(A(K=op)); check(f"{op}: current logits and states unchanged", torch.equal(s.lg, b.lg) and torch.equal(s.xc, b.xc), torch.equal(s.lg, b.lg) and torch.equal(s.xc, b.xc))
        for w in "KV":
            X, B_, C = (getattr(q, w + "s") for q in (s, b, c)); check(f"{op} {w}: layer 0 == re-evaluation", rel(X[0, st], C[0, st]), tol=1e-4); ok = torch.equal(X[:, fr], B_[:, fr]) and not torch.equal(X[1:, st], B_[1:, st]); check(f"{op} {w}: only stale depths move", ok, ok)
            o = "V" if w == "K" else "K"; y = one(A(K=op + "/" + w)); ok = torch.equal(getattr(y, o + "s"), getattr(b, o + "s")) and torch.equal(getattr(y, w + "s"), X); check(f"{op}/{w}: the other tensor untouched", ok, ok)
            rep[f"info {op} {w}: error left / latest-write error, layers 1+"] = round(float((X[1:, st] - C[1:, st]).float().norm() / (B_[1:, st] - C[1:, st]).float().norm()), 3)
        y = one(A(K=op + "/L1-1")); ok = torch.equal(y.Ks[0], b.Ks[0]) and torch.equal(y.Ks[2:], b.Ks[2:]) and torch.equal(y.Ks[1], s.Ks[1]); check(f"{op}: layer mask", ok, ok); y = one(A(K=op + f"/d{st[-1]}")); ok = torch.equal(y.Ks[:, st[:-1]], b.Ks[:, st[:-1]]); check(f"{op}: depth mask", ok, ok)
    y = one(A(K="fx:0/n0")); check("gain 0 without exact layer 0 == latest", max(rel(y.Ks, b.Ks), rel(y.Vs, b.Vs)), tol=1e-5)
    s0, s1 = one(SEQ + "||||"), one(SEQ + "|||fx:1|"); ok = torch.equal(s0.Ks, s1.Ks) and s1.r.nK == 0; check("no stale depth: no-op", ok, ok)
    e0, e1 = one(A(P="or:h")), one(A(P="or:h", K="fx:1")); check("adopted == evaluated input: no-op", max(rel(e1.Ks, e0.Ks), rel(e1.Vs, e0.Vs)), tol=3e-3)
    if O:
        z, t = one(A(K="l0/zh")), one(A(K="l0")); ok = torch.equal(z.Ks[:, 2], t.Ks[:, 2]) and not torch.equal(z.Ks[0, 3], t.Ks[0, 3]); check("/zh changes only depth 3's adopted input", ok, ok); q = one(A("T/d3/zh")); r = one("path:0,1,3||||"); check("H=T with z3 = h2 == sequential 0,1,3", rel(q.lg, r.lg), tol=1e-3)
    s = S(SEQ + "||||"); er = {"K": [], "V": []}
    for k in range(48):
        s.N.decode(torch.tensor([t[k] for _, _, t in docs], device="cuda")); s.step(); ar = torch.arange(2, device="cuda")
        for w, n_, x in (("K", s.N.Kcore, s.Ks), ("V", s.N.Vcore, s.Vs)): er[w].append(rel(x, n_[:, :, ar, :, s.pos].permute(1, 2, 0, 3, 4)))
    for w in "KV": check(f"sequential {w} == native over 48 tokens (first 8 / last 8)", [max(er[w][:8]), max(er[w][-8:])], max(er[w]) < 1e-2)
    s.close()
    for arm in (V9[7], V9[11]) if O else (V9[4], V9[9]):
        s = S(arm); P0 = {w: getattr(s.E, w + "b").clone() for w in "KV"}; L = []
        for _ in range(48): s.step(); L.append((s.pos.clone(), s.Ks, s.Vs))
        ar = torch.arange(2, device="cuda")
        for w, q in (("K", 1), ("V", 2)):
            now = getattr(s.E, w + "b"); ok = all(torch.equal(now[:, :, ar, :, t[0]].permute(1, 2, 0, 3, 4), t[q]) for t in L); check(f"48 tokens {w}: history == per-token writes [{arm[:44]}]", ok, ok); ok = all(torch.equal(now[:, :, d, :, :int(p)], P0[w][:, :, d, :, :int(p)]) for d, p in enumerate(s.pl)); check(f"48 tokens {w}: prefix never rewritten [{arm[:44]}]", ok, ok)
        s.close()


@torch.no_grad()
def graph():
    n = 32; X = V9 + [A()]
    for f in ("select", "freeze"):
        if os.path.exists(f"configs/lf_v9/{f}.json"): X += [b for k, b in json.load(open(f"configs/lf_v9/{f}.json"))["models"][a.model]["arms"].items() if Arm9("x=" + b, D).fields[1:4] != ["", "", ""]]
    q_, n_ = map(int, a.sub.split("/"))
    for arm in list(dict.fromkeys(X))[q_::n_]:
        kb = ((max(len(p) for _, p, _ in docs) + n + 15) // 16) * 16 + 16; e, g = S(arm, pad=kb + 8), S(arm, pad=kb + 8); assert e.r.arm.online, arm
        el = [e.step(kmax=kb).lg for _ in range(n)]; ids, pos = torch.zeros(2, dtype=torch.long, device="cuda"), g.pl.clone()

        def f():
            h0, x, c = g.r.begin(ids, pos, kb); q = g.r.run9(h0, x, pos, kb); lg = g.r.readout(q["final"], c); g.E.commit(pos=pos); pos.add_(1); return lg
        T = [g.E.Kb, g.E.Vb, g.E.Kpre, g.E.Vpre, g.E.Kpost, g.E.Vpost, *g.r.states()]; sv = [t.clone() for t in T]; g.r.static = True; f(); f(); gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): out = f()
        for x, y in zip(T, sv): x.copy_(y)
        pos.copy_(g.pl); dl = []
        for k in range(n): ids.copy_(torch.tensor([t[k] for _, _, t in docs])); gr.replay(); dl.append(float((out - el[k]).abs().max()))
        r = {"logit": max(dl), "K": float((g.E.Kb - e.E.Kb).abs().max()), "V": float((g.E.Vb - e.E.Vb).abs().max()), "state": max([float((x.float() - y.float()).abs().max()) for x, y in zip(g.r.states(), e.r.states())])}
        check(f"graph == eager, {n} tokens: {arm if len(arm) < 90 else arm[-60:]}", json.dumps(r), max(r.values()) == 0); e.close(); g.close(); del e, g, gr, out, T, sv; torch.cuda.empty_cache()


globals()[a.part]()
for k, v in rep.items(): print(("FAIL " if k in bad else "ok   ") + f"{k:70s}", v if not isinstance(v, float) else f"{v:.2e}")
print(a.model, a.part, f"FAIL {len(bad)}" if bad else "ALL OK", len(rep), "checks")
os.makedirs("results/lf_v9/gate", exist_ok=True); json.dump({"fail": bad, "checks": rep}, open(f"results/lf_v9/gate/{a.part}{a.sub[0] if a.sub != '0/1' else ''}_{a.model}.json", "w"), indent=1, ensure_ascii=False)
sys.exit(bool(bad))
