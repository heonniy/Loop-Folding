"""lf_v8 gate: all parts must pass before any experiment starts. python tests/lf_v8_checks.py --model M --part P
  parity  run8 == lf_v7 run7 bitwise for the lf_v7 controls (own history)
  P       predictor unit test: hand formulas, no use of same-round outputs, masks, fallback, negative control
  H       hidden corrector unit test: hand formulas, masks, A2-only leaves the Ouro logits untouched, exact T == sequential
  K       K/V corrector unit test: K and V separately; layer 0 exact, no-op without stale input, masks, no effect on current logits
  hist    K and V separately against the native engine over 48 own-history tokens; past positions never rewritten; one write per token
  graph   eager vs replayed CUDA graph over 32 tokens (BF16 triton): logits, K, V, carried state; plus static vs dynamic kmax
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, PhysEngine4, stable_int  # noqa
from loopfold.lf_v7_rig import Arm7, Rig7  # noqa
from loopfold.lf_v8_rig import ALLOW, Arm8, Rig8, project_on, unit  # noqa
from loopfold import corrop_v3 as V  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--part", required=True); a = ap.parse_args()
G = a.part == "graph"
spec, model, tok = setup(a.model, "bf16" if G else "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
ret, _ = load_prior(a.model, fam); docs, _ = get_docs(tok, "sol", "dev", 3, 0, fam, 256, 64); docs = docs[:2]
rep, bad, NF = {}, [], []; SC = "O13" if O else "w8s4"; MX = "" if O else "mix.5"; SEQ = "path:" + ",".join(map(str, range(D)))
rel = lambda x, y: float(((x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-20)).max())  # noqa


def check(n, v, ok):
    rep[n] = v if isinstance(v, (bool, int, str, list)) else float(v)
    if not ok: bad.append(n)


class S:
    """one arm on two real documents"""
    def __init__(s, arm, v7=False, impl=None, pad=70):
        b = len(docs); T = max(len(p) for _, p, _ in docs) + pad
        s.N = Engine(spec, model, B=b, T=T, D=D); NF.append(sum(int((~torch.isfinite(q)).sum()) for q in (s.N.Kpre, s.N.Vpre, s.N.Kcore, s.N.Vcore, s.N.Kpost, s.N.Vpost)))
        for q in (s.N.Kpre, s.N.Vpre, s.N.Kcore, s.N.Vcore, s.N.Kpost, s.N.Vpost): q.zero_()   # as in the rollout: torch.empty memory may hold NaN at masked positions
        s.E = PhysEngine4(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl=impl or ("triton" if G else "fused")); st = []
        for d, (u, p, t) in enumerate(docs):
            s.N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(s.N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        s.pl = torch.tensor([len(p) for _, p, _ in docs], device="cuda"); copy_prefix(s.E, s.N, slice(0, b), int(s.pl.max()))
        if fam == "huginn": s.E.s0.copy_(s.N.s0)
        st = torch.stack(st, 1)
        if v7: s.r = Rig7(s.E, Arm7("x=" + arm, D), ret); s.r.prevf = st[-1]
        else: s.r = Rig8(s.E, Arm8("x=" + arm, D), ret, mem=st.clone())
        s.v7, s.k, s.st = v7, 0, st

    def step(s, commit=True, nat=False, kmax=None):
        ids = torch.tensor([t[s.k] for _, _, t in docs], device="cuda"); pos = s.pl + s.k; km = kmax or int(pos.max()) + 1
        s.lgn, s.hn = s.N.decode(ids, capture=True)
        s.h0, s.e, c = s.r.begin(ids, pos, km); s.pos, s.km = pos, km
        q = (s.r.run7 if s.v7 else s.r.run8)(s.h0, s.e, pos, km); s.xc = q["xc"]; s.pin = q["pin"]; s.lg = s.r.readout(q["final"], c); assert torch.isfinite(s.lg).all(), 'non-finite logits'
        s.Ks, s.Vs = s.E.Ks.clone(), s.E.Vs.clone()
        if commit: s.E.commit(pos=pos)
        s.k += 1
        return s

    def at(s, w):  # native K or V written at the current position [L,D,B,nkv,hd]
        ar = torch.arange(len(docs), device="cuda"); return {"K": s.N.Kcore, "V": s.N.Vcore}[w][:, :, ar, :, s.pos].permute(1, 2, 0, 3, 4)

    def close(s): s.r.close() if not s.v7 else None; s.E.close()


def one(arm, n=1, **k):
    s = S(arm, **k)
    for _ in range(n): s.step()
    s.close(); return s


@torch.no_grad()
def parity():
    L = [f"{SC}|{c}|{p}" for c, p in (("jac", "c"), ("ret", "c"), ("jac", "geo"), ("jac", "lin"))] + ([f"O33|ret|c", "O122|ret|c", SEQ + "||", "path:0,3||"] if O else ["w8s4|jac|cl", "w4s2|jac|c", "w8s4|ret|c"])
    for x in L:
        for m in (("",) if O else ("", "mix.5")):
            y = x if x.count("|") == 2 else x + "|"
            s7, s8 = S(y + "|" + m, v7=True), S("|".join(y.split("|")[:3]) + "||" + m)
            if y.startswith("path") : assert s8.r.arm.rounds == s7.r.arm.rounds
            d = 0.0
            for _ in range(6): s7.step(); s8.step(); d = max(d, float((s7.lg - s8.lg).abs().max()), float((s7.Ks - s8.Ks).abs().max()), float((s7.Vs - s8.Vs).abs().max()))
            s7.close(); s8.close(); check(f"parity {y} {m}", d, d == 0)


@torch.no_grad()
def P():
    dep = [i for _, i, _, h in Arm8(f"x={SC}|||", D).table if h > 0]
    # 1. an online prediction must not depend on outputs of its own round: corrupt every output of the last round and compare the predicted inputs
    srcs = ["va:.5", "vn:1", "pt:1", "ptn:1", "ptx:1", "pw:.5"] + (["at:.5", "ml:.5"] if O else ["ex:.5", "ptc:1", "ptxc:1"])
    for p in srcs:
        arm = f"{SC}||{p}||{MX}"; s, q = S(arm), S(arm)
        s.step(), q.step(); g0 = q.r.group; last = q.r.arm.segs[-1][0]
        q.r.group = lambda i0, X, *r, **k: g0(i0, X, *r, **k) * (1.7 if i0 == last else 1.0)
        s.step(), q.step(); dl = [i for i in s.pin if i > last]
        check(f"noleak {p}", max(rel(q.pin[i], s.pin[i]) for i in dl), all(torch.equal(q.pin[i], s.pin[i]) for i in dl)); s.close(); q.close()
        assert s.r.arm.online
    # 2. hand formulas on the second token (previous states = this arm's own committed states of token 1)
    def two(p):
        s = S(f"{SC}||{p}||{MX}"); s.step(); m = s.xc.clone(); s.step(); s.close(); return s, m
    i0 = dep[1]; a0 = 1   # first folded window
    for p, f in (("va:.5", lambda x, m: x[1] + .5 * (x[1] - x[0])), ("pt:1", lambda x, m: x[1] + m[i0] - m[1]), ("pw:.25", lambda x, m: .25 * x[1] + .75 * m[i0]),
                 ("ptx:1", lambda x, m: x[1] + (m[i0] - m[1]).flip(0)),
                 ("vn:1", lambda x, m: x[1] + (x[1] - x[0]) * (m[i0] - m[1]).norm(dim=-1, keepdim=True) / (m[1] - m[0]).norm(dim=-1, keepdim=True)),
                 ("ptn:1", lambda x, m: x[1] + (m[i0] - m[1]) * (x[1] - x[0]).norm(dim=-1, keepdim=True) / (m[1] - m[0]).norm(dim=-1, keepdim=True))):
        s, m = two(p); d = rel(s.pin[i0], f(s.xc, m)); check(f"formula {p}", d, d < 1e-5)
    s, m = two(f"pt:1/d{i0}"); oth = [i for i in dep if i != i0 and i <= 8]; check("mask other depths constant", all(torch.equal(s.pin[i], s.xc[1]) for i in oth), all(torch.equal(s.pin[i], s.xc[1]) for i in oth))
    z = S(f"{SC}||ptn:1||{MX}"); z.r.mem[1] = z.r.mem[0]; z.step(); check("fallback on zero past update", float(z.r.bad[i0].float().mean()), bool(z.r.bad[i0].all()) and torch.equal(z.pin[i0], z.xc[1])); z.close()
    if O:
        s = S("O13||at:.5||"); s.step(); h1 = s.xc[1]; sc = model.model.norm.weight.float(); R = s.r.res
        # the residuals and the (scaled) input must rebuild h1 exactly: h1 = sc/rms (h0 + A + M)
        c = h1 - R[0] - R[1]; k = (c * s.xc[0] * sc).sum(-1, keepdim=True) / (s.xc[0] * sc).pow(2).sum(-1, keepdim=True); d = float(((c - k * s.xc[0] * sc).norm(dim=-1) / h1.norm(dim=-1)).max())
        check("loop-1 residuals rebuild h1", d, d < 1e-4); s.close()
        j, p2 = one("O13||||"), one("O13||pt:1/d2||"); check("p2-only leaves logits unchanged (Jacobi)", torch.equal(j.lg, p2.lg), torch.equal(j.lg, p2.lg))
    else:
        s = S(f"w8s4||ex:.5||{MX}"); s.r.trace = []; s.step(); t = s.r.trace[2]; check("carried tail is kept", [x[0] for x in t["inputs"]], [x[0].split()[0] for x in t["inputs"]] == ["commit"] + ["carry"] * 4 + ["pred"] * 3); s.close()
    # 3. oracles and projection
    e = one(f"{SC}||or:h||{MX}"); q = one(f"{SEQ}||||{MX}"); d = rel(e.xc, q.xc); check("exact inputs == sequential", d, d < 2e-3)
    t = torch.randn(4, 64, device="cuda"); B = [torch.randn(4, 64, device="cuda") for _ in range(3)]; p = project_on(t, B); d = max(float(((t - p) * unit(b)).sum(-1).abs().max()) for b in B); check("projection residual orthogonal", d, d < 1e-3)
    z = project_on(t, B + [torch.zeros_like(t)]); check("zero source ignored", rel(z, p), rel(z, p) < 1e-4)
    assert not Arm8(f"x={SC}||or:h||", D).online and not Arm8(f"x={SC}||proj:vp||", D).online


@torch.no_grad()
def H():
    base = one(f"{SC}||||{MX}"); w = Arm8(f"x={SC}|||", D).segs
    for z0 in ("a:0", "pp:c:0:0"):
        s = one(f"{SC}|{z0}|||{MX}"); d = max(rel(s.xc, base.xc), rel(s.lg, base.lg)); check(f"{z0} == Jacobi", d, d < 2e-5)
    # formulas on the first folded round, rebuilt from the evaluated inputs / outputs
    for h, f in (("a:.5", lambda d, u, up: .5 * d), ("a:-.5", lambda d, u, up: -.5 * d), ("pp:c:.5:.25", lambda d, u, up: .5 * (P1(d, u)) + .25 * (d - P1(d, u))), ("pp:p:.5:0", lambda d, u, up: .5 * P1(d, up)), ("pp:c:0:.5", lambda d, u, up: .5 * (d - P1(d, u)))):
        s = S(f"{SC}|{h}|||{MX}"); rec = []; g0 = s.r.group
        s.r.group = lambda i, X, *r, **k: (rec.append((i, X.clone(), g0(i, X, *r, **k))), rec[-1][2])[1]
        P1 = lambda x, y: (x * unit(y)).sum(-1, keepdim=True) * unit(y)  # noqa
        s.step(); a_, X, Y = rec[1]; z = [X[0], Y[0]]
        for j in range(1, X.shape[0]):
            y = Y[j]; q = y + f(z[j] - X[j], y - X[j], Y[j - 1] - X[j - 1]); z.append(V.retract(q, y) if V.NORM["on"] else q)
        S_ = w[1][2]; d = max(rel(s.xc[a_ + j], z[j]) for j in range(1, S_ + 1)); check(f"formula {h}", d, d < 1e-4)
        nd = max(abs(float((V.rms_g(z[j + 1]) / V.rms_g(Y[j]) - 1).abs().max())) for j in range(1, X.shape[0])); check(f"norm kept {h}", nd, nd < 1e-4); s.close()
    from loopfold.lf_v8_rig import pp_response, project_on
    g = torch.Generator(device="cuda").manual_seed(1); d_, u_, w_ = (torch.randn(4, 5280, device="cuda", generator=g) for _ in range(3)); u_[3] = 0
    for c_, z_ in (("c", u_), ("p", w_)):
        old = project_on(d_, [z_]); e_ = rel(pp_response(d_, u_, w_, c_, .5, .25), .5 * old + .25 * (d_ - old)); check(f"pp:{c_} closed form == linear solver (one zero row)", e_, e_ < 1e-5)
    t = one(f"{SC}|T/r0-99|||{MX}"); q = one(f"{SEQ}||||{MX}"); d = rel(t.xc, q.xc); check("masked T (all) == sequential", d, d < 2e-3); check("T is not online", not t.r.arm.online, not t.r.arm.online)
    if O:
        for h in ("a:.5/d2", "pp:c:.5:0/d2", "T/d2"):
            s = one(f"O13|{h}|||"); ok = torch.equal(s.lg, base.lg) and not torch.equal(s.xc[3], base.xc[3]); check(f"A2 only: z3 moves, logits do not ({h})", ok, ok)
        s = one("O13|a:.5/d3|||"); ok = torch.equal(s.xc[3], base.xc[3]) and not torch.equal(s.lg, base.lg); check("A3 only: z3 fixed, logits move", ok, ok)
    else:
        cm, tl, al = (one(f"w8s4|a:.5{m}|||{MX}") for m in ("/r1/cm", "/r1/tl", "/r1"))
        ok = torch.equal(tl.xc[:6], base.xc[:6]) and not torch.equal(tl.xc[7:], base.xc[7:]); check("tail-only: round-1 commits fixed, later states move", ok, ok)
        ok = torch.equal(cm.xc[:6], al.xc[:6]) and not torch.equal(cm.xc[3:6], base.xc[3:6]); check("commit-only == both on round-1 commits", ok, ok)
        s = one(f"w8s4|a:.5/r7|||{MX}"); ok = torch.equal(s.xc[:27], base.xc[:27]) and not torch.equal(s.xc[27:], base.xc[27:]); check("last round only", ok, ok)


@torch.no_grad()
def K():
    H_ = "ret" if O else "jac"; f = lambda k: f"{SC}|{H_}||{k}|{MX}"  # noqa
    b = one(f("")); st = b.r.arm.stale; fr = [i for i in range(D) if i not in st]; c = one(f("cond")); check("stale depths", st, len(st) > 0)
    for w in "KV":
        B_, C_ = (getattr(x, w + "s") for x in (b, c)); s = one(f("l0")); X_ = getattr(s, w + "s")
        check(f"l0 {w}: layer 0 == re-evaluation", rel(X_[0, st], C_[0, st]), rel(X_[0, st], C_[0, st]) < 1e-4); check(f"latest {w}: layer 0 really stale", rel(B_[0, st], C_[0, st]), rel(B_[0, st], C_[0, st]) > 1e-3)
        ok = torch.equal(X_[1:], B_[1:]) and torch.equal(X_[:, fr], B_[:, fr]); check(f"l0 {w}: other layers and fresh depths untouched", ok, ok)
        o = "V" if w == "K" else "K"; y = one(f(f"l0/{w}")); ok = torch.equal(getattr(y, o + "s"), getattr(b, o + "s")) and torch.equal(getattr(y, w + "s"), X_); check(f"l0/{w}: {o} untouched", ok, ok)
        y = one(f(f"l0/d{st[-1]}")); ok = torch.equal(getattr(y, w + "s")[:, st[:-1]], B_[:, st[:-1]]) and torch.equal(getattr(y, w + "s")[0, st[-1]], X_[0, st[-1]]) if len(st) > 1 else True
        d = rel(getattr(y, w + "s")[0, st[-1]], X_[0, st[-1]]); check(f"depth mask {w}", d, d < 1e-5 and torch.equal(getattr(y, w + "s")[:, st[:-1]], B_[:, st[:-1]]))
        y = getattr(one(f("dl:0")), w + "s"); check(f"dl:0 {w} == l0", rel(y, X_), rel(y, X_) < 1e-4)
        y = getattr(one(f("dl:1")), w + "s"); rep[f"info dl:1 {w} err by layer half"] = [rel(y[1:, st], C_[1:, st]), rel(B_[1:, st], C_[1:, st])]
    for k in ("l0", "dl:.5", "cond"): s = one(f(k)); ok = torch.equal(s.lg, b.lg) and torch.equal(s.xc, b.xc); check(f"{k}: current logits and states unchanged", ok, ok)
    s0, s1 = one(SEQ + "||||"), one(SEQ + "|||l0|"); ok = torch.equal(s0.Ks, s1.Ks) and torch.equal(s0.Vs, s1.Vs) and s1.r.nK == 0; check("no stale depth: no-op, no projection", ok, ok)
    # d = 0 with a stale-by-schedule depth: exact inputs + exact response -> evaluated input == adopted input
    e0, e1 = one(f"{SC}||or:h||{MX}"), one(f"{SC}||or:h|l0|{MX}")
    for w in "KV": d = rel(getattr(e1, w + "s"), getattr(e0, w + "s")); check(f"d=0 no-op {w}", d, d < 2e-3)


@torch.no_grad()
def hist():
    n = 48
    for nm, arm in (("seq", f"{SEQ}||||"), ("T+cond", f"{SC}|T||cond|"), ("exact inputs", f"{SC}||or:h||")):
        s = S(arm); c = {"K": [], "V": []}; P0 = {w: getattr(s.E, w + "b").clone() for w in "KV"}
        for k in range(n):
            s.step()
            for w in "KV": c[w].append(rel({"K": s.Ks, "V": s.Vs}[w], s.at(w)))
        for w in "KV":
            check(f"{nm} {w}: max error vs native, tokens 1-8 / 41-48", [max(c[w][:8]), max(c[w][-8:])], max(c[w]) < 1e-2)
            now = getattr(s.E, w + "b"); ok = all(torch.equal(now[:, :, d, :, :int(p)], P0[w][:, :, d, :, :int(p)]) for d, p in enumerate(s.pl)); check(f"{nm} {w}: prefix never rewritten", ok, ok)
        s.close()
    ks = ("", "l0", "dl:.5")
    for k in ks:  # the bank must hold exactly the K/V each token left in scratch, for every past token
        s = S(f"{SC}|||{k}|{MX}"); L = []
        for _ in range(16): s.step(); L.append((s.pos.clone(), s.Ks, s.Vs))
        ar = torch.arange(len(docs), device="cuda")
        for w, q in (("K", 1), ("V", 2)):
            ok = all(torch.equal(getattr(s.E, w + "b")[:, :, ar, :, t[0]].permute(1, 2, 0, 3, 4), t[q]) for t in L); check(f"16 tokens '{k}' {w}: history == per-token writes", ok, ok)
            nz = getattr(s.E, w + "b")[:, :, 0, :, int(s.pl[0]) + 16:].abs().sum(); check(f"'{k}' {w}: nothing written ahead", float(nz), float(nz) == 0)
        s.close()


@torch.no_grad()
def graph():
    n = 32
    arms = [f"{SC}||||{MX}", f"{SC}|a:.5||l0|{MX}", f"{SC}|pp:c:.5:0|pt:.5|dl:.5|{MX}", f"{SC}||ptn:1||{MX}", f"{SEQ}||||{MX}"] + (["O13|ret|||", "O13||at:.5||", "path:0,3||||"] if O else ["w8s4||ex:.5||mix.5", "w4s2||||mix.8", "w8s4||||"])
    if os.path.exists("configs/lf_v8/select.json"): arms += [b for k, b in json.load(open("configs/lf_v8/select.json"))["models"][a.model]["arms"].items() if k[0] == "x"]   # every selected combination
    if os.path.exists("configs/lf_v8/freeze.json"): arms += [b for k, b in json.load(open("configs/lf_v8/freeze.json"))["models"][a.model]["arms"].items() if k.startswith("t4x")]   # frozen transfer arm
    for arm in arms:
        kb = ((max(len(p) for _, p, _ in docs) + n + 15) // 16) * 16 + 16; e, g, d = S(arm, pad=kb + 8), S(arm, pad=kb + 8), S(arm, pad=kb + 8)
        assert e.r.arm.online
        for q in (e, d): q.L = []
        for k in range(n): e.step(kmax=kb); e.L.append(e.lg); d.step(); d.L.append(d.lg)
        ids, pos = torch.zeros(2, dtype=torch.long, device="cuda"), g.pl.clone()

        def f():
            h0, x, c = g.r.begin(ids, pos, kb); q = g.r.run8(h0, x, pos, kb); lg = g.r.readout(q["final"], c); g.E.commit(pos=pos); pos.add_(1); return lg
        sv = (g.E.Kb.clone(), g.E.Vb.clone(), g.E.Kpre.clone(), g.E.Vpre.clone(), g.E.Kpost.clone(), g.E.Vpost.clone(), g.r.mem.clone()); f(); f()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): out = f()
        for x, y in zip((g.E.Kb, g.E.Vb, g.E.Kpre, g.E.Vpre, g.E.Kpost, g.E.Vpost, g.r.mem), sv): x.copy_(y)
        pos.copy_(g.pl); dl = []
        for k in range(n):
            ids.copy_(torch.tensor([t[k] for _, _, t in docs])); gr.replay(); dl.append(float((out - e.L[k]).abs().max()))
        r = {"logit": max(dl), "K": float((g.E.Kb - e.E.Kb).abs().max()), "V": float((g.E.Vb - e.E.Vb).abs().max()), "state": float((g.r.mem - e.r.mem).abs().max())}
        check(f"graph == eager, {n} tokens: {arm if len(arm) < 60 else 'seq'}", json.dumps(r), max(r.values()) == 0)
        dy = max(float((x - y).abs().max()) for x, y in zip(e.L, d.L)); check(f"static == dynamic kmax: {arm if len(arm) < 60 else 'seq'}", dy, dy == 0)
        for q in (e, g, d): q.close()
        del e, g, d, gr, out; torch.cuda.empty_cache()


globals()[a.part]()
rep['info non-finite values in uninitialised native caches (max over sessions)'] = max(NF)
for k, v in rep.items(): print(("FAIL " if k in bad else "ok   ") + f"{k:58s}", v if not isinstance(v, float) else f"{v:.2e}")
print(a.model, a.part, f"FAIL {len(bad)}" if bad else "ALL OK", len(rep), "checks")
os.makedirs("results/lf_v8/gate", exist_ok=True); json.dump({"fail": bad, "checks": rep}, open(f"results/lf_v8/gate/{a.part}_{a.model}.json", "w"), indent=1, ensure_ascii=False)
sys.exit(bool(bad))
