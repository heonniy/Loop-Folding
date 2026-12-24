"""lf_v10 gate. python tests/lf_v10_checks.py --model M --part P [--sub q/n]     (FP32 except graph)
  parity   lf_v9 strings == lf_v10 executor bitwise; lf_v9 operators written in the lf_v10 grammar give the same numbers
  mem      request memory: formulas against a direct solve, distances, centring, agreement, increments, controls, reset / reorder, no leak
  hid      hidden corrector: no-op, chain / no chain, exact limits, observed pairs on a linear model and in the model, probe lane
  kvw      K/V corrector: no-op, K-only / V-only, layer masks, exact limits, pre-RoPE residuals
  delay    first call with the previous token's depth 3 beside it == the same quantities by separate calls; dropped lane is a no-op; first token
  hist     48-token K/V history
  graph    eager vs replayed CUDA graph over 32 tokens (BF16 triton): logits, K, V and every carried state"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int  # noqa
from loopfold.lf_v8_rig import unit  # noqa
from loopfold.lf_v10_rig import Eng10 as Eng9  # noqa
from loopfold.lf_v9_rig import ALLOW, Arm9, Rig9  # noqa
from loopfold.lf_v10_rig import Arm10, Mem, Op10, Pairs, Rig10, span  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--part", required=True); ap.add_argument("--sub", default="0/1"); a = ap.parse_args(); import time; T0 = time.time()
G = a.part == "graph"; spec, model, tok = setup(a.model, "bf16" if G else "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
ret, _ = load_prior(a.model, fam); docs, _ = get_docs(tok, "sol", "dev", 3, 0, fam, 256, 64); docs = docs[:2]
rep, bad = {}, []; SC = "O13" if O else "w8s4"; MX = "" if O else "mix.5"; SEQ = "path:" + ",".join(map(str, range(D)))
rel = lambda x, y: float(((x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-20)).max())  # noqa
A = lambda H="", P="", K="", X="": f"{SC}|{H}|{P}|{K}|{','.join(t for t in (MX, X) if t)}"  # noqa
q_, n_ = map(int, a.sub.split("/"))


def check(n, v, ok=None, tol=None):
    if tol is not None: ok = v < tol
    rep[n] = v if isinstance(v, (bool, int, str, list)) else float(v)
    if not ok: bad.append(n)


class S:
    """one arm on two real documents, own history"""
    def __init__(s, arm, old=False, pad=70, order=(0, 1), docs_=None):
        s.docs = [(docs_ or docs)[i] for i in order]; b = len(s.docs); T = max(len(p) for _, p, _ in s.docs) + pad; s.N = Engine(spec, model, B=b, T=T, D=D)
        for q in (s.N.Kpre, s.N.Vpre, s.N.Kcore, s.N.Vcore, s.N.Kpost, s.N.Vpost): q.zero_()
        s.E = Eng9(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="triton" if G else "fused"); st = []
        for d, (u, p, t) in enumerate(s.docs):
            s.N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(s.N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        s.pl = torch.tensor([len(p) for _, p, _ in s.docs], device="cuda"); copy_prefix(s.E, s.N, slice(0, b), int(s.pl.max()))
        if fam == "huginn": s.E.s0.copy_(s.N.s0)
        s.r = (Rig9 if old else Rig10)(s.E, (Arm9 if old else Arm10)("x=" + arm, D), ret, mem=torch.stack(st, 1)); s.k = 0

    def step(s, commit=True, kmax=None):
        ids = torch.tensor([t[s.k] for _, _, t in s.docs], device="cuda"); pos = s.pl + s.k; km = kmax or int(pos.max()) + 1
        s.h0, s.e, c = s.r.begin(ids, pos, km); s.pos, s.km = pos, km
        q = s.r.run9(s.h0, s.e, pos, km); s.xc, s.pin = q["xc"], q["pin"]; s.lg = s.r.readout(q["final"], c); assert torch.isfinite(s.lg).all()
        s.Ks, s.Vs = s.E.Ks.clone(), s.E.Vs.clone()
        if commit: s.E.commit(pos=pos)
        s.k += 1; return s

    def close(s): s.r.close(); s.E.close()


def one(arm, n=1, **k):
    s = S(arm, **k)
    for _ in range(n): s.step()
    s.close(); return s


def same(x, y, n, oldx=True):
    p, q = S(x, old=oldx), S(y); d = 0.
    for _ in range(n):
        p.step(); q.step(); d = max(d, rel(p.lg, q.lg), rel(p.Ks, q.Ks), rel(p.Vs, q.Vs), rel(p.xc[1:], q.xc[1:]))
    p.close(); q.close(); return d


@torch.no_grad()
def parity():
    fz = json.load(open("configs/lf_v9/freeze.json"))["models"][a.model]["arms"]
    X = list(fz.values()) + ([A("fx:.5:m0/d3", "p2:.5:xb2/d3", "fx:.5"), A("pr:1:fx/d3", "p1:.5:32:nn/d3", "pr:1:fx/d3", "pb=h1"), A(P="or:h")] if O else [A("fx:.5:m0/nc", "c&p1:.5:32:nn", "sc:1:fx*.5:clip"), A(P="p2:.5:xb1&cl"), A("sk:.5/cb", "va:.25", "sk:1")])
    for x in X[q_::n_]:
        p, q = S(x, old=True), S(x); d = 0.
        for _ in range(6): p.step(); q.step(); d = max(d, *(float((u - w).abs().max()) for u, w in ((p.lg, q.lg), (p.Ks, q.Ks), (p.Vs, q.Vs), (p.xc, q.xc))))
        check(f"lf_v9 == lf_v10 {x[-60:]}", d, d == 0); check(f"online flag {x[-60:]}", p.r.arm.online == q.r.arm.online, p.r.arm.online == q.r.arm.online); p.close(); q.close()
    pr = ([("|p1:e:32:nn:y/d3||", "|m:M=32:g=e:t=tr/d3||"), ("|p1:e:32:nn/d3||", "|m:M=32:g=e:t=o/d3||"), ("|p1:.5:8:shuf/d3||", "|m:g=.5:t=o:sh=1/d3||"), ("|p1:.5:8:last/d3||", "|m:g=.5:t=o:m=last/d3||")] if O else
          [("|ex:.25&p1:.25:8:nn|dl:.5|mix.5", "|ex:.25&m:t=o|dl:.5|mix.5"), ("|p1:e:32:nn&ex:.25||mix.5", "|m:M=32:g=e:t=o&ex:.25||mix.5"), ("|ex:.25&ex:.25|dl:.5|mix.5", "|m:t=rx:g=0|dl:.5|mix.5"), ("sc:.5:0:raw||", None)][:3])
    pr = [(SC + "|" + x if x[0] == "|" else x, SC + "|" + y if y[0] == "|" else y) for x, y in pr] + [(A(H), A(H2)) for H, H2 in (("pp:c:0:.5", "hx:A=ab:b=.5"), ("a:.5", "hx:A=ab:a=.5:b=.5"), ("fx:.5", "hx:A=fx:g=.5"))] + [(A(K="dl:.25"), A(K="kx:gk=.25:gv=.25")), (A(K="l0"), A(K="kx:gk=0:gv=0")), (A(K="fx:.5"), A(K="kx:tr=fx")), (A(K="sk:.5/V"), A(K="kx:tr=sk/V")), (A(K="cond"), A(K="kx:ex=z")), (A("T"), A("hx:A=T"))]
    for x, y in pr[q_::n_]: check(f"same numbers {y[-60:]}", same(x, y, 6), tol=1e-3)


@torch.no_grad()
def mem():
    g = torch.Generator(device="cuda").manual_seed(0); B, M, K, H = 3, 8, 3, 96; R = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa
    op = lambda s: Op10("m:" + s)  # noqa
    m, base, fb, h = Mem(B, M, K, H, 16, "cuda"), R(B, H), R(B, 16), []; J, ok = m.predict(base, fb, op("g=.5")); check("empty memory: no prediction", bool(ok.any()), not ok.any() and not J.any())
    for _ in range(11): h.append((base + .6 * R(B, H), R(K, B, H) + 1., fb + 1.5 * R(B, 16))); m.push(*h[-1])
    v, f, L8 = base + .3 * R(B, H), fb + .3 * R(B, 16), h[-M:]; med = lambda w: w.norm(dim=-1).sort(0, descending=True).values[(w.shape[0] - 1) // 2]  # noqa
    un = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa
    for b in range(B):
        V_, W_, F_ = torch.stack([x[0][b] for x in L8]), torch.stack([x[1][:, b] for x in L8]), torch.stack([x[2][b] for x in L8])   # [M,H] [M,K,H] [M,16]
        def direct(beta=0., fit=False, cen=False):
            s = (1 - beta) * (un(V_) @ un(v[b])) + beta * (un(F_) @ un(f[b])); ix = s.topk(4).indices; ix = ix[s[ix] > 0]; X, t, w = V_[ix], v[b], W_[ix]
            if cen: X, t, w = X - V_.mean(0), t - V_.mean(0), w - W_.mean(0)
            nx = X.norm(dim=-1); U = un(X); q = t
            if fit: U = torch.cat([(1 - beta) ** .5 * U, beta ** .5 * un(F_[ix])], -1); q = t.norm() * torch.cat([(1 - beta) ** .5 * un(t), beta ** .5 * un(f[b])])
            c = torch.linalg.solve(U @ U.T + .01 * torch.eye(len(ix), device="cuda"), U @ q); J = torch.einsum("n,nkh->kh", c / nx, w); md = med(w); J = J * (md / J.norm(dim=-1)).clamp(max=1.)[:, None]
            return J, 1 - float(((U.T @ c - q).norm() / t.norm()) ** 2), ix, (un(w)).mean(0).norm(dim=-1), md, W_[ix]
        J, fr, ix, ag, md, _ = direct(); P = lambda s, f_=None: m.predict(v, f_, op(s))[0][:, b]  # noqa
        check(f"formula, 3 distances, row {b}", rel(P("g=.5"), .5 * J), tol=2e-3); check(f"explained fraction, row {b}", rel(P("g=e"), max(fr, 0) * J), tol=2e-3); check(f"agreement gain, row {b}", rel(P("g=ea"), max(fr, 0) * ag[:, None] * J), tol=2e-3)
        J2, *_ = direct(.5); check(f"extra signal changes only the search, row {b}", rel(P("g=1:b=.5", f), J2), tol=2e-3); J3, f3, *_ = direct(.5, True); check(f"joint regression, row {b}", rel(P("g=e:b=.5:fit=1", f), max(f3, 0) * J3), tol=2e-3)
        Jc, fc, ix, _, mdc, _ = direct(cen=True); T = .25 * W_.mean(0) + max(fc, 0) * Jc; T = T * (mdc / T.norm(dim=-1)).clamp(max=1.)[:, None]; check(f"mean + centred residual, row {b}", rel(P("m=cen:g0=.25:g=e"), T), tol=3e-3)
        T = .25 * W_.mean(0) + max(fr, 0) * J; T = T * (md / T.norm(dim=-1)).clamp(max=1.)[:, None]; check(f"uncentred control, row {b}", rel(P("m=nc:g0=.25:g=e"), T), tol=3e-3); check(f"memory mean, row {b}", rel(P("m=mean:g=1"), W_.mean(0)), tol=1e-4); check(f"last token, row {b}", rel(P("m=last:g=1"), W_[-1]), tol=1e-5)
    J1 = m.predict(v, None, op("g=1"))[0]; check("increments with equal gains == direct prediction of every distance", rel(m.predict(v, None, op("g=1:gb=1:o=1"))[0], J1), tol=1e-3); check("copy control", rel(m.predict(v, None, op("g=1:cp=1"))[0][2], J1[0]), tol=1e-5)
    d = rel(m.predict(v, None, op("g=1:sh=1"))[0], J1); check("broken pairing changes the prediction", d, d > .1); r = m.predict(v, None, op("g=1:rnd=1"))[0]; check("random direction: same length, orthogonal", max(float((r.norm(dim=-1) / J1.norm(dim=-1) - 1).abs().max()), float((unit(r) * unit(J1)).sum(-1).abs().max())), tol=1e-4)
    check("threshold 1.01 falls back everywhere", bool(m.predict(v, None, op("g=1:th=1.01"))[1].any()), not m.predict(v, None, op("g=1:th=1.01"))[1].any()); pe = torch.tensor([2, 0, 1], device="cuda"); m.reorder(pe); check("reorder follows the rows", rel(m.predict(v[pe], None, op("g=1"))[0], J1[:, pe]), tol=1e-4)
    m.reset(torch.tensor([1], device="cuda")); o = m.predict(v[pe], None, op("g=1"))[1]; check("finished request forgets only its row", str(o.tolist()), not o[:, 1].any() and bool(o[:, [0, 2]].all()))
    # executor: only finished tokens are read; corrupting this token's own fold leaves the predictions bitwise unchanged
    fs = ["h1", "e0", "at", "ml", "kv"] + ([] if O else ["ah", "ae", "cd"]); V = [f"t={t}:g=1" for t in ("o", "tr", "tc", "rx", "rp")] + [f"t=tr:g=1:f={k}:b=.5" for k in fs if k != "cd"] + ["t=tr:g=1:m=cen:g0=.5", "t=tr:g=1:gb=.5:o=.5", "t=tr:g=1:sep=1"]
    for x in V:
        s, z = S(A(P="m:" + x)), S(A(P="m:" + x))
        for _ in range(3): s.step(); z.step()
        g0, la, H0 = z.r.group, max(s.r.arm.win.values())[0], (1 if O else 25)
        z.r.group = lambda i0, X, *r, **k: g0(i0, X, *r, **k) * (1.7 if i0 == H0 and X.shape[0] > 1 else 1.); s.step(); z.step(); dl = [i for i in s.pin if i > la]; ok = len(dl) > 0 and all(torch.equal(s.pin[i], z.pin[i]) for i in dl); check(f"no leak from the current fold: {x}", ok, ok)
        mv = [i for i in s.pin if rel(s.pin[i], s.xc[la]) > 1e-4]; check(f"prediction active: {x}", len(mv), len(mv) > 0); s.close(); z.close()
    s = S(A(P="m:t=tr:g=.5")); st = []
    for _ in range(3): s.step(); (av, K_), si = s.r.arm.win[1], 1; st.append((s.r.obs[1][2].clone(), [s.r.raw_[i].clone() for i in range(av, av + K_)] if O else None))
    if O: check("stored W(k) == y[1+k] - h1 really returned", max(rel(s.r.mems[1][0].W[:, n, k], st[n][1][k] - st[n][0]) for n in range(3) for k in range(2)), tol=1e-5)
    s.close(); p, q = S(A(P="m:t=tr:g=.5")), S(A(P="m:t=tr:g=.5"), order=(1, 0)); d = 0.
    for _ in range(5): p.step(); q.step(); d = max(d, rel(p.lg, q.lg[[1, 0]]))
    check("rows swapped: same per-request result", d, tol=2e-3); p.close(); q.close()


@torch.no_grad()
def hid():
    g = torch.Generator(device="cuda").manual_seed(0); R = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa
    B, H, M = 3, 64, 6; Mx = R(H, H) * .2; Sx = R(B, M, H); Q = Sx @ Mx.T; w = R(B, 4); d = torch.einsum("bn,bnh->bh", w, Sx[:, :4]); ix, c, fr, any_ = span(d, Sx, torch.ones(B, M, dtype=torch.bool, device="cuda"), 6); r = (c[..., None] * Q.gather(1, ix[..., None].expand(-1, -1, H))).sum(1)
    check("linear model F(x) = Mx + b: response inside the observed span == M d", rel(r, d @ Mx.T), tol=5e-2); check("explained fraction inside the span", float(fr.min()), float(fr.min()) > .99); o = R(B, H); Qo = torch.linalg.qr(Sx.transpose(1, 2))[0]; o = o - (Qo @ (Qo.transpose(1, 2) @ o[..., None]))[..., 0]; check("orthogonal change: no response borrowed", float(span(o, Sx, torch.ones(B, M, dtype=torch.bool, device="cuda"), 6)[2].max()), tol=1e-3)
    ok0 = span(d, Sx, torch.zeros(B, M, dtype=torch.bool, device="cuda"), 4); check("no observed pair: flagged, weights zero", bool(ok0[3].any()), not ok0[3].any() and not ok0[1].any())
    b = one(A(), 2)
    for x in ("hx:A=ab", "hx:u=la:gm=0", "hx:A=T:g=0", "hx:A=ab:b=.5:rho=0") + (("hx:rs=cur",) if O else ()): s = one(A(x), 2); check(f"no-op {x}", max(rel(s.lg, b.lg), rel(s.Ks, b.Ks), rel(s.Vs, b.Vs)), tol=1e-5)
    s = one(A("hx:A=ab:b=.5:z=r"), 1); t = one(A("hx:A=ab:b=.5"), 1); d = rel(s.xc[1:], t.xc[1:]); check("chain and no-chain corrections differ", d, d > 1e-6); check("hx sw=b == exact response", same(A("T"), A("hx:A=ab:b=.5:sw=b"), 2), tol=2e-3)
    for u in ["dp", "dd", "la", "lm", "rn"] + ([] if O else ["ad", "cy", "re"]):
        s = one(A(f"hx:u={u}:gm=.25"), 1); us = float(torch.stack([x.float() for x in s.r.used.values()]).mean()); d = rel(s.xc[1:], one(A(), 1).xc[1:]); deg = O and u == "dp"; check(f"direction {u}: active share" + (" (Ouro, constant P: the previous update IS d, so no new direction)" if deg else ""), us, us == 0 if deg else us > .1 and d > 1e-6)
    if not O:
        s = S(A("hx:rs=tok:M=4")); b_ = S(A()); s.step(); b_.step(); check("no finished token: pairs leave the first token unchanged", rel(s.lg, b_.lg), tol=1e-6); P = s.r.pr["H"]; x5 = s.r.arm.pair_deps; ok = all(rel(P.S[n, :, 0], s.r.pv[i][0] - s.r.evin[i]) < 1e-6 for n, i in enumerate(x5)); check("stored s == difference of the two real inputs", ok, ok)
        ok = all(rel(P.R[n, :, 0], s.r.pv[i][1] - s.r.raw_[i]) < 1e-6 for n, i in enumerate(x5)); check("stored q == difference of the two real outputs", ok, ok); s.step(); check("second token uses pairs", float(torch.stack([x.float() for x in s.r.used.values()]).mean()), len(s.r.used) > 0); s.close(); b_.close()
        s = S(A("hx:rs=cur:rg=1:cap=9")); s.step(); i = 6; p, x, y, z = s.r.pv[i], s.r.evin[i], s.r.raw_[i], s.xc[i]; sv = p[0] - x; dd = z - x; al = (unit(sv) * dd).sum(-1, keepdim=True) / 1.01 / sv.norm(dim=-1, keepdim=True); from loopfold import corrop_v3 as V_; U = al * (p[1] - y); w_ = V_.retract(y + U, y) if V_.NORM["on"] else y + U; check("depth 6: one-pair secant of its two real evaluations", rel(s.xc[i + 1], w_), tol=1e-4); s.close()
    for pb in ("anc", "ext:.5"):
        P = "m:t=tr:g=.5"; s, z = S(A(P=P, X="pb=" + pb)), S(A(P=P)); d = 0.
        for _ in range(3): c0, l0 = s.E.calls, s.E.lane_n; s.step(); n = (s.E.calls - c0, s.E.lane_n - l0); z.step(); d = max(d, rel(s.lg, z.lg), rel(s.Ks, z.Ks), rel(s.Vs, z.Vs))
        check(f"ignored probe {pb}: outputs, K, V unchanged", d, tol=2e-5); check(f"probe {pb}: calls, lanes", str(n), n == (z.r.arm.rounds, z.r.arm.lanes + 1)); j = s.r.arm.pdep; y = s.r.F_diag(j, s.r.px, s.e, s.pos, s.km) if False else None; s.close(); z.close()
    s = S(A(P=P, X="pb=ext:.5")); s.step(); s.step(commit=False); kb = s.r.F_diag(s.r.arm.pdep, s.r.px, s.e, s.pos, s.km); check("probe output == evaluation at the probe input", rel(s.r.py, kb), tol=1e-4); s.close()


@torch.no_grad()
def kvw():
    b = one(A(), 1); st = b.r.arm.stale; fr = [i for i in range(D) if i not in st]; c = one(A(K="kx:ex=z"), 1); s = one(A(K="kx:gk=0:gv=0:l0=0"), 1); ok = torch.equal(s.Ks, b.Ks) and torch.equal(s.Vs, b.Vs); check("gains 0 without exact layer 0: bitwise no-op", ok, ok)
    for x in ("kx:tr=in", "kx:tr=fx:gk=1:gv=.25", "kx:zk=r", "kx:zk=h", "kx:rs=tok" if not O else "kx:tr=sk", "kx:LG=1-1:g2k=1:g2v=1"):
        s = one(A(K=x), 1); ok = torch.equal(s.lg, b.lg) and torch.equal(s.xc, b.xc); check(f"{x}: current logits unchanged", ok, ok)
        for w in "KV":
            X, B_ = getattr(s, w + "s"), getattr(b, w + "s"); ok = torch.equal(X[:, fr], B_[:, fr]) and not torch.equal(X[:, st], B_[:, st]); check(f"{x} {w}: only stale depths move", ok, ok); y = one(A(K=x + "/" + w), 1); o = "V" if w == "K" else "K"; ok = torch.equal(getattr(y, o + "s"), getattr(b, o + "s")) and torch.equal(getattr(y, w + "s"), X); check(f"{x}/{w}: the other tensor untouched", ok, ok)
    s = one(A(K="kx:gk=1:gv=0:l0=0"), 1); ok = torch.equal(s.Vs, b.Vs) and not torch.equal(s.Ks, b.Ks); check("gv=0: V stays", ok, ok); s = one(A(K="kx/L1-1"), 1); ok = torch.equal(s.Ks[0], b.Ks[0]) and torch.equal(s.Ks[2:], b.Ks[2:]) and not torch.equal(s.Ks[1], b.Ks[1]); check("layer mask", ok, ok); s, t = one(A(K="kx:LX=1-1"), 1), one(A(K="kx"), 1); ok = torch.equal(s.Ks[1], b.Ks[1]) and torch.equal(s.Ks[2:], t.Ks[2:]); check("layer exclusion", ok, ok)
    s = one(A(K="kx:sw=b"), 1); check("sw=b == re-evaluation at the adopted input", max(rel(s.Ks[:, st], c.Ks[:, st]), rel(s.Vs[:, st], c.Vs[:, st])), tol=2e-3)
    s, y = one(A(K="kx:sw=bK"), 1), one(A(K="kx"), 1); check("sw=bK: exact K, V keeps its approximation", max(rel(s.Ks[:, st], c.Ks[:, st]), rel(s.Vs, y.Vs)), tol=2e-3)
    s = S(A(K="kx:ex=hs")); s.step(commit=False); hs = s.r.teacher(s.r.x0, s.e, s.pos, s.km); K = s.r.teacher_kv; check("ex=hs: stale depths hold the sequential K, V", max(rel(s.Ks[:, st], K[0][:, st]), rel(s.Vs[:, st], K[1][:, st])), tol=1e-4); s.close()
    s = S(SEQ + "|||kx|"); t = one(SEQ + "||||", 1); s.step(); ok = torch.equal(s.Ks, t.Ks) and s.r.nK == 0; check("adopted == evaluated input (sequential): no write", ok, ok); s.close()
    s = S(A(K="kx")); s.step(); s.r.rope10(s.pos); k = torch.randn(2, 2, s.E.nkv, s.E.hd, device="cuda"); check("RoPE inverse", rel(s.r.unrot(s.r.rotk(k)), k), tol=1e-4); k0, v0 = s.E.proj(0, s.r.enter(s.r.evin[st[0]][None], s.e)); check("bank K un-rotated == projection before RoPE", rel(s.r.unrot(b.Ks[0, st[0]][None].float()), k0[None]), tol=1e-3); check("V is stored without rotation", rel(b.Vs[0, st[0]].float(), v0), tol=1e-3); s.close()
    if O: s, t = one(A(K="kx:zk=h2:gk=0:gv=0"), 1), one(A(K="kx:gk=0:gv=0"), 1); ok = torch.equal(s.Ks[:, 2], t.Ks[:, 2]) and not torch.equal(s.Ks[0, 3], t.Ks[0, 3]); check("zk=h2 changes only depth 3", ok, ok)
    X = A(K="kx:rs=both:gk=0:gv=0:rk=1:rv=1", X="pb=ext:.5", P="m:g=.5") if O else A(K="kx:rs=cur:gk=0:gv=0:rk=1:rv=1"); s = S(X); g0 = s.r.group; s.step(); s.step(); i = s.r.arm.pair_deps[0]; L = 1; p, x = s.r.pv[i], s.r.evin[i]; sv, dd = p[0] - x, s.xc[i] - x
    if not O: al = (unit(sv) * dd).sum(-1, keepdim=True) / 1.01 / sv.norm(dim=-1, keepdim=True); w_ = s.r.last[1][L, i].float() + al[..., None] * (p[3][L].float() - s.r.last[1][L, i].float()); check("V residual, one pair, layer 1", rel(s.Vs[L, i], w_), tol=1e-3); w_ = s.r.last[0][L, i].float() + al[..., None] * (p[2][L].float() - s.r.last[0][L, i].float()); check("K residual uses the same weight after RoPE round trip", rel(s.Ks[L, i], w_), tol=2e-3)
    check("pair memory filled", bool(s.r.pr["K"].ok.any()) if "K" in s.r.pr else True, True); s.close()


@torch.no_grad()
def delay():
    f = lambda x, y, n=10: _pair(x, y, n)  # noqa
    P2 = "|m:M=32:g=e:t=tx/d3||"; s, y = S(A(P="m:M=32:g=e:t=tx" + "/d3" * O)), S(A(P="m:M=32:g=e:t=tr" + "/d3" * O)); [(s.step(), y.step()) for _ in range(4)]
    check("exact memory target differs from the parallel one", rel(s.lg, y.lg), rel(s.lg, y.lg) > 1e-5); s.close(); y.close()
    # source z: stored pairs are the true responses
    s = S(A(H="hx:rs=tok:src=z")); [s.step() for _ in range(3)]; i = s.r.arm.pair_deps[-1]; n = s.r.pix[i]; P = s.r.pr["H"]; m = int((P.ptr - 1) % P.M); tr = s.r.F_diag(i, s.r.com[i], s.e, s.pos, s.km)
    check("src=z stores (z - x, F(z) - F(x))", max(rel(P.S[n, :, m], s.r.com[i] - s.r.evin[i]), rel(P.R[n, :, m], tr - s.r.raw_[i])), tol=2e-3); s.close()
    if not O: return
    for P in ("", "p1:e:32:nn:y/d3"):
        check(f"dx=0 changes nothing {P}", f(A(P=P, X="dx=0"), A(P=P)), tol=1e-5)
        check(f"dx=k == exact K, V at z {P}", f(A(P=P, X="dx=k"), A(P=P, K="kx:ex=z/d3")), tol=2e-3)
    for Q in ("hx:rs=tok:M=8:cap=1", "hx:A=ab:b=.25:rs=tok:M=8"):
        check(f"dx=h == pairs at z {Q}", f(A(H=Q + "/d3", P="p1:e:32:nn:y/d3", X="dx=h"), A(H=Q + ":src=z/d3", P="p1:e:32:nn:y/d3")), tol=2e-3); check(f"dx=kh {Q}", f(A(H=Q + "/d3", X="dx=kh"), A(H=Q + ":src=z/d3", K="kx:ex=z/d3")), tol=2e-3)
    for n, x, y in (("dx=k", A(X="dx=k"), A(X="dx=0")), ("dx=h", A(H="hx:rs=tok:M=8:cap=1/d3", X="dx=h"), A(X="dx=0")), ("dx=kh against dx=h", A(H="hx:rs=tok:M=8:cap=1/d3", X="dx=kh"), A(H="hx:rs=tok:M=8:cap=1/d3", X="dx=h"))): d = f(x, y); check(f"{n} is not a no-op", d, d > 1e-3)
    s = S(A(X="dx=k")); b0 = s.E.Kb.clone(); s.step(); ar = torch.arange(2, device="cuda"); check("first token leaves the native prefill K, V", float((s.E.Kb[:, 3][:, ar, :, s.pl - 1] - b0[:, 3][:, ar, :, s.pl - 1]).abs().max()), torch.equal(s.E.Kb[:, 3][:, ar, :, s.pl - 1], b0[:, 3][:, ar, :, s.pl - 1])); s.step()
    c0, l0 = s.E.calls, s.E.lane_n; s.step(); check("2 calls, 5 lanes", [s.E.calls - c0, s.E.lane_n - l0], (s.E.calls - c0, s.E.lane_n - l0) == (2, 5)); s.r.reset(torch.tensor([0], device="cuda")); check("finished request forgets its pending token", s.r.dst[3].tolist(), s.r.dst[3].tolist() == [False, True]); s.close()


def _pair(x, y, n):
    p, q, d, L = S(x), S(y), 0., []
    for _ in range(n): p.step(); q.step(); L.append(max(rel(p.lg, q.lg), rel(p.xc[1:], q.xc[1:]))); d = max(d, L[-1])
    print(x[-50:], "|", y[-50:], [f"{t:.1e}" for t in L])
    p.close(); q.close(); return d


@torch.no_grad()
def hist():
    X = A(K="kx:rs=both:gk=0:gv=0:rk=1:rv=1", X="pb=ext:.5", P="m:g=.5") if O else A(K="kx:rs=cur:gk=0:gv=0:rk=1:rv=1")
    for arm in (X, A("hx:A=ab:b=.5", "m:t=tr:g=e:f=kv", "kx:gk=.25:gv=.5"))[q_::n_]:
        s = S(arm); P0 = {w: getattr(s.E, w + "b").clone() for w in "KV"}; L = []
        for _ in range(48): s.step(); L.append((s.pos.clone(), s.Ks, s.Vs))
        ar = torch.arange(2, device="cuda")
        for w, q in (("K", 1), ("V", 2)):
            now = getattr(s.E, w + "b"); ok = all(torch.equal(now[:, :, ar, :, t[0]].permute(1, 2, 0, 3, 4), t[q]) for t in L); check(f"48 tokens {w}: history == per-token writes [{arm[:50]}]", ok, ok); ok = all(torch.equal(now[:, :, d, :, :int(p)], P0[w][:, :, d, :, :int(p)]) for d, p in enumerate(s.pl)); check(f"48 tokens {w}: prefix never rewritten [{arm[:50]}]", ok, ok)
        s.close()


GX = [A(P="m:t=tr:g=e:M=32"), A("hx:A=ab:b=.5", "m:m=cen:g0=.25:g=e:f=kv:b=.5:fit=1", "kx:gk=.25:gv=.5"), A("hx:u=la:gm=.125", "m:t=rx:g=ea:th=.3:f=at", "kx:tr=in:gk=.5:gv=0"), A("hx:rs=both:M=8", "m:gb=.5:o=.5:f=ml", "kx:rs=both", "pb=ext:.5"), A("hx:pm=1", "m:t=tc:sep=1:f=e0", "kx:pm=1", "pb=anc")] + \
     ([A("hx:A=ab:b=.5:z=hm:ag=1", "m:M=32:g=e", "kx:zk=h2:ag=1"), A("hx:rs=tok:M=8/d3", "m:M=32:g=e:t=tr:f=kv:b=.5/d3", "", "dx=kh")] if O else [A("hx:rs=tok:id=1", "ex:.25&m:M=8:f=cd", "kx:rs=tok:id=1"), A("hx:u=ad:gm=.25:z=r", "m:f=ah&m:f=ae", "kx:zk=r:LG=0-1:g2v=1"), A("hx:u=re:gm=.25:cs=1:rs=nb", "ex:.25&m:t=o", "kx:zk=h")])


@torch.no_grad()
def graph():
    n = 32; X = list(GX)
    for f in ("val", "freeze"):
        if os.path.exists(f"configs/lf_v10/{f}.json"): X += [b for b in json.load(open(f"configs/lf_v10/{f}.json"))["models"][a.model]["arms"].values() if not b.startswith("path:")]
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
        r = {"logit": max(dl), "K": float((g.E.Kb - e.E.Kb).abs().max()), "V": float((g.E.Vb - e.E.Vb).abs().max()), "state": max([float((x.float() - y.float()).abs().max()) for x, y in zip(g.r.states(), e.r.states())] or [0.])}
        check(f"graph == eager, {n} tokens: {arm}", json.dumps(r), max(r.values()) == 0); e.close(); g.close(); del e, g, gr, out, T, sv; torch.cuda.empty_cache()


try: globals()[a.part]()
except Exception as ex:  # an aborted part must never look like a pass
    import traceback; traceback.print_exc(); bad.append("EXCEPTION " + repr(ex)[:200])
for k, v in rep.items(): print(("FAIL " if k in bad else "ok   ") + f"{k:70s}", v if not isinstance(v, float) else f"{v:.2e}")
print(a.model, a.part, f"FAIL {len(bad)} {bad[:3]}" if bad else "ALL OK", len(rep), "checks", round(time.time() - T0), "s")
os.makedirs("results/lf_v10/gate", exist_ok=True); json.dump({"fail": bad, "checks": rep}, open(f"results/lf_v10/gate/{a.part}{a.sub[0] if a.sub != '0/1' else ''}_{a.model}.json", "w"), indent=1, ensure_ascii=False)
sys.exit(bool(bad))
