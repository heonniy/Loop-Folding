"""lf_v14 gate on the real models: the lf_v12 checks run on the lf_v14 executor (parity: every frozen lf_v12 arm, lf_v12 == lf_v14 bitwise; causal and graph: --arms). python tests/lf_v14_checks.py --model M --part P [--sub q/n]     (FP32 fused, graph: BF16 triton)
  parity  every frozen lf_v10 arm: lf_v10 executor == lf_v11 executor, bitwise
  lane    one snapshot: every lane of the grouped call evaluated alone; calibrated P and H recomputed from the raw states with dense matrices
  path    p2 / p3 / K / gain-0 invariances of the plan (2.2-2), forbidden oracle calls raise in an online arm
  causal  changed future tokens leave everything up to the change identical; own requests are independent of batch size, order, padding, slot reset
  delay   dx=k|0 with recorded internals: lane 0 of the first call unchanged, delayed K, V == separate evaluation, drop == no lane, pending reset
  graph   eager vs replayed CUDA graph, 64 tokens: logits, NLL, K, V, every carried state
The coefficient file 'syn' holds random small factors for every feature, so all code paths are exercised before any fit exists."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int  # noqa
from loopfold import lf_v11_rig as R  # noqa
from loopfold.lf_v11_rig import Arm11, Rig11  # noqa
from loopfold import lf_v12_rig as R12  # noqa
from loopfold.lf_v12_rig import ALLOW, Arm12, Eng10, Rig12  # noqa
from loopfold.lf_v13_rig import Arm13, Rig13  # noqa
from loopfold import lf_v14_rig as R14
from loopfold.lf_v14_rig import Arm14, Rig14  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--part", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--sub", default="0/1"); ap.add_argument("--arms", default=""); a = ap.parse_args(); T0 = time.time()
G = a.part == "graph"; spec, model, tok = setup(a.model, "bf16" if G else "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"; ret, _ = load_prior(a.model, fam)
docs, _ = get_docs(tok, "sol", "cal", 6, 0, fam, 256, 80, "lf_v11"); rep, bad = {}, []; q_, n_ = map(int, a.sub.split("/")); H = Eng10 and None
SC, MX, KB = ("O13", "", "") if O else ("w8s4", "mix.5", "dl:.5"); LY = [len(model.model.layers if O else model.transformer.core_block) // 2]
A = lambda P="", Hh="", K=KB, X="": f"{SC}|{Hh}|{P}|{K}|{','.join(t for t in (MX, X) if t)}"  # noqa


def syn():
    f = f"{R.COEF}/{a.model}/syn.pt"; os.makedirs(os.path.dirname(f), exist_ok=True); h = model.config.hidden_size if O else model.config.n_embd; g = torch.Generator().manual_seed(1); rn = lambda *s: torch.randn(*s, generator=g)  # noqa
    ent = lambda fs, s, mean=True: dict(feats=fs, U=rn(h, 8) * s, V=rn(len(fs) * h, 8) / (len(fs) * h) ** .5, **(dict(mu=rn(h) * s, m=rn(len(fs), h) * .01) if mean else {}))  # noqa
    PF = ["v", "b", "x0", f"r{LY[0]}"] + (["pm3", "pm4"] if O else ["e", f"pm{D}"]); d = {"P": {f"{w}.{k}": ent(PF, .02) for w in "fl" for k in range(1, 8)}, "H": {f"{w}.{j}": ent(["d"] if j == 1 else ["d", "dr", "e1", "u"], .05, False) for w in "flc" for j in range(1, 8)}}
    d2 = {"H": {**{k: v for k, v in d["H"].items()}, "f.1": {**ent(["e1", "v", "b"], .05), "base": "p"}}}
    K1 = 3 if O else 8; wi = {1: K1} if O else {1: 8, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4, 7: 3}; T_ = {str(i): dict(feats=PF, m=rn(len(PF), h) * .01, V=rn(len(PF) * h, 8) / (len(PF) * h) ** .5, mu=rn(k, h) * .02, D=rn(k, h, 8) * .02) for i, k in wi.items()}
    G_ = {i: torch.linalg.solve(t["D"][0].T @ t["D"][0] + .01 * torch.eye(8), t["D"][0].T) for i, t in T_.items()}; [t.update(G=G_[i]) for i, t in T_.items()]; d3 = {"T": T_, "P": {f"{i}.{k + 1}": dict(feats=PF, m=t["m"], V=t["V"], mu=t["mu"][k], U=t["D"][k]) for i, t in T_.items() for k in range(len(t["mu"]) - 1)}, "H": {f"{i}.{k + 4 * (int(i) > 1)}": dict(feats=["nu"], V=G_[i].T, U=.5 * t["D"][k]) for i, t in T_.items() for k in range(1, len(t["mu"])) }}
    for n, x in (("syn", d), ("synp", d2), ("syt", d3)):
        q = f"{R.COEF}/{a.model}/{n}.pt"; t = f"{q}.{os.getpid()}"; torch.save(x, t); os.replace(t, q)


def check(n, v, ok=None, tol=None):
    if tol is not None: ok = v <= tol
    rep[n] = v if isinstance(v, (bool, int, str, list)) else float(v); print("ok  " if ok else "FAIL", n, rep[n], flush=True)
    if not ok: bad.append(n)


mx = lambda x, y: float((x.float() - y.float()).abs().max())  # noqa
rl = lambda x, y: float(((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-30)))  # noqa


class S:
    def __init__(s, arm, order=(0, 1), v10=False, pad=100, toks=None):
        s.docs = [docs[i] for i in order]; s.t = [list(t) for _, _, t in s.docs] if toks is None else toks; b = len(s.docs); T = max(len(p) for _, p, _ in s.docs) + pad; s.N = Engine(spec, model, B=b, T=T, D=D)
        for q in (s.N.Kpre, s.N.Vpre, s.N.Kcore, s.N.Vcore, s.N.Kpost, s.N.Vpost): q.zero_()
        s.E = Eng10(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="triton" if G else "fused"); st = []
        for d, (u, p, t) in enumerate(s.docs): s.N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(s.N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        s.pl = torch.tensor([len(p) for _, p, _ in s.docs], device="cuda"); copy_prefix(s.E, s.N, slice(0, b), int(s.pl.max())); s.st = torch.stack(st, 1)
        if not O: s.E.s0.copy_(s.N.s0)
        s.r = Rig13(s.E, Arm13("x=" + arm, D, a.model), ret, mem=s.st.clone()) if v10 else Rig14(s.E, Arm14("x=" + arm, D, a.model), ret, mem=s.st.clone()); s.k = 0

    def step(s, commit=True, km=None):
        ids = torch.tensor([t[s.k] for t in s.t], device="cuda"); pos = s.pl + s.k; km = km or int(pos.max()) + 1; s.h0, s.e, c = s.r.begin(ids, pos, km); s.pos, s.km = pos, km; q = s.r.run9(s.h0, s.e, pos, km); s.xc, s.pin = q["xc"], q["pin"]
        s.lg = s.r.readout(q["final"], c); assert torch.isfinite(s.lg).all(); s.Ks, s.Vs = s.E.Ks.clone(), s.E.Vs.clone()
        if commit: s.E.commit(pos=pos)
        s.k += 1; return s

    def run(s, n):
        for _ in range(n): s.step()
        return s

    def close(s): s.r.close(); s.E.close(); return s


FULLP, FULLH = "m:M=8:n=4:g=e:f=kv:b=.5:cal=syn", "hx:cal=syn"
P12, H12 = "m:M=8:n=4:g=e:f=kv:b=.5:nr=1:cal=syt:cp=.5+.5", "hx:A=ab:a=0:b=.25:cal=syt:cg=.5:fr=1:mq=.1:on=.25"
if a.part in ("causal", "graph", "delay") and a.tag == "_12": FULLP, FULLH = P12, H12


@torch.no_grad()
def parity():
    X = list(json.load(open("configs/lf_v13/waves/test.json"))["models"][a.model]["arms"].items()) + ([("G1p", G1P)] if a.model == "ouro26t" else [])
    for n, x in X[q_::n_]:
        if n in ("seq", "p03", "p013", "mix8", "mix13", "mix20"): continue
        p, q = S(x, v10=True), S(x); d = 0.
        for _ in range(5): p.step(); q.step(); d = max(d, mx(p.lg, q.lg), mx(p.Ks, q.Ks), mx(p.Vs, q.Vs), mx(p.xc, q.xc))
        check(f"lf_v13 == lf_v14 {n}", d, d == 0 and p.r.arm.online == q.r.arm.online); p.close(); q.close(); del p, q; torch.cuda.empty_cache()


@torch.no_grad()
def lane():
    N_ = R.V.NORM; rms = lambda t: (t.float() / torch.where(N_["g"].abs() > 1e-6 * N_["g"].abs().max(), N_["g"], 1e-6 * N_["g"].abs().max()) if N_["on"] else t).pow(2).mean(-1, keepdim=True).sqrt() if N_["on"] else t.norm(dim=-1, keepdim=True)  # noqa
    for tag, arm in (("chain", A(FULLP, FULLH)), ("base p", A(FULLP, "hx:cal=synp")), ("bounds + norm, orth + cal", A(FULLP + ":cg=.5+1:cp=.02+.03:gs=.5+1:tp=.05+.3:nr=1", "hx:A=ab:a=0:b=.5:cal=syn:cg=.7")), ("direction + cal", A(FULLP, "hx:u=dp:gm=.1:cal=syn"))):
        s = S(arm); s.run(3); r = s.r; W = []; r.tap = lambda c: W.append({k: (v.clone() if torch.is_tensor(v) else dict(v) if isinstance(v, dict) else v) for k, v in c.items()}); k = s.k; memk = {si: [t.clone() for t in m[0].state()] for si, m in r.mems.items()}; pm = r.mem.clone(); kv = r.kvf.clone(); s.step(); r.tap = None; C, CH = r.arm.cP[0]["P"], r.arm.cH["H"]; e1 = e2 = e3 = 0.
        for c in W:
            si, a_, w = c["si"], c["a"], c["W"]; X, Y, Z = c["X"], c["Y"], c["Z"]
            for j in range(w):
                keep = r._keep(); y = r.group(a_ + j, X[j][None], s.e, s.pos, s.km, oracle=True)[0]; r._put(keep); e1 = max(e1, rl(y, Y[j]))
            if si in r.arm.win:
                av, K = r.arm.win[si]; t = "f" if si == min(r.arm.win) else "l"; st = {**c["com"], **c["tail"]}; ph = {"v": st[av] - st[av - 1], "b": st[av], "x0": c["h0"], "e": None if O else s.e[:, 0].float(), "kv": kv}
                for i in range(D + 1): ph[f"pm{i}"] = pm[i]
                for l in LY: ph[f"r{l}"] = r.rec0.r[l][:len(s.docs), 0].float()
                m = r.mems[si][0]; now = m.state(); on = None
                for x, y in zip(now, memk[si]): x_ = x.clone(); x.copy_(y); y.copy_(x_)        # memory as it was before this token
                J, ok = m.predict(ph["v"], ph["kv"], r.arm.p9[0 if t == "f" else 1])
                for x, y in zip(now, memk[si]): x.copy_(y)
                for q in range(K):
                    cc = C[f"{t}.{q + 1}"]; M = cc["U"] @ cc["V"].T; c1 = cc["mu"] + (torch.cat([ph[f] for f in cc["feats"]], -1) - cc["m"].flatten()) @ M.T; j1 = torch.where(ok[q][:, None], J[q], 0.); nv = ph["v"].norm(dim=-1, keepdim=True)
                    if "bounds" in tag: z_ = min(q, 1); sh = lambda x, m_: torch.where(x.norm(dim=-1, keepdim=True) > m_, x / x.norm(dim=-1, keepdim=True) * m_, x); c1 = sh((.5, 1.)[z_] * c1, (.02, .03)[z_] * nv) + (.5, 1.)[z_] * j1; j1 = 0.; c1 = sh(c1, (.05, .3)[z_] * nv); w_ = st[av] + c1; c1 = w_ * rms(st[av]) / rms(w_) - st[av]  # noqa
                    want = st[av] + c1 + j1; e2 = max(e2, rl(X[av + q + 1 - a_], want))
            t = "c" if si not in r.arm.win else "f" if si == min(r.arm.win) else "l"; Zn = {1: Y[0]}
            for j in range(1, w):
                cc = CH[f"{t}.{j}"]; F = {"d": Zn[j] - X[j], "dr": Y[j - 1] - X[j], "e1": Y[0] - X[1], "u": Y[j] - X[j]}
                if cc.get("base") == "p" or "v" in cc["feats"]: F.update(v=ph["v"], b=ph["b"])
                f = torch.cat([F[q] for q in cc["feats"]], -1); f = f - cc["m"].flatten() if "m" in cc else f; U_ = f @ (cc["U"] @ cc["V"].T).T + cc.get("mu", 0.); dd_, uu_ = Zn[j] - X[j], Y[j] - X[j]
                if "orth" in tag: U_ = .7 * U_ + .5 * (dd_ - (dd_ * uu_).sum(-1, keepdim=True) / uu_.pow(2).sum(-1, keepdim=True) * uu_)
                if "direction" in tag: Q_ = torch.linalg.qr(torch.stack([dd_, uu_], -1).double())[0]; w_ = (Y[j - 1] - X[j - 1]).double(); w_ = w_ - (Q_ @ (Q_.transpose(1, 2) @ w_[..., None]))[..., 0]; U_ = U_ + (.1 * dd_.norm(dim=-1, keepdim=True) * w_ / w_.norm(dim=-1, keepdim=True)).float()
                Zn[j + 1] = (X[j + 1] if cc.get("base") == "p" else Y[j]) + U_; e3 = max(e3, rl(Z[j + 1], Zn[j + 1]))
        check(f"{tag}: grouped lanes == lanes alone", e1, tol=2e-4); check(f"{tag}: P inputs == dense recomputation", e2, tol=2e-5); check(f"{tag}: H outputs == dense recomputation", e3, tol=2e-5); s.close(); del s, r; torch.cuda.empty_cache()


@torch.no_grad()
def path():
    def st(arm, n=1, warm=2):
        s = S(arm); return s.run(warm + n).close()
    def snap(arms):
        """every arm evaluated on ONE token of one shared snapshot (history of arm 0)"""
        s = S(arms[0]).run(3); out = []; base = [t.clone() for t in s.r.states()]; mem = s.r.mem.clone()
        for x in arms:
            r = Rig12(s.E, Arm12("x=" + x, D, a.model), ret, mem=mem.clone())
            if [t.shape for t in r.states()[1:]] == [t.shape for t in base[1:]]:
                for u, v in zip(r.states(), base): u.copy_(v)
            ids = torch.tensor([t[s.k] for t in s.t], device="cuda"); pos = s.pl + s.k; km = int(pos.max()) + 1; h0, e, c = r.begin(ids, pos, km); q = r.run9(h0, e, pos, km); out.append((r.readout(q["final"], c), s.E.Ks.clone(), s.E.Vs.clone(), q["xc"])); r.close()
        s.close(); return out
    off = "m:M=1:off=1:cal=syn"
    if O:
        b, p2, p3, p23 = snap([A(off + ":cg=0"), A(off + "/d2"), A(off + "/d3"), A(off + "/d2,3")]); check("H off, p3 fixed: p2 leaves the logits bitwise unchanged", mx(b[0], p2[0]) + mx(p3[0], p23[0]), mx(b[0], p2[0]) + mx(p3[0], p23[0]) == 0); check("p2 changes bank 2 only", [mx(b[1][:, i], p2[1][:, i]) > 0 for i in range(4)], [mx(b[1][:, i], p2[1][:, i]) > 0 for i in range(4)] == [False, False, True, False])
        check("p3 changes the logits", mx(b[0], p3[0]), mx(b[0], p3[0]) > 0); h1, h2 = snap([A(off + "/d3", FULLH), A(off + "/d2,3", FULLH)]); check("H on: p2 changes the logits", mx(h1[0], h2[0]), mx(h1[0], h2[0]) > 0)
    x = snap([A(off, FULLH, ""), A(off, FULLH, "dl:.5"), A(off, FULLH + ":cg=0", ""), A(off, "", ""), A(off + ":cg=0", "", ""), A("cl", "", "")]); check("K write leaves the logits unchanged, changes K, V", mx(x[0][0], x[1][0]), mx(x[0][0], x[1][0]) == 0 and mx(x[0][1], x[1][1]) > 0); check("H gain 0 == OFF", mx(x[2][0], x[3][0]), mx(x[2][0], x[3][0]) == 0); check("H on changes the logits", mx(x[0][0], x[3][0]), mx(x[0][0], x[3][0]) > 0); check("P gain 0 == copy of the last available state", mx(x[4][0], x[5][0]), mx(x[4][0], x[5][0]) == 0)
    s = S(A(FULLP, FULLH)); raised = []
    for nm in ("teacher", "F_diag"):
        def boom(*z, **k): raise RuntimeError("oracle access")
        setattr(s.r, nm, boom)
    s.run(3); check("online arm never touches teacher / F_diag", s.r.nF_oracle, s.r.nF_oracle == 0 and s.r.arm.online); s.close(); s = S(A("or:h")); s.r.teacher = boom
    try: s.step()
    except RuntimeError: raised.append(1)
    check("the fence detects an oracle arm", len(raised), len(raised) == 1 and not s.r.arm.online); s.close()


@torch.no_grad()
def causal():
    arm = a.arms or A(FULLP, FULLH); n = 14; s = S(arm); L = [s.step().lg.clone() for _ in range(n)]; s.close(); t2 = [t[:8] + [(x + 17) % 5000 for x in t[8:]] for t in s.t]; q = S(arm, toks=t2); M = [q.step().lg.clone() for _ in range(n)]; q.close()
    check("future tokens: earlier logits identical, later ones differ", [i for i in range(n) if mx(L[i], M[i]) > 0][:1], [i for i in range(n) if mx(L[i], M[i]) > 0][:1] == [8])
    for order, tag in (((0,), "B=1"), ((1, 0), "swapped"), ((0, 3, 4), "B=3, other padding")):
        q = S(arm, order=order); c = order.index(0); e = 0.
        for i in range(n): q.step(); e = max(e, mx(torch.log_softmax(q.lg[c], -1).exp(), torch.log_softmax(L[i][0], -1).exp()))
        check(f"request 0 alone == in the batch: {tag}", e, tol=2e-3); q.close()
    p = S(arm).run(10); r = p.r; keep = [t.clone() for t in r.states()]; perm = torch.tensor([1, 0], device="cuda"); r.reorder(perm); ok = all(torch.equal(x, y) if x.numel() == 1 else (torch.equal(x[:, perm], y) if x.shape[0] == D + 1 else torch.equal(x[perm], y)) for x, y in zip(r.states(), keep)); check("reorder moves every carried state", ok, ok)
    v0 = [m[0].ok.sum(1).tolist() for m in r.mems.values()]; r.reset([0]); v = [m[0].ok.sum(1).tolist() for m in r.mems.values()]; check("partial reset clears one request only [before, after] per memory", [v0, v], all(y[0] == 0 and y[1] == x[1] for x, y in zip(v0, v)) and min(v0[0]) > 0);      # a window with off=1 keeps no history, so its counts are 0 before and after
    J, k = r.mems[min(r.mems)][0].predict(torch.randn(2, r.H, device="cuda"), torch.randn(2, 64, device="cuda"), r.arm.p9[0]); check("a reset request has no neighbours", k[:, 0].any().item(), not k[:, 0].any()); p.close()


@torch.no_grad()
def delay():
    if not O: return check("delay is an Ouro path", True, True)
    P = "m:M=8:n=4:g=e:f=kv:b=.5:cal=syn"; w, d0, no = S(A(P, FULLH, X="dx=k")), S(A(P, FULLH, X="dx=0")), S(A(P, FULLH)); e = f = 0.; prev = None
    for k in range(12):
        no.step(); d0.step(); f = max(f, rl(d0.lg, no.lg), rl(d0.Ks, no.Ks)); rr = [x.r.rec0.r[LY[0]][:2] for x in (d0, no)]; f = max(f, rl(*rr))
        w.step()
        if prev is not None:      # what the lane wrote == F_3 at the previous token's adopted input, evaluated alone at its own position on the history before it
            x, pos, km, bk = prev; g = S.__new__(S); E = w.E; cur = (E.Kb.clone(), E.Vb.clone()); ar = torch.arange(2, device="cuda"); got = E.Kb[:, 3, ar, :, pos].clone(), E.Vb[:, 3, ar, :, pos].clone(); keep = w.r._keep(); w.r.group(3, x[None], None, pos, km, oracle=True); new = E.Ks[:, 3].permute(1, 0, 2, 3).clone(), E.Vs[:, 3].permute(1, 0, 2, 3).clone(); w.r._put(keep); e = max(e, rl(got[0], new[0]), rl(got[1], new[1]))
        prev = (w.xc[3].clone(), w.pos.clone(), w.km, None)
    check("delayed K, V == separate evaluation at the adopted input, previous position", e, tol=3e-4); check("computed and dropped lane == no lane (logits, K, recorded internals)", f, tol=3e-4)
    w.r.reset([0]); check("pending reset per request", w.r.dst[3].tolist(), w.r.dst[3].tolist() == [False, True]); bk = w.E.Kb[:, 3, 0].clone(); w.step(commit=False); check("a reset request's previous position is not overwritten", mx(bk, w.E.Kb[:, 3, 0]), mx(bk, w.E.Kb[:, 3, 0]) == 0); check("calls and lanes", [w.r.nF, w.r.lane_evals], w.r.nF == 2 * w.k and w.r.lane_evals == 5 * w.k); [x.close() for x in (w, d0, no)]


@torch.no_grad()
def graph():
    X = [x for x in a.arms.split(";") if x] or [A(FULLP, FULLH), A("m:M=1:off=1:cal=syn", "hx:cal=synp", KB), A("m:M=8:sv=1:f=pv:b=.25", ""), A(f"m:M=8:t=tc:cal=syn:gs=.5+1:f=r{LY[0]}", "hx:A=ab:b=.25:cal=syn:cc=.5")] + ([A("m:M=8:cal=syn", FULLH, X="dx=k")] if O else [A("m:M=1:off=1:fx=.25&m:M=8:cal=syn")])
    for x in X[q_::n_]:
        n, W = 64, 6; p, q = S(x, pad=n + W + 272), S(x, pad=n + W + 272); kb = ((int(p.pl.max()) + n + W + 1 + 255) // 256) * 256; assert kb <= p.E.Kb.shape[-2] and kb <= p.N.Kpre.shape[-2], (kb, p.E.Kb.shape)      # the static length must fit the caches
        for s in (p, q): s.r.static = True; [s.step(km=kb) for _ in range(W)]
        E, r = q.E, q.r; tk, ps, k0 = torch.zeros(2, dtype=torch.long, device="cuda"), torch.zeros(2, dtype=torch.long, device="cuda"), q.k; sv = [t.clone() for t in r.states()] + [E.Kb.clone(), E.Vb.clone(), E.Kpost.clone(), E.Vpost.clone()]
        def f(): h0, e, c = r.begin(tk, ps, kb); z = r.run9(h0, e, ps, kb); lg = r.readout(z["final"], c); E.commit(pos=ps); return lg  # noqa
        def back(): [t.copy_(v) for t, v in zip(r.states() + [E.Kb, E.Vb, E.Kpost, E.Vpost], sv)]  # noqa
        tk.copy_(torch.tensor([t[k0] for t in q.t])), ps.copy_(q.pl + k0); f(); back(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): lg = f()
        back(); d = [0.] * 5; m = 0
        while m < n and all(p.k + 1 < len(t) for t in p.t):
            tk.copy_(torch.tensor([t[p.k] for t in p.t])), ps.copy_(p.pl + p.k); nx = torch.tensor([t[p.k + 1] for t in p.t], device="cuda")[:, None]; g.replay(); torch.cuda.synchronize(); p.step(km=kb); nl = lambda z: torch.log_softmax(z.float(), -1).gather(-1, nx)  # noqa
            d = [max(u, v) for u, v in zip(d, (mx(lg, p.lg), mx(nl(lg), nl(p.lg)), mx(E.Ks, p.Ks), mx(E.Vs, p.Vs), max(mx(u, v) for u, v in zip(r.states(), p.r.states()))))]; m += 1
        check(f"graph == eager, {m} tokens x 2: {x[:110]}", d, m * 2 >= 64 and max(d) == 0); p.close(); q.close(); del p, q, g, E, r; torch.cuda.empty_cache()


def bank():
    """audit A4 (information, no pass / fail): what dl:.25 really leaves in each bank, with and without the delayed write. First position (identical history) and mean over 16 own-history positions"""
    PP, n, S_ = {"ouro14t": "p1:e:32:nn:y/d3", "ouro26t": "p1:e:32:nn/d3"}[a.model], 17, {}
    for k in ("", "dl:.25"):
        for x in ("", "dx=0", "dx=k"):
            s = S(f"O13||{PP}|{k}|{x}"); [s.step() for _ in range(n)]; f = lambda T: torch.stack([T[:, :, b, :, s.pl[b]:s.pl[b] + n - 1] for b in range(2)], 2).float().transpose(0, 1).cpu(); S_[k, x] = (f(s.E.Kb), f(s.E.Vb)); s.close()  # noqa   [bank, layer, B, heads, token, dim]
    r = lambda u, v, t: [round(float(((u[b][:, :, :, t] - v[b][:, :, :, t]).norm() / v[b][:, :, :, t].norm())), 4) for b in range(D)]  # noqa
    for nm, u, v in (("dl vs none, no delay", ("dl:.25", ""), ("", "")), ("dl vs none, delayed write", ("dl:.25", "dx=k"), ("", "dx=k")), ("delayed write vs none, K none", ("", "dx=k"), ("", "")), ("computed and dropped vs none", ("", "dx=0"), ("", ""))):
        for q, kv in enumerate("KV"): print(f"{nm:32s} {kv} banks 0-3: first token {r(S_[u][q], S_[v][q], slice(0, 1))}  own history {r(S_[u][q], S_[v][q], slice(0, n - 1))}", flush=True); rep[f"{nm} {kv}"] = [r(S_[u][q], S_[v][q], slice(0, 1)), r(S_[u][q], S_[v][q], slice(0, n - 1))]


@torch.no_grad()
def v12():
    """the new terms on the real model: every term recomputed from the raw states of one token"""
    base = A(P12, "hx:cal=syt"); s = S(base).run(4); W = []; s.r.tap = lambda c: W.append({k: (v.clone() if torch.is_tensor(v) else dict(v) if isinstance(v, dict) else v) for k, v in c.items()}); pm = s.r.mem.clone(); s.step(); r = s.r; r.tap = None; T_ = r.arm.T; e = f = 0.
    for c in W:
        si = c["si"]
        if si not in r.arm.win: continue
        av, K = r.arm.win[si]; st = {**c["com"], **c["tail"]}; ph = {"v": st[av] - st[av - 1], "b": st[av], "x0": c["h0"], "e": None if O else s.e[:, 0].float(), **{f"pm{i}": pm[i] for i in range(D + 1)}, **{f"r{l}": r.rec0.r[l][:len(s.docs), 0].float() for l in LY}}; t = T_[str(si)]
        am = (torch.cat([ph[q] for q in t["feats"]], -1) - t["m"].flatten()).double() @ t["V"].double(); q = [st[av].double() + t["mu"][k].double() + am @ t["D"][k].double().T for k in range(len(t["mu"]))]; nu = c["Y"][av - c["a"]].double() - q[0]; L = t["D"][0].double(); da = torch.linalg.solve(L.T @ L + .01 * torch.eye(8, device="cuda", dtype=torch.float64), L.T @ nu.T).T
        for k in range(1, len(t["mu"])):
            j = av - c["a"] + k
            if f"{si}.{j}" in r.arm.cH["H"]: e = max(e, rl(c["Z"][j + 1] - c["Y"][j], .5 * da @ t["D"][k].double().T))
    check("SHARED: executed term == normal equations in FP64 from the raw states", e, tol=2e-3); s.close(); del s, r; torch.cuda.empty_cache()
    def one(arms):
        s = S(arms[0]).run(5); out = []; base_ = [t.clone() for t in s.r.states()]; mem = s.r.mem.clone()
        for x in arms:
            r = Rig12(s.E, Arm12("x=" + x, D, a.model), ret, mem=mem.clone()); assert [t.shape for t in r.states()] == [t.shape for t in base_], x
            for u, v in zip(r.states(), base_): u.copy_(v)
            ids = torch.tensor([t[s.k] for t in s.t], device="cuda"); pos = s.pl + s.k; km = int(pos.max()) + 1; h0, e_, c = r.begin(ids, pos, km); q = r.run9(h0, e_, pos, km); out.append((r.readout(q["final"], c), s.E.Ks.clone(), {k: v.clone() for k, v in q["pin"].items()}, r.nF)); r.close()
        s.close(); return out
    X = one([A(P12, h) for h in ("hx:cal=syt:cg=0:on=0", "hx:cal=syt:cg=.5:on=0", "hx:cal=syt:cg=0:on=.5", "hx:cal=syt:cg=0:on=.5:op=1", "hx:cal=syt:cg=0:mq=.2:on=0", "hx:cal=syt:cg=0:mq=.2:mw=o:on=0")]); Z = one([A(P12, "hx:cg=0:cal=syt"), A(P12)]); check("eta 0 == H off", mx(Z[0][0], Z[1][0]), mx(Z[0][0], Z[1][0]) == 0)
    d = [mx(x[0], X[0][0]) for x in X[1:]]; check("every term changes the logits", d, all(v > 0 for v in d)); check("correspondence control differs", mx(X[2][0], X[3][0]), mx(X[2][0], X[3][0]) > 0); check("H never changes the inputs of the same call", max(mx(x[2][i], X[0][2][i]) for x in X for i in (x[2] if O else (2, 3))), all(mx(x[2][i], X[0][2][i]) == 0 for x in X for i in (x[2] if O else (2, 3)))); check("no extra backbone call", [x[3] for x in X], len({x[3] for x in X}) == 1)


@torch.no_grad()
def q():
    """large-sample P (rf / wide feature sets): the inputs handed to the backbone == b + mu + U V'(phi - m) in FP64 from the raw states of that token; the random map is reproduced from its seed"""
    from loopfold.lf_v11_rig import coef
    from loopfold.lf_v12_rig import COEF12, RF, SGN
    for key in ("Qox", "Qrx") + (() if O else ("QAx",)) + tuple(k for k in ("Qrxg", "QAxg") if os.path.exists(f"{COEF12}/{a.model}/{k}.pt")):
        p_ = f"m:M=32:n=8:g=e:t=tr:f=kv:b=.5:cal={key}:cg=1:off=1" + (":sg=.3+.3+.2" if key[-1] == "g" else ""); s = S(("O13||" + p_ + "||") if O else f"w8s4||{p_}&m:M=8|dl:.5|mix0.5").run(4); W = []
        s.r.tap = lambda c: W.append({k: (v.clone() if torch.is_tensor(v) else dict(v) if isinstance(v, dict) else v) for k, v in c.items()}); pm = s.r.mem.clone(); s.step(); r = s.r; r.tap = None; si = min(r.arm.win); av, K = r.arm.win[si]; c = [c for c in W if c["si"] == si][0]; C = coef(a.model, key)[0]["P"]; st = {**c["com"], **c["tail"]}
        v, b = (st[av] - st[av - 1]).double(), st[av].double(); u = torch.cat([z / z.norm(dim=-1, keepdim=True) for z in (v, b, pm[D].double())], -1); M = torch.randn(u.shape[1], RF, generator=torch.Generator().manual_seed(12)).cuda().double() / 3 ** .5
        ph = {"v": v, "b": b, "e": None if O else s.e[:, 0].double(), "rf": v.norm(dim=-1, keepdim=True) * (u @ M).clamp_min(0), **{f"pm{i}": pm[i].double() for i in range(D + 1)}, **{f"r{l}": r.rec0.r[l][:len(s.docs), 0].double() for l in C["1.1"]["feats"] and [int(f[1:]) for f in C["1.1"]["feats"] if f[0] == "r" and f != "rf"]}}; e = 0.
        for k in range(1, K + 1):
            j = av + k - c["a"] - 0
            if j >= len(c["X"]): continue
            w = C[f"1.{k}"]; x = b + (torch.cat([ph[f] for f in w["feats"]], -1) - w["m"].double()) @ w["V"].double() @ w["U"].double().T + w["mu"].double()
            if key[-1] == "g":      # the gate, written out: .2 + .8 clip((rho - .3) / .3)
                z, g = x - b, pm[D].double() - b; n = lambda t: t.norm(dim=-1); cs = lambda s_, t: (s_ * t).sum(-1) / n(s_) / n(t); q_ = coef(a.model, key)[0]["SG"][f"1.{k}"]; u_ = torch.stack([n(z) / n(v), cs(z, v), cs(z, b), cs(z, g), (n(v) / n(b)).log(), cs(v, b), cs(b, pm[D].double()), (n(g) / n(b)).log()], -1); assert len(SGN) == u_.shape[1]  # noqa
                ns = torch.exp((u_ - q_["m"].double()) / q_["sd"].double() @ q_["lognoise"][:-1].double() + q_["lognoise"][-1]); sn = (n(z) / n(v)) ** 2; x = b + z * (.2 + .8 * ((sn / (sn + ns) - .3) / .3).clamp(0, 1))[:, None]
            e = max(e, rl(c["X"][j], x))
        check(f"{key}: executed input == FP64 formula", e, tol=1e-3); s.close(); del s, r; torch.cuda.empty_cache()


def ql():
    """large-sample P of Huginn's LATER windows: every executed input of every later window == b + g (mu + U V'(phi - m)) in FP64 from the raw states of that token"""
    from loopfold.lf_v11_rig import coef
    assert not O; C = coef(a.model, "QLx")[0]["P"]
    s = S("w8s4||m:M=32:n=8:g=e:t=tr:f=kv:b=.25:cal=Qax:cg=.75:off=1&m:M=1:off=1:cal=QLx:cg=.75|dl:.5|mix0.5").run(4); W = []; r = s.r
    r.tap = lambda c: W.append({k: (v.clone() if torch.is_tensor(v) else dict(v) if isinstance(v, dict) else v) for k, v in c.items()}); pm = r.mem.clone(); s.step(); r.tap = None; w1 = min(r.arm.win); seen = 0
    for si, (av, K) in sorted(r.arm.win.items()):
        if si == w1: continue
        c = [c for c in W if c["si"] == si][0]; st = {**c["com"], **c["tail"]}; b = st[av].double(); e = 0.
        ph = {"v": b - st[av - 1].double(), "v2": st[av - 1].double() - st[av - 2].double(), "b": b, "e": s.e[:, 0].double(), f"pm{D}": pm[D].double()}
        for k in range(1, K + 1):
            j = av + k - c["a"]
            if j >= len(c["X"]): continue
            w = C[f"{si}.{k}"]; x = b + .75 * ((torch.cat([ph[f] for f in w["feats"]], -1) - w["m"].double().reshape(-1)) @ w["V"].double() @ w["U"].double().T + w["mu"].double()); e = max(e, rl(c["X"][j], x)); seen += 1
        check(f"QLx window {si}: executed input == FP64 formula", e, tol=1e-3)
    check("QLx: every later window was compared", float(seen), ok=seen >= 2 * (len(r.arm.win) - 1)); s.close()



W13 = json.load(open("configs/lf_v13/waves/test.json"))["models"]; G1P = json.load(open("configs/lf_v13/waves/val.json"))["models"].get("ouro26t", {}).get("arms", {}).get("G1p", "")
CH = {"ouro14t": W13["ouro14t"]["arms"]["G1d3"], "ouro26t": G1P}.get(a.model, W13["huginn"]["arms"]["l23_s"])


def key(s, add="", mod="", k=None):
    p = s.split("|"); p[1] += (":" if "~" in p[1] else "~") + add if add else ""; p[3] = p[3] if k is None else k; p[4] = ",".join(t for t in (p[4], mod) if t); return "|".join(p)  # noqa


@torch.no_grad()
def route():
    """lf_v14: the three consumers of the middle state are independent; the delayed lane writes exactly the chosen state; the K/V map touches K, V only"""
    def pair(x, y, n=6):
        p, q = S(x), S(y); d = dict(lg=[], K=[], xc3=[], mem=[], p3=[])
        for _ in range(n): p.step(); q.step(); d["lg"].append(mx(p.lg, q.lg)); d["K"].append(mx(p.Ks, q.Ks) + mx(p.Vs, q.Vs)); d["xc3"].append(mx(p.xc[3], q.xc[3])); d["mem"].append(mx(p.r.mem, q.r.mem)); d["p3"].append(max(mx(p.pin[i], q.pin[i]) for i in p.pin))
        p.close(); q.close(); return d
    if O:
        for nm, x, y, want in (("sk=y:sp=y == the frozen string", CH, key(CH, "sk=y:sp=y"), "same"), ("sk alone without any K rewrite changes nothing", key(CH, "", k=""), key(CH, "sk=z:sp=y", k=""), "same"), ("sk moves the projection rewrite dl (first token equal)", key(CH, "sk=y:sp=y", k="dl:.25"), key(CH, "sk=z:sp=y", k="dl:.25"), "later"), ("sp alone changes P only (current logits of token 0 equal)", key(CH, "sk=y:sp=y"), key(CH, "sk=y:sp=z"), "later"), ("sk with the delayed lane: token 0 and 1 inputs equal, later logits differ", key(CH, "sk=y", "dx=k"), key(CH, "sk=z", "dx=k"), "later"), ("lk=0 changes the current output", key(CH, "sk=z", "dx=k"), key(CH, "lk=0:sk=z", "dx=k"), "now")):
            d = pair(x, y); ok = (max(d["lg"] + d["K"]) == 0) if want == "same" else (d["lg"][0] == 0 and max(d["lg"][1:]) > 0) if want == "later" else d["lg"][0] > 0; check("route: " + nm, [round(v, 6) for v in d["lg"]], ok)
        for sk in "yz":      # what the lane wrote at t + 1 == F_3(s_K) alone at position t on the history before it; the same bank by the immediate re-run
            w = S(key(CH, f"sk={sk}:sp=y", "dx=k")); e = g = 0.; prev = None
            for k in range(8):
                w.step(); xy = w.r.xy_[1]; sK = {"y": xy[1][1], "z": w.r.z3_}[sk].clone(); g = max(g, mx(w.r.dst[2], sK))
                if prev is not None:
                    x, pos, km = prev; E = w.E; ar = torch.arange(2, device="cuda"); got = E.Kb[:, 3, ar, :, pos].clone(), E.Vb[:, 3, ar, :, pos].clone(); keep = w.r._keep(); w.r.group(3, x[None], None, pos, km, oracle=True); new = E.Ks[:, 3].permute(1, 0, 2, 3).clone(), E.Vs[:, 3].permute(1, 0, 2, 3).clone(); w.r._put(keep); e = max(e, rl(got[0], new[0]), rl(got[1], new[1]))
                prev = (sK, w.pos.clone(), w.km)
            check(f"route: the pending input is s_K={sk}", g, g == 0); check(f"route: delayed bank 3 == F_3(s_K={sk}) alone", e, tol=3e-4); w.close()
        a_, b_ = S(key(CH, "sk=z:sp=y", "dx=k")), S(key(CH, "sk=z:sp=y", k="kx:ex=z/d3")); lo = []
        for _ in range(8): a_.step(); b_.step(); lo.append(mx(torch.log_softmax(a_.lg, -1).exp(), torch.log_softmax(b_.lg, -1).exp()))
        check("route: delayed rewrite == immediate rewrite of the same input (probabilities)", lo, max(lo) < (.03 if not G else .2) and lo[0] <= 1e-4 + (.03 if G else 0)); a_.close(); b_.close()
        d0, no = S(key(CH, "", "dx=0")), S(CH); f = 0.
        for _ in range(8): d0.step(); no.step(); f = max(f, rl(d0.lg, no.lg), *(rl(d0.pin[i], no.pin[i]) for i in no.pin))
        check("route: computed and dropped lane leaves P inputs and logits", f, tol=5e-3); d0.close(); no.close()
    g = torch.Generator().manual_seed(3); KFT = ["d", "x"] + (["la", "lm"] if O else []); E0 = S(CH); st_ = E0.r.arm.stale; given = [2, 3] if O else [st_[0], st_[len(st_) // 2], st_[-1], 9]; dep = [i for i in given if i in st_]; check("kq: the map has an entry for a depth that needs none", [given, dep], O or 9 not in dep); L, kv, H = E0.E.L, E0.E.nkv * E0.E.hd, E0.E.H; x = E0.run(3); base = (x.lg.clone(), x.Ks.clone(), x.Vs.clone()); x.close(); rn = lambda *q: torch.randn(*q, generator=g)  # noqa
    M = {str(i): dict(feats=KFT, m=rn(len(KFT), H) * .01, V=rn(len(KFT) * H, 4) / H ** .5, UK=rn(L, 4, kv) * .1, UV=rn(L, 4, kv) * .1, bK=rn(L, kv) * .01, bV=rn(L, kv) * .01) for i in given}; f = f"{os.environ['LF_RAW']}/lf_v14/coef/{a.model}/synk.pt"; os.makedirs(os.path.dirname(f), exist_ok=True); torch.save({"K": M}, f + f".{os.getpid()}"); os.replace(f + f".{os.getpid()}", f)
    s = S(CH).run(2); q = S(key(CH, "kq=synk+.5+1:kd=" + "+".join(map(str, dep)) + ":kl=0-1"), ).run(2); c0 = S(CH); c1 = S(key(CH, "kq=synk+.5+1:kl=0-1")); c0.step(); c1.step(); check("kq: current logits untouched", mx(c0.lg, c1.lg), mx(c0.lg, c1.lg) == 0); r = c1.r; e = 0.; other = [i for i in range(D) if i not in dep]
    check("kq: other depths and layers untouched", mx(c0.Ks[:, other], c1.Ks[:, other]) + mx(c0.Vs[:, other], c1.Vs[:, other]) + mx(c0.Ks[2:], c1.Ks[2:]), mx(c0.Ks[:, other], c1.Ks[:, other]) + mx(c0.Vs[:, other], c1.Vs[:, other]) + mx(c0.Ks[2:], c1.Ks[2:]) == 0)
    for i in dep:
        w = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in M[str(i)].items()}; z = r.com[i]; X_ = r.evin[i]; ph = (torch.cat([z - X_, X_] + ([sum(t[:, 0].float() for t in [r.pick(q, l, [i]) for l in range(L)]) for q in "am"] if O else []), -1) - w["m"].flatten()) @ w["V"]
        for l in (0, 1):
            dK = .5 * (ph @ w["UK"][l] + w["bK"][l]).view(-1, r.E.nkv, r.E.hd); dV = (ph @ w["UV"][l] + w["bV"][l]).view(-1, r.E.nkv, r.E.hd); r.rope10(c1.pos); e = max(e, rl(c0.Ks[l, i].float() + r.rotk(dK[None])[0], c1.Ks[l, i]), rl(c0.Vs[l, i].float() + dV, c1.Vs[l, i]))
    if O:      # response read from the neighbouring lanes: executor feature == least squares written out per request in FP64
        X, Y = r.xy_[1]; Zc = torch.stack([X[0], Y[0], r.z3_]); e2 = 0.
        for f_, j, d in (("nb", 2, r.z3_ - X[2]), ("nb2", 2, Y[0] - X[1]), ("nb2", 1, Y[0] - X[1])):
            v = r.ft13(f_, X, Y, Zc, j, 1, None)
            for b_ in range(X.shape[1]):
                D_ = torch.stack([X[1, b_] - X[0, b_], X[2, b_] - X[1, b_]], 1).double(); mu = R14.NBMU * float((D_ * D_).sum() / 2); c = torch.linalg.solve(D_.T @ D_ + mu * torch.eye(2, device=D_.device, dtype=torch.float64), D_.T @ d[b_].double()); w_ = torch.stack([Y[1, b_] - Y[0, b_], Y[2, b_] - Y[1, b_]], 1).double() @ c; e2 = max(e2, float((v[b_].double() - w_).norm() / w_.norm()))
        check("nb: neighbour response == per request least squares", e2, tol=1e-4)
    check("kq: K, V == dense recomputation", e, tol=5e-3); [t.close() for t in (s, q, c0, c1)]
    if not O:
        n0 = S(key(CH, "hm=none")); n1 = S(CH.replace("nx=l23+0.5:", "").replace(":nx=l23+0.5", "")); n0.step(), n1.step(); check("hm=none == no map", mx(n0.lg, n1.lg), mx(n0.lg, n1.lg) == 0); n0.close(); n1.close(); m0 = S(key(CH, "hm=last9")); m1 = S(CH); m0.step(), m1.step(); check("hm = all lanes == the frozen string", mx(m0.lg, m1.lg), mx(m0.lg, m1.lg) == 0); m0.close(); m1.close()

syn(); globals()[a.part](); os.makedirs("results/lf_v14/gate", exist_ok=True); json.dump(dict(model=a.model, part=a.part, sub=a.sub, fail=bad, checks=rep, sec=time.time() - T0), open(f"results/lf_v14/gate/{a.part}{a.tag}{q_ if n_ > 1 else ''}_{a.model}.json", "w"), indent=1)
print("ALL OK" if not bad else f"FAILED {bad}", round(time.time() - T0))
