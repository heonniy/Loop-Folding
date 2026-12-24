"""lf_v10 S1 (FP32, dev) on the trajectory of --arm: the exact finite response of G_i = (F_i, B_i) on the baseline's own trajectory against its derivative and against every
cheap operator. At a sampled token and window the baseline round is finished, then with the same history and token
  T(al) = G_i(x + al d) - G_i(x), al = .25, .5, 1, for the real d = z - x and a random orthogonal direction of the same length
  J d by central differences, eps = .01, .03, .1 (eps agreement is stored)
  candidates for T(1): d itself, fx, sk, ad, dl, one refreshed branch, two-point (Huginn: previous evaluation; Ouro: probe directions)
  error split  y' - F_i(h*) = [F_i(z) - F_i(h*)] + [A - T]: norms and inner product
  P: the two terms of h2 - h1 and their approximations, request-memory predictions against h2 - h1, y3 - h1 and h* - b
Stored per (metric, lane, document): sum over sampled tokens and count. K, V: layer 0 / rest in thirds / all; differences are post-RoPE (an isometry)."""
import argparse, json, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int, RAW
from loopfold.lf_v8_rig import ALLOW, cos, unit
from loopfold.lf_v10_rig import Eng10 as Eng9
from loopfold.lf_v9_rig import Op9, Ring, two_point
from loopfold.lf_v10_rig import Arm10, Rig10
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--panel", required=True)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("N", 128), ("P", 256), ("every", 8), ("start", 4), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--arm", required=True); ap.add_argument("--tag", required=True); a = ap.parse_args(); spec, model, tok = setup(a.model, "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
ARM = "x=" + a.arm; docs, _ = get_docs(tok, a.panel, "dev", a.n_docs, a.skip_docs, fam, a.P, a.N)
OUT = f"{RAW}/lf_v10/diag/{a.tag}/{a.model}/{a.panel}"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); ACC = {}; uid = [u for u, _, _ in docs]
nrm = lambda x: x.flatten(2).norm(dim=-1)  # noqa: E731   [n,B,...] -> [n,B]
WIN = {1: "first"} if O else {1: "first", 4: "mid", 7: "last"}


def add(name, win, i, d0, val, ok):
    s = ACC.setdefault((name, win, int(i)), [np.zeros(len(docs)), np.zeros(len(docs))]); v, w = val.double().cpu().numpy(), (ok & torch.isfinite(val)).cpu().numpy(); s[0][d0:d0 + len(v)] += np.where(w, np.nan_to_num(v), 0); s[1][d0:d0 + len(v)] += w


def cmp(A, T):
    """[n,B,...] -> cos, size ratio, relative residual"""
    A, T = A.flatten(2).float(), T.flatten(2).float(); na, nt = A.norm(dim=-1), T.norm(dim=-1).clamp_min(1e-30)
    return {"cos": (A * T).sum(-1) / (na * nt).clamp_min(1e-30), "rat": na / nt, "res": (A - T).norm(dim=-1) / nt}


class Probe:
    def __init__(s, r): s.r, s.on, s.d0, s.val, s.rg = r, False, 0, None, {}

    def G(s, dep, X, c):
        """exact outputs of depths dep at inputs X [n,B,H]: F and post-RoPE K, V [n,B,L,nkv,hd]; nothing is left behind"""
        r, E = s.r, s.r.E; keep = r._keep(); E.lanes = tuple(dep); y = r.group(0, X, c["e"], c["pos"], c["kmax"], oracle=True); E.lanes = None
        o = tuple(q[:, list(dep)].permute(1, 2, 0, 3, 4).float() for q in (E.Ks, E.Vs)); r._put(keep); return (y, *o)

    def __call__(s, c):
        r, E, W, a_ = s.r, s.r.E, c["W"], c["a"]
        if W == 1: return
        b, v = c["com"][a_], c["v"]
        if c["si"] == 1:
            for k in (8, 32): s.rg.setdefault(k, {t: Ring(E.B, k, E.H, "cuda") for t in "hy"})
            if s.on: s.predictors(c, b, v)
            for k in s.rg: s.rg[k]["h"].push(v, c["Y"][0] - b); s.rg[k]["y"].push(v, c["Y"][1] - b)
        if not s.on or c["si"] not in WIN: return
        w = WIN[c["si"]]; dep = list(range(a_ + 1, a_ + W)); n = len(dep); args = (c["e"], c["pos"], c["kmax"]); ok = s.val; rec = E.rec; E.rec = None
        x, z, y = c["X"][1:W], c["Z"][1:W], c["Y"][1:]; d = z - x; put = lambda nm, V: [add(nm, w, dep[q], s.d0, V[q], ok & live[q]) for q in range(n)]  # noqa
        G0 = s.G(dep, x, c); T1 = s.G(dep, z, c); live = nrm(d) > 1e-6 * nrm(x); L = E.L; th = [1 + round(k * (L - 1) / 3) for k in range(4)]; part = {"all": slice(None), "l0": slice(0, 1), **({f"t{k}": slice(th[k], th[k + 1]) for k in range(3)})}
        live &= nrm(T1[0] - G0[0]) > 1e-5 * nrm(y); put("dead", (~live).float()); live0, live = live, torch.ones_like(live); put("frac_live", live0.float()); live = live0
        def rep(nm, A, T, sub=("all",)):  # noqa
            for q, h in enumerate("HKV"):
                if A[q] is None: continue
                for p in (("all",) if h == "H" else sub):
                    i = slice(None) if h == "H" else part[p]
                    for m, val in cmp(A[q] if h == "H" else A[q][:, :, i], T[q] if h == "H" else T[q][:, :, i]).items(): put(f"{nm}|{h}|{p}|{m}", val)
        T = tuple(p - q for p, q in zip(T1, G0)); g = torch.Generator(device="cuda").manual_seed(int(c["pos"][0])); o = torch.randn(d.shape, device="cuda", generator=g); o = o - (o * unit(d)).sum(-1, keepdim=True) * unit(d); o = unit(o) * d.norm(dim=-1, keepdim=True)
        for nm, q in (("real", d), ("rand", o)):
            J = {}
            for ep in (.01, .03, .1): p_, m_ = s.G(dep, x + ep * q, c), s.G(dep, x - ep * q, c); J[ep] = tuple((u - t) / (2 * ep) for u, t in zip(p_, m_))
            rep(f"eps01_vs_03 {nm}", J[.01], J[.03]); rep(f"eps10_vs_03 {nm}", J[.1], J[.03])
            for al in (.25, .5, 1.): Ta = T if nm == "real" and al == 1 else tuple(p - t for p, t in zip(s.G(dep, x + al * q, c), G0)); rep(f"lin{al} {nm}", tuple(al * j for j in J[.03]), Ta, ("all", "l0", "t0", "t2")); [put(f"gain{al} {nm}|{h}", nrm(Ta[k]) / (al * nrm(q))) for k, h in enumerate("HKV")]
            if nm == "real": JR = J[.03]
        # ---- cheap operators against T(1)
        r._rh = __import__("loopfold.lf_v2_kv", fromlist=["Rig"]).Rig.__new__(__import__("loopfold.lf_v2_kv", fromlist=["Rig"]).Rig); r._rh.E, r._rh.fam = E, fam; r._rh.set_rope(c["pos"][:, None]); la = list(range(L))
        stk = lambda R, q: torch.stack([R[l][q] for l in la], 2)  # noqa
        ops = {"d": (d, None, None)}; R = r.LB("dl", dep, x, d, *args, la); ops["dl"] = (None, stk(R, 0), stk(R, 1)); R = r.LB("sk", dep, x, d, *args, la); ops["sk"] = (r.jskip(dep, d)[1], stk(R, 0), stk(R, 1))
        if not O: ops["ad"] = (torch.nn.functional.linear(d, model.transformer.adapter.weight[:, :E.H].float()), None, None)
        LS = sorted({0, 1, L // 4, L // 2, 3 * L // 4, L - 2, L - 1}) if O else range(L); rf = [()] + [((k, l),) for l in LS for k in "am"] + ([(("a", 0), ("m", 0)), (("a", L - 1), ("m", L - 1))])
        for f in rf: P = r.prop(dep, x + d, *args, f); nm = "fx" + ("" if not f else ":" + "+".join(f"{k}{l}" for k, l in f)); pr = [E.proj(l, P[l]) for l in la]; p0 = [E.proj(l, r.pick("r", l, dep)) for l in la]; sh = (n, E.B, E.nkv, E.hd); ops[nm] = (r.out(P[-1]) - G0[0], torch.stack([r.rotk((u[0] - t[0]).view(sh)) for u, t in zip(pr, p0)], 2), torch.stack([(u[1] - t[1]).view(sh) for u, t in zip(pr, p0)], 2))
        for nm, A in ops.items(): rep(f"op {nm}", A, T, tuple(part) if nm in ("dl", "sk", "fx") else ("all", "l0", "t0", "t1", "t2"))
        # ---- two observed points
        pairs = {}
        if O:
            J2 = lambda t: r.pred9(Op9("p2:1:" + t), 1, b, v, *args)[0]  # noqa
            pj = {"va": v, "p2x": J2("x"), "p2xb2": J2("xb2"), "p2r2": J2("r2"), "p1nn": s.Jh, "ideal h2": c["Y"][0] - b, "random": s.r.rnd(v, c["pos"]) }
            for nm, j in pj.items(): j = torch.where(torch.isfinite(j), j, 0.) if nm != "random" else unit(j) * s.Jh.norm(dim=-1, keepdim=True).clamp_min(1e-3); pairs[f"{nm}*.5"] = ([1], torch.stack([.5 * j]))
        else:
            q = [k for k, i in enumerate(dep) if i in s.pv]
            if q: pairs["prev"] = (q, torch.stack([s.pv[dep[k]][0] for k in q]) - x[q])
        for nm, (q, sv) in pairs.items():
            G1 = s.G([dep[k] for k in q], x[q] + sv, c)
            for gd in ("raw", "clip"):
                al, _ = two_point(d[q], sv, gd)
                for lk in (("0", None, 1.), ("fx", "fx", 1.), ("dl", "dl", .5)):
                    if lk[0] == "dl": LH_, LS_ = (0. * d[q], 0. * d[q]), None
                    if lk[0] == "0": A = [al * (G1[0] - G0[0][q])] + [al[..., None, None] * (G1[m] - G0[m][q]) for m in (1, 2)]
                    else:
                        dq = [dep[k] for k in q]; Ld, Ls = (r.LB(lk[1], dq, x[q], t, *args, la) for t in (d[q], sv)); hd, hs = ((r.out(r.prop(dq, x[q] + t, *args)[-1]) - G0[0][q]) if lk[0] == "fx" else 0. for t in (d[q], sv))
                        A = [hd + al * (G1[0] - G0[0][q] - hs)] + [lk[2] * stk(Ld, m) + al[..., None, None] * (G1[m + 1] - G0[m + 1][q] - lk[2] * stk(Ls, m)) for m in (0, 1)]
                    for m, h in enumerate("HKV"):
                        for t_, val in cmp(A[m], T[m][q]).items(): [add(f"two {nm} {gd} L={lk[0]}|{h}|all|{t_}", w, dep[k], s.d0, val[u], ok & live[k]) for u, k in enumerate(q)]
            c2 = cos(d[q], sv) ** 2; [add(f"two {nm}|cos2(s,d)", w, dep[k], s.d0, c2[u], ok & live[k]) for u, k in enumerate(q)]
        # ---- error split against the sequential run under the same history
        hs = r.teacher(c["h0"], *args); Fs = s.G(dep, hs[dep], c); ei = T1[0] - Fs[0]; nf = nrm(Fs[0]); put("split input error |F(z)-F(h*)|/|F|", nrm(ei) / nf); put("split no correction |y-F(h*)|/|F|", nrm(G0[0] - Fs[0]) / nf)
        for nm in ("fx", "d", "sk"): eo = ops[nm][0] - T[0]; put(f"split op error {nm}", nrm(eo) / nf); put(f"split cos(input err, op err) {nm}", cos(ei, eo)); [put(f"split total {nm} g{g_}", nrm(G0[0] + g_ * ops[nm][0] - Fs[0]) / nf) for g_ in (.25, .5, 1.)]
        for m, h in ((1, "K"), (2, "V")):
            nb = nrm(Fs[m]); put(f"split {h} latest", nrm(G0[m] - Fs[m]) / nb); put(f"split {h} exact at z", nrm(T1[m] - Fs[m]) / nb); [put(f"split {h} {nm} g{g_}", nrm(G0[m] + g_ * ops[nm][m] - Fs[m]) / nb) for nm in ("fx", "dl") for g_ in (.25, .5, 1.)]
        E.rec = rec

    def predictors(s, c, b, v):
        r = s.r; args = (c["e"], c["pos"], c["kmax"]); h1, h2, y3 = b, c["Y"][0], c["Y"][1]; F0 = r.F_diag(0, h1, *args); t1, t2 = F0 - h1, h2 - F0; t2y = y3 - F0; ok = s.val; hs = r.teacher(c["h0"], *args); r.x0 = c["h0"]
        P = lambda nm, val: add("P " + nm, "first", 2, s.d0, val, ok)  # noqa
        n_ = lambda x: x.norm(dim=-1)  # noqa
        P("|term1|/|h2-h1|", n_(t1) / n_(h2 - h1)); P("|term2|/|h2-h1|", n_(t2) / n_(h2 - h1)); P("cos(term1,term2)", cos(t1, t2)); P("|term1+term2-(h2-h1)|", n_(t1 + t2 - (h2 - h1)) / n_(h2 - h1)); P("|y3 term2|/|y3-h1|", n_(t2y) / n_(y3 - h1)); P("|v|/|h2-h1|", n_(v) / n_(h2 - h1))
        J = lambda t: r.pred9(Op9("p2:1:" + t), 1, b, v, *args)[0]  # noqa
        jx, jb1, jb2 = J("x"), J("b1"), J("b2"); L = r.L; md = J("x") * 0
        for nm, A, T in (("term1 by x", jx, t1), ("term2 by b1", jb1, t2), ("y3 term2 by b2", jb2, t2y)): [P(f"{nm}|{m}", val[0]) for m, val in cmp(A[None], T[None]).items()]
        s.rg[32]["h"].diag = None; C = {"p2:x": jx, "p2:xb1": J("xb1"), "p2:xb2": J("xb2"), "p2:r1": J("r1"), "p2:r2": J("r2"), "va": v}
        for k in s.rg:
            for var in ("nn", "mean", "last", "shuf"):
                for tg in "hy":
                    j, o_ = s.rg[k][tg].jv(v, 1.0, var); C[f"p1:{k}:{var}:{tg}"] = torch.where(o_[:, None], j, float("nan"))
                    if var == "nn" and s.rg[k][tg].diag: P(f"p1:{k}:{tg} |Uc-v|/|v|", s.rg[k][tg].diag["pres1"]); P(f"p1:{k}:{tg} top cosine", s.rg[k][tg].diag["psim"])
        s.Jh = torch.nan_to_num(C["p1:32:nn:h"])
        for nm, A in C.items():
            for tn, T in (("h2", h2 - h1), ("y3", y3 - h1), ("h3*", hs[3] - h1)): [P(f"{nm} -> {tn}|{m}", val[0]) for m, val in cmp(A[None], T[None]).items()]
        for nm, T in (("h2", h2 - h1), ("y3", y3 - h1)): [P(f"target {nm} -> h3*|{m}", val[0]) for m, val in cmp(T[None], (hs[3] - h1)[None]).items()]


with torch.no_grad():
    for i0 in range(0, len(docs), a.bd):
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng9(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl="fused"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig10(E, Arm10(ARM, D), mem=torch.stack(st, 1)); r.arm.two = not O; pb = r.tap = Probe(r); pb.d0 = i0
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids = torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"); pb.on = k % a.every == a.start; pb.val = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); pb.pv = r.pv = {}
            h0, e, c = r.begin(ids, pos, km); r.pv = {}; pb.__dict__["pv"] = None
            class _PV:  # the rig re-creates pv per token; read it live
                __contains__ = lambda _, i: i in r.pv  # noqa
                __getitem__ = lambda _, i: r.pv[i]  # noqa
            pb.pv = _PV(); r.run9(h0, e, pos, km); E.commit(pos=pos)
        r.tap = None; r.close(); E.close(); del E, r, pb; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), flush=True)
ks = sorted(ACC); np.savez_compressed(f"{OUT}/d{a.skip_docs:03d}.npz", keys=np.array(["\t".join(map(str, k)) for k in ks]), sum=np.array([ACC[k][0] for k in ks]), cnt=np.array([ACC[k][1] for k in ks]), uid=np.array(uid)); print("ALLDONE", round(time.time() - t0))
