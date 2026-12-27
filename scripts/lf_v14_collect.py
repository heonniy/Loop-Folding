"""lf_v14 traces: states of a REAL rollout of --arm (own history, BF16) with offline labels under the same history. Read by offline fits and diagnostics only.
labels   h* sequential run from the same start state and history;  T2 = F_2(h2) - y3 = h*3 - y3 (Ouro: h2 is exact, so the exact middle state is h*3);  F3z = F_3(z3)
         gn, gk  d NLL(next token) and d KL(p* || p) / d (correction of every lane output), exact through the rest of the real schedule (lf_v14_grad), stored as unit vectors + norms
fields   Ouro every token; Huginn every --every-th token, all windows.   a*, m* = sums over layers of the attention / MLP branch outputs of a lane (already computed by the call).
One .pt per batch, half precision, never committed."""
import argparse, json, os, time
import torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v14_docs
from loopfold.lf_v14_grad import RigG, readout_f
from loopfold.lf_v13_rig import Rig13
from loopfold.lf_v14_rig import ALLOW, Arm14, Rig14, arm_id14
from loopfold.lf_v10_rig import Eng10
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "role", "tag", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 64), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 1), ("bd", 16), ("grad", 1), ("early", 0)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); lf_v14_docs.install(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm, armg = (Arm14("x=" + a.arm, D, a.model) for _ in range(2)); arm.need_mem = armg.need_mem = True; arm.need_rec = armg.need_rec = True; ret = load_prior(a.model, fam)[0] if arm.cs.prior else None
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, "lf_v14"); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v14/prof/{a.model}/{a.tag}"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
json.dump(dict(vars(a), arm_id=arm_id14(arm, "triton", "bf16"), coef=arm.csha, split=sha, segs=arm.segs, win={str(k): v for k, v in arm.win.items()}, revision=spec.revision), open(f"{OUT}/config_{a.panel}_{a.role}_{a.skip_docs:04d}.json", "w"), indent=1); unit = lambda g: (g / g.norm(dim=-1, keepdim=True).clamp_min(1e-30), g.norm(dim=-1))  # noqa


EL = (1, 2, 4, 6, 8, 12)


class Tap:
    on = False

    def __call__(s, c):
        if not s.on: return
        r, si, W = s.r, c["si"], c["W"]; rec = r.lrec[c["a"]][0] if r.lrec else None
        if si == 0:
            q = r._keep(); s.hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(q); s.o = {"x0": c["h0"]}; s.z = {}
            if O: s.o.update({f"pm{i}": r.mem[i].clone() for i in (3, 4)})
            else: s.o.update(e=c["e"][:, 0], pmD=r.mem[D].clone())
        s.z[si] = c["Z"]; sm = lambda w: torch.stack([t[:, 0].float() for t in getattr(rec, w)]).sum(0).view(W, r.Bd, -1)  # noqa
        if O and si == 1:
            A, M = sm("a"), sm("m"); s.o.update(h1=c["X"][0], p2=c["X"][1], p3=c["X"][2], h2=c["Y"][0], y3=c["Y"][1], y4=c["Y"][2], z3=c["Z"][2], z4=c["Z"][3], hs3=s.hs[3], hs4=s.hs[4], F3z=r.F_diag(3, c["Z"][2], c["e"], c["pos"], c["kmax"]), a2=A[1], a3=A[2], m2=M[1], m3=M[2])
            if r.arm.fl is not None or r.arm.y3: s.o["zN"] = super(Rig13, r).corr10(c["X"], c["Y"], c["a"], W, c["S"], si, c["e"], c["pos"], c["kmax"])[3]      # what N's corrector gives under this history
            if a.early:      # residual stream before block l: exact input minus the input that was run (lane 2: h2 - p2, lane 3: h*3 - p3)
                for w, dep, x in ((1, 2, c["Y"][0]), (2, 3, s.hs[3])):
                    q = r.E.rec = type(rec)(); r.F_diag(dep, x, c["e"], c["pos"], c["kmax"]); r.E.rec = None
                    for l in EL: s.o[f"D{dep}_{l}"] = (q.r[l][:, 0].float() - rec.r[l].view(W, r.Bd, -1)[w].float())
        if not O:
            s.o[f"Y{si}"] = c["Y"]
            if si: s.o[f"X{si}"], s.o[f"Z{si}"], s.o[f"A{si}"] = c["X"][:W], c["Z"][1:], sm("a")
            if si == len(r.arm.segs) - 1: s.o["hs"] = s.hs


with torch.no_grad():
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        fn = f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:04d}_{bi:02d}.pt"
        if os.path.exists(fn): continue
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl="triton"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig14(E, arm, ret, mem=torch.stack(st, 1)); g = RigG(E, armg, r, ret); tp = r.tap = Tap(); tp.r = r; rows, ix, sc, dif = {}, [], [], []
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids, nx = (torch.tensor([t[min(k + q, len(t) - 1)] for _, _, t in ba], device="cuda") for q in (0, 1)); ok = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); tp.on = bool(k % a.every == (a.every // 2 if a.every > 1 else 0) and ok.any())
            h0, e, c = r.begin(ids, pos, km)
            if tp.on and a.grad: gr = g.grad_run(h0, e, pos, km)
            res = r.run10(h0, e, pos, km)
            if tp.on:
                w = ok.nonzero()[:, 0]; ix += [(i0 + int(q), k) for q in w]; keep = E.Kpost.clone(), E.Vpost.clone(); lps, lpr = (torch.log_softmax(r.readout(h, c), -1) for h in (tp.hs[D], res["final"])); E.Kpost.copy_(keep[0]), E.Vpost.copy_(keep[1])
                nl = lambda q: -q.gather(-1, nx[:, None])[:, 0]; S = [nl(lpr), nl(lps), (lps.exp() * (lps - lpr)).sum(-1)]  # noqa
                if a.grad:
                    with torch.enable_grad(): lp = torch.log_softmax(readout_f(E, gr["final"], pos, km), -1); L = {"gn": nl(lp).sum(), "gk": (lps.exp() * (lps - lp)).sum()}
                    wi = [si for si in g.eps if arm.segs[si][1] > 1]; dif.append((max(float((g.z_[si][2] - tp.z[si]).norm() / tp.z[si].norm()) for si in wi), float((nl(lp) - nl(lpr))[ok].abs().mean())))
                    for q, s_ in L.items():
                        G = torch.autograd.grad(s_, [g.eps[si] for si in wi], retain_graph=q == "gn")
                        for si, v in zip(wi, G): u_, m_ = unit(v); f = (q if O else f"{q}{si}"); tp.o[f], tp.o[f + "_n"] = u_[2:3] if O else u_, m_[2:3] if O else m_
                    g.eps, g.z_, gr, lp, L, G = {}, {}, None, None, None, None
                sc.append(torch.stack(S, -1)[w].cpu())
                for f, x in tp.o.items(): rows.setdefault(f, []).append((x[w] if x.dim() == 2 and not f.endswith("_n") else x[:, w].transpose(0, 1)).to(torch.float32 if f.endswith("_n") else torch.float16).cpu())
            E.commit(pos=pos)
        out = {f: torch.cat(v) for f, v in rows.items()}; assert all(torch.isfinite(v).all() for v in out.values()), [f for f, v in out.items() if not torch.isfinite(v).all()]; out.update(ix=torch.tensor(ix), sc=torch.cat(sc), uid=[u for u, _, _ in docs])
        torch.save(out, fn + ".tmp"); os.replace(fn + ".tmp", fn); r.tap = None; g.r = None; r.close(); E.close(); del E, r, g, tp, out, rows; torch.cuda.empty_cache()
        print(bi, B, n, round(time.time() - t0), "grad copy vs engine: state, |dNLL|", [round(max(q), 5) for q in zip(*dif)], f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G", flush=True)
print("ALLDONE", round(time.time() - t0))
