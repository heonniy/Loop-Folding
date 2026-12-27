"""lf_v14 S6 K/V separation: lf_v11_fork with the lf_v14 executor. (lf_v10_fork with every branch owning the previous position and the pending entries of a delayed lane, a base-alone branch Z and an order swap): a REAL candidate replaces the baseline from ONE snapshot. Every branch evaluates both runs from its own state at each
intervened token, then takes  bit 1 the logits, bit 2 all depths' K, V (and the readout block's), bit 3 the mixed-in final state, bit 4 the request
memories of both runs (0 = restored from the all-baseline branch) of the candidate. After the span every branch continues with the baseline.
'R' = the mixed state is restored from the all-baseline branch at every token instead of the branch's own baseline run. C = candidate alone:
its span logits must equal branch 1111. Both runs observe the same warm-up tokens (baseline history), so both memories come from one log."""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import load_prior, setup, get_docs, copy_prefix, Engine, stable_int, RAW
from loopfold.lf_v10_rig import Eng10 as Eng9
from loopfold.lf_v10_rig import ALLOW
from loopfold.lf_v14_rig import Arm14, Rig14
from loopfold import lf_v14_docs; lf_v14_docs.install()
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--panel", required=True)
for k in ("tag", "base", "cand", "role"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("m", 1), ("fut", 64), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--split", default="lf_v14"); ap.add_argument("--swap", type=int, default=0); ap.add_argument("--dtype", default="bf16"); a = ap.parse_args(); spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family; O = fam == "ouro"; PRIOR = load_prior(a.model, fam)[0]
OFF = (16, 32, 60) if a.m == 1 else (16, 28)
BR = ["0000", "1000", "0100", "1100"] + (["0010", "0101", "0111", "1111"] if O else ["0010", "0110", "0101", "0111", "1111", "010R", "110R"]); FULL = "1111"      # Ouro bit 3: the previous token's states read by calibrated P (pm1..pm4)
docs, _ = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split); docs.sort(key=lambda r: len(r[2])); S = a.m + a.fut
OUT = f"{RAW}/lf_v14/fork/{a.model}/{a.panel}_{a.role}/{a.tag}"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); NL, UU, eq = [], [], []
BK = ("Kb", "Vb", "Kpre", "Vpre", "Kpost", "Vpost")


def cp(dst, src):
    for x, y in zip(dst, src): x.copy_(y)


class Br:
    def __init__(s, b, T, s0): s.E = Eng9(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="fused" if a.dtype == "fp32" else "triton"); s.mem = None; s.s0 = s0

    def rigs(s, mem): s.mem = mem; s.b, s.c = (Rig14(s.E, Arm14("x=" + q, D, a.model), PRIOR, mem=mem) for q in (a.base, a.cand)); return s
    def rs(s): return s.b.states()[1:] + s.c.states()[1:] if s.b.mem is not None else s.b.states() + s.c.states()

    def both(s, ids, pos, km):
        """both runs from the branch state -> per run (logits, Ks, Vs, readout K/V at pos, final states); the request memories hold the candidate's update"""
        m0, out, ar = s.mem.clone(), [None, None], torch.arange(len(pos), device="cuda"); pv = pos - 1; k0, v0 = s.E.Kb[:, :, ar, :, pv].clone(), s.E.Vb[:, :, ar, :, pv].clone()
        for i, r in ((1, s.c), (0, s.b)) if a.swap else ((0, s.b), (1, s.c)):
            s.mem.copy_(m0); s.E.Kb[:, :, ar, :, pv] = k0; s.E.Vb[:, :, ar, :, pv] = v0; h0, e, c = r.begin(ids, pos, km); q = r.run10(h0, e, pos, km); lg = r.readout(q["final"], c); out[i] = (lg, s.E.Ks.clone(), s.E.Vs.clone(), s.E.Kpost[:, ar, :, pos].clone(), s.E.Vpost[:, ar, :, pos].clone(), q["xc"], s.E.Kb[:, :, ar, :, pv].clone(), s.E.Vb[:, :, ar, :, pv].clone())
        return out

    def take(s, o, kv, xc, pos):
        ar = torch.arange(len(pos), device="cuda"); s.E.Kb[:, :, ar, :, pos - 1] = o[kv][6]; s.E.Vb[:, :, ar, :, pos - 1] = o[kv][7]; s.E.Ks.copy_(o[kv][1]); s.E.Vs.copy_(o[kv][2]); s.E.commit(pos=pos); s.E.Kpost[:, ar, :, pos] = o[kv][3]; s.E.Vpost[:, ar, :, pos] = o[kv][4]; s.mem.copy_(xc)


with torch.no_grad():
    for i0 in range(0, len(docs), a.bd):
        ba = docs[i0:i0 + a.bd]; b = len(ba); T = max(len(p) for _, p, _ in ba) + max(OFF) + S + 3; N = Engine(spec, model, B=b, T=T, D=D); pf = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); pf.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); mk = lambda: Br(b, T, None)  # noqa
        W = mk(); copy_prefix(W.E, N, slice(0, b), int(pl.max()))
        if not O: W.E.s0.copy_(N.s0)
        s0 = None if O else N.s0.clone(); del N; W.rigs(torch.stack(pf, 1).clone()); X = {n: mk() for n in BR + ["C", "Z"]}
        for n, x in X.items():
            if not O: x.E.s0.copy_(s0)
            x.rigs(W.mem.clone())
        at = lambda k: (torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"), torch.tensor([t[min(k + 1, len(t) - 1)] for _, _, t in ba], device="cuda"), [k + 1 < len(t) for _, _, t in ba])  # noqa
        lp = lambda lg, nx, ok: np.where(ok, -torch.log_softmax(lg.float(), -1).gather(-1, nx[:, None])[:, 0].cpu().numpy(), np.nan)  # noqa
        for k0 in range(max(OFF) + 1):
            if k0 in OFF:
                nl = np.full((len(BR) + 2, b, S), np.nan)
                for x in X.values(): cp([getattr(x.E, n) for n in BK], [getattr(W.E, n) for n in BK]); cp(x.rs(), W.rs()); x.mem.copy_(W.mem)
                for k in range(S):
                    ids, nx, ok = at(k0 + k); pos = pl + k0 + k; km = int(pos.max()) + 1; ref = None; L = {}
                    for wi, n in enumerate(BR):
                        x = X[n]
                        if k < a.m:
                            o = x.both(ids, pos, km); u = [n[i] for i in range(4)]; lg = o[int(u[0])][0]
                            if n == "0000": ref = (o[0][5].clone(), [t.clone() for t in x.rs()])
                            x.take(o, int(u[1]), {"0": o[0][5], "1": o[1][5], "R": ref[0]}["R" if u[3] == "R" else u[2]], pos)
                            if u[3] != "1": cp(x.rs(), ref[1])
                        else: h0, e, c = x.b.begin(ids, pos, km); q = x.b.run10(h0, e, pos, km); lg = x.b.readout(q["final"], c); x.mem.copy_(q["xc"]); x.E.commit(pos=pos)
                        nl[wi, :, k] = lp(lg, nx, ok); L[n] = lg
                    g = torch.tensor(ok, device="cuda")
                    for wi, (n, run, ref_) in ((-2, ("C", "c", FULL)), (-1, ("Z", "b", "0000"))):      # candidate alone == all-candidate, base alone == all-base (Z over the whole continuation)
                        if n == "C" and k >= a.m: continue
                        x = X[n]; r = getattr(x, run); h0, e, c = r.begin(ids, pos, km); q = r.run10(h0, e, pos, km); lg = r.readout(q["final"], c); x.mem.copy_(q["xc"]); x.E.commit(pos=pos); nl[wi, :, k] = lp(lg, nx, ok); eq.append(float((lg - L[ref_])[g].abs().max()) if g.any() else 0.)
                    if a.m == 1:
                        if k == 0: assert torch.equal(L["0100"], L["0000"]) and torch.equal(L["1000"], L["1100"])
                        else: assert torch.equal(L["1000"], L["0000"]), "an output-only change reached a later token"
                NL.append(nl); UU += [(u, k0) for u, _, _ in ba]
            ids, nx, ok = at(k0); pos = pl + k0; o = W.both(ids, pos, int(pos.max()) + 1); W.take(o, 0, o[0][5], pos)
        for x in [W, *X.values()]: x.b.close(); x.c.close(); x.E.close()
        del W, X, x, o, L; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), "max |C - full|", max(eq), flush=True)
assert max(eq) == 0, ("branches differ from the stand-alone runs", max(eq))
np.savez_compressed(f"{OUT}/m{a.m}_{a.skip_docs:03d}.npz", nll=np.concatenate(NL, 1), arms=np.array(BR + ["C", "Z"]), uid=np.array([x[0] for x in UU]), off=np.array([x[1] for x in UU]), m=a.m, eq=np.array(eq), base=a.base, cand=a.cand); print("ALLDONE", round(time.time() - t0))
