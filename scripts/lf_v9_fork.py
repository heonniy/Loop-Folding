"""lf_v9 H x K crossover from ONE snapshot (section 2.2 / 4.1). All forks start from the same native history at an offset, run their own arm for
m tokens (m = 1 or 32), then every fork continues with the SAME baseline policy on its own history. nll[:, :, 0] is the current token.
Arms (bits H,K): 00 baseline, 10 exact output only, 01 exact K/V only, 11 both; Ouro on depth 3 with z3 = y3 (and z3 = h2: suffix z), oF2 = the
oracle input whose result must equal 11 (checked: logits and depth-3 bank). Huginn (exact response on committed lanes / re-evaluated write), plus
the memory cross after the span: KV of one arm with the mixed-in previous state of another ('KVx,memy')."""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int, RAW
from loopfold.lf_v9_engine import Eng9
from loopfold.lf_v9_rig import ALLOW, Arm9, Rig9
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--panel", required=True)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("npos", 3), ("m", 1), ("fut", 64), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--dtype", default="fp32"); a = ap.parse_args(); spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
B0 = "O13||||" if O else "w8s4||ex:.25|dl:.5|mix.5"
A = {"00": B0, "10": "O13|T/d3|||", "01": "O13|||cond/d3|", "11": "O13|T/d3||cond/d3|", "oF2": "O13||or:F2/d3||", "10z": "O13|T/d3/zh|||", "01z": "O13|||cond/d3/zh|", "11z": "O13|T/d3/zh||cond/d3/zh|"} if O else \
    {"00": B0, "10": "w8s4|T/cm|ex:.25|dl:.5|mix.5", "01": "w8s4||ex:.25|cond|mix.5", "11": "w8s4|T/cm|ex:.25|cond|mix.5"}
X = [] if O else [("10", "00"), ("00", "10"), ("01", "00")]     # (K/V history from, mixed state from)
W = list(A) + [f"KV{p},mem{q}" for p, q in X]
docs, _ = get_docs(tok, a.panel, "dev", a.n_docs, a.skip_docs, fam, a.P, a.N); S = a.m + a.fut
items = [(u, p, t, int(o)) for u, p, t in docs for o in sorted({int(x) for x in np.linspace(0, max(0, len(t) - 2 - S), a.npos)})]
OUT = f"{RAW}/lf_v9/fork/{a.model}/{a.panel}_dev"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); NL, UU, eq = [], [], []
with torch.no_grad():
    for i0 in range(0, len(items), a.bd):
        ba = items[i0:i0 + a.bd]; b = len(ba); T = max(len(p) + o for _, p, _, o in ba) + S + 3; N = Engine(spec, model, B=b, T=T, D=D); pf = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t, o) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); q = p + t[:o]; pf.append(N.prefill(d, torch.tensor(q), capture_pos=[len(q) - 1])["states"][:, 0].float())
        pl = torch.tensor([len(p) + o for _, p, _, o in ba], device="cuda"); full = [p + t for _, p, t, _ in ba]; EN = {}
        for w in W:
            E = Eng9(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="fused" if a.dtype == "fp32" else "triton"); copy_prefix(E, N, slice(0, b), int(pl.max()))
            if not O: E.s0.copy_(N.s0)
            mem = torch.stack(pf, 1).clone(); EN[w] = (E, Rig9(E, Arm9("x=" + A.get(w, B0), D), mem=mem) if w in A else None, Rig9(E, Arm9("s=" + B0, D), mem=mem))
        del N; nl = np.full((len(W), b, S), np.nan)
        for k in range(S):
            pos = pl + k; km = int(pos.max()) + 1; pp = pos.tolist(); ids = torch.tensor([f[min(x, len(f) - 1)] for f, x in zip(full, pp)], device="cuda"); ok = [x + 1 < len(f) for f, x in zip(full, pp)]; nx = torch.tensor([f[min(x + 1, len(f) - 1)] for f, x in zip(full, pp)], device="cuda"); L = {}
            if k == a.m:
                for p, q in X:
                    E, r = EN[f"KV{p},mem{q}"][0], EN[f"KV{p},mem{q}"][2]
                    for n in ("Kb", "Vb", "Kpre", "Vpre", "Kpost", "Vpost"): getattr(E, n).copy_(getattr(EN[p][0], n))
                    r.mem.copy_(EN[q][2].mem)
            for wi, w in enumerate(W):
                E, r, g = EN[w]
                if r is None and k < a.m: continue
                g = r if k < a.m else g; h0, e, c = g.begin(ids, pos, km); res = g.run9(h0, e, pos, km); lg = g.readout(res["final"], c); assert bool(torch.isfinite(lg[torch.tensor(ok, device="cuda")]).all())
                if not g.arm.need_mem: g.mem.copy_(res["xc"])
                nl[wi, :, k] = np.where(ok, -torch.log_softmax(lg, -1).gather(-1, nx[:, None])[:, 0].cpu().numpy(), np.nan)
                if k == 0: L[w] = (lg, E.Ks.clone(), E.Vs.clone())
                E.commit(pos=pos)
            if k == 0:
                for p, q in (("01", "00"), ("11", "10")): assert torch.equal(L[p][0], L[q][0]), "a K/V write changed the current logits"
                if O:
                    rel = lambda x, y: float(((x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-20)).max())  # noqa
                    eq.append([rel(L["11"][0], L["oF2"][0]), rel(L["11"][1][:, 3], L["oF2"][1][:, 3]), rel(L["11"][2][:, 3], L["oF2"][2][:, 3])]); assert max(eq[-1]) < 1e-2, ("11 differs from oF2", eq[-1])
        NL.append(nl); UU += [(u, o) for u, _, _, o in ba]
        for E, r, s in EN.values(): s.close(); E.close()
        del EN, E, r, g, s, L; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), flush=True)
np.savez_compressed(f"{OUT}/m{a.m}_{a.skip_docs:03d}.npz", nll=np.concatenate(NL, 1), arms=np.array(W), uid=np.array([x[0] for x in UU]), off=np.array([x[1] for x in UU]), m=a.m, eq=np.array(eq)); print("ALLDONE", round(time.time() - t0))
