"""Independent checks of the differentiable copy (FP32, real weights): final state and NLL equal the engine's; d NLL / d correction against central differences of the ENGINE run with the same correction injected; the rest of the schedule sees the injection; nothing is written.
python tests/lf_v13_grad_check.py --model huginn --arm '<body>'"""
import argparse, json, os, sys
import torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{R}/scripts", f"{R}/src"]
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int  # noqa
from loopfold import lf_v13_docs  # noqa
from loopfold.lf_v10_rig import Eng10  # noqa
from loopfold.lf_v13_grad import RigG, readout_f  # noqa
from loopfold.lf_v13_rig import Arm13, Rig13  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--k", type=int, default=5); a = ap.parse_args(); lf_v13_docs.install(); spec, model, tok = setup(a.model, "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm, armg = (Arm13("x=" + a.arm, D, a.model) for _ in range(2)); arm.need_mem = armg.need_mem = True; docs, _ = get_docs(tok, "sol", "dev", 2, 0, fam, 256, 16, "lf_v13"); B = 2; T = max(len(p) for _, p, _ in docs) + 24


class Inj(Rig13):
    inj = None

    def corr10(self, X, Y, a_, W, S, si, *q):
        Z = super().corr10(X, Y, a_, W, S, si, *q); return Z if self.inj is None or self.inj[0] != si else torch.cat([Z[:self.inj[1] + 1], (Z[self.inj[1] + 1] + self.inj[2])[None], Z[self.inj[1] + 2:]])


out = {}
with torch.no_grad():
    N = Engine(spec, model, B=B, T=T, D=D); st = []
    for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
    for d, (u, p, t) in enumerate(docs): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
    E = Eng10(spec, model, B=B, T=T, D=D, bank_map=list(range(D)), impl="fused"); pl = torch.tensor([len(p) for _, p, _ in docs], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
    if not O: E.s0.copy_(N.s0)
    r = Inj(E, arm, None, mem=torch.stack(st, 1)); g = RigG(E, armg, r)
    for k in range(a.k):
        pos = pl + k; km = int(pos.max()) + 1; ids, nx = (torch.tensor([t[k + q] for _, _, t in docs], device="cuda") for q in (0, 1)); h0, e, c = r.begin(ids, pos, km)
        if k < a.k - 1: r.run10(h0, e, pos, km); E.commit(pos=pos); continue
        s0 = [t.clone() for t in r.states()] + [r.mem.clone(), E.Kb.clone(), E.Vb.clone(), E.Ks.clone()]; gr = g.grad_run(h0, e, pos, km); assert all(torch.equal(x, y) for x, y in zip(s0, r.states() + [r.mem, E.Kb, E.Vb, E.Ks])), "the copy wrote something"
        with torch.enable_grad(): nl = -torch.log_softmax(readout_f(E, gr["final"], pos, km), -1).gather(-1, nx[:, None])[:, 0]; nls = nl.sum()
        wi = [si for si in g.eps if arm.segs[si][1] > 1]; G = dict(zip(wi, torch.autograd.grad(nls, [g.eps[s] for s in wi]))); sv = [t.clone() for t in r.states()] + [r.mem.clone()]

        def eng(inj=None):
            r.inj = inj; q = r.run10(h0, e, pos, km); r.inj = None; o = (q["final"].clone(), -torch.log_softmax(r.readout(q["final"], c).double(), -1).gather(-1, nx[:, None])[:, 0], {})
            for x, y in zip(r.states() + [r.mem], sv): x.copy_(y)
            return o
        f0, n0, _ = eng(); out["state_rel"] = float((f0 - gr["final"]).norm() / f0.norm()); out["nll_abs"] = float((n0 - nl).abs().max()); out["fd"] = []; gen = torch.Generator(device="cuda").manual_seed(0)
        for si in (wi if O else [wi[0], wi[len(wi) // 2], wi[-1]]):
            W, S = arm.segs[si][1:]
            for j in ([W - 1] if O else sorted({1, S - 1, W - 1})):
                z = g.z_[si][2][j + 1]; v = G[si][j]; w = torch.randn(z.shape, device="cuda", generator=gen); w = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30) + w / w.norm(dim=-1, keepdim=True); w = w / w.norm(dim=-1, keepdim=True) * z.norm(dim=-1, keepdim=True); h = 2e-3
                fd = (eng((si, j, h * w))[1] - eng((si, j, -h * w))[1]) / (2 * h); an = (v * w).sum(-1).double(); out["fd"].append(dict(win=si, lane=j, fd=[round(float(x), 6) for x in fd], autograd=[round(float(x), 6) for x in an], rel=float((fd - an).abs().max() / an.abs().max().clamp_min(1e-6))))
# a central difference of an FP32 loss (|NLL| up to ~10, rounding ~1e-6 per run) cannot resolve slopes below ~1e-6 / (2 h): 4 x that is the floor, above it 3% relative
floor = 4 * max(1e-6, out["nll_abs"]) / (2 * 2e-3); out["fd_floor"] = floor; live = [q for q in out["fd"] if max(map(abs, q["autograd"])) > 50 * floor]; out["pass"] = out["state_rel"] < 1e-4 and out["nll_abs"] < 1e-3 and len(live) > 0 and max(q["rel"] for q in live) < .03 and all(max(abs(x - y) for x, y in zip(q["fd"], q["autograd"])) <= max(floor, .03 * max(map(abs, q["autograd"]))) for q in out["fd"]); os.makedirs(f"{R}/results/lf_v13/gate", exist_ok=True); json.dump(out, open(f"{R}/results/lf_v13/gate/grad_{a.model}.json", "w"), indent=1); print(json.dumps(out)); assert out["pass"]; print("ALLDONE")
