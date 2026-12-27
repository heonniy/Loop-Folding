"""Independent checks of the differentiable copy (FP32, real weights): final state and NLL equal the engine's; d NLL / d correction against central differences of the ENGINE run with the same correction injected; the rest of the schedule sees the injection; nothing is written.
python tests/lf_v14_grad_check.py --model huginn --arm '<body>'"""
import argparse, json, os, sys
import torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{R}/scripts", f"{R}/src"]
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int  # noqa
from loopfold import lf_v14_docs  # noqa
from loopfold.lf_v10_rig import Eng10  # noqa
from loopfold.lf_v14_grad import RigG, readout_f  # noqa
from loopfold.lf_v14_rig import Arm14, Rig14  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--k", type=int, default=5); a = ap.parse_args(); lf_v14_docs.install(); spec, model, tok = setup(a.model, "fp32"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm, armg = (Arm14("x=" + a.arm, D, a.model) for _ in range(2)); arm.need_mem = armg.need_mem = True; docs, _ = get_docs(tok, "sol", "dev", 2, 0, fam, 256, 16, "lf_v14"); B = 2; T = max(len(p) for _, p, _ in docs) + 24


class Inj(Rig14):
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
        nz, b_ = [], E.Kb[E.L - 1, E.bidx[arm.stale[-1]]]; o_ = b_.clone(); n00 = eng()[1]      # rounding noise of one engine run: the answer to changes far below any slope measured here
        for q in range(6): b_.mul_(1 + (q + 1) * 1e-7); nz.append(float((eng()[1] - n00).abs().max())); b_.copy_(o_)
        out["noise"] = max(max(nz), 1e-6)
        f0, n0, _ = eng(); out["state_rel"] = float((f0 - gr["final"]).norm() / f0.norm()); out["nll_abs"] = float((n0 - nl).abs().max()); out["fd"] = []; gen = torch.Generator(device="cuda").manual_seed(0)
        for si in (wi if O else [wi[0], wi[len(wi) // 2], wi[-1]]):
            W, S = arm.segs[si][1:]
            for j in ([W - 1] if O else sorted({1, S - 1, W - 1})):
                z = g.z_[si][2][j + 1]; v = G[si][j]; w = torch.randn(z.shape, device="cuda", generator=gen); w = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30) + w / w.norm(dim=-1, keepdim=True); w = w / w.norm(dim=-1, keepdim=True) * z.norm(dim=-1, keepdim=True); h = 2e-3
                fd = (eng((si, j, h * w))[1] - eng((si, j, -h * w))[1]) / (2 * h); an = (v * w).sum(-1).double(); out["fd"].append(dict(win=si, lane=j, fd=[round(float(x), 6) for x in fd], autograd=[round(float(x), 6) for x in an], rel=float((fd - an).abs().max() / an.abs().max().clamp_min(1e-6))))
        # d NLL / d stored K, V of a stale depth at an earlier position, against central differences of the ENGINE with the bank itself perturbed
        from loopfold import lf_v14_grad as GR
        dep = [i for i in arm.stale][-1]; LS = [0, E.L // 2, E.L - 1]; GR.HIST.update({(l, dep): tuple(t[l, E.bidx[dep]].detach().clone().requires_grad_() for t in (E.Kb, E.Vb)) for l in LS}); gr = g.grad_run(h0, e, pos, km)
        with torch.enable_grad(): nls = -torch.log_softmax(readout_f(E, gr["final"], pos, km), -1).gather(-1, nx[:, None])[:, 0].sum()
        lv = [(l, z, GR.HIST[l, dep][z]) for l in LS for z in (0, 1)]; Gh = torch.autograd.grad(nls, [t for *_, t in lv]); GR.HIST.clear(); out["hist"] = []; ar = torch.arange(B, device="cuda")
        for (l, z, _), v in zip(lv, Gh):
            bank = (E.Kb, E.Vb)[z][l, E.bidx[dep]]; q = pos - 1; o_ = bank[ar, :, q].clone(); gv = v[ar, :, q]; w = gv / gv.flatten(1).norm(dim=-1)[:, None, None].clamp_min(1e-30) * o_.flatten(1).norm(dim=-1)[:, None, None]; val = {}      # K sits in the exponent of the softmax: two step sizes, extrapolated (error h^4 instead of h^2)
            hs_ = 1e-2 if out["noise"] > 1e-5 else 1e-3      # the smallest step the rounding noise allows
            for x in (hs_, -hs_, hs_ / 2, -hs_ / 2): bank[ar, :, q] = o_ + x * w; val[x] = eng()[1]
            bank[ar, :, q] = o_; fd = (4 * (val[hs_ / 2] - val[-hs_ / 2]) / hs_ - (val[hs_] - val[-hs_]) / (2 * hs_)) / 3; an = (gv * w).flatten(1).sum(-1).double(); out["hist"].append(dict(layer=l, kv="KV"[z], fd=[round(float(x), 6) for x in fd], autograd=[round(float(x), 6) for x in an]))
        assert all(float(v[ar, :, pos].abs().max()) == 0 for v in Gh), "a stored value at the current position must not be read"
# a central difference of an FP32 loss (|NLL| up to ~10, rounding ~1e-6 per run) cannot resolve slopes below ~1e-6 / (2 h): 4 x that is the floor, above it 3% relative
floor = 4 * out["noise"] / (2 * 2e-3); out["fd_floor"] = floor; live = [q for q in out["fd"] if max(map(abs, q["autograd"])) > 50 * floor]; hf = out["noise"] * (3 / hs_); out["hist_floor"] = hf; hist_ok = all(abs(x - y) <= max(hf, .05 * abs(y)) for q in out["hist"] for x, y in zip(q["fd"], q["autograd"])) and any(abs(y) > 5 * hf for q in out["hist"] for y in q["autograd"]); out["hist_ok"] = hist_ok; out["pass"] = hist_ok and out["state_rel"] < 1e-4 and out["nll_abs"] < 1e-3 and len(live) > 0 and max(q["rel"] for q in live) < .03 and all(max(abs(x - y) for x, y in zip(q["fd"], q["autograd"])) <= max(floor, .03 * max(map(abs, q["autograd"]))) for q in out["fd"]); os.makedirs(f"{R}/results/lf_v14/gate", exist_ok=True); json.dump(out, open(f"{R}/results/lf_v14/gate/grad_{a.model}.json", "w"), indent=1); print(json.dumps(out)); assert out["pass"]; print("ALLDONE")
