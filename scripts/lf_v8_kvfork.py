"""lf_v8 K diagnosis: only the K/V WRITE of a span t..t+m-1 differs between forks; the hidden computation is the baseline schedule and every
fork then continues with the same sequential rule on its own history. dNLL of future tokens on the same reference tokens.
write = <src>[/K|/V][/d..][/l0|/l+], src: latest | nat (ORACLE native bank) | cond (ORACLE re-evaluation at the adopted input) | l0 | dl:g"""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, PhysEngine4, stable_int, RAW
from loopfold.lf_v8_rig import ALLOW, Arm8, Op, Rig8
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k, d in (("panel", None), ("role", "dev"), ("dtype", "fp32"), ("tag", "kvf")): ap.add_argument("--" + k, default=d)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("npos", 3), ("m", 1), ("fut", 64), ("bd", 4), ("set", 0)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
SC, MX = ("O13", "") if O else ("w8s4", "mix.5"); A0 = Arm8(f"x={SC}||||{MX}", D); st = A0.stale; fr = [i for i in range(D) if i not in st]; J = lambda x: ",".join(map(str, x))  # noqa
if O: W = ["nat", "latest", "nat/K", "nat/V", "nat/d2", "nat/d3", "nat/K/d3", "nat/V/d3", "cond", "cond/K", "cond/V", "cond/d2", "cond/d3", "cond/K/d3", "cond/V/d3", "cond/l0", "cond/l+", "l0", "l0/K", "l0/V", "l0/d3", "dl:.5", "dl:1"]
else: W = [["nat", "latest", "nat/K", "nat/V", "nat/d0-7", "nat/d8-23", "nat/d24-31", f"nat/d{J(st)}", f"nat/d{J(fr)}", "nat/l0", "nat/l+"], ["nat", "latest", "cond", "cond/K", "cond/V", "cond/d0-7", "cond/d8-23", "cond/d24-31", "cond/l0", "cond/l+", "l0", "l0/V", "dl:.5", "dl:1"]][a.set]
docs, _ = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N)
items = [(u, p, t, int(o)) for u, p, t in docs for o in sorted({int(x) for x in np.linspace(0, max(0, len(t) - 2 - a.m - a.fut), a.npos)})]
OUT = f"{RAW}/lf_v8/kvf/{a.model}/{a.panel}_{a.role}"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = a.m + a.fut; NL, UU = [], []
with torch.no_grad():
    for i0 in range(0, len(items), a.bd):
        ba = items[i0:i0 + a.bd]; b = len(ba); T = max(len(p) + o for _, p, _, o in ba) + S + 3; N = Engine(spec, model, B=b, T=T, D=D); pf = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t, o) in enumerate(ba):
            N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); q = p + t[:o]; pf.append(N.prefill(d, torch.tensor(q), capture_pos=[len(q) - 1])["states"][:, 0].float())
        pl = torch.tensor([len(p) + o for _, p, _, o in ba], device="cuda"); full = [p + t for _, p, t, _ in ba]; ar = torch.arange(b, device="cuda"); EN = {}
        for w in W:
            E = PhysEngine4(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="fused" if a.dtype == "fp32" else "triton"); copy_prefix(E, N, slice(0, b), int(pl.max()))
            if fam == "huginn": E.s0.copy_(N.s0)
            k = w if w.split("/")[0].split(":")[0] in ("cond", "l0", "dl") else ""
            EN[w] = (E, Rig8(E, Arm8(f"x={SC}||||{MX}".replace("||||", f"|||{k}|"), D), mem=torch.stack(pf, 1)), Rig8(E, Arm8("s=path:" + J(range(D)) + "||||", D)))
        nl = np.full((len(W), b, S), np.nan)
        for k in range(S):
            pos = pl + k; kmax = int(pos.max()) + 1; pp = pos.tolist(); ids = torch.tensor([f[min(x, len(f) - 1)] for f, x in zip(full, pp)], device="cuda")
            ok = [x + 1 < len(f) for f, x in zip(full, pp)]; nx = torch.tensor([f[min(x + 1, len(f) - 1)] for f, x in zip(full, pp)], device="cuda"); N.decode(ids)
            nK, nV = (z[:, :, ar, :, pos].permute(1, 2, 0, 3, 4) for z in (N.Kcore, N.Vcore)); ref = None
            for wi, w in enumerate(W):
                E, r, sq = EN[w]; g = r if k < a.m else sq; h0, e, c = g.begin(ids, pos, kmax); res = g.run8(h0, e, pos, kmax); lg = g.readout(res["final"], c)
                assert bool(torch.isfinite(lg[torch.tensor(ok, device='cuda')]).all()), ('non-finite', w, k)
                if k == 0:   # leak gate: a K/V write must not change the current token
                    ref = lg if ref is None else ref; assert torch.equal(lg, ref), ("current logits changed", w)
                nl[wi, :, k] = np.where(ok, -torch.log_softmax(lg, -1).gather(-1, nx[:, None])[:, 0].cpu().numpy(), np.nan)
                if k < a.m and w.startswith("nat"):
                    q = Op(w); dp = sorted(q.deps) if q.deps else list(range(D)); ls = [0] if q.layers == "l0" else (list(range(1, E.L)) if q.layers == "l+" else list(range(E.L)))
                    for l in ls:
                        if "K" in q.kv: E.Ks[l, dp] = nK[l, dp]
                        if "V" in q.kv: E.Vs[l, dp] = nV[l, dp]
                E.commit(pos=pos)
        NL.append(nl); UU += [(u, o) for u, _, _, o in ba]
        for E, r, s in EN.values(): r.close(); E.close()
        del N, EN, E, r, sq, g, s; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), flush=True)
np.savez_compressed(f"{OUT}/kv_m{a.m}_s{a.set}_{a.skip_docs:03d}.npz", nll=np.concatenate(NL, 1), writes=np.array(W), uid=np.array([x[0] for x in UU]), off=np.array([x[1] for x in UU]), m=a.m, stale=np.array(st))
print("ALLDONE", round(time.time() - t0))
