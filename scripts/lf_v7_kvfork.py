"""lf_v7 E2.2: effect of the CURRENT token's K/V write on future tokens (FP32). All forks share the native prefix < t. During the span
t..t+m-1 the arm runs and only the write rule differs; afterwards every fork continues with the same exact sequential rule on its own history.
writes: latest (deployed) | first (first evaluation) | cond (ORACLE re-evaluation at the finally committed inputs) | nat (ORACLE native K/V) |
        natK natV (native K or V, rest latest) | nat<i> (native K/V of depth i only) | seq (reference: the sequential rule in the span too).
dNLL is vs 'nat0' = native K/V AND sequential evaluation afterwards; for m = 1 forks have identical hidden states at t."""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, PhysEngine4, Arm7, Rig7, stable_int, RAW
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("panel", None), ("role", "dev"), ("tag", None), ("arm", None), ("dtype", "fp32")): ap.add_argument("--" + k, default=d)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("npos", 2), ("m", 1), ("fut", 64), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args()
spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family
arm = Arm7("x=" + a.arm, D); ret = load_prior(a.model, fam)[0] if arm.cs.prior else None
rep = any(d in range(x[0], x[0] + x[1]) for n, x in enumerate(arm.segs) for y in arm.segs[:n] for d in range(y[0], y[0] + y[1]))
W = ["nat", "latest", "cond"] + (["first"] if rep else []) + ["natK", "natV"] + ([f"nat{i}" for i in range(D)] if D == 4 else ["nat0-7", "nat8-23", "nat24-31"])
docs, _ = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N)
items = [(u, p, t, int(o)) for u, p, t in docs for o in sorted({int(x) for x in np.linspace(0, max(0, len(t) - 2 - a.m - a.fut), a.npos)})]
O = f"{RAW}/lf_v7/e2kv/{a.model}/{a.panel}_{a.role}/{a.tag}"; os.makedirs(O, exist_ok=True); t0 = time.time()
S = a.m + a.fut; NL, UU = [], []
with torch.no_grad():
    for i0 in range(0, len(items), a.bd):
        ba = items[i0:i0 + a.bd]; b = len(ba); T = max(len(p) + o for _, p, _, o in ba) + S + 3
        N = Engine(spec, model, B=b, T=T, D=D); pf = []
        for d, (u, p, t, o) in enumerate(ba):
            N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); q = p + t[:o]
            pf.append(N.prefill(d, torch.tensor(q), capture_pos=[len(q) - 1])["states"][-1, 0].float())
        pl = torch.tensor([len(p) + o for _, p, _, o in ba], device="cuda")
        full = [(p + t) for _, p, t, _ in ba]; ar = torch.arange(b, device="cuda")
        EN = {}
        for w in W:
            E = PhysEngine4(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="fused"); copy_prefix(E, N, slice(0, b), int(pl.max()))
            if fam == "huginn": E.s0.copy_(N.s0)
            r = Rig7(E, Arm7("x=" + a.arm + ("" if w != "first" else ("," if a.arm.count("|") > 2 else "|") + ",".join(f"kf{i}" for i in range(D))), D), ret)
            r.prevf = torch.stack(pf); EN[w] = (E, r, Rig7(E, Arm7("s=path:" + ",".join(map(str, range(D))), D)))
        nl = np.full((len(W) + 1, b, S), np.nan)
        for k in range(S):
            pos = pl + k; kmax = int(pos.max()) + 1; pp = pos.tolist()
            ids = torch.tensor([f[min(x, len(f) - 1)] for f, x in zip(full, pp)], device="cuda")
            ok = [x + 1 < len(f) for f, x in zip(full, pp)]; nx = torch.tensor([f[min(x + 1, len(f) - 1)] for f, x in zip(full, pp)], device="cuda")
            lg = torch.log_softmax(N.decode(ids), -1).gather(-1, nx[:, None])[:, 0]
            nl[-1, :, k] = np.where(ok, -lg.cpu().numpy(), np.nan)
            nK, nV = (z[:, :, ar, :, pos].permute(1, 2, 0, 3, 4) for z in (N.Kcore, N.Vcore))  # [L,D,B,nkv,hd]
            for wi, w in enumerate(W):
                E, r, sq = EN[w]; g = r if k < a.m else sq
                h0, e, c = g.begin(ids, pos, kmax); res = g.run7(h0, e, pos, kmax)
                l_ = torch.log_softmax(g.readout(res["final"], c), -1).gather(-1, nx[:, None])[:, 0]
                nl[wi, :, k] = np.where(ok, -l_.cpu().numpy(), np.nan)
                if k < a.m:
                    if w == "cond": g.group(0, res["xc"][:D], e, pos, kmax, oracle=True)
                    elif w in ("nat", "natK", "natV"):
                        if w != "natV": E.Ks.copy_(nK)
                        if w != "natK": E.Vs.copy_(nV)
                    elif w.startswith("nat"):
                        lo, _, hi = w[3:].partition("-"); s = slice(int(lo), int(hi or lo) + 1); E.Ks[:, s] = nK[:, s]; E.Vs[:, s] = nV[:, s]
                E.commit(pos=pos)
        NL.append(nl); UU += [(u, o) for u, _, _, o in ba]
        for E, _, _ in EN.values(): E.close()
        del N, EN, E, r, sq, g; torch.cuda.empty_cache()
        d = nl[:-1, :, a.m:] - nl[:1, :, a.m:]
        print(i0, round(time.time() - t0), {w: f"{np.nanmean(d[i]):+.1e}" for i, w in enumerate(W)}, flush=True)
np.savez_compressed(f"{O}/kv_m{a.m}_{a.skip_docs:03d}.npz", nll=np.concatenate(NL, 1), writes=np.array(W + ["native_engine"]), uid=np.array([x[0] for x in UU]), off=np.array([x[1] for x in UU]), m=a.m, arm=a.arm)
print("ALLDONE", round(time.time() - t0))
