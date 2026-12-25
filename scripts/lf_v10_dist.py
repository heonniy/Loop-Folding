"""lf_v10 P-D: accuracy of the cross-token predictors by input distance k, on the trajectory of the frozen baseline (own history, BF16, dev). Every predictor sees the
same key and the same past tokens; none of them enters the rollout. Displacements are taken from the anchor b (h1 in the first window and in Ouro, the deepest
carry later). Two targets: y = the raw parallel output of the same window at depth a'+k, h* = the sequential state of the same token under the same history.
Stored per (predictor, window, k, target, metric, document): sum and count."""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int, RAW
from lf_v10_jobs import body
from loopfold.lf_v10_rig import ALLOW, Arm10, Eng10, Mem, Op10, Rig10
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--panel", required=True); ap.add_argument("--out", default="dist")
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("every", 4), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
R32 = "M=32:g=e"
OPS = {"one-step M8 g.25 (v9)": "m:t=o:M=8:g=.25", "one-step": f"m:t=o:{R32}", "trajectory": f"m:t=tr:{R32}", "trajectory, own search per k": f"m:t=tr:{R32}:sep=1", "residual to ex": f"m:t=rx:{R32}",
       "previous token": "m:t=tr:M=32:g=.25:m=last", "mean of memory": "m:t=tr:M=32:g=.25:m=mean", "control: pairs shuffled": f"m:t=tr:{R32}:sh=1", "control: distance reversed": f"m:t=tr:{R32}:ks=1"}
docs, _ = get_docs(tok, a.panel, "dev", a.n_docs, a.skip_docs, fam, a.P, a.N); uid = [u for u, _, _ in docs]; ACC = {}; OUT = f"{RAW}/lf_v10/{a.out}/{a.model}/{a.panel}"; os.makedirs(OUT, exist_ok=True); t0 = time.time()


def add(key, d0, val, ok):
    s = ACC.setdefault(key, [np.zeros(len(docs)), np.zeros(len(docs))]); v, w = val.double().cpu().numpy(), (ok & torch.isfinite(val)).cpu().numpy(); s[0][d0:d0 + len(v)] += np.where(w, np.nan_to_num(v), 0); s[1][d0:d0 + len(v)] += w


class Tap:
    def __init__(s, r): s.r, s.on, s.mem, s.hs = r, False, {}, None

    def __call__(s, c):
        r, E, si = s.r, s.r.E, c["si"]
        if si not in r.arm.win: return
        av, K = r.arm.win[si]; st = {**c["com"], **c["tail"]}; bb, a_ = st[av], c["a"]; v = bb - st[av - 1]; Y = [c["Y"][av + k - 1 - a_] for k in range(1, K + 1)]
        ex = [sum(.25 ** q for q in range(1, k + 1)) * v for k in range(1, K + 1)]
        if s.on:
            if s.hs is None: keep = r._keep(); s.hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(keep)
        w = "first" if si == min(r.arm.win) else "later"; T = {"y": [y - bb for y in Y], "h*": [s.hs[av + k] - bb for k in range(1, K + 1)]} if s.on else {}
        P = {"ex .25": (torch.stack(ex), None)}
        for nm, op in OPN.items():
            sep, H = bool(op("sep")), E.H; M = s.mem.setdefault((nm, si), [Mem(E.B, int(op("M", 8)), 1 if sep else K, H, 0, E.dev) for _ in range(K if sep else 1)])
            keys = [bb - st[max(av - k, 0)] if max(av - k, 0) in st else v for k in range(1, K + 1)] if sep else [v]
            if s.on:
                q = [m.predict(kk, None, op) for m, kk in zip(M, keys)]; J, ok = torch.cat([t[0] for t in q]), torch.cat([t[1] for t in q]); base = torch.stack(ex) if op("t") == "rx" and av != a_ else torch.zeros_like(J)
                P[nm] = (base + torch.where(ok[..., None], J, 0.), ok)
            t = op("t"); W = torch.stack([Y[0] - bb] * K if t == "o" else [y - bb for y in Y] if t == "tr" else [y - bb - (x if av != a_ else 0 * x) for y, x in zip(Y, ex)])
            for n, m in enumerate(M): m.push(keys[n], W[n:n + 1] if sep else W)
        for nm, (J, ok) in P.items():
            if not s.on: break
            for k in range(K):
                val = s.val if ok is None else s.val & ok[k]
                if ok is not None: add((nm, w, k + 1, "-", "valid"), s.d0, ok[k].float(), s.val)
                for tn, t in T.items():
                    na, nt = J[k].norm(dim=-1), t[k].norm(dim=-1); live = val & (nt > 0) & (na > 0)
                    for m, x in (("cos", (J[k] * t[k]).sum(-1) / (na * nt).clamp_min(1e-30)), ("rat", na / nt), ("res", (J[k] - t[k]).norm(dim=-1) / nt)): add((nm, w, k + 1, tn, m), s.d0, x, live)


OPN = {n: Op10(s) for n, s in OPS.items()}
with torch.no_grad():
    for i0 in range(0, len(docs), a.bd):
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl="triton"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig10(E, Arm10("x=" + body(a.model), D), mem=torch.stack(st, 1)); tp = r.tap = Tap(r); tp.d0 = i0
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids = torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"); tp.on, tp.hs = k % a.every == 0 and k > 0, None; tp.val = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda")
            h0, e, c = r.begin(ids, pos, km); r.run10(h0, e, pos, km); E.commit(pos=pos)
        r.tap = None; r.close(); E.close(); del E, r, tp; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), flush=True)
ks = list(ACC); np.savez_compressed(f"{OUT}/d{a.skip_docs:03d}.npz", keys=np.array(["\t".join(map(str, k)) for k in ks]), sum=np.array([ACC[k][0] for k in ks]), cnt=np.array([ACC[k][1] for k in ks]), uid=np.array(uid)); print("ALLDONE", round(time.time() - t0))
