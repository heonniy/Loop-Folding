"""lf_v13 separate cost group: the first k blocks of lane 2 (and lane 3) are re-run with the corrected input, the rest of the call is replaced by a calibrated linear map of the exact change after block k.
T2_hat = M2_k D2_k, z3 = y3 + T2_hat -> last lane: orthogonal corrector, or T3_hat = M3_k D3_k (upper bound: D3 taken from the exact middle state). python scripts/lf_v13_early.py --model ouro14t"""
import argparse, glob, json, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, RAW
from loopfold import lf_v13_docs, corrop_v3 as V
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args(); lf_v13_docs.install(); spec, md, tok = setup(a.model, "bf16"); LM = md.lm_head.weight.detach().float(); del md.model.layers; torch.cuda.empty_cache(); PR = f"{RAW}/lf_v13/prof/{a.model}/Nearly"; H = LM.shape[1]; BETA = dict(ouro14t=.25, ouro26t=.5)[a.model]; EL = (1, 2, 4, 6, 8, 12); rep = {}; t0 = time.time()


def data(role):
    q, P, U, NX, SC = {}, [], [], [], []
    for pi, p in enumerate(("nat", "sol")):
        for s in sorted({int(f.split("_")[-2]) for f in glob.glob(f"{PR}/{p}_{role}_*.pt")}):
            cfg = json.load(open(f"{PR}/config_{p}_{role}_{s:04d}.json")); docs, sha = get_docs(tok, p, role, cfg["n_docs"], s, "ouro", 256, 256, "lf_v13"); assert sha == cfg["split"]; docs.sort(key=lambda r: len(r[2]))
            for f in sorted(glob.glob(f"{PR}/{p}_{role}_{s:04d}_*.pt")):
                d = torch.load(f, map_location="cpu", mmap=True)
                for k in ["p3", "y3", "y4", "z4", "hs3", "hs4"] + [f"D{i}_{l}" for i in (2, 3) for l in EL]: q.setdefault(k, []).append(d[k].cuda())
                P += [pi] * len(d["ix"]); U += [pi * 100000 + s + int(i) for i in d["ix"][:, 0]]; NX += [docs[int(i)][2][int(k) + 1] for i, k in d["ix"]]; SC.append(d["sc"])
    o = {k: torch.cat(v) for k, v in q.items()}; o["P"], o["U"], o["nx"], o["sc"] = torch.tensor(P).cuda(), torch.tensor(U).cuda(), torch.tensor(NX).cuda(), torch.cat(SC).cuda(); c = torch.bincount(o["P"], minlength=2).float(); o["w"] = 1 / c[o["P"]] / 2; return o


F, C = data("fit"), data("cal"); print(a.model, len(F["P"]), len(C["P"]), round(time.time() - t0), flush=True); ch = lambda N, b=4096: [slice(i, min(N, i + b)) for i in range(0, N, b)]; f_ = lambda o, k, s: o[k][s].float(); orth = lambda d, u: d - (d * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u  # noqa
nll = lambda o, zf: torch.cat([-torch.log_softmax(zf(s) @ LM.T, -1).gather(-1, o["nx"][s][:, None])[:, 0] for s in ch(len(o["P"]))])  # noqa
rng = np.random.default_rng(0); base = nll(C, lambda s: f_(C, "z4", s))


def ci(v):
    r = []
    for p in (0, 1):
        m = C["P"] == p; _, ix = torch.unique(C["U"][m], return_inverse=True); n = torch.zeros(int(ix.max()) + 1, device="cuda", dtype=torch.float64).index_add_(0, ix, v[m].double()).cpu().numpy(); c = torch.bincount(ix).cpu().numpy(); b = rng.integers(0, len(n), (4000, len(n))); q = n[b].sum(1) / c[b].sum(1); r.append([round(float(x), 5) for x in (n.sum() / c.sum(), *np.percentile(q, [2.5, 97.5]))])
    return r


def fit(xk, tgt, lam=.1, r=None):
    XX, XY = torch.zeros(H, H, dtype=torch.float64, device="cuda"), torch.zeros(H, H, dtype=torch.float64, device="cuda")
    for s in ch(len(F["P"]), 16384): x, w = f_(F, xk, s), F["w"][s, None]; XX += ((x * w).T @ x).double(); XY += ((x * w).T @ tgt(F, s)).double()
    A = XX.clone(); A.diagonal().add_(lam * XX.diagonal().mean()); M = torch.linalg.solve(A, XY)
    if r: Q = torch.linalg.eigh(M.T @ XX @ M)[1][:, -r:]; M = M @ Q @ Q.T
    return M.float()


def out(n, zf, **k): v = nll(C, zf) - base; rep[n] = dict(dnll=ci(v), **k); print(f"{n:58s}", " ".join(f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ' '}" for q in rep[n]["dnll"]), k, flush=True)  # noqa


T2, T3 = lambda o, s: f_(o, "hs3", s) - f_(o, "y3", s), lambda o, s: f_(o, "hs4", s) - f_(o, "y4", s)  # noqa
r2 = lambda q, t: [round(float(1 - (q[C["P"] == p] - t[C["P"] == p]).pow(2).sum() / t[C["P"] == p].pow(2).sum()), 3) for p in (0, 1)]; al = lambda fn: torch.cat([fn(s) for s in ch(len(C["P"]))])  # noqa
last = lambda z3, s, be: V.retract(f_(C, "y4", s) + be * orth(z3 - f_(C, "p3", s), f_(C, "y4", s) - f_(C, "p3", s)), f_(C, "y4", s))  # noqa
out("exact last output", lambda s: f_(C, "hs4", s)); out("exact middle state, orthogonal corrector x2", lambda s: last(f_(C, "hs3", s), s, 2 * BETA))
for l in EL:
    for r in ((None, 128) if l in (4, 6) else (None,)):
        M2, M3 = fit(f"D2_{l}", T2, r=r), fit(f"D3_{l}", T3, r=r); z3 = lambda s: V.retract(f_(C, "y3", s) + f_(C, f"D2_{l}", s) @ M2, f_(C, "y3", s)); a2, a3 = (r2(al(lambda s: f_(C, f"D{i}_{l}", s) @ M), al(lambda s: t(C, s))) for i, M, t in ((2, M2, T2), (3, M3, T3)))  # noqa
        for be in (BETA, 2 * BETA): out(f"first {l} blocks of lane 2 + map r{r}, last orthogonal {be}", lambda s: last(z3(s), s, be), r2=a2)
        for g in (.75, 1.): out(f"first {l} blocks of lane 3 (exact z3) + map r{r} gain {g}", lambda s: V.retract(f_(C, "y4", s) + g * f_(C, f"D3_{l}", s) @ M3, f_(C, "y4", s)), r2=a3)
os.makedirs("analysis/lf_v13/ouro", exist_ok=True); json.dump(rep, open(f"analysis/lf_v13/ouro/{a.model}_early.json", "w"), indent=0); print("ALLDONE", round(time.time() - t0))
