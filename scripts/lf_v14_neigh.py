"""S2: can lanes that already ran tell the response of a lane to its input error?  T = F(x + d) - F(x), exact, same bank and history (traces of a real rollout; fit and cal documents disjoint, both panels same weight).
Ouro  T2: d = h2 - p2, T = h*3 - y3      T3: d = z3 - p3 (the deployed estimate), T = F_3(z3) - y4       Huginn w.j: d = h* - x, T = h* - y of the next depth
DX, DY = input / output differences of neighbouring lanes of the SAME call.  c = ridge(d on DX), mu relative to the mean diagonal, chosen on fit documents.
rows  gain: one number x d | A d | DY c | DY c + A (d - DX c) | the same with DY of another token, lanes permuted, random DY of equal norm | orth: d split along / across the observed change y - x, one map each
      state: sum_k g_k(I) A_k d, g = 4 observables, against a plain map of the same number of scalars | region: shared map + one residual map for each of 4 regions of the observables (k-means on fit)
R2 = 1 - |T - That|^2 / |T|^2 pooled over cal tokens; cos = mean cosine.  python scripts/lf_v14_neigh.py --model M [--files 12]   -> analysis/lf_v14/neigh_<model>.json"""
import argparse, glob, json, os, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--files", type=int, default=12); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--sel", default=""); a = ap.parse_args(); torch.set_grad_enabled(False); t0 = time.time()
O = a.model[0] == "o"; P = f"{os.environ['LF_RAW']}/lf_v13/prof/{a.model}/" + ("R1" if O else "N"); PN = ("nat", "sol"); out = {}; sel = a.sel.split(",") if a.sel else ["T2", "T3"] if O else ["1.1", "1.4", "4.4", "7.1", "7.6"]
cfg = json.load(open(sorted(glob.glob(f"{P}/config_*.json"))[0])); segs = cfg["segs"]; n_ = lambda t: t.norm(dim=-1, keepdim=True)  # noqa


def load(p, role, s):
    for f in sorted(glob.glob(f"{P}/{p}_{role}_*.pt"))[:a.files if role == "fit" else 99]:
        d = torch.load(f, map_location="cpu", mmap=True, weights_only=False); g = lambda k: d[k].cuda().float()  # noqa
        if O:
            X, Y = torch.stack([g("h1"), g("p2"), g("p3")], 1), torch.stack([g("h2"), g("y3"), g("y4")], 1); j = int(s[1]) - 1; dd, T = (Y[:, 0] - X[:, 1], g("hs3") - Y[:, 1]) if j == 1 else (g("z3") - X[:, 2], g("F3z") - Y[:, 2])
        else:
            w, j = map(int, s.split(".")); X, Y, h = g(f"X{w}"), g(f"Y{w}"), d["hs"]; q = segs[w][0] + j; dd, T = h[:, q].cuda().float() - X[:, j], h[:, q + 1].cuda().float() - Y[:, j]
        yield X, Y, dd, T, j


def nb(X, Y, d, mu, how="own"):
    DX, DY = X[:, 1:] - X[:, :-1], Y[:, 1:] - Y[:, :-1]; G = DX @ DX.transpose(1, 2); m = G.shape[-1]; c = torch.linalg.solve(G + mu * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(m, device=G.device), DX @ d[..., None])
    if how == "token": DY = DY.roll(97, 0)
    if how == "perm": DY = DY.roll(1, 1)
    if how == "random": r = torch.randn_like(DY); DY = r / n_(r) * n_(DY)
    return (DY.transpose(1, 2) @ c)[..., 0], d - (DX.transpose(1, 2) @ c)[..., 0]


def obs(X, Y, d, j):
    u = Y[:, j] - X[:, j]; cs = lambda p, q: (p * q).sum(-1, keepdim=True) / (n_(p) * n_(q)).clamp_min(1e-9)  # noqa
    return torch.cat([(n_(d) / n_(X[:, j])).log(), cs(d, u), (n_(u) / n_(X[:, j])).log(), cs(d, X[:, j])], -1)


class Mom:
    def __init__(s): s.o = {p: [0., 0., 0] for p in PN}
    def add(s, p, F, T): q = s.o[p]; q[0] = q[0] + (F.T @ F).double(); q[1] = q[1] + (F.T @ T).double(); q[2] += len(F)
    def fit(s, r, lam=1e-3):
        A, B = (sum(s.o[p][i] / s.o[p][2] for p in PN) / 2 for i in (0, 1)); k = 1 / A.diagonal().clamp_min(1e-30).sqrt(); W = k[:, None] * torch.linalg.solve(k[:, None] * A * k[None] + lam * torch.eye(len(A), dtype=A.dtype, device=A.device), k[:, None] * B)
        if r and r < W.shape[1]: Q = torch.linalg.eigh(W.T @ A @ W)[1][:, -r:]; W = W @ Q @ Q.T      # reduced-rank regression
        return W.float()


for s in sel:
    fit = lambda: ((p, *q) for p in PN for q in load(p, "fit", s))  # noqa
    best = {}      # mu: smallest error of g * DY c on fit
    S = {mu: [0., 0., 0.] for mu in (1e-2, .1, 1., 10., 100.)}; Z = []
    for p, X, Y, d, T, j in fit():
        for mu in S: v, _ = nb(X, Y, d, mu); q = S[mu]; q[0] += float((v * T).sum()); q[1] += float(v.pow(2).sum()); q[2] += float(T.pow(2).sum())
        Z.append(obs(X, Y, d, j)[::7])
    r2 = {mu: q[0] ** 2 / q[1] / q[2] for mu, q in S.items()}; mu = max(r2, key=r2.get); Z = torch.cat(Z); zm, zs = Z.mean(0), Z.std(0); Zn = (Z - zm) / zs; g_ = torch.Generator("cuda").manual_seed(0); C = Zn[torch.randperm(len(Zn), device="cuda", generator=g_)[:4]]
    for _ in range(25): k = torch.cdist(Zn, C).argmin(1); C = torch.stack([Zn[k == i].mean(0) if (k == i).any() else C[i] for i in range(4)])
    one = lambda t: torch.cat([t, torch.ones_like(t[:, :1])], -1)  # noqa
    m0 = Mom(); [m0.add(p, one(d), T) for p, X, Y, d, T, j in fit()]; A0 = m0.fit(a.rank); Q0 = torch.linalg.svd(A0[:-1], full_matrices=False)[0][:, :a.rank]; Afull = m0.fit(0); H = d.shape[1]
    def split(X, Y, d, j): u = Y[:, j] - X[:, j]; pr = (d * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u; return torch.cat([pr, d - pr], -1)  # noqa
    st = lambda X, Y, d, j: ((d @ Q0)[:, :, None] * one(((obs(X, Y, d, j) - zm) / zs).clamp(-3, 3))[:, None]).flatten(1)  # noqa
    def rg(X, Y, d, j): k = torch.cdist((obs(X, Y, d, j) - zm) / zs, C).argmin(1); o = torch.zeros(len(d), 4, a.rank, device="cuda"); o[torch.arange(len(d)), k] = d @ Q0; return o.flatten(1)  # noqa
    V = {"A d": (None, lambda X, Y, d, j: d, a.rank), f"A d rank {5 * a.rank}": (None, lambda X, Y, d, j: d, 5 * a.rank), "A d full rank": (None, lambda X, Y, d, j: d, 0), "orth": (None, split, a.rank), "state": (None, st, 0), "region (residual)": ("A0", rg, 0)}
    for h in ("own", "token", "perm", "random"): V[f"DY c {h} + A rest"] = (h, lambda X, Y, d, j, h=h: d - GY[h] * (d - nb(X, Y, d, mu, h)[1]), a.rank); V[f"DY c {h}, A d"] = (h, lambda X, Y, d, j: d, a.rank)
    GY = {}
    for h in ("own", "token", "perm", "random"):      # every source gets its own fitted shrinkage, controls included
        torch.manual_seed(0); q = [0., 0.]
        for p, X, Y, d, T, j in fit(): v = nb(X, Y, d, mu, h)[0]; q[0] += float((v * T).sum()); q[1] += float(v.pow(2).sum())
        GY[h] = q[0] / q[1]
    def bs(b, X, Y, d): return 0. if b is None else one(d) @ A0 if b == "A0" else GY[b] * nb(X, Y, d, mu, b)[0]  # noqa
    W = {}
    for n, (b, f, r) in V.items():
        M = Mom(); torch.manual_seed(0); [M.add(p, one(f(X, Y, d, j)), T - bs(b, X, Y, d)) for p, X, Y, d, T, j in fit()]; W[n] = M.fit(r)
    R = {}; gd = float(sum((d * T).sum() for _, X, Y, d, T, j in fit()) / sum(d.pow(2).sum() for _, X, Y, d, T, j in fit())); gy = S[mu][0] / S[mu][1]; torch.manual_seed(1)
    for p in PN:
        for X, Y, d, T, j in load(p, "cal", s):
            E = {"gain d": gd * d, "gain DY c": gy * nb(X, Y, d, mu)[0], **{n: bs(b, X, Y, d) + one(f(X, Y, d, j)) @ W[n] for n, (b, f, r) in V.items()}}
            for n, v in E.items(): q = R.setdefault(n, {}).setdefault(p, [0., 0., 0., 0]); q[0] += float((T - v).pow(2).sum()); q[1] += float(T.pow(2).sum()); q[2] += float(torch.cosine_similarity(v, T, dim=-1).sum()); q[3] += len(T)
    out[s] = dict(mu=mu, shrink=GY, mu_fit_r2=r2, tokens={p: R["A d"][p][3] for p in PN}, rows={n: {p: dict(r2=round(1 - q[0] / q[1], 4), cos=round(q[2] / q[3], 4)) for p, q in v.items()} for n, v in R.items()})
    print(f"\n## {a.model} {s} mu {mu} shrink { {k: round(v, 3) for k, v in GY.items()} } tokens {out[s]['tokens']} {time.time() - t0:.0f}s"); [print(f"  {n:24s} R2 {v['nat']['r2']:+.3f} {v['sol']['r2']:+.3f}  cos {v['nat']['cos']:.3f} {v['sol']['cos']:.3f}") for n, v in sorted(out[s]["rows"].items(), key=lambda t: -t[1]["nat"]["r2"])]
    os.makedirs("analysis/lf_v14", exist_ok=True); json.dump(out, open(f"analysis/lf_v14/neigh_{a.model}.json", "w"), indent=1)
print("ALLDONE", round(time.time() - t0))
