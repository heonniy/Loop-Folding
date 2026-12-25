"""lf_v11 H5: the LAST lane's correction z4 = y4 + mu + G (phi - m) under four objectives, same features, same rank, same tokens (Ouro).
 l2      |E - G phi|^2                                    E = h4* - y4
 w       token weight 2 KL(p* || p_y) / |E|^2             (how much this token's error costs)
 fisher  (E - G phi)' M_t (E - G phi),  M_t = W' (diag p* - p* p*') W,  p* = softmax(W h4*)   -> quadratic model of KL(p* || p)
 gn      a second Fisher step around the fisher solution (metric and residual at the current p)
Every problem is a convex quadratic in G and solved by conjugate gradients with a ridge; ridge and the final gain are chosen on role cal by KL. The readout and the backbone are frozen.
The sequential target distribution and the labels are used offline only. python scripts/lf_v11_gn.py --model ouro14t --tag B --feats e1,dr,u --lane1 <key of the coefficient file whose lane 1 is kept | -> [--save key]"""
import argparse, glob, json, os
import torch
from lf_v7_roll import setup
from lf_v11_fit import RAW, gram, load, reduce_rank, ridge
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--feats", required=True); ap.add_argument("--lane1", default="-"); ap.add_argument("--save", default=""); ap.add_argument("--orth", type=float, default=0.); ap.add_argument("--n", type=int, default=512); ap.add_argument("--it", type=int, default=40); ap.add_argument("--out", default=""); ap.add_argument("--lams", default="1e-2,1e-1,1"); ap.add_argument("--rank", type=int, default=2048); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); W = model.lm_head.weight.detach().float(); assert model.lm_head.bias is None; del model.model; torch.cuda.empty_cache()
K = ["x0", "h1", "p2", "p3", "h2", "y3", "y4", "hs3", "hs4", "pm1", "pm2", "pm3", "pm4"]; cfg = json.load(open(sorted(glob.glob(f"{RAW}/prof/{a.model}/{a.tag}/config_*fit*.json"))[0])); K += [f"r{l}" for l in cfg["layers"]]
F, w, P, U = load(a.model, a.tag, "fit", K, nfit=a.n); C, wc, Pc, Uc = load(a.model, a.tag, "cal", K); H = F["x0"].shape[-1]; fs = a.feats.split(","); N, Nc = len(w), len(wc)
L1 = None if a.lane1 == "-" else {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in torch.load(f"{RAW}/coef/{a.model}/{a.lane1}.pt", map_location="cpu")["H"]["1.1"].items()}


def feat(d, s, use=fs):
    g = lambda k: d[k][s].float()  # noqa
    def one(k):
        if k == "e1": return g("h2") - g("p2")
        if k == "dr": return g("y3") - g("p3")
        if k == "u": return g("y4") - g("p3")
        if k == "u1": return g("y3") - g("p2")
        if k == "v": return g("h1") - g("x0")
        if k == "b": return g("h1")
        if k == "d": q = feat1(d, s); return g("y3") + q - g("p3")
        return g(k)
    return torch.cat([one(k) for k in use], -1)


def feat1(d, s):
    x = feat(d, s, L1["feats"]) if "d" not in L1["feats"] else feat(d, s, ["e1" if k == "d" else k for k in L1["feats"]])
    if "u" in L1["feats"]: raise SystemExit("lane-1 'u' is y3 - p2: use u1 here")
    return (x - L1["m"].flatten() if "m" in L1 else x) @ L1["V"] @ L1["U"].T + L1.get("mu", 0.)


def orth(d, n):
    """--orth b: the fixed online term b * (part of d = z3 - p3 orthogonal to y4 - p3) (hx:A=ab:a=0:b=<b>) is part of the base; the fit explains what it leaves"""
    if not a.orth: return d["y4"]
    o = []
    for i in range(0, n, 4096):
        s = slice(i, min(i + 4096, n)); r = d["y4"][s].float() - d["p3"][s].float(); q = feat(d, s, ["d"]) if L1 is not None else d["y3"][s].float() - d["p3"][s].float(); r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-9); o.append((d["y4"][s].float() + a.orth * (q - (q * r).sum(-1, keepdim=True) * r)).half())
    return torch.cat(o)


F["yb"], C["yb"] = orth(F, N), orth(C, Nc)
E = lambda d, s: d["hs4"][s].float() - d["yb"][s].float()  # noqa
BS = 4096; bat = lambda n: [slice(i, min(i + BS, n)) for i in range(0, n, BS)]  # noqa


def kl(d, dz, n, P_, gains=(1.,)):
    o = torch.zeros(len(gains), 2, device="cuda"); c = torch.zeros(2, device="cuda")
    for s in bat(n):
        t = torch.log_softmax(d["hs4"][s].float() @ W.T, -1); c.index_add_(0, P_[s], torch.ones(s.stop - s.start, device="cuda")); z = dz(s)
        for i, g in enumerate(gains): q = torch.log_softmax((d["yb"][s].float() + g * z) @ W.T, -1); o[i].index_add_(0, P_[s], (t.exp() * (t - q)).sum(-1))
    return (o / c).tolist()


XX, XT, _, (mx, mt) = gram(lambda s: feat(F, s), lambda s: E(F, s), N, w); sc = torch.stack([XX.diagonal()[i * H:(i + 1) * H].mean() for i in range(len(fs))]).rsqrt().repeat_interleave(H).float(); w1 = w / w.sum()
scg = sc * 1e3 * w.sum().sqrt()      # gram() accumulates 1e6 w x x': with w1 = w / sum(w) the CG features need this scale to have unit second moment
print(a.model, a.tag, fs, "tokens", N, "KL of y4 on cal nat, sol:", kl(C, lambda s: 0 * E(C, s), Nc, Pc)[0], flush=True)
app = lambda G, m, mu: (lambda s, d=C: (feat(d, s) - m) @ G + mu)  # noqa  G [kH,H]
rep = {"y4": kl(C, lambda s: 0 * E(C, s), Nc, Pc)[0]}; GN = (1., .75, .5, .25)


def pick(nm, sols):
    b = None
    for l, (G, mu) in sols.items():
        r = kl(C, app(G, mx, mu), Nc, Pc, GN)
        for g, x in zip(GN, r):
            if b is None or sum(x) < sum(b[2]): b = (l, g, x, G, mu)
    print(f"{nm:8s} lam {b[0]:g} gain {b[1]}  KL {b[2][0]:.4f} {b[2][1]:.4f}", " | all lams at gain 1:", {l: [round(q, 4) for q in kl(C, app(G, mx, mu), Nc, Pc)[0]] for l, (G, mu) in sols.items()}, flush=True); rep[nm] = dict(lam=b[0], gain=b[1], kl=b[2]); return b


LAMS = [float(x) for x in a.lams.split(",")]; best = {"l2": pick("l2", {l: (B, mt) for l, B in zip(LAMS, ridge(XX, XT, H, LAMS))})}
tw = torch.cat([(lambda t, q, e: 2 * (t.exp() * (t - q)).sum(-1) / e.pow(2).sum(-1).clamp_min(1e-6))(torch.log_softmax(F["hs4"][s].float() @ W.T, -1), torch.log_softmax(F["yb"][s].float() @ W.T, -1), E(F, s)) for s in bat(N)]); tw = tw.clamp(min=0., max=tw.quantile(.99) if N < 16e6 else tw.max()); w2 = w1 * tw / (w1 * tw).sum()
X2, T2, _, (m2, t2) = gram(lambda s: feat(F, s), lambda s: E(F, s), N, w2); s2 = {l: (B, t2 + (mx - m2) @ B) for l, B in zip(LAMS, ridge(X2, T2, H, LAMS))}; best["w"] = pick("w", s2); del X2, T2


def cg(G0, mu0, lam, it, at_fit):
    """min sum w |r_t - dG' x - dmu|^2_{M_t} + lam |G|^2 around (G0, mu0); M_t at p* (at_fit False) or at the current p; preconditioner = second moment of phi"""
    Lc = torch.linalg.cholesky((sc[:, None].double() * XX * sc[None].double()) + max(lam, 1e-3) * torch.eye(len(scg), device="cuda", dtype=torch.float64)).float(); x_ = lambda s: (feat(F, s) - mx) * scg  # noqa
    def hv(G, mu, rhs=False):
        gG, gm = torch.zeros_like(G), torch.zeros_like(mu)
        for s in bat(N):
            x = x_(s); cur = F["yb"][s].float() + (x / scg) @ G0 + mu0; pt = torch.softmax((F["hs4"][s].float() if not at_fit or rhs else cur) @ W.T, -1)
            if rhs: q = torch.softmax(cur @ W.T, -1); g = (pt - q) if at_fit else None
            if not rhs or not at_fit: dl = ((x @ G + mu) if not rhs else (F["hs4"][s].float() - cur)) @ W.T; g = pt * dl - pt * (pt * dl).sum(-1, keepdim=True)
            z = (g @ W) * w1[s, None]; gG += x.T @ z; gm += z.sum(0)
        return gG, gm
    G, mu = torch.zeros(len(scg), H, device="cuda"), torch.zeros(H, device="cuda"); bG, bm = hv(G, mu, True); G0s = G0 / scg[:, None]; tr = lam * scale; bG = bG - tr * G0s; pc = lambda r: (torch.cholesky_solve(r[0], Lc), r[1])  # noqa
    assert abs(float((x_(slice(0, 4096)) ** 2).mean()) - 1) < 1., "feature scale"
    r = (bG, bm); z = pc(r); p = z; rz = sum((u * v).sum() for u, v in zip(r, z)); r0 = rz
    for i in range(it):
        q = hv(*p); q = (q[0] + tr * p[0], q[1]); al = rz / sum((u * v).sum() for u, v in zip(p, q)); G, mu = G + al * p[0], mu + al * p[1]; r = tuple(u - al * v for u, v in zip(r, q)); z = pc(r); n = sum((u * v).sum() for u, v in zip(r, z)); p = tuple(u + n / rz * v for u, v in zip(z, p)); rz = n
        if rz < 1e-6 * r0: break
    return G0 + G * scg[:, None], mu0 + mu, float(rz / r0)


with torch.no_grad():
    scale = float(sum((w1[s, None] * (torch.softmax(F["hs4"][s].float() @ W.T, -1) @ W ** 2 - (torch.softmax(F["hs4"][s].float() @ W.T, -1) @ W) ** 2)).sum() for s in bat(N)) / H)      # mean diagonal of the Fisher metric
    b = best["l2"]; sol = {}
    for l in LAMS: G, mu, c = cg(b[3] * 0, mt * 0, l, a.it, False); sol[l] = (G, mu); print("fisher", l, "relative CG residual", f"{c:.1e}", flush=True)
    best["fisher"] = pick("fisher", sol); f = best["fisher"]; G, mu, c = cg(f[1] * f[3], f[1] * f[4], f[0], a.it, True); best["gn"] = pick("gn", {f[0]: (G, mu)})
os.makedirs("analysis/lf_v11/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v11/fit/GN_{a.model}_{a.tag}{a.out}.json", "w"))
if a.save:
    for nm, b in best.items():
        V, Uf = reduce_rank(b[1] * b[3], XX, a.rank); ent = {"1.2": dict(feats=fs, V=V.cpu(), U=Uf.cpu(), m=mx.view(len(fs), H).cpu(), mu=(b[1] * b[4]).cpu())}
        if L1 is not None: ent["1.1"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in L1.items()}
        f = f"{RAW}/coef/{a.model}/{a.save}_{nm}.pt"; torch.save({"H": ent, "meta": dict(vars(a), objective=nm, lam=b[0], gain=b[1], profile_arm=cfg["arm"], profile_id=cfg["arm_id"])}, f)
    print("saved")
print("ALLDONE")
