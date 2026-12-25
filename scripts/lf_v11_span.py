"""lf_v11 P1: is retrieval failing or is the information missing? One snapshot stream (trace of B, role dev, every token), the last M tokens of the SAME request.
target w*_k = h*_{r+k} - b (offline label). W = past displacements of a bank: raw (parallel outputs), adopted (states kept), oracle (past h*, never available online).
 a   top-n by cos(v, v_past), ridge coefficients of v on the past v, explained-fraction gain  (the online rule)
 a1  the same neighbours, plain mean
 b   best single past token after the fact: by direction (cos) and by L2 with a non-negative scale
 c   oracle coefficients inside a's neighbours: free least squares and non-negative
 d   oracle coefficients inside the whole memory (free, ridge 1e-2 relative)
 controls for c / d: the same number of vectors from ANOTHER request (matched shuffle) and isotropic random vectors of the same norms -> how much any space of this size explains
Oracles use the label; they are ceilings for a rule of this form in hidden space, not bounds on PPL. recall@q: is the best direction among a's first q neighbours."""
import argparse, glob, json, os
import torch
from lf_v11_fit import RAW, load
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="B1"); ap.add_argument("--role", default="dev"); ap.add_argument("--Ms", default="8,32,128"); ap.add_argument("--ns", default="1,4,8"); a = ap.parse_args(); O = a.model[0] == "o"
cfg = json.load(open(sorted(glob.glob(f"{RAW}/prof/{a.model}/{a.tag}/config_*_{a.role}_*.json"))[0])); win = {int(k): v for k, v in cfg["win"].items()}; segs = cfg["segs"]; WIN = [1] if O else [1, 2, 4]; ACC = {}


def add(key, pred, t, P):
    na, nb = pred.norm(dim=-1), t.norm(dim=-1); c = (pred * t).sum(-1) / (na * nb).clamp_min(1e-12)
    for p in (0, 1):
        m = P == p; z = ACC.setdefault((*key, p), [0.] * 6); z[0] += float((pred - t).pow(2).sum(-1)[m].sum()); z[1] += float((t * t).sum(-1)[m].sum()); z[2] += float(c[m & (na > 0)].sum()); z[3] += float((m & (na > 0)).sum()); z[4] += float(m.sum()); z[5] += float((na / nb.clamp_min(1e-12))[m].sum())


def ls(W, t, ok, lam):
    """W [T,M,H], t [T,H] -> fitted t, coefficients, effective rank"""
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-9); X = W / n * ok[..., None]; Gm = X @ X.transpose(1, 2); r = (X @ t[..., None])[..., 0]; c = torch.linalg.solve(Gm + lam * torch.eye(X.shape[1], device=t.device), r); ev = torch.linalg.eigvalsh(Gm).clamp_min(0); er = ev.sum(-1) ** 2 / (ev ** 2).sum(-1).clamp_min(1e-9); return (X.transpose(1, 2) @ c[..., None])[..., 0], c / n[..., 0], er


def nn(W, t, ok, it=200):
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-9); X = W / n * ok[..., None]; Gm = X @ X.transpose(1, 2); r = (X @ t[..., None])[..., 0]; L = Gm.abs().sum(-1).max(-1).values.clamp_min(1e-6)[:, None]; c = torch.zeros_like(r)
    for _ in range(it): c = (c + (r - (Gm @ c[..., None])[..., 0]) / L).clamp_min(0)
    return (X.transpose(1, 2) @ c[..., None])[..., 0]


info = {}
with torch.no_grad():
    for si in WIN:
        av, K = win[si]; ks = ["x0", "h1", "h2", "y3", "z3", "hs3"] if O else ["x0", "Y0", "hs", f"Y{si}", f"Z{si}"] + ([f"Z{si - 1}"] if si > 1 else []); d, _, P, U = load(a.model, a.tag, a.role, ks); g = torch.Generator(device="cuda").manual_seed(0); docs = U.unique(); prev = {}
        for u in docs:
            ix = (U == u).nonzero()[:, 0]; T = len(ix)
            if T < 16: continue
            f = lambda k, *q: d[k][(ix, *q)].float()  # noqa
            if O: b, bm = f("h1"), f("x0"); hs = [f("h2"), f("hs3")]; raw = [f("h2"), f("y3")]; ad = [f("h2"), f("z3")]
            else:
                a0 = segs[si][0]; pa = segs[si - 1][0]; b, bm = (f("Y0", 0), f("x0")) if si == 1 else (f(f"Z{si - 1}", av - pa), f(f"Z{si - 1}", av - 1 - pa)); KK = [1, 2, 3] if si > 1 else [1, 2, 4, 7]; KK = [k for k in KK if k <= K]; hs = [f("hs", av + k) for k in KK]; raw = [f(f"Y{si}", av + k - 1 - a0) for k in KK]; ad = [f(f"Z{si}", av + k - a0) for k in KK]
            KK = [1, 2] if O else KK; v = b - bm; S = {"raw": [x - b for x in raw], "adopted": [x - b for x in ad], "oracle": [x - b for x in hs]}; p0 = int(P[ix[0]]); sl = torch.arange(8, T, 4, device="cuda"); Pp = torch.full((len(sl),), p0, device="cuda"); H = b.shape[-1]
            for qi, k in enumerate(KK):
                t = S["oracle"][qi][sl]; key = lambda *x: (si, k, *x)  # noqa
                for nm, x in (("copy", 0 * t), ("linear k v", k * v[sl]), ("damped .25", sum(.25 ** q for q in range(1, k + 1)) * v[sl])): add(key("-", 0, 0, nm), x, t, Pp)
                for M in map(int, a.Ms.split(",")):
                    ps = sl[:, None] - 1 - torch.arange(M, device="cuda")[None]; ok = ps >= 0; ps = ps.clamp_min(0); Vp = v[ps]; cs = torch.nn.functional.cosine_similarity(Vp, v[sl][:, None], dim=-1).masked_fill(~ok, -2)
                    for bk, Wk in S.items():
                        W = Wk[qi][ps] * ok[..., None]; ct = torch.nn.functional.cosine_similarity(W, t[:, None], dim=-1).masked_fill(~ok, -2); bi = ct.argmax(1)
                        if bk == "raw" or M == 32:
                            best = W.gather(1, bi[:, None, None].expand(-1, 1, H))[:, 0]; add(key(bk, M, 1, "b best single, direction (true length)"), best / best.norm(dim=-1, keepdim=True).clamp_min(1e-9) * t.norm(dim=-1, keepdim=True), t, Pp); sc = ((best * t).sum(-1, keepdim=True) / best.pow(2).sum(-1, keepdim=True).clamp_min(1e-9)).clamp_min(0); add(key(bk, M, 1, "b best single, L2"), sc * best, t, Pp)
                            pr, c, er = ls(W, t, ok, 1e-2); add(key(bk, M, M, "d oracle coefficients, whole memory"), pr, t, Pp); q = info.setdefault((si, k, bk, M, p0), [0, 0, 0]); q[0] += float(er.sum()); q[1] += float(c.abs().sum()); q[2] += len(sl); add(key(bk, M, 1, "last token g .25"), .25 * W[:, 0], t, Pp); add(key(bk, M, M, "mean of memory g .5"), .5 * W.sum(1) / ok.sum(1)[:, None], t, Pp)
                        for n in map(int, a.ns.split(",")):
                            if n > M or (bk != "raw" and M != 32): continue
                            s_, nx = cs.topk(n, 1); kp = s_ > 0; gx = lambda q: q.gather(1, nx[..., None].expand(-1, -1, H))  # noqa
                            Wn, Vn = gx(W) * kp[..., None], gx(Vp) * kp[..., None]; fv, cc, _ = ls(Vn, v[sl], kp, 1e-2); fr = (1 - (fv - v[sl]).pow(2).sum(-1) / v[sl].pow(2).sum(-1)).clamp(0, 1)[:, None]; add(key(bk, M, n, "a retrieval + ridge + explained gain"), fr * (cc[..., None] * Wn).sum(1), t, Pp); add(key(bk, M, n, "a1 retrieval, mean g .5"), .5 * Wn.sum(1) / kp.sum(1).clamp_min(1)[:, None], t, Pp)
                            rn = torch.rand(cs.shape, device="cuda", generator=g).masked_fill(~ok, -1).topk(n, 1).indices; add(key(bk, M, n, "random past tokens, mean g .5"), .5 * W.gather(1, rn[..., None].expand(-1, -1, H)).mean(1), t, Pp); add(key(bk, M, n, "c oracle coefficients, retrieved"), ls(Wn, t, kp, 1e-2)[0], t, Pp); add(key(bk, M, n, "c oracle nonneg, retrieved"), nn(Wn, t, kp), t, Pp)
                            if bk == "raw": q = info.setdefault((si, k, "recall", M, p0, n), [0, 0]); q[0] += float((nx == bi[:, None]).any(1).sum()); q[1] += len(sl)
                    W = S["raw"][qi][ps] * ok[..., None]; r = torch.randn(W.shape, device="cuda", generator=g); r = r / r.norm(dim=-1, keepdim=True) * W.norm(dim=-1, keepdim=True); add(key("raw", M, M, "d control: isotropic, same norms"), ls(r, t, ok, 1e-2)[0], t, Pp)
                    if (p0, qi) in prev: o = prev[(p0, qi)]; ps2 = ps % len(o); add(key("raw", M, M, "d control: another request"), ls(o[ps2] * ok[..., None], t, ok, 1e-2)[0], t, Pp)
            for qi in range(len(KK)): prev[(p0, qi)] = S["raw"][qi]
        del d; torch.cuda.empty_cache()
L = [f"{a.model}: 1 - |err|^2/|w*|^2, mean cosine, norm ratio (nat | sol). window, k, bank, M, n, rule"]; J = {}
for k in sorted({k[:-1] for k in ACC}, key=str):
    r = [ACC.get((*k, p)) for p in (0, 1)]; q = [(1 - z[0] / z[1], z[2] / max(z[3], 1) if z[3] else float("nan"), z[5] / z[4]) if z else None for z in r]; J["|".join(map(str, k))] = q; L.append(f"w{k[0]} k{k[1]} {k[2]:8s} M{k[3]:<4d} n{k[4]:<4d}{k[5]:44s}" + " | ".join("%+.3f %.3f %.2f" % z if z else "-" for z in q))
for k, q in sorted(info.items(), key=str): L.append(f"info {k}: " + (f"recall {q[0] / q[1]:.3f}" if k[2] == "recall" else f"effective rank {q[0] / q[2]:.1f}, |c|_1 {q[1] / q[2]:.2f}")); J["info|" + "|".join(map(str, k))] = q
os.makedirs("analysis/lf_v11/span", exist_ok=True); json.dump(J, open(f"analysis/lf_v11/span/{a.model}.json", "w")); open(f"analysis/lf_v11/span/{a.model}.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L[:1]), len(L)); print("ALLDONE")
