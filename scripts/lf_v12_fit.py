"""lf_v12 closed-form fits: one trajectory basis for prediction and correction (docs/LF_V12_TRAJECTORY_CORRECTION.md section 3). No gradient training, no backbone change.
Traces: the lf_v11 rollouts (roles fit / cal, own history, labels h* from the sequential run under the same history).
kind traj  W_k = h*_{av+k} - b, k = 1..K'  ~ mu_k + D_k a;  a- = V'(phi - m);  q_k = b + mu_k + D_k a-;   nu = (first new output) - q_1
kind err   W_k = h*_{a+k} - x_{a+k} (error of the ACTUAL input; for the last output, which is nobody's input, its residual h* - y), a- = 0;  nu = y[a+1] - x[a+1]
One truncated SVD of the block-RMS-normalised joint rows gives D (coordinates have unit variance).  delta a = G nu, G = (L'L / s2 + lam I)^-1 L' / s2, L = D_1, s2 = residual variance of the observed block.
Correctors for output k, target R_k = h*_k - y_k - B_k:   SHARED eta D_k G nu | RELAXED C_k G nu | IND reduced-rank ridge of the same nu, same rank | PERM (X) SHARED with D of another output | D the shared columns with eta 1
python scripts/lf_v12_fit.py --model M --tag T --kind traj --rank 32 [--beta .25] [--save key] [--n 256]"""
import argparse, glob, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from loopfold.lf_v11_rig import coef  # noqa
RAW = os.environ["LF_RAW"]; PROF = lambda m, t: next(d for d in (f"{RAW}/lf_v12/prof/{m}/{t}", f"{RAW}/lf_v11/prof/{m}/{t}") if os.path.isdir(d))  # noqa
LAM = [1e-4, 1e-3, 1e-2, 1e-1, 1.]


def ridge(XX, XT, H, lams=LAM):
    k = XX.shape[0] // H; sc = torch.stack([XX.diagonal()[i * H:(i + 1) * H].mean() for i in range(k)]).clamp_min(1e-30).rsqrt().repeat_interleave(H); A = XX * sc[:, None] * sc[None]; e = torch.eye(len(sc), device=A.device, dtype=A.dtype)
    return [(sc[:, None] * torch.cholesky_solve(sc[:, None] * XT, torch.linalg.cholesky(A + l * e))) for l in lams]


class Data:
    """one role of one trace, one window; everything indexed by token rows"""
    def __init__(s, model, tag, role, si, panels=("nat", "sol"), nfit=None, dev="cuda", onz=False):
        s.O = model[0] == "o"; s.cfg = c = json.load(open(sorted(glob.glob(f"{PROF(model, tag)}/config_*fit*.json"))[0])); s.segs = c["segs"]; s.win = {int(k): v for k, v in c["win"].items()}; s.si = si; s.LY = c["layers"]; s.a, s.w, _ = s.segs[si]; s.av, s.K = s.win[si]; s.w1 = min(s.win)
        R = [f"r{l}" for l in s.LY]
        keys = ["x0", "h1", "p2", "p3", "h2", "y3", "y4", "hs3", "hs4", "F3z", "pm1", "pm2", "pm3", "pm4"] + R if s.O else ["x0", "Y0", "hs", f"X{si}", f"Y{si}"] + ([f"Z{si - 1}"] if si != s.w1 else [])
        s.onz = onz; keys += (["z3", "z4"] if s.O else [f"Z{si}"]) if onz else []
        out, P, U = {k: [] for k in keys}, [], []
        for pi, p in enumerate(panels):
            for f in sorted(glob.glob(f"{PROF(model, tag)}/{p}_{role}_*.pt")):
                sk = int(f.split("_")[-2])
                d = torch.load(f, map_location="cpu", mmap=True); ix = d["ix"]; g = slice(None) if nfit is None else (sk + ix[:, 0] < nfit).nonzero()[:, 0]
                if nfit is not None and len(g) == 0: continue
                for k in keys: out[k].append(d[k][g].to(dev))
                P += [pi] * len(ix[g]); U += [pi * 10000 + sk + int(q) for q in ix[g][:, 0]]
        s.d = {k: torch.cat(v) for k, v in out.items()}; s.P, s.U = torch.tensor(P, device=dev), torch.tensor(U, device=dev); s.N = len(P); n = torch.bincount(s.P, minlength=2).clamp_min(1).float(); s.wt = 1. / n[s.P] / len(panels); s.H = s.d["x0"].shape[-1]

    def st(s, i):
        if s.O: return s.d["x0"] if i == 0 else s.d["h1"]
        if s.si == s.w1: return s.d["Y0"][:, 0] if i == 1 else s.d["x0"]
        return s.d[f"Z{s.si - 1}"][:, i - s.segs[s.si - 1][0]]

    def x(s, j): return ([s.d["h1"], s.d["p2"], s.d["p3"]][j] if s.O else s.d[f"X{s.si}"][:, j])
    def y(s, i): return ({2: s.d["h2"], 3: s.d["y3"], 4: s.d["y4"]}[i] if s.O else s.d[f"Y{s.si}"][:, i - s.a - 1])
    def z(s, i):
        """the output the correction is added to: the raw one, or (--onto) the one this trace adopted after its own frozen H"""
        return s.y(i) if not s.onz or i == s.a + 1 else s.d[f"z{i}"] if s.O else s.d[f"Z{s.si}"][:, i - s.a]

    def hs(s, i): return ({2: s.d["h2"], 3: s.d["hs3"], 4: s.d["hs4"]}[i] if s.O else s.d["hs"][:, i])

    def phi(s, k, sl):
        if k == "v": return s.st(s.av)[sl].float() - s.st(s.av - 1)[sl].float()
        if k == "b": return s.st(s.av)[sl].float()
        return s.d[k][sl].float()

    def perp(s, i, sl):
        """Proj_perp(y_i - x_{i-1}, raw y_{i-1} - x_{i-1})"""
        x = s.x(i - 1 - s.a)[sl].float(); u, d = s.y(i)[sl].float() - x, s.y(i - 1)[sl].float() - x; return d - (d * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u


def FE(model, D):
    return ["v", "b"] + [f"r{l}" for l in D.LY] + ["pm1", "pm2", "pm3", "pm4"] if model[0] == "o" else ["v", "b"]


class Traj:
    """targets W_k and observation of one kind; outs = output depths corrected (k >= 2)"""
    def __init__(s, D, kind):
        s.D, s.kind = D, kind; s.ks = list(range(1, D.K + 2)) if kind == "traj" else list(range(1, D.w + 1)); s.base = D.av if kind == "traj" else D.a
        s.outs = [k for k in range(2, D.w + D.a - s.base + 1)]; s.ks = sorted(set(s.ks) | set(s.outs)) if kind == "traj" else s.ks

    def W(s, sl):
        D = s.D
        return torch.cat([D.hs(s.base + k)[sl].float() - (D.st(D.av)[sl].float() if s.kind == "traj" else (D.x(k) if k < D.w else D.y(D.a + k))[sl].float()) for k in s.ks], -1)

    def obs2(s, sl): return s.D.y(s.base + 2)[sl].float() - (s.D.st(s.D.av)[sl].float() if s.kind == "traj" else s.D.x(2)[sl].float())

    def obs(s, sl): return s.D.y(s.base + 1)[sl].float() - (s.D.st(s.D.av)[sl].float() if s.kind == "traj" else s.D.x(1)[sl].float())


def chunks(N, bs=8192): return [slice(i, min(N, i + bs)) for i in range(0, N, bs)]


def basis(T, r):
    """-> mu [K',H], D [K',H,r] (unit-variance coordinates), encoder: a = (W/s - mu/s) E, block rms s"""
    D, C = T.D, chunks(T.D.N); H, n = D.H, len(T.ks); mu = sum((D.wt[c, None] * T.W(c)).double().sum(0) for c in C); var = sum((D.wt[c, None] * (T.W(c) - mu.float()) ** 2).double().sum(0) for c in C).view(n, H).mean(1); rm = var.sqrt().clamp_min(1e-9).float().repeat_interleave(H); mu = mu.float()
    if D.N > n * H:
        G = 0
        for c in C: A = (T.W(c) - mu) / rm * D.wt[c, None].sqrt() * 1e2; G = G + (A.T @ A).double()
        ev, Q = torch.linalg.eigh(G); ev, Q = ev[-r:].flip(0) / 1e4, Q[:, -r:].flip(1).float()
    else:
        A = torch.cat([(T.W(c) - mu) / rm * D.wt[c, None].sqrt() for c in C]); ev, u = torch.linalg.eigh((A @ A.T).double()); ev, u = ev[-r:].flip(0), u[:, -r:].flip(1).float(); Q = A.T @ (u / ev.sqrt().float()); del A
    sg = ev.clamp_min(1e-12).sqrt().float(); return mu.view(n, H), (Q * sg * rm[:, None]).view(n, H, r), rm, Q / sg


def enc(T, c, B): mu, _, rm, E = B; return ((T.W(c) - mu.reshape(-1)) / rm) @ E


def prior(T, B, feats, C):
    """ridge phi -> coordinates, strength on the cal rows C (another Traj)"""
    D = T.D; cs = chunks(D.N); fx = lambda t, c: torch.cat([t.D.phi(k, c) for k in feats], -1); m = sum((D.wt[c, None] * fx(T, c)).double().sum(0) for c in cs).float(); XX = XT = 0  # noqa
    for c in cs: w = D.wt[c, None].sqrt() * 1e2; x = (fx(T, c) - m) * w; XX = XX + (x.T @ x).double(); XT = XT + (x.T @ (enc(T, c, B) * w)).double()
    best = None; cc = chunks(C.D.N)
    for l, V in zip(LAM, ridge(XX, XT, D.H)):
        V = V.float(); e = sum(float((C.D.wt[c, None] * ((fx(C, c) - m) @ V - enc(C, c, B)) ** 2).sum()) for c in cc)
        if best is None or e < best[0]: best = (e, l, V)
    return dict(feats=feats, m=m.view(len(feats), D.H), V=best[2], lam=best[1])


def solveG(D1, s2, lam, r): A = (D1.T @ D1).double() / s2 + lam * torch.eye(r, device=D1.device, dtype=torch.float64); return torch.linalg.solve(A, D1.T.double() / s2).float()  # [r,H]


def expl(pred, tgt, P): return [round(float(1 - (pred[P == p] - tgt[P == p]).pow(2).sum() / tgt[P == p].pow(2).sum().clamp_min(1e-20)), 4) for p in P.unique()]


def toks(model, D, beta):
    """Ouro, metric w: token weight 2 KL(p* || p_z) / |E|^2 (how much this token's last residual costs), clipped at the 99% quantile, normalised to the panel weights"""
    from lf_v7_roll import setup
    if not hasattr(toks, "W"): _, md, _ = setup(model, "bf16"); toks.W = md.lm_head.weight.detach().float(); del md; torch.cuda.empty_cache()
    o = []
    for c in chunks(D.N, 4096):
        h, z = D.hs(4)[c].float(), D.y(4)[c].float() + beta * D.perp(4, c); t, q = torch.log_softmax(h @ toks.W.T, -1), torch.log_softmax(z @ toks.W.T, -1); o.append(2 * (t.exp() * (t - q)).sum(-1) / (h - z).pow(2).sum(-1).clamp_min(1e-6))
    o = torch.cat(o).clamp_min(0); o = o.clamp(max=float(o.kthvalue(int(.99 * len(o))).values)); w = D.wt0 * o; return w / w.sum()


def stack(b, gb, n, gn):
    """gb * (frozen map b) + gn * (new map n) as one low-rank map over the union of their features"""
    if n is None: return dict(b, U=b["U"] * gb, **({"mu": b["mu"] * gb} if b.get("mu") is not None else {}))
    if b is None: return dict(n, U=n["U"] * gn, **({"mu": n["mu"] * gn} if n.get("mu") is not None else {}))
    H = b["U"].shape[0]; fe = list(b["feats"]) + [f for f in n["feats"] if f not in b["feats"]]; r0, r1 = b["V"].shape[1], n["V"].shape[1]; V, m, mu = torch.zeros(len(fe) * H, r0 + r1), torch.zeros(len(fe), H), torch.zeros(H); V[:len(b["feats"]) * H, :r0] = b["V"]
    for i, f in enumerate(n["feats"]): j = fe.index(f); V[j * H:(j + 1) * H, r0:] = n["V"][i * H:(i + 1) * H]
    for w, g, c in ((b, gb, slice(0, r0)), (n, gn, slice(r0, None))):      # the means are folded into the constant: m differs between the two maps
        if w.get("mu") is not None: mu = mu + g * w["mu"].float()
        if w.get("m") is not None:
            for i, f in enumerate(w["feats"]): j = fe.index(f); mu = mu - g * ((w["m"][i].float() @ V[j * H:(j + 1) * H, c].float()) @ w["U"].float().T)
    return dict(feats=fe, V=V, U=torch.cat([gb * b["U"].float(), gn * n["U"].float()], 1), mu=mu)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--kind", default="traj"); ap.add_argument("--rank", default="32"); ap.add_argument("--beta", type=float, default=0.); ap.add_argument("--save", default=""); ap.add_argument("--n", type=int, default=256); ap.add_argument("--wins", default=""); ap.add_argument("--panels", default="nat,sol"); ap.add_argument("--lam", type=float, default=.01); ap.add_argument("--out", default=""); ap.add_argument("--obs2", action="store_true"); ap.add_argument("--metric", default="l2"); ap.add_argument("--oof", type=int, default=1, help="fit rows get their a- from a prior fitted on the other half of the documents, as every later document does"); ap.add_argument("--which", default="SIXCD"); ap.add_argument("--onto", default="", help="<coef key>:<gain>: fit what the frozen H of this trace leaves and store both as one map"); a = ap.parse_args(); assert not (a.onto and a.beta)
    O = a.model[0] == "o"; RK = [int(x) for x in a.rank.split(",")]; rep, files = {}, {r: dict(P={}, T={}, S={}, I={}, C={}, X={}, D={}) for r in RK}; pan = a.panels.split(","); J = json.load(open(sorted(glob.glob(f"{PROF(a.model, a.tag)}/config_*fit*.json"))[0])); wins = [int(x) for x in a.wins.split(",")] if a.wins else sorted(map(int, J["win"]))
    for si in wins:
        F, C = Traj(Data(a.model, a.tag, "fit", si, pan, a.n, onz=bool(a.onto)), a.kind), Traj(Data(a.model, a.tag, "cal", si, onz=bool(a.onto)), a.kind); D, H, al = F.D, F.D.H, slice(None); P = C.D.P; cs = chunks(D.N); D.wt0 = D.wt; feats = FE(a.model, D); Bm = basis(F, max(RK)); WC = C.W(al).view(C.D.N, len(F.ks), H)
        PR = prior(F, Bm, feats, C) if a.kind == "traj" else None; PF = None
        if PR and a.oof:
            fo = (D.U * 2654435761 % 997) % 2; w0 = D.wt; PF = []
            for h in (0, 1): D.wt = w0 * (fo != h) * 2; PF.append(prior(F, Bm, feats, C))      # PF[h]: never saw fold h
            D.wt = w0
        print(f"\n== {a.model} {a.tag} {a.kind} window {si} fit rows {D.N} cal {C.D.N} outputs k={F.outs}", flush=True)
        for r in RK:
            mu, Dk = Bm[0], Bm[1][:, :, :r]; B = (mu, Dk, Bm[2], Bm[3][:, :r]); g = torch.Generator(device="cuda").manual_seed(1); s2 = 0.
            for c in cs: q = F.W(c).view(-1, len(F.ks), H)[:, 0] - mu[0] - enc(F, c, B) @ Dk[0].T; s2 += float((D.wt[c, None] * q ** 2).sum()) / H
            G = solveG(Dk[0], s2, a.lam, r); ap_ = lambda q, x: (x - q["m"].view(-1)) @ q["V"][:, :r]; am = (lambda t, c: (lambda x: ap_(PR, x) if t is not F or PF is None else torch.where(fo[c][:, None] == 0, ap_(PF[0], x), ap_(PF[1], x)))(torch.cat([t.D.phi(k, c) for k in feats], -1))) if PR else (lambda t, c: torch.zeros(t.obs(c).shape[0], r, device="cuda")); m0 = mu[0] if PR else 0 * mu[0]
            nu = lambda t, c: t.obs(c) - m0 - am(t, c) @ Dk[0].T; line = {}  # noqa
            if PR:
                aC = am(C, al); line["prior"] = {k: expl(mu[i] + aC @ Dk[i].T, WC[:, i], P) for i, k in enumerate(F.ks)}; files[r]["T"][str(si)] = dict(feats=feats, m=PR["m"].cpu(), V=PR["V"][:, :r].cpu().clone(), mu=mu.cpu(), D=Dk.cpu().clone(), ks=F.ks, lam=PR["lam"], G=G.cpu())
                for i, k in enumerate(F.ks[:D.K]): files[r]["P"][f"{si}.{k}"] = dict(feats=feats, m=PR["m"].cpu(), mu=mu[i].cpu(), V=PR["V"][:, :r].cpu().clone(), U=Dk[i].cpu().clone(), lam=PR["lam"])
            nF1 = torch.cat([nu(F, c) for c in cs]).half(); nC1 = nu(C, al); L1 = Dk[0]; nF2 = nC2 = None
            if a.metric == "w": D.wt = toks(a.model, D, a.beta)
            sw = D.wt[:, None].sqrt()
            if a.obs2:      # the second output was computed at a PREDICTED input: bias and noise are estimated on the fit trace, against the coordinates of the true trajectory
                m2 = (mu[1] if PR else 0 * mu[1]); n2 = lambda t, c: t.obs2(c) - m2 - am(t, c) @ Dk[1].T  # noqa
                nF2 = torch.cat([n2(F, c) for c in cs]); nC2 = n2(C, al); r2 = lambda c: nF2[c] - (enc(F, c, B) - am(F, c)) @ Dk[1].T; b2 = sum((D.wt0[c, None] * r2(c)).sum(0) for c in cs); v2 = sum(float((D.wt0[c, None] * (r2(c) - b2) ** 2).sum()) for c in cs) / H; nF2 = (nF2 - b2).half(); nC2 = nC2 - b2; print(f"   second observation: noise {v2:.3g} against {s2:.3g}, |bias|^2 / H {float(b2.pow(2).mean()):.3g}")
                A2 = (Dk[0].T @ Dk[0]).double() / s2 + (Dk[1].T @ Dk[1]).double() / v2 + a.lam * torch.eye(r, device="cuda", dtype=torch.float64); G2 = torch.linalg.solve(A2, torch.cat([Dk[0].T / s2, Dk[1].T / v2], 1).double()).float()
            QD = lambda i: torch.linalg.qr(Dk[i]).Q  # noqa
            pack = {}
            for two in ([False, True] if a.obs2 else [False]):
                nF = torch.cat([nF1, nF2], 1) if two else nF1; nC = torch.cat([nC1, nC2], 1) if two else nC1; G_ = G2 if two else G; dF = torch.cat([nF[c].float() @ G_.T for c in cs]); pack[two] = (nF, nC, G_, dF, nC @ G_.T, sum(((nF[c].float() * sw[c] * 1e2).T @ (nF[c].float() * sw[c] * 1e2)).double() for c in cs), ((dF * sw).T @ (dF * sw)).double())
            for k in F.outs:
                two = a.obs2 and k >= 3; nF, nC, G_, dF, dC, NN, CC = pack[two]; fe = (["nu"] if a.kind == "traj" else ["e1"]) + ((["n3"] if a.kind == "traj" else ["o2"]) if two else []); ce = dict(m=torch.stack([m0 * 0, b2]).cpu(), mu=torch.zeros(H)) if two else {}
                i, o = F.ks.index(k), F.base + k; bt = a.beta if (O and k == 3) else 0.; tg = lambda t, c: t.D.hs(o)[c].float() - t.D.z(o)[c].float() - (bt * t.D.perp(o, c) if bt else 0.)  # noqa
                RC = tg(C, al); E = C.D.hs(o).float() - C.D.z(o).float(); NT = CT = 0; num = den = pn = pd = 0.; ip = F.ks.index(F.outs[(F.outs.index(k) + 1) % len(F.outs)]) if len(F.outs) > 1 else 0; TT = 0
                for c in cs:
                    t = tg(F, c); NT = NT + ((nF[c].float() * sw[c] * 1e2).T @ (t * sw[c] * 1e2)).double(); CT = CT + ((dF[c] * sw[c]).T @ (t * sw[c])).double(); s_ = dF[c] @ Dk[i].T; num += float((D.wt[c, None] * s_ * t).sum()); den += float((D.wt[c, None] * s_ * s_).sum()); s_ = dF[c] @ Dk[ip].T; pn += float((D.wt[c, None] * s_ * t).sum()); pd += float((D.wt[c, None] * s_ * s_).sum())
                    if D.N > 40000 and c.start > 40000: continue
                    t = t * sw[c]; TT = TT + (t.T @ t).double()
                eta, ep = num / den, pn / pd; best = None
                for l, b in zip(LAM, ridge(NN, NT, H)):
                    CF = b.T @ NN @ b; q = torch.linalg.eigh((CF + CF.T) / 2)[1][:, -r:].flip(1); V, U = (b @ q).float(), q.float(); e = float((C.D.wt[:, None] * ((nC @ V) @ U.T - RC) ** 2).sum())
                    if best is None or e < best[0]: best = (e, l, V, U)
                CR = torch.linalg.solve(CC + 1e-3 * CC.diagonal().mean() * torch.eye(r, device="cuda", dtype=torch.float64), CT).float()      # [r,H]
                own = torch.linalg.eigh(TT)[1][:, -r:].float(); rnd = torch.linalg.qr(torch.randn(H, r, generator=g, device="cuda")).Q; pj = lambda Q, t: expl(t @ Q @ Q.T, t, P)  # noqa
                L = dict(eta=round(eta, 3), shared=expl(eta * dC @ Dk[i].T, RC, P), relaxed=expl(dC @ CR, RC, P), ind=expl(nC @ best[2] @ best[3].T, RC, P), perm=expl(ep * dC @ Dk[ip].T, RC, P), ceil_D=pj(QD(i), RC), ceil_own=pj(own, RC), ceil_rand=pj(rnd, RC), ceil_perm=pj(QD(ip), RC), E_in_D=pj(QD(i), E), move_in_D=pj(QD(i), WC[:, i]), R_over_E=round(float(RC.norm() / E.norm()), 3), E_over_move=round(float((E.norm(dim=-1) / (C.D.hs(o).float() - C.D.st(C.D.av).float()).norm(dim=-1).clamp_min(1e-9)).median()), 3))
                if a.kind == "traj": qp = C.D.st(C.D.av).float() + mu[i] + aC @ Dk[i].T; yk = C.D.y(o).float(); mx = lambda q: (lambda d: expl(float((C.D.wt[:, None] * d * RC).sum() / (C.D.wt[:, None] * d * d).sum()) * d, RC, P))(q - yk); L["mix_prior"], L["mix_post"] = mx(qp), mx(qp + dC @ Dk[i].T)  # noqa  (gain fitted on cal: favourable to the control)
                if O and k == 3: L["T_in_D"] = pj(QD(i), C.D.d["F3z"].float() - C.D.d["y4"].float())
                line[k] = L; j = o - D.a - 1; key = f"{si}.{j}"
                for w, V, U in (("D", G_.T, Dk[i]), ("S", G_.T, eta * Dk[i]), ("X", G_.T, ep * Dk[ip]), ("C", G_.T, CR.T), ("I", best[2], best[3])): files[r][w][key] = dict(feats=fe, **ce, V=V.cpu().clone(), U=U.cpu().clone())
            rep[f"{si}|r{r}"] = line; print(f" rank {r} s2 {s2:.3g} cond {float(torch.linalg.cond(Dk[0].double())):.1f}"); [print("  ", k, v) for k, v in line.items()]
            D.wt = D.wt0; del NN, nF, nC, pack, nF1, nF2; torch.cuda.empty_cache()
        del F, C, WC, Bm; torch.cuda.empty_cache()
    os.makedirs("analysis/lf_v12/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v12/fit/{a.model}_{a.tag}_{a.kind}{a.out}.json", "w"), indent=0)
    if a.save:
        os.makedirs(f"{RAW}/lf_v12/coef/{a.model}", exist_ok=True)
        for r in RK:
            f = files[r]
            for w in a.which:
                sv = lambda H, x: torch.save(dict(P=f["P"], T=f["T"], H=H, meta=dict(vars(a), r=r, H=w, split=J["split"], profile_id=J["arm_id"])), f"{RAW}/lf_v12/coef/{a.model}/{a.save}{r}{w}{x}.pt")  # noqa
                if not a.onto: sv(f[w], ""); continue
                k0, g0 = a.onto.split(":"); B0 = {k: {x: (y.float().cpu() if torch.is_tensor(y) else y) for x, y in v.items()} for k, v in coef(a.model, k0)[0]["H"].items()}
                for x, g in (("", 1.), ("h", .5)): sv({k: stack(B0.get(k), float(g0), f[w].get(k), g) for k in {*B0, *f[w]}}, x)
    print("ALLDONE")


if __name__ == "__main__": main()
