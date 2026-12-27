"""S5: closed-form P refitted on the lf_v14 moments (lf_v14_gram.py --p 1), same formula, features and rank as lf_v12 (lf_v12_fitG.py / fitL.py / sg.py); only the documents and the history they were collected under change.
src: new = lf_v14 fit + act documents | mix = nat: old + new tokens; sol: GSM8K moments of lf_v12 and MATH moments, half each | old = the lf_v12 moments (control: must give back Qrx / Qax up to the ridge choice)
cal = 128 + 128 documents no fit has seen (lf_v14 split); ridge strength per window by the sum of R2 over both panels.
python scripts/lf_v14_fitP.py --model M --tag P --src new,mix,old --save W   -> coef lf_v14: W<src>.pt (+ "SG" for Ouro), Huginn: W<src>.pt first window, WL<src>.pt later windows"""
import argparse, glob, json, os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from loopfold.lf_v12_rig import COEF12, SGN, low12, rf, sgu
from loopfold.lf_v14_rig import COEF14
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="P"); ap.add_argument("--src", default="new,mix,old"); ap.add_argument("--save", default="W"); ap.add_argument("--rank", type=int, default=2048); ap.add_argument("--rankL", type=int, default=1024); ap.add_argument("--wins", default=""); a = ap.parse_args(); torch.set_grad_enabled(False)
O = a.model[0] == "o"; LR = os.environ["LF_RAW"]; R = f"{LR}/lf_v14/gram/{a.model}/{a.tag}"; ld = lambda f: torch.load(f, map_location="cpu", mmap=True, weights_only=False); PN = ("nat", "sol"); LAM = [1e-4, 1e-3, 1e-2, 1e-1]; rep = {}; os.makedirs(f"{COEF14}/{a.model}", exist_ok=True)  # noqa
NEW = {p: [ld(f) for f in sorted(glob.glob(f"{R}/{p}_fit_*.pt")) + sorted(glob.glob(f"{R}/{p}_act_*.pt"))] for p in PN}; CAL = {p: [ld(f) for f in sorted(glob.glob(f"{R}/{p}_cal_*.pt"))] for p in PN}; m = CAL["nat"][0]; H = m["H"]; print({p: [len(NEW[p]), sum(d["docs"] for d in NEW[p]), len(CAL[p])] for p in PN}, flush=True)
assert all(sum(d["docs"] for d in CAL[p]) == 128 and sum(d["docs"] for d in NEW[p]) == 1536 for p in PN)
OLD1 = {p: sorted(glob.glob(f"{LR}/lf_v12/gram/{a.model}/g1/{p}_fit*.pt")) for p in PN}; OLDL = {p: sorted(glob.glob(f"{LR}/lf_v12/gram/{a.model}/gL/{p}_fit*.pt")) for p in PN}


def mean(ds):
    """moments per token of a list of dicts with XX, XT, n"""
    XX = XT = None; n = 0
    for d in ds: x, t = d["XX"].cuda().double(), d["XT"].cuda().double(); XX, XT = (x, t) if XX is None else (XX.add_(x), XT.add_(t)); n += d["n"]; del x, t
    return XX.div_(n), XT.div_(n), n


def old(p, w): return [ld(f) for f in OLD1[p]] if w == "1" else [dict(ld(f)["S"][int(w)], n=ld(f)["n"]) for f in OLDL[p]]  # noqa


def pool(src, w):
    r = []
    for p in PN:
        nw = lambda: [d["P"][w] for d in NEW[p]]  # noqa
        if src == "new": x = mean(nw())
        elif src == "old": x = mean(old(p, w))
        elif p == "nat": x = mean(nw() + old(p, w))
        else: u, v = mean(nw()), mean(old(p, w)); x = (u[0].add_(v[0]).mul_(.5), u[1].add_(v[1]).mul_(.5), (u[2], v[2])); del v
        r.append(x); torch.cuda.empty_cache()
    return r[0][0].add_(r[1][0]).mul_(.5), r[0][1].add_(r[1][1]).mul_(.5), [r[0][2], r[1][2]]


def fit(src, w):
    FE = m["feats"] if w == "1" else m["featsL"]; bl = [H] * len(FE) + ([m["rf"]] if w == "1" else []); ixs = torch.arange(sum(bl), device="cuda"); names = FE + (["rf"] if w == "1" else [])
    if w == "1" and not O: ixs, names, bl = ixs[:len(FE) * H], FE, [H] * len(FE)      # Qax: all state features, no random map
    XX, XT, n = pool(src, w); one = XX.shape[0] - 1; mx, mt = XX[one].clone(), XT[one].clone(); K = XT.shape[1] // H; mxs = mx[ixs]; A = XX[ixs][:, ixs]; del XX; A -= mxs[:, None] * mxs[None]; T = XT[ixs] - mxs[:, None] * mt[None]; del XT; torch.cuda.empty_cache()
    e = torch.cumsum(torch.tensor([0] + bl), 0).tolist(); sc = torch.cat([(1 / A.diagonal()[e[i]:e[i + 1]].mean().sqrt()).expand(bl[i]) for i in range(len(bl))]); A *= sc[:, None]; A *= sc[None]; T *= sc[:, None]; di = A.diagonal().clone(); best = None; j1 = torch.cat([ixs, torch.tensor([one], device="cuda")])
    C = {p: (lambda q: (q["XX"].cuda().double()[j1][:, j1] / q["n"], q["XT"].cuda().double()[j1] / q["n"], q["TT"].cuda().view(K, H).sum(-1) / q["n"]))(CAL[p][0]["P"][w]) for p in PN}
    for l in LAM:
        A.diagonal().copy_(di + l); L, bad = torch.linalg.cholesky_ex(A)
        if int(bad): continue
        B = sc[:, None] * torch.cholesky_solve(T, L); del L; B1 = torch.cat([B, (mt - mxs @ B)[None]]); sco = {p: ((2 * (B1 * c[1]).sum(0) - (B1 * (c[0] @ B1)).sum(0)).view(K, H).sum(-1) / c[2]).tolist() for p, c in C.items()}; v = sum(map(sum, sco.values())); del B1
        if best is None or v > best[0]: best = (v, l, B, sco)
    del C; torch.cuda.empty_cache(); A.diagonal().copy_(di); _, l, B, sco = best; rep[f"{src}|{w}"] = dict(tokens=str(n), lam=l, r2=sco); print(a.model, src, "window", w, "tokens", n, f"lam {l:g}", " | ".join(p + " " + " ".join(f"{x:.3f}" for x in v) for p, v in sco.items()), flush=True); A /= sc[:, None]; A /= sc[None]; P = {}
    for k in range(K): Bk = B[:, k * H:(k + 1) * H]; Q = Bk.T @ (A @ Bk); U = torch.linalg.eigh((Q + Q.T) / 2)[1][:, -(a.rank if w == "1" else a.rankL):].flip(1); P[f"{w}.{k + 1}"] = dict(feats=names, m=mxs.float().cpu() if w == "1" else mxs.view(len(FE), H).float().cpu(), mu=mt[k * H:(k + 1) * H].float().cpu(), V=(Bk @ U).float().cpu(), U=U.float().cpu(), lam=l)
    return P


def gate(P):
    """lf_v12_sg.py on the cal rows of this trace: token-wise noise model of the step (used by sg=)"""
    x, t, dc = (torch.cat([CAL[p][0]["tr"][i] for p in PN]) for i in range(3)); pn = torch.cat([torch.full((len(CAL[p][0]["tr"][0]),), i) for i, p in enumerate(PN)]).cuda(); FE = m["feats"]; W = (1. / torch.bincount(pn).float()[pn] / 2).double(); ent = {}; out = {}
    for k in range(1, t.shape[1] // H + 1):
        w = {q: (v.cuda() if torch.is_tensor(v) else v) for q, v in P[f"1.{k}"].items()}; U_, st, ss, tt = [], [], [], []
        for i in range(0, len(x), 4096):
            X = x[i:i + 4096].cuda().float(); g = {f: X[:, j * H:(j + 1) * H] for j, f in enumerate(FE)}; pm = X[:, -H:]; v, b = g["v"], g["b"]; g["rf"] = rf(v, b, pm); s = low12(w, [g[f] for f in w["feats"]]); tk = t[i:i + 4096, (k - 1) * H:k * H].cuda().float(); vv = v.pow(2).sum(-1); U_.append(sgu(s, v, b, pm)), st.append((s * tk).sum(-1) / vv), ss.append(s.pow(2).sum(-1) / vv), tt.append(tk.pow(2).sum(-1) / vv)
        u, st, ss, tt = (torch.cat(q).double() for q in (U_, st, ss, tt)); mm = (W[:, None] * u).sum(0); sd = (W[:, None] * (u - mm) ** 2).sum(0).sqrt().clamp_min(1e-9); z = torch.cat([(u - mm) / sd, torch.ones_like(u[:, :1])], 1); lr = (ss - 2 * st + tt).clamp_min(1e-6).log(); ga = torch.linalg.solve((z * W[:, None]).T @ z + 1e-9 * torch.eye(z.shape[1], device="cuda", dtype=torch.float64), (z * (W * lr)[:, None]).sum(0))
        rho = ss / (ss + (z @ ga).exp()); out[k] = {p: dict(R2_1=float(1 - ((ss - 2 * st + tt)[pn == i]).sum() / tt[pn == i].sum()), best_const=float(st[pn == i].sum() / ss[pn == i].sum()), rho=[round(float(q), 2) for q in rho[pn == i].quantile(torch.tensor([.05, .5, .95], dtype=torch.float64, device="cuda"))]) for i, p in enumerate(PN)}; ent[f"1.{k}"] = dict(m=mm.float().cpu(), sd=sd.float().cpu(), beta=torch.zeros(z.shape[1]), lognoise=ga.float().cpu())
    return ent, out


for src in a.src.split(","):
    P1 = fit(src, "1"); d = {"P": P1, "meta": dict(vars(a), src=src, feats=m["feats"], cfg=m["cfg"])}
    if O: d["SG"], rep[f"{src}|gate"] = gate(P1); print(json.dumps(rep[f"{src}|gate"]))
    torch.save(d, f"{COEF14}/{a.model}/{a.save}{src}.pt"); del P1, d
    if not O:
        PL = {}
        for w in sorted((w for w in m["P"] if w != "1"), key=int): PL.update(fit(src, w)); torch.cuda.empty_cache()
        torch.save({"P": PL, "meta": dict(vars(a), src=src, cfg=m["cfg"])}, f"{COEF14}/{a.model}/{a.save}L{src}.pt")
os.makedirs("analysis/lf_v14/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v14/fit/P_{a.model}_{a.tag}.json", "w"), indent=1); print("ALLDONE")
