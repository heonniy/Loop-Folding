"""lf_v12 closed-form P of Huginn's later windows from lf_v12_gramL.py moments: one ridge per window; both panels weigh the same; ridge strength on role cal.
python scripts/lf_v12_fitL.py [--ns 256,768,99999]   -> coef QL<n>.pt, entries <window>.<k> """
import argparse, glob, json, os
import torch
from loopfold.lf_v12_rig import COEF12
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="huginn"); ap.add_argument("--tag", default="gL"); ap.add_argument("--save", default="QL"); ap.add_argument("--ns", default="256,768,99999"); ap.add_argument("--rank", type=int, default=1024); a = ap.parse_args(); torch.set_grad_enabled(False)
R = f"{os.environ['LF_RAW']}/lf_v12/gram/{a.model}/{a.tag}"; fl = {p: sorted(glob.glob(f"{R}/{p}_fit_*.pt")) + sorted(glob.glob(f"{R}/{p}_fitx_*.pt")) for p in ("nat", "sol")}; cl = {p: sorted(glob.glob(f"{R}/{p}_cal_*.pt")) for p in fl}; ld = lambda f: torch.load(f, map_location="cpu", mmap=True, weights_only=False)  # noqa
D = {f: ld(f) for v in (*fl.values(), *cl.values()) for f in v}; m = next(iter(D.values())); H, FE = m["H"], m["feats"]; n1 = len(FE) * H; LAM = [1e-4, 1e-3, 1e-2, 1e-1]; rep = {}; P = {n: {} for n in a.ns.split(",")}; os.makedirs(f"{COEF12}/{a.model}", exist_ok=True)
for w, (av, K) in m["win"].items():
    add = lambda fs: {k: sum(D[f]["S"][w][k].cuda().double() for f in fs) for k in ("XX", "XT", "TT")}  # noqa
    cal = {p: {k: v / sum(D[f]["n"] for f in cl[p]) for k, v in add(cl[p]).items()} for p in cl}; done, acc, cnt = {p: 0 for p in fl}, {}, {p: [0, 0] for p in fl}
    for n in a.ns.split(","):
        for p in fl:
            while done[p] < len(fl[p]) and cnt[p][0] < int(n) * .97:
                f = fl[p][done[p]]; q = add([f]); acc[p] = q if p not in acc else {k: acc[p][k].add_(q[k]) for k in q}; cnt[p][0] += D[f]["docs"]; cnt[p][1] += D[f]["n"]; done[p] += 1; del q
        XX = sum(acc[p]["XX"] / cnt[p][1] for p in fl) / 2; XT = sum(acc[p]["XT"] / cnt[p][1] for p in fl) / 2; mx, mt = XX[n1, :n1].clone(), XT[n1].clone(); A = XX[:n1, :n1] - mx[:, None] * mx[None]; T = XT[:n1] - mx[:, None] * mt[None]; sc = torch.stack([A.diagonal()[i * H:(i + 1) * H].mean() for i in range(len(FE))]).rsqrt().repeat_interleave(H); A = A * sc[:, None] * sc[None]; T = T * sc[:, None]; di, best = A.diagonal().clone(), None; del XX, XT
        for l in LAM:
            A.diagonal().copy_(di + l); L, bad = torch.linalg.cholesky_ex(A)
            if int(bad): continue
            B = sc[:, None] * torch.cholesky_solve(T, L); del L; B1 = torch.cat([B, (mt - mx @ B)[None]]); sco = {p: ((2 * (B1 * c["XT"]).sum(0) - (B1 * (c["XX"] @ B1)).sum(0)).view(K, H).sum(-1) / c["TT"]).tolist() for p, c in cal.items()}; v = sum(map(sum, sco.values()))
            if best is None or v > best[0]: best = (v, l, B, sco)
        A.diagonal().copy_(di); _, l, B, sco = best; rep[f"{w}|{n}"] = dict(docs={p: list(c) for p, c in cnt.items()}, lam=l, r2=sco); print("window", w, "av", av, cnt, f"lam {l:g}", " | ".join(p + " " + " ".join(f"{x:.3f}" for x in v) for p, v in sco.items()), flush=True); C0 = A / sc[:, None] / sc[None]
        for k in range(K):
            Bk = B[:, k * H:(k + 1) * H]; C = Bk.T @ (C0 @ Bk); U = torch.linalg.eigh((C + C.T) / 2)[1][:, -a.rank:].flip(1); P[n][f"{w}.{k + 1}"] = dict(feats=FE, m=mx.view(len(FE), H).float().cpu(), mu=mt[k * H:(k + 1) * H].float().cpu(), V=(Bk @ U).float().cpu(), U=U.float().cpu(), lam=l)
        del A, T, C0; torch.cuda.empty_cache()
for n, q in P.items(): torch.save({"P": q, "meta": dict(vars(a), src=m["cfg"])}, f"{COEF12}/{a.model}/{a.save}{n if int(n) < 99999 else 'x'}.pt")
os.makedirs("analysis/lf_v12/fit", exist_ok=True); json.dump(rep, open("analysis/lf_v12/fit/L_huginn" + ("" if a.save == "QL" else "_" + a.save) + ".json", "w"), indent=1); print("ALLDONE")
