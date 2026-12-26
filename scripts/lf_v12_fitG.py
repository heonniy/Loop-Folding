"""lf_v12 closed-form P from accumulated moments (lf_v12_gram.py): learning curve over calibration documents, feature sets with / without the fixed random map; both panels weigh the same; ridge strength on role cal.
python scripts/lf_v12_fitG.py --model M --tag g1 --save Q [--ns 512,768,2048,99999] [--rank 2048]   -> coef Q<set><n>.pt (P entries), analysis/lf_v12/fit/G_<model>.json"""
import argparse, glob, json, os
import torch
from loopfold.lf_v12_rig import COEF12
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="g1"); ap.add_argument("--save", default="Q"); ap.add_argument("--ns", default="256,512,768,1792,2816,99999"); ap.add_argument("--rank", type=int, default=2048); ap.add_argument("--skipsave", default="256,512,1792"); ap.add_argument("--sets", default="o,r,a,A"); ap.add_argument("--panels", default="nat,sol", help="fit on these panels only (transfer test; the ridge strength is then chosen on their cal documents)"); a = ap.parse_args(); O = a.model[0] == "o"; DV = "cuda" if O else "cpu"      # Huginn: 45k x 45k moments stay in host memory
R = f"{os.environ['LF_RAW']}/lf_v12/gram/{a.model}/{a.tag}"; ld = lambda f: torch.load(f, map_location=DV, mmap=False, weights_only=False); torch.set_grad_enabled(False)
fl = {p: sorted(glob.glob(f"{R}/{p}_fit_*.pt")) + sorted(glob.glob(f"{R}/{p}_fitx_*.pt")) for p in ("nat", "sol")}; print({p: len(v) for p, v in fl.items()})


def add(S, f):
    d = ld(f)
    if S is None: S = dict(XX=d["XX"].double().to(DV), XT=d["XT"].double(), TT=d["TT"].double().cuda(), n=d["n"], docs=d["docs"], m=d)
    else: S["XX"] += d["XX"].to(DV); S["XT"] += d["XT"]; S["TT"] += d["TT"].cuda(); S["n"] += d["n"]; S["docs"] += d["docs"]
    d["XX"] = d["XT"] = None; return S


def sub(M, ix, dv="cuda"): i = ix.to(M.device); return M[i][:, i].to(dv)  # noqa


cal, PN = {}, a.panels.split(",")
for p in fl:
    s = None
    for f in sorted(glob.glob(f"{R}/{p}_cal_*.pt")): s = add(s, f)
    cal[p] = {k: s[k] / s["n"] if k in ("XX", "XT", "TT") else s[k] for k in s}
m = cal["nat"]["m"]; FE, H, K, RF = m["feats"], m["H"], m["K"], m["rf"]; ONE = len(FE) * H + RF; blk = {f: torch.arange(i * H, (i + 1) * H, device="cuda") for i, f in enumerate(FE)}; blk["rf"] = torch.arange(len(FE) * H, ONE, device="cuda")
SETS = {"o": [f for f in FE if O or f in ("v", "b")], "r": [f for f in FE if O or f in ("v", "b")] + ["rf"], **({} if O else {"a": FE, "A": FE + ["rf"]})}; SETS = {k: v for k, v in SETS.items() if k in a.sets.split(",")}; LAM = [1e-4, 1e-3, 1e-2, 1e-1]; rep = {}; acc = {"nat": None, "sol": None}; done = {p: 0 for p in fl}; os.makedirs(f"{COEF12}/{a.model}", exist_ok=True)
for n in [int(x) for x in a.ns.split(",")]:
    for p in fl:
        while done[p] < len(fl[p]) and (acc[p] is None or acc[p]["docs"] < n * .97): acc[p] = add(acc[p], fl[p][done[p]]); done[p] += 1
    XX = sum(acc[p]["XX"] / acc[p]["n"] for p in PN) / len(PN); XT = sum(acc[p]["XT"] / acc[p]["n"] for p in PN) / len(PN); nd = {p: (acc[p]["docs"], acc[p]["n"]) for p in fl}; mx, mt = XX[ONE].clone(), XT[ONE].clone().cuda(); nn = min(n, max(v[0] for v in nd.values())); mx = mx.cuda()
    for s, S in SETS.items():
        ix = torch.cat([blk[f] for f in S]); A = sub(XX, ix) - mx[ix][:, None] * mx[ix][None]; CS = {p: sub(c["XX"], torch.cat([ix, torch.tensor([ONE], device="cuda")]), DV) for p, c in cal.items()}; T = XT[ix.to(XT.device)].cuda() - mx[ix][:, None] * mt[None]; torch.cuda.empty_cache(); sc = torch.cat([(1 / A.diagonal()[torch.isin(ix, blk[f])].mean().sqrt()).expand(len(blk[f])) for f in S]); A = A * sc[:, None] * sc[None]; T = T * sc[:, None]; best = None; di = A.diagonal().clone()
        for l in LAM:
            A.diagonal().copy_(di + l); L, bad = torch.linalg.cholesky_ex(A)
            if int(bad): continue
            B = sc[:, None] * torch.cholesky_solve(T, L); del L; sco = {}
            for p, c in cal.items():
                b0 = mt - mx[ix] @ B; j1 = torch.cat([ix, torch.tensor([ONE], device="cuda")]); B1 = torch.cat([B, b0[None]]); cross = (B1 * c["XT"][j1.to(DV)].cuda()).sum(0).view(K, H).sum(-1); q = (B1 * (CS[p].cuda() @ B1)).sum(0).view(K, H).sum(-1); sco[p] = ((2 * cross - q) / c["TT"]).tolist()
            v = sum(sum(sco[p]) for p in PN)
            if best is None or v > best[0]: best = (v, l, B, sco)
        del CS; A.diagonal().copy_(di); _, l, B, sco = best; rep[f"{s}|{nn}"] = dict(docs=nd, lam=l, feats=S, r2=sco); print(f"{a.model} set {s} docs {nd} lam {l:g}", " | ".join(p + " " + " ".join(f"{x:.3f}" for x in v) for p, v in sco.items()), flush=True)
        if str(n) in a.skipsave.split(","): continue
        P = {}; w = A / sc[:, None] / sc[None]
        for k in range(K):
            Bk = B[:, k * H:(k + 1) * H]; C = Bk.T @ (w @ Bk); ev, Q = torch.linalg.eigh((C + C.T) / 2); U = Q[:, -a.rank:].flip(1); P[f"{1}.{k + 1}"] = dict(feats=S, m=mx[ix].float().cpu(), mu=mt[k * H:(k + 1) * H].float().cpu(), V=(Bk @ U).float().cpu(), U=U.float().cpu(), lam=l)
        torch.save({"P": P, "meta": dict(vars(a), docs=nd, set=S, src=m["cfg"])}, f"{COEF12}/{a.model}/{a.save}{s}{nn if n < 99999 else 'x'}.pt"); del w
    del XX, XT; torch.cuda.empty_cache()
os.makedirs("analysis/lf_v12/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v12/fit/G_{a.model}_{a.tag}{'' if a.save == 'Q' else '_' + a.save}.json", "w"), indent=1); print("ALLDONE", f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
