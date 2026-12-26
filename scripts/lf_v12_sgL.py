"""lf_v12: confidence of Huginn's LATER-window predictions (QL*, lf_v12_fitL.py) from what is known before each window's call; the first window is lf_v12_sg.py.
rho = |c|^2 / (|c|^2 + noise(u)), log noise = ridge on the 8 scalars SGN, fitted on role cal of --tag (documents P never saw).   python scripts/lf_v12_sgL.py --tag H12 --key QLx --save QLxg"""
import argparse, glob, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from loopfold.lf_v12_rig import COEF12, low12, sgu, SGN
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="huginn"); ap.add_argument("--tag", default="H12"); ap.add_argument("--key", default="QLx"); ap.add_argument("--save", default=""); a = ap.parse_args(); torch.set_grad_enabled(False)
R = f"{os.environ['LF_RAW']}/lf_v12/prof/{a.model}/{a.tag}"; J = json.load(open(sorted(glob.glob(f"{R}/config_*cal*.json"))[0])); segs, win = J["segs"], {int(k): v for k, v in J["win"].items()}; cf = torch.load(f"{COEF12}/{a.model}/{a.key}.pt", map_location="cuda", weights_only=False); P = cf["P"]; ent, rep = {}, {}
for si in sorted(win):
    if f"{si}.1" not in P: continue
    av, K = win[si]; a0 = segs[si - 1][0]; out = {k: [] for k in range(1, K + 1)}; pan, doc = [], []
    for pi, p in enumerate(("nat", "sol")):
        for f in sorted(glob.glob(f"{R}/{p}_cal_*.pt")):
            d = torch.load(f, map_location="cpu", mmap=True); z, g = d[f"Z{si - 1}"], lambda t: t.cuda().float(); b, b1, b2 = g(z[:, av - a0]), g(z[:, av - 1 - a0]), g(z[:, av - 2 - a0]); ph = dict(v=b - b1, v2=b1 - b2, b=b, e=g(d["e"]), pm32=g(d["pmD"])); pan += [pi] * len(b); doc += [pi * 10000 + int(f.split("_")[-2]) + int(q) for q in d["ix"][:, 0]]
            for k in out: w = P[f"{si}.{k}"]; c = low12(w, [ph[n] for n in w["feats"]]); t = g(d["hs"][:, av + k]) - b; vv = ph["v"].pow(2).sum(-1); out[k].append((sgu(c, ph["v"], b, ph["pm32"]), (c * t).sum(-1) / vv, c.pow(2).sum(-1) / vv, t.pow(2).sum(-1) / vv))
    pan, doc = torch.tensor(pan, device="cuda"), torch.tensor(doc, device="cuda"); W = .5 / torch.bincount(pan).double()[pan]; hf = (doc * 2654435761 % 997) % 2
    for k in out:
        u, st, ss, tt = (torch.cat(x).double() for x in zip(*out[k])); m = (W[:, None] * u).sum(0); sd = (W[:, None] * (u - m) ** 2).sum(0).sqrt().clamp_min(1e-9); z = torch.cat([(u - m) / sd, torch.ones_like(u[:, :1])], 1); er = (ss - 2 * st + tt).clamp_min(1e-6)
        cv = lambda s: torch.linalg.solve((z[s] * W[s][:, None]).T @ z[s] + 1e-9 * torch.eye(z.shape[1], device="cuda"), (z[s] * (W * er.log())[s][:, None]).sum(0))  # noqa
        rho = torch.zeros_like(ss)
        for h in (0, 1): rho[hf == h] = ss[hf == h] / (ss[hf == h] + (z[hf == h] @ cv(hf != h)).exp())
        q = {}
        for p, n in enumerate(("nat", "sol")):
            e = pan == p; r2 = lambda g: float(1 - ((g * g * ss - 2 * g * st + tt)[e]).sum() / tt[e].sum()); lo, hi = e & (rho < rho[e].median()), e & (rho >= rho[e].median()); go = lambda s: float(st[s].sum() / ss[s].sum())  # noqa
            q[n] = dict(R2_1=r2(1.), best_gain=go(e), gain_low_rho=go(lo), gain_high_rho=go(hi), rho_q=[round(float(x), 2) for x in rho[e].quantile(torch.tensor([.1, .25, .5, .75, .9], dtype=torch.float64, device="cuda"))], corr=float(torch.corrcoef(torch.stack([rho[e], (1 - er / tt)[e].clamp(-1, 1)]))[0, 1]))
        rep[f"{si}.{k}"] = q; ent[f"{si}.{k}"] = dict(m=m.float().cpu(), sd=sd.float().cpu(), lognoise=cv(torch.ones_like(pan, dtype=torch.bool)).float().cpu()); print(si, k, json.dumps({n: {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()} for n, v in q.items()}), flush=True)
os.makedirs("analysis/lf_v12/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v12/fit/sgL_{a.key}.json", "w"), indent=1)
if a.save: torch.save(dict(cf, SG=ent, meta=dict(cf["meta"], sg=vars(a))), f"{COEF12}/{a.model}/{a.save}.pt")
print("ALLDONE")
