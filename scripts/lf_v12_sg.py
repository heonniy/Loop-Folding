"""lf_v12: token-wise shrinkage of the predicted step from what is known before the call (the posterior variance of the coordinates, estimated instead of assumed constant).
step c_k (closed-form P, --key), truth t_k = h*_{av+k} - b.  s*(token) = <t, c> / |c|^2 is regressed with weights |c|^2 / |v|^2 on observable scalars (and optionally unit features):  s(phi) = beta' u(phi).
Fitted on role cal (documents P never saw), 2-fold by document for the numbers below, all of cal for the stored entry.   python scripts/lf_v12_sg.py --model M --tag R3 --key Qrx [--save Qrg]"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lf_v12_fit import Data, chunks  # noqa
from loopfold.lf_v12_rig import COEF12, low12, rf, sgu, SGN  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="R3"); ap.add_argument("--key", default="Qrx"); ap.add_argument("--save", default=""); a = ap.parse_args(); torch.set_grad_enabled(False)
O = a.model[0] == "o"; cf = torch.load(f"{COEF12}/{a.model}/{a.key}.pt", map_location="cuda", weights_only=False); P = cf["P"]; D = Data(a.model, a.tag, "cal", 1); assert D.w1 == 1; ks = sorted(int(k.split(".")[1]) for k in P); al = D.d; PL = {0: "nat", 1: "sol"}
pmD = "pm4" if O else "pm32"; out = {k: [] for k in ks}
for c in chunks(D.N, 4096):
    v, b = D.phi("v", c), D.phi("b", c); g = {"v": v, "b": b}
    f = lambda n: g[n] if n in g else (rf(v, b, D.phi(pmD, c)) if n == "rf" else D.phi(n, c))  # noqa
    ph = {n: f(n) for n in P[f"1.{ks[0]}"]["feats"]}; x0 = b - v
    for k in ks:
        w = P[f"1.{k}"]; s = low12(w, [ph[n] for n in w["feats"]]); t = D.hs(D.av + k)[c].float() - b; u = sgu(s, v, b, D.phi(pmD, c)); vv = v.pow(2).sum(-1); out[k].append((u, (s * t).sum(-1) / vv, s.pow(2).sum(-1) / vv, t.pow(2).sum(-1) / vv))
rep = {}; docs = D.U; hf = (docs * 2654435761 % 997) % 2; ent = {}
for k in ks:
    u, st, ss, tt = (torch.cat(x).double() for x in zip(*out[k])); W = D.wt.double(); m, sd = (W[:, None] * u).sum(0), ((W[:, None] * (u - (W[:, None] * u).sum(0)) ** 2).sum(0)).sqrt().clamp_min(1e-9); z = torch.cat([(u - m) / sd, torch.ones_like(u[:, :1])], 1)
    q = ss.quantile(.99) if len(ss) < 1e6 else ss.max(); wc = (q / ss).clamp(max=1)      # a few huge steps must not decide the fit
    def fit(sel): zz, w = z[sel], (W * wc)[sel]; A = (zz * (w * ss[sel])[:, None]).T @ zz; return torch.linalg.solve(A + 1e-4 * A.diagonal().mean() * torch.eye(len(A), device=A.device), (zz * (w * st[sel])[:, None]).sum(0))  # noqa
    s = torch.zeros_like(ss); [s.__setitem__(hf == h, z[hf == h] @ fit(hf != h)) for h in (0, 1)]; s = s.clamp(0, 2); r = {}
    for p in (0, 1):
        e = D.P == p; R = lambda g: float(1 - ((g * g * ss - 2 * g * st + tt)[e]).sum() / tt[e].sum()); go = float(st[e].sum() / ss[e].sum()); r[PL[p]] = dict(R2_1=R(torch.ones_like(s)), R2_75=R(.75 * torch.ones_like(s)), best_const=go, R2_best=R(go * torch.ones_like(s)), R2_gate=R(s), gate_q=[round(float(x), 2) for x in s[e].quantile(torch.tensor([.05, .25, .5, .75, .95], dtype=torch.float64, device="cuda"))], corr=float(torch.corrcoef(torch.stack([s[e], (st / ss)[e].clamp(-1, 3)]))[0, 1]))
    lr = ((ss - 2 * st + tt).clamp_min(1e-6)).log(); cv = lambda sel: torch.linalg.solve((z[sel] * W[sel][:, None]).T @ z[sel] + 1e-9 * torch.eye(z.shape[1], device=z.device), (z[sel] * (W * lr)[sel][:, None]).sum(0))  # noqa   log |t - c|^2 / |v|^2
    rho = torch.zeros_like(ss)
    for h in (0, 1): n_ = (z[hf == h] @ cv(hf != h)).exp(); rho[hf == h] = ss[hf == h] / (ss[hf == h] + n_)
    for p in (0, 1): e = D.P == p; r[PL[p]].update(rho_q=[round(float(x), 2) for x in rho[e].quantile(torch.tensor([.05, .25, .5, .75, .95], dtype=torch.float64, device="cuda"))], rho_corr=float(torch.corrcoef(torch.stack([rho[e], (1 - (ss - 2 * st + tt) / tt)[e].clamp(-1, 1)]))[0, 1]))
    e = D.P >= 0; al = fit(torch.ones_like(e)); ga = cv(torch.ones_like(e)); rep[k] = dict(r, beta=dict(zip(SGN + ["1"], [round(float(x), 3) for x in al]))); ent[f"1.{k}"] = dict(m=m.float().cpu(), sd=sd.float().cpu(), beta=al.float().cpu(), lognoise=ga.float().cpu()); print(a.model, a.key, "k", k, json.dumps(rep[k]), flush=True)
os.makedirs("analysis/lf_v12/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v12/fit/sg_{a.model}_{a.key}.json", "w"), indent=1)
if a.save: torch.save(dict(cf, SG=ent, meta=dict(cf["meta"], sg=vars(a))), f"{COEF12}/{a.model}/{a.save}.pt")
print("ALLDONE")
