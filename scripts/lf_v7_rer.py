"""lf_v7 E3: recurrent error recovery under the native history (FP32, cand mode: nothing is written).
At depth i and token t: h = h*_i + e, then k = 0..D-i real sequential loops. Records |e|, rho(k), dNLL, KL of the readout.
Errors: actual predictor errors  c1 c2 (constant, horizon 1 / 2)  lin1 lin2 geo1 geo2 ;  after one parallel round  jac = F_{i-1}(c1) - h*_i,
their split c1_par / c1_perp ;  matched to |c1|:  traj+ traj- (native step h*_i - h*_{i-1}; ORACLE direction)  orth  rnd0 rnd1 ; rnd0_s (0.1 |c1|)."""
import argparse, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, Engine, stable_int, RAW
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("panel", None), ("role", "dev"), ("tag", "rer")): ap.add_argument("--" + k, default=d)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("npos", 8)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args()
spec, model, tok = setup(a.model, "fp32"); D, fam = spec.d_ref, spec.family
docs, _ = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N)
IS = [1, 2, 3] if D == 4 else [4, 8, 16, 24, 28, 31]
KIND = ["c1", "c2", "lin1", "lin2", "geo1", "geo2", "jac", "c1_par", "c1_perp", "traj+", "traj-", "orth", "rnd0", "rnd1", "rnd0_s"]
rows, t0 = [], time.time()
g = torch.Generator(device="cuda").manual_seed(7)
with torch.no_grad():
    for u, p, t in docs:
        ids = torch.tensor(p + t[:-1]); L = len(ids)
        N = Engine(spec, model, B=1, T=L + 2, D=D); N.set_s0(0, stable_int(f"pv1seed|{u}") % (2 ** 31))
        ps = sorted({len(p) + int(x) for x in np.linspace(0, len(t) - 2, a.npos)})  # fixed before the run
        r = N.prefill(0, ids, capture_pos=ps)
        for q, pos in enumerate(ps):
            h = r["states"][:, q].float(); e = None if r["e"] is None else r["e"][q]; y = (p + t)[pos + 1]
            lp0 = torch.log_softmax(N.head(N.cand_readout(0, pos, h[D][None])), -1)[0]
            for i in IS:
                hs, E = h[i], {}
                v1 = h[i - 1] - h[i - 2] if i >= 2 else None; v2 = h[i - 2] - h[i - 3] if i >= 3 else None
                E["c1"] = h[i - 1] - hs
                if i >= 2: E["c2"] = h[i - 2] - hs; E["lin1"] = h[i - 1] + v1 - hs; E["geo1"] = h[i - 1] + .5 * v1 - hs
                if i >= 3: E["lin2"] = h[i - 2] + 2 * v2 - hs; E["geo2"] = h[i - 2] + .75 * v2 - hs
                if i >= 2: E["jac"] = N.cand_core(0, pos, i - 1, h[i - 2][None], e)[0].float() - hs  # lane i-1 fed h_{i-2}
                m, d = E["c1"].norm(), hs - h[i - 1]; dn = d / d.norm().clamp_min(1e-30)
                ref = E["jac"] if "jac" in E else E["c1"]; par = (ref @ dn) * dn
                E["c1_par"], E["c1_perp"] = par, ref - par  # c1 itself is exactly -traj, so the split uses the post-round error
                o = ref - par if (ref - par).norm() > 1e-6 * hs.norm() else torch.randn_like(hs); o = o - (o @ dn) * dn
                E["traj+"], E["traj-"], E["orth"] = m * dn, -m * dn, m * o / o.norm()
                for s in (0, 1):
                    z = torch.randn(hs.shape, generator=g, device="cuda"); E[f"rnd{s}"] = m * z / z.norm()
                E["rnd0_s"] = .1 * E["rnd0"]
                nm = [k for k in KIND if k in E]; Ev = torch.stack([E[k] for k in nm]); n0 = Ev.norm(dim=-1)
                X = torch.cat([hs[None], hs[None] + Ev]); rho = [torch.ones_like(n0)]
                for j in range(i, D):
                    X = N.cand_core(0, pos, j, X, e).float(); rho.append((X[1:] - X[:1]).norm(dim=-1) / n0.clamp_min(1e-30))
                lp = torch.log_softmax(N.head(N.cand_readout(0, pos, X)), -1)
                kl = (lp[:1].exp() * (lp[:1] - lp[1:])).sum(-1); dn_ = lp[0, y] - lp[1:, y]
                R = torch.full((len(nm), D + 1), float("nan")); R[:, :D - i + 1] = torch.stack(rho, 1).cpu()
                for z, k in enumerate(nm):
                    rows.append((u, pos, i, KIND.index(k), float(n0[z] / hs.norm()), float(dn_[z]), float(kl[z]), *R[z].tolist()))
        del N
O = f"{RAW}/lf_v7/e3/{a.model}/{a.panel}_{a.role}"; os.makedirs(O, exist_ok=True)
np.savez_compressed(f"{O}/{a.tag}_{a.skip_docs:03d}.npz", uid=np.array([r[0] for r in rows]), x=np.array([r[1:] for r in rows], dtype=np.float64), kinds=np.array(KIND), cols=np.array(["pos", "i", "kind", "e0", "dnll", "kl"] + [f"rho{k}" for k in range(D + 1)]))
print("ALLDONE", len(rows), round(time.time() - t0))
