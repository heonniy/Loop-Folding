"""lf_v2 Phase 2 tables. python analysis/lf_v2_phase2.py {traj|dir|fork} [--out results/lf_v2/phase2]
traj: per (model, schedule, arm): quality (KL, relPPL, top-1, hidden), cost (rounds, lane evaluations), and per window the
      inherited / new / history vector decomposition P - h = I + N + Q (squared-norm shares incl. cross terms, gains, cosines)
dir:  matched-norm recovery of REAL error directions vs controls. fork: K x S from the actual inherited anchor."""
import argparse
import collections
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["traj", "dir", "fork"])
ap.add_argument("--exp", default="")
ap.add_argument("--out", default="results/lf_v2/phase2")
ap.add_argument("--models", default="huginn,ouro14t,ouro26t,dory")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
rng = np.random.default_rng(0)
os.makedirs(a.out, exist_ok=True)


class Z(dict):
    files = property(lambda s: list(s))


def load(f):
    """decompress once (an open npz decompresses on every access)"""
    with np.load(f) as z:
        return Z({k: z[k] for k in z.files})


def runs(exp):
    G = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{RAW}/{exp}/*/*/*/b*.npz")):
        m, pr, tag = f.split("/")[-4:-1]
        if m in a.models.split(","):
            G[(m, tag.split("_", 2)[2].rsplit("_", 1)[0])].append(f)
    for k, fs in sorted(G.items()):
        yield k, json.load(open(glob.glob(os.path.dirname(fs[0]) + "/config_*.json")[0])), [load(f) for f in fs]


def ci(x):
    return [float(v) for v in np.quantile(x, [.025, .975])]


res = []
if a.what == "traj":
    for (m, sn), c, zs in runs(a.exp or "traj"):
        arms = [str(x) for x in zs[0]["arms"]]
        idx = None
        for n, arm in enumerate(arms):
            S, win = [], collections.defaultdict(list)
            for z in zs:
                v = z["valid"]
                for d in range(v.shape[0]):
                    w = v[d]
                    S.append([w.sum(), z["kl"][n, d][w].sum(), (z["nll"][n, d] - z["nat_nll"][d])[w].sum(), (1 - z["agree"][n, d][w]).sum(), z["hid"][n, d][w][:, -1].astype(float).sum()])
                    t = z["traj"][n, d][w]
                    for si, (a0, W, K, S_) in enumerate(c["segs"]):
                        win[si].append(t[:, a0 + S_])
            S = np.array(S, float)
            if idx is None:
                idx = rng.integers(0, len(S), (500, len(S)))
            bs = S[idx].sum(1)
            r = {"model": m, "sched_name": sn, "sched": c["sched"], "warm": c["warm"], "arm": arm, "rounds": c["rounds"], "lane_evals": c["lane_evals"], "docs": len(S), "tok": int(S[:, 0].sum()),
                 "kl": S[:, 1].sum() / S[:, 0].sum(), "kl_ci": ci(bs[:, 1] / bs[:, 0]), "relppl": float(np.exp(S[:, 2].sum() / S[:, 0].sum())), "relppl_ci": ci(np.exp(bs[:, 2] / bs[:, 0])),
                 "mm": S[:, 3].sum() / S[:, 0].sum(), "hid": S[:, 4].sum() / S[:, 0].sum(), "win": []}
            for si, (a0, W, K, S_) in enumerate(c["segs"]):
                t = np.concatenate(win[si]).astype(float)
                h2 = t[:, 7] ** 2
                P, I, N, Q = (t[:, i] for i in range(4))
                ok = t[:, 8] > 1e-3 * t[:, 7]
                g = np.where(ok, I / np.maximum(t[:, 8], 1e-30), np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cos = np.where((I > 1e-3 * t[:, 7]) & (N > 1e-3 * t[:, 7]), t[:, 4] / (I * N), np.nan)
                q = lambda x: [None if not np.isfinite(x).any() else float(v) for v in np.nanquantile(x, [.1, .5, .9, .99])]  # noqa: E731
                r["win"].append({"a": a0, "W": W, "K": K, "S": S_, "P": float(np.mean(P / t[:, 7])), "I": float(np.mean(I / t[:, 7])), "N": float(np.mean(N / t[:, 7])), "Q": float(np.mean(Q / t[:, 7])),
                                 "anchor_err": float(np.mean(t[:, 8] / t[:, 7])), "P2": float(np.mean(P ** 2 / h2)), "I2": float(np.mean(I ** 2 / h2)), "N2": float(np.mean(N ** 2 / h2)), "Q2": float(np.mean(Q ** 2 / h2)),
                                 "IN2": float(np.mean(2 * t[:, 4] / h2)), "IQ2": float(np.mean(2 * t[:, 5] / h2)), "NQ2": float(np.mean(2 * t[:, 6] / h2)),
                                 "gain_q": q(g), "amp_frac": float(np.nanmean(np.where(ok, g > 1, np.nan))) if ok.any() else None, "cosIN_q": q(cos), "P_q": q(P / t[:, 7])})
            res.append(r)
    json.dump(res, open(f"{a.out}/traj.json", "w"), indent=1)
    for m in a.models.split(","):
        R = [r for r in res if r["model"] == m]
        for arm in ("j", "b", "r", "T", "jn", "Tn"):
            print(f"\n## {m} arm={arm}")
            for r in sorted([r for r in R if r["arm"] == arm], key=lambda r: (r["rounds"], r["kl"])):
                w = " ".join(f"[{x['a']}:{x['a'] + x['S']} P{x['P']:.2f} I{x['I']:.2f} N{x['N']:.2f} Q{x['Q']:.2f} g{(x['gain_q'][1] or 0):.2f} c{(x['cosIN_q'][1] or 0):+.2f}]" for x in r["win"] if x["W"] > 1)
                print(f"{r['sched_name']:9s} r{r['rounds']:2d} l{r['lane_evals']:3d} KL {r['kl']:.2e} ppl {r['relppl']:.4f} mm {100 * r['mm']:.1f}% hid {r['hid']:.3f} " + (w if arm in ("j", "b", "r") else ""))
elif a.what == "dir":
    for (m, sn), c, zs in runs(a.exp or "dir"):
        dirs, eps, bnd = [str(x) for x in zs[0]["dirs"]], zs[0]["eps"], zs[0]["bnd"]
        for b in bnd:
            E = np.concatenate([np.moveaxis(z[f"err_{b}"], -1, 1).reshape(-1, *z[f"err_{b}"].shape[1:3]) for z in zs]).astype(float)  # [n,9,NV]
            L = np.concatenate([np.moveaxis(z[f"kl_{b}"], -1, 1).reshape(-1, z[f"kl_{b}"].shape[1]) for z in zs])
            V = np.concatenate([z["valid"].T.reshape(-1) for z in zs]).astype(bool)
            E, L = E[V], L[V]
            for di, dn in enumerate(dirs):
                for ei, ep in enumerate(list(eps) + ["natural"]):
                    q = 1 + di * (len(eps) + 1) + ei
                    e0 = E[:, 0, q]
                    ok = e0 > 1e-4
                    if not ok.any():
                        continue
                    g = E[ok][:, 1:, q] / e0[ok][:, None]
                    res.append({"model": m, "sched": sn, "b": int(b), "dir": dn, "eps": str(ep), "n": int(ok.sum()), "e0": float(np.median(e0[ok])), "gain": [None if np.isnan(x).all() else float(np.median(x)) for x in g.T],
                                "amp1": float(np.mean(g[:, 0] > 1)), "kl_mean": float(L[ok][:, q].mean()), "kl_med": float(np.median(L[ok][:, q]))})
    json.dump(res, open(f"{a.out}/dir.json", "w"), indent=1)
    for m in a.models.split(","):
        for sn in sorted({r["sched"] for r in res if r["model"] == m}):
            for b in sorted({r["b"] for r in res if r["model"] == m and r["sched"] == sn}):
                print(f"\n## {m} {sn} boundary {b}: median gain after 1/2/3/4/8 loops | terminal KL mean, eps=0.1 and natural")
                for dn in dirs:
                    for ep in ("0.1", "natural"):
                        for r in res:
                            if (r["model"], r["sched"], r["b"], r["dir"], r["eps"]) == (m, sn, b, dn, ep):
                                print(f"  {dn:8s} {ep:8s} e0 {r['e0']:.3f} gain " + " ".join("  - " if r["gain"][i] is None else f"{r['gain'][i]:.2f}" for i in (0, 1, 2, 3, 7)) + f" amp {100 * r['amp1']:.0f}% KL {r['kl_mean']:.2e}")
else:
    for (m, sn), c, zs in runs(a.exp or "fork"):
        V = np.concatenate([z["valid"].T.reshape(-1) for z in zs]).astype(bool)
        doc = np.concatenate([np.tile(z["uids"], z["valid"].shape[1]) for z in zs])[V]
        cat = lambda k: np.concatenate([np.moveaxis(z[k], -1, 1).reshape(-1, *z[k].shape[1:-1]) if z[k].ndim > 2 else z[k].reshape(-1) for z in zs])[V].astype(float)  # noqa: E731
        for a0 in sorted({s[0] for s in c["segs"]}):
            res.append({"model": m, "sched": sn, "a": a0, "corr": "seq", "K": None, "kl_native": float(cat(f"klz_{a0}").mean())})
            for ci_, cs in enumerate(c["corr"].split(";")):
                for K in range(1, c["Kmax"] + 1):
                    k = f"klc_{a0}_{ci_}_{K}"
                    if k not in zs[0].files:
                        continue
                    Lc, Ln, rs = cat(k), cat(k.replace("klc", "kl")), cat(f"res_{a0}_{ci_}_{K}")
                    W = int(np.isfinite(Lc[0]).sum())
                    Lc, Ln, rs = Lc[:, :W], Ln[:, :W], rs[:, :W]
                    sm = {}
                    for th in (1e-4, 1e-3, 1e-2):
                        pre = np.cumprod(Lc <= th, 1).sum(1)  # prefix-safe stride
                        sm[str(th)] = {"prefix": float(pre.mean()), "any_max": float(np.where(Lc <= th, np.arange(1, W + 1), 0).max(1).mean()), "full": float((pre == W).mean())}
                    tot = cat(f"klz_{a0}")
                    res.append({"model": m, "sched": sn, "a": a0, "corr": cs, "K": K, "W": W, "n": len(Lc), "klc": [float(x) for x in Lc.mean(0)], "klc_med": [float(x) for x in np.median(Lc, 0)],
                                "kl_native": [float(x) for x in Ln.mean(0)], "res": [float(x) for x in rs.mean(0)], "smax": sm,
                                "rho_res_klc": float(np.corrcoef(np.argsort(np.argsort(rs[:, -1])), np.argsort(np.argsort(Lc[:, -1])))[0, 1]), "seq_native": float(tot.mean())})
    json.dump(res, open(f"{a.out}/fork.json", "w"), indent=1)
    for r in res:
        if r["K"]:
            print(f"{r['model']:8s} {r['sched']:9s} a{r['a']:2d} {r['corr']:4s} K{r['K']} klc@S " + " ".join(f"{x:.1e}" for x in r["klc"]) + f" | native@S=W {r['kl_native'][-1]:.2e} (seq {r['seq_native']:.2e}) Smax1e-3 {r['smax']['0.001']['prefix']:.2f} 1e-2 {r['smax']['0.01']['prefix']:.2f} rho {r['rho_res_klc']:.2f}")
