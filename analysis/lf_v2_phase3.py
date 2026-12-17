"""lf_v2 Phase 3 tables. python analysis/lf_v2_phase3.py {trace|adaptive} [--out results/lf_v2/phase3]
trace:    per (model, schedule, arm, window, round, lane): error before / after the in-window correction, size of the input change d a lane
          has not seen, true response T d, its gain |T d|/|d|, the predicted response A d (cos, relative residual)
adaptive: mean rounds actually used (row-wise stop) vs quality, next to static schedules of the same run"""
import argparse
import collections
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["trace", "adaptive"])
ap.add_argument("--exp", default="")
ap.add_argument("--out", default="results/lf_v2/phase3")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
os.makedirs(a.out, exist_ok=True)


class Z(dict):
    files = property(lambda s: list(s))


def load(f):
    """decompress once (an open npz decompresses on every access)"""
    with np.load(f) as z:
        return Z({k: z[k] for k in z.files})


G = collections.defaultdict(list)
for f in sorted(glob.glob(f"{RAW}/{a.exp or a.what}/*/*/*/b*.npz")):
    m, pr, tag = f.split("/")[-4:-1]
    G[(m, tag.split("_", 2)[2].rsplit("_", 1)[0])].append(f)
res = []
rng = np.random.default_rng(0)
for (m, sn), fs in sorted(G.items()):
    c = json.load(open(glob.glob(os.path.dirname(fs[0]) + "/config_*.json")[0]))
    zs = [load(f) for f in fs]
    arms = [str(x) for x in zs[0]["arms"]]
    if a.what == "trace":
        for key in [k for k in zs[0].files if k.startswith("trace_") and k != "trace_tok"]:
            si, kr = map(int, key.split("_")[1:])
            X = []
            for z in zs:
                t = np.moveaxis(z[key].astype(float), -1, 1)  # tok, doc, stat, W, A
                X.append(t[z["valid"].T[z["trace_tok"]].astype(bool)])
            X = np.concatenate(X)  # n, stat, W, A
            hn = X[:, 0]
            for n, arm in enumerate(arms):
                for j in range(X.shape[2]):
                    s = X[:, :, j, n]
                    h = hn[:, j, n]
                    med = lambda v: None if not np.isfinite(v).any() else float(np.nanmedian(v))  # noqa: E731
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ok = s[:, 1] > 1e-4 * h
                        g, rr = np.where(ok, s[:, 3] / s[:, 1], np.nan), np.where(ok & (s[:, 3] > 1e-5 * h), s[:, 4] / s[:, 3], np.nan)
                        cs, cov = np.where(ok & (s[:, 2] > 0), s[:, 5], np.nan), np.where(ok, s[:, 2] / s[:, 3], np.nan)
                    res.append({"model": m, "sched_name": sn, "sched": c["sched"], "arm": arm, "win": si, "a": c["segs"][si][0], "W": c["segs"][si][1], "K": c["segs"][si][2], "round": kr, "lane": j, "n": len(s),
                                "err_raw": float(np.mean(s[:, 6] / h)), "err_corr": float(np.mean(s[:, 7] / h)), "err_next": float(np.mean(s[:, 8] / h)), "d": float(np.mean(s[:, 1] / h)), "T": float(np.mean(s[:, 3] / h)),
                                "gain_med": med(g), "gain_p90": None if not ok.any() else float(np.nanquantile(g, .9)), "relres_med": med(rr), "cos_med": med(cs), "cover_med": med(cov), "harm": float(np.mean(s[:, 7] > s[:, 6] * 1.0001)),
                                "err_seq": float(np.mean(s[:, 11] / h)), "floor_hist": float(np.mean(s[:, 10] / h))})
    else:
        S = []
        for z in zs:
            for d in range(z["valid"].shape[0]):
                w = z["valid"][d].astype(bool)
                S.append([[w.sum(), z["kl"][n, d][w].sum(), (z["nll"][n, d] - z["nat_nll"][d])[w].sum(), (1 - z["agree"][n, d][w]).sum(), z["ktok"][n, d][w].astype(float).sum()] + list(z["ktok"][n, d][w].astype(float).sum(0)) for n in range(len(arms))])
        S = np.array(S, float)  # doc, arm, stat
        idx = rng.integers(0, len(S), (1000, len(S)))
        for n, arm in enumerate(arms):
            T, B = S[:, n].sum(0), S[idx][:, :, n].sum(1)
            res.append({"model": m, "sched_name": sn, "sched": c["sched"], "arm": arm, "spec": c["arms"], "docs": len(S), "tok": int(T[0]), "rounds": T[4] / T[0], "rounds_win": list(T[5:] / T[0]), "kl": T[1] / T[0],
                        "kl_ci": [float(x) for x in np.quantile(B[:, 1] / B[:, 0], [.025, .975])], "relppl": float(np.exp(T[2] / T[0])), "relppl_ci": [float(x) for x in np.quantile(np.exp(B[:, 2] / B[:, 0]), [.025, .975])], "mm": T[3] / T[0]})
json.dump(res, open(f"{a.out}/{a.what}.json", "w"))
if a.what == "adaptive":
    for r in res:
        print(f"{r['model']:8s} {r['sched_name']:5s} {r['arm']:10s} rounds {r['rounds']:5.2f} KL {r['kl']:.2e} ppl {r['relppl']:.4f} mm {100 * r['mm']:.2f}% win " + " ".join(f"{x:.1f}" for x in r["rounds_win"]))
else:
    for (m, sn) in sorted(G):
        for arm in arms:
            print(f"\n## {m} {sn} {arm}: raw -> corrected error | unseen d | gain |Td|/|d| | rel.res |Ad-Td|/|Td| cos")
            for r in res:
                if (r["model"], r["sched_name"], r["arm"], r["win"]) == (m, sn, arm, 0) and r["lane"] in (0, 1, r["W"] // 2, r["W"] - 1):
                    f = lambda x: "  - " if x is None else f"{x:.2f}"  # noqa: E731
                    print(f"  k{r['round']} lane{r['lane']:2d} {r['err_raw']:.3f} -> {r['err_corr']:.3f} d {r['d']:.3f} g {f(r['gain_med'])} res {f(r['relres_med'])} cos {f(r['cos_med'])} harm {100 * r['harm']:.0f}%")
