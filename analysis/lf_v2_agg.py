"""lf_v2 aggregation: per (model, schedule, panel, arm) KL, dNLL -> relPPL with document bootstrap, top-1 mismatch, hidden
and K/V errors, tails; paired KL ratio vs a baseline arm. python analysis/lf_v2_agg.py EXP [--base stale] [--out f.json]"""
import argparse
import collections
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("exp")
ap.add_argument("--base", default="stale")
ap.add_argument("--out", default="")
ap.add_argument("--models", default="")
ap.add_argument("--pool", type=int, default=0, help="pool the nat and sol panels")
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--brief", type=int, default=1)
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
rng = np.random.default_rng(0)
G = collections.defaultdict(list)
meta = {}
for f in sorted(glob.glob(f"{RAW}/{a.exp}/*/*/*/b*.npz")):
    m, pr, tag = f.split("/")[-4:-1]
    if a.models and m not in a.models.split(","):
        continue
    c = json.load(open(glob.glob(os.path.dirname(f) + "/config_" + f.split("_")[-1][:-4] + ".json")[0]))
    key = (m, c["sched"] + ("w" if c["warm"] else ""), "all" if a.pool else pr, c["N"])
    z_ = np.load(f)
    G[key].append({k: z_[k] for k in z_.files if not k.startswith(("trace", "traj", "geo"))})
    meta[key] = c
res = []
for key, zs in sorted(G.items()):
    doc = collections.defaultdict(dict)  # arm -> uid -> sums
    kv = collections.defaultdict(float)
    tl = collections.defaultdict(list)
    for z in zs:
        v = z["valid"]
        for n, arm in enumerate(z["arms"]):
            for d, u in enumerate(z["uids"]):
                w = v[d]
                kl, dn = z["kl"][n, d][w], (z["nll"][n, d] - z["nat_nll"][d])[w]
                s = [w.sum(), kl.sum(), dn.sum(), (1 - z["agree"][n, d][w]).sum(), np.maximum(dn, 0).sum(), z["hid"][n, d][w][:, -1].astype(float).sum(),
                     z["nat_nll"][d][w].sum(), z["hid"][n, d][w][:, 1:].astype(float).mean(1).sum()]
                if "kl_kv" in z:
                    s += [z["kl_kv"][n, d][w].sum(), (z["nll_kv"][n, d] - z["nat_nll"][d])[w].sum()]
                doc[str(arm)][str(u)] = np.array(s, float)
                tl[str(arm)].append(kl)
            kv[str(arm)] = kv[str(arm)] + z["kverr"][n].sum(0)
    base = a.base if a.base in doc else next(iter(doc))
    us = sorted(doc[base])
    idx = rng.integers(0, len(us), (a.B, len(us)))
    Mb = np.stack([doc[base][u] for u in us])
    for arm, D in doc.items():
        M = np.stack([D[u] for u in us])
        S = M.sum(0)
        bs = M[idx].sum(1)
        bb = Mb[idx].sum(1)
        ci = lambda x: [float(q) for q in np.quantile(x, [.025, .975])]  # noqa: E731
        e = kv[arm]
        r = {"model": key[0], "sched": key[1], "panel": key[2], "N": key[3], "rounds": meta[key]["rounds"], "lane_evals": meta[key]["lane_evals"], "arm": arm,
             "docs": len(us), "tok": int(S[0]), "kl": S[1] / S[0], "kl_ci": ci(bs[:, 1] / bs[:, 0]), "kl_ratio": S[1] / Mb[:, 1].sum(), "kl_ratio_ci": ci(bs[:, 1] / bb[:, 1]),
             "relppl": float(np.exp(S[2] / S[0])), "relppl_ci": ci(np.exp(bs[:, 2] / bs[:, 0])), "pos_dnll": S[4] / S[0], "mm": S[3] / S[0], "mm_ci": ci(bs[:, 3] / bs[:, 0]),
             "dmm_ci": ci((bs[:, 3] - bb[:, 3]) / bs[:, 0]), "hid": S[5] / S[0], "hid_all": S[7] / S[0], "ppl_nat": float(np.exp(S[6] / S[0])), "ppl": float(np.exp((S[6] + S[2]) / S[0])),
             "kl_p95": float(np.quantile(np.concatenate(tl[arm]), .95)), "kl_p99": float(np.quantile(np.concatenate(tl[arm]), .99)),
             "K_err": float(np.sqrt(e[:, :, 0, 0].sum() / e[:, :, 0, 1].sum())), "V_err": float(np.sqrt(e[:, :, 1, 0].sum() / e[:, :, 1, 1].sum())), "oracle": arm in meta[key]["oracle_arms"]}
        if M.shape[1] > 8:
            r["kl_kv"], r["relppl_kv"] = S[8] / S[0], float(np.exp(S[9] / S[0]))
        res.append(r)
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
if a.brief == 1:
    last = None
    for r in res:
        k = (r["model"], r["sched"], r["panel"])
        if k != last:
            print(f"\n## {k} rounds={r['rounds']} docs={r['docs']} tok={r['tok']} natPPL={r['ppl_nat']:.2f}")
            last = k
        print(f"  {r['arm']:16s} KL {r['kl']:.2e} x{r['kl_ratio']:.3f} [{r['kl_ratio_ci'][0]:.2f},{r['kl_ratio_ci'][1]:.2f}] relPPL {r['relppl']:.4f} mm {100 * r['mm']:.2f}% hid {r['hid']:.3f} K {r['K_err']:.3f} V {r['V_err']:.3f}" + (f" kv-only {r['kl_kv']:.2e}" if "kl_kv" in r else ""))

if a.brief == 2:  # matrix: one line per schedule, arms as columns (KL ratio to the baseline / relPPL)
    for m in sorted({r["model"] for r in res}):
        R = [r for r in res if r["model"] == m]
        arms = list(dict.fromkeys(r["arm"] for r in R))
        for sc in sorted({(r["rounds"], r["sched"], r["panel"], r["N"]) for r in R}):
            q = {r["arm"]: r for r in R if (r["rounds"], r["sched"], r["panel"], r["N"]) == sc}
            b = q[a.base] if a.base in q else next(iter(q.values()))
            print(f"{m} r{sc[0]} {sc[1]} {sc[2]} N{sc[3]} docs {b['docs']} base KL {b['kl']:.2e} ppl {b['relppl']:.4f} mm {100 * b['mm']:.1f}% | " + " ".join(f"{k}:{q[k]['kl_ratio']:.3f}/{q[k]['relppl']:.3f}" for k in arms if k in q and k != a.base))
