"""Folding vs reduced-path execution at equal sequential rounds, same documents, own cache (dev). Paired document bootstrap.
python analysis/lf_v2_paths_agg.py [--exp paths --fold traj --out results/lf_v2/phase2/paths.json]"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="paths")
ap.add_argument("--fold", default="traj")
ap.add_argument("--out", default="results/lf_v2/phase2/paths.json")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
rng = np.random.default_rng(0)


def docs(exp, m):
    """{(cell, arm): {(panel, uid): [tokens, kl, dnll, mismatch]}}, configs"""
    O, C = {}, {}
    for f in sorted(glob.glob(f"{RAW}/{exp}/{m}/*/*/b*.npz")):
        panel, tag = f.split("/")[-3:-1]
        cell = tag.split("_", 2)[2].rsplit("_", 1)[0]
        c = json.load(open(glob.glob(os.path.dirname(f) + "/config_" + f.rsplit("_", 1)[1][:-4] + ".json")[0]))
        C[cell] = c
        with np.load(f) as z:
            z = {k: z[k] for k in ("valid", "kl", "nll", "agree", "nat_nll", "uids", "arms")}
        for n, arm in enumerate(z["arms"]):
            for d, u in enumerate(z["uids"]):
                w = z["valid"][d]
                O.setdefault((cell, str(arm)), {})[(panel, str(u))] = [w.sum(), z["kl"][n, d][w].sum(), (z["nll"][n, d] - z["nat_nll"][d])[w].sum(), (1 - z["agree"][n, d][w]).sum()]
    return O, C


res = []
for m in ("huginn", "ouro14t", "ouro26t", "dory"):
    P, Cp = docs(a.exp, m)
    F, Cf = docs(a.fold, m)
    if not P:
        continue
    plist = Cp["paths"]["path_list"]
    cells = [("path", "paths", k) for k in plist] + [("fold", c, arm) for c, arm in sorted(F) if arm in ("j", "b", "r", "jn", "T")]
    keys = sorted(set.intersection(*[set(P[("paths", k)]) for k in plist], *[set(v) for v in F.values()]))
    idx = rng.integers(0, len(keys), (2000, len(keys)))
    arr = {}
    for kind, c, k in cells:
        X = np.array([(P if kind == "path" else F)[(c, k)][q] for q in keys], float)
        B = X[idx].sum(1)
        arr[(kind, c, k)] = B
        s = X.sum(0)
        R = len(plist[k]) if kind == "path" else Cf[c]["rounds"]
        res.append({"model": m, "kind": kind, "cell": c, "arm": k, "rounds": R, "lane_evals": R if kind == "path" else Cf[c]["lane_evals"], "path": plist[k] if kind == "path" else None, "sched": None if kind == "path" else Cf[c]["sched"],
                    "docs": len(keys), "kl": s[1] / s[0], "kl_ci": np.quantile(B[:, 1] / B[:, 0], [.025, .975]).tolist(), "relppl": float(np.exp(s[2] / s[0])), "relppl_ci": np.quantile(np.exp(B[:, 2] / B[:, 0]), [.025, .975]).tolist(), "mm": s[3] / s[0]})
    for r in res:
        if r["model"] == m and r["kind"] == "fold":
            best = min((q for q in res if q["model"] == m and q["kind"] == "path" and q["rounds"] == r["rounds"]), key=lambda q: q["kl"], default=None)
            if best:
                x, y = arr[("fold", r["cell"], r["arm"])], arr[("path", "paths", best["arm"])]
                r["best_path"], r["kl_vs_path"] = best["arm"], r["kl"] / best["kl"]
                r["kl_vs_path_ci"] = np.quantile((x[:, 1] / x[:, 0]) / (y[:, 1] / y[:, 0]), [.025, .975]).tolist()
    print(f"\n## {m} docs {len(keys)}")
    for R in sorted({r["rounds"] for r in res if r["model"] == m}):
        for r in sorted((r for r in res if r["model"] == m and r["rounds"] == R and r["arm"] not in ("jn", "T")), key=lambda r: r["kl"])[:14]:
            print(f"R{R:2d} {r['kind']} {r['cell'] if r['kind'] == 'fold' else '':9s} {r['arm']:8s} lanes {r['lane_evals']:3d} KL {r['kl']:.2e} ppl {r['relppl']:.4f} mm {100 * r['mm']:.1f}%" + (f" vs {r['best_path']} x{r['kl_vs_path']:.2f} [{r['kl_vs_path_ci'][0]:.2f},{r['kl_vs_path_ci'][1]:.2f}]" if r.get("best_path") else ""))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
