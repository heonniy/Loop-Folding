"""lf_v3 C0 / C2: why in-loop correctors fail, from lane x round traces of the cold-Jacobi arm (lf_v3_roll --trace).

For every traced token, window, round and lane j the trace holds the lane inputs X (X[0] = anchor), the backbone outputs
Y = F(X) and the ORACLE exact continuation Z from the same anchor (Z[j] = F^j(anchor), same map / same history).
  err_in   ||X_j - Z_j|| / ||Z_j||           input error of lane j
  rho      ||Y_j - Z_{j+1}|| / ||X_j - Z_j|| error transmission of one loop (local Lipschitz along the actual error)
  eta[S]   fraction of the NEEDED correction e = Z_{j+1} - Xn_{j+1} (what remains after the Jacobi update) that lies
           in the span S of information a deployable corrector can see this round:
             cur   {Y_m - X_m : m <= j}                 this round's measured responses (one-step increments)
             prev  cur + previous round's responses
             all   prev + lane input differences {X_m - X_0}
             rand  a random subspace of the same dimension as 'all' (control)
           eta = 1 - ||e - P_S e||^2 / ||e||^2 is an OFFLINE CEILING (best coefficients chosen per token with the oracle);
           any linear corrector built on these features is bounded by it.
Also the C0 'same-function' check: lanes whose inputs coincide must have identical outputs (max relative difference).
python analysis/lf_v3_c2_ceiling.py --exp c1 --out analysis/lf_v3/c2_ceiling.json
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="c1")
ap.add_argument("--out", required=True)
ap.add_argument("--max_files", type=int, default=4)
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
rng = np.random.default_rng(0)


def rel(x, y):
    return float(np.linalg.norm(x) / max(np.linalg.norm(y), 1e-30))


def eta(e, cols):
    if not cols:
        return 0.0
    A = np.stack(cols, 1)  # [H, m]
    n = np.linalg.norm(A, axis=0)
    A = A[:, n > 1e-6 * max(n.max(), 1e-30)]
    if A.shape[1] == 0:
        return 0.0
    Q, _ = np.linalg.qr(A)
    r = e - Q @ (Q.T @ e)
    return float(1 - (r @ r) / max(e @ e, 1e-30))


res = {}
for d in sorted(glob.glob(f"{RAW}/lf_v3/{a.exp}/*/*/*")):
    fs = sorted(glob.glob(f"{d}/trace_b*.pt"))[: a.max_files]
    if not fs:
        continue
    key = "/".join(d.split("/")[-3:])
    acc = defaultdict(list)
    same_fn = 0.0
    for f in fs:
        for t in torch.load(f, weights_only=False):
            w = t["w"]
            prev_steps = {}
            for z in t["rounds"]:
                if z["Z"] is None:
                    continue
                X, Y, Xn, Z = (z[q].astype(np.float32) for q in ("X", "Y", "Xn", "Z"))
                W = Y.shape[0]
                si, k = z["si"], z["k"]
                for r in range(Y.shape[1]):
                    if not w[r % len(w)]:
                        continue
                    steps = [Y[m, r] - X[m, r] for m in range(W)]
                    for j in range(W):
                        tag = f"w{si}_k{k}_j{j}"
                        dz = X[j, r] - Z[j, r]
                        acc[f"err_in/{tag}"].append(rel(dz, Z[j, r]))
                        if np.linalg.norm(dz) > 1e-4 * np.linalg.norm(Z[j, r]):
                            acc[f"rho/{tag}"].append(rel(Y[j, r] - Z[j + 1, r], dz))
                        e = Z[j + 1, r] - Xn[j + 1, r]
                        if np.linalg.norm(e) < 1e-5 * np.linalg.norm(Z[j + 1, r]):
                            continue
                        cur = steps[: j + 1]
                        prv = prev_steps.get((si, r), [])[: W]
                        xd = [X[m, r] - X[0, r] for m in range(1, W)]
                        allc = cur + prv + xd
                        acc[f"eta_cur/{tag}"].append(eta(e, cur))
                        acc[f"eta_prev/{tag}"].append(eta(e, cur + prv))
                        acc[f"eta_all/{tag}"].append(eta(e, allc))
                        acc[f"eta_rand/{tag}"].append(eta(e, [rng.standard_normal(e.shape[0]).astype(np.float32) for _ in allc]))
                    # C0: identical lane inputs -> identical outputs (same function under the map)
                    for j in range(1, W):
                        if np.array_equal(X[j, r], X[j - 1, r]):
                            same_fn = max(same_fn, rel(Y[j, r] - Y[j - 1, r], Y[j, r]))
                    prev_steps[(si, r)] = steps
    out = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v)) for k, v in sorted(acc.items())}
    # summaries over lanes / windows
    summ = {}
    for pre in ("err_in", "rho", "eta_cur", "eta_prev", "eta_all", "eta_rand"):
        for k in sorted({kk.split("/")[1].split("_j")[0] for kk in acc if kk.startswith(pre + "/")}):
            vals = [x for kk, v in acc.items() if kk.startswith(f"{pre}/{k}_j") for x in v]
            summ[f"{pre}/{k}"] = float(np.median(vals))
        vals = [x for kk, v in acc.items() if kk.startswith(pre + "/") for x in v]
        if vals:
            summ[f"{pre}/ALL"] = float(np.median(vals))
    res[key] = dict(detail=out, summary=summ, same_function_maxrel=same_fn, files=len(fs))
    print(key, {k: round(v, 3) for k, v in summ.items() if k.endswith("ALL")}, "sameF", f"{same_fn:.1e}", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
