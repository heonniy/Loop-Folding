"""repeats of the fixed 60 items at B1: how much time, output and accuracy move between independent runs, and the saving with items and runs both resampled
LF_RAW=.. python lf_v15_repeat.py --out repeat.json"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="test"); ap.add_argument("--out", default=""); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
H = os.path.dirname(os.path.abspath(__file__)); Z = json.load(open(H + "/../configs/lf_v15/frozen.json")); RAW = os.environ["LF_RAW"]; X = defaultdict(dict); keep = {}
for f in sorted(glob.glob(f"{RAW}/lf_v15/grade/{a.tag}/*/*/*/B1_n60_*_r[1-9]_*.json")):                      # the repeats define the item set
    d = json.load(open(f)); X[(d["model"], d["task"], d["arm"])][d["rep"]] = {r["uid"]: r for r in d["rec"]}; keep.setdefault((d["model"], d["task"]), set()).update(r["uid"] for r in d["rec"])
for f in sorted(glob.glob(f"{RAW}/lf_v15/grade/{a.tag}/*/*/*/B1_n0_*_r0_*.json")):                            # run 0 is the full-set run, cut to the same items
    d = json.load(open(f)); k = (d["model"], d["task"], d["arm"])
    if k in X: X[k].setdefault(0, {}).update({r["uid"]: r for r in d["rec"] if r["uid"] in keep[k[:2]]})
rng = np.random.default_rng(15); out = []
for (m, t), U in keep.items():
    us = sorted(U); A = {n: v for (x, y, n), v in X.items() if (x, y) == (m, t)}; runs = sorted(r for r in set.intersection(*(set(v) for v in A.values())) if all(set(us) <= set(v[r]) for v in A.values()))
    need = {"full", Z["main"][m]} | set(Z["sequential"][m]["1"])
    if not need <= set(A) or len(runs) < 2: print("incomplete", m, t, sorted(A), runs); continue
    M = lambda n, k: np.array([[A[n][r][u][k] for u in us] for r in runs], float); S = {n: M(n, "sec") for n in A}; N = {n: M(n, "n") for n in A}; C = {n: M(n, "ok") for n in A}  # noqa: E731
    row = dict(model=m, task=t, n=len(us), runs=runs, arms={n: dict(total=S[n].sum(1).tolist(), spread=float(np.ptp(S[n].sum(1)) / S[n].sum(1).mean()), ms=(1e3 * S[n].sum(1) / N[n].sum(1)).tolist(), acc=(100 * C[n].mean(1)).tolist(), same_len=float((N[n] == N[n][0]).all(0).mean()), same_ok=float((C[n] == C[n][0]).all(0).mean())) for n in A})
    x = Z["main"][m]; seq = Z["sequential"][m]["1"]; b = defaultdict(list)
    for _ in range(a.boot):
        i = rng.integers(0, len(us), len(us)); r = rng.integers(0, len(runs), len(runs)); T = {n: S[n][np.ix_(r, i)].sum() for n in ["full", x] + seq}; b["seq"].append(1 - max(T[x] / T[s] for s in seq)); b["full"].append(1 - T[x] / T["full"]); b["dacc"].append(100 * (C[x][np.ix_(r, i)].mean() - C["full"][np.ix_(r, i)].mean()))
    row["main"] = dict(arm=x, per_run=[1 - max(S[x][j].sum() / S[s][j].sum() for s in seq) for j in range(len(runs))], seq=1 - max(S[x].sum() / S[s].sum() for s in seq), full=1 - S[x].sum() / S["full"].sum(), dacc=100 * float(C[x].mean() - C["full"].mean()), ci={k: [float(v) for v in np.quantile(z, [.025, .975])] for k, z in b.items()})
    out.append(row); q = row["main"]; print(m, t, "runs", runs, "saving per run", [round(100 * v, 1) for v in q["per_run"]], "all", round(100 * q["seq"], 1), [round(100 * v, 1) for v in q["ci"]["seq"]], "dacc", round(q["dacc"], 1), [round(v, 1) for v in q["ci"]["dacc"]])
    for n, v in row["arms"].items(): print("   ", n, "ms", [round(z, 3) for z in v["ms"]], "time spread %.2f%%" % (100 * v["spread"]), "acc", [round(z, 1) for z in v["acc"]], "same length", round(v["same_len"], 3), "same verdict", round(v["same_ok"], 3))
if a.out: json.dump(out, open(a.out, "w"), indent=1)
