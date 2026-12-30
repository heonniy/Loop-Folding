"""LoopSpec 1:2 against our arms at B1 on every item both have finished (pairwise, so LoopSpec runs that only cover the fixed 60 items do not shrink the set)
LF_RAW=.. python lf_v15_ls_full.py --out loopspec_full.json"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args(); RAW = os.environ["LF_RAW"]; X = defaultdict(dict); rng = np.random.default_rng(15); out = []
for f in sorted(glob.glob(f"{RAW}/lf_v15/grade/test/ouro*/*/*/B1_*.json")):
    d = json.load(open(f))
    if not d.get("rep"):
        for r in d["rec"]: X[(d["model"], d["task"], d["arm"])].setdefault(r["uid"], []).append((os.path.basename(f).split("_")[1] != "n0", r))      # the full-set run first
X = {k: {u: min(v, key=lambda x: x[0])[1] for u, v in g.items()} for k, g in X.items()}
for m in ("ouro14t", "ouro26t"):
    for t in ("math500", "gpqa", "humaneval"):
        L = X.get((m, t, "LS1_2"), {}); W = X[(m, t, "w0123")]; F = X[(m, t, "full")]; us = sorted(set(L) & set(W) & set(F)); c = lambda D, k: np.array([D[u][k] for u in us], float); I = rng.integers(0, len(us), (a.boot, len(us))); q = lambda v: [float(z) for z in np.quantile(v, [.025, .975])]  # noqa: E731
        s = {n: c(D, "sec") for n, D in (("ls", L), ("w0123", W), ("full", F))}; n = {k: c(D, "n") for k, D in (("ls", L), ("w0123", W), ("full", F))}; ok = {k: c(D, "ok") for k, D in (("ls", L), ("w0123", W), ("full", F))}; tr = {k: c(D, "trunc") for k, D in (("ls", L), ("w0123", W), ("full", F))}
        ms = {k: float(1e3 * s[k].sum() / n[k].sum()) for k in s}; da = ok["w0123"] - ok["ls"]; r = dict(model=m, task=t, n=len(us), ms=ms, ratio=float(s["w0123"].sum() / s["ls"].sum()), ratio_ci=q(s["w0123"][I].sum(1) / s["ls"][I].sum(1)), ms_ratio=ms["w0123"] / ms["ls"], ms_ratio_ci=q((s["w0123"][I].sum(1) / n["w0123"][I].sum(1)) / (s["ls"][I].sum(1) / n["ls"][I].sum(1))),
                 acc={k: float(100 * v.mean()) for k, v in ok.items()}, trunc={k: float(100 * v.mean()) for k, v in tr.items()}, length={k: float(v.mean()) for k, v in n.items()}, dacc=float(100 * da.mean()), dacc_ci=q(100 * da[I].mean(1)), ls_vs_full=float(100 * (ok["ls"] - ok["full"]).mean()), ls_vs_full_ci=q(100 * (ok["ls"] - ok["full"])[I].mean(1)))
        out.append(r); print(m, t, r["n"], {k: round(v, 2) for k, v in ms.items()}, "total", round(r["ratio"], 3), np.round(r["ratio_ci"], 3).tolist(), "per token", round(r["ms_ratio"], 3), np.round(r["ms_ratio_ci"], 3).tolist(), "acc", {k: round(v, 1) for k, v in r["acc"].items()}, "ours-LS", round(r["dacc"], 1), np.round(r["dacc_ci"], 1).tolist(), "LS-full", round(r["ls_vs_full"], 1), np.round(r["ls_vs_full_ci"], 1).tolist(), "trunc", {k: round(v, 1) for k, v in r["trunc"].items()})
if a.out: json.dump(out, open(a.out, "w"), indent=1)
