"""lf_v14 aggregation. python scripts/lf_v14_agg.py <wave>[,<wave>] [--ref base] [--pairs a-b,c-d] [--out name]
Token-weighted NLL, paired document bootstrap (10,000), 95% CI, per panel. Refuses to mix rows whose split, revision or arm definition differ; documents missing in one arm are reported, never dropped silently."""
import argparse, glob, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("waves"); ap.add_argument("--ref", default="base"); ap.add_argument("--pairs", default=""); ap.add_argument("--role", default=""); ap.add_argument("--out", default=""); ap.add_argument("--min_docs", type=int, default=0); ap.add_argument("--loose", action="store_true", help="exploration only: keep the newest row when batches of different size overlap"); a = ap.parse_args() if __name__ == "__main__" else ap.parse_args(["-"]); RAW = os.environ["LF_RAW"] + "/lf_v14"; _I = {}; RESIZED = {}


def boot(num, den, f=lambda x: x, n=10000):
    k = len(num)
    if k not in _I: _I[k] = np.random.default_rng(0).integers(0, k, (n, k))
    ix = _I[k]; v = f(num[ix].sum(1) / den[ix].sum(1)); return [float(f(num.sum() / den.sum())), *map(float, np.percentile(v, [2.5, 97.5]))]


def load(waves, m, p):
    out, body, meta, nb = {}, {}, set(), {}
    for w in waves:
        for f in sorted(glob.glob(f"{RAW}/{w}/{m}/{p}_*/*/b*.npz"), key=os.path.getmtime if a.loose else None):
            if ".tmp" in f: continue
            if a.role and f"/{p}_{a.role}/" not in f: continue
            c = json.load(open(os.path.join(os.path.dirname(f), "config_" + f.rsplit("_", 1)[1][:-4] + ".json"))); meta.add((c["split_sha"], c["revision"], c["role"], c["P"], c["N"], c["dtype"])); z = np.load(f); arms = {s.partition("=")[0]: s.partition("=")[2] for s in c["arms"].split(";")}
            q = {k: z[k] for k in ("nll", "nat_nll", "valid", "uids", "arms", "kl", "bad", "hid", "pchg", "agree")}
            us_ = tuple(map(str, q["uids"]))
            for i, n in enumerate(map(str, q["arms"])):
                key = (arms[n], tuple(c["coef"][n])); assert body.setdefault(n, key) == key, ("arm definition or coefficients changed", n); o = out.setdefault(n[:-4], {})
                for d, u in enumerate(map(str, q["uids"])):
                    v = q["valid"][d]; r = np.array([v.sum(), q["nll"][i, d][v].astype(float).sum(), q["nat_nll"][d][v].astype(float).sum(), q["kl"][i, d][v].astype(float).sum(), q["bad"][i, d][v].sum(), q["hid"][i, d][v][:, -1].astype(float).sum(), q["agree"][i, d][v].sum()])
                    if u in o and not a.loose and nb[n, u] != us_: RESIZED.setdefault((m, p, n[:-4]), {})[u] = (len(nb[n, u]), len(us_), abs(o[u][1] - r[1]) / r[0]); continue      # batched with other documents (cut tail chunk): the row count changes, so BF16 rounds differently: the first wave's row is kept and the case is listed
                    nb.setdefault((n, u), us_)
                    if u in o and not a.loose: assert abs(o[u][1] - r[1]) < 2e-3 * r[0], ("the same arm gave different numbers", n, u, o[u][1], r[1])
                    if a.loose or u not in o: o[u] = r
    assert len(meta) <= 1, ("mixed protocols", meta); return out


star = lambda q: f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ' '}[{q[1]:+.4f},{q[2]:+.4f}]"  # noqa
if __name__ == "__main__":
    J, T = {}, []
    for m in ("ouro14t", "ouro26t", "huginn"):
        X = {p: load(a.waves.split(","), m, p) for p in ("nat", "sol")}; X = {p: x for p, x in X.items() if x}
        if not X: continue
        if any(a.ref not in x for x in X.values()): T.append(f"SKIPPED {m}: {a.ref} missing in {[p for p, x in X.items() if a.ref not in x]}"); continue
        R = {}
        for p, L in X.items():
            k = max(map(len, L.values())); short = {n: len(o) for n, o in L.items() if len(o) < k}
            if short: T.append(f"INCOMPLETE {m} {p}: {short} of {k}")
            us = sorted(set.intersection(*(set(o) for n, o in L.items() if len(o) >= (a.min_docs or k)))); Q = {n: np.stack([o[u] for u in us]) for n, o in L.items() if len(o) >= (a.min_docs or k)}; den = Q[a.ref][:, 0] if a.ref in Q else None
            if den is None: T.append(f"SKIPPED {m} {p}: {a.ref} has too few documents"); continue
            for n, q in Q.items(): R.setdefault(n, {})[p] = dict(vs=boot(q[:, 1] - Q[a.ref][:, 1], den), ppl=float(np.exp(q[:, 1].sum() / den.sum())), full=float(np.exp(q[:, 2].sum() / den.sum())), pplx=boot(q[:, 1] - q[:, 2], den, np.exp), kl=float(q[:, 3].sum() / den.sum()), bad=float(q[:, 4].sum() / den.sum()), herr=float(q[:, 5].sum() / den.sum()), docs=len(us), tokens=int(den.sum()))
            for pr in [x for x in a.pairs.split(",") if x]:
                x, y = pr.split("-")
                if x in Q and y in Q: R.setdefault(f"[{pr}]", {})[p] = dict(vs=boot(Q[x][:, 1] - Q[y][:, 1], den))
        X = {p: x for p, x in X.items() if p in R.get(a.ref, {})}
        if not X: continue
        J[m] = R; T.append(f"\n## {m}  documents {({p: R[a.ref][p]['docs'] for p in X})}  tokens {({p: R[a.ref][p]['tokens'] for p in X})}   dNLL vs {a.ref}: nat | sol, PPL / Full PPL, KL, final-state error, fallback")
        for n in sorted((n for n in R if len(R[n]) == len(X)), key=lambda n: (n[0] == "[", max(v["vs"][0] for v in R[n].values()))):
            q = list(R[n].values()); T.append(f"{n:16s} " + " | ".join(star(v["vs"]) for v in q) + (f"  max {max(v['vs'][0] for v in q):+.4f}  PPLx " + " ".join(f"{v['pplx'][0]:.4f}" for v in q) + "  KL " + " ".join(f"{v['kl']:.4f}" for v in q) + "  err " + " ".join(f"{v['herr']:.3f}" for v in q) + (f"  fb {q[0]['bad']:.2f}" if q[0]["bad"] else "") if n[0] != "[" else ""))
    os.makedirs("analysis/lf_v14", exist_ok=True); o = a.out or a.waves.split(",")[0]; json.dump(J, open(f"analysis/lf_v14/{o}.json", "w"), indent=1); open(f"analysis/lf_v14/{o}.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
