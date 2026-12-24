"""lf_v10 aggregation (CPU). python scripts/lf_v10_agg.py P,H,K,W,.. [ref arm] -> analysis/lf_v10/<wave>.{json,txt}
Paired document bootstrap (5000 resamples, token-weighted NLL re-computed in every resample, 95% CI). d = dNLL against the declared control.
PPL = exp(sum NLL / tokens). worst = the larger of the two panel means, mean = their average; arms are listed by mean."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lf_v9_agg as A9  # noqa
from lf_v10_jobs import AX, M, control  # noqa
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v10"
col = A9.col; _I = {}
bodies = lambda c: {s.partition("=")[0]: s.partition("=")[2] for s in c["arms"].split(";") if s}  # noqa
REV = {}


def load(exps, m, p, role, diag=False):
    """{arm: {uid: sums}}; an arm that occurs in several jobs must have the same string and agree on
    shared documents. The code revision may differ between the jobs of a dev wave (REV counts the ids; S2 K / W: identical logits in 12 shared batches)"""
    out, body = {}, {}
    for f in sorted(g for e in exps for g in glob.glob(f"{RAW}/{e}/{m}/{p}_{role}/*/b*.npz")):
        c = json.load(open(os.path.join(os.path.dirname(f), "config_" + f.rsplit("_", 1)[1][:-4] + ".json"))); z = np.load(f, allow_pickle=False); q = {k: z[k] for k in z.files}
        for i, n in enumerate(map(str, q["arms"])):
            assert body.setdefault(n, bodies(c)[n]) == bodies(c)[n], ("arm definition changed", n); REV.setdefault((m, p, n), set()).add(c["arm_ids"][n])
            o = out.setdefault(n, {})
            for d, u in enumerate(map(str, q["uids"])):
                w = q["valid"][d]; r = dict(n=float(w.sum()), dnll=(q["nll"][i, d] - q["nat_nll"][d])[w].astype(float).sum(), kl=q["kl"][i, d][w].astype(float).sum(), agree=float(q["agree"][i, d][w].sum()), bad=float(q["bad"][i, d][w].sum()), use=float(np.nansum(q["use"][i, d][w])) if np.isfinite(q["use"][i, d][w]).any() else float("nan"), **{s: float(np.nanmean(q[s][i, d][w])) if np.isfinite(q[s][i, d][w]).any() else float("nan") for s in q if s.startswith("st_")}, hid=q["hid"][i, d][w].astype(float).sum(0))
                if diag: r.update({k: q[k][i, d][w].astype(float).sum(0) for k in LOG}); r["table"] = c["table"][n]
                if u in o: assert abs(o[u]["dnll"] - r["dnll"]) < 1e-2 * max(1, r["n"]) * .05, ("same arm, different result", n, u)
                o.setdefault(u, r)
    return out


def boot(num, den, f=lambda x: x, n=5000):
    k = len(num)
    if k not in _I: _I[k] = np.random.default_rng(0).integers(0, k, (n, k))
    ix = _I[k]; v = f(num[ix].sum(1) / den[ix].sum(1)); return [float(f(num.sum() / den.sum())), *map(float, np.percentile(v, [2.5, 97.5]))]


star = lambda q: f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ' '}[{q[1]:+.4f},{q[2]:+.4f}]"  # noqa


def table(w, role="dev", ref=None):
    J, T = {}, []
    for m in M:
        X = {}
        for p in ("nat", "sol"):
            L = load([w], m, p, role)
            if not L: continue
            k = max(map(len, L.values())); short = [n for n, o in L.items() if len(o) < k]; L = {n: o for n, o in L.items() if len(o) == k}; us = sorted(set.intersection(*(set(o) for o in L.values()))); den = col(next(iter(L.values())), us, "n"); X[p] = us
            if max(len(v) for (m_, p_, n), v in REV.items() if (m_, p_) == (m, p)) > 1: T.append(f"note {m} {p}: jobs of this wave ran under more than one code revision (arm strings identical, shared documents identical)")
            if short: T.append(f"INCOMPLETE {m} {p} {short}")
            for n, o in L.items():
                x = col(o, us, "dnll"); r = dict(ppl=boot(x, den, np.exp), dnat=boot(x, den), kl=float(col(o, us, "kl").sum() / den.sum()), fallback=float(col(o, us, "bad").sum() / den.sum()), use=float(np.nansum(col(o, us, "use")) / den.sum()), docs=len(us), tokens=int(den.sum()), **{s: float(np.nanmean(col(o, us, s))) for s in o[us[0]] if s.startswith("st_") and np.isfinite(col(o, us, s)).any()})
                c = (ref + "_own", "given") if ref else control(n, L)
                if c and c[0] in L: r["ctrl"], r["kind"] = c; r["vs"] = boot(x - col(L[c[0]], us, "dnll"), den); r["klx"] = float(col(o, us, "kl").sum() / col(L[c[0]], us, "kl").sum())
                J.setdefault(m, {}).setdefault(n[:-4], {})[p] = r
        if not X: continue
        R = {n: q for n, q in J[m].items() if len(q) == len(X) and all("vs" in v for v in q.values())}; T.append(f"\n## {m} docs {({p: len(u) for p, u in X.items()})}   dNLL vs control  nat | sol    PPLx nat sol  KLx  [row class]")
        reg = AX[w](m) if w in AX else {}
        for n in sorted(R, key=lambda n: np.mean([v["vs"][0] for v in R[n].values()])):
            q = R[n]; a = next(iter(q.values())); d = [v["vs"][0] for v in q.values()]
            T.append(f"{n:8s} {a['ctrl'][:-4]:5s} " + " | ".join(star(v["vs"]) for v in q.values()) + f"  mean {np.mean(d):+.4f} worst {max(d):+.4f}  PPLx " + " ".join(f"{v['ppl'][0]:.4f}" for v in q.values()) + "  KLx " + " ".join(f"{v['klx']:.2f}" for v in q.values()) + (f"  fb {a['fallback']:.2f}" if a["fallback"] else "") + (f" use {a['use']:.2f}" if a["use"] else "") + "".join(f" {s[3:]} {a[s]:.2f}" for s in ("st_plen", "st_pres1", "st_pagr", "st_pfr", "st_kfr") if s in a) + (f"  [{reg[n][1]} {reg[n][2]}]" if n in reg else ""))
    return J, T


if __name__ == "__main__":
    os.makedirs("analysis/lf_v10", exist_ok=True)
    for e in sys.argv[1].split(","):
        J, T = table(e, {"test": "test", "val": "validation"}.get(e, "dev"), sys.argv[2] if len(sys.argv) > 2 else None)
        json.dump(J, open(f"analysis/lf_v10/{e}.json", "w"), indent=1); open(f"analysis/lf_v10/{e}.txt", "w").write("\n".join(T) + "\n"); print(e, len(T), "lines")
